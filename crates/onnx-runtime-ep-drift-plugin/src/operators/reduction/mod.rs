use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape, checked_numel};

use super::{Backend, DeviceGraph, bhwc, diagnostic};

mod lowering;

#[derive(Clone, Copy)]
enum Operation {
    Sum,
    Product,
    Max,
    Min,
    Mean,
    L1,
    L2,
    SumSquare,
    LogSum,
    LogSumExp,
    CumSum,
    CumProd,
}

#[derive(Clone, Copy)]
struct Scan {
    exclusive: bool,
    reverse: bool,
}

pub(super) struct Reduction {
    operation: Operation,
    keep_dims: bool,
    noop_empty_axes: bool,
    axes: Option<Vec<i64>>,
    runtime_axes: bool,
    spatial_only: bool,
    scan: Option<Scan>,
}

fn collapse_reduction_axes(input: &[usize], reduced: &[bool]) -> Option<(Vec<usize>, Vec<bool>)> {
    if input.len() <= 4 {
        return Some((input.to_vec(), reduced.to_vec()));
    }
    let mut dims: Vec<usize> = Vec::new();
    let mut flags: Vec<bool> = Vec::new();
    for (&extent, &reduce) in input.iter().zip(reduced) {
        if let (Some(last_dim), Some(&last_flag)) = (dims.last_mut(), flags.last())
            && last_flag == reduce
        {
            *last_dim = (*last_dim).checked_mul(extent)?;
        } else {
            dims.push(extent);
            flags.push(reduce);
        }
    }
    (dims.len() <= 4).then_some((dims, flags))
}

fn can_collapse_static_axes(rank: usize, axes: &[i64]) -> bool {
    if rank <= 4 {
        return true;
    }
    let Ok(normalized) = onnx_runtime_ir::squeeze::normalize_axes(axes, rank) else {
        return false;
    };
    let mut reduced = vec![false; rank];
    for axis in normalized {
        reduced[axis] = true;
    }
    let mut groups = 0usize;
    let mut prev = None;
    for flag in reduced {
        if prev != Some(flag) {
            groups += 1;
            prev = Some(flag);
        }
    }
    groups <= 4
}

impl Reduction {
    pub(super) fn for_node(node: &Node, opset: u64) -> Option<Self> {
        if !node.is_default_domain() || node.outputs().len() != 1 {
            return None;
        }
        let scan_operation = match node.op_type.as_str() {
            "CumSum" => Some((Operation::CumSum, 11)),
            "CumProd" => Some((Operation::CumProd, 26)),
            _ => None,
        };
        if let Some((operation, minimum)) = scan_operation {
            if opset < minimum || !matches!(node.inputs(), [Some(_), Some(_)]) {
                return None;
            }
            let mut scan = Scan {
                exclusive: false,
                reverse: false,
            };
            for (key, value) in &node.attributes {
                let value = flag(value.as_int()?)?;
                match key.as_str() {
                    "exclusive" => scan.exclusive = value,
                    "reverse" => scan.reverse = value,
                    _ => return None,
                }
            }
            return Some(Self {
                operation,
                keep_dims: true,
                noop_empty_axes: false,
                axes: None,
                runtime_axes: true,
                spatial_only: false,
                scan: Some(scan),
            });
        }
        let spatial_only = matches!(
            node.op_type.as_str(),
            "GlobalAveragePool" | "GlobalMaxPool" | "GlobalLpPool"
        );
        if spatial_only {
            if !matches!(node.inputs(), [Some(_)]) {
                return None;
            }
            let operation = match node.op_type.as_str() {
                "GlobalAveragePool" if node.attributes.is_empty() => Operation::Mean,
                "GlobalMaxPool" if node.attributes.is_empty() => Operation::Max,
                "GlobalLpPool" => {
                    let power = match node.attr("p") {
                        None if node.attributes.is_empty() => 2,
                        Some(value) if node.attributes.len() == 1 => value.as_int()?,
                        _ => return None,
                    };
                    match power {
                        1 => Operation::L1,
                        2 => Operation::L2,
                        _ => return None,
                    }
                }
                _ => return None,
            };
            return Some(Self {
                operation,
                keep_dims: true,
                noop_empty_axes: false,
                axes: None,
                runtime_axes: false,
                spatial_only: true,
                scan: None,
            });
        }
        let operation = match node.op_type.as_str() {
            "ReduceSum" => Operation::Sum,
            "ReduceProd" => Operation::Product,
            "ReduceMax" => Operation::Max,
            "ReduceMin" => Operation::Min,
            "ReduceMean" => Operation::Mean,
            "ReduceL1" => Operation::L1,
            "ReduceL2" => Operation::L2,
            "ReduceSumSquare" => Operation::SumSquare,
            "ReduceLogSum" => Operation::LogSum,
            "ReduceLogSumExp" => Operation::LogSumExp,
            _ => return None,
        };
        let modern = opset
            >= if matches!(operation, Operation::Sum) {
                13
            } else {
                18
            };
        let runtime_axes = matches!(node.inputs(), [Some(_), Some(_)]);
        if !matches!(
            node.inputs(),
            [Some(_)] | [Some(_), None] | [Some(_), Some(_)]
        ) || (runtime_axes && !modern)
        {
            return None;
        }
        let mut keep_dims = true;
        let mut noop_empty_axes = false;
        let mut axes = None;
        for (name, value) in &node.attributes {
            match name.as_str() {
                "keepdims" => keep_dims = flag(value.as_int()?)?,
                "noop_with_empty_axes" if modern => noop_empty_axes = flag(value.as_int()?)?,
                "axes" if !modern => axes = Some(value.as_ints()?.to_vec()),
                _ => return None,
            }
        }
        Some(Self {
            operation,
            keep_dims,
            noop_empty_axes,
            axes,
            runtime_axes,
            spatial_only: false,
            scan: None,
        })
    }

    pub(crate) fn graph_primitive(&self) -> Option<crate::drift::builder::Reduction> {
        use crate::drift::builder::Reduction as Primitive;
        if self.spatial_only || self.scan.is_some() {
            return None;
        }
        Some(match self.operation {
            Operation::Sum => Primitive::Sum,
            Operation::Product => Primitive::Product,
            Operation::Max => Primitive::Max,
            Operation::Min => Primitive::Min,
            Operation::Mean => Primitive::Mean,
            _ => return None,
        })
    }

    pub(crate) fn graph_int64_scan(&self) -> bool {
        matches!(self.operation, Operation::CumSum) && self.scan.is_some()
    }

    pub(crate) fn graph_l2(&self) -> bool {
        !self.spatial_only && self.scan.is_none() && matches!(self.operation, Operation::L2)
    }

    pub(crate) fn is_noop_empty_axes(&self) -> bool {
        self.noop_empty_axes
    }

    pub(crate) fn emit_graph_int64_scan(
        &self,
        builder: &mut crate::drift::builder::Builder,
        input: &crate::drift::builder::Value,
        shape: &[usize],
        axis: i64,
    ) -> Result<crate::drift::builder::Value> {
        use crate::drift::builder::{Scalar, Tensor};
        let axis = onnx_runtime_ir::squeeze::normalize_axes(&[axis], shape.len())
            .map_err(EpError::KernelFailed)?[0];
        let scan = self
            .scan
            .filter(|_| self.graph_int64_scan())
            .ok_or_else(|| {
                EpError::KernelFailed("whole-graph INT64 scan requires CumSum".into())
            })?;
        let (port, grid, stages) = lowering::scan_int64_sources(shape, axis, scan)?;
        let original = input.shape();
        let descriptor = Tensor::new(port, Scalar::I32)?;
        let mut value = builder.reshape(input, port)?;
        for shader in stages {
            // SAFETY: the shared scan bounds both packed-word accesses by the
            // validated axis extent and emits a separate value at each stage.
            let result = unsafe {
                builder.shader(
                    &shader,
                    &[(c"source", &value)],
                    &[(c"output", descriptor)],
                    Some(grid.map(|n| n as u32)),
                    None,
                )
            }?;
            value = result[0].clone();
        }
        builder.reshape(&value, original)
    }

    pub(crate) fn graph_int64_extreme(&self) -> bool {
        matches!(self.operation, Operation::Min | Operation::Max)
    }

    pub(crate) fn emit_graph_int64(
        &self,
        builder: &mut crate::drift::builder::Builder,
        input: &crate::drift::builder::Value,
        input_shape: &[usize],
        output_shape: &[usize],
        mask: u32,
    ) -> Result<crate::drift::builder::Value> {
        use crate::drift::builder::{Scalar, Tensor};
        let (source, destination, grid, shader) = lowering::extreme_int64_source(
            input_shape,
            output_shape,
            mask,
            matches!(self.operation, Operation::Max),
        )?;
        let input = builder.reshape(input, source)?;
        // SAFETY: source and destination flatten the validated paired INT64 geometry;
        // the reduction shader visits only the extents in the admitted mask.
        let result = unsafe {
            builder.shader(
                &shader,
                &[(c"source", &input)],
                &[(c"output", Tensor::new(destination, Scalar::I32)?)],
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?;
        Ok(result[0].clone())
    }

    pub(crate) fn graph_axes_collapsed(
        &self,
        input: &[usize],
        axes: Option<&[i64]>,
    ) -> Result<(u32, Vec<usize>, Vec<usize>)> {
        let axes = axes.or(self.axes.as_deref()).unwrap_or_default();
        let ([mask, ..], shape, collapsed) = self.plan_with_collapsed(input, axes)?;
        Ok((mask as u32, shape, collapsed))
    }

    pub(super) fn supports(&self, shapes: &[Shape], types: &[DataType]) -> bool {
        if self.scan.is_some() {
            return matches!((shapes, types),
                ([data, axis], [dtype, DataType::Int32 | DataType::Int64])
                    if (1..=4).contains(&data.len()) && axis.is_empty()
                        && (*dtype == DataType::Float32
                            || (*dtype == DataType::Int64 && matches!(self.operation, Operation::CumSum))));
        }
        let ([input, tail @ ..], [dtype, axis_types @ ..]) = (shapes, types) else {
            return false;
        };
        let high_rank_collapsible = input.len() > 4
            && *dtype == DataType::Float32
            && !self.spatial_only
            && (if self.runtime_axes {
                matches!(tail, [axes] if axes.len() == 1 && axes[0].as_static() == Some(1))
            } else {
                self.axes
                    .as_ref()
                    .is_none_or(|axes| can_collapse_static_axes(input.len(), axes))
            });
        if (input.len() > 4 && !high_rank_collapsible)
            || (self.spatial_only && input.len() < 3)
            || (*dtype != DataType::Float32
                && !(*dtype == DataType::Int64
                    && !self.spatial_only
                    && matches!(self.operation, Operation::Max | Operation::Min)))
        {
            return false;
        }
        if self.runtime_axes {
            matches!(tail, [axes] if axes.len() == 1 && axes[0].as_static().is_none_or(|count| count <= input.len()))
                && axis_types == [DataType::Int64]
        } else {
            tail.len() <= 1
                && self.axes.as_ref().is_none_or(|axes| {
                    onnx_runtime_ir::squeeze::normalize_axes(axes, input.len()).is_ok()
                })
        }
    }

    #[cfg(test)]
    fn plan(&self, input: &[usize], axes: &[i64]) -> Result<([i32; 4], Vec<usize>)> {
        let (geometry, output, _) = self.plan_with_collapsed(input, axes)?;
        Ok((geometry, output))
    }

    fn plan_with_collapsed(
        &self,
        input: &[usize],
        axes: &[i64],
    ) -> Result<([i32; 4], Vec<usize>, Vec<usize>)> {
        if let Some(scan) = self.scan {
            let product = matches!(self.operation, Operation::CumProd);
            let op = if product { "CumProd" } else { "CumSum" };
            let [axis] = axes else {
                return Err(EpError::KernelFailed(format!(
                    "ML Drift {op} requires one axis"
                )));
            };
            let axis = if product {
                onnx_runtime_ir::opset26::cum_prod_axis(*axis, input.len())
            } else {
                onnx_runtime_ir::squeeze::normalize_axes(&[*axis], input.len()).map(|axes| axes[0])
            }
            .map_err(|error| EpError::KernelFailed(format!("ML Drift {op}: {error}")))?;
            if scan.exclusive && !product && !input.contains(&0) {
                let mut padded = input.to_vec();
                padded[axis] = padded[axis].checked_add(1).ok_or_else(|| {
                    EpError::KernelFailed("ML Drift CumSum axis is too large".into())
                })?;
                if bhwc(&padded).is_none() {
                    return Err(EpError::KernelFailed(
                        "ML Drift CumSum padded dimensions exceed GPU index capacity".into(),
                    ));
                }
            }
            return Ok((
                [
                    (axis + 4 - input.len()) as i32,
                    i32::from(scan.exclusive),
                    i32::from(scan.reverse),
                    0,
                ],
                input.to_vec(),
                input.to_vec(),
            ));
        }
        let mut reduced = vec![false; input.len()];
        let noop = axes.is_empty() && self.noop_empty_axes;
        if self.spatial_only {
            let spatial = reduced
                .get_mut(2..)
                .filter(|dims| !dims.is_empty())
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "ML Drift global pooling needs an NCHW or NCW input".into(),
                    )
                })?;
            spatial.fill(true);
        } else if axes.is_empty() {
            reduced.fill(!noop);
        } else {
            for axis in
                onnx_runtime_ir::squeeze::normalize_axes(axes, input.len()).map_err(|error| {
                    EpError::KernelFailed(format!("ML Drift reduction axes: {error}"))
                })?
            {
                reduced[axis] = true;
            }
        }
        let (collapsed_input, collapsed_reduced) = collapse_reduction_axes(input, &reduced)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift reduction cannot collapse rank-{} shape {input:?} to <=4 contiguous groups",
                    input.len()
                ))
            })?;
        let mask = collapsed_reduced
            .iter()
            .enumerate()
            .fold(0, |mask, (axis, &reduce)| {
                mask | (i32::from(reduce) << (4 - collapsed_input.len() + axis))
            });
        let output = input
            .iter()
            .zip(reduced)
            .filter_map(|(&extent, reduce)| {
                if reduce {
                    self.keep_dims.then_some(1)
                } else {
                    Some(extent)
                }
            })
            .collect();
        Ok(([mask, i32::from(noop), 0, 0], output, collapsed_input))
    }

    pub(super) fn compile(
        self,
        backend: Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        if shapes.is_empty() {
            return Err(EpError::KernelFailed(
                "ML Drift reduction requires input data".into(),
            ));
        }
        Ok(Box::new(ReductionKernel {
            backend,
            spec: self,
            graph: Mutex::new(None),
        }))
    }
}

fn flag(value: i64) -> Option<bool> {
    match value {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

type CompiledReduction = ([i32; 4], Vec<usize>, DataType, DeviceGraph);

struct ReductionKernel {
    backend: Arc<Backend>,
    spec: Reduction,
    graph: Mutex<Option<CompiledReduction>>,
}

impl Kernel for ReductionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let dense = |value: &TensorView| {
            value.device.device_type.is_host_accessible()
                && value.is_contiguous()
                && !value.is_absent()
        };
        let invalid = || {
            EpError::KernelFailed(
                "ML Drift reduction requires dense host data and compatible integer axes".into(),
            )
        };
        let axis;
        let (input, axes) = if self.spec.scan.is_some() {
            let [input, axis_input] = inputs else {
                return Err(invalid());
            };
            if !dense(axis_input) || !axis_input.shape.is_empty() {
                return Err(invalid());
            }
            axis = match axis_input.dtype {
                DataType::Int32 => {
                    let pointer = axis_input.data_ptr::<i32>();
                    if pointer.is_null() || !pointer.is_aligned() {
                        return Err(invalid());
                    }
                    // SAFETY: the validated axis tensor addresses a single INT32 element.
                    [i64::from(unsafe { pointer.read() })]
                }
                DataType::Int64 => {
                    let pointer = axis_input.data_ptr::<i64>();
                    if pointer.is_null() || !pointer.is_aligned() {
                        return Err(invalid());
                    }
                    // SAFETY: the validated axis tensor addresses a single INT64 element.
                    [unsafe { pointer.read() }]
                }
                _ => return Err(invalid()),
            };
            (input, axis.as_slice())
        } else {
            match (self.spec.runtime_axes, inputs) {
                (true, [input, axes]) if dense(axes) && axes.dtype == DataType::Int64 => {
                    let &[count] = axes.shape else {
                        return Err(invalid());
                    };
                    if count > input.shape.len() {
                        return Err(invalid());
                    }
                    axes.validate()?;
                    let pointer = axes.data_ptr::<i64>();
                    let values = if count == 0 {
                        &[][..]
                    } else if pointer.is_null() || !pointer.is_aligned() {
                        return Err(invalid());
                    } else {
                        // SAFETY: the validated dense axes tensor has exactly count INT64 entries.
                        unsafe { std::slice::from_raw_parts(pointer, count) }
                    };
                    (input, values)
                }
                (false, [input]) => (input, self.spec.axes.as_deref().unwrap_or_default()),
                (false, [input, optional]) if optional.is_absent() => {
                    (input, self.spec.axes.as_deref().unwrap_or_default())
                }
                _ => return Err(invalid()),
            }
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let integer_scan =
            input.dtype == DataType::Int64 && matches!(self.spec.operation, Operation::CumSum);
        let integer_extreme = input.dtype == DataType::Int64
            && matches!(self.spec.operation, Operation::Max | Operation::Min)
            && !self.spec.spatial_only;
        if !dense(input)
            || !(input.dtype == DataType::Float32 || integer_scan || integer_extreme)
            || (input.shape.len() > 4
                && (self.spec.scan.is_some()
                    || input.dtype != DataType::Float32
                    || self.spec.spatial_only))
            || (self.spec.scan.is_some() && input.shape.is_empty())
        {
            return Err(invalid());
        }
        let (geometry, expected, collapsed_input) =
            self.spec.plan_with_collapsed(input.shape, axes)?;
        if output.dtype != input.dtype
            || output.shape != expected
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift reduction output must be dense {:?} with shape {expected:?}, got {:?}",
                input.dtype, output.shape
            )));
        }
        input.validate()?;
        output.validate()?;
        if expected.contains(&0) {
            return Ok(());
        }
        if input.shape.contains(&0) {
            return fill_empty(self.spec.operation, output);
        }
        let source = input.data_ptr::<u32>();
        let destination = output.data_ptr_mut::<u32>();
        if source.is_null()
            || !source.is_aligned()
            || destination.is_null()
            || !destination.is_aligned()
        {
            return Err(invalid());
        }
        let mut error = [0; 1024];
        let mut cache = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift reduction graph lock was poisoned".into())
        })?;
        if !cache.as_ref().is_some_and(|(cached, shape, dtype, _)| {
            *cached == geometry && shape == input.shape && *dtype == input.dtype
        }) {
            let handle = if integer_scan {
                lowering::scan_int64(
                    &self.backend.builder_api,
                    input.shape,
                    geometry[0] as usize + input.shape.len() - 4,
                    self.spec.scan.ok_or_else(invalid)?,
                )?
            } else if integer_extreme {
                lowering::extreme_int64(
                    &self.backend.builder_api,
                    input.shape,
                    &expected,
                    geometry[0] as u32,
                    matches!(self.spec.operation, Operation::Max),
                )?
            } else {
                let input = bhwc(&collapsed_input).ok_or_else(invalid)?;
                if let Some(scan) = self.spec.scan {
                    lowering::scan(
                        &self.backend.builder_api,
                        input,
                        geometry[0] as usize,
                        scan,
                        matches!(self.spec.operation, Operation::CumProd),
                    )?
                } else {
                    lowering::compile(
                        &self.backend.builder_api,
                        self.spec.operation,
                        input,
                        geometry[0] as u32,
                        geometry[1] != 0,
                    )?
                }
            };
            *cache = Some((
                geometry,
                input.shape.to_vec(),
                input.dtype,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, _, _, graph) = cache.as_ref().ok_or_else(invalid)?;
        // SAFETY: both buffers match the compiled graph and remain live through the synchronous call.
        let status = unsafe {
            graph
                .handle
                .run(&[source.cast()], &[destination.cast()], &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute reduction", &error));
        }
        Ok(())
    }
}

fn fill_empty(operation: Operation, output: &mut TensorMut<'_>) -> Result<()> {
    let count = checked_numel(output.shape).ok_or_else(|| {
        EpError::KernelFailed("ML Drift empty reduction output extent overflow".into())
    })?;
    let word = match (output.dtype, operation) {
        (DataType::Int64, Operation::Max) => i64::MIN.to_le_bytes(),
        (DataType::Int64, Operation::Min) => i64::MAX.to_le_bytes(),
        _ => {
            let value = match operation {
                Operation::Product => 1.0,
                Operation::Max | Operation::LogSum | Operation::LogSumExp => f32::NEG_INFINITY,
                Operation::Min => f32::INFINITY,
                Operation::Mean => f32::NAN,
                _ => 0.0,
            };
            let bytes = value.to_le_bytes();
            [bytes[0], bytes[1], bytes[2], bytes[3], 0, 0, 0, 0]
        }
    };
    let width = output.dtype.byte_size();
    // SAFETY: the caller checked the nonempty dense host output and its exact dtype.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<u8>(), count * width) };
    for value in bytes.chunks_exact_mut(width) {
        value.copy_from_slice(&word[..width]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, NodeId, ValueId};

    #[test]
    fn high_rank_reduction_collapses_contiguous_axes_and_rejects_alternating() {
        use onnx_runtime_ir::{Dim, SymbolId, static_shape};

        // Rank-5 ReduceL2 with runtime 1-axis input (3D video VAE GroupNorm/RMSNorm).
        let node = Node::new(
            NodeId(0),
            "ReduceL2",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        let spec = Reduction::for_node(&node, 24).expect("ReduceL2 opset 24");
        let dyn_5d = vec![
            Dim::Static(1),
            Dim::Static(128),
            Dim::Symbolic(SymbolId(0)),
            Dim::Symbolic(SymbolId(1)),
            Dim::Symbolic(SymbolId(2)),
        ];
        assert!(spec.supports(
            &[dyn_5d, static_shape([1])],
            &[DataType::Float32, DataType::Int64]
        ));
        let (geom, out, collapsed) = spec
            .plan_with_collapsed(&[1, 128, 3, 16, 16], &[1])
            .expect("rank-5 single-axis reduction collapses to rank 3");
        assert_eq!(collapsed, vec![1, 128, 768]);
        assert_eq!(out, vec![1, 1, 3, 16, 16]);
        assert_eq!(geom[0], 1 << 2);

        // Alternating 5D axes [0, 2, 4] produce 5 contiguous groups -> cannot collapse to <= 4.
        assert!(
            spec.plan_with_collapsed(&[2, 3, 4, 5, 6], &[0, 2, 4])
                .is_err()
        );
    }

    #[test]
    fn axes_inputs_respect_schema_and_empty_axes_semantics() {
        for (op, since) in [("ReduceSum", 13), ("ReduceMean", 18)] {
            let mut node = Node::new(
                NodeId(0),
                op,
                vec![Some(ValueId(0)), Some(ValueId(1))],
                vec![ValueId(2)],
            );
            node.attributes.insert("keepdims".into(), Attribute::Int(0));
            assert!(Reduction::for_node(&node, since - 1).is_none());
            let ordinary = Reduction::for_node(&node, since).unwrap();
            assert_eq!(
                ordinary.plan(&[2, 3], &[]).unwrap(),
                ([12, 0, 0, 0], vec![])
            );
            assert_eq!(
                ordinary.plan(&[2, 3], &[-1]).unwrap(),
                ([8, 0, 0, 0], vec![2])
            );
            assert!(ordinary.plan(&[2, 3], &[0, -2]).is_err());
            node.attributes
                .insert("noop_with_empty_axes".into(), Attribute::Int(1));
            let noop = Reduction::for_node(&node, since).unwrap();
            assert_eq!(noop.plan(&[2, 3], &[]).unwrap(), ([0, 1, 0, 0], vec![2, 3]));
        }
    }
}
