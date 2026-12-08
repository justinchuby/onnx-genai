use std::{
    ffi::{c_char, c_void},
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph, bhwc, diagnostic, validate_disjoint_buffers,
    word_buffer::with_word_buffers,
};

pub(super) type CompilePackedMean =
    unsafe extern "C" fn(*const i32, *const i32, *mut c_char, usize) -> *mut c_void;

#[derive(Clone, Copy)]
#[repr(u32)]
enum Operation {
    Sum = 3,
    Product = 4,
    Max = 5,
    Min = 6,
    Mean = 7,
    L1 = 8,
    L2 = 9,
    SumSquare = 10,
    LogSum = 11,
    LogSumExp = 12,
    CumSum = 13,
    CumProd = 19,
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

impl Reduction {
    pub(super) fn for_node(node: &Node, opset: u64) -> Option<Self> {
        if !node.is_default_domain() || node.outputs.len() != 1 {
            return None;
        }
        let scan_operation = match node.op_type.as_str() {
            "CumSum" => Some((Operation::CumSum, 11)),
            "CumProd" => Some((Operation::CumProd, 26)),
            _ => None,
        };
        if let Some((operation, minimum)) = scan_operation {
            if opset < minimum || !matches!(node.inputs.as_slice(), [Some(_), Some(_)]) {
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
            if !matches!(node.inputs.as_slice(), [Some(_)]) {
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
        let runtime_axes = matches!(node.inputs.as_slice(), [Some(_), Some(_)]);
        if !matches!(
            node.inputs.as_slice(),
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

    pub(super) fn supports(&self, shapes: &[Vec<usize>], types: &[DataType]) -> bool {
        if self.scan.is_some() {
            return matches!((shapes, types),
                ([data, axis], [DataType::Float32, DataType::Int32 | DataType::Int64])
                if !data.is_empty() && bhwc(data).is_some() && axis.is_empty());
        }
        match (self.runtime_axes, shapes, types) {
            (true, [input, axes], [data, DataType::Int64]) if self.supports_data(*data) => {
                bhwc(input).is_some() && matches!(axes.as_slice(), [count] if *count <= input.len())
            }
            (false, [input], [data]) if self.supports_data(*data) => {
                bhwc(input).is_some()
                    && self
                        .plan(input, self.axes.as_deref().unwrap_or_default())
                        .is_ok()
            }
            _ => false,
        }
    }

    fn supports_data(&self, dtype: DataType) -> bool {
        dtype == DataType::Float32
            || (dtype == DataType::Float16
                && cfg!(target_endian = "little")
                && self.scan.is_none()
                && matches!(self.operation, Operation::Mean))
    }

    fn plan(&self, input: &[usize], axes: &[i64]) -> Result<([i32; 4], Vec<usize>)> {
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
            if scan.exclusive && !product {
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
        let mask = reduced.iter().enumerate().fold(0, |mask, (axis, &reduce)| {
            mask | (i32::from(reduce) << (4 - input.len() + axis))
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
        Ok(([mask, i32::from(noop), 0, 0], output))
    }

    pub(super) fn compile(
        self,
        backend: Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let input_shape = shapes
            .first()
            .filter(|shape| bhwc(shape).is_some())
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift reduction input shape is unsupported: {shapes:?}"
                ))
            })?;
        let axes_count = if self.runtime_axes && self.scan.is_none() {
            let [_, axes] = shapes else {
                return Err(EpError::KernelFailed(
                    "ML Drift reduction requires a rank-one axes tensor".into(),
                ));
            };
            let [count] = axes.as_slice() else {
                return Err(EpError::KernelFailed(
                    "ML Drift reduction requires a rank-one axes tensor".into(),
                ));
            };
            Some(*count)
        } else {
            None
        };
        Ok(Box::new(ReductionKernel {
            backend,
            spec: self,
            input_shape: input_shape.clone(),
            axes_count,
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

struct ReductionKernel {
    backend: Arc<Backend>,
    spec: Reduction,
    input_shape: Vec<usize>,
    axes_count: Option<usize>,
    graph: Mutex<Option<([i32; 4], DataType, DeviceGraph)>>,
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
                "ML Drift reduction requires dense host FP32 data or FP16 mean data with valid axes; use compatible tensors or enable CPU fallback".into(),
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
            match (self.axes_count, inputs) {
                (Some(count), [input, axes])
                    if dense(axes) && axes.dtype == DataType::Int64 && axes.shape == [count] =>
                {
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
                (None, [input]) => (input, self.spec.axes.as_deref().unwrap_or_default()),
                _ => return Err(invalid()),
            }
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        if !dense(input) || !self.spec.supports_data(input.dtype) || input.shape != self.input_shape
        {
            return Err(invalid());
        }
        let (geometry, expected) = self.spec.plan(&self.input_shape, axes)?;
        if output.dtype != input.dtype
            || output.shape != expected
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift reduction output must be dense {:?} with shape {expected:?}, got {:?} {:?}; use matching output metadata",
                input.dtype, output.dtype, output.shape
            )));
        }
        let source = input.data_ptr::<u8>();
        let destination = output.data_ptr_mut::<u8>();
        if source.is_null()
            || destination.is_null()
            || (input.dtype == DataType::Float32
                && (!source.cast::<f32>().is_aligned() || !destination.cast::<f32>().is_aligned()))
        {
            return Err(invalid());
        }
        if input.dtype == DataType::Float16 {
            input.validate()?;
            output.validate()?;
            validate_disjoint_buffers(
                "FP16 ReduceMean",
                source,
                input.byte_size(),
                destination,
                output.byte_size(),
            )?;
        }
        let mut error = [0; 1024];
        let mut cache = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift reduction graph lock was poisoned".into())
        })?;
        if !cache
            .as_ref()
            .is_some_and(|(cached, dtype, _)| *cached == geometry && *dtype == input.dtype)
        {
            let input = bhwc(&self.input_shape).ok_or_else(invalid)?;
            // SAFETY: both arrays contain the four validated native descriptor words.
            let handle = unsafe {
                if output.dtype == DataType::Float16 {
                    (self.backend.compile_packed_mean)(
                        input.as_ptr(),
                        geometry.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                } else {
                    (self.backend.compile_layout)(
                        self.spec.operation as u32,
                        input.as_ptr(),
                        geometry.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                }
            };
            *cache = Some((
                geometry,
                output.dtype,
                DeviceGraph {
                    handle: std::ptr::NonNull::new(handle)
                        .ok_or_else(|| diagnostic("compile reduction", &error))?,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, _, graph) = cache.as_ref().ok_or_else(invalid)?;
        if input.dtype == DataType::Float16 {
            // SAFETY: the validated host view spans the stated input bytes and
            // is disjoint from the writable output for the synchronous run.
            let bytes = unsafe { std::slice::from_raw_parts(source, input.byte_size()) };
            // SAFETY: the validated output is writable and disjoint from the input.
            unsafe {
                with_word_buffers(bytes, destination, output.byte_size(), |src, dst| {
                    let status = (graph.backend.run)(
                        graph.handle.as_ptr(),
                        [src.cast()].as_ptr(),
                        [dst.cast()].as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    );
                    if status != 0 {
                        return Err(diagnostic("execute FP16 ReduceMean", &error));
                    }
                    Ok(())
                })
            }
        } else {
            // SAFETY: both buffers match the compiled graph and remain live through the synchronous call.
            let status = unsafe {
                (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [source.cast()].as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if status != 0 {
                return Err(diagnostic("execute reduction", &error));
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, NodeId, ValueId};

    #[test]
    fn fp16_admission_is_limited_to_mean_reductions() {
        let shape = vec![2, 3, 5];
        let mean = Node::new(
            NodeId(0),
            "ReduceMean",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        let mean = Reduction::for_node(&mean, 18).unwrap();
        let shapes = [shape.clone(), vec![1]];
        assert!(mean.supports(&shapes, &[DataType::Float32, DataType::Int64]));
        assert_eq!(
            mean.supports(&shapes, &[DataType::Float16, DataType::Int64]),
            cfg!(target_endian = "little")
        );
        assert!(!mean.supports(&shapes, &[DataType::BFloat16, DataType::Int64]));
        assert!(!mean.supports(&shapes, &[DataType::Float16, DataType::Int32]));
        assert!(!mean.supports(
            &[vec![1, 1, 1, 1, 1], vec![1]],
            &[DataType::Float16, DataType::Int64]
        ));
        let sum = Node::new(
            NodeId(1),
            "ReduceSum",
            vec![Some(ValueId(0))],
            vec![ValueId(2)],
        );
        assert!(
            !Reduction::for_node(&sum, 18)
                .unwrap()
                .supports(&[shape], &[DataType::Float16])
        );
        let average = Node::new(
            NodeId(2),
            "GlobalAveragePool",
            vec![Some(ValueId(0))],
            vec![ValueId(2)],
        );
        assert_eq!(
            Reduction::for_node(&average, 18)
                .unwrap()
                .supports(&[vec![1, 2, 3, 5]], &[DataType::Float16]),
            cfg!(target_endian = "little")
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
