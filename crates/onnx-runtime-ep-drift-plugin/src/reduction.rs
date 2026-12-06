use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DeviceGraph, bhwc, diagnostic};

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
}

pub(super) struct Reduction {
    operation: Operation,
    keep_dims: bool,
    noop_empty_axes: bool,
    axes: Option<Vec<i64>>,
    runtime_axes: bool,
}

impl Reduction {
    pub(super) fn for_node(node: &Node, opset: u64) -> Option<Self> {
        if !node.is_default_domain() || node.outputs.len() != 1 {
            return None;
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
        })
    }

    pub(super) fn supports(&self, shapes: &[Vec<usize>], types: &[DataType]) -> bool {
        match (self.runtime_axes, shapes, types) {
            (true, [input, axes], [DataType::Float32, DataType::Int64]) => {
                bhwc(input).is_some() && matches!(axes.as_slice(), [count] if *count <= input.len())
            }
            (false, [input], [DataType::Float32]) => {
                bhwc(input).is_some()
                    && self
                        .plan(input, self.axes.as_deref().unwrap_or_default())
                        .is_ok()
            }
            _ => false,
        }
    }

    fn plan(&self, input: &[usize], axes: &[i64]) -> Result<([i32; 4], Vec<usize>)> {
        let mut reduced = vec![false; input.len()];
        let noop = axes.is_empty() && self.noop_empty_axes;
        if axes.is_empty() {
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
        let axes_count = if self.runtime_axes {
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
    graph: Mutex<Option<([i32; 4], DeviceGraph)>>,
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
                "ML Drift reduction requires dense host FP32 data and optional INT64 axes".into(),
            )
        };
        let (input, axes) = match (self.axes_count, inputs) {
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
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        if !dense(input) || input.dtype != DataType::Float32 || input.shape != self.input_shape {
            return Err(invalid());
        }
        let (geometry, expected) = self.spec.plan(&self.input_shape, axes)?;
        if output.dtype != DataType::Float32
            || output.shape != expected
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift reduction output must be dense FP32 with shape {expected:?}, got {:?}",
                output.shape
            )));
        }
        let source = input.data_ptr::<f32>();
        let destination = output.data_ptr_mut::<f32>();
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
        if !cache
            .as_ref()
            .is_some_and(|(cached, _)| *cached == geometry)
        {
            let input = bhwc(&self.input_shape).ok_or_else(invalid)?;
            // SAFETY: both arrays contain the four validated native descriptor words.
            let handle = unsafe {
                (self.backend.compile_layout)(
                    self.spec.operation as u32,
                    input.as_ptr(),
                    geometry.as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            *cache = Some((
                geometry,
                DeviceGraph {
                    handle: std::ptr::NonNull::new(handle)
                        .ok_or_else(|| diagnostic("compile reduction", &error))?,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cache.as_ref().ok_or_else(invalid)?;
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
