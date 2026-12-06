//! Runtime Slice bounds specialize a cached ML Drift graph.

use super::{Backend, DriftKernel, bhwc, diagnostic};
use onnx_runtime_ep_api::slice::{SliceAxisPlan, slice_axes_steps, slice_plan};
use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};
use std::ffi::{c_char, c_void};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

pub(super) type CompileSlice = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *const i32,
    *const i32,
    *mut c_char,
    usize,
) -> *mut c_void;

pub(super) fn is_slice(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "Slice"
        && opset >= 10
        && matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_), ..])
        && node.inputs.len() <= 5
        && node.outputs.len() == 1
        && node.attributes.is_empty()
}

fn metadata(node: &Node, shapes: &[Vec<usize>]) -> Option<([i32; 4], usize)> {
    let [data, starts, ends, optional @ ..] = shapes else {
        return None;
    };
    let [count] = starts.as_slice() else {
        return None;
    };
    if shapes.len() != node.inputs.len()
        || data.is_empty()
        || *count > data.len()
        || starts != ends
        || node.inputs[3..]
            .iter()
            .zip(optional)
            .any(|(slot, shape)| slot.is_some() && shape != starts)
    {
        return None;
    }
    Some((bhwc(data)?, *count))
}

pub(super) fn supports(node: &Node, shapes: &[Vec<usize>], dtypes: &[DataType]) -> bool {
    metadata(node, shapes).is_some()
        && dtypes.len() == node.inputs.len()
        && dtypes[0] == DataType::Float32
        && node.inputs[1..]
            .iter()
            .zip(&dtypes[1..])
            .all(|(slot, &kind)| slot.is_none() || kind == DataType::Int64)
}

fn bounds<'a>(input: &TensorView<'a>, len: usize, label: &str) -> Result<&'a [i64]> {
    let data = input.data_ptr::<i64>();
    if input.dtype != DataType::Int64
        || input.shape != [len]
        || !input.device.device_type.is_host_accessible()
        || !input.is_contiguous()
        || input.is_absent()
        || (len != 0 && (data.is_null() || !data.is_aligned()))
    {
        return Err(EpError::KernelFailed(format!(
            "ML Drift Slice {label} requires a dense host INT64 vector of length {len}"
        )));
    }
    if len == 0 {
        return Ok(&[]);
    }
    // SAFETY: The validated contiguous INT64 view provides exactly len elements.
    Ok(unsafe { std::slice::from_raw_parts(data, len) })
}

pub(super) struct SliceKernel {
    backend: Arc<Backend>,
    input_dims: [i32; 4],
    input_shape: Vec<usize>,
    count: usize,
    compiled: Mutex<Option<(Vec<SliceAxisPlan>, DriftKernel)>>,
}

impl SliceKernel {
    pub(super) fn new(node: &Node, shapes: &[Vec<usize>], backend: Arc<Backend>) -> Result<Self> {
        let (input_dims, count) = metadata(node, shapes).ok_or_else(|| {
            EpError::KernelFailed(format!("ML Drift Slice cannot use input shapes {shapes:?}"))
        })?;
        Ok(Self {
            backend,
            input_dims,
            input_shape: shapes[0].clone(),
            count,
            compiled: Mutex::new(None),
        })
    }
}

impl Kernel for SliceKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [source, starts, ends, optional @ ..] = inputs else {
            return Err(EpError::KernelFailed(
                "ML Drift Slice requires data, starts, and ends".into(),
            ));
        };
        let starts = bounds(starts, self.count, "starts")?;
        let ends = bounds(ends, self.count, "ends")?;
        let read_optional = |position: usize, label: &str| {
            optional
                .get(position)
                .filter(|view| !view.is_absent())
                .map(|view| bounds(view, self.count, label))
                .transpose()
        };
        let (axes, steps) = slice_axes_steps(
            self.count,
            read_optional(0, "axes")?,
            read_optional(1, "steps")?,
        );
        let plan = slice_plan(&self.input_shape, starts, ends, &axes, &steps)?;
        let output_shape: Vec<_> = plan.iter().map(|axis| axis.count).collect();

        // A zero-element Slice produces no bytes and needs no device command.
        if output_shape.contains(&0) {
            let [output] = outputs else {
                return Err(EpError::KernelFailed(
                    "ML Drift Slice requires one output".into(),
                ));
            };
            if output.dtype == DataType::Float32
                && output.shape == output_shape
                && !output.is_absent()
                && source.dtype == DataType::Float32
                && source.shape == self.input_shape
                && !source.is_absent()
            {
                return Ok(());
            }
            return Err(EpError::KernelFailed(format!(
                "ML Drift Slice expected FP32 input {:?} and empty FP32 output {output_shape:?}",
                self.input_shape
            )));
        }

        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift Slice graph lock was poisoned".into()))?;
        if let Some((_, kernel)) = cache.as_ref().filter(|(old, _)| *old == plan) {
            return kernel.execute(&inputs[..1], outputs);
        }

        let mut starts = [0; 4];
        let mut steps = [1; 4];
        let mut counts = [1; 4];
        let padding = 4 - plan.len();
        for (axis, facts) in plan.iter().enumerate() {
            starts[axis + padding] = facts.start as i32;
            counts[axis + padding] = facts.count as i32;
            // A singleton never uses its step. For two or more elements,
            // every step fits inside the admitted source dimension.
            steps[axis + padding] = if facts.count == 1 {
                1
            } else {
                facts.step as i32
            };
        }
        let mut error = [0; 1024];
        // SAFETY: arrays describe four BHWC dimensions and contain in-range
        // first indices and distances from the shared ONNX geometry plan.
        let handle = unsafe {
            (self.backend.compile_slice)(
                self.input_dims.as_ptr(),
                starts.as_ptr(),
                steps.as_ptr(),
                counts.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let (_, kernel) = cache.insert((
            plan,
            DriftKernel {
                handle: NonNull::new(handle).ok_or_else(|| diagnostic("compile Slice", &error))?,
                output_shape,
                input_shapes: vec![self.input_shape.clone()],
                index_bound: None,
                backend: Arc::clone(&self.backend),
            },
        ));
        kernel.execute(&inputs[..1], outputs)
    }
}
