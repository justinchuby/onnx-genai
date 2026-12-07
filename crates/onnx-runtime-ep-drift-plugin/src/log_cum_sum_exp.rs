//! Stable inclusive GPU scans with FP32 accumulation for packed floats.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, checked_numel, standard_math::Math};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile =
    unsafe extern "C" fn(i32, i32, i32, i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "LogCumSumExp"
}

fn failure(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift LogCumSumExp: {detail}"))
}

fn operation(node: &Node, opset: u64, rank: usize) -> Result<Math> {
    if opset < 29
        || node.attributes.keys().any(|key| key != "axis")
        || !matches!(node.inputs.as_slice(), [Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
    {
        return Err(failure(
            "use opset 29 or later with one input, one output and an optional INT axis",
        ));
    }
    let op = Math::from_node(node).map_err(failure)?;
    op.axis(rank).map_err(failure)?;
    Ok(op)
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) fn validate(node: &Node, opset: u64, rank: usize, dtypes: &[DataType]) -> Result<()> {
    operation(node, opset, rank)?;
    if !matches!(dtypes, [dtype] if storage(*dtype).is_some()) {
        return Err(failure(
            "bind one FP32, FP16 or BF16 input for GPU accumulation",
        ));
    }
    Ok(())
}

pub(super) fn prepare(
    node: &Node,
    opset: u64,
    rank: usize,
    backend: Arc<Backend>,
) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(LogCumSumExp {
        op: operation(node, opset, rank)?,
        backend,
        compiled: Mutex::new(None),
    }))
}

#[derive(PartialEq, Eq)]
struct Geometry {
    elements: i32,
    axis_length: i32,
    inner: i32,
    storage: i32,
}

struct LogCumSumExp {
    op: Math,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Geometry, DeviceGraph)>>,
}

impl Kernel for LogCumSumExp {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(failure("bind one input and one output"));
        };
        let storage =
            storage(input.dtype).ok_or_else(|| failure("use FP32, FP16 or BF16 input"))?;
        if input.is_absent()
            || output.is_absent()
            || input.dtype != output.dtype
            || input.shape != output.shape
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "bind matching dense host-accessible input and output tensors",
            ));
        }
        let axis = self
            .op
            .axis(input.shape.len())
            .map_err(failure)?
            .ok_or_else(|| failure("scan axis is missing"))?;
        let count = input.validate()?;
        output.validate()?;
        if count == 0 {
            return Ok(());
        }
        let elements = i32::try_from(count)
            .ok()
            .filter(|&count| count <= i32::MAX - 3)
            .ok_or_else(|| failure("tensor size exceeds signed GPU indexing limits"))?;
        let inner = checked_numel(&input.shape[axis + 1..])
            .and_then(|count| i32::try_from(count).ok())
            .ok_or_else(|| failure("axis stride exceeds signed GPU indexing limits"))?;
        let geometry = Geometry {
            elements,
            axis_length: input.shape[axis] as i32,
            inner,
            storage,
        };

        let mut diagnostics = [0; 1024];
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned; recreate the Session"))?;
        let graph = match cache.as_ref() {
            Some((key, graph)) if *key == geometry => graph,
            _ => {
                // SAFETY: all geometry fits signed GPU indexing and diagnostics are writable.
                let handle = unsafe {
                    (self.backend.compile_log_cum_sum_exp)(
                        geometry.elements,
                        geometry.axis_length,
                        geometry.inner,
                        geometry.storage,
                        diagnostics.as_mut_ptr(),
                        diagnostics.len(),
                    )
                };
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile LogCumSumExp", &diagnostics))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: the nonempty dense source was validated and its borrow covers execution.
        let source = WordInput::new(unsafe {
            std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
        });
        // SAFETY: the writable output does not alias the input, and execution is synchronous.
        unsafe {
            with_word_output(
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |destination| {
                    let status = (graph.backend.run)(
                        graph.handle.as_ptr(),
                        [source.as_ptr().cast()].as_ptr(),
                        [destination.cast()].as_ptr(),
                        diagnostics.as_mut_ptr(),
                        diagnostics.len(),
                    );
                    if status != 0 {
                        return Err(diagnostic("execute LogCumSumExp", &diagnostics));
                    }
                    Ok(())
                },
            )
        }
    }
}
