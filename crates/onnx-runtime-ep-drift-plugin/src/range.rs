//! Construction of a Range with a runtime scalar extent.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    range::{float32_len, integer_len},
};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile = unsafe extern "C" fn(i32, i32, *mut c_char, usize) -> *mut c_void;
type Geometry = [i32; 2];

pub(super) fn matches(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> bool {
    node.is_default_domain()
        && node.op_type == "Range"
        && opset >= 11
        && matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_)])
        && matches!(node.outputs.as_slice(), [Some(_)])
        && node.attributes.iter().all(|(name, value)| {
            opset >= 27 && name == "stash_type" && matches!(value.as_int(), Some(1 | 11))
        })
        && matches!(shapes, [start, limit, delta] if start.is_empty() && limit.is_empty() && delta.is_empty())
}

pub(super) fn supports(dtypes: &[DataType]) -> bool {
    cfg!(target_endian = "little")
        && matches!(dtypes, [start @ (DataType::Float32 | DataType::Int32 | DataType::Int64), limit, delta]
        if start == limit && limit == delta)
}

pub(super) fn prepare(backend: Arc<Backend>, host: Box<dyn Kernel>) -> Box<dyn Kernel> {
    Box::new(RangeKernel {
        backend,
        host,
        compiled: Mutex::new(None),
    })
}

struct RangeKernel {
    backend: Arc<Backend>,
    host: Box<dyn Kernel>,
    compiled: Mutex<Option<(Geometry, DeviceGraph)>>,
}

impl Kernel for RangeKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let failure = |reason: &str| EpError::KernelFailed(format!("ML Drift Range: {reason}"));
        let ([start, limit, delta], [output]) = (inputs, outputs) else {
            return Err(failure("expected three scalars and one output"));
        };
        if !supports(&[start.dtype, limit.dtype, delta.dtype])
            || inputs.iter().any(|input| {
                !input.shape.is_empty() || !input.device.is_host_accessible() || input.is_absent()
            })
            || output.dtype != start.dtype
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(failure(
                "expected matching host FP32, INT32 or INT64 scalars and a dense output",
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        let (count, mode, parameters) = if start.dtype == DataType::Float32 {
            let read = |input: &TensorView| {
                // SAFETY: each validated host scalar has its full element backing.
                unsafe { input.data_ptr::<f32>().read_unaligned() }
            };
            let (start, limit, delta) = (read(start), read(limit), read(delta));
            if !start.is_finite() || !limit.is_finite() || !delta.is_finite() {
                return Err(failure("start, limit and delta must be finite FP32 values"));
            }
            (
                float32_len(start, limit, delta),
                0,
                [start.to_bits(), 0, delta.to_bits(), 0],
            )
        } else {
            let wide = start.dtype == DataType::Int64;
            let read = |input: &TensorView| {
                // SAFETY: each validated host scalar has its full element backing.
                unsafe {
                    if wide {
                        input.data_ptr::<i64>().read_unaligned()
                    } else {
                        i64::from(input.data_ptr::<i32>().read_unaligned())
                    }
                }
            };
            let (start, limit, delta) = (read(start), read(limit), read(delta));
            (
                integer_len(start, limit, delta),
                if wide { 2 } else { 1 },
                [
                    start as u32,
                    (start >> 32) as u32,
                    delta as u32,
                    (delta >> 32) as u32,
                ],
            )
        };
        let count = count.map_err(|reason| EpError::KernelFailed(reason.into()))?;
        if output.shape != [count] {
            return Err(failure(&format!(
                "expected output shape [{count}], got {:?}",
                output.shape
            )));
        }
        output.validate()?;
        if count == 0 {
            return Ok(());
        }
        // Small integer sequences already have host scalar inputs and can
        // become shape or index metadata without a device round trip.
        const MAX_HOST_RANGE_ELEMENTS: usize = 1024;
        if mode != 0 && count <= MAX_HOST_RANGE_ELEMENTS {
            return self.host.execute(inputs, std::slice::from_mut(output));
        }
        let count = i32::try_from(count)
            .ok()
            .filter(|&count| count <= (i32::MAX - 3) / mode.max(1))
            .ok_or_else(|| failure("output exceeds GPU word capacity; use a shorter range"))?;
        let geometry = [count, mode];
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| failure("graph cache lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                // SAFETY: the word count fits the backend's signed indexing range.
                let handle = unsafe {
                    (self.backend.compile_range)(count, mode, error.as_mut_ptr(), error.len())
                };
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile Range", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: parameters and output match the compiled word layout.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [parameters.as_ptr().cast()].as_ptr(),
                [output.data_ptr_mut::<u8>().cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute Range", &error));
        }
        Ok(())
    }
}
