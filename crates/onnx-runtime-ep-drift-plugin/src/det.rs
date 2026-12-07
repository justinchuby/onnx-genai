//! Batched FP16 and FP32 determinant with partial pivoting on the GPU.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView, det};
use onnx_runtime_ir::DataType;

use super::{Backend, DeviceGraph, diagnostic, word_buffer::with_word_buffers};

pub(super) type Compile = unsafe extern "C" fn(i32, i32, i32, *mut c_char, usize) -> *mut c_void;

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(super) enum Storage {
    F32,
    F16,
}

impl Storage {
    pub(super) fn from_dtype(dtype: DataType) -> Option<Self> {
        match dtype {
            DataType::Float32 => Some(Self::F32),
            DataType::Float16 => Some(Self::F16),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PlanKey {
    batch: i32,
    order: i32,
    storage: Storage,
}

pub(super) fn prepare(backend: Arc<Backend>, opset: i64) -> Box<dyn Kernel> {
    Box::new(DetKernel {
        backend,
        opset,
        compiled: Mutex::new(None),
    })
}

struct DetKernel {
    backend: Arc<Backend>,
    opset: i64,
    compiled: Mutex<Option<(PlanKey, DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift Det: {reason}"))
}

pub(super) fn checked_geometry(geometry: det::Geometry) -> Result<(i32, i32)> {
    if geometry.batch == 0 {
        return Ok((0, 0));
    }
    // ML Drift addresses tensors in four-element slices using signed indices.
    let max_elements = (i32::MAX - 3) as usize;
    if geometry.batch > max_elements / 4 || geometry.batch * geometry.matrix_elements > max_elements
    {
        return Err(failure(format_args!(
            "{} matrices of order {} exceed GPU addressing limits; reduce the batch size or matrix order",
            geometry.batch, geometry.order
        )));
    }
    Ok((geometry.batch as i32, geometry.order as i32))
}

impl Kernel for DetKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let (batch, order) = checked_geometry(det::validate(inputs, outputs, self.opset)?)?;
        let input = &inputs[0];
        let output = &mut outputs[0];
        let storage = Storage::from_dtype(input.dtype).ok_or_else(|| {
            failure(format_args!(
                "expected FP16 or FP32 input, got {:?}",
                input.dtype
            ))
        })?;
        if input.is_absent()
            || output.is_absent()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
            || !input.is_contiguous()
            || !output.is_contiguous()
        {
            return Err(failure("expected dense host-accessible input and output"));
        }
        input.validate()?;
        output.validate()?;
        if batch == 0 {
            return Ok(());
        }
        let key = PlanKey {
            batch,
            order,
            storage,
        };
        // SAFETY: validated host views have contiguous backing storage. Zero-order
        // graphs bind a placeholder instead of reading any bytes from the input.
        let source = if order == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) }
        };
        let output_bytes = output.byte_size();
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                // SAFETY: geometry was checked against the backend addressable range.
                let handle = unsafe {
                    (self.backend.compile_det)(
                        key.batch,
                        key.order,
                        key.storage as i32,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &compiled
                    .insert((
                        key,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile Det", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let run = |source: *const u32, destination: *mut u32| {
            // SAFETY: the packed buffers match the compiled ports for the synchronous call.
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
                return Err(diagnostic("execute Det", &error));
            }
            Ok(())
        };
        // SAFETY: the validated writable host view covers the dense result,
        // and the kernel contract gives it separate storage from the input.
        unsafe { with_word_buffers(source, output.data_ptr_mut::<u8>(), output_bytes, run) }
    }
}
