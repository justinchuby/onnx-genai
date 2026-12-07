//! Batched FP32 determinant with partial pivoting on the GPU.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView, det};
use onnx_runtime_ir::DataType;

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile = unsafe extern "C" fn(i32, i32, *mut c_char, usize) -> *mut c_void;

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
    compiled: Mutex<Option<((i32, i32), DeviceGraph)>>,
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
        if input.dtype != DataType::Float32
            || input.is_absent()
            || output.is_absent()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
            || !input.is_contiguous()
            || !output.is_contiguous()
        {
            return Err(failure(
                "expected dense host-accessible FP32 input and output",
            ));
        }
        input.validate()?;
        output.validate()?;
        if batch == 0 {
            return Ok(());
        }
        // The zero-order graph runs a GPU fill with one placeholder input word.
        let zero = 0.0f32;
        let source = if order == 0 {
            std::ptr::from_ref(&zero)
        } else {
            input.data_ptr::<f32>()
        };
        let destination = output.data_ptr_mut::<f32>();
        if !source.is_aligned() || !destination.is_aligned() {
            return Err(failure("FP32 input and output must be naturally aligned"));
        }
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((geometry, graph)) if *geometry == (batch, order) => graph,
            _ => {
                // SAFETY: geometry was checked against the backend addressable range.
                let handle = unsafe {
                    (self.backend.compile_det)(batch, order, error.as_mut_ptr(), error.len())
                };
                &compiled
                    .insert((
                        (batch, order),
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile Det", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: the live views match the compiled ports for the synchronous call.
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
    }
}
