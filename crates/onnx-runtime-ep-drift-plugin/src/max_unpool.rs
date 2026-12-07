//! Deterministic, bit-preserving MaxUnpool.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Node, max_unpool as rules};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(i32, i32, i32, i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn prepare(
    node: &Node,
    opset: u64,
    rank: usize,
    backend: Arc<Backend>,
) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(MaxUnpool {
        geometry: rules::Geometry::from_node(node, rank).map_err(EpError::KernelFailed)?,
        opset,
        backend,
        graph: Mutex::new(None),
    }))
}

struct MaxUnpool {
    geometry: rules::Geometry,
    opset: u64,
    backend: Arc<Backend>,
    graph: Mutex<Option<([i32; 4], DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift MaxUnpool: {reason}"))
}

impl Kernel for MaxUnpool {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([data, indices, rest @ ..], [output]) = (inputs, outputs) else {
            return Err(failure(
                "expected X, I, optional output_shape and one output",
            ));
        };
        if rest.len() > 1
            || data.is_absent()
            || indices.is_absent()
            || output.is_absent()
            || inputs
                .iter()
                .filter(|input| !input.is_absent())
                .any(|input| !input.is_contiguous() || !input.device.is_host_accessible())
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "expected dense host data, indices, shape controls and output",
            ));
        }
        let width = rules::element_bytes(self.opset, data.dtype).map_err(EpError::KernelFailed)?;
        rules::validate_i64("I", indices.dtype).map_err(EpError::KernelFailed)?;
        rules::validate_indices_shape(data.shape, indices.shape).map_err(EpError::KernelFailed)?;
        for input in inputs.iter().filter(|input| !input.is_absent()) {
            input.validate()?;
        }
        output.validate()?;
        let explicit = rest
            .first()
            .filter(|input| !input.is_absent())
            .map(|input| {
                rules::validate_i64("output_shape", input.dtype).map_err(EpError::KernelFailed)?;
                rules::validate_control_shape(data.shape.len(), input.shape)
                    .map_err(EpError::KernelFailed)?;
                // SAFETY: the validated dense control holds one INT64 per input dimension.
                Ok::<_, EpError>(
                    (0..data.shape.len())
                        .map(|i| unsafe { input.data_ptr::<i64>().add(i).read_unaligned() })
                        .collect::<Vec<_>>(),
                )
            })
            .transpose()?;
        let expected = self
            .geometry
            .output_shape(data.shape, explicit.as_deref())
            .map_err(EpError::KernelFailed)?;
        if output.shape != expected || output.dtype != data.dtype {
            return Err(failure(format_args!(
                "output is {:?} {:?}; expected {:?} {expected:?}",
                output.dtype, output.shape, data.dtype
            )));
        }
        let bytes_in =
            rules::checked_bytes("X", data.shape, width).map_err(EpError::KernelFailed)?;
        let bytes_out =
            rules::checked_bytes("output", &expected, width).map_err(EpError::KernelFailed)?;
        let inputs_count = bytes_in / width;
        let outputs_count = bytes_out / width;
        let source_words = bytes_in.div_ceil(4).max(1);
        let destination_words = bytes_out.div_ceil(4);
        let bound = (i32::MAX - 3) as usize;
        if [inputs_count, outputs_count, source_words, destination_words]
            .iter()
            .any(|&n| n > bound)
        {
            return Err(failure(
                "element or storage word count exceeds the GPU index range",
            ));
        }
        if outputs_count == 0 && inputs_count == 0 {
            return Ok(());
        }
        let mut lookup = Vec::new();
        lookup.try_reserve_exact(outputs_count).map_err(|error| {
            failure(format_args!(
                "cannot allocate index table for {outputs_count} output elements: {error}"
            ))
        })?;
        lookup.resize(outputs_count, -1i32);
        for source in 0..inputs_count {
            // SAFETY: I is dense INT64 with the validated shape of X.
            let index = unsafe { indices.data_ptr::<i64>().add(source).read_unaligned() };
            let target = usize::try_from(index).ok().filter(|&index| index < outputs_count)
                .ok_or_else(|| failure(format_args!("I[{source}]={index} is outside [0, {outputs_count}); supply flat output indices")))?;
            lookup[target] = source as i32;
        }

        let key = [
            source_words as i32,
            destination_words as i32,
            outputs_count as i32,
            width as i32,
        ];
        let mut lock = self
            .graph
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match lock.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                // SAFETY: storage words, logical elements and width were checked above.
                let handle = unsafe {
                    (self.backend.compile_max_unpool)(
                        key[0],
                        key[1],
                        key[2],
                        key[3],
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &lock
                    .insert((
                        key,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile MaxUnpool", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let mut staged_input = Vec::<u32>::new();
        let source = if bytes_in == 0 || bytes_in % 4 != 0 || !data.data_ptr::<u32>().is_aligned() {
            staged_input.resize(source_words, 0);
            if bytes_in != 0 {
                // SAFETY: the staging allocation contains the complete logical byte range.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.data_ptr::<u8>(),
                        staged_input.as_mut_ptr().cast(),
                        bytes_in,
                    );
                }
            }
            staged_input.as_ptr()
        } else {
            data.data_ptr::<u32>()
        };
        let output_ptr = output.data_ptr_mut::<u32>();
        let mut staged_output = Vec::<u32>::new();
        let destination = if bytes_out % 4 != 0 || !output_ptr.is_aligned() {
            staged_output.resize(destination_words, 0);
            staged_output.as_mut_ptr()
        } else {
            output_ptr
        };
        // SAFETY: both storage buffers and the index table span the compiled ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [source.cast(), lookup.as_ptr().cast()].as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute MaxUnpool", &error));
        }
        if !staged_output.is_empty() {
            // SAFETY: copy only logical bytes; the final half word may be padding.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    staged_output.as_ptr().cast::<u8>(),
                    output_ptr.cast(),
                    bytes_out,
                );
            }
        }
        Ok(())
    }
}
