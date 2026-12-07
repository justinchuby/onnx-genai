//! Bit-preserving axis gather, with -1 selecting an all-zero output slot.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Result};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, i32, i32, *mut c_char, usize) -> *mut c_void;

pub(super) struct WordGather {
    backend: Arc<Backend>,
    graph: Mutex<Option<([i32; 5], DeviceGraph)>>,
}

impl WordGather {
    pub(super) fn new(backend: Arc<Backend>) -> Self {
        Self {
            backend,
            graph: Mutex::new(None),
        }
    }

    pub(super) fn run(
        &self,
        input: &[u8],
        output: &mut [u8],
        shape: [usize; 3],
        lookup: &[i32],
        width: usize,
    ) -> Result<()> {
        if output.is_empty() {
            return Ok(());
        }
        let failure =
            |reason: &str| EpError::KernelFailed(format!("ML Drift word gather: {reason}"));
        let [outer, rows, inner] = shape;
        let checked_count = |dims: [usize; 3]| -> Option<usize> {
            if dims.contains(&0) {
                return Some(0);
            }
            dims.into_iter()
                .try_fold(1usize, |count, extent| count.checked_mul(extent))
                .filter(|&count| count <= (i32::MAX - 3) as usize)
        };
        let input_count =
            checked_count(shape).ok_or_else(|| failure("input exceeds GPU indexing limits"))?;
        let output_count = checked_count([outer, lookup.len(), inner])
            .ok_or_else(|| failure("output exceeds GPU indexing limits"))?;
        let input_words = input.len().div_ceil(4).max(1);
        let output_words = output.len().div_ceil(4);
        let mut key = [0; 5];
        for (value, extent) in key
            .iter_mut()
            .zip([outer, rows, inner, lookup.len(), width])
        {
            *value =
                i32::try_from(extent).map_err(|_| failure("extent exceeds GPU indexing limits"))?;
        }
        if !matches!(width, 1 | 2 | 4 | 8)
            || input_count.checked_mul(width) != Some(input.len())
            || output_count.checked_mul(width) != Some(output.len())
            || input_words.max(output_words) > (i32::MAX - 3) as usize
            || lookup.iter().any(|&index| index < -1 || index >= key[1])
        {
            return Err(failure(
                "storage length, element width or row index does not match the GPU gather geometry",
            ));
        }

        let mut error = [0; 1024];
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                // SAFETY: the geometry and live diagnostic buffer meet the backend contract.
                let handle = unsafe {
                    (self.backend.compile_word_gather)(
                        key.as_ptr(),
                        key[3],
                        key[4],
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        key,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile word gather", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let mut staged_input = Vec::<u32>::new();
        let source = if input.is_empty()
            || input.len() % 4 != 0
            || !input.as_ptr().cast::<u32>().is_aligned()
        {
            staged_input.resize(input_words, 0);
            // SAFETY: staging holds every input byte, plus any tail padding.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    input.as_ptr(),
                    staged_input.as_mut_ptr().cast(),
                    input.len(),
                );
            }
            staged_input.as_ptr()
        } else {
            input.as_ptr().cast()
        };
        let mut staged_output = Vec::<u32>::new();
        let destination =
            if output.len() % 4 != 0 || !output.as_mut_ptr().cast::<u32>().is_aligned() {
                staged_output.resize(output_words, 0);
                staged_output.as_mut_ptr()
            } else {
                output.as_mut_ptr().cast()
            };
        // SAFETY: buffers span the compiled ports and stay live through synchronous completion.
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
            return Err(diagnostic("execute word gather", &error));
        }
        if !staged_output.is_empty() {
            // SAFETY: both buffers span the logical output byte range.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    staged_output.as_ptr().cast::<u8>(),
                    output.as_mut_ptr(),
                    output.len(),
                );
            }
        }
        Ok(())
    }
}
