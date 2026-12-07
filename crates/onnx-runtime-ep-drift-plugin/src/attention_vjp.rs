use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape, attention_vjp::AttentionVjp, onnax::ExportedAttentionOptions,
};

use super::{Backend, DeviceGraph, diagnostic, word_buffer::WordInput};

pub(super) fn config(node: &Node, opset: u64) -> Option<AttentionVjp> {
    (opset == 1)
        .then(|| AttentionVjp::from_node(node))
        .flatten()
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift AttentionVJP: {reason}"))
}

fn exported_options(node: &Node) -> Option<ExportedAttentionOptions> {
    ExportedAttentionOptions::from_plugin_tag(node.verified_function_specialization()?.get())
}

pub(super) fn admit(
    config: &AttentionVjp,
    node: &Node,
    shapes: &[Shape],
    dtypes: &[DataType],
) -> Result<()> {
    let Some((mask, tensors)) = shapes.split_last() else {
        return Err(failure("missing mask input"));
    };
    let mask_dtype = if config.mask == 2 {
        DataType::Float32
    } else {
        DataType::Bool
    };
    if shapes.len() != config.inputs()
        || dtypes.len() != config.inputs()
        || dtypes.last() != Some(&mask_dtype)
        || dtypes[..dtypes.len() - 1]
            .iter()
            .any(|&dtype| dtype != DataType::Float32)
        || !(1..=4).contains(&mask.len())
    {
        return Err(failure(
            "expected FP32 Q/K/V/Y/G and a rank-1..4 mask of the encoded type",
        ));
    }
    if let Some(rank) = exported_options(node).and_then(|options| options.mask_rank)
        && mask.len() != usize::from(rank)
    {
        return Err(failure(format_args!(
            "mask rank {} differs from the exported function's fixed Pad rank {rank}",
            mask.len()
        )));
    }
    for (slot, shape) in tensors.iter().enumerate() {
        let heads = if matches!(slot, 1 | 2) {
            config.key_heads
        } else {
            config.query_heads
        };
        let width = config.head_width;
        let eq = |i: usize, size| {
            shape
                .get(i)
                .is_some_and(|dim| dim.as_static().is_none_or(|n| n == size))
        };
        if shape.len() != config.rank
            || (config.rank == 3 && !eq(2, heads * width))
            || (config.rank == 4 && (!eq(1, heads) || !eq(3, width)))
        {
            return Err(failure(format_args!(
                "input {slot} rank or head geometry differs from the function name"
            )));
        }
    }
    Ok(())
}

pub(super) fn prepare(config: AttentionVjp, node: &Node, backend: Arc<Backend>) -> Box<dyn Kernel> {
    let exporter = exported_options(node);
    Box::new(Pullback {
        config,
        exporter,
        backend,
        cached: Mutex::new(None),
    })
}

struct Pullback {
    config: AttentionVjp,
    exporter: Option<ExportedAttentionOptions>,
    backend: Arc<Backend>,
    cached: Mutex<Option<([i32; 16], DeviceGraph)>>,
}

fn bounded(shape: &[usize]) -> bool {
    shape
        .iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim))
        .is_some_and(|size| size <= (i32::MAX - 3) as usize)
}

impl Kernel for Pullback {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let c = &self.config;
        let Some((mask, tensors)) = inputs.split_last() else {
            return Err(failure("missing mask input"));
        };
        let mask_dtype = if c.mask == 2 {
            DataType::Float32
        } else {
            DataType::Bool
        };
        if inputs.len() != c.inputs()
            || outputs.len() != c.outputs.len()
            || mask.dtype != mask_dtype
            || tensors.iter().any(|v| v.dtype != DataType::Float32)
        {
            return Err(failure(
                "runtime bindings do not match the function's input/output contract",
            ));
        }
        for input in inputs {
            if input.is_absent() || !input.is_contiguous() || !input.device.is_host_accessible() {
                return Err(failure("expected dense, host-accessible input buffers"));
            }
            input.validate()?;
        }
        let token_axis = c.rank - 2;
        let q = inputs[0].shape;
        let k = inputs[1].shape;
        let (Some(&batch), Some(&sq), Some(&sk)) =
            (q.first(), q.get(token_axis), k.get(token_axis))
        else {
            return Err(failure("Q and K ranks must match the function contract"));
        };
        let expected = |heads, time| {
            if c.rank == 3 {
                vec![batch, time, heads * c.head_width]
            } else {
                vec![batch, heads, time, c.head_width]
            }
        };
        let qs = expected(c.query_heads, sq);
        let ks = expected(c.key_heads, sk);
        for (slot, tensor) in tensors.iter().enumerate() {
            let shape = if matches!(slot, 1 | 2) { &ks } else { &qs };
            if tensor.shape != shape {
                return Err(failure(format_args!(
                    "input {slot} has shape {:?}, expected {shape:?}",
                    tensor.shape
                )));
            }
        }
        for (output, &slot) in outputs.iter().zip(&c.outputs) {
            if output.is_absent()
                || output.dtype != DataType::Float32
                || output.shape != inputs[slot].shape
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
            {
                return Err(failure(format_args!(
                    "gradient output {slot} does not match its primal shape and FP32 storage"
                )));
            }
            output.validate()?;
        }
        if !(1..=4).contains(&mask.shape.len()) {
            return Err(failure("mask must have rank 1..4"));
        }
        if let Some(rank) = self.exporter.and_then(|options| options.mask_rank)
            && mask.shape.len() != usize::from(rank)
        {
            return Err(failure(format_args!(
                "runtime mask rank {} differs from the exported function's fixed Pad rank {rank}",
                mask.shape.len()
            )));
        }
        let mut aligned = [1; 4];
        aligned[4 - mask.shape.len()..].copy_from_slice(mask.shape);
        if c.mask != 0
            && (aligned[..3]
                .iter()
                .copied()
                .zip([batch, c.query_heads, sq])
                .any(|(actual, target)| actual != 1 && actual != target)
                || ((self.exporter.is_none() || c.recompute) && aligned[3] != 1 && aligned[3] > sk))
        {
            return Err(failure(
                "mask does not broadcast to [batch,query_heads,queries,keys]",
            ));
        }
        let empty_mask = c.mask != 0 && aligned[3] == 0;
        if batch == 0 || sq == 0 || sk == 0 || (self.exporter.is_none() && empty_mask) {
            for output in outputs {
                let bytes = output.byte_size();
                if bytes == 0 {
                    continue;
                }
                // SAFETY: output was validated as dense writable FP32 storage.
                unsafe { output.data_ptr_mut::<u8>().write_bytes(0, bytes) };
            }
            return Ok(());
        }
        if !bounded(&qs)
            || !bounded(&ks)
            || !bounded(&[batch, c.query_heads, sq, sk])
            || (c.mask != 0 && !bounded(&aligned))
        {
            return Err(failure(
                "attention scores or tensor geometry exceed supported GPU indexing",
            ));
        }
        // The exporter casts the head width to FP32 before Sqrt and
        // Reciprocal. The name's nominal scale instead comes from Python f64.
        let scale_bits = if self.exporter.is_some_and(|options| options.implicit_scale) {
            (c.head_width as f32).sqrt().recip().to_bits()
        } else {
            c.scale_bits
        };
        let key = [
            batch as i32,
            sq as i32,
            sk as i32,
            c.query_heads as i32,
            c.key_heads as i32,
            c.head_width as i32,
            c.rank as i32,
            i32::from(c.recompute),
            i32::from(c.causal) | (i32::from(self.exporter.is_some()) << 1),
            c.mask as i32,
            c.outputs.iter().fold(0, |mask, &slot| mask | (1 << slot)),
            scale_bits as i32,
            aligned[0] as i32,
            aligned[1] as i32,
            aligned[2] as i32,
            aligned[3] as i32,
        ];
        let mut cache = self
            .cached
            .lock()
            .map_err(|_| failure("compiled graph lock was poisoned"))?;
        let mut error = [0; 1024];
        let handle = match cache.as_ref() {
            Some((compiled, handle)) if *compiled == key => handle,
            _ => {
                // SAFETY: all descriptor dimensions and products have been validated.
                let ptr = unsafe {
                    (self.backend.compile_attention_vjp)(
                        key.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        key,
                        DeviceGraph {
                            backend: Arc::clone(&self.backend),
                            handle: NonNull::new(ptr)
                                .ok_or_else(|| diagnostic("compile AttentionVJP", &error))?,
                        },
                    ))
                    .1
            }
        };
        let mask_bytes = if c.mask == 1 && !empty_mask {
            // SAFETY: positive verified mask geometry and dense host bool storage.
            Some(WordInput::new(unsafe {
                std::slice::from_raw_parts(mask.data_ptr::<u8>(), mask.byte_size())
            }))
        } else {
            None
        };
        let mut sources = tensors
            .iter()
            .map(|input| input.data_ptr::<f32>().cast::<c_void>())
            .collect::<Vec<_>>();
        if c.mask == 2 && !empty_mask {
            sources.push(mask.data_ptr::<f32>().cast());
        } else if let Some(words) = &mask_bytes {
            sources.push(words.as_ptr().cast());
        }
        let targets = outputs
            .iter_mut()
            .map(|output| output.data_ptr_mut::<f32>().cast::<c_void>())
            .collect::<Vec<_>>();
        if sources.iter().any(|&ptr| !ptr.cast::<u32>().is_aligned())
            || targets.iter().any(|&ptr| !ptr.cast::<u32>().is_aligned())
        {
            return Err(failure("GPU port storage must have word alignment"));
        }
        // SAFETY: buffers match the native graph's declared ports and outlive its synchronous execution.
        let status = unsafe {
            (handle.backend.run)(
                handle.handle.as_ptr(),
                sources.as_ptr(),
                targets.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(diagnostic("execute AttentionVJP", &error))
        }
    }
}
