//! Node-local random streams shared with the native CPU and CUDA providers.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView,
    random::{Distribution, Generator, OPS},
};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(i32, i32, f32, f32, *mut c_char, usize) -> *mut c_void;

pub(super) fn matches(node: &Node) -> bool {
    node.is_default_domain() && OPS.contains(&node.op_type.as_str())
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift random generator: {reason}"))
}

pub(super) fn state_words(key: u64, start: u64) -> [u32; 4] {
    [
        key as u32,
        (key >> 32) as u32,
        start as u32,
        (start >> 32) as u32,
    ]
}

pub(super) fn validate(node: &Node, opset: u64, input_dtypes: &[DataType]) -> Result<()> {
    let generator = Generator::from_node(node, opset)?;
    let input = input_dtypes.first().copied();
    if opset < 1
        || input_dtypes.len() != node.inputs.len()
        || input == Some(DataType::String)
        || generator.resolve_dtype(input)? != Some(DataType::Float32)
    {
        return Err(failure(format_args!(
            "{} at opset {opset} needs FP32 output and any Like input must have a tensor buffer",
            node.op_type
        )));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(RandomKernel {
        generator: Generator::from_node(node, opset)?,
        backend,
        graph: Mutex::new(None),
    }))
}

pub(super) struct RandomKernel {
    generator: Generator,
    backend: Arc<Backend>,
    graph: Mutex<Option<(i32, DeviceGraph)>>,
}

impl Kernel for RandomKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let count = self.generator.check_output(inputs, outputs)?;
        let output = &mut outputs[0];
        if output.dtype != DataType::Float32
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || output.is_absent()
        {
            return Err(failure("bind a dense host FP32 output"));
        }
        output.validate()?;
        if count == 0 {
            return Ok(());
        }
        if count > (i32::MAX - 3) as usize {
            return Err(failure(format_args!(
                "output has {count} elements, exceeding GPU addressing limits; reduce its extents"
            )));
        }
        let pointer = output.data_ptr_mut::<f32>();
        if pointer.is_null() || !pointer.is_aligned() {
            return Err(failure("bind a nonnull FP32-aligned output buffer"));
        }
        let count = count as i32;
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| failure("graph cache lock poisoned; recreate the session"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == count => graph,
            _ => {
                let (mode, low_or_mean, high_or_scale) = match self.generator.distribution {
                    Distribution::Uniform { low, high } => (0, low as f32, high as f32),
                    Distribution::Normal { mean, scale } => (1, mean as f32, scale as f32),
                };
                // SAFETY: the shape and mode were checked, and the error buffer is live.
                let handle = unsafe {
                    (self.backend.compile_random)(
                        count,
                        mode,
                        low_or_mean,
                        high_or_scale,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        count,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile random generator", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let (key, start) = self.generator.reserve(count as usize)?;
        let state = state_words(key, start);
        // SAFETY: the state is exactly four INT32 words, and the output has
        // the validated element count for the compiled graph.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [state.as_ptr().cast()].as_ptr(),
                [pointer.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute random generator", &error));
        }
        Ok(())
    }
}
