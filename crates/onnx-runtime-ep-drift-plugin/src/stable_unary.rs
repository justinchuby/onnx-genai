use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile = unsafe extern "C" fn(i32, u32, i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn opcode(node: &Node, opset: u64) -> Option<u32> {
    if !node.is_default_domain()
        || opset < 29
        || !node.attributes.is_empty()
        || !matches!(node.inputs.as_slice(), [Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
    {
        return None;
    }
    match node.op_type.as_str() {
        "Expm1" => Some(71),
        "Log1p" => Some(72),
        _ => None,
    }
}

pub(super) fn supports(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    )
}

pub(super) fn prepare(op: u32, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(StableUnary {
        op,
        backend,
        compiled: Mutex::new(None),
    })
}

struct StableUnary {
    op: u32,
    backend: Arc<Backend>,
    compiled: Mutex<Option<((i32, i32), DeviceGraph)>>,
}

impl Kernel for StableUnary {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
                "ML Drift Expm1/Log1p requires matching dense host FP32, FP16 or BF16 tensors"
                    .into(),
            )
        };
        let ([input], [output]) = (inputs, outputs) else {
            return Err(invalid());
        };
        let storage = match input.dtype {
            DataType::Float32 => 0,
            DataType::Float16 => 1,
            DataType::BFloat16 => 2,
            _ => return Err(invalid()),
        };
        if input.is_absent()
            || output.is_absent()
            || input.shape != output.shape
            || input.dtype != output.dtype
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(invalid());
        }
        let count = input.validate()?;
        output.validate()?;
        if count == 0 {
            return Ok(());
        }
        let elements = i32::try_from(count)
            .ok()
            .filter(|&count| count <= i32::MAX - 3)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "ML Drift Expm1/Log1p element count exceeds GPU indexing limits".into(),
                )
            })?;
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift Expm1/Log1p graph lock is poisoned; recreate the Session".into(),
            )
        })?;
        let key = (elements, storage);
        let mut error = [0; 1024];
        if compiled.as_ref().is_none_or(|(cached, _)| *cached != key) {
            // SAFETY: the checked shape, opcode and storage describe the flat port.
            let handle = unsafe {
                (self.backend.compile_stable_unary)(
                    elements,
                    self.op,
                    storage,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            let handle =
                NonNull::new(handle).ok_or_else(|| diagnostic("compile Expm1/Log1p", &error))?;
            *compiled = Some((
                key,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let graph = &compiled.as_ref().ok_or_else(invalid)?.1;
        // SAFETY: validated nonempty dense host buffers span the compiled port.
        let bytes =
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
        let source = WordInput::new(bytes);
        // SAFETY: output is validated and exclusively borrowed until synchronous completion.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), bytes.len(), |destination| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [source.as_ptr().cast()].as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    return Err(diagnostic("execute Expm1/Log1p", &error));
                }
                Ok(())
            })
        }
    }
}
