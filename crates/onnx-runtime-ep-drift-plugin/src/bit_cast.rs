use std::{ffi::c_void, ptr::NonNull, sync::Arc};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView, bit_cast::copy_size};
use onnx_runtime_ir::{DataType, Node, checked_numel, opset26};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) struct BitCast {
    target: DataType,
    bytes: usize,
    words: i32,
}

impl BitCast {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "BitCast"
            || opset < 26
            || node.attributes.len() != 1
            || !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return None;
        }
        let [shape] = shapes else { return None };
        let target = opset26::bit_cast_target(node).ok()?;
        let bytes = target.checked_storage_bytes(checked_numel(shape)?)?;
        let words = i32::try_from(bytes.div_ceil(4)).ok()?;
        (words <= i32::MAX - 3 && bytes <= isize::MAX as usize).then_some(Self {
            target,
            bytes,
            words,
        })
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        matches!(dtypes, [dtype] if opset26::validate_bit_cast(*dtype, self.target).is_ok())
    }

    pub(super) fn compile(self, backend: &Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let graph = if self.words == 0 {
            None
        } else {
            let mut error = [0; 1024];
            // SAFETY: the positive word count was checked against the backend limit.
            let handle =
                unsafe { (backend.copy_words)(self.words, error.as_mut_ptr(), error.len()) };
            Some(DeviceGraph {
                handle: NonNull::new(handle)
                    .ok_or_else(|| diagnostic("compile BitCast", &error))?,
                backend: Arc::clone(backend),
            })
        };
        Ok(Box::new(BitCastKernel { spec: self, graph }))
    }
}

struct BitCastKernel {
    spec: BitCast,
    graph: Option<DeviceGraph>,
}

impl Kernel for BitCastKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift BitCast needs one input and one output".into(),
            ));
        };
        let bytes = copy_size(input, output, self.spec.target)?;
        if bytes != self.spec.bytes
            || input.is_absent()
            || output.is_absent()
            || !input.device.device_type.is_host_accessible()
            || !output.device.device_type.is_host_accessible()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift BitCast needs host-accessible tensors with the compiled {}-byte storage size, got {bytes}",
                self.spec.bytes
            )));
        }
        let Some(graph) = &self.graph else {
            return Ok(());
        };
        let input_ptr = input.data_ptr::<u8>();
        let output_ptr = output.data_ptr_mut::<u8>();
        if input_ptr.is_null() || output_ptr.is_null() {
            return Err(EpError::KernelFailed(
                "ML Drift BitCast got a null nonempty tensor".into(),
            ));
        }
        let mut staged_input = Vec::<u32>::new();
        let mut staged_output = Vec::<u32>::new();
        let word_aligned = bytes.is_multiple_of(4);
        let source = if word_aligned && input_ptr.cast::<u32>().is_aligned() {
            input_ptr.cast::<c_void>()
        } else {
            staged_input.resize(self.spec.words as usize, 0);
            // SAFETY: the staged allocation covers all bytes and the tail stays zero.
            unsafe {
                std::ptr::copy_nonoverlapping(input_ptr, staged_input.as_mut_ptr().cast(), bytes)
            };
            staged_input.as_ptr().cast()
        };
        let destination = if word_aligned && output_ptr.cast::<u32>().is_aligned() {
            output_ptr.cast::<c_void>()
        } else {
            staged_output.resize(self.spec.words as usize, 0);
            staged_output.as_mut_ptr().cast()
        };
        let mut error = [0; 1024];
        // SAFETY: both buffers cover exactly the compiled word count and outlive the call.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [source].as_ptr(),
                [destination].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute BitCast", &error));
        }
        if !staged_output.is_empty() {
            // SAFETY: copy only real tensor bytes, excluding word-alignment padding.
            unsafe {
                std::ptr::copy_nonoverlapping(staged_output.as_ptr().cast(), output_ptr, bytes)
            };
        }
        Ok(())
    }
}
