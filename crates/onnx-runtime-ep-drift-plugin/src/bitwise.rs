use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DeviceGraph, diagnostic, select_shape};

pub(super) struct Bitwise {
    code: u32,
    input_shapes: Vec<Vec<usize>>,
    output_shape: Vec<usize>,
    inputs: Vec<[i32; 4]>,
    output: [i32; 4],
}

fn byte_width(dtype: DataType) -> Option<usize> {
    match dtype {
        DataType::Int8 | DataType::Uint8 => Some(1),
        DataType::Int16 | DataType::Uint16 => Some(2),
        DataType::Int32 | DataType::Uint32 => Some(4),
        DataType::Int64 | DataType::Uint64 => Some(8),
        _ => None,
    }
}

impl Bitwise {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || opset < 18
            || !node.attributes.is_empty()
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node.inputs.len() != shapes.len()
        {
            return None;
        }
        let code = match (node.op_type.as_str(), node.inputs.as_slice()) {
            ("BitwiseAnd", [Some(_), Some(_)]) => 15,
            ("BitwiseOr", [Some(_), Some(_)]) => 16,
            ("BitwiseXor", [Some(_), Some(_)]) => 17,
            ("BitwiseNot", [Some(_)]) => 18,
            _ => return None,
        };
        let (output_shape, inputs, output) = select_shape(shapes)?;
        Some(Self {
            code,
            input_shapes: shapes.to_vec(),
            output_shape,
            inputs,
            output,
        })
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        let Some(&first) = dtypes.first() else {
            return false;
        };
        dtypes.len() == self.inputs.len()
            && dtypes.iter().all(|&dtype| dtype == first)
            && match byte_width(first) {
                Some(8) => self.words_fit(),
                Some(_) => true,
                None => false,
            }
    }

    fn words_fit(&self) -> bool {
        std::iter::once(&self.output)
            .chain(&self.inputs)
            .all(|shape| {
                shape.iter().map(|&dim| i64::from(dim)).product::<i64>()
                    <= i64::from(i32::MAX - 3) / 2
            })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(BitwiseKernel {
            spec: self,
            backend,
            compiled: Mutex::new(None),
        })
    }

    fn compile(&self, backend: &Arc<Backend>, paired: bool) -> Result<DeviceGraph> {
        // A 64-bit element occupies two adjacent integer channels. Both
        // words receive the same bitwise operation and broadcast together.
        let to_words = |mut shape: [i32; 4]| {
            shape[3] *= if paired { 2 } else { 1 };
            shape
        };
        let inputs = self
            .inputs
            .iter()
            .copied()
            .map(to_words)
            .collect::<Vec<_>>();
        let output = to_words(self.output);
        let mut error = [0; 1024];
        // SAFETY: the descriptors represent validated, nonempty word shapes.
        let handle = unsafe {
            (backend.compile_select)(
                self.code | (u32::from(paired) << 8),
                inputs.as_ptr().cast(),
                output.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        Ok(DeviceGraph {
            handle: NonNull::new(handle)
                .ok_or_else(|| diagnostic("compile bitwise operation", &error))?,
            backend: Arc::clone(backend),
        })
    }
}

struct BitwiseKernel {
    spec: Bitwise,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(bool, DeviceGraph)>>,
}

impl Kernel for BitwiseKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
            "ML Drift bitwise operation needs dense host integer tensors matching the compiled shapes and one output of the same dtype".into()
        )
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let width = byte_width(output.dtype).ok_or_else(invalid)?;
        if inputs.len() != self.spec.inputs.len()
            || inputs
                .iter()
                .zip(&self.spec.input_shapes)
                .any(|(input, shape)| {
                    input.shape != shape
                        || input.dtype != output.dtype
                        || input.is_absent()
                        || !input.is_contiguous()
                        || !input.device.device_type.is_host_accessible()
                        || input.data_ptr::<u8>().is_null()
                })
            || output.shape != self.spec.output_shape
            || output.is_absent()
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || output.data_ptr_mut::<u8>().is_null()
            || (width == 8 && !self.spec.words_fit())
        {
            return Err(invalid());
        }
        let paired = width == 8;
        let mut cached = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift bitwise graph cache lock is poisoned".into())
        })?;
        if cached
            .as_ref()
            .is_none_or(|(current, _)| *current != paired)
        {
            *cached = Some((paired, self.spec.compile(&self.backend, paired)?));
        }
        let (_, graph) = cached.as_ref().expect("bitwise graph was compiled above");
        let mut staged_inputs = Vec::new();
        let mut source = Vec::with_capacity(inputs.len());
        for input in inputs {
            let ptr = input.data_ptr::<u8>();
            if width >= 4 && ptr.cast::<u32>().is_aligned() {
                source.push(ptr.cast::<c_void>());
            } else {
                let elements = input.shape.iter().product::<usize>();
                // SAFETY: the validated dense input covers elements * width bytes.
                let bytes = unsafe { std::slice::from_raw_parts(ptr, elements * width) };
                let words: Vec<u32> = bytes
                    .chunks_exact(width.min(4))
                    .map(|bytes| {
                        let mut word = [0; 4];
                        word[..bytes.len()].copy_from_slice(bytes);
                        u32::from_ne_bytes(word)
                    })
                    .collect();
                source.push(words.as_ptr().cast::<c_void>());
                staged_inputs.push(words);
            }
        }
        let ptr = output.data_ptr_mut::<u8>();
        let elements = self.spec.output_shape.iter().product::<usize>();
        let mut staged_output = Vec::new();
        let destination = if width >= 4 && ptr.cast::<u32>().is_aligned() {
            ptr.cast::<c_void>()
        } else {
            staged_output.resize(elements * if paired { 2 } else { 1 }, 0_u32);
            staged_output.as_mut_ptr().cast::<c_void>()
        };
        let mut error = [0; 1024];
        // SAFETY: input and output storage matches the compiled word shapes.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                source.as_ptr(),
                [destination].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute bitwise operation", &error));
        }
        if !staged_output.is_empty() {
            // SAFETY: the validated dense output covers elements * width bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, elements * width) };
            for (bytes, word) in bytes.chunks_exact_mut(width.min(4)).zip(staged_output) {
                bytes.copy_from_slice(&word.to_ne_bytes()[..bytes.len()]);
            }
        }
        Ok(())
    }
}
