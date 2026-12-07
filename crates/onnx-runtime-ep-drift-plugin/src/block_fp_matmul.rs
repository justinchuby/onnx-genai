use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) const OP: &str = "MatMulBlockQuantizedFp8Weight";

pub(super) type Compile = unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void;

pub(super) struct Spec {
    geometry: [i32; 5],
    inputs: Vec<Option<Vec<usize>>>,
    output: Vec<usize>,
}

impl Spec {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.domain != "com.microsoft"
            || node.op_type != OP
            || opset != 1
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_), optional @ ..] if optional.len() <= 2)
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node.attributes.keys().any(|name| name != "block_size")
        {
            return None;
        }
        let [prefix @ .., k] = shapes.first()?.as_slice() else {
            return None;
        };
        let k = *k;
        let &[n, weight_k] = shapes.get(1)?.as_slice() else {
            return None;
        };
        let block = match node.attr("block_size") {
            None => 128,
            Some(attr) => i32::try_from(attr.as_int()?).ok().filter(|&n| n > 0)?,
        };
        if k == 0 || k != weight_k || shapes.get(2)? != &[n, k.div_ceil(block as usize)] {
            return None;
        }
        let mut inputs = Vec::new();
        for slot in 0..5 {
            if node.inputs.get(slot).is_some_and(Option::is_some) {
                let shape = shapes.get(slot)?;
                checked_dims(shape)?;
                if (slot == 3 && shape.iter().any(|&dim| dim != 1))
                    || (slot == 4 && shape.as_slice() != [n])
                {
                    return None;
                }
                inputs.push(Some(shape.clone()));
            } else {
                inputs.push(None);
            }
        }
        let mut output = prefix.to_vec();
        output.push(n);
        checked_dims(&output)?;
        let rows = prefix.iter().product::<usize>();
        let flags = (i32::from(inputs[3].is_some()) << 1) | (i32::from(inputs[4].is_some()) << 2);
        Some(Self {
            geometry: [rows as i32, k as i32, n as i32, block, flags],
            inputs,
            output,
        })
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        let Some(&dtype @ (DataType::Float16 | DataType::BFloat16)) = dtypes.first() else {
            return false;
        };
        self.inputs
            .iter()
            .zip(expected_types(dtype))
            .enumerate()
            .all(|(slot, (shape, expected))| shape.is_none() || dtypes.get(slot) == Some(&expected))
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(BlockFp8MatMul {
            spec: self,
            backend,
            graphs: Mutex::new([None, None]),
        })
    }
}

fn expected_types(dtype: DataType) -> [DataType; 5] {
    [
        dtype,
        DataType::Float8E4M3FN,
        DataType::Float32,
        DataType::Float32,
        dtype,
    ]
}

struct BlockFp8MatMul {
    spec: Spec,
    backend: Arc<Backend>,
    graphs: Mutex<[Option<DeviceGraph>; 2]>,
}

impl Kernel for BlockFp8MatMul {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(format!(
                "ML Drift {OP}: bind contiguous host inputs and one output with the compiled shapes and dtypes"
            ))
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let dtype @ (DataType::Float16 | DataType::BFloat16) =
            inputs.first().ok_or_else(invalid)?.dtype
        else {
            return Err(invalid());
        };
        if output.shape != self.spec.output
            || output.dtype != dtype
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
            || output.is_absent()
        {
            return Err(invalid());
        }
        output.validate()?;
        let mut ports = Vec::new();
        for (slot, (descriptor, dtype)) in self
            .spec
            .inputs
            .iter()
            .zip(expected_types(dtype))
            .enumerate()
        {
            let Some(shape) = descriptor else {
                continue;
            };
            let view = inputs.get(slot).ok_or_else(invalid)?;
            if view.shape != shape
                || view.dtype != dtype
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
                || view.is_absent()
            {
                return Err(invalid());
            }
            view.validate()?;
            // SAFETY: validation covers each nonempty, contiguous host binding.
            let bytes =
                unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), view.byte_size()) };
            ports.push(WordInput::new(bytes));
        }
        let inputs: Vec<*const c_void> = ports.iter().map(|input| input.as_ptr().cast()).collect();
        let mut error = [0; 1024];
        let storage = usize::from(dtype == DataType::BFloat16);
        let mut graphs = self.graphs.lock().map_err(|_| {
            EpError::KernelFailed(format!(
                "ML Drift {OP}: compiled graph lock is poisoned, recreate the Session"
            ))
        })?;
        if graphs[storage].is_none() {
            let mut geometry = self.spec.geometry;
            geometry[4] |= storage as i32;
            // SAFETY: the geometry supplies five initialized integers for compilation.
            let handle = unsafe {
                (self.backend.compile_block_fp8_matmul)(
                    geometry.as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            let handle = NonNull::new(handle)
                .ok_or_else(|| diagnostic("compile MatMulBlockQuantizedFp8Weight", &error))?;
            graphs[storage] = Some(DeviceGraph {
                handle,
                backend: Arc::clone(&self.backend),
            });
        }
        let graph = graphs[storage].as_ref().ok_or_else(invalid)?;
        let bytes = output.byte_size();
        // SAFETY: the output is an exclusive validated host view. The graph
        // uses the exact rounded word extents and completes synchronously.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), bytes, |destination| {
                let code = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    inputs.as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if code != 0 {
                    return Err(diagnostic("execute MatMulBlockQuantizedFp8Weight", &error));
                }
                Ok(())
            })
        }
    }
}
