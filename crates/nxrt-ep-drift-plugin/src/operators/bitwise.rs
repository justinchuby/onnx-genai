use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::arithmetic::SignedBinary;
use nxrt_ir::{DataType, Node, Shape};

use super::{
    Backend, DeviceGraph, diagnostic,
    select_shader::{self, Operation, Words},
    select_shape,
};

#[derive(Clone, Copy)]
pub(super) struct WordArithmetic {
    pub(super) integer: u32,
    pub(super) float: u32,
    host: SignedBinary,
}

/// Arithmetic and ordering on signed 64-bit index tensors carried as paired words.
pub(super) fn integer_arithmetic(node: &Node, opset: u64) -> Option<WordArithmetic> {
    if !cfg!(target_endian = "little")
        || !node.is_default_domain()
        || !node.attributes.is_empty()
        || !matches!(node.inputs(), [Some(_), Some(_)])
        || !matches!(node.outputs(), [Some(_)])
    {
        return None;
    }
    let (integer, float, host) = match node.op_type.as_str() {
        "Add" if opset >= 7 => (25, super::ADD_CODE, SignedBinary::Add),
        "Sub" if opset >= 7 => (26, super::SUB_CODE, SignedBinary::Sub),
        "Mul" if opset >= 7 => (27, 1, SignedBinary::Mul),
        "Min" if opset >= 13 => (28, 41, SignedBinary::Min),
        "Max" if opset >= 13 => (29, 40, SignedBinary::Max),
        "Div" if opset >= 7 => (30, 2, SignedBinary::Div),
        _ => return None,
    };
    Some(WordArithmetic {
        integer,
        float,
        host,
    })
}

pub(super) fn prepare_arithmetic(
    arithmetic: WordArithmetic,
    backend: Arc<Backend>,
) -> Box<dyn Kernel> {
    Box::new(IntegerArithmetic {
        code: arithmetic.integer,
        backend,
        host: arithmetic.host,
        compiled: Mutex::new(None),
    })
}

struct IntegerArithmetic {
    code: u32,
    backend: Arc<Backend>,
    host: SignedBinary,
    compiled: Mutex<Option<BitwiseKernel>>,
}

impl Kernel for IntegerArithmetic {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([left, right], [output]) = (inputs, &mut *outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift INT64 arithmetic needs two inputs and one output".into(),
            ));
        };
        // Metadata results already reside on Host. Use the portable scalar
        // contract rather than sending small results through a shader.
        const MAX_HOST_INT64_ELEMENTS: usize = 64;
        if output.dtype == DataType::Int64
            && output
                .checked_numel()
                .is_some_and(|elements| (1..=MAX_HOST_INT64_ELEMENTS).contains(&elements))
        {
            return self.host.execute_host(left, right, output);
        }
        let expected = nxrt_ir::broadcast_shapes(left.shape, right.shape).map_err(|error| {
            EpError::KernelFailed(format!("ML Drift INT64 arithmetic: {error}"))
        })?;
        if inputs
            .iter()
            .any(|input| input.is_absent() || input.dtype != DataType::Int64)
            || output.is_absent()
            || output.dtype != DataType::Int64
            || output.shape != expected
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift INT64 arithmetic requires INT64 inputs and output shape {expected:?}"
            )));
        }
        if expected.contains(&0) {
            return Ok(());
        }
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift INT64 arithmetic specialization lock is poisoned".into(),
            )
        })?;
        if let Some(kernel) = compiled.as_ref().filter(|kernel| {
            kernel
                .spec
                .input_shapes
                .iter()
                .map(Vec::as_slice)
                .eq([left.shape, right.shape])
        }) {
            return kernel.execute(inputs, outputs);
        }
        let shapes = [left.shape.to_vec(), right.shape.to_vec()];
        let spec = Bitwise::arithmetic(self.code, &shapes).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift INT64 arithmetic cannot bind shapes {shapes:?}"
            ))
        })?;
        compiled
            .insert(BitwiseKernel {
                spec,
                backend: Arc::clone(&self.backend),
                compiled: Mutex::new(None),
            })
            .execute(inputs, outputs)
    }
}

pub(super) struct Bitwise {
    code: u32,
    opset: u64,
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

fn is_signed(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
    )
}

impl Bitwise {
    pub(super) fn opcode(node: &Node, opset: u64) -> Option<u32> {
        if !node.is_default_domain() || !matches!(node.outputs(), [Some(_)]) {
            return None;
        }
        let code = if node.op_type == "BitShift" {
            use nxrt_ep_api::bitshift::SINCE_VERSION;
            if opset < SINCE_VERSION
                || node.attributes.len() != 1
                || !matches!(node.inputs(), [Some(_), Some(_)])
            {
                return None;
            }
            match node.attr("direction")?.as_str()? {
                "LEFT" => 19,
                "RIGHT" => 20,
                _ => return None,
            }
        } else if node.op_type == "Mod" {
            use nxrt_ir::modulo::ModMode;
            if opset < 10
                || node.attributes.keys().any(|key| key != "fmod")
                || !matches!(node.inputs(), [Some(_), Some(_)])
            {
                return None;
            }
            match ModMode::parse(node).ok()? {
                ModMode::Floor => 21,
                ModMode::Trunc => 22,
            }
        } else {
            if opset < 18 || !node.attributes.is_empty() {
                return None;
            }
            match (node.op_type.as_str(), node.inputs()) {
                ("BitwiseAnd", [Some(_), Some(_)]) => 15,
                ("BitwiseOr", [Some(_), Some(_)]) => 16,
                ("BitwiseXor", [Some(_), Some(_)]) => 17,
                ("BitwiseNot", [Some(_)]) => 18,
                _ => return None,
            }
        };
        Some(code)
    }

    pub(super) fn supports_shapes(
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> bool {
        let arity = node.inputs().len();
        if !shapes.iter().all(|shape| shape.len() <= 4)
            || !super::elementwise::supports(arity, shapes, &vec![DataType::Float32; arity])
        {
            return false;
        }
        let probe = shapes
            .iter()
            .map(|shape| vec![1; shape.len()])
            .collect::<Vec<_>>();
        Self::parse(node, opset, &probe).is_some_and(|spec| spec.supports(dtypes))
    }

    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let code = Self::opcode(node, opset)?;
        if node.inputs().len() != shapes.len() {
            return None;
        }
        let actual_output = shapes.iter().try_fold(Vec::new(), |output, input| {
            nxrt_ir::broadcast_shapes(&output, input).ok()
        })?;
        let (output_shape, inputs, output) = if actual_output.contains(&0) {
            if shapes.iter().any(|shape| shape.len() > 4) {
                return None;
            }
            (actual_output, vec![[1; 4]; shapes.len()], [1; 4])
        } else {
            select_shape(shapes)?
        };
        Some(Self {
            code,
            opset,
            input_shapes: shapes.to_vec(),
            output_shape,
            inputs,
            output,
        })
    }

    fn arithmetic(code: u32, shapes: &[Vec<usize>]) -> Option<Self> {
        let (output_shape, inputs, output) = select_shape(shapes)?;
        Some(Self {
            code,
            opset: 0,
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
            && self.admits_version(first)
            && dtypes.iter().all(|&dtype| dtype == first)
            && match self.wire_width(first) {
                Some(8) => self.words_fit(),
                Some(_) => true,
                None => false,
            }
    }

    fn wire_width(&self, dtype: DataType) -> Option<usize> {
        if (25..=30).contains(&self.code) {
            return (dtype == DataType::Int64).then_some(8);
        }
        if dtype == DataType::Float32 {
            use nxrt_ir::modulo::ModMode;
            let mode = match self.code {
                21 => ModMode::Floor,
                22 => ModMode::Trunc,
                _ => return None,
            };
            mode.validate_dtype(self.opset, dtype).ok()?;
            Some(4)
        } else {
            byte_width(dtype)
        }
    }

    fn admits_version(&self, dtype: DataType) -> bool {
        !matches!(self.code, 19 | 20) || self.opset >= 28 || !is_signed(dtype)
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

    fn compile(&self, backend: &Arc<Backend>, words: Words) -> Result<DeviceGraph> {
        // A 64-bit element occupies two adjacent integer channels. Both
        // words receive the same bitwise operation and broadcast together.
        let paired = words.width == 8;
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
        Ok(DeviceGraph {
            handle: select_shader::compile(
                &backend.builder_api,
                Operation::Words(words),
                &inputs,
                output,
            )?,
            backend: Arc::clone(backend),
        })
    }
}

struct BitwiseKernel {
    spec: Bitwise,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Words, DeviceGraph)>>,
}

impl Kernel for BitwiseKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
            "ML Drift bitwise operation needs dense host tensors matching the compiled shapes and one output of the same dtype".into()
        )
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let width = self.spec.wire_width(output.dtype).ok_or_else(invalid)?;
        if !self.spec.admits_version(output.dtype)
            || inputs.len() != self.spec.inputs.len()
            || inputs
                .iter()
                .zip(&self.spec.input_shapes)
                .any(|(input, shape)| {
                    input.shape != shape
                        || input.dtype != output.dtype
                        || input.is_absent()
                        || !input.is_contiguous()
                        || !input.device.device_type.is_host_accessible()
                        || (input.byte_size() != 0 && input.data_ptr::<u8>().is_null())
                })
            || output.shape != self.spec.output_shape
            || output.is_absent()
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || (output.byte_size() != 0 && output.data_ptr_mut::<u8>().is_null())
            || (width == 8 && !self.spec.words_fit())
        {
            return Err(invalid());
        }
        if output.shape.contains(&0) {
            return Ok(());
        }
        let paired = width == 8;
        let words = Words {
            code: self.spec.code
                + if output.dtype == DataType::Float32 {
                    2
                } else {
                    0
                },
            width,
            signed: is_signed(output.dtype),
        };
        let mut cached = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift bitwise graph cache lock is poisoned".into())
        })?;
        if cached.as_ref().is_none_or(|(current, _)| *current != words) {
            *cached = Some((words, self.spec.compile(&self.backend, words)?));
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
                    .map(|bytes| match bytes {
                        [a] => u32::from(*a),
                        [a, b] => u32::from(u16::from_ne_bytes([*a, *b])),
                        [a, b, c, d] => u32::from_ne_bytes([*a, *b, *c, *d]),
                        _ => unreachable!("validated integer word width"),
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
        let status = unsafe { graph.handle.run(&source, &[destination], &mut error) };
        if status != 0 {
            return Err(diagnostic("execute bitwise operation", &error));
        }
        if !staged_output.is_empty() {
            // SAFETY: the validated dense output covers elements * width bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, elements * width) };
            for (bytes, word) in bytes.chunks_exact_mut(width.min(4)).zip(staged_output) {
                match bytes {
                    [byte] => *byte = word as u8,
                    [_, _] => bytes.copy_from_slice(&(word as u16).to_ne_bytes()),
                    [_, _, _, _] => bytes.copy_from_slice(&word.to_ne_bytes()),
                    _ => unreachable!("validated integer word width"),
                }
            }
        }
        Ok(())
    }
}
