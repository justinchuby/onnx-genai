use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape, as_static_shape};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

const OP: &str = "MatMulBlockQuantizedFp4Weight";
const MAX_ELEMENTS: usize = (i32::MAX - 7) as usize;

pub(super) type Compile = unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "com.microsoft" && node.op_type == OP && opset == 1
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {OP}: {reason}"))
}

struct Attributes {
    block: usize,
    input_scale: bool,
    bias: bool,
}

impl Attributes {
    fn parse(node: &Node) -> Result<Self> {
        if !matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_), Some(_), optional @ ..] if optional.len() <= 2)
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node.attributes.keys().any(|name| name != "block_size")
        {
            return Err(failure(
                "requires A, packed B, block scales, and a global weight scale; only block_size, input_scale and bias are optional",
            ));
        }
        let block = match node.attr("block_size") {
            None => 16,
            Some(attr) => attr
                .as_int()
                .and_then(|value| usize::try_from(value).ok())
                .filter(|&value| value > 0 && value <= MAX_ELEMENTS)
                .ok_or_else(|| failure("block_size must be a positive representable integer"))?,
        };
        Ok(Self {
            block,
            input_scale: node.inputs.get(4).is_some_and(Option::is_some),
            bias: node.inputs.get(5).is_some_and(Option::is_some),
        })
    }

    fn check_dtypes(&self, dtypes: &[DataType]) -> Result<DataType> {
        let Some(&dtype @ (DataType::Float16 | DataType::BFloat16)) = dtypes.first() else {
            return Err(failure("activation must use FP16 or BF16"));
        };
        if !cfg!(target_endian = "little")
            || dtypes.get(1..4) != Some(&[DataType::Uint8, DataType::Uint8, DataType::Float32])
            || (self.input_scale && dtypes.get(4) != Some(&DataType::Float32))
            || (self.bias && dtypes.get(5) != Some(&dtype))
        {
            return Err(failure(
                "requires raw UINT8 weights and block scales, FP32 scalar scales, and optional bias in the activation type",
            ));
        }
        Ok(dtype)
    }

    fn present_slots(&self) -> impl Iterator<Item = usize> {
        (0..4)
            .chain(self.input_scale.then_some(4))
            .chain(self.bias.then_some(5))
    }

    fn geometry(&self, shapes: &[Vec<usize>], dtype: DataType) -> Result<Geometry> {
        let [activation, packed, scales, global, ..] = shapes else {
            return Err(failure("requires four input shapes"));
        };
        let [prefix @ .., k] = activation.as_slice() else {
            return Err(failure("activation must have rank at least one"));
        };
        let [n, pairs] = *packed.as_slice() else {
            return Err(failure("packed weight must have shape [N,K/2]"));
        };
        if pairs.checked_mul(2) != Some(*k) || scales.as_slice() != [n, k.div_ceil(self.block)] {
            return Err(failure(format_args!(
                "activation K={k}, packed weight {packed:?} and block scales {scales:?} disagree; scales must be [N,ceil(K/block_size)]"
            )));
        }
        if global.iter().any(|&extent| extent != 1)
            || (self.input_scale
                && shapes
                    .get(4)
                    .is_none_or(|shape| shape.iter().any(|&extent| extent != 1)))
            || (self.bias && shapes.get(5).is_none_or(|shape| shape.as_slice() != [n]))
        {
            return Err(failure(
                "both scalar scales must contain one FP32 element, and bias must have shape [N]",
            ));
        }
        let count = |shape: &[usize]| {
            shape
                .iter()
                .try_fold(1usize, |count, &dim| {
                    (dim <= MAX_ELEMENTS)
                        .then(|| count.checked_mul(dim))
                        .flatten()
                })
                .filter(|&count| count <= MAX_ELEMENTS)
        };
        let rows = count(prefix)
            .ok_or_else(|| failure("activation prefix exceeds GPU indexing limits"))?;
        for shape in [[rows, *k], [n, *k], [rows, n]] {
            count(&shape).ok_or_else(|| {
                failure(format_args!("matrix {shape:?} exceeds GPU indexing limits"))
            })?;
        }
        let mut output = prefix.to_vec();
        output.push(n);
        Ok(Geometry {
            descriptor: [
                rows as i32,
                *k as i32,
                n as i32,
                self.block as i32,
                i32::from(dtype == DataType::BFloat16) | (i32::from(self.bias) << 1),
            ],
            output,
        })
    }
}

#[derive(PartialEq, Eq)]
struct Geometry {
    descriptor: [i32; 5],
    output: Vec<usize>,
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let attrs = Attributes::parse(node)?;
    let dtype = attrs.check_dtypes(dtypes)?;
    if shapes.len() < node.inputs.len()
        || shapes[0].is_empty()
        || shapes[1].len() != 2
        || shapes[2].len() != 2
        || (attrs.bias && shapes[5].len() != 1)
    {
        return Err(failure(
            "activation, weights, block scales or bias have incompatible ranks",
        ));
    }
    if let Some(concrete) = shapes
        .iter()
        .map(|shape| as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
    {
        attrs.geometry(&concrete, dtype)?;
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(Fp4MatMul {
        attrs: Attributes::parse(node)?,
        backend,
        compiled: Mutex::new(None),
    }))
}

struct Fp4MatMul {
    attrs: Attributes,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Geometry, DeviceGraph)>>,
}

impl Kernel for Fp4MatMul {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [output] = outputs else {
            return Err(failure("expected one output"));
        };
        let dtypes = inputs.iter().map(|view| view.dtype).collect::<Vec<_>>();
        let dtype = self.attrs.check_dtypes(&dtypes)?;
        let shapes = inputs
            .iter()
            .map(|view| view.shape.to_vec())
            .collect::<Vec<_>>();
        let geometry = self.attrs.geometry(&shapes, dtype)?;
        for slot in self.attrs.present_slots() {
            let view = &inputs[slot];
            if view.is_absent() || !view.device.is_host_accessible() || !view.is_contiguous() {
                return Err(failure(format_args!(
                    "input {slot} must be present in dense host-visible storage"
                )));
            }
            view.validate()?;
        }
        if output.is_absent()
            || output.dtype != dtype
            || output.shape != geometry.output
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
        {
            return Err(failure(format_args!(
                "expected dense host-visible {dtype:?} output of shape {:?}",
                geometry.output
            )));
        }
        output.validate()?;
        let [rows, k, n, ..] = geometry.descriptor;
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let mut error = [0; 1024];
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph cache lock was poisoned"))?;
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if cached == &geometry => graph,
            _ => {
                // SAFETY: the initialized descriptor remains live throughout compilation.
                let handle = unsafe {
                    (self.backend.compile_block_fp4_matmul)(
                        geometry.descriptor.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &compiled
                    .insert((
                        geometry,
                        DeviceGraph {
                            backend: Arc::clone(&self.backend),
                            handle: NonNull::new(handle).ok_or_else(|| {
                                diagnostic("compile MatMulBlockQuantizedFp4Weight", &error)
                            })?,
                        },
                    ))
                    .1
            }
        };

        // ORT's portable weight-only contract validates input_scale at slot 4
        // but leaves activations unchanged. It is deliberately absent from GPU ports.
        let mut ports = Vec::with_capacity(5);
        for slot in (if k == 0 { 3 } else { 0 }..4).chain(self.attrs.bias.then_some(5)) {
            let view = &inputs[slot];
            // SAFETY: every bound input is nonempty dense host-visible storage.
            let bytes =
                unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), view.byte_size()) };
            ports.push(WordInput::new(bytes));
        }
        let sources = ports
            .iter()
            .map(|input| input.as_ptr().cast())
            .collect::<Vec<_>>();
        let run = |destination: *mut u32| {
            // SAFETY: input and output buffers cover their compiled GPU ports.
            let status = unsafe {
                (graph.backend.run)(
                    graph.handle.as_ptr(),
                    sources.as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if status == 0 {
                Ok(())
            } else {
                Err(diagnostic("execute MatMulBlockQuantizedFp4Weight", &error))
            }
        };
        // SAFETY: validated output is dense, writable and disjoint from inputs.
        unsafe { with_word_output(output.data_ptr_mut::<u8>(), output.byte_size(), run) }
    }
}
