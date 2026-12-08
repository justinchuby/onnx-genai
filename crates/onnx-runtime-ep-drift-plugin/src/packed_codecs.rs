use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape,
    dequantize_packed::{self, Format, Metadata},
};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type CompileDequantize =
    unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn is_dequantize(node: &Node, opset: u64) -> bool {
    node.is_default_domain() && opset >= 29 && node.op_type == "DequantizePacked"
}

pub(super) fn supports_format(format: Format) -> bool {
    matches!(
        format,
        Format::Q4_0
            | Format::Q4_1
            | Format::Q5_0
            | Format::Q5_1
            | Format::Q8_0
            | Format::Q8_1
            | Format::Q2K
            | Format::Q3K
            | Format::Q4K
            | Format::Q5K
            | Format::Q6K
            | Format::Iq4Nl
    )
}

fn dequantize_geometry(metadata: &Metadata) -> Option<[i32; 5]> {
    if !supports_format(metadata.format()) {
        return None;
    }
    let output = match metadata.dtype() {
        DataType::Float32 => 0,
        DataType::Float16 => 1,
        DataType::BFloat16 => 2,
        _ => return None,
    };
    let (block, bytes) = metadata.format().block();
    checked_dims(&[metadata.elements().max(1)])?;
    checked_dims(&[metadata.packed_bytes().max(1)])?;
    Some([
        metadata.elements() as i32,
        metadata.format() as i32,
        block as i32,
        bytes as i32,
        output,
    ])
}

pub(super) fn dequantize_admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    dequantize_packed::validate_claim(node, shapes, dtypes).is_ok()
        && Metadata::from_node(node)
            .ok()
            .is_some_and(|metadata| dequantize_geometry(&metadata).is_some())
}

pub(super) fn prepare_dequantize(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let metadata = Metadata::from_node(node).map_err(EpError::KernelFailed)?;
    let geometry = dequantize_geometry(&metadata).ok_or_else(|| {
        EpError::KernelFailed("ML Drift DequantizePacked codec is unavailable".into())
    })?;
    Ok(Box::new(Dequantize {
        metadata,
        geometry,
        backend,
        graph: Mutex::new(None),
    }))
}

struct Dequantize {
    metadata: Metadata,
    geometry: [i32; 5],
    backend: Arc<Backend>,
    graph: Mutex<Option<DeviceGraph>>,
}

pub(super) fn full_decode_output(kernel: &dyn Kernel) -> Option<(DataType, u64)> {
    let decode = kernel.as_any().downcast_ref::<Dequantize>()?;
    Some((
        decode.metadata.dtype(),
        decode.metadata.output_bytes() as u64,
    ))
}

impl Kernel for Dequantize {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
                "ML Drift DequantizePacked needs matching contiguous host bindings".into(),
            )
        };
        let ([input], [output]) = (inputs, outputs) else {
            return Err(invalid());
        };
        self.metadata
            .validate_input(input.dtype, input.shape)
            .map_err(EpError::KernelFailed)?;
        self.metadata
            .validate_output(output.dtype, output.shape)
            .map_err(EpError::KernelFailed)?;
        if input.is_absent()
            || output.is_absent()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(invalid());
        }
        input.validate()?;
        output.validate()?;
        if self.metadata.elements() == 0 {
            return Ok(());
        }
        let mut error = [0; 1024];
        let mut cache = self.graph.lock().map_err(|_| invalid())?;
        if cache.is_none() {
            // SAFETY: the native descriptor reads five initialized dimensions.
            let handle = unsafe {
                (self.backend.compile_dequantize_packed)(
                    self.geometry.as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            let handle = NonNull::new(handle)
                .ok_or_else(|| diagnostic("compile DequantizePacked", &error))?;
            *cache = Some(DeviceGraph {
                handle,
                backend: Arc::clone(&self.backend),
            });
        }
        let graph = cache.as_ref().ok_or_else(invalid)?;
        // SAFETY: the validated contiguous host input covers the complete packed payload.
        let source =
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
        let source = WordInput::new(source);
        // SAFETY: the graph writes its exclusive contiguous host output synchronously.
        unsafe {
            with_word_output(
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |destination| {
                    let code = (graph.backend.run)(
                        graph.handle.as_ptr(),
                        [source.as_ptr().cast()].as_ptr(),
                        [destination.cast()].as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    );
                    if code == 0 {
                        Ok(())
                    } else {
                        Err(diagnostic("execute DequantizePacked", &error))
                    }
                },
            )
        }
    }
}

use onnx_runtime_ir::packed_routed::{Op, Packing};

pub(super) type CompilePacking =
    unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn is_packing(node: &Node, opset: u64) -> bool {
    node.is_default_domain() && opset >= 29 && matches!(node.op_type.as_str(), "Pack" | "Unpack")
}

pub(super) fn packing_admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    let Ok(op) = Op::from_node(node) else {
        return false;
    };
    let (packing, unpack) = match op {
        Op::Pack(packing, _) => (packing, false),
        Op::Unpack(packing) => (packing, true),
        _ => return false,
    };
    let inputs_match = if unpack {
        matches!(node.inputs.as_slice(), [Some(_), Some(_)])
            && matches!(shapes, [_, count] if count.is_empty())
    } else {
        matches!(node.inputs.as_slice(), [Some(_)])
    };
    inputs_match
        && matches!(node.outputs.as_slice(), [Some(_)])
        && shapes
            .first()
            .is_some_and(|shape| packing.axis(shape.len()).is_ok())
        && op.validate_dtypes(dtypes).is_ok()
}

pub(super) fn prepare_packing(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let op = Op::from_node(node).map_err(EpError::KernelFailed)?;
    Ok(Box::new(PackingKernel {
        op,
        backend,
        graph: Mutex::new(None),
    }))
}

type PackingGeometry = [i32; 11];

struct PackingKernel {
    op: Op,
    backend: Arc<Backend>,
    graph: Mutex<Option<(PackingGeometry, DeviceGraph)>>,
}

fn packing_geometry(
    packing: Packing,
    input: &[usize],
    output: &[usize],
    unpack: bool,
    word_bits: usize,
) -> Option<PackingGeometry> {
    let axis = packing.axis(input.len()).ok()?;
    let (codes, words) = if unpack {
        (output, input)
    } else {
        (input, output)
    };
    let count = *codes.get(axis)?;
    let packed = packing.words(count, word_bits).ok()?;
    let mut expected = codes.to_vec();
    expected[axis] = packed;
    if expected != words {
        return None;
    }
    let product = |dims: &[usize]| dims.iter().try_fold(1usize, |a, b| a.checked_mul(*b));
    let outer = product(&codes[..axis])?;
    let inner = product(&codes[axis + 1..])?;
    if outer == 0 || inner == 0 || count == 0 {
        return Some([0; 11]);
    }
    checked_dims(&[outer, inner, count.div_ceil(packing.group), 4])?;
    checked_dims(&[outer, inner, count])?;
    checked_dims(&[outer, inner, packed])?;
    checked_dims(&[count.div_ceil(packing.group), packing.bits])?;
    Some([
        outer as i32,
        inner as i32,
        count as i32,
        packed as i32,
        word_bits as i32,
        packing.group as i32,
        packing.bits as i32,
        packing.radix as i32,
        i32::from(unpack),
        (packing.limit >> 32) as i32,
        packing.limit as i32,
    ])
}

impl Kernel for PackingKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(format!(
                "ML Drift {} needs matching contiguous host bindings and a valid packed extent",
                self.op.name()
            ))
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let (input, packing, unpack, word, logical) = match (self.op, inputs) {
            (Op::Pack(packing, word), [input])
                if input.dtype == DataType::Uint8 && output.dtype == word =>
            {
                (input, packing, false, word, None)
            }
            (Op::Unpack(packing), [input, count])
                if matches!(input.dtype, DataType::Uint8 | DataType::Uint32)
                    && output.dtype == DataType::Uint8
                    && count.dtype == DataType::Int64
                    && count.shape.is_empty()
                    && count.device.is_host_accessible()
                    && !count.is_absent() =>
            {
                count.validate()?;
                // SAFETY: validation covers one readable INT64 scalar in host memory.
                let value = unsafe { count.data_ptr::<i64>().read_unaligned() };
                let value = usize::try_from(value).map_err(|_| invalid())?;
                (input, packing, true, input.dtype, Some(value))
            }
            _ => return Err(invalid()),
        };
        let axis = packing
            .axis(input.shape.len())
            .map_err(EpError::KernelFailed)?;
        if logical.is_some_and(|count| output.shape.get(axis).copied() != Some(count)) {
            return Err(invalid());
        }
        if input.is_absent()
            || output.is_absent()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(invalid());
        }
        input.validate()?;
        output.validate()?;
        let geometry = packing_geometry(
            packing,
            input.shape,
            output.shape,
            unpack,
            word.byte_size() * 8,
        )
        .ok_or_else(invalid)?;
        if geometry[0] == 0 {
            return Ok(());
        }
        let mut error = [0; 1024];
        let mut cache = self.graph.lock().map_err(|_| invalid())?;
        if !cache.as_ref().is_some_and(|(key, _)| *key == geometry) {
            // SAFETY: the native descriptor reads eleven initialized dimensions.
            let handle = unsafe {
                (self.backend.compile_packing)(geometry.as_ptr(), error.as_mut_ptr(), error.len())
            };
            let handle = NonNull::new(handle).ok_or_else(|| diagnostic(self.op.name(), &error))?;
            *cache = Some((
                geometry,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cache.as_ref().ok_or_else(invalid)?;
        // SAFETY: validation covers the input's full contiguous host byte range.
        let bytes =
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
        let source = WordInput::new(bytes);
        let mut invalid_code = 0f32;
        // SAFETY: the validated output and scalar are exclusive and all bindings outlive the run.
        unsafe {
            with_word_output(
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |destination| {
                    let code = (graph.backend.run)(
                        graph.handle.as_ptr(),
                        [source.as_ptr().cast()].as_ptr(),
                        [destination.cast(), (&mut invalid_code as *mut f32).cast()].as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    );
                    if code != 0 {
                        return Err(diagnostic(self.op.name(), &error));
                    }
                    if invalid_code != 0.0 {
                        return Err(EpError::KernelFailed(format!(
                            "ML Drift {} encountered a code outside its radix",
                            self.op.name()
                        )));
                    }
                    Ok(())
                },
            )
        }
    }
}
