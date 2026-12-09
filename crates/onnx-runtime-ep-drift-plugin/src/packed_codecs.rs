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
    region::builder::{Builder, WordFormat},
    word_buffer::{WordInput, with_word_output},
};

pub(super) fn is_dequantize(node: &Node, opset: u64) -> bool {
    node.is_default_domain() && opset >= 29 && node.op_type == "DequantizePacked"
}

fn dequantize_geometry(metadata: &Metadata) -> Option<[i32; 5]> {
    if !matches!(
        metadata.format(),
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
    ) {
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
            let [count, format, block, bytes, storage] = self.geometry;
            let mut builder = Builder::new(&self.backend.builder_api)?;
            let input = builder.word_input([1, 1, 1, (count / block * bytes + 3) / 4])?;
            let source = [DECODE_START, &decode_program(format), DECODE_END]
                .concat()
                .replace("args.block", &block.to_string())
                .replace("args.bytes", &bytes.to_string());
            let result = builder.named_shader([(c"src", input)], [1, 1, 1, count], &source)?;
            let packed = match storage {
                1 => Some(WordFormat::Float16),
                2 => Some(WordFormat::BFloat16),
                _ => None,
            };
            let handle = builder.finish_flat_float(result, count, packed)?;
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

fn packed_byte(position: &str) -> String {
    let word = format!("(({position}) / 4)");
    format!(
        "((ucl::Reinterpret<int, uint>(args.src.Read(0, 0, {word} / 4)[{word} % 4]) >> ucl::Convert<uint>(8 * (({position}) % 4))) & 255u)"
    )
}

fn read(code: &mut String, name: &str, offset: &str) {
    use std::fmt::Write;
    writeln!(
        code,
        "    uint {name} = {};",
        packed_byte(&format!("base + ({offset})"))
    )
    .unwrap();
}

fn half(code: &mut String, name: &str, offset: i32) {
    use std::fmt::Write;
    writeln!(code, "    float {name} = 0.0f;").unwrap();
    writeln!(
        code,
        "    uint {name}_bits = {} | ({} << 8u);",
        packed_byte(&format!("base + {offset}")),
        packed_byte(&format!("base + {}", offset + 1)),
    )
    .unwrap();
    code.push_str(
        &HALF
            .replace("BITS", &format!("{name}_bits"))
            .replace("VALUE", name),
    );
}

fn decode_program(format: i32) -> String {
    use std::fmt::Write;
    let mut code = String::new();
    match format {
        2 | 3 | 6..=9 => {
            let affine = matches!(format, 3 | 7);
            half(&mut code, "delta", 0);
            if format >= 8 {
                read(
                    &mut code,
                    "byte",
                    if format == 8 { "2 + i" } else { "4 + i" },
                );
                code.push_str(Q8);
            } else {
                let five = format >= 6;
                let metadata = if affine { 4 } else { 2 };
                let low = metadata + if five { 4 } else { 0 };
                read(&mut code, "low", &format!("{low} + i % 16"));
                code.push_str("    uint q = (low >> ucl::Convert<uint>(4 * (i / 16))) & 15u;\n");
                if five {
                    read(&mut code, "high", &format!("{metadata} + i / 8"));
                    code.push_str("    q |= ((high >> ucl::Convert<uint>(i % 8)) & 1u) << 4u;\n");
                }
                if affine {
                    half(&mut code, "minimum", 2);
                    code.push_str("    result[lane] = delta * ucl::Convert<float>(q) + minimum;\n");
                } else {
                    let zero = if five { 16 } else { 8 };
                    writeln!(code, "    result[lane] = delta * ucl::Convert<float>(ucl::Convert<int>(q) - {zero});").unwrap();
                }
            }
        }
        10 | 11 => {
            let offset = if format == 10 { 16 } else { 32 };
            read(
                &mut code,
                "code_byte",
                &format!("{offset} + (i / 128) * 32 + i % 32"),
            );
            code.push_str(
                "    uint q = (code_byte >> ucl::Convert<uint>(2 * ((i / 32) % 4))) & 3u;\n",
            );
            if format == 10 {
                read(&mut code, "scale_byte", "i / 16");
                half(&mut code, "delta", 80);
                half(&mut code, "minimum", 82);
                code.push_str(Q2K);
            } else {
                read(&mut code, "high", "i % 32");
                read(&mut code, "scale_low", "96 + (i / 16) % 8");
                read(&mut code, "scale_high", "104 + (i / 16) % 4");
                half(&mut code, "delta", 108);
                code.push_str(Q3K);
            }
        }
        12 | 13 => {
            let offset = if format == 12 { 16 } else { 48 };
            read(
                &mut code,
                "code_byte",
                &format!("{offset} + (i / 64) * 32 + i % 32"),
            );
            code.push_str(
                "    uint q = (code_byte >> ucl::Convert<uint>(4 * ((i / 32) % 2))) & 15u;\n",
            );
            if format == 13 {
                read(&mut code, "high", "16 + i % 32");
                code.push_str("    q |= ((high >> ucl::Convert<uint>(i / 32)) & 1u) << 4u;\n");
            }
            half(&mut code, "delta", 0);
            half(&mut code, "minimum", 2);
            read(&mut code, "coeff_byte", "4 + i / 32");
            read(&mut code, "offset_byte", "8 + i / 32");
            read(&mut code, "upper_byte", "i / 32");
            code.push_str(Q45K);
        }
        14 => {
            read(&mut code, "low", "(i / 128) * 64 + i % 64");
            read(&mut code, "upper", "128 + (i / 128) * 32 + i % 32");
            read(&mut code, "coeff_byte", "192 + i / 16");
            half(&mut code, "delta", 208);
            code.push_str(Q6K);
        }
        _ => unreachable!("geometry accepts only supported GGUF codecs"),
    }
    code
}

const DECODE_START: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;

  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    int i = index % args.block;
    int base = (index / args.block) * args.bytes;
"#;

const DECODE_END: &str = r#"
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const HALF: &str = r#"
  {
    uint fraction = BITS & 1023u;
    uint sign = (BITS & 0x8000u) << 16u;
    uint exponent = (BITS >> 10u) & 31u;
    uint widened = sign;
    if (exponent == 31u) {
      widened = sign | 0x7f800000u | (fraction << 13u);
    } else if (exponent != 0u) {
      widened = sign | ((exponent + 112u) << 23u) | (fraction << 13u);
    } else if (fraction != 0u) {
      uint power = 113u;
      while (fraction < 1024u) {
        fraction <<= 1u;
        power -= 1u;
      }
      widened = sign | (power << 23u) | ((fraction & 1023u) << 13u);
    }
    VALUE = ucl::Reinterpret<uint, float>(widened);
  }
"#;

const Q8: &str = r#"
    int q = ucl::Convert<int>(byte ^ 128u) - 128;
    result[lane] = delta * ucl::Convert<float>(q);
"#;

const Q2K: &str = r#"
    float coefficient = delta * ucl::Convert<float>(scale_byte & 15u);
    float offset = minimum * ucl::Convert<float>(scale_byte >> 4u);
    result[lane] = coefficient * ucl::Convert<float>(q) - offset;
"#;

const Q3K: &str = r#"
    uint low = (scale_low >> ucl::Convert<uint>(4 * (i / 128))) & 15u;
    uint upper = (scale_high >> ucl::Convert<uint>(2 * (i / 64))) & 3u;
    int coefficient = ucl::Convert<int>(low | (upper << 4u)) - 32;
    int digit = ucl::Convert<int>(q) -
        4 * (1 - ucl::Convert<int>((high >> ucl::Convert<uint>(i / 32)) & 1u));
    result[lane] = (delta * ucl::Convert<float>(coefficient)) * ucl::Convert<float>(digit);
"#;

const Q45K: &str = r#"
    uint coefficient = coeff_byte & 63u;
    uint offset = offset_byte & 63u;
    if (i >= 128) {
      coefficient = (offset_byte & 15u) | ((upper_byte >> 6u) << 4u);
      offset = (offset_byte >> 4u) | ((coeff_byte >> 6u) << 4u);
    }
    float scaled = delta * ucl::Convert<float>(coefficient);
    result[lane] = scaled * ucl::Convert<float>(q) - minimum * ucl::Convert<float>(offset);
"#;

const Q6K: &str = r#"
    uint q = (low >> ucl::Convert<uint>(4 * ((i / 64) % 2))) & 15u;
    uint high = (upper >> ucl::Convert<uint>(2 * ((i / 32) % 4))) & 3u;
    int digit = ucl::Convert<int>(q | (high << 4u)) - 32;
    int coefficient = ucl::Convert<int>(coeff_byte ^ 128u) - 128;
    result[lane] = (delta * ucl::Convert<float>(coefficient)) * ucl::Convert<float>(digit);
"#;
