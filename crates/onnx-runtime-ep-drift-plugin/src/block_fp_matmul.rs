use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic,
    lowering_binary::ElementwiseOperation,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, Value, WordFormat, word_grid},
    word_buffer::{WordInput, with_word_output},
};

pub(super) const OP: &str = "MatMulBlockQuantizedFp8Weight";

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
            let handle = compile_fp8(&self.backend.builder_api, geometry)?;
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

fn count(a: i32, b: i32) -> Result<i32> {
    a.checked_mul(b)
        .filter(|&count| (1..=i32::MAX - 3).contains(&count))
        .ok_or_else(|| {
            EpError::KernelFailed("ML Drift block FP MatMul exceeds GPU index limits".into())
        })
}

fn format(flags: i32) -> WordFormat {
    if flags & 1 != 0 {
        WordFormat::BFloat16
    } else {
        WordFormat::Float16
    }
}

fn round_storage(
    builder: &mut Builder<'_>,
    input: Value,
    count: i32,
    format: WordFormat,
) -> Result<Value> {
    let packed = builder.cast_float16_words(input, count, format, false)?;
    builder.cast_float16_words(packed, count, format, true)
}

fn project(
    builder: &mut Builder<'_>,
    input: Value,
    weights: Value,
    [rows, k, n]: [i32; 3],
    format: WordFormat,
) -> Result<Value> {
    let weights = round_storage(builder, weights, count(k, n)?, format)?;
    let weights = builder.reshape(weights, [1, 1, n, k])?;
    let weights = builder.transpose(weights, [0, 1, 3, 2], [1, 1, k, n])?;
    let input = builder.reshape(input, [1, 1, rows, k])?;
    let product = builder.batched_matmul(input, weights, [1, 1, rows, n])?;
    builder.reshape(product, [1, 1, 1, count(rows, n)?])
}

fn finish(
    mut builder: Builder<'_>,
    mut output: Value,
    rows: i32,
    n: i32,
    format: WordFormat,
    bias: bool,
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let elements = count(rows, n)?;
    if bias {
        let bias = builder.flat_float_input(n, Some(format))?;
        let product = round_storage(&mut builder, output, elements, format)?;
        let shape = [1, 1, rows, n];
        let product = builder.reshape(product, shape)?;
        let sum = builder.elementwise(ElementwiseOperation::Add, product, bias, shape)?;
        output = builder.reshape(sum, [1, 1, 1, elements])?;
    }
    builder.finish_flat_float(output, elements, Some(format))
}

fn compile_fp8(
    api: &Api,
    [rows, k, n, block, flags]: [i32; 5],
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let x_count = count(rows, k)?;
    let w_count = count(n, k)?;
    let groups = 1 + (k - 1) / block;
    let format = format(flags);
    let mut builder = Builder::new(api)?;
    let mut input = builder.flat_float_input(x_count, Some(format))?;
    let weights = builder.word_input([1, 1, 1, 1 + (w_count - 1) / 4])?;
    let scales = builder.float_input([1, 1, 1, count(n, groups)?])?;
    if flags & 2 != 0 {
        let scale = builder.float_input([1, 1, 1, 1])?;
        let grid = word_grid(x_count as usize);
        let source = flat_program(grid, &[FP8_ACTIVATION]);
        input = builder.named_shader_grid(
            [(c"src", input), (c"scale", scale)],
            [1, 1, 1, x_count],
            Some(grid),
            &source,
        )?;
        input = round_storage(&mut builder, input, x_count, format)?;
    }
    let grid = word_grid(w_count as usize);
    let source = flat_program(grid, &[FP8_WEIGHT])
        .replace("args.k", &k.to_string())
        .replace("args.block", &block.to_string())
        .replace("args.groups", &groups.to_string());
    let weights = builder.named_shader_grid(
        [(c"packed_weights", weights), (c"scales", scales)],
        [1, 1, 1, w_count],
        Some(grid),
        &source,
    )?;
    let output = project(&mut builder, input, weights, [rows, k, n], format)?;
    finish(builder, output, rows, n, format, flags & 4 != 0)
}

pub(super) fn compile_fp4(
    api: &Api,
    [rows, k, n, block, flags]: [i32; 5],
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let format = format(flags);
    let mut builder = Builder::new(api)?;
    let output = if k == 0 {
        // Keep a runtime source for the empty product on GLES.
        let global_scale = builder.float_input([1, 1, 1, 1])?;
        let y_count = count(rows, n)?;
        let grid = word_grid(y_count as usize);
        let source = flat_program(grid, &[FP4_EMPTY]);
        builder.named_shader_grid(
            [(c"global_scale", global_scale)],
            [1, 1, 1, y_count],
            Some(grid),
            &source,
        )?
    } else {
        let input = builder.flat_float_input(count(rows, k)?, Some(format))?;
        let w_count = count(n, k)?;
        let groups = 1 + (k - 1) / block;
        let weights = builder.word_input([1, 1, 1, 1 + (w_count - 1) / 8])?;
        let scales = builder.word_input([1, 1, 1, 1 + (count(n, groups)? - 1) / 4])?;
        let global_scale = builder.float_input([1, 1, 1, 1])?;
        let grid = word_grid(w_count as usize);
        let source = flat_program(grid, &[FP4_WEIGHT])
            .replace("args.k", &k.to_string())
            .replace("args.block", &block.to_string())
            .replace("args.groups", &groups.to_string());
        let weights = builder.named_shader_grid(
            [
                (c"weights", weights),
                (c"scales", scales),
                (c"global_scale", global_scale),
            ],
            [1, 1, 1, w_count],
            Some(grid),
            &source,
        )?;
        project(&mut builder, input, weights, [rows, k, n], format)?
    };
    finish(builder, output, rows, n, format, flags & 2 != 0)
}

const FP8_ACTIVATION: &str = r#"
  float factor = args.scale.Read(0, 0, 0).x;
  float4 data = args.src.Read(0, 0, slice);
  float4 values = ucl::Init<float4>(0.0f);
  if (factor != 0.0f) {
    for (int lane = 0; lane < 4; ++lane) {
      float value = data[lane] / factor;
      uint bits = ucl::Reinterpret<float, uint>(value);
      if ((bits & 0x7fffffffu) > 0x7f800000u) {
        values[lane] = value;
        continue;
      }
      float magnitude = min(fabs(value), 448.0f);
      float step = 0.001953125f;
      if (magnitude >= 0.015625f) {
        uint exponent = (ucl::Reinterpret<float, uint>(magnitude) >> 23u) & 255u;
        step = ucl::Reinterpret<uint, float>((exponent - 3u) << 23u);
      }
      float scaled = magnitude / step;
      float base = floor(scaled);
      float fraction = scaled - base;
      if (fraction > 0.5f || (fraction == 0.5f && (ucl::Convert<int>(base) & 1) != 0)) {
        base += 1.0f;
      }
      float rounded = min(base * step, 448.0f);
      uint signed_bits = ucl::Reinterpret<float, uint>(rounded) | (bits & 0x80000000u);
      values[lane] = ucl::Reinterpret<uint, float>(signed_bits) * factor;
    }
  }
  args.output.Write(values, 0, 0, slice);
}
"#;

const FP8_WEIGHT: &str = r#"
  float4 values = ucl::Init<float4>(0.0f);
  int4 words = args.packed_weights.Read(0, 0, slice / 4);
  uint raw = ucl::Reinterpret<int, uint>(words[slice % 4]);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    uint code = (raw >> ucl::Convert<uint>(lane * 8)) & 255u;
    uint sign = (code & 128u) << 24u;
    uint exponent = (code >> 3u) & 15u;
    uint mantissa = code & 7u;
    float magnitude = ucl::Convert<float>(mantissa) * 0.001953125f;
    if (exponent != 0u) {
      magnitude = ucl::Reinterpret<uint, float>(((exponent + 120u) << 23u) | (mantissa << 20u));
    }
    if (exponent == 15u && mantissa == 7u) {
      magnitude = ucl::Reinterpret<uint, float>(0x7f800000u | ((mantissa + 1u) << 19u));
    }
    float signed_value = ucl::Reinterpret<uint, float>(ucl::Reinterpret<float, uint>(magnitude) | sign);
    int scale_index = (index / args.k) * args.groups + (index % args.k) / args.block;
    values[lane] = signed_value * args.scales.Read(0, 0, scale_index / 4)[scale_index % 4];
  }
  args.output.Write(values, 0, 0, slice);
}
"#;

const FP4_WEIGHT: &str = r#"
  int word = slice / 2;
  uint weight_word = ucl::Reinterpret<int, uint>(args.weights.Read(0, 0, word / 4)[word % 4]);
  float global_scale = args.global_scale.Read(0, 0, 0).x;
  float4 result = args.output::zero_value;
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    uint shift = ucl::Convert<uint>(4 * (index % 8));
    uint nibble = (weight_word >> shift) & 15u;
    uint exponent = (nibble >> 1u) & 3u;
    uint fraction = nibble & 1u;
    uint sign = (nibble & 8u) << 28u;
    uint magnitude = fraction == 0u ? 0u : 0x3f000000u;
    if (exponent != 0u) {
      magnitude = ((exponent + 126u) << 23u) | (fraction << 22u);
    }
    float decoded = ucl::Reinterpret<uint, float>(sign | magnitude);

    // Each logical K element chooses its own block; a nibble pair may
    // straddle a block boundary when the block size is odd.
    int scale_index = (index / args.k) * args.groups + (index % args.k) / args.block;
    int scale_word = scale_index / 4;
    uint raw = ucl::Reinterpret<int, uint>(args.scales.Read(0, 0, scale_word / 4)[scale_word % 4]);
    uint code = (raw >> ucl::Convert<uint>(8 * (scale_index % 4))) & 255u;
    uint exp8 = (code >> 3u) & 15u;
    uint mantissa = code & 7u;
    float scale = ucl::Convert<float>(mantissa) * 0.001953125f;
    if (exp8 != 0u) {
      scale = ucl::Reinterpret<uint, float>(((exp8 + 120u) << 23u) | (mantissa << 20u));
    }
    if (exp8 == 15u && mantissa == 7u) {
      scale = ucl::Reinterpret<uint, float>(0x7f800000u | ((mantissa + 1u) << 19u));
    }
    scale = ucl::Reinterpret<uint, float>(ucl::Reinterpret<float, uint>(scale) | ((code & 128u) << 24u));
    result[lane] = decoded * (scale * global_scale);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const FP4_EMPTY: &str = r#"
  uint raw = ucl::Reinterpret<float, uint>(args.global_scale.Read(0, 0, 0).x);
  float zero = ucl::Reinterpret<uint, float>(raw & 0u);
  args.output.Write(ucl::Init<float4>(zero), 0, 0, slice);
}
"#;
