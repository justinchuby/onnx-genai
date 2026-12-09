//! Node-local random streams shared with the native CPU and CUDA providers.

use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView,
    random::{Distribution, Generator, OPS},
};
use onnx_runtime_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph, diagnostic,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, word_grid},
    unary_shader::append_portable_trig,
};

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
                let handle = compile(
                    &self.backend.builder_api,
                    count,
                    mode == 1,
                    low_or_mean,
                    high_or_scale,
                )?;
                &cache
                    .insert((
                        count,
                        DeviceGraph {
                            handle,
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

pub(super) const READ_STATE: &str = r#"
  int4 state_bits = args.seed_words.Read(0, 0, 0);
  uint key_lo = ucl::Reinterpret<int, uint>(state_bits.x);
  uint key_hi = ucl::Reinterpret<int, uint>(state_bits.y);
  uint start_lo = ucl::Reinterpret<int, uint>(state_bits.z);
  uint start_hi = ucl::Reinterpret<int, uint>(state_bits.w);
"#;

pub(super) const RANDOM_WORDS: &str = r#"
    uint2 random_bits = ucl::Init<uint2>(0u);
    for (int word_index = 0; word_index < args.words_per_sample; ++word_index) {
      uint advance = ucl::Convert<uint>(element) * ucl::Convert<uint>(args.words_per_sample) +
                     ucl::Convert<uint>(word_index);
      uint lo = start_lo + advance;
      uint hi = start_hi;
      if (lo < start_lo) { hi += 1u; }
      for (int stage = 0; stage < 3; ++stage) {
        uint multiplier_lo = 0x7f4a7c15u;
        uint multiplier_hi = 0x9e3779b9u;
        if (stage > 0) {
          uint shift = 30u;
          multiplier_lo = 0x1ce4e5b9u;
          multiplier_hi = 0xbf58476du;
          if (stage == 2) {
            shift = 27u;
            multiplier_lo = 0x133111ebu;
            multiplier_hi = 0x94d049bbu;
          }
          lo ^= (lo >> shift) | (hi << (32u - shift));
          hi ^= hi >> shift;
        }
        // High word of lo * multiplier_lo via four 16-bit products.
        uint a_lo = lo & 0xffffu;
        uint a_hi = lo >> 16u;
        uint b_lo = multiplier_lo & 0xffffu;
        uint b_hi = multiplier_lo >> 16u;
        uint cross_lo = a_hi * b_lo + ((a_lo * b_lo) >> 16u);
        uint cross_hi = a_lo * b_hi + (cross_lo & 0xffffu);
        uint carry = a_hi * b_hi + (cross_lo >> 16u) + (cross_hi >> 16u);
        hi = hi * multiplier_lo + lo * multiplier_hi + carry;
        lo *= multiplier_lo;
        if (stage == 0) {
          lo += key_lo;
          hi += key_hi;
          if (lo < key_lo) { hi += 1u; }
        }
      }
      random_bits[word_index] = hi ^ (hi >> 31u);
    }
"#;

const RESULT_LOOP: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int element = 4 * slice + lane;
    if (element >= args.output.Channels()) continue;
"#;

const NORMAL_SETUP: &str = r#"
    // Half-bin offsets keep the Box-Muller transform away from log(0).
    float radial = (ucl::Convert<float>(random_bits.x >> 9u) + 0.5f) * 0.00000011920928955078125f;
    float angle = (ucl::Convert<float>(random_bits.y >> 9u) + 0.5f) * 0.00000011920928955078125f;
    // Normalize the positive, normal radial input to a tight interval
    // around one. This also keeps log stable when radial is close to one.
    uint radial_bits = ucl::Reinterpret<float, uint>(radial);
    int exponent = ucl::Convert<int>(radial_bits >> 23u) - 127;
    float mantissa = ucl::Reinterpret<uint, float>((radial_bits & 0x7fffffu) | 0x3f800000u);
    if (mantissa > 1.41421356237f) {
      mantissa *= 0.5f;
      exponent += 1;
    }
    float z = (mantissa - 1.0f) / (mantissa + 1.0f);
    float zz = z * z;
    float radial_log = ucl::Convert<float>(exponent) * 0.69314718056f +
        2.0f * z * (1.0f + zz * (1.0f / 3.0f + zz * (1.0f / 5.0f +
                                               zz * (1.0f / 7.0f + zz / 9.0f))));
    float value = 6.283185307179586f * angle;
"#;

const NORMAL_STORE: &str = r#"
    float standard = sqrt(-2.0f * radial_log) * value;
    result[lane] = args.offset + args.endpoint * standard;
"#;

const UNIFORM_STORE: &str = r#"
    float unit = ucl::Convert<float>(random_bits.x >> 8u) * 0.000000059604644775390625f;
    // Interpolate across zero without overflowing high - low in FP32.
    float value = args.offset * (1.0f - unit) + args.endpoint * unit;
    result[lane] = clamp(value, args.offset, args.highest_value);
"#;

fn compile(
    api: &Api,
    count: i32,
    normal: bool,
    offset: f32,
    endpoint: f32,
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    if !offset.is_finite() || !endpoint.is_finite() {
        return Err(failure(
            "distribution parameters must fit finite FP32 values",
        ));
    }
    let mut builder = Builder::new(api)?;
    let state = builder.word_input([1, 1, 1, 4])?;
    let grid = word_grid(count as usize);
    let mut source = flat_program(grid, &[READ_STATE, RESULT_LOOP, RANDOM_WORDS]);
    if normal {
        source.push_str(NORMAL_SETUP);
        append_portable_trig(&mut source, false);
        source.push_str(NORMAL_STORE);
    } else {
        source.push_str(UNIFORM_STORE);
    }
    source.push_str("  }\n  args.output.Write(result, 0, 0, slice);\n}\n");
    let bits = |value: f32| format!("ucl::Reinterpret<uint, float>(0x{:08x}u)", value.to_bits());
    // Use bit-exact constants so signed zeros and FP32 extrema survive translation.
    let highest = if offset < endpoint {
        endpoint.next_down()
    } else {
        offset
    };
    let source = source
        .replace("args.words_per_sample", if normal { "2" } else { "1" })
        .replace("args.offset", &bits(offset))
        .replace("args.endpoint", &bits(endpoint))
        .replace("args.highest_value", &bits(highest));
    let output = builder.named_shader_grid(
        [(c"seed_words", state)],
        [1, 1, 1, count],
        Some(grid),
        &source,
    )?;
    builder.finish(&[output])
}
