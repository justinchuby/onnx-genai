//! Portable FP32 unary shaders for operators with ONNX-specific numerical behavior.

use std::fmt::Write;

use onnx_runtime_ep_api::{EpError, Result};

use super::region::builder::{Api, Builder, UnaryPrimitive, Value};

pub(super) const SOFTPLUS_OPCODE: u32 = 51;

pub(super) fn compile(
    api: &Api,
    channels: i32,
    opcode: u32,
) -> Result<crate::drift::HostExecutable> {
    let mut builder = Builder::new(api)?;
    let input = builder.float_input([1, 1, 1, channels])?;
    let output = emit(&mut builder, input, opcode)?;
    builder.finish(&[output])
}

pub(super) fn emit(builder: &mut Builder<'_>, input: Value, opcode: u32) -> Result<Value> {
    use UnaryPrimitive::*;
    let primitive = match opcode {
        6 => Neg,
        7 => Sigmoid,
        8 => Sqrt,
        20 => Abs,
        21 => Exp,
        22 => Log,
        23 => Tanh,
        24 => Ceil,
        25 => Floor,
        27 => HardSwish,
        28 => Sign,
        30 => Mish,
        38 => Gelu,
        39 => GeluTanh,
        _ => {
            let shader = shader_source(opcode)?;
            return builder.named_shader([(c"input", input)], input.shape(), &shader);
        }
    };
    builder.unary(input, primitive)
}

pub(super) fn shader_source(opcode: u32) -> Result<String> {
    let mut source = String::from(
        r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() || slice >= args.output.Slices()) return;
  float4 unary_input = args.input.Read(x, y, slice, b);
  float4 unary_result;
"#,
    );
    let expression = match opcode {
        26 => "max(unary_input, ucl::Init<float4>(0.0f))",
        31 => "ucl::Init<float4>(1.0f) / unary_input",
        32 => "unary_input / (ucl::Init<float4>(1.0f) + fabs(unary_input))",
        33 => "tan(unary_input)",
        34 => "sinh(unary_input)",
        35 => "cosh(unary_input)",
        36 => "atan(unary_input)",
        37 => "asinh(unary_input)",
        4 | 5 | 50 | SOFTPLUS_OPCODE | 64..=68 => {
            for lane in ['x', 'y', 'z', 'w'] {
                writeln!(source, "{{ float value = unary_input.{lane};").unwrap();
                match opcode {
                    4 | 5 => append_portable_trig(&mut source, opcode == 5),
                    50 => source.push_str(ROUND),
                    SOFTPLUS_OPCODE => source.push_str(SOFTPLUS),
                    64 | 65 => {
                        source.push_str(CLASSIFY);
                        source.push_str(ASIN_POLYNOMIAL);
                        source.push_str(if opcode == 64 {
                            ASIN_RESULT
                        } else {
                            ACOS_RESULT
                        });
                        source.push_str("  }\n");
                    }
                    66 | 67 => {
                        source.push_str(CLASSIFY);
                        source.push_str(if opcode == 66 { ACOSH } else { ATANH });
                    }
                    68 => source.push_str(ERF),
                    _ => unreachable!("only scalar shader opcodes enter this branch"),
                }
                writeln!(source, "  unary_result.{lane} = value; }}").unwrap();
            }
            ""
        }
        _ => {
            return Err(EpError::KernelFailed(format!(
                "ML Drift unary opcode {opcode} has no primitive or shader"
            )));
        }
    };
    if !expression.is_empty() {
        writeln!(source, "  unary_result = {expression};").unwrap();
    }
    source.push_str("  args.output.Write(unary_result, x, y, slice, b);\n}\n");
    Ok(source)
}

pub(super) fn append_portable_trig(source: &mut String, sine: bool) {
    source.push_str(TRIG_REDUCE);
    if !sine {
        source.push_str("    quadrant += 1;\n");
    }
    source.push_str(TRIG_POLYNOMIAL);
    if sine {
        source.push_str("    if ((bits & 0x80000000u) != 0u) value = -value;\n  } else { value = sin(value); }\n");
    } else {
        source.push_str("  } else { value = cos(value); }\n");
    }
}

const ROUND: &str = r#"
  uint bits = ucl::Reinterpret<float, uint>(value);
  uint magnitude = bits & 0x7fffffffu;
  if (magnitude < 0x7f800000u) {
    float absolute = fabs(value);
    float integral = floor(absolute);
    float fraction = absolute - integral;
    float even = 2.0f * floor(0.5f * integral);
    if (fraction > 0.5f || (fraction == 0.5f && integral != even)) {
      integral += 1.0f;
    }
    value = ucl::Reinterpret<uint, float>(
        ucl::Reinterpret<float, uint>(integral) | (bits & 0x80000000u));
  }
"#;

const SOFTPLUS: &str = r#"
  float exponential = exp(-fabs(value));
  float correction = exponential < 0.0001f
      ? exponential * (1.0f - 0.5f * exponential)
      : log(1.0f + exponential);
  value = max(value, 0.0f) + correction;
"#;

const ACOSH: &str = r#"if ((bits & 0x80000000u) != 0u || magnitude < 0x3f800000u ||
    magnitude > 0x7f800000u) {
  value = nan_value;
} else if (magnitude < 0x7f800000u) {
  value = value > 1.0e19f ? log(value) + 0.69314718056f : acosh(value);
}"#;

const ATANH: &str = r#"if (magnitude > 0x3f800000u) {
  value = nan_value;
} else if (magnitude == 0x3f800000u) {
  value = ucl::Reinterpret<uint, float>((bits & 0x80000000u) | 0x7f800000u);
} else if (fabs(value) > 0.0001f) {
  value = atanh(value);
}"#;

const CLASSIFY: &str = r#"
  uint bits = ucl::Reinterpret<float, uint>(value);
  uint magnitude = bits & 0x7fffffffu;
  float nan_value = ucl::Reinterpret<uint, float>((bits & 0x80000000u) | 0x7fc00000u);
"#;

const ASIN_POLYNOMIAL: &str = r#"
  if (magnitude > 0x3f800000u) {
    value = nan_value;
  } else {
    // Reduce the arcsine Taylor series to |x| <= 0.5. Driver inverse trig
    // intrinsics can lose multiple decimal places even within this range.
    float absolute = fabs(value);
    float x = absolute;
    if (absolute > 0.5f) {
      x = sqrt(0.5f * (1.0f - absolute));
    }
    float t = x * x;
    float p = 6435.0f / 557056.0f;
    p = 143.0f / 10240.0f + t * p;
    p = 231.0f / 13312.0f + t * p;
    p = 63.0f / 2816.0f + t * p;
    p = 35.0f / 1152.0f + t * p;
    p = 5.0f / 112.0f + t * p;
    p = 3.0f / 40.0f + t * p;
    p = 1.0f / 6.0f + t * p;
    float angle = x + x * t * p;
"#;

const ASIN_RESULT: &str = r#"
    if (absolute > 0.5f) {
      angle = 1.57079632679f - 2.0f * angle;
    }
    value = ucl::Reinterpret<uint, float>(
        ucl::Reinterpret<float, uint>(angle) | (bits & 0x80000000u));
"#;

const ACOS_RESULT: &str = r#"
    if (absolute <= 0.5f) {
      if (value < 0.0f) {
        angle = -angle;
      }
      value = 1.57079632679f - angle;
    } else if (value < 0.0f) {
      value = 3.14159265359f - 2.0f * angle;
    } else {
      value = 2.0f * angle;
    }
"#;

const ERF: &str = r#"
  uint bits = ucl::Reinterpret<float, uint>(value);
  uint magnitude = bits & 0x7fffffffu;
  if (magnitude > 0u && magnitude <= 0x7f800000u) {
    float x = fabs(value);
    float y;
    if (x < 0.25f) {
      float squared = x * x;
      y = 1.12837916710f * x *
          (1.0f + squared * (-1.0f / 3.0f + squared *
          (1.0f / 10.0f + squared * (-1.0f / 42.0f + squared / 216.0f))));
    } else if (x < 6.0f) {
      // Abramowitz and Stegun 7.1.26.
      float t = 1.0f / (1.0f + 0.3275911f * x);
      float polynomial = ((((1.061405429f * t - 1.453152027f) * t
          + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
      y = 1.0f - polynomial * exp(-x * x);
    } else {
      y = 1.0f;
    }
    value = ucl::Reinterpret<uint, float>(
        ucl::Reinterpret<float, uint>(y) | (bits & 0x80000000u));
  }
"#;

const TRIG_REDUCE: &str = r#"
  uint bits = ucl::Reinterpret<float, uint>(value);
  uint magnitude = bits & 0x7fffffffu;
  if (magnitude >= 0x7f800000u) {
    value = ucl::Reinterpret<uint, float>(0x7fc00000u | (bits & 0x80000000u));
  } else if (magnitude <= 0x45800000u) {
    float x = fabs(value);
    float multiple = floor(x * 0.63661977236758134f + 0.5f);
    int quadrant = ucl::Convert<int>(multiple);
    // Subtract the high multiple in integer space. The remaining terms
    // are small even if the shader compiler reassociates the FP32 sum.
    float r;
    if (magnitude >= 0x3f800000u) {
      uint exponent = (magnitude >> 23u) - 127u;
      uint fractional_bits = 14u - exponent;
      uint significand = (magnitude & 0x7fffffu) | 0x800000u;
      int high = ucl::Convert<int>(significand >> fractional_bits);
      uint fraction = significand & ((1u << fractional_bits) - 1u);
      float unit = ucl::Reinterpret<uint, float>((104u + exponent) << 23u);
      r = ucl::Convert<float>(high - quadrant * 804) * 0.001953125f +
          ucl::Convert<float>(fraction) * unit - multiple * 0.00048382679489661923f;
    } else {
      r = (x - multiple * 1.5703125f) - multiple * 0.00048382679489661923f;
    }
    float rr = r * r;
"#;

const TRIG_POLYNOMIAL: &str = r#"
    if ((quadrant & 1) == 0) {
      value = r * (1.0f + rr * (-0.166666666667f + rr *
          (0.008333333333f + rr * (-0.000198412698f + rr *
          (0.000002755732f - rr * 0.000000025052f)))));
    } else {
      value = 1.0f + rr * (-0.5f + rr * (0.041666666667f + rr *
          (-0.001388888889f + rr * (0.000024801587f - rr * 0.000000275573f))));
    }
    if ((quadrant & 2) != 0) value = -value;
"#;

// GLSL log has undefined behavior for nonpositive values and may flush subnormals.
// Classify the original FP32 bits before invoking the intrinsic.
pub(crate) const GLES_LOG: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;
  float4 value = args.src.Read(x, y, s, b);
  float4 result;
  for (int lane = 0; lane < 4; ++lane) {
    uint bits = floatBitsToUint(value[lane]);
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude == 0u) {
      result[lane] = uintBitsToFloat(0xff800000u);
    } else if (magnitude > 0x7f800000u) {
      result[lane] = value[lane];
    } else if ((bits & 0x80000000u) != 0u) {
      result[lane] = uintBitsToFloat(0x7fc00000u);
    } else if (magnitude < 0x00800000u) {
      // A positive subnormal is its integer mantissa times 2^-149.
      result[lane] = log(float(magnitude)) - 103.2789299034f;
    } else if (magnitude == 0x7f800000u) {
      result[lane] = value[lane];
    } else {
      result[lane] = log(value[lane]);
    }
  }
  args.output.Write(result, x, y, s, b);
}
"#;
