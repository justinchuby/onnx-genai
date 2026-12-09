use std::{ffi::c_void, ptr::NonNull};

use onnx_runtime_ep_api::Result;

use super::Operation;
use crate::region::builder::{Api, Builder, ReductionPrimitive, UnaryPrimitive, Value};

pub(super) fn compile(
    api: &Api,
    operation: Operation,
    input_shape: [i32; 4],
    axes_mask: u32,
    noop: bool,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    let input = builder.float_input(input_shape)?;
    if noop {
        return builder.finish(&[input]);
    }
    use Operation::*;
    use ReductionPrimitive as Reduce;

    let mut result = match operation {
        L1 => builder.unary(input, UnaryPrimitive::Abs)?,
        L2 | SumSquare => builder.unary(input, UnaryPrimitive::Square)?,
        _ => input,
    };
    if axes_mask != 0 {
        let primitive = match operation {
            Product => Reduce::Product,
            Max | LogSumExp => Reduce::Maximum,
            Min => Reduce::Minimum,
            Mean => Reduce::Mean,
            _ => Reduce::Sum,
        };
        result = builder.reduce(result, primitive, axes_mask)?;
        if matches!(operation, LogSumExp) {
            let maximum = result;
            let shifted = builder.named_shader(
                [(c"src", input), (c"maximum", maximum)],
                input_shape,
                SHIFTED_EXP,
            )?;
            let sum = builder.reduce(shifted, Reduce::Sum, axes_mask)?;
            let log_sum = builder.unary(sum, UnaryPrimitive::Log)?;
            result = builder.add(log_sum, maximum)?;
        }
        if matches!(operation, Min | Max | LogSumExp) {
            result = propagate_nan(&mut builder, input, result, axes_mask)?;
        }
    }
    result = match operation {
        L2 => builder.unary(result, UnaryPrimitive::Sqrt)?,
        LogSum => builder.unary(result, UnaryPrimitive::Log)?,
        _ => result,
    };
    builder.finish(&[result])
}

fn propagate_nan(
    builder: &mut Builder<'_>,
    input: Value,
    result: Value,
    axes_mask: u32,
) -> Result<Value> {
    let nan = builder.named_shader([(c"src", input)], input.shape(), NAN_MASK)?;
    let any_nan = builder.reduce(nan, ReductionPrimitive::Maximum, axes_mask)?;
    builder.named_shader(
        [(c"src", result), (c"mask", any_nan)],
        result.shape(),
        APPLY_NAN_MASK,
    )
}

const SHIFTED_EXP: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;

  bool broadcast_channels = args.maximum.Channels() == 1 && args.output.Channels() != 1;
  float4 values = args.src.Read(x, y, s, b);
  float4 maximum = args.maximum.Read(args.maximum.Width() == 1 ? 0 : x,
      args.maximum.Height() == 1 ? 0 : y, broadcast_channels ? 0 : s,
      args.maximum.Batch() == 1 ? 0 : b);
  if (broadcast_channels) maximum = ucl::Init<float4>(maximum.x);

  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    if (s * 4 + lane < args.output.Channels()) {
      uint magnitude = ucl::Reinterpret<float, uint>(maximum[lane]) & 0x7fffffffu;
      if (magnitude == 0x7f800000u) {
        result[lane] = values[lane] == maximum[lane] ? 1.0f : 0.0f;
      } else {
        result[lane] = exp(values[lane] - maximum[lane]);
      }
    }
  }
  args.output.Write(result, x, y, s, b);
}
"#;

const NAN_MASK: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;

  float4 values = args.src.Read(x, y, s, b);
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    uint magnitude = ucl::Reinterpret<float, uint>(values[lane]) & 0x7fffffffu;
    result[lane] = magnitude > 0x7f800000u ? 1.0f : 0.0f;
  }
  args.output.Write(result, x, y, s, b);
}
"#;

const APPLY_NAN_MASK: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;

  float4 result = args.src.Read(x, y, s, b);
  float4 mask = args.mask.Read(x, y, s, b);
  for (int lane = 0; lane < 4; ++lane) {
    if (mask[lane] > 0.0f) {
      result[lane] = ucl::Reinterpret<uint, float>(0x7fc00000u);
    }
  }
  args.output.Write(result, x, y, s, b);
}
"#;
