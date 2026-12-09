use std::ptr::NonNull;

use onnx_runtime_ep_api::Result;

use super::Operation;
use crate::region::builder::{Api, Builder, ReductionPrimitive, UnaryPrimitive, Value};

pub(super) fn compile(
    api: &Api,
    operation: Operation,
    input_shape: [i32; 4],
    axes_mask: u32,
    noop: bool,
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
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

/// Dispatch one work item per scan line. Channel scans traverse the lanes
/// inside each slice in the same order as the logical tensor values.
pub(super) fn scan(
    api: &Api,
    shape: [i32; 4],
    axis: usize,
    scan: super::Scan,
    product: bool,
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let mut builder = Builder::new(api)?;
    let input = builder.float_input(shape)?;
    let coordinates = ["b", "y", "x", "s"];
    let mut extents = shape;
    extents[3] = 1 + (shape[3] - 1) / 4;
    let mut lines = extents;
    lines[axis] = 1;
    let [batches, height, width, slices] = lines;
    let grid = [width * batches, height, slices];
    let mut source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int linear = ucl::GetGlobalId<0>();
  int x = linear / {batches};
  int b = linear % {batches};
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= {width} || y >= {height} || s >= {slices}) return;
"#
    );
    let loop_header = |index: &str, size: &str| {
        if scan.reverse {
            format!("  for ({index} = {size} - 1; {index} >= 0; --{index}) {{\n")
        } else {
            format!("  for ({index} = 0; {index} < {size}; ++{index}) {{\n")
        }
    };
    let (identity, combine) = if product {
        ("1.0f", "*=")
    } else {
        ("0.0f", "+=")
    };
    let outer = loop_header(coordinates[axis], &extents[axis].to_string());
    if axis == 3 {
        source.push_str(&format!("  float accum = {identity};\n{outer}"));
        source.push_str(
            r#"
    float4 values = args.src.Read(x, y, s, b);
    float4 result = ucl::Init<float4>(0.0f);
    int count = min(4, args.src.Channels() - s * 4);
    int lane;
"#,
        );
        source.push_str(&loop_header("lane", "count"));
        if scan.exclusive {
            source.push_str("      result[lane] = accum;\n");
        }
        source.push_str(&format!("      accum {combine} values[lane];\n"));
        if !scan.exclusive {
            source.push_str("      result[lane] = accum;\n");
        }
        source.push_str("    }\n    args.output.Write(result, x, y, s, b);\n");
    } else {
        source.push_str(&format!(
            "  float4 accum = ucl::Init<float4>({identity});\n{outer}"
        ));
        if scan.exclusive {
            source.push_str("    args.output.Write(accum, x, y, s, b);\n");
        }
        source.push_str(&format!("    accum {combine} args.src.Read(x, y, s, b);\n"));
        if !scan.exclusive {
            source.push_str("    args.output.Write(accum, x, y, s, b);\n");
        }
    }
    source.push_str("  }\n}\n");
    let output = builder.named_shader_grid([(c"src", input)], shape, Some(grid), &source)?;
    builder.finish(&[output])
}
