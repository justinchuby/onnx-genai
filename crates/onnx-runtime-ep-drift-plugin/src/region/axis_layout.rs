use onnx_runtime_ep_api::Result;

use super::builder::{Builder, ReductionPrimitive as Reduce, UnaryPrimitive as Unary, Value};
use crate::{
    LayoutOp, arg_reduce::select_axis_index, lowering_binary::ElementwiseOperation as Binary,
};

const HARDMAX: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;
  int src_b = args.axis == 0 ? 0 : b;
  int src_y = args.axis == 1 ? 0 : y;
  int src_x = args.axis == 2 ? 0 : x;
  int src_s = args.axis == 3 ? 0 : s;
  args.indices::type selected = args.indices.Read(src_x, src_y, src_s, src_b);
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int c = s * 4 + lane;
    int coordinate = x;
    int selected_lane = lane;
    if (args.axis == 0) {
      coordinate = b;
    } else if (args.axis == 1) {
      coordinate = y;
    } else if (args.axis == 3) {
      coordinate = c;
      selected_lane = 0;
    }
    if (c < args.output.Channels() && selected[selected_lane] == coordinate) {
      result[lane] = 1.0f;
    }
  }
  args.output.Write(result, x, y, s, b);
}
"#;

const LRN_START: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int x = linear / args.output.Batch();
  int b = linear % args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;
  float4 original = args.src.Read(x, y, s, b);
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int c = s * 4 + lane;
    if (c < args.output.Channels()) {
"#;

const LRN_LOOP: &str = r#"
      int begin = center - min(center, args.before);
      int end = center + min(args.channels - 1 - center, args.after);
      float sum = 0.0f;
      for (int i = begin; i <= end; ++i) {
"#;

const LRN_END: &str = r#"
        sum += value * value;
      }
      result[lane] = original[lane] / pow(args.bias + args.scale * sum, args.exponent);
    }
  }
  args.output.Write(result, x, y, s, b);
}
"#;

pub(crate) fn emit(
    builder: &mut Builder<'_>,
    input: Value,
    op: LayoutOp,
    [a, b, c, d]: [i32; 4],
) -> Result<Value> {
    let shape = input.shape();
    match op {
        LayoutOp::Hardmax | LayoutOp::LogSoftmax => {
            let work = if b == 0 { shape } else { [1, 1, b, c] };
            let source = builder.reshape(input, work)?;
            let axis = a as usize;
            let output = if matches!(op, LayoutOp::Hardmax) {
                let indices = select_axis_index(builder, source, work, axis, false, false)?;
                let code = HARDMAX.replace("args.axis", &a.to_string());
                builder.named_shader([(c"indices", indices)], work, &code)?
            } else {
                let axes = 1 << axis;
                let max = builder.reduce(source, Reduce::Maximum, axes)?;
                let centered = broadcast(builder, Binary::Sub, source, max)?;
                let exp = builder.unary(centered, Unary::Exp)?;
                let sum = builder.reduce(exp, Reduce::Sum, axes)?;
                let log_sum = builder.unary(sum, Unary::Log)?;
                broadcast(builder, Binary::Sub, centered, log_sum)?
            };
            builder.reshape(output, shape)
        }
        LayoutOp::LpNormalization => {
            let magnitude =
                builder.unary(input, if b == 2 { Unary::Square } else { Unary::Abs })?;
            let mut norm = builder.reduce(magnitude, Reduce::Sum, 1 << a)?;
            if b == 2 {
                norm = builder.unary(norm, Unary::Sqrt)?;
            }
            let norm = builder.tile(norm, shape)?;
            builder.named_shader([(c"source", input), (c"norm", norm)], shape, NORMALIZE)
        }
        LayoutOp::MeanVarianceNormalization => {
            let mean = builder.reduce(input, Reduce::Mean, a as u32)?;
            let centered = broadcast(builder, Binary::Sub, input, mean)?;
            let square = builder.unary(centered, Unary::Square)?;
            let variance = builder.reduce(square, Reduce::Mean, a as u32)?;
            let deviation = builder.unary(variance, Unary::Sqrt)?;
            let epsilon = builder.float_constant([1; 4], &[f32::from_bits(b as u32)])?;
            let denominator = broadcast(builder, Binary::Add, deviation, epsilon)?;
            broadcast(builder, Binary::Div, centered, denominator)
        }
        LayoutOp::LrnHeight | LayoutOp::LrnWidth | LayoutOp::LrnChannels => {
            let axis = match op {
                LayoutOp::LrnHeight => 1,
                LayoutOp::LrnWidth => 2,
                _ => 3,
            };
            let center = ["b", "y", "x", "c"][axis];
            let (x, y, slice, lane) = match axis {
                1 => ("x", "i", "s", "lane"),
                2 => ("i", "y", "s", "lane"),
                _ => ("x", "y", "i / 4", "i % 4"),
            };
            let bits = |value: u32| format!("ucl::Reinterpret<uint, float>(0x{value:08x}u)");
            let code = format!(
                "{LRN_START}int center = {center};\n{LRN_LOOP}\nfloat4 source_lanes = args.src.Read({x}, {y}, {slice}, b);\nfloat value = source_lanes[{lane}];\n{LRN_END}"
            )
            .replace("args.before", &((a - 1) / 2).to_string())
            .replace("args.after", &(a / 2).to_string())
            .replace("args.channels", &shape[axis].to_string())
            .replace("args.scale", &bits((f32::from_bits(b as u32) / a as f32).to_bits()))
            .replace("args.exponent", &bits(c as u32))
            .replace("args.bias", &bits(d as u32));
            builder.named_shader([(c"src", input)], shape, &code)
        }
        _ => unreachable!("caller dispatches primitive layouts directly"),
    }
}

fn broadcast(builder: &mut Builder<'_>, op: Binary, left: Value, right: Value) -> Result<Value> {
    let right = builder.tile(right, left.shape())?;
    builder.elementwise(op, left, right, left.shape())
}

const NORMALIZE: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() || s >= args.output.Slices()) return;
  float4 value = args.source.Read(x, y, s, b);
  float4 norm = args.norm.Read(x, y, s, b);
  float4 normalized;
  for (int lane = 0; lane < 4; ++lane) {
    float denominator = norm[lane];
    float tiny = ucl::Reinterpret<uint, float>(0x00800000u);
    if (denominator < tiny) denominator = tiny;
    normalized[lane] = value[lane] / denominator;
  }
  args.output.Write(normalized, x, y, s, b);
}
"#;
