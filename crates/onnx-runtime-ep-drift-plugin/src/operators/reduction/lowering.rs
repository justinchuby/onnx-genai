use onnx_runtime_ep_api::Result;

use super::Operation;
use crate::region::builder::{Api, Builder, ReductionPrimitive, UnaryPrimitive, Value};

pub(super) fn compile(
    api: &Api,
    operation: Operation,
    input_shape: [i32; 4],
    axes_mask: u32,
    noop: bool,
) -> Result<crate::drift::HostExecutable> {
    let mut builder = Builder::new(api)?;
    let input = builder.float_input(input_shape)?;
    if noop {
        return builder.finish(&[input]);
    }
    use Operation::*;
    use ReductionPrimitive as Reduce;

    if axes_mask != 0
        && let Some(fused) =
            try_fused_single_axis_reduction(&mut builder, operation, input, input_shape, axes_mask)?
    {
        return builder.finish(&[fused]);
    }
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

/// Fuse a single non-channel axis non-negative reduction (`B`, `H`, or `W` for
/// `L2`, `SumSquare`, or `L1`) into one slice-coalesced pass when the output
/// has enough channel slices to saturate a 32-lane SIMD group. Eliminates
/// multi-pass intermediate buffers (e.g. `Square` before `ReduceL2` on 5D
/// 3D-VAE feature maps) and avoids the 1/32 SIMD stall of Z-dispatched
/// reductions over `[1, 1, R, C]`, without altering signed `Sum`/`Mean`
/// cancellation behavior.
fn try_fused_single_axis_reduction(
    builder: &mut Builder<'_>,
    operation: Operation,
    input: Value,
    input_shape: [i32; 4],
    axes_mask: u32,
) -> Result<Option<Value>> {
    use Operation::*;
    if !matches!(operation, L1 | L2 | SumSquare) {
        return Ok(None);
    }
    let [b, h, w, c] = input_shape;
    let slices = (c + 3) / 4;
    if slices < 32 {
        return Ok(None);
    }
    let (out_shape, reduce_len, outer_a, outer_b, read_expr, write_expr) = match axes_mask {
        4 if w > 1 => (
            [b, h, 1, c],
            w,
            h,
            b,
            "args.src.Read(r, a, s, b)",
            "args.output.Write(acc, 0, a, s, b)",
        ),
        2 if h > 1 => (
            [b, 1, w, c],
            h,
            w,
            b,
            "args.src.Read(a, r, s, b)",
            "args.output.Write(acc, a, 0, s, b)",
        ),
        1 if b > 1 => (
            [1, h, w, c],
            b,
            w,
            h,
            "args.src.Read(a, b, s, r)",
            "args.output.Write(acc, a, b, s, 0)",
        ),
        _ => return Ok(None),
    };
    let accum_stmt = match operation {
        L1 => "acc += fabs(v);",
        L2 | SumSquare => "acc += v * v;",
        _ => unreachable!(),
    };
    let epilogue_stmt = match operation {
        L2 => "acc = sqrt(acc);",
        _ => "",
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int a = ucl::GetGlobalId<1>();
  int b = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || a >= {outer_a} || b >= {outer_b}) return;
  float4 acc = ucl::Init<float4>(0.0f);
  for (int r = 0; r < {reduce_len}; ++r) {{
    float4 v = {read_expr};
    {accum_stmt}
  }}
  {epilogue_stmt}
  {write_expr};
}}
"#
    );
    let wg_x = if slices >= 64 { 64 } else { 32 };
    builder
        .named_shader_workgroup(
            [(c"src", input)],
            out_shape,
            [slices, outer_a, outer_b],
            [wg_x, 1, 1],
            &source,
        )
        .map(Some)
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
) -> Result<crate::drift::HostExecutable> {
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

/// Parallel doubling scan over flat INT64 words. Each stage reads a separate
/// value from the preceding stage so device threads never race across lanes.
pub(super) fn scan_int64(
    api: &Api,
    shape: &[usize],
    axis: usize,
    scan: super::Scan,
) -> Result<crate::drift::HostExecutable> {
    let (port, grid, stages) = scan_int64_sources(shape, axis, scan)?;
    let mut builder = Builder::new(api)?;
    let mut value = builder.word_input(port)?;
    for shader in stages {
        value = builder.named_word_shader([(c"source", value)], port, Some(grid), &shader)?;
    }
    builder.finish(&[value])
}

pub(super) fn scan_int64_sources(
    shape: &[usize],
    axis: usize,
    scan: super::Scan,
) -> Result<([i32; 4], [i32; 3], Vec<String>)> {
    let invalid = || {
        onnx_runtime_ep_api::EpError::KernelFailed(format!(
            "ML Drift INT64 CumSum cannot bind shape {shape:?} and axis {axis}"
        ))
    };
    let words = onnx_runtime_ir::checked_numel(shape)
        .and_then(|n| n.checked_mul(2))
        .filter(|&n| n <= (i32::MAX - 3) as usize && n > 0)
        .ok_or_else(invalid)?;
    let length = *shape.get(axis).ok_or_else(invalid)?;
    let inner = onnx_runtime_ir::checked_numel(&shape[axis + 1..]).ok_or_else(invalid)?;
    let port = [1, 1, 1, words as i32];
    let grid = crate::region::builder::word_grid(words);
    let mut stages = Vec::new();
    let mut step = 1;
    while step < length {
        let body = format!(
            r#"
    uint low = ucl::Reinterpret<int, uint>(packed_word[lane]);
    uint high = ucl::Reinterpret<int, uint>(packed_word[lane + 1]);
    int previous = coord {direction} {step};
    if (previous >= 0 && previous < {length}) {{
      int word = (element + (previous - coord) * {inner}) * 2;
      int4 bits = args.source.Read(0, 0, word / 4);
      uint sum = low + ucl::Reinterpret<int, uint>(bits[word % 4]);
      uint carry = sum < low ? 1u : 0u;
      high += ucl::Reinterpret<int, uint>(bits[word % 4 + 1]) + carry;
      low = sum;
    }}
    result[lane] = ucl::Reinterpret<uint, int>(low);
    result[lane + 1] = ucl::Reinterpret<uint, int>(high);"#,
            direction = if scan.reverse { '+' } else { '-' },
        );
        stages.push(int64_scan_shader(grid, length, inner, &body));
        step *= 2;
    }
    if scan.exclusive {
        let body = format!(
            r#"
    int previous = coord {direction} 1;
    if (previous >= 0 && previous < {length}) {{
      int word = (element + (previous - coord) * {inner}) * 2;
      int4 bits = args.source.Read(0, 0, word / 4);
      result[lane] = bits[word % 4];
      result[lane + 1] = bits[word % 4 + 1];
    }}"#,
            direction = if scan.reverse { '+' } else { '-' },
        );
        stages.push(int64_scan_shader(grid, length, inner, &body));
    }
    Ok((port, grid, stages))
}

fn int64_scan_shader([gx, gy, _]: [i32; 3], length: usize, inner: usize, body: &str) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int slice = (ucl::GetGlobalId<2>() * {gy} + ucl::GetGlobalId<1>()) * {gx} + ucl::GetGlobalId<0>();
  if (slice >= args.output.Slices()) return;
  int4 packed_word = args.source.Read(0, 0, slice);
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; lane += 2) {{
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) break;
    int element = word / 2;
    int coord = (element / {inner}) % {length};
    {body}
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
    )
}

pub(super) fn extreme_int64(
    api: &Api,
    input: &[usize],
    output: &[usize],
    mask: u32,
    largest: bool,
) -> Result<crate::drift::HostExecutable> {
    let (source, output, grid, shader) = extreme_int64_source(input, output, mask, largest)?;
    crate::region::builder::word_shader_grid(
        api,
        [(c"source", source)],
        output,
        Some(grid),
        &shader,
    )
}

#[allow(clippy::type_complexity)]
pub(super) fn extreme_int64_source(
    input: &[usize],
    output: &[usize],
    mask: u32,
    largest: bool,
) -> Result<([i32; 4], [i32; 4], [i32; 3], String)> {
    use std::fmt::Write;

    let invalid = || {
        onnx_runtime_ep_api::EpError::KernelFailed(format!(
            "ML Drift INT64 extrema cannot bind shape {input:?} and axes mask {mask:#x}"
        ))
    };
    if input.len() > 4 {
        return Err(invalid());
    }
    let words = |shape| {
        onnx_runtime_ir::checked_numel(shape)
            .and_then(|count| count.checked_mul(2))
            .filter(|&count| count > 0 && count <= (i32::MAX - 3) as usize)
            .ok_or_else(invalid)
    };
    let input_words = words(input)?;
    let output_words = words(output)?;
    let grid = crate::region::builder::word_grid(output_words);
    let [gx, gy, _] = grid;
    let strides = onnx_runtime_ir::compute_contiguous_strides(input).map_err(|_| invalid())?;
    let mut kept_axes = String::new();
    let mut reduced_axes = String::new();
    let mut count = 1;
    for (axis, (&extent, stride)) in input.iter().zip(strides).enumerate().rev() {
        if mask & (1 << (4 - input.len() + axis)) == 0 {
            writeln!(
                kept_axes,
                "    base += (element % {extent}) * {stride}; element /= {extent};"
            )
            .unwrap();
        } else {
            writeln!(
                reduced_axes,
                "      source += (position % {extent}) * {stride}; position /= {extent};"
            )
            .unwrap();
            count *= extent;
        }
    }
    let comparison = if largest { '>' } else { '<' };
    let (initial_high, initial_low) = if largest {
        ("-2147483647 - 1", "0u")
    } else {
        ("2147483647", "0xffffffffu")
    };
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int slice = (ucl::GetGlobalId<2>() * {gy} + ucl::GetGlobalId<1>()) * {gx} + ucl::GetGlobalId<0>();
  if (slice >= args.output.Slices()) return;
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; lane += 2) {{
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) break;
    int element = word / 2;
    int base = 0;
    {kept_axes}
    int high = {initial_high};
    uint low = {initial_low};
    for (int item = 0; item < {count}; ++item) {{
      int position = item;
      int source = base;
      {reduced_axes}
      int src = source * 2;
      int4 pair = args.source.Read(0, 0, src / 4);
      uint lo = ucl::Reinterpret<int, uint>(pair[src % 4]);
      int hi = pair[src % 4 + 1];
      bool better = hi == high ? lo {comparison} low : hi {comparison} high;
      if (better) {{
        low = lo;
        high = hi;
      }}
    }}
    result[lane] = ucl::Reinterpret<uint, int>(low);
    result[lane + 1] = high;
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
    );
    Ok((
        [1, 1, 1, input_words as i32],
        [1, 1, 1, output_words as i32],
        grid,
        shader,
    ))
}
