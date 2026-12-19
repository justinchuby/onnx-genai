//! Direct FP32 MatMul for narrow products that read the right tensor in place.

/// Operands use canonical BHWC shapes `[1, batch, rows, inner]` and
/// `[1, right_batch, inner, columns]`. With the Drift WB/HD/slice grid, B is
/// one and the logical matrix batch occupies H. The shader reads the runtime
/// descriptor dimensions, so its source does not depend on the shape values.
pub(super) fn source(_left: [i32; 4], _right: [i32; 4]) -> String {
    SOURCE.to_owned()
}

const SOURCE: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int batch = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || batch >= args.output.Height() ||
      slice >= args.output.Slices()) {
    return;
  }
  int right_batch = args.right.Height() == 1 ? 0 : batch;
  int inner = args.left.Channels();
  float4 sum = ucl::Init<float4>(0.0f);
  for (int k = 0; k < inner; k += 4) {
    float4 a = args.left.Read(row, batch, k / 4);
    sum += a.x * args.right.Read(k, right_batch, slice);
    if (k + 1 < inner) sum += a.y * args.right.Read(k + 1, right_batch, slice);
    if (k + 2 < inner) sum += a.z * args.right.Read(k + 2, right_batch, slice);
    if (k + 3 < inner) sum += a.w * args.right.Read(k + 3, right_batch, slice);
  }
  args.output.Write(sum, row, batch, slice);
}
"#;

/// Each 32-wide subgroup reduces four output columns directly from the
/// logical FP32 RHS. The grid's Y dimension is the logical matrix batch.
pub(super) const DECODE: &str = r#"
MAIN_FUNCTION($0) {
  int lane = ucl::GetGlobalId<0>();
  int batch = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (batch >= args.output.Height() || slice >= args.output.Slices()) return;
  int right_batch = args.right.Height() == 1 ? 0 : batch;
  float4 sum = ucl::Init<float4>(0.0f);
  for (int k = lane; k < args.left.Channels(); k += 32) {
    float4 a = args.left.Read(0, batch, k / 4);
    sum += a[k % 4] * args.right.Read(k, right_batch, slice);
  }
  sum.x = ucl::SubGroupReduceAdd(sum.x);
  sum.y = ucl::SubGroupReduceAdd(sum.y);
  sum.z = ucl::SubGroupReduceAdd(sum.z);
  sum.w = ucl::SubGroupReduceAdd(sum.w);
  if (lane == 0) args.output.Write(sum, 0, batch, slice);
}
"#;

/// Use a row-major [columns, inner] RHS without materializing its transpose.
pub(crate) const TRANSPOSED_RHS_DECODE: &str = r#"
MAIN_FUNCTION($0) {
  int lane = ucl::GetGlobalId<0>();
  int batch = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (batch >= args.output.Height() || slice >= args.output.Slices()) return;
  int rhs_batch = args.right.Height() == 1 ? 0 : batch;
  int inner = args.left.Channels();
  float4 sum = ucl::Init<float4>(0.0f);
  for (int k = lane * 4; k < inner; k += 128) {
    float4 x = args.left.Read(0, batch, k / 4);
    for (int column_lane = 0; column_lane < 4; ++column_lane) {
      int column = 4 * slice + column_lane;
      if (column >= args.output.Channels()) continue;
      float4 weight = args.right.Read(column, rhs_batch, k / 4);
      sum[column_lane] += x.x * weight.x;
      if (k + 1 < inner) sum[column_lane] += x.y * weight.y;
      if (k + 2 < inner) sum[column_lane] += x.z * weight.z;
      if (k + 3 < inner) sum[column_lane] += x.w * weight.w;
    }
  }
  sum.x = ucl::SubGroupReduceAdd(sum.x);
  sum.y = ucl::SubGroupReduceAdd(sum.y);
  sum.z = ucl::SubGroupReduceAdd(sum.z);
  sum.w = ucl::SubGroupReduceAdd(sum.w);
  if (lane == 0) args.output.Write(sum, 0, batch, slice);
}
"#;

// Keep all ordered projection shaders on one eight-lane reduction.
macro_rules! ordered_tile {
    () => {
        r#"
    float p1 = ucl::SubGroupShuffleDown(partial, 1u);
    float p2 = ucl::SubGroupShuffleDown(partial, 2u);
    float p3 = ucl::SubGroupShuffleDown(partial, 3u);
    float p4 = ucl::SubGroupShuffleDown(partial, 4u);
    float p5 = ucl::SubGroupShuffleDown(partial, 5u);
    float p6 = ucl::SubGroupShuffleDown(partial, 6u);
    float p7 = ucl::SubGroupShuffleDown(partial, 7u);
    sum += partial;
    sum += p1;
    sum += p2;
    sum += p3;
    sum += p4;
    sum += p5;
    sum += p6;
    sum += p7;
"#
    };
}

// A direct column would otherwise use a native FP32 matrix product.
// Preserve its four-dot accumulation and the wide projection's eight-dot
// order. The scalar uses all 32 lanes for distinct float4 dots.
// Shift four into place per iteration so lane zero sees the original
// sequence. Clamped lanes on the final load never reach the sum in lane
// zero. The wide projection still reads one tile ahead.
// The caller guarantees full tiles and four output channels per slice.
pub(crate) fn ordered_router_body(router_slices: usize, flat: bool) -> String {
    let read_weight = if flat {
        "args.router_weights.Read(0, 0, c0 * inner_slices + k)"
    } else {
        "args.router_weights.Read(c0, 0, k)"
    };
    format!(
        r#"
    if (slice > {router_slices}) return;
    if (slice == {router_slices}) {{
      float sum = 0.0f;
      float dots = 0.0f;
      for (int first = 0; first < inner_slices; first += 4) {{
        if ((first & 31) == 0) {{
          int k = min(first + part, inner_slices - 1);
          dots = dot(args.scalar_weights.Read(0, 0, k), args.x.Read(0, 0, k));
        }}
        float v = dots;
        dots = ucl::SubGroupShuffleDown(dots, 4u);
        sum += v;
        sum += ucl::SubGroupShuffleDown(v, 1u);
        sum += ucl::SubGroupShuffleDown(v, 2u);
        sum += ucl::SubGroupShuffleDown(v, 3u);
      }}
      if (part == 0) {{
        float gate = 1.0f / (1.0f + exp(-sum));
        args.out_scalar.Write(float4(gate, 0.0f, 0.0f, 0.0f), 0, 0, 0);
      }}
    }} else {{
      int c0 = slice * 4 + part / 8;
      int lane = part % 8;
      int k = lane;
      float4 weight = {read_weight};
      float4 x = args.x.Read(0, 0, k);
      float sum = 0.0f;
      for (int first = 0; first < inner_slices; first += 8) {{
        float partial = dot(weight, x);
        k = min(first + lane + 8, inner_slices - 1);
        weight = {read_weight};
        x = args.x.Read(0, 0, k);
{ordered_tile}
      }}
      float4 result = ucl::Init<float4>(
          ucl::SubGroupBroadcast(sum, 0u), ucl::SubGroupBroadcast(sum, 8u),
          ucl::SubGroupBroadcast(sum, 16u), ucl::SubGroupBroadcast(sum, 24u));
      if (part == 0) args.out_router.Write(result, 0, 0, slice);
    }}"#,
        ordered_tile = ordered_tile!(),
    )
}

// Lanes cooperatively read each contiguous tile, then add its dot products
// in K order. Shuffles distribute only independent dot products.
pub(crate) const TRANSPOSED_RHS_ORDERED_TILES: &str = concat!(
    r#"
MAIN_FUNCTION($0) {
  int lane = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  int column = slice * 4 + lane / 8;
  int tile_lane = lane % 8;
  int inner_slices = args.left.Slices();
  float sum = 0.0f;
  for (int first = 0; first < inner_slices; first += 8) {
    int k = first + tile_lane;
    float partial = 0.0f;
    if (column < args.output.Channels() && k < inner_slices) {
      float4 weight = args.right.Read(column, 0, k);
      float4 x = args.left.Read(0, 0, k);
      partial = dot(weight, x);
    }
"#,
    ordered_tile!(),
    r#"
  }
  float4 result = ucl::Init<float4>(
      ucl::SubGroupBroadcast(sum, 0u), ucl::SubGroupBroadcast(sum, 8u),
      ucl::SubGroupBroadcast(sum, 16u), ucl::SubGroupBroadcast(sum, 24u));
  if (lane == 0) {
    args.output.Write(result, 0, 0, slice);
  }
}
"#
);

pub(crate) fn projection_pair(
    columns: u32,
    flat: bool,
    direct_column: bool,
) -> std::borrow::Cow<'static, str> {
    if direct_column {
        let body = ordered_router_body(columns as usize / 4, flat);
        format!(
            r#"
MAIN_FUNCTION($0) {{
    int slice = ucl::GetGlobalId<2>();
    int part = ucl::GetGlobalId<0>();
    int inner_slices = args.x.Slices();
{body}
}}
"#
        )
        .into()
    } else if flat {
        TRANSPOSED_RHS_SUBGROUP_PAIR
            .replace(
                "args.router_weights.Read(column, 0, k)",
                "args.router_weights.Read(0, 0, column * inner_slices + k)",
            )
            .into()
    } else {
        TRANSPOSED_RHS_SUBGROUP_PAIR.into()
    }
}

const TRANSPOSED_RHS_SUBGROUP_PAIR: &str = concat!(
    r#"
MAIN_FUNCTION($0) {
  int lane = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  bool is_scalar = slice == args.out_router.Slices();
  int column = is_scalar ? lane / 8 : slice * 4 + lane / 8;
  int tile_lane = lane % 8;
  int inner_slices = args.x.Slices();
  float sum = 0.0f;
  if (is_scalar) {
    for (int first = 0; first < inner_slices; first += 8) {
      int k = first + tile_lane;
      float partial = 0.0f;
      if (column == 0 && k < inner_slices) {
        float4 weight = args.scalar_weights.Read(0, 0, k);
        float4 x = args.x.Read(row, 0, k);
        partial = dot(weight, x);
      }
"#,
    ordered_tile!(),
    r#"
    }
  } else {
    // Accumulate lane-local partials before one subgroup reduction.
    if (column < args.out_router.Channels()) {
      for (int k = tile_lane; k < inner_slices; k += 8) {
        float4 weight = args.router_weights.Read(column, 0, k);
        float4 x = args.x.Read(row, 0, k);
        sum += dot(weight, x);
      }
    }
    sum += ucl::SubGroupShuffleDown(sum, 4u);
    sum += ucl::SubGroupShuffleDown(sum, 2u);
    sum += ucl::SubGroupShuffleDown(sum, 1u);
  }
  float4 result = ucl::Init<float4>(
      ucl::SubGroupBroadcast(sum, 0u), ucl::SubGroupBroadcast(sum, 8u),
      ucl::SubGroupBroadcast(sum, 16u), ucl::SubGroupBroadcast(sum, 24u));
  if (lane == 0) {
    if (is_scalar) {
      float4 gate = 1.0f / (ucl::Init<float4>(1.0f) + exp(-result));
      args.out_scalar.Write(gate, row, 0, 0);
    } else {
      args.out_router.Write(result, row, 0, slice);
    }
  }
}
"#
);
