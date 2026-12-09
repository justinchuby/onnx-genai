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
pub(super) const TRANSPOSED_RHS_DECODE: &str = r#"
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
    for (int out = 0; out < 4; ++out) {
      int column = 4 * slice + out;
      if (column >= args.output.Channels()) continue;
      float4 weight = args.right.Read(column, rhs_batch, k / 4);
      sum[out] += x.x * weight.x;
      if (k + 1 < inner) sum[out] += x.y * weight.y;
      if (k + 2 < inner) sum[out] += x.z * weight.z;
      if (k + 3 < inner) sum[out] += x.w * weight.w;
    }
  }
  sum.x = ucl::SubGroupReduceAdd(sum.x);
  sum.y = ucl::SubGroupReduceAdd(sum.y);
  sum.z = ucl::SubGroupReduceAdd(sum.z);
  sum.w = ucl::SubGroupReduceAdd(sum.w);
  if (lane == 0) args.output.Write(sum, 0, batch, slice);
}
"#;
