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
