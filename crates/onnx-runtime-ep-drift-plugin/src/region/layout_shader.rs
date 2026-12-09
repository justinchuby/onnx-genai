//! Region GPU programs built from shape-checked SSA operands.

/// Reads the canonical query, key, value and mask ports. Physical B is one
/// and H carries the logical attention batch.
pub(super) fn small_attention() -> &'static str {
    r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int batch = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || batch >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  int keys = args.key.Channels();
  int width = args.query.Channels();
  int key_batch = args.key.Height() == 1 ? 0 : batch;
  int value_batch = args.value.Height() == 1 ? 0 : batch;
  int mask_row = args.mask.Width() == 1 ? 0 : row;
  int mask_batch = args.mask.Height() == 1 ? 0 : batch;
  float scores[16];
  for (int block = 0; block < (keys + 3) / 4; ++block) {
    float4 score = ucl::Init<float4>(0.0f);
    for (int k = 0; k < width; k += 4) {
      float4 q = args.query.Read(row, batch, k / 4);
      score += q.x * args.key.Read(k, key_batch, block);
      if (k + 1 < width) score += q.y * args.key.Read(k + 1, key_batch, block);
      if (k + 2 < width) score += q.z * args.key.Read(k + 2, key_batch, block);
      if (k + 3 < width) score += q.w * args.key.Read(k + 3, key_batch, block);
    }
    if (args.mask.Channels() == 1) {
      score += ucl::Init<float4>(args.mask.Read(mask_row, mask_batch, 0).x);
    } else {
      score += args.mask.Read(mask_row, mask_batch, block);
    }
    scores[block * 4] = score.x;
    scores[block * 4 + 1] = score.y;
    scores[block * 4 + 2] = score.z;
    scores[block * 4 + 3] = score.w;
  }
  float maximum = scores[0];
  for (int k = 1; k < keys; ++k) {
    maximum = max(maximum, scores[k]);
  }
  float4 accumulated = ucl::Init<float4>(0.0f);
  float sum = 0.0f;
  for (int k = 0; k < keys; ++k) {
    float weight = exp(scores[k] - maximum);
    accumulated += weight * args.value.Read(k, value_batch, slice);
    sum += weight;
  }
  args.output.Write(accumulated / sum, row, batch, slice);
}
"#
}

/// Reads four inputs already expanded to the output shape, in a, b, yes, no order.
pub(super) fn compare_select() -> &'static str {
    r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;
  float4 a = args.a.Read(x, y, s, b);
  float4 c = args.b.Read(x, y, s, b);
  float4 t = args.yes.Read(x, y, s, b);
  float4 f = args.no.Read(x, y, s, b);
  float4 result;
  result.x = a.x == c.x ? t.x : f.x;
  result.y = a.y == c.y ? t.y : f.y;
  result.z = a.z == c.z ? t.z : f.z;
  result.w = a.w == c.w ? t.w : f.w;
  args.output.Write(result, x, y, s, b);
}
"#
}

/// Reads a single source and shifts output indices by the prepended BHWC pads.
pub(super) fn indexed_pad(before: [i32; 4], wrap: bool) -> String {
    let [pad_b, pad_h, pad_w, pad_c] = before;
    let wrap = i32::from(wrap);
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() || s >= args.output.Slices()) return;
  int src_b = b - {pad_b};
  int src_y = y - {pad_h};
  int src_x = x - {pad_w};
  if ({wrap} != 0) {{
    int n = args.src.Batch();
    int h = args.src.Height();
    int w = args.src.Width();
    src_b = src_b < 0 ? (n - ((-src_b) % n)) % n : src_b % n;
    src_y = src_y < 0 ? (h - ((-src_y) % h)) % h : src_y % h;
    src_x = src_x < 0 ? (w - ((-src_x) % w)) % w : src_x % w;
  }} else {{
    src_b = clamp(src_b, 0, args.src.Batch() - 1);
    src_y = clamp(src_y, 0, args.src.Height() - 1);
    src_x = clamp(src_x, 0, args.src.Width() - 1);
  }}
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int channel = s * 4 + lane;
    if (channel < args.output.Channels()) {{
      int src_c = channel - {pad_c};
      int c = args.src.Channels();
      if ({wrap} != 0) {{
        src_c = src_c < 0 ? (c - ((-src_c) % c)) % c : src_c % c;
      }} else {{
        src_c = clamp(src_c, 0, c - 1);
      }}
      float4 packed_lanes = args.src.Read(src_x, src_y, src_c / 4, src_b);
      result[lane] = packed_lanes[src_c % 4];
    }}
  }}
  args.output.Write(result, x, y, s, b);
}}
"#
    )
}

/// Keep nonzero constant fills bit-exact across backends that format Pad scalars.
pub(crate) fn constant_pad(before: [i32; 4], bits: u32) -> String {
    let [pad_b, pad_h, pad_w, pad_c] = before;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;
  int src_b = b - {pad_b};
  int src_y = y - {pad_h};
  int src_x = x - {pad_w};
  float4 result = ucl::Init<float4>(ucl::Reinterpret<uint, float>(0x{bits:08x}u));
  if (src_b >= 0 && src_b < args.src.Batch() &&
      src_y >= 0 && src_y < args.src.Height() &&
      src_x >= 0 && src_x < args.src.Width()) {{
    for (int lane = 0; lane < 4; ++lane) {{
      int channel = s * 4 + lane;
      int src_c = channel - {pad_c};
      if (channel < args.output.Channels() && src_c >= 0 && src_c < args.src.Channels()) {{
        float4 source = args.src.Read(src_x, src_y, src_c / 4, src_b);
        result[lane] = source[src_c % 4];
      }}
    }}
  }}
  args.output.Write(result, x, y, s, b);
}}
"#
    )
}
