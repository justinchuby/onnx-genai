use crate::packed_shader::{read_byte, read_half};
use onnx_runtime_ir::dequantize_packed::Format;

// GGML stores sub-block affine parameters separately from the interleaved codes.
// Layout reference: llama.cpp ggml-metal/kernels/dequantize.h, Q2_K and Q4_K.
// Compute scale * dot(x,q) - minimum * sum(x) within each sub-block.
pub(super) fn projection(format: Format, n: usize, k: usize, expert_bytes: usize) -> String {
    let (_, block_bytes) = format.block();
    let (subgroup, header, scales, codes) = match format {
        Format::Q2K => (
            16,
            read_half("delta", 80) + &read_half("minimum", 82),
            format!(
                r#"
        uint packed_scale = {};
        uint scale = packed_scale & 15u;
        uint offset = packed_scale >> 4u;
"#,
                read_byte("base + sub")
            ),
            (
                "base + 16 + (sub / 8) * 32 + (sub % 2) * 16 + j",
                "2 * ((sub / 2) % 4)",
                3,
            ),
        ),
        Format::Q4K => (
            32,
            read_half("delta", 0) + &read_half("minimum", 2),
            format!(
                r#"
        uint scale_low = {};
        uint offset_low = {};
        uint high = {};
        uint scale = sub < 4 ? scale_low & 63u : (high & 15u) | ((scale_low >> 6u) << 4u);
        uint offset = sub < 4 ? offset_low & 63u : (high >> 4u) | ((offset_low >> 6u) << 4u);
"#,
                read_byte("base + 4 + sub % 4"),
                read_byte("base + 8 + sub % 4"),
                read_byte("base + 12 + sub % 4"),
            ),
            ("base + 16 + (sub / 2) * 32 + j", "4 * (sub % 2)", 15),
        ),
        _ => unreachable!("packed grouped admission validates the codec"),
    };
    let (code_offset, code_shift, code_mask) = codes;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int4 route = args.routes.Read(0, 0, row / 2);
  int slot = 2 * (row % 2);
  int expert = route[slot];
  int token = route[slot + 1];
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {n}) continue;
    float total = 0.0f;
    for (int block = 0; block < {k} / 256; ++block) {{
      int base = expert * {expert_bytes} + (column * ({k} / 256) + block) * {block_bytes};
      {header}
      for (int sub = 0; sub < 256 / {subgroup}; ++sub) {{
        {scales}
        float4 dot_lanes = ucl::Init<float4>(0.0f);
        float4 sum_lanes = ucl::Init<float4>(0.0f);
        uint shift = ucl::Convert<uint>({code_shift});
        // Codes for four consecutive values share a word. Every block and
        // sub-block starts on a word boundary in both supported formats.
        for (int j = 0; j < {subgroup}; j += 4) {{
          int word = ({code_offset}) / 4;
          uint codes = ucl::Reinterpret<int, uint>(args.weights.Read(0, 0, word / 4)[word % 4]);
          codes = codes >> shift;
          float4 q;
          q.x = ucl::Convert<float>(codes & {code_mask}u);
          q.y = ucl::Convert<float>((codes >> 8u) & {code_mask}u);
          q.z = ucl::Convert<float>((codes >> 16u) & {code_mask}u);
          q.w = ucl::Convert<float>((codes >> 24u) & {code_mask}u);
          int p = block * 256 + sub * {subgroup} + j;
          float4 x = args.x.Read(token, 0, p / 4);
          dot_lanes += x * q;
          sum_lanes += x;
        }}
        float dot = dot_lanes.x + dot_lanes.y + dot_lanes.z + dot_lanes.w;
        float sum = sum_lanes.x + sum_lanes.y + sum_lanes.z + sum_lanes.w;
        total += (delta * ucl::Convert<float>(scale)) * dot
              - (minimum * ucl::Convert<float>(offset)) * sum;
      }}
    }}
    result[lane] = total;
  }}
  args.output.Write(result, row, 0, slice);
}}
"#
    )
}
