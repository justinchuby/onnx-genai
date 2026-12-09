use onnx_runtime_ir::dequantize_packed::Format;

// GGML stores sub-block affine parameters separately from the interleaved codes.
// Layout reference: llama.cpp ggml-metal/kernels/dequantize.h, Q2_K and Q4_K.
// Compute scale * dot(x,q) - minimum * sum(x) within each sub-block.
pub(super) fn projection(format: Format, n: usize, k: usize, expert_bytes: usize) -> String {
    let (_, block_bytes) = format.block();
    let read_byte = |offset: &str| {
        format!(
            "((ucl::Reinterpret<int, uint>(args.weights.Read(0, 0, ({offset}) / 16)[(({offset}) / 4) % 4]) >> ucl::Convert<uint>(8 * (({offset}) % 4))) & 255u)"
        )
    };
    let read_half = |name: &str, offset: usize| {
        let lo = read_byte(&format!("base + {offset}"));
        let hi = read_byte(&format!("base + {}", offset + 1));
        format!(
            r#"
      uint {name}_bits = {lo} | ({hi} << 8u);
      uint {name}_exp = ({name}_bits >> 10u) & 31u;
      uint {name}_frac = {name}_bits & 1023u;
      uint {name}_sign = ({name}_bits & 32768u) << 16u;
      float {name} = ucl::Reinterpret<uint, float>(
          {name}_sign | ((({name}_exp == 31u ? 255u : {name}_exp + 112u)) << 23u)
          | ({name}_frac << 13u));
      if ({name}_exp == 0u) {{
        {name} = ucl::Convert<float>({name}_frac) * 0.000000059604644775390625f;
        if ({name}_sign != 0u) {name} = -{name};
      }}
"#
        )
    };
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
            format!(
                r#"
          uint codes = {};
          uint q = (codes >> ucl::Convert<uint>(2 * ((sub / 2) % 4))) & 3u;
"#,
                read_byte("base + 16 + (sub / 8) * 32 + (sub % 2) * 16 + j")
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
            format!(
                r#"
          uint codes = {};
          uint q = (codes >> ucl::Convert<uint>(4 * (sub % 2))) & 15u;
"#,
                read_byte("base + 16 + (sub / 2) * 32 + j")
            ),
        ),
        _ => unreachable!("packed grouped admission validates the codec"),
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int expert = args.routes.Read(0, 0, row / 4)[row % 4];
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
        float dot = 0.0f;
        float sum = 0.0f;
        for (int j = 0; j < {subgroup}; ++j) {{
          {codes}
          int p = block * 256 + sub * {subgroup} + j;
          float x = args.x.Read(row, 0, p / 4)[p % 4];
          dot += x * ucl::Convert<float>(q);
          sum += x;
        }}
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
