use crate::packed_shader::{SWIGLU_LANE, read_byte, read_half};
use onnx_runtime_ir::dequantize_packed::Format;

pub(super) fn reduce_swiglu() -> String {
    r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 gates = ucl::Init<float4>(0.0f);
  float4 ups = ucl::Init<float4>(0.0f);
  for (int segment = 0; segment < args.partial.Height() / 2; ++segment) {
    gates += args.partial.Read(row, 2 * segment, slice);
    ups += args.partial.Read(row, 2 * segment + 1, slice);
  }
  float4 result;
  for (int lane = 0; lane < 4; ++lane) {
    float gate = gates[lane];
    float up = ups[lane];
    ${lane}
  }
  args.output.Write(result, row, 0, slice);
}
"#
    .replace("${lane}", SWIGLU_LANE)
}

pub(super) fn projection(
    format: Format,
    up: Option<(Format, usize)>,
    n: usize,
    k: usize,
    gate_bytes: usize,
    expert_bytes: usize,
    down_offset: Option<usize>,
    subgroup: bool,
    skip_minus_one: bool,
) -> String {
    let segments = up.map_or(1, |(_, segments)| segments);
    let up = up.map(|(format, _)| format);
    let dot = |format, offset, stride, results: &[&str]| {
        dot(format, k, expert_bytes, offset, stride, results, subgroup)
    };
    let projections = match (up, down_offset) {
        (_, Some(offset)) => dot(format, offset, 0, &["gate"]),
        (Some(up), None) if format == up => dot(format, 0, gate_bytes, &["gate", "up"]),
        (Some(up), None) => {
            let gate = dot(format, 0, 0, &["gate"]);
            let up = dot(up, gate_bytes, 0, &["up"]);
            format!("{gate}\n{up}")
        }
        (None, None) => dot(format, 0, 0, &["gate"]),
    };
    let combine = if segments > 1 {
        "result[lane] = gate; up_result[lane] = up;"
    } else if up.is_some() {
        SWIGLU_LANE
    } else {
        "result[lane] = gate;"
    };
    let token = if down_offset.is_some() {
        "row"
    } else {
        "route[slot + 1]"
    };
    let (segment, second, write) = if segments > 1 {
        (
            format!("int part = ucl::GetGlobalId<1>(); if (part >= {segments}) return;"),
            "float4 up_result = ucl::Init<float4>(0.0f);",
            "args.output.Write(result, row, 2 * part, slice); args.output.Write(up_result, row, 2 * part + 1, slice);",
        )
    } else {
        (
            "int part = 0;".to_owned(),
            "",
            "args.output.Write(result, row, 0, slice);",
        )
    };
    let (row_axis, columns) = if subgroup {
        (
            1,
            format!(
                r#"
  int thread_lane = ucl::GetGlobalId<0>();
  int lane = thread_lane / 8;
  int column = slice * 4 + lane;
  if (column >= {n}) end_block = first_block;
  {projections}
  {combine}
  float value = result[lane];
  result.x = ucl::SubGroupBroadcast(value, 0u);
  result.y = ucl::SubGroupBroadcast(value, 8u);
  result.z = ucl::SubGroupBroadcast(value, 16u);
  result.w = ucl::SubGroupBroadcast(value, 24u);
  if (thread_lane == 0) args.output.Write(result, row, 0, slice);
"#
            ),
        )
    } else {
        (
            0,
            format!(
                r#"
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {n}) continue;
    {projections}
    {combine}
  }}
  {write}
"#
            ),
        )
    };
    let skip = if !skip_minus_one {
        String::new()
    } else if subgroup {
        format!("if (expert < 0) {{ if (ucl::GetGlobalId<0>() == 0) {{ {write} }} return; }}")
    } else {
        format!("if (expert < 0) {{ {write} return; }}")
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<{row_axis}>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  {segment}
  int first_block = part * (({k} + 255) / 256) / {segments};
  int end_block = (part + 1) * (({k} + 255) / 256) / {segments};
  int4 route = args.routes.Read(0, 0, row / 2);
  int slot = 2 * (row % 2);
  int expert = route[slot];
  int token = {token};
  float4 result = ucl::Init<float4>(0.0f);
  {second}
  {skip}
  {columns}
}}
"#
    )
}

// GGML stores sub-block affine parameters separately from interleaved codes.
// Compute scale * dot(x,q) - minimum * sum(x) within each sub-block.
fn dot(
    format: Format,
    k: usize,
    expert_bytes: usize,
    bank_offset: usize,
    bank_stride: usize,
    results: &[&str],
    subgroup: bool,
) -> String {
    if !matches!(format, Format::Q2K | Format::Q4K) {
        return codec_dot(
            format,
            k,
            expert_bytes,
            bank_offset,
            bank_stride,
            results,
            subgroup,
        );
    }
    let (_, block_bytes) = format.block();
    let (sub_width, header, scales, codes) = match format {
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
    let bank_count = results.len();
    let declarations = results
        .iter()
        .map(|name| format!("float {name};"))
        .collect::<Vec<_>>()
        .join("\n    ");
    let (first_sub, step) = if subgroup {
        ("thread_lane % 8", 8)
    } else {
        ("0", 1)
    };
    let stores = results
        .iter()
        .enumerate()
        .map(|(bank, name)| {
            let mut store = format!("{name} = totals[{bank}];");
            if subgroup {
                for distance in [4, 2, 1] {
                    store.push_str(&format!(
                        "\n      {name} += ucl::SubGroupShuffleDown({name}, {distance}u);"
                    ));
                }
            }
            store
        })
        .collect::<Vec<_>>()
        .join("\n      ");
    format!(
        r#"
    {declarations}
    {{
      float totals[{bank_count}];
      for (int bank = 0; bank < {bank_count}; ++bank) totals[bank] = 0.0f;
      for (int block = first_block; block < end_block; ++block) {{
        int block_base = expert * {expert_bytes} + {bank_offset} + (column * ({k} / 256) + block) * {block_bytes};
        float deltas[{bank_count}];
        float minima[{bank_count}];
        for (int bank = 0; bank < {bank_count}; ++bank) {{
          int base = block_base + bank * {bank_stride};
          {header}
          deltas[bank] = delta;
          minima[bank] = minimum;
        }}
        for (int sub = {first_sub}; sub < 256 / {sub_width}; sub += {step}) {{
          float scales_delta[{bank_count}];
          float offsets_minimum[{bank_count}];
          float4 dots[{bank_count}];
          for (int bank = 0; bank < {bank_count}; ++bank) {{
            int base = block_base + bank * {bank_stride};
            {scales}
            scales_delta[bank] = deltas[bank] * ucl::Convert<float>(scale);
            offsets_minimum[bank] = minima[bank] * ucl::Convert<float>(offset);
            dots[bank] = ucl::Init<float4>(0.0f);
          }}
          float4 sum_lanes = ucl::Init<float4>(0.0f);
          uint shift = ucl::Convert<uint>({code_shift});
          for (int j = 0; j < {sub_width}; j += 4) {{
            int p = block * 256 + sub * {sub_width} + j;
            float4 x = args.x.Read(token, 0, p / 4);
            sum_lanes += x;
            for (int bank = 0; bank < {bank_count}; ++bank) {{
              int base = block_base + bank * {bank_stride};
              int word = ({code_offset}) / 4;
              uint codes = ucl::Reinterpret<int, uint>(args.weights.Read(0, 0, word / 4)[word % 4]);
              codes = codes >> shift;
              float4 q;
              q.x = ucl::Convert<float>(codes & {code_mask}u);
              q.y = ucl::Convert<float>((codes >> 8u) & {code_mask}u);
              q.z = ucl::Convert<float>((codes >> 16u) & {code_mask}u);
              q.w = ucl::Convert<float>((codes >> 24u) & {code_mask}u);
              dots[bank] += x * q;
            }}
          }}
          float sum = sum_lanes.x + sum_lanes.y + sum_lanes.z + sum_lanes.w;
          for (int bank = 0; bank < {bank_count}; ++bank) {{
            float4 lanes = dots[bank];
            float dot = lanes.x + lanes.y + lanes.z + lanes.w;
            totals[bank] += scales_delta[bank] * dot - offsets_minimum[bank] * sum;
          }}
        }}
      }}
      {stores}
    }}
"#
    )
}

fn codec_dot(
    format: Format,
    k: usize,
    expert_bytes: usize,
    bank_offset: usize,
    bank_stride: usize,
    results: &[&str],
    subgroup: bool,
) -> String {
    let (width, bytes) = format.block();
    let blocks = k / width;
    let units = 256 / width;
    let decode = crate::packed_codecs::decode_program(format as i32)
        .replace("args.src", "args.weights")
        .replace("result[lane]", "decoded");
    let (lane, step) = if subgroup {
        ("thread_lane % 8", 8)
    } else {
        ("0", 1)
    };
    let mut code = String::new();
    for (bank, result) in results.iter().enumerate() {
        let offset = bank_offset + bank * bank_stride;
        code.push_str(&format!(
            r#"
    float {result} = 0.0f;
    for (int block = first_block * {units}; block < min(end_block * {units}, {blocks}); ++block) {{
      int base = expert * {expert_bytes} + {offset} + (column * {blocks} + block) * {bytes};
      for (int i = {lane}; i < {width}; i += {step}) {{
        float decoded = 0.0f;
        {decode}
        int p = block * {width} + i;
        {result} += decoded * args.x.Read(token, 0, p / 4)[p % 4];
      }}
    }}
"#
        ));
        if subgroup {
            for distance in [4, 2, 1] {
                code.push_str(&format!(
                    "    {result} += ucl::SubGroupShuffleDown({result}, {distance}u);
"
                ));
            }
        }
    }
    code
}
