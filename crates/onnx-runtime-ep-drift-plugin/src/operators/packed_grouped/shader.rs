use crate::packed_shader::{SWIGLU_LANE, widen_half};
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
) -> String {
    let segments = up.map_or(1, |(_, segments)| segments);
    let up = up.map(|(format, _)| format);
    let dot = |format, offset, stride, results: &[&str]| {
        dot(
            format,
            k,
            expert_bytes,
            offset,
            stride,
            results,
            subgroup,
            false,
        )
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
    projection_source(
        &projections,
        up.is_some(),
        segments,
        n,
        k,
        down_offset.is_some(),
        subgroup,
    )
}

pub(super) fn separate_swiglu(
    gate: (Format, usize),
    up: (Format, usize),
    n: usize,
    k: usize,
    subgroup: bool,
) -> String {
    let (gate_format, gate_bytes) = gate;
    let (up_format, up_bytes) = up;
    let projections = if gate_format == up_format {
        dot(
            gate_format,
            k,
            gate_bytes,
            0,
            0,
            &["gate", "up"],
            subgroup,
            true,
        )
    } else {
        let gate = dot(
            gate_format,
            k,
            gate_bytes,
            0,
            0,
            &["gate"],
            subgroup,
            false,
        );
        let up = dot(up_format, k, up_bytes, 0, 0, &["up"], subgroup, false)
            .replace("args.weights.", "args.up_weights.");
        format!("{gate}\n{up}")
    };
    projection_source(&projections, true, 1, n, k, false, subgroup)
}

// Preserve a four-lane multiply-add per selection, as in the separate mixture shader.
pub(super) fn down_mixture(format: Format, n: usize, k: usize, bytes: usize) -> String {
    let projection = dot(format, k, bytes, 0, 0, &["gate"], true, false);
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int thread_lane = ucl::GetGlobalId<0>();
  int token_id = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (token_id >= args.output.Width() || slice >= args.output.Slices()) return;
  int column = slice * 4 + thread_lane / 8;
  int first_block = 0;
  int end_block = column < {n} ? {k} / 256 : 0;
  float4 total = ucl::Init<float4>(0.0f);
  int count = args.coefficients.Channels();
  for (int pack = 0; pack < count; pack += 4) {{
    float4 coefficients = args.coefficients.Read(token_id, 0, pack / 4);
    int valid_count = count - pack < 4 ? count - pack : 4;
    int4 route;
    for (int slot = 0; slot < valid_count; ++slot) {{
      int token = token_id * count + pack + slot;
      if (slot == 0 || token % 2 == 0) route = args.routes.Read(0, 0, token / 2);
      int expert = route[2 * (token % 2)];
      {projection}
      float4 projected;
      projected.x = ucl::SubGroupBroadcast(gate, 0u);
      projected.y = ucl::SubGroupBroadcast(gate, 8u);
      projected.z = ucl::SubGroupBroadcast(gate, 16u);
      projected.w = ucl::SubGroupBroadcast(gate, 24u);
      total += projected * coefficients[slot];
    }}
  }}
  if (thread_lane == 0) args.output.Write(total, token_id, 0, slice);
}}
"#
    )
}

pub(super) fn parallel_down_mixture(
    format: Format,
    n: usize,
    k: usize,
    bytes: usize,
    selections: usize,
    groups: usize,
) -> String {
    let projection = dot(format, k, bytes, 0, 0, &["gate"], true, false);
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 expert_output[{selections}];
  int local_id = ucl::GetLocalId<0>();
  int thread_lane = local_id % 32;
  int subgroup = local_id / 32;
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int column = slice * 4 + thread_lane / 8;
  int first_block = 0;
  int end_block = column < {n} ? {k} / 256 : 0;
  for (int token = subgroup; token < {selections}; token += {groups}) {{
    int4 route = args.routes.Read(0, 0, token / 2);
    int expert = route[2 * (token % 2)];
    {projection}
    float4 projected;
    projected.x = ucl::SubGroupBroadcast(gate, 0u);
    projected.y = ucl::SubGroupBroadcast(gate, 8u);
    projected.z = ucl::SubGroupBroadcast(gate, 16u);
    projected.w = ucl::SubGroupBroadcast(gate, 24u);
    if (thread_lane == 0) expert_output[token] = projected;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local_id == 0) {{
    float4 total = ucl::Init<float4>(0.0f);
    for (int pack = 0; pack < {selections}; pack += 4) {{
      float4 coefficients = args.coefficients.Read(0, 0, pack / 4);
      int valid_count = min({selections} - pack, 4);
      for (int slot = 0; slot < valid_count; ++slot) {{
        total = fma(expert_output[pack + slot], ucl::Init<float4>(coefficients[slot]), total);
      }}
    }}
    args.output.Write(total, 0, 0, slice);
  }}
}}
"#
    )
}

fn projection_source(
    projections: &str,
    swiglu: bool,
    segments: usize,
    n: usize,
    k: usize,
    down: bool,
    subgroup: bool,
) -> String {
    let combine = if segments > 1 {
        "result[lane] = gate; up_result[lane] = up;"
    } else if swiglu {
        SWIGLU_LANE
    } else {
        "result[lane] = gate;"
    };
    let token = if down { "row" } else { "route[slot + 1]" };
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
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<{row_axis}>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  {segment}
  int first_block = part * ({k} / 256) / {segments};
  int end_block = (part + 1) * ({k} / 256) / {segments};
  int4 route = args.routes.Read(0, 0, row / 2);
  int slot = 2 * (row % 2);
  int expert = route[slot];
  int token = {token};
  float4 result = ucl::Init<float4>(0.0f);
  {second}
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
    separate: bool,
) -> String {
    let read_word = |word: &str| {
        let from = |port| format!("args.{port}.Read(0, 0, ({word}) / 4)[({word}) % 4]");
        if separate {
            format!("(bank == 0 ? {} : {})", from("weights"), from("up_weights"))
        } else {
            from("weights")
        }
    };
    let read_byte = |offset: &str| {
        let word = read_word(&format!("({offset}) / 4"));
        format!(
            "((ucl::Reinterpret<int, uint>({word}) >> ucl::Convert<uint>(8 * (({offset}) % 4))) & 255u)"
        )
    };
    // Both codecs and all bank offsets are word-aligned, and each block
    // stores its two binary16 header fields in a single four-byte word.
    let read_header = |offset: usize| {
        let word = read_word(&format!("(base + {offset}) / 4"));
        format!(
            "uint header = ucl::Reinterpret<int, uint>({word});\n{}{}",
            widen_half("delta", "header & 65535u"),
            widen_half("minimum", "header >> 16u")
        )
    };
    // A Q4_K block has a 16-byte header followed by 32-byte code groups.
    // Aligned expert banks can load both vectors once, then use the same
    // code words in the original accumulation order.
    let vector_codes = subgroup
        && format == Format::Q4K
        && [expert_bytes, bank_offset, bank_stride]
            .into_iter()
            .all(|offset| offset.is_multiple_of(16));
    // The aligned Q4_K header is one vector: half scales followed by three scale words.
    let header_vectors = if vector_codes {
        format!("int4 headers[{}];", results.len())
    } else {
        String::new()
    };
    let load_header = if vector_codes {
        let read = |port| format!("args.{port}.Read(0, 0, base / 16)");
        let value = if separate {
            format!("bank == 0 ? {} : {}", read("weights"), read("up_weights"))
        } else {
            read("weights")
        };
        format!(
            "headers[bank] = {value};\nuint header = ucl::Reinterpret<int, uint>(headers[bank].x);\n{}{}",
            widen_half("delta", "header & 65535u"),
            widen_half("minimum", "header >> 16u")
        )
    } else {
        read_header(0)
    };
    let q4_scale_byte = |component, offset| {
        if vector_codes {
            format!(
                "((ucl::Reinterpret<int, uint>(headers[bank].{component}) >> ucl::Convert<uint>(8 * (sub % 4))) & 255u)"
            )
        } else {
            read_byte(offset)
        }
    };
    let load_codes = if vector_codes {
        let read = |part| {
            let read = |port| format!("args.{port}.Read(0, 0, code_base + {part})");
            if separate {
                format!("(bank == 0 ? {} : {})", read("weights"), read("up_weights"))
            } else {
                read("weights")
            }
        };
        format!(
            r#"
          int4 low_codes[{banks}];
          int4 high_codes[{banks}];
          for (int bank = 0; bank < {banks}; ++bank) {{
            int code_base = (block_base + bank * {bank_stride} + 16 + (sub / 2) * 32) / 16;
            low_codes[bank] = {low};
            high_codes[bank] = {high};
          }}
"#,
            banks = results.len(),
            low = read(0),
            high = read(1)
        )
    } else {
        String::new()
    };
    let read_codes = if vector_codes {
        "int packed = j < 16 ? low_codes[bank][j / 4] : high_codes[bank][j / 4 - 4];\n              uint codes = ucl::Reinterpret<int, uint>(packed);".into()
    } else {
        let word = read_word("word");
        format!(
            "int base = block_base + bank * {bank_stride};\n              int word = (CODE_OFFSET) / 4;\n              uint codes = ucl::Reinterpret<int, uint>({word});"
        )
    };
    let (_, block_bytes) = format.block();
    let (sub_width, header, scales, codes) = match format {
        Format::Q2K => (
            16,
            read_header(80),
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
            load_header,
            format!(
                r#"
        uint scale_low = {};
        uint offset_low = {};
        uint scale = scale_low & 63u;
        uint offset = offset_low & 63u;
        if (sub >= 4) {{
          uint high = {};
          scale = (high & 15u) | ((scale_low >> 6u) << 4u);
          offset = (high >> 4u) | ((offset_low >> 6u) << 4u);
        }}
"#,
                q4_scale_byte("y", "base + 4 + sub % 4"),
                q4_scale_byte("z", "base + 8 + sub % 4"),
                q4_scale_byte("w", "base + 12 + sub % 4"),
            ),
            ("base + 16 + (sub / 2) * 32 + j", "4 * (sub % 2)", 15),
        ),
        _ => unreachable!("packed grouped admission validates the codec"),
    };
    let (code_offset, code_shift, code_mask) = codes;
    let read_codes = read_codes.replace("CODE_OFFSET", code_offset);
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
        {header_vectors}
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
          {load_codes}
          for (int j = 0; j < {sub_width}; j += 4) {{
            int p = block * 256 + sub * {sub_width} + j;
            float4 x = args.x.Read(token, 0, p / 4);
            sum_lanes += x;
            for (int bank = 0; bank < {bank_count}; ++bank) {{
              {read_codes}
              codes = codes >> shift;
              uint4 codes_by_byte = ucl::Init<uint4>(
                  codes, codes >> 8u, codes >> 16u, codes >> 24u);
              float4 q = ucl::Convert<float4>(
                  codes_by_byte & ucl::Init<uint4>({code_mask}u));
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
