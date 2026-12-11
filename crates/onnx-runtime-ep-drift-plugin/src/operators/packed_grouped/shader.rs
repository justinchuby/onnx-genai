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

#[derive(Clone, Copy)]
pub(super) enum RouteRow {
    Encoded,
    Selected(usize),
    Output,
}

impl RouteRow {
    fn expression(self) -> String {
        match self {
            Self::Encoded => "route[slot + 1]".into(),
            Self::Selected(selections) => format!("row / {selections}"),
            Self::Output => "row".into(),
        }
    }
}

pub(super) fn projection(
    format: Format,
    up: Option<(Format, usize)>,
    n: usize,
    k: usize,
    gate_bytes: usize,
    expert_bytes: usize,
    down_offset: Option<usize>,
    route_row: RouteRow,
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
        route_row,
        subgroup,
    )
}

pub(super) fn separate_swiglu(
    gate: (Format, usize),
    up: (Format, usize),
    n: usize,
    k: usize,
    route_row: RouteRow,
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
        let gate = dot(gate_format, k, gate_bytes, 0, 0, &["gate"], subgroup, false);
        let up = dot(up_format, k, up_bytes, 0, 0, &["up"], subgroup, false)
            .replace("args.weights.", "args.up_weights.");
        format!("{gate}\n{up}")
    };
    projection_source(&projections, true, 1, n, k, route_row, subgroup)
}

// One SIMD group projects two neighboring rows of each packed expert bank.
// Eight lanes share a block, with four blocks in flight per SIMD group.
pub(super) fn llama_q4k_swiglu(bytes: usize, n: usize, k: usize) -> String {
    let blocks = k / 256;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float2 halves[2];
  int local = ucl::GetLocalId<0>();
  int group = local / 32;
  int lane = local % 32;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  int first_column = slice * 4 + group * 2;
  int4 route = args.routes.Read(0, 0, row / 2);
  int slot = 2 * (row % 2);
  int expert = route[slot];
  int token = route[slot + 1];
  device const uchar* gate_bank = reinterpret_cast<device const uchar*>(args.weights.GetHandle());
  device const uchar* up_bank = reinterpret_cast<device const uchar*>(args.up_weights.GetHandle());
  float2 gates = float2(0.0f);
  float2 ups = float2(0.0f);
  int quarter = (lane % 8) / 4;
  int pair = (lane % 4) * 8;
  for (int block = lane / 8; block < {blocks}; block += 4) {{
    float4 low[4];
    float4 high[4];
    float4 sums;
    #pragma unroll
    for (int segment = 0; segment < 4; ++segment) {{
      int sub = quarter * 2 + (segment / 2) * 4 + segment % 2;
      int x_slice = block * 64 + sub * 8 + pair / 4;
      low[segment] = args.x.Read(token, 0, x_slice);
      high[segment] = args.x.Read(token, 0, x_slice + 1);
      sums[segment] = dot(low[segment] + high[segment], float4(1.0f));
    }}
    #pragma unroll
    for (int column = 0; column < 2; ++column) {{
      if (first_column + column < {n}) {{
        size_t offset = size_t(expert) * {bytes} + ((first_column + column) * {blocks} + block) * 144;
        #pragma unroll
        for (int matrix = 0; matrix < 2; ++matrix) {{
          device const uchar* packed = (matrix == 0 ? gate_bank : up_bank) + offset;
          float d = float(*reinterpret_cast<device const half*>(packed));
          float m = float(*reinterpret_cast<device const half*>(packed + 2));
          float scaled = 0.0f;
          float bias = 0.0f;
          #pragma unroll
          for (int segment = 0; segment < 4; ++segment) {{
            int sub = quarter * 2 + (segment / 2) * 4 + segment % 2;
            uint scale = uint(packed[4 + sub % 4]);
            uint min_code = uint(packed[8 + sub % 4]);
            if (segment >= 2) {{
              uint upper = uint(packed[12 + sub % 4]);
              scale = (upper & 15u) | ((scale >> 6u) << 4u);
              min_code = (upper >> 4u) | ((min_code >> 6u) << 4u);
            }}
            device const uint* codes = reinterpret_cast<device const uint*>(packed + 16 + (sub / 2) * 32 + pair);
            uint shift = uint(4 * (segment % 2));
            float4 q0 = float4(as_type<uchar4>(codes[0] >> shift) & uchar4(15));
            float4 q1 = float4(as_type<uchar4>(codes[1] >> shift) & uchar4(15));
            scaled += float(scale & 63u) * dot(low[segment] * q0 + high[segment] * q1, float4(1.0f));
            bias += float(min_code & 63u) * sums[segment];
          }}
          float value = d * scaled - m * bias;
          if (matrix == 0) gates[column] += value;
          else ups[column] += value;
        }}
      }}
    }}
  }}
  gates = simd_sum(gates);
  ups = simd_sum(ups);
  if (lane == 0) {{
    float4 result;
    for (int lane = 0; lane < 2; ++lane) {{
      float gate = gates[lane];
      float up = ups[lane];
      {SWIGLU_LANE}
    }}
    halves[group] = result.xy;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 result = float4(halves[0], halves[1]);
    args.output.Write(result, row, 0, slice);
  }}
}}
"#
    )
}

pub(super) fn split_swiglu(
    format: Format,
    bytes: usize,
    n: usize,
    k: usize,
    groups: usize,
) -> String {
    let projections = dot(format, k, bytes, 0, 0, &["gate", "up"], true, true);
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float gates[{groups}][4];
  threadgroup float ups[{groups}][4];
  int local = ucl::GetLocalId<0>();
  int group = local / 32;
  int thread_lane = local % 32;
  int lane = thread_lane / 8;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int column = slice * 4 + lane;
  int first_block = group * ({k} / 256) / {groups};
  int end_block = (group + 1) * ({k} / 256) / {groups};
  if (column >= {n}) end_block = first_block;
  int4 route = args.routes.Read(0, 0, row / 2);
  int slot = 2 * (row % 2);
  int expert = route[slot];
  int token = route[slot + 1];
  {projections}
  if (thread_lane % 8 == 0) {{
    gates[group][lane] = gate;
    ups[group][lane] = up;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 gate_sum = float4(0.0f);
    float4 up_sum = float4(0.0f);
    for (int part = 0; part < {groups}; ++part) {{
      gate_sum += float4(gates[part][0], gates[part][1], gates[part][2], gates[part][3]);
      up_sum += float4(ups[part][0], ups[part][1], ups[part][2], ups[part][3]);
    }}
    float4 result;
    for (int lane = 0; lane < 4; ++lane) {{
      float gate = gate_sum[lane];
      float up = up_sum[lane];
      {SWIGLU_LANE}
    }}
    args.output.Write(result, row, 0, slice);
  }}
}}
"#
    )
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
  int token_id = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (token_id >= args.output.Width() || slice >= args.output.Slices()) return;
  int column = slice * 4 + thread_lane / 8;
  int first_block = 0;
  int end_block = column < {n} ? {k} / 256 : 0;
  for (int selection = subgroup; selection < {selections}; selection += {groups}) {{
    int token = token_id * {selections} + selection;
    int4 route = args.routes.Read(0, 0, token / 2);
    int expert = route[2 * (token % 2)];
    {projection}
    float4 projected;
    projected.x = ucl::SubGroupBroadcast(gate, 0u);
    projected.y = ucl::SubGroupBroadcast(gate, 8u);
    projected.z = ucl::SubGroupBroadcast(gate, 16u);
    projected.w = ucl::SubGroupBroadcast(gate, 24u);
    if (thread_lane == 0) expert_output[selection] = projected;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local_id == 0) {{
    float4 total = ucl::Init<float4>(0.0f);
    for (int pack = 0; pack < {selections}; pack += 4) {{
      float4 coefficients = args.coefficients.Read(token_id, 0, pack / 4);
      int valid_count = min({selections} - pack, 4);
      for (int slot = 0; slot < valid_count; ++slot) {{
        total = fma(expert_output[pack + slot], ucl::Init<float4>(coefficients[slot]), total);
      }}
    }}
    args.output.Write(total, token_id, 0, slice);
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
    route_row: RouteRow,
    subgroup: bool,
) -> String {
    let combine = if segments > 1 {
        "result[lane] = gate; up_result[lane] = up;"
    } else if swiglu {
        SWIGLU_LANE
    } else {
        "result[lane] = gate;"
    };
    let token = route_row.expression();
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
    // Q4_K uses word-aligned bank and group offsets. On Metal, read its
    // binary16 header, byte scales and code words directly from the buffer.
    let direct_q4 = subgroup
        && format == Format::Q4K
        && [expert_bytes, bank_offset, bank_stride]
            .into_iter()
            .all(|offset| offset.is_multiple_of(4));
    let banks = if direct_q4 {
        if separate {
            "device const uchar* weights = reinterpret_cast<device const uchar*>(args.weights.GetHandle());\n      device const uchar* up_weights = reinterpret_cast<device const uchar*>(args.up_weights.GetHandle());"
        } else {
            "device const uchar* weights = reinterpret_cast<device const uchar*>(args.weights.GetHandle());"
        }
    } else {
        ""
    };
    let direct_base = if direct_q4 && separate {
        "device const uchar* packed = (bank == 0 ? weights : up_weights) + base;"
    } else if direct_q4 {
        "device const uchar* packed = weights + base;"
    } else {
        ""
    };
    let load_header = if direct_q4 {
        format!(
            "{direct_base}\nfloat delta = float(*reinterpret_cast<device const half*>(packed));\nfloat minimum = float(*reinterpret_cast<device const half*>(packed + 2));"
        )
    } else {
        read_header(0)
    };
    let q4_scale_byte = |relative: &str| {
        if direct_q4 {
            format!("uint(packed[{relative}])")
        } else {
            read_byte(&format!("base + {relative}"))
        }
    };
    let read_codes = if direct_q4 {
        format!(
            "int base = block_base + bank * {bank_stride};\n              {direct_base}\n              uint codes = *reinterpret_cast<device const uint*>(packed + 16 + (sub / 2) * 32 + j);"
        )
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
                q4_scale_byte("4 + sub % 4"),
                q4_scale_byte("8 + sub % 4"),
                q4_scale_byte("12 + sub % 4"),
            ),
            ("base + 16 + (sub / 2) * 32 + j", "4 * (sub % 2)", 15),
        ),
        _ => unreachable!("packed grouped admission validates the codec"),
    };
    let (code_offset, code_shift, code_mask) = codes;
    let read_codes = read_codes.replace("CODE_OFFSET", code_offset);
    let unpack = if direct_q4 {
        "float4 q = float4(as_type<uchar4>(codes >> shift) & uchar4(15));".to_owned()
    } else {
        format!(
            r#"
              codes = codes >> shift;
              uint4 codes_by_byte = ucl::Init<uint4>(
                  codes, codes >> 8u, codes >> 16u, codes >> 24u);
              float4 q = ucl::Convert<float4>(
                  codes_by_byte & ucl::Init<uint4>({code_mask}u));"#
        )
    };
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
      {banks}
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
            {direct_base}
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
              {read_codes}
              {unpack}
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

pub(super) fn expert_tile_order(rows: usize, tile: u32) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint keys[{tile}];
  uint lane = ucl::GetLocalId<0>();
  uint start = ucl::GetGlobalId<1>() * {tile}u;
  uint row = start + lane;
  uint key = (0xffffffffu - {tile}u + 1u) + lane;
  if (row < {rows}u) {{
    int4 routes = args.routes.Read(0, 0, row / 2);
    key = uint(routes[2 * (row % 2)]) * {tile}u + lane;
  }}
  keys[lane] = key;
  ucl::SyncThreads<WorkGroup, Local>();
  for (uint width = 2u; width <= {tile}u; width *= 2u) {{
    for (uint stride = width / 2u; stride > 0u; stride /= 2u) {{
      uint peer = lane ^ stride;
      if (lane < peer) {{
        uint a = keys[lane];
        uint b = keys[peer];
        bool ascending = (lane & width) == 0u;
        keys[lane] = ascending ? min(a, b) : max(a, b);
        keys[peer] = ascending ? max(a, b) : min(a, b);
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}
  if (lane % 4u == 0u) {{
    int4 order;
    for (uint i = 0u; i < 4u; ++i) {{
      order[i] = int(start + (keys[lane + i] % {tile}u));
    }}
    args.output.Write(order, 0, 0, (start + lane) / 4u);
  }}
}}
"#
    )
}

pub(super) fn indexed_matrix_swiglu(
    n: usize,
    k: usize,
    bytes: usize,
    rows: i32,
    route_row: RouteRow,
) -> String {
    let blocks = k / 256;
    let token = route_row.expression();
    let token1 = token
        .replace("route[slot + 1]", "route1[slot1 + 1]")
        .replace("row /", "row1 /");
    let tile = format!(
        r#"  int tile_row = (position / 8) * 8;
  if (tile_row + 7 < {rows} && {n} % 8 == 0) {{
    int4 low_rows = args.order.Read(0, 0, tile_row / 4);
    int4 high_rows = args.order.Read(0, 0, tile_row / 4 + 1);
    int4 first_route = args.routes.Read(0, 0, low_rows.x / 2);
    int4 last_route = args.routes.Read(0, 0, high_rows.w / 2);
    int bank_id = first_route[2 * (low_rows.x % 2)];
    if (bank_id == last_route[2 * (high_rows.w % 2)]) {{
      if (position != tile_row || slice % 2 != 0) return;
      uint lane = uint(thread_lane);
      uint m = ((lane / 4) & 4) + ((lane / 2) % 4);
      uint n = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
      int row = n < 4u ? low_rows[n] : high_rows[n - 4u];
      int row1 = n < 4u ? low_rows[n + 1u] : high_rows[n - 3u];
      int4 route = args.routes.Read(0, 0, row / 2);
      int4 route1 = args.routes.Read(0, 0, row1 / 2);
      int slot = 2 * (row % 2);
      int slot1 = 2 * (row1 % 2);
      int token = {token};
      int token1 = {token1};
      device const uchar* gate_bank = reinterpret_cast<device const uchar*>(args.weights.GetHandle());
      device const uchar* up_bank = reinterpret_cast<device const uchar*>(args.up_weights.GetHandle());
      int column = slice * 4 + int(m);
      simdgroup_float8x8 gate_sum = make_filled_simdgroup_matrix<float, 8>(0.0f);
      simdgroup_float8x8 up_sum = make_filled_simdgroup_matrix<float, 8>(0.0f);
      for (int block = 0; block < {blocks}; ++block) {{
        int offset = bank_id * {bytes} + (column * {blocks} + block) * 144;
        device const uchar* gate_weights = gate_bank + offset;
        device const uchar* up_weights = up_bank + offset;
        float2 gh = float2(*reinterpret_cast<device const half2*>(gate_weights));
        float2 uh = float2(*reinterpret_cast<device const half2*>(up_weights));
        for (uint sub = 0u; sub < 8u; ++sub) {{
          uint low_index = 4u + sub % 4u;
          uint high_index = 8u + sub % 4u;
          uint extra_index = 12u + sub % 4u;
          uint2 g = uint2(gate_weights[low_index], gate_weights[high_index]);
          uint2 u = uint2(up_weights[low_index], up_weights[high_index]);
          uint2 gs = g & 63u;
          uint2 us = u & 63u;
          if (sub >= 4u) {{
            uint ge = gate_weights[extra_index];
            uint ue = up_weights[extra_index];
            gs = uint2(ge & 15u, ge >> 4u) | ((g >> 6u) << 4u);
            us = uint2(ue & 15u, ue >> 4u) | ((u >> 6u) << 4u);
          }}
          float2 gp = gh * float2(gs);
          float2 upp = uh * float2(us);
          uint shift = 4u * (sub % 2u);
          #pragma unroll
          for (uint frag = 0u; frag < 4u; ++frag) {{
            uint within = 4u * (frag / 2u) + (frag % 2u);
            uint byte_index = 16u + (sub / 2u) * 32u + 4u * n + within;
            uint x_index = 8u * (m / 2u) + 2u * (m % 2u) + within;
            uint x_word = uint(block) * 64u + sub * 8u + x_index / 4u;
            simdgroup_half8x8 x;
            x.thread_elements()[0] = half(args.x.Read(token, 0, x_word)[x_index % 4u]);
            x.thread_elements()[1] = half(args.x.Read(token1, 0, x_word)[x_index % 4u]);
            simdgroup_half8x8 weights;
            weights.thread_elements()[0] = half(gp.x * float((gate_weights[byte_index] >> shift) & 15u) - gp.y);
            weights.thread_elements()[1] = half(gp.x * float((gate_weights[byte_index + 2u] >> shift) & 15u) - gp.y);
            simdgroup_multiply_accumulate(gate_sum, weights, x, gate_sum);
            weights.thread_elements()[0] = half(upp.x * float((up_weights[byte_index] >> shift) & 15u) - upp.y);
            weights.thread_elements()[1] = half(upp.x * float((up_weights[byte_index + 2u] >> shift) & 15u) - upp.y);
            simdgroup_multiply_accumulate(up_sum, weights, x, up_sum);
          }}
        }}
      }}
      float2 g = float2(gate_sum.thread_elements()[0], gate_sum.thread_elements()[1]);
      float2 u = float2(up_sum.thread_elements()[0], up_sum.thread_elements()[1]);
      float2 z = g * (1.0f / (1.0f + exp(-g))) * u;
      uint out_row = lane / 4u;
      uint out_slice = (lane / 2u) % 2u;
      uint from = 16u * out_slice + (out_row / 2u) % 2u + 8u * (out_row / 4u);
      float4 result;
      #pragma unroll
      for (uint col = 0u; col < 4u; ++col) {{
        result[col] = simd_shuffle(z, ushort(from + 2u * col))[out_row & 1u];
      }}
      if (lane % 2u == 0u) {{
        int routed_row = out_row < 4u ? low_rows[out_row] : high_rows[out_row - 4u];
        args.output.Write(result, routed_row, 0, slice + int(out_slice));
      }}
      return;
    }}
  }}
"#
    );
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int thread_lane = ucl::GetLocalId<0>();
  int slice = ucl::GetGlobalId<2>();
  int position = 2 * ucl::GetGlobalId<1>();
  if (position >= {rows} || slice >= args.output.Slices()) return;
  {tile}
  int4 order = args.order.Read(0, 0, position / 4);
  int row = order[position % 4];
  bool has_second = position + 1 < {rows};
  int row1 = has_second ? order[position % 4 + 1] : row;
  int4 route = args.routes.Read(0, 0, row / 2);
  int4 route1 = args.routes.Read(0, 0, row1 / 2);
  int slot = 2 * (row % 2);
  int slot1 = 2 * (row1 % 2);
  int expert = route[slot];
  int expert1 = route1[slot1];
  int token = {token};
  int token1 = {token1};
  int column = slice * 4 + thread_lane / 8;
  int pair = thread_lane % 4;
  device const uchar* gate = reinterpret_cast<device const uchar*>(args.weights.GetHandle());
  device const uchar* up = reinterpret_cast<device const uchar*>(args.up_weights.GetHandle());
  float4 sums = float4(0.0f);
  if (column < {n}) {{
    for (int block = (thread_lane % 8) / 4; block < {blocks}; block += 2) {{
      float4 xsum[4] = {{float4(0.0f)}};
      float4 d[8] = {{float4(0.0f)}};
      int offset = (column * {blocks} + block) * 144;
      for (int word = 0; word < 8; ++word) {{
        int at = block * 64 + pair * 16 + word;
        float4 x0 = args.x.Read(token, 0, at);
        float4 x1 = args.x.Read(token, 0, at + 8);
        float4 y0 = args.x.Read(token1, 0, at);
        float4 y1 = args.x.Read(token1, 0, at + 8);
        xsum[0] += x0;
        xsum[1] += x1;
        xsum[2] += y0;
        xsum[3] += y1;
        #pragma unroll
        for (int bank = 0; bank < 2; ++bank) {{
          device const uchar* weights = bank == 0 ? gate : up;
          int at_code = offset + 16 + pair * 32 + word * 4;
          uint packed = *reinterpret_cast<device const uint*>(weights + expert * {bytes} + at_code);
          uint packed1 = expert == expert1 ? packed : *reinterpret_cast<device const uint*>(weights + expert1 * {bytes} + at_code);
          uchar4 q = as_type<uchar4>(packed);
          uchar4 q1 = as_type<uchar4>(packed1);
          d[bank * 4] += x0 * float4(q & uchar4(15));
          d[bank * 4 + 1] += x1 * float4(q >> 4);
          d[bank * 4 + 2] += y0 * float4(q1 & uchar4(15));
          d[bank * 4 + 3] += y1 * float4(q1 >> 4);
        }}
      }}
      #pragma unroll
      for (int bank = 0; bank < 2; ++bank) {{
        device const uchar* weights = bank == 0 ? gate : up;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
          int group = r == 0 ? expert : expert1;
          device const uchar* packed = weights + group * {bytes} + offset;
          float2 header = float2(*reinterpret_cast<device const half2*>(packed));
          #pragma unroll
          for (int nibble = 0; nibble < 2; ++nibble) {{
            int sub = pair * 2 + nibble;
            uint lo = packed[4 + sub % 4];
            uint hi = packed[8 + sub % 4];
            uint scale = lo & 63u;
            uint minimum = hi & 63u;
            if (sub >= 4) {{
              uint both = packed[12 + sub % 4];
              scale = (both & 15u) | ((lo >> 6u) << 4u);
              minimum = (both >> 4u) | ((hi >> 6u) << 4u);
            }}
            float4 t = d[bank * 4 + r * 2 + nibble];
            float4 x = xsum[r * 2 + nibble];
            sums[r * 2 + bank] += (header.x * float(scale)) * (t.x + t.y + t.z + t.w)
                - (header.y * float(minimum)) * (x.x + x.y + x.z + x.w);
          }}
        }}
      }}
    }}
  }}
  sums += ucl::SubGroupShuffleDown(sums, 4u);
  sums += ucl::SubGroupShuffleDown(sums, 2u);
  sums += ucl::SubGroupShuffleDown(sums, 1u);
  float z = sums.x * (1.0f / (1.0f + exp(-sums.x))) * sums.y;
  float z1 = sums.z * (1.0f / (1.0f + exp(-sums.z))) * sums.w;
  float4 result = float4(ucl::SubGroupBroadcast(z, 0u), ucl::SubGroupBroadcast(z, 8u),
                          ucl::SubGroupBroadcast(z, 16u), ucl::SubGroupBroadcast(z, 24u));
  float4 second = float4(ucl::SubGroupBroadcast(z1, 0u), ucl::SubGroupBroadcast(z1, 8u),
                          ucl::SubGroupBroadcast(z1, 16u), ucl::SubGroupBroadcast(z1, 24u));
  if (thread_lane == 0) {{
    args.output.Write(result, row, 0, slice);
    if (has_second) args.output.Write(second, row1, 0, slice);
  }}
}}
"#
    )
}
