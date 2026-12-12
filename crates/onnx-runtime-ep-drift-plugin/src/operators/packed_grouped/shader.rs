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

#[allow(clippy::too_many_arguments)]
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
    skip_minus_one: bool,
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
        skip_minus_one,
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
    projection_source(&projections, true, 1, n, k, route_row, subgroup, false)
}

pub(super) fn fast_q4k_swiglu(bytes: usize, n: usize, k: usize, route_row: RouteRow) -> String {
    let blocks = k / 256;
    let total_pairs = blocks * 4;
    let last_col = n - 1;
    let token = route_row.expression();
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetLocalId<0>();
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int4 route = args.routes.Read(0, 0, row / 2);
  int slot = 2 * (row % 2);
  int expert = route[slot];
  int token = {token};
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const uchar* w_gate =
      reinterpret_cast<device const uchar*>(args.weights.GetHandle()) + expert * {bytes};
  device const uchar* w_up =
      reinterpret_cast<device const uchar*>(args.up_weights.GetHandle()) + expert * {bytes};
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  for (int idx = tid; idx < {total_pairs}; idx += 32) {{
    int block = idx / 4;
    int pair = idx % 4;
    int s_off = (pair & 1) * 2;
    int hi_pair = pair >= 2 ? 1 : 0;
    int x_base = block * 64 + pair * 16;
    float4 xl0 = args.x.Read(token, 0, x_base);
    float4 xl1 = args.x.Read(token, 0, x_base + 1);
    float4 xl2 = args.x.Read(token, 0, x_base + 2);
    float4 xl3 = args.x.Read(token, 0, x_base + 3);
    float4 xl4 = args.x.Read(token, 0, x_base + 4);
    float4 xl5 = args.x.Read(token, 0, x_base + 5);
    float4 xl6 = args.x.Read(token, 0, x_base + 6);
    float4 xl7 = args.x.Read(token, 0, x_base + 7);
    float4 xh0 = args.x.Read(token, 0, x_base + 8);
    float4 xh1 = args.x.Read(token, 0, x_base + 9);
    float4 xh2 = args.x.Read(token, 0, x_base + 10);
    float4 xh3 = args.x.Read(token, 0, x_base + 11);
    float4 xh4 = args.x.Read(token, 0, x_base + 12);
    float4 xh5 = args.x.Read(token, 0, x_base + 13);
    float4 xh6 = args.x.Read(token, 0, x_base + 14);
    float4 xh7 = args.x.Read(token, 0, x_base + 15);
    float4 sl = (xl0 + xl1) + (xl2 + xl3) + (xl4 + xl5) + (xl6 + xl7);
    float4 sh = (xh0 + xh1) + (xh2 + xh3) + (xh4 + xh5) + (xh6 + xh7);
    float sum_lo = (sl.x + sl.y) + (sl.z + sl.w);
    float sum_hi = (sh.x + sh.y) + (sh.z + sh.w);
    int cols[4] = {{c0, c1, c2, c3}};
    float g_acc[4] = {{g0, g1, g2, g3}};
    float u_acc[4] = {{u0, u1, u2, u3}};
    for (int ci = 0; ci < 4; ++ci) {{
      int b_off = (cols[ci] * {blocks} + block) * 144;
      for (int bank = 0; bank < 2; ++bank) {{
        device const uchar* p = (bank == 0 ? w_gate : w_up) + b_off;
        half2 dm = half2(*reinterpret_cast<device const packed_half2*>(p));
        float d = float(dm.x);
        float dmin = float(dm.y);
        uint sl0 = uint(p[4 + s_off]);
        uint sl1 = uint(p[5 + s_off]);
        uint ml0 = uint(p[8 + s_off]);
        uint ml1 = uint(p[9 + s_off]);
        uint sc0 = sl0 & 63u;
        uint sc1 = sl1 & 63u;
        uint m0 = ml0 & 63u;
        uint m1 = ml1 & 63u;
        if (hi_pair != 0) {{
          uint h0 = uint(p[12 + s_off]);
          uint h1 = uint(p[13 + s_off]);
          sc0 = (h0 & 15u) | ((sl0 >> 6u) << 4u);
          m0 = (h0 >> 4u) | ((ml0 >> 6u) << 4u);
          sc1 = (h1 & 15u) | ((sl1 >> 6u) << 4u);
          m1 = (h1 >> 4u) | ((ml1 >> 6u) << 4u);
        }}
        uint4 q0 = uint4(*reinterpret_cast<device const packed_uint4*>(p + 16 + pair * 32));
        uint4 q1 = uint4(*reinterpret_cast<device const packed_uint4*>(p + 32 + pair * 32));
        float dl = dot(xl0, float4(as_type<uchar4>(q0.x) & uchar4(15)))
                 + dot(xl1, float4(as_type<uchar4>(q0.y) & uchar4(15)))
                 + dot(xl2, float4(as_type<uchar4>(q0.z) & uchar4(15)))
                 + dot(xl3, float4(as_type<uchar4>(q0.w) & uchar4(15)))
                 + dot(xl4, float4(as_type<uchar4>(q1.x) & uchar4(15)))
                 + dot(xl5, float4(as_type<uchar4>(q1.y) & uchar4(15)))
                 + dot(xl6, float4(as_type<uchar4>(q1.z) & uchar4(15)))
                 + dot(xl7, float4(as_type<uchar4>(q1.w) & uchar4(15)));
        float dh = dot(xh0, float4(as_type<uchar4>(q0.x >> 4u) & uchar4(15)))
                 + dot(xh1, float4(as_type<uchar4>(q0.y >> 4u) & uchar4(15)))
                 + dot(xh2, float4(as_type<uchar4>(q0.z >> 4u) & uchar4(15)))
                 + dot(xh3, float4(as_type<uchar4>(q0.w >> 4u) & uchar4(15)))
                 + dot(xh4, float4(as_type<uchar4>(q1.x >> 4u) & uchar4(15)))
                 + dot(xh5, float4(as_type<uchar4>(q1.y >> 4u) & uchar4(15)))
                 + dot(xh6, float4(as_type<uchar4>(q1.z >> 4u) & uchar4(15)))
                 + dot(xh7, float4(as_type<uchar4>(q1.w >> 4u) & uchar4(15)));
        float contrib = fma(d * float(sc0), dl, -dmin * float(m0) * sum_lo)
                      + fma(d * float(sc1), dh, -dmin * float(m1) * sum_hi);
        if (bank == 0) g_acc[ci] += contrib; else u_acc[ci] += contrib;
      }}
    }}
    g0 = g_acc[0]; g1 = g_acc[1]; g2 = g_acc[2]; g3 = g_acc[3];
    u0 = u_acc[0]; u1 = u_acc[1]; u2 = u_acc[2]; u3 = u_acc[3];
  }}
  float4 gate_sum = float4(
      ucl::SubGroupReduceAdd(g0), ucl::SubGroupReduceAdd(g1),
      ucl::SubGroupReduceAdd(g2), ucl::SubGroupReduceAdd(g3));
  float4 up_sum = float4(
      ucl::SubGroupReduceAdd(u0), ucl::SubGroupReduceAdd(u1),
      ucl::SubGroupReduceAdd(u2), ucl::SubGroupReduceAdd(u3));
  if (tid == 0) {{
    float4 result;
    for (int lane = 0; lane < 4; ++lane) {{
      float gate = gate_sum[lane];
      float up = up_sum[lane];
      {SWIGLU_LANE}
      if (base_col + lane >= {n}) result[lane] = 0.0f;
    }}
    args.output.Write(result, row, 0, slice);
  }}
}}
"#
    )
}

pub(super) fn fast_q4k_down_mixture(n: usize, k: usize, bytes: usize, selections: usize) -> String {
    let blocks = k / 256;
    let total_pairs = blocks * 4;
    let last_col = n - 1;
    let groups = selections.div_ceil(4).max(1);
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 expert_output[{selections}];
  int local_id = ucl::GetLocalId<0>();
  int lane8 = local_id % 8;
  int team = local_id / 8;
  int token_id = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (token_id >= args.output.Width() || slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const uchar* base_weights =
      reinterpret_cast<device const uchar*>(args.weights.GetHandle());
  for (int selection = team; selection < {selections}; selection += {groups} * 4) {{
    int token = token_id * {selections} + selection;
    int4 route = args.routes.Read(0, 0, token / 2);
    int expert = route[2 * (token % 2)];
    device const uchar* w_exp = base_weights + expert * {bytes};
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int idx = lane8; idx < {total_pairs}; idx += 8) {{
      int block = idx / 4;
      int pair = idx % 4;
      int s_off = (pair & 1) * 2;
      int hi_pair = pair >= 2 ? 1 : 0;
      int x_base = block * 64 + pair * 16;
      float4 xl0 = args.x.Read(token, 0, x_base);
      float4 xl1 = args.x.Read(token, 0, x_base + 1);
      float4 xl2 = args.x.Read(token, 0, x_base + 2);
      float4 xl3 = args.x.Read(token, 0, x_base + 3);
      float4 xl4 = args.x.Read(token, 0, x_base + 4);
      float4 xl5 = args.x.Read(token, 0, x_base + 5);
      float4 xl6 = args.x.Read(token, 0, x_base + 6);
      float4 xl7 = args.x.Read(token, 0, x_base + 7);
      float4 xh0 = args.x.Read(token, 0, x_base + 8);
      float4 xh1 = args.x.Read(token, 0, x_base + 9);
      float4 xh2 = args.x.Read(token, 0, x_base + 10);
      float4 xh3 = args.x.Read(token, 0, x_base + 11);
      float4 xh4 = args.x.Read(token, 0, x_base + 12);
      float4 xh5 = args.x.Read(token, 0, x_base + 13);
      float4 xh6 = args.x.Read(token, 0, x_base + 14);
      float4 xh7 = args.x.Read(token, 0, x_base + 15);
      float4 sl = (xl0 + xl1) + (xl2 + xl3) + (xl4 + xl5) + (xl6 + xl7);
      float4 sh = (xh0 + xh1) + (xh2 + xh3) + (xh4 + xh5) + (xh6 + xh7);
      float sum_lo = (sl.x + sl.y) + (sl.z + sl.w);
      float sum_hi = (sh.x + sh.y) + (sh.z + sh.w);
      int cols[4] = {{c0, c1, c2, c3}};
      float acc[4] = {{a0, a1, a2, a3}};
      for (int ci = 0; ci < 4; ++ci) {{
        device const uchar* p = w_exp + (cols[ci] * {blocks} + block) * 144;
        half2 dm = half2(*reinterpret_cast<device const packed_half2*>(p));
        float d = float(dm.x);
        float dmin = float(dm.y);
        uint sl0 = uint(p[4 + s_off]);
        uint sl1 = uint(p[5 + s_off]);
        uint ml0 = uint(p[8 + s_off]);
        uint ml1 = uint(p[9 + s_off]);
        uint sc0 = sl0 & 63u;
        uint sc1 = sl1 & 63u;
        uint m0 = ml0 & 63u;
        uint m1 = ml1 & 63u;
        if (hi_pair != 0) {{
          uint h0 = uint(p[12 + s_off]);
          uint h1 = uint(p[13 + s_off]);
          sc0 = (h0 & 15u) | ((sl0 >> 6u) << 4u);
          m0 = (h0 >> 4u) | ((ml0 >> 6u) << 4u);
          sc1 = (h1 & 15u) | ((sl1 >> 6u) << 4u);
          m1 = (h1 >> 4u) | ((ml1 >> 6u) << 4u);
        }}
        uint4 q0 = uint4(*reinterpret_cast<device const packed_uint4*>(p + 16 + pair * 32));
        uint4 q1 = uint4(*reinterpret_cast<device const packed_uint4*>(p + 32 + pair * 32));
        float dl = dot(xl0, float4(as_type<uchar4>(q0.x) & uchar4(15)))
                 + dot(xl1, float4(as_type<uchar4>(q0.y) & uchar4(15)))
                 + dot(xl2, float4(as_type<uchar4>(q0.z) & uchar4(15)))
                 + dot(xl3, float4(as_type<uchar4>(q0.w) & uchar4(15)))
                 + dot(xl4, float4(as_type<uchar4>(q1.x) & uchar4(15)))
                 + dot(xl5, float4(as_type<uchar4>(q1.y) & uchar4(15)))
                 + dot(xl6, float4(as_type<uchar4>(q1.z) & uchar4(15)))
                 + dot(xl7, float4(as_type<uchar4>(q1.w) & uchar4(15)));
        float dh = dot(xh0, float4(as_type<uchar4>(q0.x >> 4u) & uchar4(15)))
                 + dot(xh1, float4(as_type<uchar4>(q0.y >> 4u) & uchar4(15)))
                 + dot(xh2, float4(as_type<uchar4>(q0.z >> 4u) & uchar4(15)))
                 + dot(xh3, float4(as_type<uchar4>(q0.w >> 4u) & uchar4(15)))
                 + dot(xh4, float4(as_type<uchar4>(q1.x >> 4u) & uchar4(15)))
                 + dot(xh5, float4(as_type<uchar4>(q1.y >> 4u) & uchar4(15)))
                 + dot(xh6, float4(as_type<uchar4>(q1.z >> 4u) & uchar4(15)))
                 + dot(xh7, float4(as_type<uchar4>(q1.w >> 4u) & uchar4(15)));
        acc[ci] += fma(d * float(sc0), dl, -dmin * float(m0) * sum_lo)
                 + fma(d * float(sc1), dh, -dmin * float(m1) * sum_hi);
      }}
      a0 = acc[0]; a1 = acc[1]; a2 = acc[2]; a3 = acc[3];
    }}
    a0 += ucl::SubGroupShuffleDown(a0, 4u); a0 += ucl::SubGroupShuffleDown(a0, 2u); a0 += ucl::SubGroupShuffleDown(a0, 1u);
    a1 += ucl::SubGroupShuffleDown(a1, 4u); a1 += ucl::SubGroupShuffleDown(a1, 2u); a1 += ucl::SubGroupShuffleDown(a1, 1u);
    a2 += ucl::SubGroupShuffleDown(a2, 4u); a2 += ucl::SubGroupShuffleDown(a2, 2u); a2 += ucl::SubGroupShuffleDown(a2, 1u);
    a3 += ucl::SubGroupShuffleDown(a3, 4u); a3 += ucl::SubGroupShuffleDown(a3, 2u); a3 += ucl::SubGroupShuffleDown(a3, 1u);
    if (lane8 == 0) {{
      expert_output[selection] = float4(
          a0,
          base_col + 1 < {n} ? a1 : 0.0f,
          base_col + 2 < {n} ? a2 : 0.0f,
          base_col + 3 < {n} ? a3 : 0.0f);
    }}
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

#[allow(clippy::too_many_arguments)]
fn projection_source(
    projections: &str,
    swiglu: bool,
    segments: usize,
    n: usize,
    k: usize,
    route_row: RouteRow,
    subgroup: bool,
    skip_minus_one: bool,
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
#[allow(clippy::too_many_arguments)]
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
    if !matches!(format, Format::Q2K | Format::Q4K) {
        return codec_dot(
            format,
            k,
            expert_bytes,
            bank_offset,
            bank_stride,
            results,
            subgroup,
            separate,
        );
    }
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

#[allow(clippy::too_many_arguments)]
fn codec_dot(
    format: Format,
    k: usize,
    expert_bytes: usize,
    bank_offset: usize,
    bank_stride: usize,
    results: &[&str],
    subgroup: bool,
    separate: bool,
) -> String {
    let (width, bytes) = format.block();
    let blocks = k / width;
    let units = 256 / width;
    let decode =
        crate::packed_codecs::decode_program(format as i32).replace("result[lane]", "decoded");
    let (lane, step) = if subgroup {
        ("thread_lane % 8", 8)
    } else {
        ("0", 1)
    };
    let mut code = String::new();
    for (bank, result) in results.iter().enumerate() {
        let offset = bank_offset + bank * bank_stride;
        let input = if separate && bank > 0 {
            "args.up_weights"
        } else {
            "args.weights"
        };
        let decode = decode.replace("args.src", input);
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
