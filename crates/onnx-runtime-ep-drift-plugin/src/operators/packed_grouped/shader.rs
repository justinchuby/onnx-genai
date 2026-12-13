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

pub(super) fn q4k_bin_routes(
    rows: usize,
    groups: usize,
    max_tiles: usize,
    tile_m: usize,
    route_row: RouteRow,
) -> String {
    let token_expr = route_row.expression();
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup atomic_uint tg_counts[{groups}];
  int local = ucl::GetLocalId<0>();
  for (int e = local; e < {groups}; e += 256) {{
    atomic_store_explicit(&tg_counts[e], 0u, memory_order_relaxed);
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  for (int row = local; row < {rows}; row += 256) {{
    int4 route = args.routes.Read(0, 0, row / 2);
    int expert = route[2 * (row % 2)];
    if (expert >= 0 && expert < {groups}) {{
      atomic_fetch_add_explicit(&tg_counts[expert], 1u, memory_order_relaxed);
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    uint sum = 0u;
    int tile_idx = 0;
    for (int e = 0; e < {groups}; ++e) {{
      uint c = atomic_load_explicit(&tg_counts[e], memory_order_relaxed);
      atomic_store_explicit(&tg_counts[e], sum, memory_order_relaxed);
      for (int off = 0; off < int(c); off += {tile_m}) {{
        int take = min({tile_m}, int(c) - off);
        int4 tinfo = int4(e, int(sum) + off, take, 0);
        args.tiles.Write(tinfo, tile_idx, 0, 0);
        tile_idx += 1;
      }}
      sum += c;
    }}
    int4 empty = int4(0, 0, 0, 0);
    while (tile_idx < {max_tiles}) {{
      args.tiles.Write(empty, tile_idx, 0, 0);
      tile_idx += 1;
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  for (int row = local; row < {rows}; row += 256) {{
    int4 route = args.routes.Read(0, 0, row / 2);
    int slot = 2 * (row % 2);
    int expert = route[slot];
    if (expert >= 0 && expert < {groups}) {{
      uint pos = atomic_fetch_add_explicit(&tg_counts[expert], 1u, memory_order_relaxed);
      int tok = {token_expr};
      int4 entry = int4(row, tok, 0, 0);
      args.sorted.Write(entry, int(pos), 0, 0);
    }}
  }}
}}
"#
    )
}

pub(super) fn q4k_swiglu_grouped_32x32(bytes: usize, n: usize, k: usize) -> String {
    let blocks = k / 256;
    let last_col = n - 1;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup int tg_row[32];
  threadgroup int tg_tok[32];
  threadgroup float As[32][36];
  threadgroup float Bg[32][36];
  threadgroup float Bu[32][36];
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int sg_m = sg >> 1;
  int sg_n = sg & 1;
  int4 tinfo = args.tiles.Read(ucl::GetGroupId<1>(), 0, 0);
  int expert = tinfo.x;
  int start = tinfo.y;
  int m_count = tinfo.z;
  if (m_count <= 0) return;
  int col0 = ucl::GetGroupId<2>() * 32;
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col = local >> 2;
  int w_lane = local & 3;
  int c_clamped = min(col0 + b_col, {last_col});
  bool c_valid = (col0 + b_col) < {n};
  device const uchar* w_gate =
      reinterpret_cast<device const uchar*>(args.weights.GetHandle()) + expert * {bytes};
  device const uchar* w_up =
      reinterpret_cast<device const uchar*>(args.up_weights.GetHandle()) + expert * {bytes};
  int slice0 = col0 >> 2;
  int kb = w_lane * 8;
  int ak = a_vec * 8;
  if (local < 32) {{
    if (local < m_count) {{
      int4 entry = args.sorted.Read(start + local, 0, 0);
      tg_row[local] = entry.x;
      tg_tok[local] = entry.y;
    }} else {{
      tg_row[local] = 0;
      tg_tok[local] = 0;
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  int r_tok = tg_tok[a_row];
  bool r_valid = a_row < m_count;
  simdgroup_float8x8 cg00(0.0f), cg01(0.0f), cg10(0.0f), cg11(0.0f);
  simdgroup_float8x8 cu00(0.0f), cu01(0.0f), cu10(0.0f), cu11(0.0f);
  for (int block = 0; block < {blocks}; ++block) {{
    device const uchar* pg = w_gate + (c_clamped * {blocks} + block) * 144;
    device const uchar* pu = w_up + (c_clamped * {blocks} + block) * 144;
    uint4 hg = uint4(*reinterpret_cast<device const packed_uint4*>(pg));
    uint4 hu = uint4(*reinterpret_cast<device const packed_uint4*>(pu));
    half2 dmg = as_type<half2>(hg.x);
    float dg = c_valid ? float(dmg.x) : 0.0f;
    float dgm = c_valid ? -float(dmg.y) : 0.0f;
    half2 dmu = as_type<half2>(hu.x);
    float du = c_valid ? float(dmu.x) : 0.0f;
    float dum = c_valid ? -float(dmu.y) : 0.0f;
    for (int pair = 0; pair < 4; ++pair) {{
      uint shift = uint((pair & 1) * 2) * 8u;
      int hi_pair = pair >= 2 ? 1 : 0;
      uint gsl0 = (hg.y >> shift) & 255u;
      uint gsl1 = (hg.y >> (shift + 8u)) & 255u;
      uint gml0 = (hg.z >> shift) & 255u;
      uint gml1 = (hg.z >> (shift + 8u)) & 255u;
      uint gsc0 = gsl0 & 63u, gsc1 = gsl1 & 63u;
      uint gm0 = gml0 & 63u, gm1 = gml1 & 63u;
      if (hi_pair != 0) {{
        uint h0 = (hg.w >> shift) & 255u;
        uint h1 = (hg.w >> (shift + 8u)) & 255u;
        gsc0 = (h0 & 15u) | ((gsl0 >> 6u) << 4u);
        gm0 = (h0 >> 4u) | ((gml0 >> 6u) << 4u);
        gsc1 = (h1 & 15u) | ((gsl1 >> 6u) << 4u);
        gm1 = (h1 >> 4u) | ((gml1 >> 6u) << 4u);
      }}
      uint usl0 = (hu.y >> shift) & 255u;
      uint usl1 = (hu.y >> (shift + 8u)) & 255u;
      uint uml0 = (hu.z >> shift) & 255u;
      uint uml1 = (hu.z >> (shift + 8u)) & 255u;
      uint usc0 = usl0 & 63u, usc1 = usl1 & 63u;
      uint um0 = uml0 & 63u, um1 = uml1 & 63u;
      if (hi_pair != 0) {{
        uint h0 = (hu.w >> shift) & 255u;
        uint h1 = (hu.w >> (shift + 8u)) & 255u;
        usc0 = (h0 & 15u) | ((usl0 >> 6u) << 4u);
        um0 = (h0 >> 4u) | ((uml0 >> 6u) << 4u);
        usc1 = (h1 & 15u) | ((usl1 >> 6u) << 4u);
        um1 = (h1 >> 4u) | ((uml1 >> 6u) << 4u);
      }}
      device const uint* qgp = reinterpret_cast<device const uint*>(pg + 16 + pair * 32);
      uint qg0 = qgp[w_lane * 2];
      uint qg1 = qgp[w_lane * 2 + 1];
      device const uint* qup = reinterpret_cast<device const uint*>(pu + 16 + pair * 32);
      uint qu0 = qup[w_lane * 2];
      uint qu1 = qup[w_lane * 2 + 1];
      int k_base_slice = block * 64 + pair * 16;
      // Sub-block lo: load As, Bg, Bu simultaneously (halves barriers!)
      float4 x0 = r_valid ? args.x.Read(r_tok, 0, k_base_slice + a_vec * 2) : float4(0.0f);
      float4 x1 = r_valid ? args.x.Read(r_tok, 0, k_base_slice + a_vec * 2 + 1) : float4(0.0f);
      As[a_row][ak + 0] = x0.x; As[a_row][ak + 1] = x0.y;
      As[a_row][ak + 2] = x0.z; As[a_row][ak + 3] = x0.w;
      As[a_row][ak + 4] = x1.x; As[a_row][ak + 5] = x1.y;
      As[a_row][ak + 6] = x1.z; As[a_row][ak + 7] = x1.w;
      float gs0 = dg * float(gsc0);
      float gmn0 = dgm * float(gm0);
      float4 vga = fma(float4(as_type<uchar4>(qg0) & uchar4(15)), gs0, gmn0);
      float4 vgb = fma(float4(as_type<uchar4>(qg1) & uchar4(15)), gs0, gmn0);
      Bg[kb + 0][b_col] = vga.x; Bg[kb + 1][b_col] = vga.y;
      Bg[kb + 2][b_col] = vga.z; Bg[kb + 3][b_col] = vga.w;
      Bg[kb + 4][b_col] = vgb.x; Bg[kb + 5][b_col] = vgb.y;
      Bg[kb + 6][b_col] = vgb.z; Bg[kb + 7][b_col] = vgb.w;
      float us0 = du * float(usc0);
      float umn0 = dum * float(um0);
      float4 vua = fma(float4(as_type<uchar4>(qu0) & uchar4(15)), us0, umn0);
      float4 vub = fma(float4(as_type<uchar4>(qu1) & uchar4(15)), us0, umn0);
      Bu[kb + 0][b_col] = vua.x; Bu[kb + 1][b_col] = vua.y;
      Bu[kb + 2][b_col] = vua.z; Bu[kb + 3][b_col] = vua.w;
      Bu[kb + 4][b_col] = vub.x; Bu[kb + 5][b_col] = vub.y;
      Bu[kb + 6][b_col] = vub.z; Bu[kb + 7][b_col] = vub.w;
      ucl::SyncThreads<WorkGroup, Local>();
      if (sg_m == 0 || m_count > 16) {{
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {{
          simdgroup_float8x8 a0, a1, bg0, bg1, bu0, bu1;
          simdgroup_load(a0, &As[sg_m * 16 + 0][kk], 36);
          simdgroup_load(a1, &As[sg_m * 16 + 8][kk], 36);
          simdgroup_load(bg0, &Bg[kk][sg_n * 16 + 0], 36);
          simdgroup_load(bg1, &Bg[kk][sg_n * 16 + 8], 36);
          simdgroup_load(bu0, &Bu[kk][sg_n * 16 + 0], 36);
          simdgroup_load(bu1, &Bu[kk][sg_n * 16 + 8], 36);
          simdgroup_multiply_accumulate(cg00, a0, bg0, cg00);
          simdgroup_multiply_accumulate(cg01, a0, bg1, cg01);
          simdgroup_multiply_accumulate(cg10, a1, bg0, cg10);
          simdgroup_multiply_accumulate(cg11, a1, bg1, cg11);
          simdgroup_multiply_accumulate(cu00, a0, bu0, cu00);
          simdgroup_multiply_accumulate(cu01, a0, bu1, cu01);
          simdgroup_multiply_accumulate(cu10, a1, bu0, cu10);
          simdgroup_multiply_accumulate(cu11, a1, bu1, cu11);
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
      // Sub-block hi
      x0 = r_valid ? args.x.Read(r_tok, 0, k_base_slice + 8 + a_vec * 2) : float4(0.0f);
      x1 = r_valid ? args.x.Read(r_tok, 0, k_base_slice + 8 + a_vec * 2 + 1) : float4(0.0f);
      As[a_row][ak + 0] = x0.x; As[a_row][ak + 1] = x0.y;
      As[a_row][ak + 2] = x0.z; As[a_row][ak + 3] = x0.w;
      As[a_row][ak + 4] = x1.x; As[a_row][ak + 5] = x1.y;
      As[a_row][ak + 6] = x1.z; As[a_row][ak + 7] = x1.w;
      float gs1 = dg * float(gsc1);
      float gmn1 = dgm * float(gm1);
      vga = fma(float4(as_type<uchar4>(qg0 >> 4u) & uchar4(15)), gs1, gmn1);
      vgb = fma(float4(as_type<uchar4>(qg1 >> 4u) & uchar4(15)), gs1, gmn1);
      Bg[kb + 0][b_col] = vga.x; Bg[kb + 1][b_col] = vga.y;
      Bg[kb + 2][b_col] = vga.z; Bg[kb + 3][b_col] = vga.w;
      Bg[kb + 4][b_col] = vgb.x; Bg[kb + 5][b_col] = vgb.y;
      Bg[kb + 6][b_col] = vgb.z; Bg[kb + 7][b_col] = vgb.w;
      float us1 = du * float(usc1);
      float umn1 = dum * float(um1);
      vua = fma(float4(as_type<uchar4>(qu0 >> 4u) & uchar4(15)), us1, umn1);
      vub = fma(float4(as_type<uchar4>(qu1 >> 4u) & uchar4(15)), us1, umn1);
      Bu[kb + 0][b_col] = vua.x; Bu[kb + 1][b_col] = vua.y;
      Bu[kb + 2][b_col] = vua.z; Bu[kb + 3][b_col] = vua.w;
      Bu[kb + 4][b_col] = vub.x; Bu[kb + 5][b_col] = vub.y;
      Bu[kb + 6][b_col] = vub.z; Bu[kb + 7][b_col] = vub.w;
      ucl::SyncThreads<WorkGroup, Local>();
      if (sg_m == 0 || m_count > 16) {{
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {{
          simdgroup_float8x8 a0, a1, bg0, bg1, bu0, bu1;
          simdgroup_load(a0, &As[sg_m * 16 + 0][kk], 36);
          simdgroup_load(a1, &As[sg_m * 16 + 8][kk], 36);
          simdgroup_load(bg0, &Bg[kk][sg_n * 16 + 0], 36);
          simdgroup_load(bg1, &Bg[kk][sg_n * 16 + 8], 36);
          simdgroup_load(bu0, &Bu[kk][sg_n * 16 + 0], 36);
          simdgroup_load(bu1, &Bu[kk][sg_n * 16 + 8], 36);
          simdgroup_multiply_accumulate(cg00, a0, bg0, cg00);
          simdgroup_multiply_accumulate(cg01, a0, bg1, cg01);
          simdgroup_multiply_accumulate(cg10, a1, bg0, cg10);
          simdgroup_multiply_accumulate(cg11, a1, bg1, cg11);
          simdgroup_multiply_accumulate(cu00, a0, bu0, cu00);
          simdgroup_multiply_accumulate(cu01, a0, bu1, cu01);
          simdgroup_multiply_accumulate(cu10, a1, bu0, cu10);
          simdgroup_multiply_accumulate(cu11, a1, bu1, cu11);
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}
  simdgroup_store(cg00, &As[sg_m * 16 + 0][sg_n * 16 + 0], 36);
  simdgroup_store(cg01, &As[sg_m * 16 + 0][sg_n * 16 + 8], 36);
  simdgroup_store(cg10, &As[sg_m * 16 + 8][sg_n * 16 + 0], 36);
  simdgroup_store(cg11, &As[sg_m * 16 + 8][sg_n * 16 + 8], 36);
  simdgroup_store(cu00, &Bg[sg_m * 16 + 0][sg_n * 16 + 0], 36);
  simdgroup_store(cu01, &Bg[sg_m * 16 + 0][sg_n * 16 + 8], 36);
  simdgroup_store(cu10, &Bg[sg_m * 16 + 8][sg_n * 16 + 0], 36);
  simdgroup_store(cu11, &Bg[sg_m * 16 + 8][sg_n * 16 + 8], 36);
  ucl::SyncThreads<WorkGroup, Local>();
  if (r_valid) {{
    int out_row = tg_row[a_row];
    for (int half_idx = 0; half_idx < 2; ++half_idx) {{
      int s = slice0 + a_vec * 2 + half_idx;
      if (s < args.output.Slices()) {{
        int c_off = (a_vec * 2 + half_idx) * 4;
        float4 result;
        for (int lane = 0; lane < 4; ++lane) {{
          float gate = As[a_row][c_off + lane];
          float up = Bg[a_row][c_off + lane];
          {SWIGLU_LANE}
          if (col0 + c_off + lane >= {n}) result[lane] = 0.0f;
        }}
        args.output.Write(result, out_row, 0, s);
      }}
    }}
  }}
}}
"#
    )
}

pub(super) fn q4k_down_grouped_32x64(bytes: usize, n: usize, k: usize) -> String {
    let blocks = k / 256;
    let last_col = n - 1;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup int tg_row[32];
  threadgroup float As[32][36];
  threadgroup float Bs[32][68];
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int sg_m = sg >> 1;
  int sg_n = sg & 1;
  int4 tinfo = args.tiles.Read(ucl::GetGroupId<1>(), 0, 0);
  int expert = tinfo.x;
  int start = tinfo.y;
  int m_count = tinfo.z;
  if (m_count <= 0) return;
  int col0 = ucl::GetGroupId<2>() * 64;
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col0 = local >> 2;
  int b_col1 = b_col0 + 32;
  int w_lane = local & 3;
  int c_clamped0 = min(col0 + b_col0, {last_col});
  bool c_valid0 = (col0 + b_col0) < {n};
  int c_clamped1 = min(col0 + b_col1, {last_col});
  bool c_valid1 = (col0 + b_col1) < {n};
  device const uchar* w_down =
      reinterpret_cast<device const uchar*>(args.weights.GetHandle()) + expert * {bytes};
  int slice0 = col0 >> 2;
  int kb = w_lane * 8;
  int ak = a_vec * 8;
  if (local < 32) {{
    if (local < m_count) {{
      tg_row[local] = args.sorted.Read(start + local, 0, 0).x;
    }} else {{
      tg_row[local] = 0;
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  int r_in = tg_row[a_row];
  bool r_valid = a_row < m_count;
  simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
  simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
  for (int block = 0; block < {blocks}; ++block) {{
    device const uchar* pd0 = w_down + (c_clamped0 * {blocks} + block) * 144;
    device const uchar* pd1 = w_down + (c_clamped1 * {blocks} + block) * 144;
    uint4 hd0 = uint4(*reinterpret_cast<device const packed_uint4*>(pd0));
    uint4 hd1 = uint4(*reinterpret_cast<device const packed_uint4*>(pd1));
    half2 dm0 = as_type<half2>(hd0.x);
    float d0 = c_valid0 ? float(dm0.x) : 0.0f;
    float dmin0 = c_valid0 ? -float(dm0.y) : 0.0f;
    half2 dm1 = as_type<half2>(hd1.x);
    float d1 = c_valid1 ? float(dm1.x) : 0.0f;
    float dmin1 = c_valid1 ? -float(dm1.y) : 0.0f;
    for (int pair = 0; pair < 4; ++pair) {{
      uint shift = uint((pair & 1) * 2) * 8u;
      int hi_pair = pair >= 2 ? 1 : 0;
      uint sl0a = (hd0.y >> shift) & 255u, sl1a = (hd0.y >> (shift + 8u)) & 255u;
      uint ml0a = (hd0.z >> shift) & 255u, ml1a = (hd0.z >> (shift + 8u)) & 255u;
      uint sc0a = sl0a & 63u, sc1a = sl1a & 63u, m0a = ml0a & 63u, m1a = ml1a & 63u;
      if (hi_pair != 0) {{
        uint h0 = (hd0.w >> shift) & 255u, h1 = (hd0.w >> (shift + 8u)) & 255u;
        sc0a = (h0 & 15u) | ((sl0a >> 6u) << 4u); m0a = (h0 >> 4u) | ((ml0a >> 6u) << 4u);
        sc1a = (h1 & 15u) | ((sl1a >> 6u) << 4u); m1a = (h1 >> 4u) | ((ml1a >> 6u) << 4u);
      }}
      uint sl0b = (hd1.y >> shift) & 255u, sl1b = (hd1.y >> (shift + 8u)) & 255u;
      uint ml0b = (hd1.z >> shift) & 255u, ml1b = (hd1.z >> (shift + 8u)) & 255u;
      uint sc0b = sl0b & 63u, sc1b = sl1b & 63u, m0b = ml0b & 63u, m1b = ml1b & 63u;
      if (hi_pair != 0) {{
        uint h0 = (hd1.w >> shift) & 255u, h1 = (hd1.w >> (shift + 8u)) & 255u;
        sc0b = (h0 & 15u) | ((sl0b >> 6u) << 4u); m0b = (h0 >> 4u) | ((ml0b >> 6u) << 4u);
        sc1b = (h1 & 15u) | ((sl1b >> 6u) << 4u); m1b = (h1 >> 4u) | ((ml1b >> 6u) << 4u);
      }}
      device const uint* qp0 = reinterpret_cast<device const uint*>(pd0 + 16 + pair * 32);
      uint q0a = qp0[w_lane * 2], q1a = qp0[w_lane * 2 + 1];
      device const uint* qp1 = reinterpret_cast<device const uint*>(pd1 + 16 + pair * 32);
      uint q0b = qp1[w_lane * 2], q1b = qp1[w_lane * 2 + 1];
      int k_base_slice = block * 64 + pair * 16;
      // Sub-block lo
      float4 x0 = r_valid ? args.x.Read(r_in, 0, k_base_slice + a_vec * 2) : float4(0.0f);
      float4 x1 = r_valid ? args.x.Read(r_in, 0, k_base_slice + a_vec * 2 + 1) : float4(0.0f);
      As[a_row][ak + 0] = x0.x; As[a_row][ak + 1] = x0.y;
      As[a_row][ak + 2] = x0.z; As[a_row][ak + 3] = x0.w;
      As[a_row][ak + 4] = x1.x; As[a_row][ak + 5] = x1.y;
      As[a_row][ak + 6] = x1.z; As[a_row][ak + 7] = x1.w;
      float s0a = d0 * float(sc0a), mn0a = dmin0 * float(m0a);
      float4 va = fma(float4(as_type<uchar4>(q0a) & uchar4(15)), s0a, mn0a);
      float4 vb = fma(float4(as_type<uchar4>(q1a) & uchar4(15)), s0a, mn0a);
      Bs[kb + 0][b_col0] = va.x; Bs[kb + 1][b_col0] = va.y;
      Bs[kb + 2][b_col0] = va.z; Bs[kb + 3][b_col0] = va.w;
      Bs[kb + 4][b_col0] = vb.x; Bs[kb + 5][b_col0] = vb.y;
      Bs[kb + 6][b_col0] = vb.z; Bs[kb + 7][b_col0] = vb.w;
      float s0b = d1 * float(sc0b), mn0b = dmin1 * float(m0b);
      va = fma(float4(as_type<uchar4>(q0b) & uchar4(15)), s0b, mn0b);
      vb = fma(float4(as_type<uchar4>(q1b) & uchar4(15)), s0b, mn0b);
      Bs[kb + 0][b_col1] = va.x; Bs[kb + 1][b_col1] = va.y;
      Bs[kb + 2][b_col1] = va.z; Bs[kb + 3][b_col1] = va.w;
      Bs[kb + 4][b_col1] = vb.x; Bs[kb + 5][b_col1] = vb.y;
      Bs[kb + 6][b_col1] = vb.z; Bs[kb + 7][b_col1] = vb.w;
      ucl::SyncThreads<WorkGroup, Local>();
      if (sg_m == 0 || m_count > 16) {{
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {{
          simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
          simdgroup_load(a0, &As[sg_m * 16 + 0][kk], 36);
          simdgroup_load(a1, &As[sg_m * 16 + 8][kk], 36);
          simdgroup_load(b0, &Bs[kk][sg_n * 32 + 0], 68);
          simdgroup_load(b1, &Bs[kk][sg_n * 32 + 8], 68);
          simdgroup_load(b2, &Bs[kk][sg_n * 32 + 16], 68);
          simdgroup_load(b3, &Bs[kk][sg_n * 32 + 24], 68);
          simdgroup_multiply_accumulate(c00, a0, b0, c00);
          simdgroup_multiply_accumulate(c01, a0, b1, c01);
          simdgroup_multiply_accumulate(c02, a0, b2, c02);
          simdgroup_multiply_accumulate(c03, a0, b3, c03);
          simdgroup_multiply_accumulate(c10, a1, b0, c10);
          simdgroup_multiply_accumulate(c11, a1, b1, c11);
          simdgroup_multiply_accumulate(c12, a1, b2, c12);
          simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
      // Sub-block hi
      x0 = r_valid ? args.x.Read(r_in, 0, k_base_slice + 8 + a_vec * 2) : float4(0.0f);
      x1 = r_valid ? args.x.Read(r_in, 0, k_base_slice + 8 + a_vec * 2 + 1) : float4(0.0f);
      As[a_row][ak + 0] = x0.x; As[a_row][ak + 1] = x0.y;
      As[a_row][ak + 2] = x0.z; As[a_row][ak + 3] = x0.w;
      As[a_row][ak + 4] = x1.x; As[a_row][ak + 5] = x1.y;
      As[a_row][ak + 6] = x1.z; As[a_row][ak + 7] = x1.w;
      float s1a = d0 * float(sc1a), mn1a = dmin0 * float(m1a);
      va = fma(float4(as_type<uchar4>(q0a >> 4u) & uchar4(15)), s1a, mn1a);
      vb = fma(float4(as_type<uchar4>(q1a >> 4u) & uchar4(15)), s1a, mn1a);
      Bs[kb + 0][b_col0] = va.x; Bs[kb + 1][b_col0] = va.y;
      Bs[kb + 2][b_col0] = va.z; Bs[kb + 3][b_col0] = va.w;
      Bs[kb + 4][b_col0] = vb.x; Bs[kb + 5][b_col0] = vb.y;
      Bs[kb + 6][b_col0] = vb.z; Bs[kb + 7][b_col0] = vb.w;
      float s1b = d1 * float(sc1b), mn1b = dmin1 * float(m1b);
      va = fma(float4(as_type<uchar4>(q0b >> 4u) & uchar4(15)), s1b, mn1b);
      vb = fma(float4(as_type<uchar4>(q1b >> 4u) & uchar4(15)), s1b, mn1b);
      Bs[kb + 0][b_col1] = va.x; Bs[kb + 1][b_col1] = va.y;
      Bs[kb + 2][b_col1] = va.z; Bs[kb + 3][b_col1] = va.w;
      Bs[kb + 4][b_col1] = vb.x; Bs[kb + 5][b_col1] = vb.y;
      Bs[kb + 6][b_col1] = vb.z; Bs[kb + 7][b_col1] = vb.w;
      ucl::SyncThreads<WorkGroup, Local>();
      if (sg_m == 0 || m_count > 16) {{
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {{
          simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
          simdgroup_load(a0, &As[sg_m * 16 + 0][kk], 36);
          simdgroup_load(a1, &As[sg_m * 16 + 8][kk], 36);
          simdgroup_load(b0, &Bs[kk][sg_n * 32 + 0], 68);
          simdgroup_load(b1, &Bs[kk][sg_n * 32 + 8], 68);
          simdgroup_load(b2, &Bs[kk][sg_n * 32 + 16], 68);
          simdgroup_load(b3, &Bs[kk][sg_n * 32 + 24], 68);
          simdgroup_multiply_accumulate(c00, a0, b0, c00);
          simdgroup_multiply_accumulate(c01, a0, b1, c01);
          simdgroup_multiply_accumulate(c02, a0, b2, c02);
          simdgroup_multiply_accumulate(c03, a0, b3, c03);
          simdgroup_multiply_accumulate(c10, a1, b0, c10);
          simdgroup_multiply_accumulate(c11, a1, b1, c11);
          simdgroup_multiply_accumulate(c12, a1, b2, c12);
          simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}
  // Reuse Bs[32][68] directly for all 32x64 outputs in one pass!
  simdgroup_store(c00, &Bs[sg_m * 16 + 0][sg_n * 32 + 0], 68);
  simdgroup_store(c01, &Bs[sg_m * 16 + 0][sg_n * 32 + 8], 68);
  simdgroup_store(c02, &Bs[sg_m * 16 + 0][sg_n * 32 + 16], 68);
  simdgroup_store(c03, &Bs[sg_m * 16 + 0][sg_n * 32 + 24], 68);
  simdgroup_store(c10, &Bs[sg_m * 16 + 8][sg_n * 32 + 0], 68);
  simdgroup_store(c11, &Bs[sg_m * 16 + 8][sg_n * 32 + 8], 68);
  simdgroup_store(c12, &Bs[sg_m * 16 + 8][sg_n * 32 + 16], 68);
  simdgroup_store(c13, &Bs[sg_m * 16 + 8][sg_n * 32 + 24], 68);
  ucl::SyncThreads<WorkGroup, Local>();
  if (r_valid) {{
    for (int p = 0; p < 4; ++p) {{
      int s = slice0 + a_vec * 4 + p;
      if (s < args.output.Slices()) {{
        int c = (a_vec * 4 + p) * 4;
        float4 out_v = float4(Bs[a_row][c], Bs[a_row][c + 1], Bs[a_row][c + 2], Bs[a_row][c + 3]);
        args.output.Write(out_v, r_in, 0, s);
      }}
    }}
  }}
}}
"#
    )
}

pub(super) fn q4k_swiglu_grouped_m4_32x64(bytes: usize, n: usize, k: usize) -> String {
    let blocks = k / 256;
    let last_col = n - 1;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup int tg_row[32];
  threadgroup int tg_tok[32];
  // 10.24 KB shared slab: As[32*32] (2 KB) + Bg[64*32] (4 KB) + Bu[64*32] (4 KB) in half,
  // reused at epilogue as two [16*64] float tiles (8 KB).
  threadgroup float slab[2560];
  threadgroup half* As = reinterpret_cast<threadgroup half*>(slab);
  threadgroup half* Bg = As + 32 * 32;
  threadgroup half* Bu = Bg + 64 * 32;
  int local = ucl::GetLocalId<0>();
  int4 tinfo = args.tiles.Read(ucl::GetGroupId<1>(), 0, 0);
  int expert = tinfo.x;
  int start = tinfo.y;
  int m_count = tinfo.z;
  if (m_count <= 0) return;
  bool has_hi = m_count > 16;
  int col0 = ucl::GetGroupId<2>() * 64;
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col0 = local >> 2;
  int b_col1 = b_col0 + 32;
  int w_lane = local & 3;
  int c_clamped0 = min(col0 + b_col0, {last_col});
  bool c_valid0 = (col0 + b_col0) < {n};
  int c_clamped1 = min(col0 + b_col1, {last_col});
  bool c_valid1 = (col0 + b_col1) < {n};
  device const uchar* w_gate =
      reinterpret_cast<device const uchar*>(args.weights.GetHandle()) + expert * {bytes};
  device const uchar* w_up =
      reinterpret_cast<device const uchar*>(args.up_weights.GetHandle()) + expert * {bytes};
  int slice0 = col0 >> 2;
  int kb = w_lane * 8;
  int ak = a_vec * 8;
  if (local < 32) {{
    if (local < m_count) {{
      int4 entry = args.sorted.Read(start + local, 0, 0);
      tg_row[local] = entry.x;
      tg_tok[local] = entry.y;
    }} else {{
      tg_row[local] = 0;
      tg_tok[local] = 0;
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  int r_tok = tg_tok[a_row];
  bool r_valid = a_row < m_count;
  auto tA0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 16));
  auto tA1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(As + 16 * 32, dextents<int32_t, 2>(32, 16));
  auto tBg = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bg, dextents<int32_t, 2>(32, 64));
  auto tBu = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bu, dextents<int32_t, 2>(32, 64));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto cg0 = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tBg), float>();
  auto cu0 = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tBu), float>();
  auto cg1 = mm.get_destination_cooperative_tensor<decltype(tA1), decltype(tBg), float>();
  auto cu1 = mm.get_destination_cooperative_tensor<decltype(tA1), decltype(tBu), float>();
  for (int i = 0; i < cg0.get_capacity(); ++i) {{
    if (cg0.is_valid_element(i)) {{ cg0[i] = 0.0f; cu0[i] = 0.0f; cg1[i] = 0.0f; cu1[i] = 0.0f; }}
  }}
  int ao = a_row * 32 + ak;
  int bo0 = b_col0 * 32 + kb;
  int bo1 = b_col1 * 32 + kb;
  for (int block = 0; block < {blocks}; ++block) {{
    device const uchar* pg0 = w_gate + (c_clamped0 * {blocks} + block) * 144;
    device const uchar* pu0 = w_up + (c_clamped0 * {blocks} + block) * 144;
    device const uchar* pg1 = w_gate + (c_clamped1 * {blocks} + block) * 144;
    device const uchar* pu1 = w_up + (c_clamped1 * {blocks} + block) * 144;
    uint4 hg0 = uint4(*reinterpret_cast<device const packed_uint4*>(pg0));
    uint4 hu0 = uint4(*reinterpret_cast<device const packed_uint4*>(pu0));
    uint4 hg1 = uint4(*reinterpret_cast<device const packed_uint4*>(pg1));
    uint4 hu1 = uint4(*reinterpret_cast<device const packed_uint4*>(pu1));
    half2 dmg0 = as_type<half2>(hg0.x);
    float dg0 = c_valid0 ? float(dmg0.x) : 0.0f, dgm0 = c_valid0 ? -float(dmg0.y) : 0.0f;
    half2 dmu0 = as_type<half2>(hu0.x);
    float du0 = c_valid0 ? float(dmu0.x) : 0.0f, dum0 = c_valid0 ? -float(dmu0.y) : 0.0f;
    half2 dmg1 = as_type<half2>(hg1.x);
    float dg1 = c_valid1 ? float(dmg1.x) : 0.0f, dgm1 = c_valid1 ? -float(dmg1.y) : 0.0f;
    half2 dmu1 = as_type<half2>(hu1.x);
    float du1 = c_valid1 ? float(dmu1.x) : 0.0f, dum1 = c_valid1 ? -float(dmu1.y) : 0.0f;
    for (int pair = 0; pair < 4; ++pair) {{
      uint shift = uint((pair & 1) * 2) * 8u;
      int hi_pair = pair >= 2 ? 1 : 0;
      uint gsl0a = (hg0.y >> shift) & 255u, gsl1a = (hg0.y >> (shift + 8u)) & 255u;
      uint gml0a = (hg0.z >> shift) & 255u, gml1a = (hg0.z >> (shift + 8u)) & 255u;
      uint gsc0a = gsl0a & 63u, gsc1a = gsl1a & 63u, gm0a = gml0a & 63u, gm1a = gml1a & 63u;
      if (hi_pair != 0) {{
        uint h0 = (hg0.w >> shift) & 255u, h1 = (hg0.w >> (shift + 8u)) & 255u;
        gsc0a = (h0 & 15u) | ((gsl0a >> 6u) << 4u); gm0a = (h0 >> 4u) | ((gml0a >> 6u) << 4u);
        gsc1a = (h1 & 15u) | ((gsl1a >> 6u) << 4u); gm1a = (h1 >> 4u) | ((gml1a >> 6u) << 4u);
      }}
      uint usl0a = (hu0.y >> shift) & 255u, usl1a = (hu0.y >> (shift + 8u)) & 255u;
      uint uml0a = (hu0.z >> shift) & 255u, uml1a = (hu0.z >> (shift + 8u)) & 255u;
      uint usc0a = usl0a & 63u, usc1a = usl1a & 63u, um0a = uml0a & 63u, um1a = uml1a & 63u;
      if (hi_pair != 0) {{
        uint h0 = (hu0.w >> shift) & 255u, h1 = (hu0.w >> (shift + 8u)) & 255u;
        usc0a = (h0 & 15u) | ((usl0a >> 6u) << 4u); um0a = (h0 >> 4u) | ((uml0a >> 6u) << 4u);
        usc1a = (h1 & 15u) | ((usl1a >> 6u) << 4u); um1a = (h1 >> 4u) | ((uml1a >> 6u) << 4u);
      }}
      uint gsl0b = (hg1.y >> shift) & 255u, gsl1b = (hg1.y >> (shift + 8u)) & 255u;
      uint gml0b = (hg1.z >> shift) & 255u, gml1b = (hg1.z >> (shift + 8u)) & 255u;
      uint gsc0b = gsl0b & 63u, gsc1b = gsl1b & 63u, gm0b = gml0b & 63u, gm1b = gml1b & 63u;
      if (hi_pair != 0) {{
        uint h0 = (hg1.w >> shift) & 255u, h1 = (hg1.w >> (shift + 8u)) & 255u;
        gsc0b = (h0 & 15u) | ((gsl0b >> 6u) << 4u); gm0b = (h0 >> 4u) | ((gml0b >> 6u) << 4u);
        gsc1b = (h1 & 15u) | ((gsl1b >> 6u) << 4u); gm1b = (h1 >> 4u) | ((gml1b >> 6u) << 4u);
      }}
      uint usl0b = (hu1.y >> shift) & 255u, usl1b = (hu1.y >> (shift + 8u)) & 255u;
      uint uml0b = (hu1.z >> shift) & 255u, uml1b = (hu1.z >> (shift + 8u)) & 255u;
      uint usc0b = usl0b & 63u, usc1b = usl1b & 63u, um0b = uml0b & 63u, um1b = uml1b & 63u;
      if (hi_pair != 0) {{
        uint h0 = (hu1.w >> shift) & 255u, h1 = (hu1.w >> (shift + 8u)) & 255u;
        usc0b = (h0 & 15u) | ((usl0b >> 6u) << 4u); um0b = (h0 >> 4u) | ((uml0b >> 6u) << 4u);
        usc1b = (h1 & 15u) | ((usl1b >> 6u) << 4u); um1b = (h1 >> 4u) | ((uml1b >> 6u) << 4u);
      }}
      device const uint* qgp0 = reinterpret_cast<device const uint*>(pg0 + 16 + pair * 32);
      uint qg0a = qgp0[w_lane * 2], qg1a = qgp0[w_lane * 2 + 1];
      device const uint* qup0 = reinterpret_cast<device const uint*>(pu0 + 16 + pair * 32);
      uint qu0a = qup0[w_lane * 2], qu1a = qup0[w_lane * 2 + 1];
      device const uint* qgp1 = reinterpret_cast<device const uint*>(pg1 + 16 + pair * 32);
      uint qg0b = qgp1[w_lane * 2], qg1b = qgp1[w_lane * 2 + 1];
      device const uint* qup1 = reinterpret_cast<device const uint*>(pu1 + 16 + pair * 32);
      uint qu0b = qup1[w_lane * 2], qu1b = qup1[w_lane * 2 + 1];
      int k_base_slice = block * 64 + pair * 16;
      // Sub-block lo: coalesced row-major half4 stores into As, Bg, Bu!
      *reinterpret_cast<threadgroup half4*>(As + ao) = half4(r_valid ? args.x.Read(r_tok, 0, k_base_slice + a_vec * 2) : float4(0.0f));
      *reinterpret_cast<threadgroup half4*>(As + ao + 4) = half4(r_valid ? args.x.Read(r_tok, 0, k_base_slice + a_vec * 2 + 1) : float4(0.0f));
      float s = dg0 * float(gsc0a), mn = dgm0 * float(gm0a);
      *reinterpret_cast<threadgroup half4*>(Bg + bo0) = half4(fma(float4(as_type<uchar4>(qg0a) & uchar4(15)), s, mn));
      *reinterpret_cast<threadgroup half4*>(Bg + bo0 + 4) = half4(fma(float4(as_type<uchar4>(qg1a) & uchar4(15)), s, mn));
      s = du0 * float(usc0a); mn = dum0 * float(um0a);
      *reinterpret_cast<threadgroup half4*>(Bu + bo0) = half4(fma(float4(as_type<uchar4>(qu0a) & uchar4(15)), s, mn));
      *reinterpret_cast<threadgroup half4*>(Bu + bo0 + 4) = half4(fma(float4(as_type<uchar4>(qu1a) & uchar4(15)), s, mn));
      s = dg1 * float(gsc0b); mn = dgm1 * float(gm0b);
      *reinterpret_cast<threadgroup half4*>(Bg + bo1) = half4(fma(float4(as_type<uchar4>(qg0b) & uchar4(15)), s, mn));
      *reinterpret_cast<threadgroup half4*>(Bg + bo1 + 4) = half4(fma(float4(as_type<uchar4>(qg1b) & uchar4(15)), s, mn));
      s = du1 * float(usc0b); mn = dum1 * float(um0b);
      *reinterpret_cast<threadgroup half4*>(Bu + bo1) = half4(fma(float4(as_type<uchar4>(qu0b) & uchar4(15)), s, mn));
      *reinterpret_cast<threadgroup half4*>(Bu + bo1 + 4) = half4(fma(float4(as_type<uchar4>(qu1b) & uchar4(15)), s, mn));
      ucl::SyncThreads<WorkGroup, Local>();
      mm.run(tA0, tBg, cg0);
      mm.run(tA0, tBu, cu0);
      if (has_hi) {{
        mm.run(tA1, tBg, cg1);
        mm.run(tA1, tBu, cu1);
      }}
      ucl::SyncThreads<WorkGroup, Local>();
      // Sub-block hi
      *reinterpret_cast<threadgroup half4*>(As + ao) = half4(r_valid ? args.x.Read(r_tok, 0, k_base_slice + 8 + a_vec * 2) : float4(0.0f));
      *reinterpret_cast<threadgroup half4*>(As + ao + 4) = half4(r_valid ? args.x.Read(r_tok, 0, k_base_slice + 8 + a_vec * 2 + 1) : float4(0.0f));
      s = dg0 * float(gsc1a); mn = dgm0 * float(gm1a);
      *reinterpret_cast<threadgroup half4*>(Bg + bo0) = half4(fma(float4(as_type<uchar4>(qg0a >> 4u) & uchar4(15)), s, mn));
      *reinterpret_cast<threadgroup half4*>(Bg + bo0 + 4) = half4(fma(float4(as_type<uchar4>(qg1a >> 4u) & uchar4(15)), s, mn));
      s = du0 * float(usc1a); mn = dum0 * float(um1a);
      *reinterpret_cast<threadgroup half4*>(Bu + bo0) = half4(fma(float4(as_type<uchar4>(qu0a >> 4u) & uchar4(15)), s, mn));
      *reinterpret_cast<threadgroup half4*>(Bu + bo0 + 4) = half4(fma(float4(as_type<uchar4>(qu1a >> 4u) & uchar4(15)), s, mn));
      s = dg1 * float(gsc1b); mn = dgm1 * float(gm1b);
      *reinterpret_cast<threadgroup half4*>(Bg + bo1) = half4(fma(float4(as_type<uchar4>(qg0b >> 4u) & uchar4(15)), s, mn));
      *reinterpret_cast<threadgroup half4*>(Bg + bo1 + 4) = half4(fma(float4(as_type<uchar4>(qg1b >> 4u) & uchar4(15)), s, mn));
      s = du1 * float(usc1b); mn = dum1 * float(um1b);
      *reinterpret_cast<threadgroup half4*>(Bu + bo1) = half4(fma(float4(as_type<uchar4>(qu0b >> 4u) & uchar4(15)), s, mn));
      *reinterpret_cast<threadgroup half4*>(Bu + bo1 + 4) = half4(fma(float4(as_type<uchar4>(qu1b >> 4u) & uchar4(15)), s, mn));
      ucl::SyncThreads<WorkGroup, Local>();
      mm.run(tA0, tBg, cg0);
      mm.run(tA0, tBu, cu0);
      if (has_hi) {{
        mm.run(tA1, tBg, cg1);
        mm.run(tA1, tBu, cu1);
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}
  threadgroup float* Og = slab;
  threadgroup float* Ou = slab + 16 * 64;
  auto tOg = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Og, dextents<int32_t, 2>(64, 16));
  auto tOu = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Ou, dextents<int32_t, 2>(64, 16));
  cg0.store(tOg);
  cu0.store(tOu);
  ucl::SyncThreads<WorkGroup, Local>();
  int erow = local >> 3;
  int evec = local & 7;
  if (erow < min(m_count, 16)) {{
    int out_row = tg_row[erow];
    for (int p = 0; p < 2; ++p) {{
      int s = slice0 + evec * 2 + p;
      if (s < args.output.Slices()) {{
        int c_off = (evec * 2 + p) * 4;
        float4 result;
        for (int lane = 0; lane < 4; ++lane) {{
          float gate = Og[erow * 64 + c_off + lane];
          float up = Ou[erow * 64 + c_off + lane];
          {SWIGLU_LANE}
          if (col0 + c_off + lane >= {n}) result[lane] = 0.0f;
        }}
        args.output.Write(result, out_row, 0, s);
      }}
    }}
  }}
  if (has_hi) {{
    ucl::SyncThreads<WorkGroup, Local>();
    cg1.store(tOg);
    cu1.store(tOu);
    ucl::SyncThreads<WorkGroup, Local>();
    if (16 + erow < m_count) {{
      int out_row = tg_row[16 + erow];
      for (int p = 0; p < 2; ++p) {{
        int s = slice0 + evec * 2 + p;
        if (s < args.output.Slices()) {{
          int c_off = (evec * 2 + p) * 4;
          float4 result;
          for (int lane = 0; lane < 4; ++lane) {{
            float gate = Og[erow * 64 + c_off + lane];
            float up = Ou[erow * 64 + c_off + lane];
            {SWIGLU_LANE}
            if (col0 + c_off + lane >= {n}) result[lane] = 0.0f;
          }}
          args.output.Write(result, out_row, 0, s);
        }}
      }}
    }}
  }}
}}
"#
    )
}

pub(super) fn q4k_down_grouped_m4_32x64(bytes: usize, n: usize, k: usize) -> String {
    let blocks = k / 256;
    let last_col = n - 1;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup int tg_row[32];
  // 8.0 KB shared slab: As[32*32] (2 KB) + Bs[64*32] (4 KB) in half;
  // reused at epilogue for all [32*64] float outputs (8 KB) in one pass!
  threadgroup float slab[2048];
  threadgroup half* As = reinterpret_cast<threadgroup half*>(slab);
  threadgroup half* Bs = As + 32 * 32;
  int local = ucl::GetLocalId<0>();
  int4 tinfo = args.tiles.Read(ucl::GetGroupId<1>(), 0, 0);
  int expert = tinfo.x;
  int start = tinfo.y;
  int m_count = tinfo.z;
  if (m_count <= 0) return;
  bool has_hi = m_count > 16;
  int col0 = ucl::GetGroupId<2>() * 64;
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col0 = local >> 2;
  int b_col1 = b_col0 + 32;
  int w_lane = local & 3;
  int c_clamped0 = min(col0 + b_col0, {last_col});
  bool c_valid0 = (col0 + b_col0) < {n};
  int c_clamped1 = min(col0 + b_col1, {last_col});
  bool c_valid1 = (col0 + b_col1) < {n};
  device const uchar* w_down =
      reinterpret_cast<device const uchar*>(args.weights.GetHandle()) + expert * {bytes};
  int slice0 = col0 >> 2;
  int kb = w_lane * 8;
  int ak = a_vec * 8;
  if (local < 32) {{
    if (local < m_count) {{
      tg_row[local] = args.sorted.Read(start + local, 0, 0).x;
    }} else {{
      tg_row[local] = 0;
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  int r_in = tg_row[a_row];
  bool r_valid = a_row < m_count;
  auto tA0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 16));
  auto tA1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(As + 16 * 32, dextents<int32_t, 2>(32, 16));
  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 64));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
  auto c1 = mm.get_destination_cooperative_tensor<decltype(tA1), decltype(tB), float>();
  for (int i = 0; i < c0.get_capacity(); ++i) {{
    if (c0.is_valid_element(i)) {{ c0[i] = 0.0f; c1[i] = 0.0f; }}
  }}
  int ao = a_row * 32 + ak;
  int bo0 = b_col0 * 32 + kb;
  int bo1 = b_col1 * 32 + kb;
  for (int block = 0; block < {blocks}; ++block) {{
    device const uchar* pd0 = w_down + (c_clamped0 * {blocks} + block) * 144;
    device const uchar* pd1 = w_down + (c_clamped1 * {blocks} + block) * 144;
    uint4 hd0 = uint4(*reinterpret_cast<device const packed_uint4*>(pd0));
    uint4 hd1 = uint4(*reinterpret_cast<device const packed_uint4*>(pd1));
    half2 dm0 = as_type<half2>(hd0.x);
    float d0 = c_valid0 ? float(dm0.x) : 0.0f, dmin0 = c_valid0 ? -float(dm0.y) : 0.0f;
    half2 dm1 = as_type<half2>(hd1.x);
    float d1 = c_valid1 ? float(dm1.x) : 0.0f, dmin1 = c_valid1 ? -float(dm1.y) : 0.0f;
    for (int pair = 0; pair < 4; ++pair) {{
      uint shift = uint((pair & 1) * 2) * 8u;
      int hi_pair = pair >= 2 ? 1 : 0;
      uint sl0a = (hd0.y >> shift) & 255u, sl1a = (hd0.y >> (shift + 8u)) & 255u;
      uint ml0a = (hd0.z >> shift) & 255u, ml1a = (hd0.z >> (shift + 8u)) & 255u;
      uint sc0a = sl0a & 63u, sc1a = sl1a & 63u, m0a = ml0a & 63u, m1a = ml1a & 63u;
      if (hi_pair != 0) {{
        uint h0 = (hd0.w >> shift) & 255u, h1 = (hd0.w >> (shift + 8u)) & 255u;
        sc0a = (h0 & 15u) | ((sl0a >> 6u) << 4u); m0a = (h0 >> 4u) | ((ml0a >> 6u) << 4u);
        sc1a = (h1 & 15u) | ((sl1a >> 6u) << 4u); m1a = (h1 >> 4u) | ((ml1a >> 6u) << 4u);
      }}
      uint sl0b = (hd1.y >> shift) & 255u, sl1b = (hd1.y >> (shift + 8u)) & 255u;
      uint ml0b = (hd1.z >> shift) & 255u, ml1b = (hd1.z >> (shift + 8u)) & 255u;
      uint sc0b = sl0b & 63u, sc1b = sl1b & 63u, m0b = ml0b & 63u, m1b = ml1b & 63u;
      if (hi_pair != 0) {{
        uint h0 = (hd1.w >> shift) & 255u, h1 = (hd1.w >> (shift + 8u)) & 255u;
        sc0b = (h0 & 15u) | ((sl0b >> 6u) << 4u); m0b = (h0 >> 4u) | ((ml0b >> 6u) << 4u);
        sc1b = (h1 & 15u) | ((sl1b >> 6u) << 4u); m1b = (h1 >> 4u) | ((ml1b >> 6u) << 4u);
      }}
      device const uint* qp0 = reinterpret_cast<device const uint*>(pd0 + 16 + pair * 32);
      uint q0a = qp0[w_lane * 2], q1a = qp0[w_lane * 2 + 1];
      device const uint* qp1 = reinterpret_cast<device const uint*>(pd1 + 16 + pair * 32);
      uint q0b = qp1[w_lane * 2], q1b = qp1[w_lane * 2 + 1];
      int k_base_slice = block * 64 + pair * 16;
      // Sub-block lo
      *reinterpret_cast<threadgroup half4*>(As + ao) = half4(r_valid ? args.x.Read(r_in, 0, k_base_slice + a_vec * 2) : float4(0.0f));
      *reinterpret_cast<threadgroup half4*>(As + ao + 4) = half4(r_valid ? args.x.Read(r_in, 0, k_base_slice + a_vec * 2 + 1) : float4(0.0f));
      float s0a = d0 * float(sc0a), mn0a = dmin0 * float(m0a);
      *reinterpret_cast<threadgroup half4*>(Bs + bo0) = half4(fma(float4(as_type<uchar4>(q0a) & uchar4(15)), s0a, mn0a));
      *reinterpret_cast<threadgroup half4*>(Bs + bo0 + 4) = half4(fma(float4(as_type<uchar4>(q1a) & uchar4(15)), s0a, mn0a));
      float s0b = d1 * float(sc0b), mn0b = dmin1 * float(m0b);
      *reinterpret_cast<threadgroup half4*>(Bs + bo1) = half4(fma(float4(as_type<uchar4>(q0b) & uchar4(15)), s0b, mn0b));
      *reinterpret_cast<threadgroup half4*>(Bs + bo1 + 4) = half4(fma(float4(as_type<uchar4>(q1b) & uchar4(15)), s0b, mn0b));
      ucl::SyncThreads<WorkGroup, Local>();
      mm.run(tA0, tB, c0);
      if (has_hi) mm.run(tA1, tB, c1);
      ucl::SyncThreads<WorkGroup, Local>();
      // Sub-block hi
      *reinterpret_cast<threadgroup half4*>(As + ao) = half4(r_valid ? args.x.Read(r_in, 0, k_base_slice + 8 + a_vec * 2) : float4(0.0f));
      *reinterpret_cast<threadgroup half4*>(As + ao + 4) = half4(r_valid ? args.x.Read(r_in, 0, k_base_slice + 8 + a_vec * 2 + 1) : float4(0.0f));
      float s1a = d0 * float(sc1a), mn1a = dmin0 * float(m1a);
      *reinterpret_cast<threadgroup half4*>(Bs + bo0) = half4(fma(float4(as_type<uchar4>(q0a >> 4u) & uchar4(15)), s1a, mn1a));
      *reinterpret_cast<threadgroup half4*>(Bs + bo0 + 4) = half4(fma(float4(as_type<uchar4>(q1a >> 4u) & uchar4(15)), s1a, mn1a));
      float s1b = d1 * float(sc1b), mn1b = dmin1 * float(m1b);
      *reinterpret_cast<threadgroup half4*>(Bs + bo1) = half4(fma(float4(as_type<uchar4>(q0b >> 4u) & uchar4(15)), s1b, mn1b));
      *reinterpret_cast<threadgroup half4*>(Bs + bo1 + 4) = half4(fma(float4(as_type<uchar4>(q1b >> 4u) & uchar4(15)), s1b, mn1b));
      ucl::SyncThreads<WorkGroup, Local>();
      mm.run(tA0, tB, c0);
      if (has_hi) mm.run(tA1, tB, c1);
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}
  auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab, dextents<int32_t, 2>(64, 16));
  c0.store(tC0);
  if (has_hi) {{
    auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab + 16 * 64, dextents<int32_t, 2>(64, 16));
    c1.store(tC1);
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (r_valid) {{
    for (int p = 0; p < 4; ++p) {{
      int s = slice0 + a_vec * 4 + p;
      if (s < args.output.Slices()) {{
        int off = a_row * 64 + (a_vec * 4 + p) * 4;
        float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);
        args.output.Write(out_v, r_in, 0, s);
      }}
    }}
  }}
}}
"#
    )
}

pub(super) fn weighted_mixture_reduce(selections: usize) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int token_id = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (token_id >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 total = ucl::Init<float4>(0.0f);
  for (int pack = 0; pack < {selections}; pack += 4) {{
    float4 coef = args.coefficients.Read(token_id, 0, pack / 4);
    int valid_count = min({selections} - pack, 4);
    for (int slot = 0; slot < valid_count; ++slot) {{
      total = fma(args.x.Read(token_id * {selections} + pack + slot, 0, slice), float4(coef[slot]), total);
    }}
  }}
  args.output.Write(total, token_id, 0, slice);
}}
"#
    )
}

pub(super) fn fast_q4k_swiglu(
    bytes: usize,
    n: usize,
    k: usize,
    route_row: RouteRow,
    sg_per_wg: usize,
    fused_router: Option<(usize, usize, f32)>,
) -> String {
    let blocks = k / 256;
    let total_pairs = blocks * 4;
    let last_col = n - 1;
    let token = route_row.expression();
    let expert_prelude = if let Some((channels, top_k, floor)) = fused_router {
        let groups = channels / 128;
        let parts = groups * 4;
        let floor_bits = floor.to_bits();
        let float_order = crate::top_k::FLOAT_ORDER_SNIPPET;
        format!(
            r#"
  threadgroup int tg_expert;
  if (row >= args.output.Width()) return;
  if (sg == 0) {{
    int lane = tid;
    float4 probs[{groups}];
    float largest = -INFINITY;
    for (int j = 0; j < {groups}; ++j) {{
      float4 x = args.router_scores.Read(0, 0, lane + 32 * j);
      probs[j] = x;
      largest = max(largest, max(max(x.x, x.y), max(x.z, x.w)));
    }}
    largest = simd_max(largest);
    float sum = 0.0f;
    for (int j = 0; j < {groups}; ++j) {{
      probs[j] = exp(probs[j] - largest);
      sum += dot(probs[j], ucl::Init<float4>(1.0f));
    }}
    float inv = 1.0f / ucl::SubGroupReduceAdd(sum);
    for (int j = 0; j < {groups}; ++j) probs[j] *= inv;
    float chosen[{top_k}];
    int indices[{top_k}];
    int previous = -1;
    uint previous_key = 0u;
    for (int rank = 0; rank < {top_k}; ++rank) {{
      uint best = 0u;
      int id = {channels};
      for (int part = 0; part < {parts}; ++part) {{
        int index = (part / 4 * 32 + lane) * 4 + part % 4;
        float prob = probs[part / 4][part % 4];
        uint order_bits = ucl::Reinterpret<float, uint>(prob);
        uint key;
        {float_order}
        if ((previous < 0 || key < previous_key || (key == previous_key && index > previous))
            && (key > best || (key == best && index < id))) {{
          best = key;
          id = index;
        }}
      }}
      uint group_best = simd_max(best);
      int winner = simd_min(best == group_best ? id : {channels});
      previous = winner;
      previous_key = group_best;
      uint bits = (group_best & 0x80000000u) != 0u ? group_best ^ 0x80000000u : ~group_best;
      chosen[rank] = ucl::Reinterpret<uint, float>(bits);
      indices[rank] = winner;
    }}
    if (lane == 0) {{
      tg_expert = indices[row];
      if (row == 0 && ucl::GetGroupId<2>() == 0) {{
        float total = 0.0f;
        for (int j = 0; j < {top_k}; j += 4) {{
          float4 wrow = ucl::Init<float4>(chosen[j], chosen[j + 1], chosen[j + 2], chosen[j + 3]);
          total += dot(wrow, ucl::Init<float4>(1.0f));
        }}
        float denom = max(total, ucl::Reinterpret<uint, float>({floor_bits}u));
        for (int j = 0; j < {top_k}; j += 4) {{
          float4 wrow = ucl::Init<float4>(chosen[j], chosen[j + 1], chosen[j + 2], chosen[j + 3]);
          float4 weights = wrow / denom;
          int4 low = ucl::Init<int4>(indices[j], 0, indices[j + 1], 0);
          int4 high = ucl::Init<int4>(indices[j + 2], 0, indices[j + 3], 0);
          args.router_weights.Write(weights, 0, 0, j / 4);
          args.router_indices.Write(low, 0, 0, j / 2);
          args.router_indices.Write(high, 0, 0, j / 2 + 1);
        }}
      }}
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (slice >= args.output.Slices()) return;
  int expert = tg_expert;
"#
        )
    } else {
        r#"
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int4 route = args.routes.Read(0, 0, row / 2);
  int slot = 2 * (row % 2);
  int expert = route[slot];
"#
        .to_owned()
    };
    // Loop-order-flipped Q4_K SwiGLU matching `metal_q8_4col`: each word loads
    // `xl`/`xh` once (only 2 float4 registers) and reuses them across all 4
    // columns x 2 banks (8x reuse, zero barriers, zero threadgroup memory).
    // Scales/mins are decoded after the 8-word dot loop to minimize live regs.
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  int tid = local & 31;
  int sg = local >> 5;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;{expert_prelude}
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
    int q_off = 16 + pair * 32;
    device const uchar* pg0 = w_gate + (c0 * {blocks} + block) * 144;
    device const uchar* pg1 = w_gate + (c1 * {blocks} + block) * 144;
    device const uchar* pg2 = w_gate + (c2 * {blocks} + block) * 144;
    device const uchar* pg3 = w_gate + (c3 * {blocks} + block) * 144;
    device const uchar* pu0 = w_up + (c0 * {blocks} + block) * 144;
    device const uchar* pu1 = w_up + (c1 * {blocks} + block) * 144;
    device const uchar* pu2 = w_up + (c2 * {blocks} + block) * 144;
    device const uchar* pu3 = w_up + (c3 * {blocks} + block) * 144;
    device const uint* qg0 = reinterpret_cast<device const uint*>(pg0 + q_off);
    device const uint* qg1 = reinterpret_cast<device const uint*>(pg1 + q_off);
    device const uint* qg2 = reinterpret_cast<device const uint*>(pg2 + q_off);
    device const uint* qg3 = reinterpret_cast<device const uint*>(pg3 + q_off);
    device const uint* qu0 = reinterpret_cast<device const uint*>(pu0 + q_off);
    device const uint* qu1 = reinterpret_cast<device const uint*>(pu1 + q_off);
    device const uint* qu2 = reinterpret_cast<device const uint*>(pu2 + q_off);
    device const uint* qu3 = reinterpret_cast<device const uint*>(pu3 + q_off);
    float4 sl = float4(0.0f);
    float4 sh = float4(0.0f);
    float dlg0 = 0.0f, dlg1 = 0.0f, dlg2 = 0.0f, dlg3 = 0.0f;
    float dhg0 = 0.0f, dhg1 = 0.0f, dhg2 = 0.0f, dhg3 = 0.0f;
    float dlu0 = 0.0f, dlu1 = 0.0f, dlu2 = 0.0f, dlu3 = 0.0f;
    float dhu0 = 0.0f, dhu1 = 0.0f, dhu2 = 0.0f, dhu3 = 0.0f;
    for (int w = 0; w < 8; ++w) {{
      float4 xl = args.x.Read(token, 0, x_base + w);
      float4 xh = args.x.Read(token, 0, x_base + 8 + w);
      sl += xl;
      sh += xh;
      uint q;
      q = qg0[w]; dlg0 += dot(xl, float4(as_type<uchar4>(q) & uchar4(15))); dhg0 += dot(xh, float4(as_type<uchar4>(q >> 4u) & uchar4(15)));
      q = qg1[w]; dlg1 += dot(xl, float4(as_type<uchar4>(q) & uchar4(15))); dhg1 += dot(xh, float4(as_type<uchar4>(q >> 4u) & uchar4(15)));
      q = qg2[w]; dlg2 += dot(xl, float4(as_type<uchar4>(q) & uchar4(15))); dhg2 += dot(xh, float4(as_type<uchar4>(q >> 4u) & uchar4(15)));
      q = qg3[w]; dlg3 += dot(xl, float4(as_type<uchar4>(q) & uchar4(15))); dhg3 += dot(xh, float4(as_type<uchar4>(q >> 4u) & uchar4(15)));
      q = qu0[w]; dlu0 += dot(xl, float4(as_type<uchar4>(q) & uchar4(15))); dhu0 += dot(xh, float4(as_type<uchar4>(q >> 4u) & uchar4(15)));
      q = qu1[w]; dlu1 += dot(xl, float4(as_type<uchar4>(q) & uchar4(15))); dhu1 += dot(xh, float4(as_type<uchar4>(q >> 4u) & uchar4(15)));
      q = qu2[w]; dlu2 += dot(xl, float4(as_type<uchar4>(q) & uchar4(15))); dhu2 += dot(xh, float4(as_type<uchar4>(q >> 4u) & uchar4(15)));
      q = qu3[w]; dlu3 += dot(xl, float4(as_type<uchar4>(q) & uchar4(15))); dhu3 += dot(xh, float4(as_type<uchar4>(q >> 4u) & uchar4(15)));
    }}
    float sum_lo = (sl.x + sl.y) + (sl.z + sl.w);
    float sum_hi = (sh.x + sh.y) + (sh.z + sh.w);
    uint shift = uint(s_off) * 8u;
    device const uchar* ptrs[8] = {{pg0, pg1, pg2, pg3, pu0, pu1, pu2, pu3}};
    float dls[8] = {{dlg0, dlg1, dlg2, dlg3, dlu0, dlu1, dlu2, dlu3}};
    float dhs[8] = {{dhg0, dhg1, dhg2, dhg3, dhu0, dhu1, dhu2, dhu3}};
    float res[8];
    for (int k = 0; k < 8; ++k) {{
      uint4 hdr = uint4(*reinterpret_cast<device const packed_uint4*>(ptrs[k]));
      half2 dm = as_type<half2>(hdr.x);
      float d = float(dm.x);
      float dmin = float(dm.y);
      uint sl0 = (hdr.y >> shift) & 255u;
      uint sl1 = (hdr.y >> (shift + 8u)) & 255u;
      uint ml0 = (hdr.z >> shift) & 255u;
      uint ml1 = (hdr.z >> (shift + 8u)) & 255u;
      uint sc0 = sl0 & 63u;
      uint sc1 = sl1 & 63u;
      uint m0 = ml0 & 63u;
      uint m1 = ml1 & 63u;
      if (hi_pair != 0) {{
        uint h0 = (hdr.w >> shift) & 255u;
        uint h1 = (hdr.w >> (shift + 8u)) & 255u;
        sc0 = (h0 & 15u) | ((sl0 >> 6u) << 4u);
        m0 = (h0 >> 4u) | ((ml0 >> 6u) << 4u);
        sc1 = (h1 & 15u) | ((sl1 >> 6u) << 4u);
        m1 = (h1 >> 4u) | ((ml1 >> 6u) << 4u);
      }}
      res[k] = fma(d * float(sc0), dls[k], -dmin * float(m0) * sum_lo)
             + fma(d * float(sc1), dhs[k], -dmin * float(m1) * sum_hi);
    }}
    g0 += res[0]; g1 += res[1]; g2 += res[2]; g3 += res[3];
    u0 += res[4]; u1 += res[5]; u2 += res[6]; u3 += res[7];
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

pub(super) fn fast_q4k_down_mixture(
    n: usize,
    k: usize,
    bytes: usize,
    selections: usize,
    shared_q8_blocks: Option<usize>,
) -> String {
    let blocks = k / 256;
    let total_pairs = blocks * 4;
    let last_col = n - 1;
    let groups = selections.div_ceil(4).max(1);
    let expert_threads = groups * 32;
    let (shared_decl, shared_branch, shared_close, shared_add) = match shared_q8_blocks {
        Some(sh_blocks) => (
            "threadgroup float4 shared_output;",
            format!(
                r#"
  if (local_id >= {expert_threads}) {{
    struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
    int sh_lane = local_id - {expert_threads};
    int b_lane = sh_lane >> 2;
    int w_lane = sh_lane & 3;
    device const Q8Block* bw =
        reinterpret_cast<device const Q8Block*>(args.shared_weights.GetHandle());
    device const Q8Block* bw0 = bw + c0 * {sh_blocks};
    device const Q8Block* bw1 = bw + c1 * {sh_blocks};
    device const Q8Block* bw2 = bw + c2 * {sh_blocks};
    device const Q8Block* bw3 = bw + c3 * {sh_blocks};
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = b_lane; b < {sh_blocks}; b += 8) {{
      int s_idx = b * 8 + w_lane * 2;
      float4 x0 = args.shared_x.Read(token_id, 0, s_idx);
      float4 x1 = args.shared_x.Read(token_id, 0, s_idx + 1);
      device const Q8Block& b0 = bw0[b];
      ushort4 u0 = ushort4(b0.values[w_lane]);
      s0 = fma(float(b0.scale), dot(x0, float4(as_type<char4>(u0.xy))) + dot(x1, float4(as_type<char4>(u0.zw))), s0);
      device const Q8Block& b1 = bw1[b];
      ushort4 u1 = ushort4(b1.values[w_lane]);
      s1 = fma(float(b1.scale), dot(x0, float4(as_type<char4>(u1.xy))) + dot(x1, float4(as_type<char4>(u1.zw))), s1);
      device const Q8Block& b2 = bw2[b];
      ushort4 u2 = ushort4(b2.values[w_lane]);
      s2 = fma(float(b2.scale), dot(x0, float4(as_type<char4>(u2.xy))) + dot(x1, float4(as_type<char4>(u2.zw))), s2);
      device const Q8Block& b3 = bw3[b];
      ushort4 u3 = ushort4(b3.values[w_lane]);
      s3 = fma(float(b3.scale), dot(x0, float4(as_type<char4>(u3.xy))) + dot(x1, float4(as_type<char4>(u3.zw))), s3);
    }}
    float4 sh_val = float4(
        ucl::SubGroupReduceAdd(s0),
        base_col + 1 < {n} ? ucl::SubGroupReduceAdd(s1) : 0.0f,
        base_col + 2 < {n} ? ucl::SubGroupReduceAdd(s2) : 0.0f,
        base_col + 3 < {n} ? ucl::SubGroupReduceAdd(s3) : 0.0f);
    if (sh_lane == 0) {{
      shared_output = sh_val * args.shared_gate.Read(token_id, 0, 0).x;
    }}
  }} else {{"#
            ),
            "}",
            "total += shared_output;",
        ),
        None => ("", String::new(), "", ""),
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 expert_output[{selections}];
  {shared_decl}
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
  {shared_branch}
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
      int q_off = 16 + pair * 32;
      device const uchar* p0 = w_exp + (c0 * {blocks} + block) * 144;
      device const uchar* p1 = w_exp + (c1 * {blocks} + block) * 144;
      device const uchar* p2 = w_exp + (c2 * {blocks} + block) * 144;
      device const uchar* p3 = w_exp + (c3 * {blocks} + block) * 144;
      device const uint* q0 = reinterpret_cast<device const uint*>(p0 + q_off);
      device const uint* q1 = reinterpret_cast<device const uint*>(p1 + q_off);
      device const uint* q2 = reinterpret_cast<device const uint*>(p2 + q_off);
      device const uint* q3 = reinterpret_cast<device const uint*>(p3 + q_off);
      float4 sl = float4(0.0f);
      float4 sh = float4(0.0f);
      float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;
      float dh0 = 0.0f, dh1 = 0.0f, dh2 = 0.0f, dh3 = 0.0f;
      for (int w = 0; w < 8; ++w) {{
        float4 xl = args.x.Read(token, 0, x_base + w);
        float4 xh = args.x.Read(token, 0, x_base + 8 + w);
        sl += xl;
        sh += xh;
        uint q;
        q = q0[w]; dl0 += dot(xl, float4(as_type<uchar4>(q) & uchar4(15))); dh0 += dot(xh, float4(as_type<uchar4>(q >> 4u) & uchar4(15)));
        q = q1[w]; dl1 += dot(xl, float4(as_type<uchar4>(q) & uchar4(15))); dh1 += dot(xh, float4(as_type<uchar4>(q >> 4u) & uchar4(15)));
        q = q2[w]; dl2 += dot(xl, float4(as_type<uchar4>(q) & uchar4(15))); dh2 += dot(xh, float4(as_type<uchar4>(q >> 4u) & uchar4(15)));
        q = q3[w]; dl3 += dot(xl, float4(as_type<uchar4>(q) & uchar4(15))); dh3 += dot(xh, float4(as_type<uchar4>(q >> 4u) & uchar4(15)));
      }}
      float sum_lo = (sl.x + sl.y) + (sl.z + sl.w);
      float sum_hi = (sh.x + sh.y) + (sh.z + sh.w);
      uint shift = uint(s_off) * 8u;
      device const uchar* ptrs[4] = {{p0, p1, p2, p3}};
      float dls[4] = {{dl0, dl1, dl2, dl3}};
      float dhs[4] = {{dh0, dh1, dh2, dh3}};
      float res[4];
      for (int ci = 0; ci < 4; ++ci) {{
        uint4 hdr = uint4(*reinterpret_cast<device const packed_uint4*>(ptrs[ci]));
        half2 dm = as_type<half2>(hdr.x);
        float d = float(dm.x);
        float dmin = float(dm.y);
        uint sl0 = (hdr.y >> shift) & 255u;
        uint sl1 = (hdr.y >> (shift + 8u)) & 255u;
        uint ml0 = (hdr.z >> shift) & 255u;
        uint ml1 = (hdr.z >> (shift + 8u)) & 255u;
        uint sc0 = sl0 & 63u;
        uint sc1 = sl1 & 63u;
        uint m0 = ml0 & 63u;
        uint m1 = ml1 & 63u;
        if (hi_pair != 0) {{
          uint h0 = (hdr.w >> shift) & 255u;
          uint h1 = (hdr.w >> (shift + 8u)) & 255u;
          sc0 = (h0 & 15u) | ((sl0 >> 6u) << 4u);
          m0 = (h0 >> 4u) | ((ml0 >> 6u) << 4u);
          sc1 = (h1 & 15u) | ((sl1 >> 6u) << 4u);
          m1 = (h1 >> 4u) | ((ml1 >> 6u) << 4u);
        }}
        res[ci] = fma(d * float(sc0), dls[ci], -dmin * float(m0) * sum_lo)
                + fma(d * float(sc1), dhs[ci], -dmin * float(m1) * sum_hi);
      }}
      a0 += res[0]; a1 += res[1]; a2 += res[2]; a3 += res[3];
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
  {shared_close}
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
    {shared_add}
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
