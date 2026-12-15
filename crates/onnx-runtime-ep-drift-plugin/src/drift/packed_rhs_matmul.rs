//! Keep row-major FP16 operands packed through narrow broadcast MatMul.

use std::sync::LazyLock;

use onnx_runtime_ep_api::Result;
use onnx_runtime_ir::pattern::{MatchSession, Pattern};
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, ValueId};
use onnx_runtime_optimizer::recognition::{capture_node, capture_value};

use super::builder::{Builder, Tensor, Value};
use super::rewrite::{closed_options, compile_pattern, no_artifacts_or_overload};

static PACKED_RHS_MATMUL: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(left, right, axes:slots[0:*]) => {
            widened = Cast(right)
            transposed = Transpose(widened)
            expanded = Unsqueeze(transposed, ...axes)
            out = MatMul(left, expanded)
            return out
        }",
    )
});

static MASKED_SCORES: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(scores, scale, mask, fill) => {
            divided = Div(scores, scale)
            out = Where(mask, divided, fill)
            return out
        }",
    )
});

pub(super) struct Match {
    pub(super) left: ValueId,
    pub(super) right: ValueId,
    pub(super) right_dtype: DataType,
    pub(super) views: [NodeId; 3],
    pub(super) relu: Option<(NodeId, ValueId)>,
}

impl Match {
    pub(super) fn recognize(
        graph: &Graph,
        session: &MatchSession<'_>,
        matmul: &Node,
    ) -> Option<Self> {
        if !plain(matmul, "MatMul") || !matmul.attributes.is_empty() {
            return None;
        }
        let matched = session
            .match_at(&PACKED_RHS_MATMUL, matmul.id, closed_options())
            .ok()??;
        if !no_artifacts_or_overload(graph, &matched) {
            return None;
        }
        let left = capture_value(&matched, "left").ok()?;
        let right = capture_value(&matched, "right").ok()?;
        let widened = capture_value(&matched, "widened").ok()?;
        let transposed = capture_value(&matched, "transposed").ok()?;
        let rhs = capture_value(&matched, "expanded").ok()?;
        let output = capture_value(&matched, "out").ok()?;
        let cast = graph.node(capture_node(&matched, "widened").ok()?);
        let transpose = graph.node(capture_node(&matched, "transposed").ok()?);
        let expand = graph.node(capture_node(&matched, "expanded").ok()?);

        let shape = |id| super::graph::logical_shape(graph, id).ok();
        let [1, queries, heads, depth] = *shape(left)?.as_slice() else {
            return None;
        };
        let [1, 1, rhs_depth, keys] = *shape(rhs)?.as_slice() else {
            return None;
        };
        let right_dtype = graph.value(right).dtype();
        let align = match right_dtype {
            DataType::Float16 => 8,
            DataType::Float8E4M3FN => 16,
            _ => return None,
        };
        if !(1..=16384).contains(&queries)
            || heads == 0
            || keys == 0
            || depth == 0
            || !depth.is_multiple_of(align)
            || rhs_depth != depth
            || shape(output)?.as_slice() != [1, queries, heads, keys]
            || shape(transposed)?.as_slice() != [1, depth, keys]
            || shape(right)?.as_slice() != [1, keys, depth]
            || shape(widened)?.as_slice() != [1, keys, depth]
            || [left, rhs, output]
                .into_iter()
                .any(|id| graph.value(id).dtype() != DataType::Float32)
            || transpose.attributes.len() != 1
            || transpose.attr("perm").and_then(|attr| attr.as_ints()) != Some(&[0, 2, 1])
            || crate::cast::cast_target(cast, graph.effective_opset(cast)?)
                != Some(DataType::Float32)
        {
            return None;
        }

        Some(Self {
            left,
            right,
            right_dtype,
            views: [cast.id, transpose.id, expand.id],
            relu: private_relu(graph, output),
        })
    }
}

fn plain(node: &Node, op: &str) -> bool {
    node.is_default_domain()
        && node.op_type == op
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
}

fn private_relu(graph: &Graph, input: ValueId) -> Option<(NodeId, ValueId)> {
    if graph.outputs().contains(&input) {
        return None;
    }
    let uses = graph.uses(input);
    let [(id, 0)] = uses.as_slice() else {
        return None;
    };
    let relu = graph.node(*id);
    let [Some(output)] = relu.outputs.as_slice() else {
        return None;
    };
    if !plain(relu, "Relu")
        || !relu.attributes.is_empty()
        || relu.inputs.as_slice() != [Some(input)]
        || graph.effective_opset(relu).is_none_or(|opset| opset < 6)
        || graph.value(*output).dtype() != DataType::Float32
        || super::graph::logical_shape(graph, *output).ok()?
            != super::graph::logical_shape(graph, input).ok()?
    {
        return None;
    }
    Some((*id, *output))
}

// Reduce a private score tensor across the head axis. One subgroup per head
// lets the workgroup publish the sum without allocating a per-head score row.
pub(super) fn private_head_sum(graph: &Graph, input: ValueId) -> Option<(NodeId, ValueId)> {
    if graph.outputs().contains(&input) {
        return None;
    }
    let [1, queries, heads, keys] = *super::graph::logical_shape(graph, input).ok()?.as_slice()
    else {
        return None;
    };
    if !(2..=8).contains(&heads) {
        return None;
    }
    let uses = graph.uses(input);
    let [(id, 0)] = uses.as_slice() else {
        return None;
    };
    let node = graph.node(*id);
    let ([Some(source), Some(_)], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return None;
    };
    if !plain(node, "ReduceSum")
        || source != &input
        || graph.effective_opset(node).is_none_or(|opset| opset < 13)
        || node.attributes.len() != 1
        || node.attr("keepdims").and_then(|value| value.as_int()) != Some(0)
        || !matches!(
            super::graph::constant_i64(graph, node, 1).ok()?.as_slice(),
            [2] | [-2]
        )
        || graph.value(*output).dtype() != DataType::Float32
        || super::graph::logical_shape(graph, *output).ok()?.as_slice() != [1, queries, keys]
    {
        return None;
    }
    Some((*id, *output))
}

pub(super) struct MaskedScores {
    pub(super) divide: NodeId,
    pub(super) select: NodeId,
    pub(super) mask: ValueId,
    pub(super) output: ValueId,
    pub(super) scale: f32,
}

fn sole_user(graph: &Graph, input: ValueId, slot: u32) -> Option<&Node> {
    if graph.outputs().contains(&input) {
        return None;
    }
    let uses = graph.uses(input);
    let [(id, actual_slot)] = uses.as_slice() else {
        return None;
    };
    (*actual_slot == slot).then(|| graph.node(*id))
}

fn immutable_f32(graph: &Graph, id: ValueId) -> Option<f32> {
    if !graph.is_constant_initializer(id) {
        return None;
    }
    let onnx_runtime_ir::WeightRef::Inline(value) = graph.initializers().get(&id)? else {
        return None;
    };
    if value.dtype != DataType::Float32 || !value.dims.is_empty() {
        return None;
    }
    Some(f32::from_le_bytes(value.data.as_ref().try_into().ok()?))
}

// An invalid candidate's score is private to this Select, so its dot
// products can be omitted entirely. Keep the original BOOL producer.
pub(super) fn masked_scores(
    graph: &Graph,
    session: &MatchSession<'_>,
    input: ValueId,
) -> Option<MaskedScores> {
    let div = sole_user(graph, input, 0)?;
    let [Some(divided)] = div.outputs.as_slice() else {
        return None;
    };
    let select = sole_user(graph, *divided, 1)?;
    let matched = session
        .match_at(&MASKED_SCORES, select.id, closed_options())
        .ok()??;
    if !no_artifacts_or_overload(graph, &matched)
        || capture_value(&matched, "scores").ok()? != input
        || !div.attributes.is_empty()
        || !select.attributes.is_empty()
        || graph.effective_opset(div)? < 7
        || graph.effective_opset(select)? < 9
    {
        return None;
    }
    let scale = immutable_f32(graph, capture_value(&matched, "scale").ok()?)?;
    let fill = immutable_f32(graph, capture_value(&matched, "fill").ok()?)?;
    let mask = capture_value(&matched, "mask").ok()?;
    let output = capture_value(&matched, "out").ok()?;
    if !(scale.is_finite() && scale > 0.)
        || fill != f32::NEG_INFINITY
        || graph.value(mask).dtype() != DataType::Bool
        || [*divided, output]
            .into_iter()
            .any(|id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    let shape = super::graph::logical_shape(graph, input).ok()?;
    if [mask, *divided, output]
        .into_iter()
        .any(|id| super::graph::logical_shape(graph, id).ok().as_ref() != Some(&shape))
    {
        return None;
    }
    Some(MaskedScores {
        divide: div.id,
        select: select.id,
        mask,
        output,
        scale,
    })
}

pub(super) fn emit(
    builder: &mut Builder,
    left: &Value,
    right: &Value,
    right_dtype: DataType,
    output: Tensor,
    relu: bool,
    sum_heads: bool,
    mask: Option<(&Value, f32)>,
) -> Result<Value> {
    let [1, queries, heads, depth] = left.shape() else {
        return Err(super::invalid("packed broadcast MatMul requires batch one"));
    };
    let keys = output.shape()[3];
    let read_rhs_slice = |key_expr: &str, ch_expr: &str| {
        if right_dtype == DataType::Float8E4M3FN {
            let word = format!(
                "ucl::Reinterpret<int, uint>(args.right.Read(0, 0, ({key_expr}) * ({depth} / 16) + ({ch_expr}) / 4)[({ch_expr}) & 3])"
            );
            format!(
                "float4({})",
                crate::region::word_cast_shader::unpack_f8e4m3_u32_to_half4_expr(&word)
            )
        } else {
            format!(
                "ucl::Convert<float4>(ucl::Reinterpret<int2, half4>((({ch_expr}) & 1) == 0 ? args.right.Read(0, 0, ({key_expr}) * ({depth} / 8) + ({ch_expr}) / 2).xy : args.right.Read(0, 0, ({key_expr}) * ({depth} / 8) + ({ch_expr}) / 2).zw))"
            )
        }
    };
    // Metal 4 Neural Accelerator prefill lightning-indexer fast path
    // (`queries >= 16`, `sum_heads`, masked, `depth % 32 == 0`):
    // each 128-thread workgroup owns 16 queries x 32 pooled keys (8x fewer
    // workgroups than 16x4), unpacks 32 FP8/FP16 keys once into 8 KB SRAM,
    // and evaluates all indexer heads with `mpp::tensor_ops::matmul2d(16, 32, depth)`.
    if builder.supports_tensor_ops()?
        && queries >= 16
        && sum_heads
        && let Some((mask_val, scale)) = mask
        && (32..=256).contains(&depth)
        && depth % 32 == 0
        && keys % 4 == 0
        && builder.supports_x_workgroup(128)?
    {
        let d_slices = depth / 4;
        let sk_floats = (32 * depth) / 2;
        let sq_offset = sk_floats;
        let ss_offset = sq_offset + (16 * depth) / 2;
        let slab_floats = ss_offset + 16 * 32;
        let load_k_half4 = if right_dtype == DataType::Float8E4M3FN {
            let word = format!(
                "ucl::Reinterpret<int, uint>(args.right.Read(0, 0, kpos * ({depth} / 16) + (ch >> 2))[ch & 3])"
            );
            crate::region::word_cast_shader::unpack_f8e4m3_u32_to_half4_expr(&word)
        } else {
            format!(
                "ucl::Reinterpret<int2, half4>((ch & 1) == 0 ? args.right.Read(0, 0, kpos * ({depth} / 8) + (ch >> 1)).xy : args.right.Read(0, 0, kpos * ({depth} / 8) + (ch >> 1)).zw)"
            )
        };
        let accum_expr = if relu {
            "acc[jj] += max(s, 0.0f);"
        } else {
            "acc[jj] += s;"
        };
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  threadgroup float slab[{slab_floats}];
  threadgroup int tg_any[4];
  threadgroup half* sk = reinterpret_cast<threadgroup half*>(slab);
  threadgroup half* sq = reinterpret_cast<threadgroup half*>(slab + {sq_offset});
  threadgroup float* ss = slab + {ss_offset};
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int lane = local & 31;
  int q_base = ucl::GetGroupId<1>() * 16;
  int slice_base = ucl::GetGroupId<2>() * 8;
  int key_base = slice_base * 4;
  float neg_inf = ucl::Reinterpret<uint, float>(0xff800000u);

  // Check mask across all 16 queries x 32 keys (8 int4 slices).
  int my_any = 0;
  bool valid_k[4];
  int slice_i = lane >> 2;
  int lane_i = lane & 3;
  int g_slice = slice_base + slice_i;
  int kpos_lane = key_base + lane;
  #pragma unroll
  for (int jj = 0; jj < 4; ++jj) {{
    int q = q_base + jj * 4 + sg;
    bool v = false;
    if (q < {queries} && kpos_lane < {keys}) {{
      int4 mv = args.mask.Read(q, 0, g_slice);
      v = (mv[lane_i] != 0);
    }}
    valid_k[jj] = v;
    if (v) my_any = 1;
  }}
  int sg_a = simd_max(my_any);
  if (lane == 0) tg_any[sg] = sg_a;
  ucl::SyncThreads<WorkGroup, Local>();
  if ((tg_any[0] | tg_any[1] | tg_any[2] | tg_any[3]) == 0) {{
    // Fast-path write -inf across all active slices for this 16x32 tile.
    for (int idx = local; idx < 16 * 8; idx += 128) {{
      int j = idx >> 3;
      int sub = idx & 7;
      int q = q_base + j;
      int sl = slice_base + sub;
      if (q < {queries} && sl < args.output.Slices()) {{
        args.output.Write(float4(neg_inf), q, 0, sl);
      }}
    }}
    return;
  }}

  // Cooperatively unpack 32 pooled keys into sk[32][depth] once for all heads.
  for (int idx = local; idx < 32 * {d_slices}; idx += 128) {{
    int ki = idx / {d_slices};
    int ch = idx % {d_slices};
    int kpos = key_base + ki;
    *reinterpret_cast<threadgroup half4*>(sk + idx * 4) =
        (kpos < {keys}) ? ({load_k_half4}) : half4(0.0h);
  }}
  auto tq = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sq, dextents<int32_t, 2>({depth}, 16));
  auto tk = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sk, dextents<int32_t, 2>({depth}, 32));
  auto ts = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(ss, dextents<int32_t, 2>(32, 16));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(16, 32, {depth}, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
      execution_simdgroups<4>> mm_qk;

  float acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  for (int h = 0; h < {heads}; ++h) {{
    for (int idx = local; idx < 16 * {d_slices}; idx += 128) {{
      int j = idx / {d_slices};
      int ch = idx % {d_slices};
      int q = q_base + j;
      float4 qv = (q < {queries}) ? args.left.Read(h, q, ch) : float4(0.0f);
      *reinterpret_cast<threadgroup half4*>(sq + idx * 4) = half4(qv);
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    mm_qk.run(tq, tk, ts);
    ucl::SyncThreads<WorkGroup, Local>();
    #pragma unroll
    for (int jj = 0; jj < 4; ++jj) {{
      float s = ss[(jj * 4 + sg) * 32 + lane];
      {accum_expr}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
  }}

  // Write scaled masked scores back through ss[16][32] for coalesced float4 stores.
  #pragma unroll
  for (int jj = 0; jj < 4; ++jj) {{
    int j = jj * 4 + sg;
    ss[j * 32 + lane] = valid_k[jj] ? (acc[jj] / {scale:.9e}f) : neg_inf;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  for (int idx = local; idx < 16 * 8; idx += 128) {{
    int j = idx >> 3;
    int sub = idx & 7;
    int q = q_base + j;
    int sl = slice_base + sub;
    if (q < {queries} && sl < args.output.Slices()) {{
      float4 out_v = *reinterpret_cast<threadgroup float4*>(ss + j * 32 + sub * 4);
      args.output.Write(out_v, q, 0, sl);
    }}
  }}
}}
"#
        );
        // SAFETY: each 128-thread workgroup owns a disjoint 16-query x 32-key
        // tile; `slab` holds <= 14 KiB SRAM within Metal's 32 KiB limit.
        let mut result = unsafe {
            builder.shader(
                &source,
                &[(c"left", left), (c"right", right), (c"mask", mask_val)],
                &[(c"output", output)],
                Some([
                    128,
                    (queries as u32).div_ceil(16),
                    (keys as u32).div_ceil(32),
                ]),
                Some([128, 1, 1]),
            )
        }?;
        return Ok(result.remove(0));
    }

    // Single-query FP8 decode lightning-indexer ultra-fast path (`heads <= 4`,
    // `depth % 16 == 0`): each lane reads one coalesced 16-byte `int4` (16 FP8
    // values = 4 float4s) ONCE and accumulates all `heads` simultaneously in
    // registers with ZERO workgroup barriers and 128 keys per 128-thread WG.
    if queries == 1
        && sum_heads
        && right_dtype == DataType::Float8E4M3FN
        && let Some((mask_val, scale)) = mask
        && keys >= 128
        && keys % 4 == 0
        && (1..=4).contains(&heads)
        && depth == 128
        && builder.supports_x_workgroup(128)?
    {
        let decode_word = crate::region::word_cast_shader::unpack_f8e4m3_u32_to_half4_expr("w");
        let relu_expr = |h: usize| {
            if relu {
                format!("tot += max(p{h}, 0.0f);")
            } else {
                format!("tot += p{h};")
            }
        };
        let mut q_decls = String::new();
        let mut q_loads = String::new();
        let mut p_decls = String::new();
        let mut p_dots = String::new();
        let mut p_reduces = String::new();
        let mut p_sums = String::new();
        for h in 0..heads as usize {
            q_decls.push_str(&format!("  float4 q{h}[4];\n"));
            q_loads.push_str(&format!("    q{h}[j] = args.left.Read({h}, 0, c);\n"));
            p_decls.push_str(&format!("    float p{h} = 0.0f;\n"));
            p_dots.push_str(&format!("        p{h} += dot(q{h}[j], kfv);\n"));
            p_reduces.push_str(&format!(
                "    p{h} += ucl::SubGroupShuffleDown(p{h}, 4u);\n    p{h} += ucl::SubGroupShuffleDown(p{h}, 2u);\n    p{h} += ucl::SubGroupShuffleDown(p{h}, 1u);\n"
            ));
            p_sums.push_str(&format!("    {}\n", relu_expr(h)));
        }
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int lane = local & 31;
  int ki = lane >> 3;
  int ch_u4 = lane & 7;
  int slice_base = ucl::GetGroupId<2>() * 32 + sg * 8;
  float neg_inf = ucl::Reinterpret<uint, float>(0xff800000u);

{q_decls}  #pragma unroll
  for (int j = 0; j < 4; ++j) {{
    int c = ch_u4 * 4 + j;
{q_loads}  }}

  for (int sub = 0; sub < 8; ++sub) {{
    int slice = slice_base + sub;
    if (slice >= args.output.Slices()) break;
    int4 valid = args.mask.Read(0, 0, slice);
    if ((valid.x | valid.y | valid.z | valid.w) == 0) {{
      if (lane == 0) args.output.Write(float4(neg_inf), 0, 0, slice);
      continue;
    }}
    int key = slice * 4 + ki;
{p_decls}    if (key < {keys} && valid[ki] != 0) {{
      int4 kw = args.right.Read(0, 0, key * 8 + ch_u4);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {{
        uint w = ucl::Reinterpret<int, uint>(kw[j]);
        float4 kfv = float4({decode_word});
{p_dots}      }}
    }}
{p_reduces}    float tot = 0.0f;
{p_sums}    float4 out_v = ucl::Init<float4>(
        ucl::SubGroupBroadcast(tot, 0u), ucl::SubGroupBroadcast(tot, 8u),
        ucl::SubGroupBroadcast(tot, 16u), ucl::SubGroupBroadcast(tot, 24u));
    if (lane == 0) {{
      for (int i = 0; i < 4; ++i) {{
        out_v[i] = valid[i] != 0 ? (out_v[i] / {scale:.9e}f) : neg_inf;
      }}
      args.output.Write(out_v, 0, 0, slice);
    }}
  }}
}}
"#
        );
        // SAFETY: each 128-thread workgroup owns 32 disjoint 4-key slices
        // (4 simdgroups x 8 slices) with zero cross-simdgroup sharing.
        let mut result = unsafe {
            builder.shader(
                &source,
                &[(c"left", left), (c"right", right), (c"mask", mask_val)],
                &[(c"output", output)],
                Some([128, 1, (keys as u32).div_ceil(128)]),
                Some([128, 1, 1]),
            )
        }?;
        return Ok(result.remove(0));
    }

    // Single-query decode lightning-indexer fast path: cache each head's Q row
    // in registers once and process 8 4-key slices (32 keys) per workgroup
    // (8x fewer workgroups and 8x less Q traffic at 64K..1M contexts).
    if queries == 1
        && sum_heads
        && let Some((mask_val, scale)) = mask
        && keys >= 32
        && depth <= 256
        && depth % 32 == 0
        && builder.supports_x_workgroup(heads as u32 * 32)?
    {
        let q_regs = (depth / 32) as usize;
        let decode_rhs = read_rhs_slice("key", "channel");
        let epilogue = if relu {
            "result = max(result, ucl::Init<float4>(0.0f));"
        } else {
            ""
        };
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 scores[{heads}];
  int local = ucl::GetLocalId<0>();
  int head = local >> 5;
  int lane = local & 31;
  int ch0 = lane & 7;
  int ki = lane >> 3;
  int slice_base = ucl::GetGroupId<2>() * 8;
  float neg_inf = ucl::Reinterpret<uint, float>(0xff800000u);

  float4 q_reg[{q_regs}];
  #pragma unroll
  for (int r = 0; r < {q_regs}; ++r) {{
    q_reg[r] = args.left.Read(head, 0, ch0 + r * 8);
  }}

  for (int sub = 0; sub < 8; ++sub) {{
    int slice = slice_base + sub;
    if (slice >= args.output.Slices()) break;
    int4 valid = args.mask.Read(0, 0, slice);
    if ((valid.x | valid.y | valid.z | valid.w) == 0) {{
      if (local == 0) args.output.Write(float4(neg_inf), 0, 0, slice);
      continue;
    }}
    int key = slice * 4 + ki;
    float partial = 0.0f;
    if (key < {keys} && valid[ki] != 0) {{
      #pragma unroll
      for (int r = 0; r < {q_regs}; ++r) {{
        int channel = ch0 + r * 8;
        float4 k = {decode_rhs};
        partial += dot(q_reg[r], k);
      }}
    }}
    partial += ucl::SubGroupShuffleDown(partial, 4u);
    partial += ucl::SubGroupShuffleDown(partial, 2u);
    partial += ucl::SubGroupShuffleDown(partial, 1u);
    float4 result = ucl::Init<float4>(
        ucl::SubGroupBroadcast(partial, 0u), ucl::SubGroupBroadcast(partial, 8u),
        ucl::SubGroupBroadcast(partial, 16u), ucl::SubGroupBroadcast(partial, 24u));
    {epilogue}
    if (lane == 0) scores[head] = result;
    ucl::SyncThreads<WorkGroup, Local>();
    if (local == 0) {{
      float4 total = ucl::Init<float4>(0.0f);
      for (int h = 0; h < {heads}; ++h) total += scores[h];
      for (int i = 0; i < 4; ++i) {{
        total[i] = valid[i] != 0 ? (total[i] / {scale:.9e}f) : neg_inf;
      }}
      args.output.Write(total, 0, 0, slice);
    }}
    ucl::SyncThreads<WorkGroup, Local>();
  }}
}}
"#
        );
        let threads = heads as u32 * 32;
        // SAFETY: each workgroup owns 8 disjoint 4-key slices; mask skip is
        // uniform across all threads in the workgroup.
        let mut result = unsafe {
            builder.shader(
                &source,
                &[(c"left", left), (c"right", right), (c"mask", mask_val)],
                &[(c"output", output)],
                Some([threads, 1, (keys as u32).div_ceil(32)]),
                Some([threads, 1, 1]),
            )
        }?;
        return Ok(result.remove(0));
    }

    // Prefill lightning-indexer fast path (`queries >= 16`, `sum_heads`, masked):
    // tile 16 queries per 128-thread workgroup so each 4-key packed slice is
    // loaded once into 2 KB threadgroup SRAM and reused 16x across queries,
    // with instant early-exit when all 16 queries are masked out.
    if queries >= 16
        && sum_heads
        && let Some((mask_val, scale)) = mask
        && depth <= 256
        && builder.supports_x_workgroup(128)?
    {
        let d_slices = depth / 4;
        let load_k = read_rhs_slice("kpos", "ch");
        let epilogue = if relu {
            "float val = max(partial, 0.0f);"
        } else {
            "float val = partial;"
        };
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 K_sh[4][{d_slices}];
  threadgroup int tg_any[4];
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int lane = local & 31;
  int q_base = ucl::GetGroupId<1>() * 16;
  int slice = ucl::GetGroupId<2>();
  int key_base = slice * 4;
  float neg_inf = ucl::Reinterpret<uint, float>(0xff800000u);
  int4 vq[4];
  int any_valid = 0;
  for (int qi = 0; qi < 4; ++qi) {{
    int q = q_base + sg * 4 + qi;
    if (q < {queries}) {{
      vq[qi] = args.mask.Read(q, 0, slice);
      any_valid |= (vq[qi].x | vq[qi].y | vq[qi].z | vq[qi].w);
    }} else {{
      vq[qi] = int4(0);
    }}
  }}
  if (lane == 0) tg_any[sg] = any_valid;
  ucl::SyncThreads<WorkGroup, Local>();
  if ((tg_any[0] | tg_any[1] | tg_any[2] | tg_any[3]) == 0) {{
    if (lane == 0) {{
      for (int qi = 0; qi < 4; ++qi) {{
        int q = q_base + sg * 4 + qi;
        if (q < {queries}) args.output.Write(float4(neg_inf), q, 0, slice);
      }}
    }}
    return;
  }}
  // Cooperatively load the 4 packed keys into K_sh[4][d_slices].
  int total_k = 4 * {d_slices};
  for (int idx = local; idx < total_k; idx += 128) {{
    int ki = idx / {d_slices};
    int ch = idx % {d_slices};
    int kpos = key_base + ki;
    if (kpos < {keys}) {{
      K_sh[ki][ch] = {load_k};
    }} else {{
      K_sh[ki][ch] = float4(0.0f);
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  int ki = lane >> 3;
  int ch0 = lane & 7;
  int kpos = key_base + ki;
  for (int qi = 0; qi < 4; ++qi) {{
    int q = q_base + sg * 4 + qi;
    if (q >= {queries}) break;
    int4 valid = vq[qi];
    if ((valid.x | valid.y | valid.z | valid.w) == 0) {{
      if (lane == 0) args.output.Write(float4(neg_inf), q, 0, slice);
      continue;
    }}
    bool k_live = (kpos < {keys}) && (valid[ki] != 0);
    float total_k = 0.0f;
    for (int h = 0; h < {heads}; ++h) {{
      float partial = 0.0f;
      if (k_live) {{
        for (int ch = ch0; ch < {d_slices}; ch += 8) {{
          partial += dot(args.left.Read(h, q, ch), K_sh[ki][ch]);
        }}
      }}
      partial += ucl::SubGroupShuffleDown(partial, 4u);
      partial += ucl::SubGroupShuffleDown(partial, 2u);
      partial += ucl::SubGroupShuffleDown(partial, 1u);
      {epilogue}
      total_k += val;
    }}
    float4 total = ucl::Init<float4>(
        ucl::SubGroupBroadcast(total_k, 0u), ucl::SubGroupBroadcast(total_k, 8u),
        ucl::SubGroupBroadcast(total_k, 16u), ucl::SubGroupBroadcast(total_k, 24u));
    if (lane == 0) {{
      for (int i = 0; i < 4; ++i) {{
        total[i] = valid[i] != 0 ? total[i] / {scale:.9e}f : neg_inf;
      }}
      args.output.Write(total, q, 0, slice);
    }}
  }}
}}
"#
        );
        // SAFETY: validated aligned shapes; each workgroup owns 16 disjoint queries
        // and 1 4-key slice; K_sh holds 4 * d_slices float4s within 4 KB SRAM.
        let mut result = unsafe {
            builder.shader(
                &source,
                &[(c"left", left), (c"right", right), (c"mask", mask_val)],
                &[(c"output", output)],
                Some([
                    128,
                    (queries as u32).div_ceil(16),
                    (keys as u32).div_ceil(4),
                ]),
                Some([128, 1, 1]),
            )
        }?;
        return Ok(result.remove(0));
    }

    let condition = if mask.is_some() {
        format!("key < {keys} && valid[lane / 8] != 0")
    } else {
        format!("key < {keys}")
    };
    let read_mask = if mask.is_some() {
        if sum_heads {
            r#"int4 valid = args.mask.Read(query, 0, slice);
  if ((valid.x | valid.y | valid.z | valid.w) == 0) {
    if (ucl::GetLocalId<0>() == 0) {
      args.output.Write(float4(ucl::Reinterpret<uint, float>(0xff800000u)), query, 0, slice);
    }
    return;
  }"#
        } else {
            "int4 valid = args.mask.Read(query, 0, slice);"
        }
    } else {
        ""
    };
    let normalize = mask.map_or_else(String::new, |(_, scale)| format!(
        r#"
        for (int i = 0; i < 4; ++i) {{
            total[i] = valid[i] != 0 ? total[i] / {scale:.9e}f : ucl::Reinterpret<uint, float>(0xff800000u);
        }}"#
    ));
    let (rows, threads, coordinates, shared, write) = if sum_heads {
        (
            queries as u32,
            heads as u32 * 32,
            "int query = ucl::GetGroupId<1>(); int head = ucl::GetLocalId<0>() / 32;",
            format!("threadgroup float4 scores[{heads}];"),
            format!(
                r#"
    if (lane == 0) scores[head] = result;
    ucl::SyncThreads<WorkGroup, Local>();
    if (ucl::GetLocalId<0>() == 0) {{
        float4 total = ucl::Init<float4>(0.0f);
        for (int h = 0; h < {heads}; ++h) total += scores[h];
        {normalize}
        args.output.Write(total, query, 0, slice);
    }}"#
            ),
        )
    } else {
        let rows = u32::try_from(i64::from(queries) * i64::from(heads)).map_err(|_| {
            super::invalid("packed broadcast MatMul row count exceeds GPU indexing")
        })?;
        (
            rows,
            32,
            "uint row = ucl::GetGroupId<1>();",
            String::new(),
            "if (lane == 0) args.output.Write(result, head, query, slice);".to_owned(),
        )
    };
    let coordinates = if sum_heads {
        coordinates.to_owned()
    } else {
        format!("{coordinates} int query = int(row / {heads}u); int head = int(row % {heads}u);")
    };
    let epilogue = if relu {
        "result = max(result, ucl::Init<float4>(0.0f));"
    } else {
        ""
    };
    let decode_rhs = read_rhs_slice("key", "channel");
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  {shared}
  int lane = ucl::GetLocalId<0>() % 32;
  {coordinates}
  int slice = ucl::GetGroupId<2>();
  int key = slice * 4 + lane / 8;
  {read_mask}
  float partial = 0.0f;
  if ({condition}) {{
    for (int channel = lane % 8; channel < {depth} / 4; channel += 8) {{
      float4 k = {decode_rhs};
      partial += dot(args.left.Read(head, query, channel), k);
    }}
  }}
  partial += ucl::SubGroupShuffleDown(partial, 4u);
  partial += ucl::SubGroupShuffleDown(partial, 2u);
  partial += ucl::SubGroupShuffleDown(partial, 1u);
  float4 result = ucl::Init<float4>(
      ucl::SubGroupBroadcast(partial, 0u), ucl::SubGroupBroadcast(partial, 8u),
      ucl::SubGroupBroadcast(partial, 16u), ucl::SubGroupBroadcast(partial, 24u));
  {epilogue}
  {write}
}}
"#
    );
    // SAFETY: the matcher validates aligned rows and matching depth. Each
    // workgroup writes one output vector and all lanes obey the shuffle order.
    let mut inputs = vec![(c"left", left), (c"right", right)];
    inputs.extend(mask.map(|(mask, _)| (c"mask", mask)));
    let mut result = unsafe {
        builder.shader(
            &source,
            &inputs,
            &[(c"output", output)],
            Some([threads, rows, (keys as u32).div_ceil(4)]),
            Some([threads, 1, 1]),
        )
    }?;
    Ok(result.remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, TensorData, WeightRef, static_shape};

    #[test]
    fn matches_only_private_narrow_packed_rhs_views() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 23);
        let q = graph.create_value(DataType::Float32, static_shape([1, 2, 3, 128]));
        let pool = graph.create_value(DataType::Float16, static_shape([1, 9, 128]));
        let widened = graph.create_value(DataType::Float32, static_shape([1, 9, 128]));
        let transposed = graph.create_value(DataType::Float32, static_shape([1, 128, 9]));
        let rhs = graph.create_value(DataType::Float32, static_shape([1, 1, 128, 9]));
        let output = graph.create_value(DataType::Float32, static_shape([1, 2, 3, 9]));
        let axes = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            axes,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], 1_i64.to_le_bytes().to_vec()).into(),
            ),
        );
        graph.add_input(q);
        graph.add_input(pool);
        graph.add_output(output);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(pool)], vec![widened]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast);
        let mut transpose = Node::new(
            NodeId(1),
            "Transpose",
            vec![Some(widened)],
            vec![transposed],
        );
        transpose
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
        graph.insert_node(transpose);
        graph.insert_node(Node::new(
            NodeId(2),
            "Unsqueeze",
            vec![Some(transposed), Some(axes)],
            vec![rhs],
        ));
        let matmul = NodeId(3);
        graph.insert_node(Node::new(
            matmul,
            "MatMul",
            vec![Some(q), Some(rhs)],
            vec![output],
        ));

        let session = MatchSession::new(&graph).unwrap();
        let pattern = Match::recognize(&graph, &session, graph.node(matmul)).unwrap();
        assert_eq!(pattern.left, q);
        assert_eq!(pattern.right, pool);
        assert_eq!(pattern.views, [NodeId(0), NodeId(1), NodeId(2)]);

        let activated = graph.create_value(DataType::Float32, static_shape([1, 2, 3, 9]));
        graph.insert_node(Node::new(
            NodeId(4),
            "Relu",
            vec![Some(output)],
            vec![activated],
        ));
        let session = MatchSession::new(&graph).unwrap();
        assert!(
            Match::recognize(&graph, &session, graph.node(matmul))
                .unwrap()
                .relu
                .is_none()
        );
        graph.set_outputs(vec![activated]);
        let session = MatchSession::new(&graph).unwrap();
        assert_eq!(
            Match::recognize(&graph, &session, graph.node(matmul))
                .unwrap()
                .relu,
            Some((NodeId(4), activated))
        );

        let reduced = graph.create_value(DataType::Float32, static_shape([1, 2, 9]));
        let sum_axes = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            sum_axes,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], 2_i64.to_le_bytes().to_vec()).into(),
            ),
        );
        let mut sum = Node::new(
            NodeId(5),
            "ReduceSum",
            vec![Some(activated), Some(sum_axes)],
            vec![reduced],
        );
        sum.attributes.insert("keepdims".into(), Attribute::Int(0));
        graph.insert_node(sum);
        assert!(private_head_sum(&graph, activated).is_none());
        graph.set_outputs(vec![reduced]);
        assert_eq!(
            private_head_sum(&graph, activated),
            Some((NodeId(5), reduced))
        );

        let mask = graph.create_value(DataType::Bool, static_shape([1, 2, 9]));
        graph.add_input(mask);
        let scale = graph.create_value(DataType::Float32, static_shape([]));
        let fill = graph.create_value(DataType::Float32, static_shape([]));
        for (id, value) in [(scale, 2_f32), (fill, f32::NEG_INFINITY)] {
            graph.set_initializer(
                id,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Float32, vec![], value.to_le_bytes().to_vec())
                        .into(),
                ),
            );
        }
        let scaled = graph.create_value(DataType::Float32, static_shape([1, 2, 9]));
        graph.insert_node(Node::new(
            NodeId(6),
            "Div",
            vec![Some(reduced), Some(scale)],
            vec![scaled],
        ));
        let masked = graph.create_value(DataType::Float32, static_shape([1, 2, 9]));
        graph.insert_node(Node::new(
            NodeId(7),
            "Where",
            vec![Some(mask), Some(scaled), Some(fill)],
            vec![masked],
        ));
        let session = MatchSession::new(&graph).unwrap();
        assert!(masked_scores(&graph, &session, reduced).is_none());
        graph.set_outputs(vec![masked]);
        let session = MatchSession::new(&graph).unwrap();
        let match_mask = masked_scores(&graph, &session, reduced).unwrap();
        assert_eq!(match_mask.output, masked);
        assert_eq!(match_mask.mask, mask);
        assert_eq!(match_mask.scale, 2.);

        graph.add_output(widened);
        let session = MatchSession::new(&graph).unwrap();
        assert!(Match::recognize(&graph, &session, graph.node(matmul)).is_none());
    }
}
