//! Whole-graph prologue fusions for Qwen4-style ConditionedNGram + NGramLookup:
//!
//! 1. `FusedConditionedNgramGate`: collapses `norm_key` + `norm_query` +
//!    `Mul`/`ReduceSum`/`Div`/`Sign`/`Abs`/`Max`/`Sqrt`/`Mul`/`Sigmoid` +
//!    `Mul(gate, values)` + `norm_conv` (13 dispatches -> 1 dispatch).
//! 2. `FusedResidualAddRms`: collapses `Add(raw, conv)` + `Add(hyper, additive)` +
//!    4-stream `flat_grouped_rms` (3 dispatches -> 1 dispatch).
//! 3. `FusedNgramHash`: collapses single-token `NGramLookup` INT64 history shift,
//!    EOS masking, polynomial XOR mixing, and floor-modulo head indexing
//!    (~21 tiny INT64 dispatches -> 1 8-thread dispatch).

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, ValueId, WeightRef};

use super::Result;
use super::builder::{Builder, Scalar, Tensor, Value};
use super::graph::{FlatStreamRms, logical_shape, tensor};

fn standard(node: &Node, op: &str) -> bool {
    node.is_default_domain()
        && node.op_type == op
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
}

fn read_const_f32_scalar(graph: &Graph, id: ValueId) -> Option<f32> {
    if let Some(WeightRef::Inline(t)) = graph.initializers.get(&id)
        && t.dtype == DataType::Float32
        && onnx_runtime_ir::checked_numel(&t.dims) == Some(1)
        && t.data.len() == 4
    {
        return Some(f32::from_le_bytes(t.data.as_slice().try_into().ok()?));
    }
    if let Some(pid) = graph.value(id).producer {
        let node = graph.node(pid);
        if standard(node, "Constant")
            && let Some(Attribute::Tensor(t)) = node.attr("value")
            && t.dtype == DataType::Float32
            && onnx_runtime_ir::checked_numel(&t.dims) == Some(1)
            && t.data.len() == 4
        {
            return Some(f32::from_le_bytes(t.data.as_slice().try_into().ok()?));
        }
    }
    None
}

fn read_const_i64_values(graph: &Graph, id: ValueId) -> Option<Vec<i64>> {
    if let Some(WeightRef::Inline(t)) = graph.initializers.get(&id)
        && t.dtype == DataType::Int64
        && t.checked_expected_bytes() == Some(t.data.len())
    {
        return onnx_runtime_ir::read_vec_le::<i64>(&t.data).ok();
    }
    if let Some(pid) = graph.value(id).producer {
        let node = graph.node(pid);
        if standard(node, "Constant")
            && let Some(Attribute::Tensor(t)) = node.attr("value")
            && t.dtype == DataType::Int64
            && t.checked_expected_bytes() == Some(t.data.len())
        {
            return onnx_runtime_ir::read_vec_le::<i64>(&t.data).ok();
        }
    }
    None
}

fn read_const_i64_scalar(graph: &Graph, id: ValueId) -> Option<i64> {
    let vals = read_const_i64_values(graph, id)?;
    (vals.len() == 1).then_some(vals[0])
}

fn private_node(graph: &Graph, val: ValueId, expected_consumer: NodeId) -> Option<&Node> {
    if graph.outputs.contains(&val) {
        return None;
    }
    let uses = graph.uses(val);
    if uses.len() != 1 || uses[0].0 != expected_consumer {
        return None;
    }
    Some(graph.node(graph.value(val).producer?))
}

fn rms_epsilon(graph: &Graph, norm_id: NodeId) -> Option<f32> {
    let node = graph.node(norm_id);
    let rank = logical_shape(graph, node.inputs[0]?).ok()?.len();
    let spec = crate::layer_normalization::Spec::rms(node, graph.effective_opset(node)?, rank)?;
    Some(spec.epsilon_value())
}

fn resolve_ready_scale(
    graph: &Graph,
    scale: ValueId,
    norm_id: NodeId,
    anchor_pos: usize,
    streams: i32,
    width: i32,
    order_pos: &HashMap<NodeId, usize>,
    skipped_views: &HashSet<NodeId>,
) -> Option<(ValueId, Option<NodeId>)> {
    let ready = |vid: ValueId| match graph.value(vid).producer {
        None => true,
        Some(pid) => order_pos.get(&pid).is_some_and(|&p| p < anchor_pos),
    };
    if ready(scale) {
        return Some((scale, None));
    }
    let spid = graph.value(scale).producer?;
    if skipped_views.contains(&spid) {
        return None;
    }
    let sn = graph.node(spid);
    if standard(sn, "Reshape")
        && let [Some(raw_scale), Some(sh)] = sn.inputs.as_slice()
        && graph.is_constant_initializer(*sh)
        && graph.value(*raw_scale).dtype == DataType::Float32
        && ready(*raw_scale)
        && let Ok(rt) = tensor(graph, *raw_scale)
        && (rt.shape() == [1, 1, 1, streams * width] || rt.shape() == [1, 1, streams, width])
    {
        let private_scale =
            !graph.outputs.contains(&scale) && graph.uses(scale).as_slice() == [(norm_id, 1)];
        return Some((*raw_scale, private_scale.then_some(spid)));
    }
    None
}

// ---------------------------------------------------------------------------
// 1. FusedConditionedNgramGate (13 dispatches -> 1 dispatch)
// ---------------------------------------------------------------------------

pub(super) struct FusedConditionedNgramGate {
    pub keys_raw: ValueId,
    pub scale_k: ValueId,
    pub eps_k: f32,
    /// When `scale_q` is `Some((scale, eps))`, `query_src` is raw `hyper` and
    /// needs grouped RMSNorm; when `None`, `query_src` is already normalized
    /// (e.g. produced by a preceding `DriftStreamWriteback + flat_grouped_rms`).
    pub query_src: ValueId,
    pub query_norm: Option<(ValueId, f32)>,
    pub values: ValueId,
    pub scale_c: ValueId,
    pub eps_c: f32,
    pub divisor: f32,
    pub floor_eps: f32,
    pub raw_out: ValueId,
    pub norm_out: ValueId,
    pub streams: i32,
    pub width: i32,
    pub skipped: Vec<NodeId>,
    pub consumed_flat_norms: Vec<NodeId>,
}

pub(super) fn match_conditioned_ngram_gate(
    graph: &Graph,
    flat_norms: &HashMap<NodeId, FlatStreamRms>,
    order_pos: &HashMap<NodeId, usize>,
    skipped_views: &HashSet<NodeId>,
) -> Vec<(NodeId, FusedConditionedNgramGate)> {
    // Index remaining flat_norms by their output ValueId.
    let mut flat_by_output: HashMap<ValueId, NodeId> = HashMap::new();
    for (&fid, f) in flat_norms {
        flat_by_output.insert(f.output, fid);
    }

    let mut results = Vec::new();
    let mut claimed: HashSet<NodeId> = HashSet::new();

    for (&conv_fid, conv_rms) in flat_norms {
        if claimed.contains(&conv_fid)
            || conv_rms.tokens != 1
            || conv_rms.streams != 4
            || conv_rms.width % 4 != 0
            || conv_rms.width > 2048
        {
            continue;
        }
        let width = conv_rms.width;
        let streams = conv_rms.streams;
        let Some(&anchor_pos) = order_pos.get(&conv_fid) else {
            continue;
        };

        // raw = Reshape(raw_4, [0, 0, 4*width])
        let raw_val = conv_rms.input;
        if graph.outputs.contains(&raw_val) {
            continue;
        }
        let Some(raw_reshape_id) = graph.value(raw_val).producer else {
            continue;
        };
        if skipped_views.contains(&raw_reshape_id) {
            continue;
        }
        let raw_reshape = graph.node(raw_reshape_id);
        if !standard(raw_reshape, "Reshape") || !raw_reshape.attributes.is_empty() {
            continue;
        }
        let [Some(raw_4), Some(raw_shape_const)] = raw_reshape.inputs.as_slice() else {
            continue;
        };
        if !graph.is_constant_initializer(*raw_shape_const) {
            continue;
        }
        // raw_4 = Mul(gate, values_u)
        let Some(raw_mul) = private_node(graph, *raw_4, raw_reshape_id) else {
            continue;
        };
        if !standard(raw_mul, "Mul") {
            continue;
        }
        let [Some(ma), Some(mb)] = raw_mul.inputs.as_slice() else {
            continue;
        };
        // Identify which operand is Sigmoid (gate) and which is Unsqueeze (values_u).
        let Some((gate_val, values_u_val)) = (|| {
            for (g, v) in [(*ma, *mb), (*mb, *ma)] {
                if let Some(gn) = private_node(graph, g, raw_mul.id)
                    && standard(gn, "Sigmoid")
                    && let Some(vn) = private_node(graph, v, raw_mul.id)
                    && standard(vn, "Unsqueeze")
                {
                    return Some((g, v));
                }
            }
            None
        })() else {
            continue;
        };

        let unsq_node = graph.node(graph.value(values_u_val).producer.unwrap());
        let [Some(values_val), Some(unsq_axes)] = unsq_node.inputs.as_slice() else {
            continue;
        };
        if read_const_i64_values(graph, *unsq_axes).as_deref() != Some(&[-2])
            && read_const_i64_values(graph, *unsq_axes).as_deref() != Some(&[2])
        {
            continue;
        }
        if graph.value(*values_val).dtype != DataType::Float32
            || tensor(graph, *values_val).ok().map(|t| t.shape()) != Some([1, 1, 1, width])
        {
            continue;
        }

        // gate = Sigmoid(signed_root)
        let sigmoid_node = graph.node(graph.value(gate_val).producer.unwrap());
        let [Some(signed_root_val)] = sigmoid_node.inputs.as_slice() else {
            continue;
        };
        let Some(signed_root_mul) = private_node(graph, *signed_root_val, sigmoid_node.id) else {
            continue;
        };
        if !standard(signed_root_mul, "Mul") {
            continue;
        }
        let [Some(sa), Some(sb)] = signed_root_mul.inputs.as_slice() else {
            continue;
        };
        // signed_root = Mul(Sqrt(bounded), Sign(dot_div))
        let Some((sqrt_node, sign_node)) = (|| {
            for (r, s) in [(*sa, *sb), (*sb, *sa)] {
                if let Some(rn) = private_node(graph, r, signed_root_mul.id)
                    && standard(rn, "Sqrt")
                    && let Some(sn) = private_node(graph, s, signed_root_mul.id)
                    && standard(sn, "Sign")
                {
                    return Some((rn, sn));
                }
            }
            None
        })() else {
            continue;
        };

        let [Some(bounded_val)] = sqrt_node.inputs.as_slice() else {
            continue;
        };
        let Some(max_node) = private_node(graph, *bounded_val, sqrt_node.id) else {
            continue;
        };
        if !standard(max_node, "Max") {
            continue;
        }
        let [Some(mxa), Some(mxb)] = max_node.inputs.as_slice() else {
            continue;
        };
        let Some((abs_node, floor_eps)) = (|| {
            for (a, c) in [(*mxa, *mxb), (*mxb, *mxa)] {
                if let Some(an) = private_node(graph, a, max_node.id)
                    && standard(an, "Abs")
                    && let Some(eps) = read_const_f32_scalar(graph, c)
                {
                    return Some((an, eps));
                }
            }
            None
        })() else {
            continue;
        };

        // Both Abs and Sign consume the exact same dot_div.
        let [Some(dot_div_from_abs)] = abs_node.inputs.as_slice() else {
            continue;
        };
        let [Some(dot_div_from_sign)] = sign_node.inputs.as_slice() else {
            continue;
        };
        if dot_div_from_abs != dot_div_from_sign || graph.outputs.contains(dot_div_from_abs) {
            continue;
        }
        let div_uses = graph.uses(*dot_div_from_abs);
        if div_uses.len() != 2
            || !div_uses
                .iter()
                .all(|&(u, _)| u == abs_node.id || u == sign_node.id)
        {
            continue;
        }
        let Some(div_id) = graph.value(*dot_div_from_abs).producer else {
            continue;
        };
        let div_node = graph.node(div_id);
        if !standard(div_node, "Div") {
            continue;
        }
        let [Some(dot_sum_val), Some(div_const_val)] = div_node.inputs.as_slice() else {
            continue;
        };
        let Some(divisor) = read_const_f32_scalar(graph, *div_const_val) else {
            continue;
        };

        // dot_sum = ReduceSum(dot_prod, [-1], keepdims=1)
        let Some(reduce_node) = private_node(graph, *dot_sum_val, div_node.id) else {
            continue;
        };
        if !standard(reduce_node, "ReduceSum")
            || reduce_node.attr("keepdims").and_then(Attribute::as_int) != Some(1)
        {
            continue;
        }
        let [Some(dot_prod_val), Some(reduce_axes)] = reduce_node.inputs.as_slice() else {
            continue;
        };
        if read_const_i64_values(graph, *reduce_axes).as_deref() != Some(&[-1])
            && read_const_i64_values(graph, *reduce_axes).as_deref() != Some(&[3])
        {
            continue;
        }

        // dot_prod = Mul(keys_4, query_4)
        let Some(dot_mul) = private_node(graph, *dot_prod_val, reduce_node.id) else {
            continue;
        };
        if !standard(dot_mul, "Mul") {
            continue;
        }
        let [Some(k4_val), Some(q4_val)] = dot_mul.inputs.as_slice() else {
            continue;
        };
        let Some(k4_node) = private_node(graph, *k4_val, dot_mul.id) else {
            continue;
        };
        let Some(q4_node) = private_node(graph, *q4_val, dot_mul.id) else {
            continue;
        };
        if !standard(k4_node, "Reshape")
            || !standard(q4_node, "Reshape")
            || tensor(graph, *k4_val).ok().map(|t| t.shape()) != Some([1, 1, streams, width])
            || tensor(graph, *q4_val).ok().map(|t| t.shape()) != Some([1, 1, streams, width])
        {
            continue;
        }
        let [Some(k_norm_val), Some(k_sh)] = k4_node.inputs.as_slice() else {
            continue;
        };
        let [Some(q_norm_val), Some(q_sh)] = q4_node.inputs.as_slice() else {
            continue;
        };
        if !graph.is_constant_initializer(*k_sh) || !graph.is_constant_initializer(*q_sh) {
            continue;
        }
        // At least one side must be a standalone flat_norm (`norm_key`); the other
        // side (`norm_query`) may either be a standalone flat_norm or already
        // pre-normalized (e.g. fused into the previous layer's DriftStreamWriteback).
        let (key_norm_val, k_reshape_id, query_norm_val, q_reshape_id) =
            if flat_by_output.contains_key(k_norm_val) {
                (*k_norm_val, k4_node.id, *q_norm_val, q4_node.id)
            } else if flat_by_output.contains_key(q_norm_val) {
                (*q_norm_val, q4_node.id, *k_norm_val, k4_node.id)
            } else {
                continue;
            };
        if graph.outputs.contains(&key_norm_val)
            || graph.uses(key_norm_val).as_slice() != [(k_reshape_id, 0)]
        {
            continue;
        }
        let key_fid = flat_by_output[&key_norm_val];
        if key_fid == conv_fid || claimed.contains(&key_fid) {
            continue;
        }
        let key_rms = &flat_norms[&key_fid];
        if key_rms.streams != streams || key_rms.width != width {
            continue;
        }
        let (Some(eps_k), Some(eps_c)) = (
            rms_epsilon(graph, key_rms.norm),
            rms_epsilon(graph, conv_rms.norm),
        ) else {
            continue;
        };

        let ready = |vid: ValueId| match graph.value(vid).producer {
            None => true,
            Some(pid) => order_pos.get(&pid).is_some_and(|&p| p < anchor_pos),
        };

        let mut consumed_flat_norms = vec![key_fid, conv_fid];
        let mut extra_skips = Vec::new();
        let (query_src, query_norm) = if let Some(&query_fid) = flat_by_output.get(&query_norm_val)
            && query_fid != key_fid
            && query_fid != conv_fid
            && !claimed.contains(&query_fid)
            && !graph.outputs.contains(&query_norm_val)
            && graph.uses(query_norm_val).as_slice() == [(q_reshape_id, 0)]
        {
            let query_rms = &flat_norms[&query_fid];
            if query_rms.streams != streams || query_rms.width != width || !ready(query_rms.input) {
                continue;
            }
            let Some(eps_q) = rms_epsilon(graph, query_rms.norm) else {
                continue;
            };
            let Some((scale_q, skip_sq)) = resolve_ready_scale(
                graph,
                query_rms.scale,
                query_rms.norm,
                anchor_pos,
                streams,
                width,
                order_pos,
                skipped_views,
            ) else {
                continue;
            };
            consumed_flat_norms.push(query_fid);
            extra_skips.push(query_fid);
            if let Some(s) = skip_sq {
                extra_skips.push(s);
            }
            (query_rms.input, Some((scale_q, eps_q)))
        } else {
            // Pre-normalized flat query tensor ([1, 1, 1, streams * width] FP32).
            if graph.value(query_norm_val).dtype != DataType::Float32
                || tensor(graph, query_norm_val).ok().map(|t| t.shape())
                    != Some([1, 1, 1, streams * width])
                || !ready(query_norm_val)
            {
                continue;
            }
            (query_norm_val, None)
        };

        // Ensure raw_val is not consumed by any node BEFORE anchor_pos in topological order
        // (except conv_rms's own private_input_view / norm, which are already skipped).
        let raw_used_early = graph.uses(raw_val).iter().any(|&(cid, _)| {
            cid != conv_fid
                && cid != conv_rms.norm
                && conv_rms.private_input_view != Some(cid)
                && order_pos.get(&cid).is_some_and(|&p| p <= anchor_pos)
        });
        if raw_used_early {
            continue;
        }

        if !ready(key_rms.input) || !ready(*values_val) {
            continue;
        }
        let Some((scale_k, skip_sk)) = resolve_ready_scale(
            graph,
            key_rms.scale,
            key_rms.norm,
            anchor_pos,
            streams,
            width,
            order_pos,
            skipped_views,
        ) else {
            continue;
        };
        let Some((scale_c, skip_sc)) = resolve_ready_scale(
            graph,
            conv_rms.scale,
            conv_rms.norm,
            anchor_pos,
            streams,
            width,
            order_pos,
            skipped_views,
        ) else {
            continue;
        };

        let mut skipped = vec![
            key_fid,
            k4_node.id,
            q4_node.id,
            dot_mul.id,
            reduce_node.id,
            div_node.id,
            abs_node.id,
            sign_node.id,
            max_node.id,
            sqrt_node.id,
            signed_root_mul.id,
            sigmoid_node.id,
            unsq_node.id,
            raw_mul.id,
            raw_reshape_id,
        ];
        skipped.extend(extra_skips);
        if let Some(s) = skip_sk {
            skipped.push(s);
        }
        if let Some(s) = skip_sc {
            skipped.push(s);
        }

        for &fid in &consumed_flat_norms {
            claimed.insert(fid);
        }
        results.push((
            conv_fid,
            FusedConditionedNgramGate {
                keys_raw: key_rms.input,
                scale_k,
                eps_k,
                query_src,
                query_norm,
                values: *values_val,
                scale_c,
                eps_c,
                divisor,
                floor_eps,
                raw_out: raw_val,
                norm_out: conv_rms.output,
                streams,
                width,
                skipped,
                consumed_flat_norms,
            },
        ));
    }
    results
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_conditioned_ngram_gate(
    builder: &mut Builder,
    spec: &FusedConditionedNgramGate,
    keys_raw: &Value,
    scale_k: &Value,
    query_src: &Value,
    scale_q: Option<&Value>,
    values: &Value,
    scale_c: &Value,
    raw_out: Tensor,
    norm_out: Tensor,
) -> Result<(Value, Value)> {
    let slices = spec.width / 4;
    let streams = spec.streams;
    let width = spec.width;
    let bind_scale = |val: &Value, name: &str| -> Result<(Value, [String; 4])> {
        let stored = val.storage_view()?;
        let flat = stored.shape() == [1, 1, 1, streams * width];
        let port = if flat { stored } else { val.clone() };
        let r = |idx: &str| {
            if flat {
                format!("args.{name}.Read(0, 0, base + {idx})")
            } else {
                format!("args.{name}.Read(stream, 0, {idx})")
            }
        };
        Ok((
            port,
            [
                r("local"),
                r("local + 128"),
                r("local + 256"),
                r("local + 384"),
            ],
        ))
    };
    let (sk_port, sk) = bind_scale(scale_k, "scale_k")?;
    let (sc_port, sc) = bind_scale(scale_c, "scale_c")?;
    let sq_bound = match (scale_q, spec.query_norm) {
        (Some(sq_val), Some((_, eps_q))) => Some((bind_scale(sq_val, "scale_q")?, eps_q)),
        _ => None,
    };

    let eps_k_bits = spec.eps_k.to_bits();
    let eps_c_bits = spec.eps_c.to_bits();
    let div_bits = spec.divisor.to_bits();
    let floor_bits = spec.floor_eps.to_bits();

    let (q_pass1_decls, q_accum_0, q_accum_1, q_accum_2, q_accum_3, q_reduce, q_norm_expr) =
        if let Some(((_, ref sq), eps_q)) = sq_bound {
            let eps_q_bits = eps_q.to_bits();
            (
                "  threadgroup float pq[4];\n  float4 sum_q = float4(0.0f);",
                "sum_q += q0 * q0;",
                "sum_q += q1 * q1;",
                "sum_q += q2 * q2;",
                "sum_q += q3 * q3;",
                format!(
                    r#"  float sg_q = ucl::SubGroupReduceAdd(sum_q.x + sum_q.y + sum_q.z + sum_q.w);
  if (lane == 0) pq[sg] = sg_q;
  ucl::SyncThreads<WorkGroup, Local>();
  float rms_q = sqrt((pq[0] + pq[1] + pq[2] + pq[3]) / float({width}) + ucl::Reinterpret<uint, float>({eps_q_bits}u));
  float4 inv_q = ucl::Init<float4>(rms_q);"#
                ),
                [
                    format!("qn = (q0 / inv_q) * {};", sq[0]),
                    format!("qn = (q1 / inv_q) * {};", sq[1]),
                    format!("qn = (q2 / inv_q) * {};", sq[2]),
                    format!("qn = (q3 / inv_q) * {};", sq[3]),
                ],
            )
        } else {
            (
                "",
                "",
                "",
                "",
                "",
                "  ucl::SyncThreads<WorkGroup, Local>();".to_owned(),
                [
                    "qn = q0;".to_owned(),
                    "qn = q1;".to_owned(),
                    "qn = q2;".to_owned(),
                    "qn = q3;".to_owned(),
                ],
            )
        };

    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float pk[4];
  threadgroup float pd[4];
  threadgroup float pr[4];
{q_pass1_decls}
  int local = ucl::GetLocalId<0>();
  int lane = local % 32;
  int sg = local / 32;
  int stream = ucl::GetGroupId<2>();
  int base = stream * {slices};

  // Pass 1: load keys_raw and query_src into registers and compute RMS denominator(s).
  float4 k0 = float4(0.0f), k1 = float4(0.0f), k2 = float4(0.0f), k3 = float4(0.0f);
  float4 q0 = float4(0.0f), q1 = float4(0.0f), q2 = float4(0.0f), q3 = float4(0.0f);
  float4 sum_k = float4(0.0f);
  if (local < {slices}) {{
    k0 = args.keys_raw.Read(0, 0, base + local);
    q0 = args.query_src.Read(0, 0, base + local);
    sum_k += k0 * k0;
    {q_accum_0}
  }}
  if (local + 128 < {slices}) {{
    k1 = args.keys_raw.Read(0, 0, base + local + 128);
    q1 = args.query_src.Read(0, 0, base + local + 128);
    sum_k += k1 * k1;
    {q_accum_1}
  }}
  if (local + 256 < {slices}) {{
    k2 = args.keys_raw.Read(0, 0, base + local + 256);
    q2 = args.query_src.Read(0, 0, base + local + 256);
    sum_k += k2 * k2;
    {q_accum_2}
  }}
  if (local + 384 < {slices}) {{
    k3 = args.keys_raw.Read(0, 0, base + local + 384);
    q3 = args.query_src.Read(0, 0, base + local + 384);
    sum_k += k3 * k3;
    {q_accum_3}
  }}
  float sg_k = ucl::SubGroupReduceAdd(sum_k.x + sum_k.y + sum_k.z + sum_k.w);
  if (lane == 0) pk[sg] = sg_k;
{q_reduce}
  float rms_k = sqrt((pk[0] + pk[1] + pk[2] + pk[3]) / float({width}) + ucl::Reinterpret<uint, float>({eps_k_bits}u));
  float4 inv_k = ucl::Init<float4>(rms_k);

  // Pass 2: normalize and compute per-stream dot product.
  float4 dot_acc = float4(0.0f);
  if (local < {slices}) {{
    float4 kn, qn;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      kn = (k0 / inv_k) * {sk0};
      {qn0}
    }}
    dot_acc += kn * qn;
  }}
  if (local + 128 < {slices}) {{
    float4 kn, qn;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      kn = (k1 / inv_k) * {sk1};
      {qn1}
    }}
    dot_acc += kn * qn;
  }}
  if (local + 256 < {slices}) {{
    float4 kn, qn;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      kn = (k2 / inv_k) * {sk2};
      {qn2}
    }}
    dot_acc += kn * qn;
  }}
  if (local + 384 < {slices}) {{
    float4 kn, qn;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      kn = (k3 / inv_k) * {sk3};
      {qn3}
    }}
    dot_acc += kn * qn;
  }}
  float sg_dot = ucl::SubGroupReduceAdd(dot_acc.x + dot_acc.y + dot_acc.z + dot_acc.w);
  if (lane == 0) pd[sg] = sg_dot;
  ucl::SyncThreads<WorkGroup, Local>();
  float total_dot = pd[0] + pd[1] + pd[2] + pd[3];
  float scaled = total_dot / ucl::Reinterpret<uint, float>({div_bits}u);
  float sgn = scaled > 0.0f ? 1.0f : (scaled < 0.0f ? -1.0f : 0.0f);
  float mag = max(abs(scaled), ucl::Reinterpret<uint, float>({floor_bits}u));
  float gate = 1.0f / (1.0f + exp(-(sqrt(mag) * sgn)));
  float4 gate4 = ucl::Init<float4>(gate);

  // Pass 3: raw = gate * values, write raw, and compute norm_conv in registers.
  float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f), r3 = float4(0.0f);
  float4 sum_r = float4(0.0f);
  if (local < {slices}) {{
    r0 = gate4 * args.values.Read(0, 0, local);
    args.raw_out.Write(r0, 0, 0, base + local);
    sum_r += r0 * r0;
  }}
  if (local + 128 < {slices}) {{
    r1 = gate4 * args.values.Read(0, 0, local + 128);
    args.raw_out.Write(r1, 0, 0, base + local + 128);
    sum_r += r1 * r1;
  }}
  if (local + 256 < {slices}) {{
    r2 = gate4 * args.values.Read(0, 0, local + 256);
    args.raw_out.Write(r2, 0, 0, base + local + 256);
    sum_r += r2 * r2;
  }}
  if (local + 384 < {slices}) {{
    r3 = gate4 * args.values.Read(0, 0, local + 384);
    args.raw_out.Write(r3, 0, 0, base + local + 384);
    sum_r += r3 * r3;
  }}
  float sg_r = ucl::SubGroupReduceAdd(sum_r.x + sum_r.y + sum_r.z + sum_r.w);
  if (lane == 0) pr[sg] = sg_r;
  ucl::SyncThreads<WorkGroup, Local>();
  float rms_c = sqrt((pr[0] + pr[1] + pr[2] + pr[3]) / float({width}) + ucl::Reinterpret<uint, float>({eps_c_bits}u));
  float4 inv_c = ucl::Init<float4>(rms_c);
  if (local < {slices}) {{
    float4 res;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      res = (r0 / inv_c) * {sc0};
    }}
    args.norm_out.Write(res, 0, 0, base + local);
  }}
  if (local + 128 < {slices}) {{
    float4 res;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      res = (r1 / inv_c) * {sc1};
    }}
    args.norm_out.Write(res, 0, 0, base + local + 128);
  }}
  if (local + 256 < {slices}) {{
    float4 res;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      res = (r2 / inv_c) * {sc2};
    }}
    args.norm_out.Write(res, 0, 0, base + local + 256);
  }}
  if (local + 384 < {slices}) {{
    float4 res;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      res = (r3 / inv_c) * {sc3};
    }}
    args.norm_out.Write(res, 0, 0, base + local + 384);
  }}
}}
"#,
        sk0 = sk[0],
        sk1 = sk[1],
        sk2 = sk[2],
        sk3 = sk[3],
        qn0 = q_norm_expr[0],
        qn1 = q_norm_expr[1],
        qn2 = q_norm_expr[2],
        qn3 = q_norm_expr[3],
        sc0 = sc[0],
        sc1 = sc[1],
        sc2 = sc[2],
        sc3 = sc[3],
    );
    let mut ports = vec![
        (c"keys_raw", keys_raw),
        (c"scale_k", &sk_port),
        (c"query_src", query_src),
        (c"values", values),
        (c"scale_c", &sc_port),
    ];
    if let Some(((ref sq_port, _), _)) = sq_bound {
        ports.push((c"scale_q", sq_port));
    }
    // SAFETY: 4 workgroups (1 per stream) x 128 threads cover all 4*slices
    // disjoint float4 lanes across both raw_out and norm_out.
    let mut out = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(c"raw_out", raw_out), (c"norm_out", norm_out)],
            Some([128, 1, streams as u32]),
            Some([128, 1, 1]),
        )?
    };
    let norm = out.pop().expect("norm_out");
    let raw = out.pop().expect("raw_out");
    Ok((raw, norm))
}

// ---------------------------------------------------------------------------
// 2. FusedResidualAddRms: Add(a, Add(b, c)) + flat_grouped_rms (3 -> 1)
// ---------------------------------------------------------------------------

pub(super) struct FusedResidualAddRms {
    pub inner_a: ValueId,
    pub inner_b: ValueId,
    pub outer_other: ValueId,
    pub outer_other_first: bool,
    pub scale: ValueId,
    pub eps: f32,
    pub sum_out: ValueId,
    pub norm_out: ValueId,
    pub streams: i32,
    pub width: i32,
    pub skipped: Vec<NodeId>,
    pub flat_id: NodeId,
}

pub(super) fn match_residual_add_rms(
    graph: &Graph,
    flat_norms: &HashMap<NodeId, FlatStreamRms>,
    order_pos: &HashMap<NodeId, usize>,
    skipped_views: &HashSet<NodeId>,
) -> Vec<(NodeId, FusedResidualAddRms)> {
    let mut results = Vec::new();
    let mut claimed_outer: HashSet<NodeId> = HashSet::new();

    for (&flat_id, fusion) in flat_norms {
        if fusion.tokens != 1 || fusion.streams != 4 || fusion.width % 4 != 0 || fusion.width > 2048
        {
            continue;
        }
        let sum_out = fusion.input;
        let Some(outer_id) = graph.value(sum_out).producer else {
            continue;
        };
        if skipped_views.contains(&outer_id) || claimed_outer.contains(&outer_id) {
            continue;
        }
        let Some(&outer_pos) = order_pos.get(&outer_id) else {
            continue;
        };
        let outer = graph.node(outer_id);
        if !standard(outer, "Add") || outer.outputs.as_slice() != [Some(sum_out)] {
            continue;
        }
        let [Some(oa), Some(ob)] = outer.inputs.as_slice() else {
            continue;
        };
        let expected = [1, 1, 1, fusion.streams * fusion.width];
        if [*oa, *ob, sum_out, fusion.output].into_iter().any(|v| {
            graph.value(v).dtype != DataType::Float32
                || tensor(graph, v).ok().map(|t| t.shape()) != Some(expected)
        }) {
            continue;
        }
        // Check if either operand of outer_add is a private Add(inner_a, inner_b).
        let Some((inner_node, inner_a, inner_b, outer_other, outer_other_first)) = (|| {
            for (other_first, inner_val, other_val) in [(false, *oa, *ob), (true, *ob, *oa)] {
                if let Some(in_node) = private_node(graph, inner_val, outer_id)
                    && standard(in_node, "Add")
                    && !skipped_views.contains(&in_node.id)
                    && let [Some(ia), Some(ib)] = in_node.inputs.as_slice()
                    && graph.value(*ia).dtype == DataType::Float32
                    && graph.value(*ib).dtype == DataType::Float32
                    && tensor(graph, *ia).ok().map(|t| t.shape()) == Some(expected)
                    && tensor(graph, *ib).ok().map(|t| t.shape()) == Some(expected)
                {
                    return Some((in_node, *ia, *ib, other_val, other_first));
                }
            }
            None
        })() else {
            continue;
        };
        let Some(eps) = rms_epsilon(graph, fusion.norm) else {
            continue;
        };
        let Some((scale, skip_scale)) = resolve_ready_scale(
            graph,
            fusion.scale,
            fusion.norm,
            outer_pos,
            fusion.streams,
            fusion.width,
            order_pos,
            skipped_views,
        ) else {
            continue;
        };
        let ready = |vid: ValueId| match graph.value(vid).producer {
            None => true,
            Some(pid) => order_pos.get(&pid).is_some_and(|&p| p < outer_pos),
        };
        if !ready(inner_a) || !ready(inner_b) || !ready(outer_other) {
            continue;
        }

        let mut skipped = vec![inner_node.id, flat_id];
        if let Some(s) = skip_scale {
            skipped.push(s);
        }
        claimed_outer.insert(outer_id);
        results.push((
            outer_id,
            FusedResidualAddRms {
                inner_a,
                inner_b,
                outer_other,
                outer_other_first,
                scale,
                eps,
                sum_out,
                norm_out: fusion.output,
                streams: fusion.streams,
                width: fusion.width,
                skipped,
                flat_id,
            },
        ));
    }
    results
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_residual_add_rms(
    builder: &mut Builder,
    spec: &FusedResidualAddRms,
    inner_a: &Value,
    inner_b: &Value,
    outer_other: &Value,
    scale: &Value,
    sum_out: Tensor,
    norm_out: Tensor,
) -> Result<(Value, Value)> {
    let slices = spec.width / 4;
    let streams = spec.streams;
    let width = spec.width;
    let stored_scale = scale.storage_view()?;
    let flat_scale = stored_scale.shape() == [1, 1, 1, streams * width];
    let scale_port = if flat_scale { &stored_scale } else { scale };
    let read_scale = |idx: &str| {
        if flat_scale {
            format!("args.scale.Read(0, 0, base + {idx})")
        } else {
            format!("args.scale.Read(stream, 0, {idx})")
        }
    };
    let rs0 = read_scale("local");
    let rs1 = read_scale("local + 128");
    let rs2 = read_scale("local + 256");
    let rs3 = read_scale("local + 384");
    let eps_bits = spec.eps.to_bits();
    let combine = if spec.outer_other_first {
        "other + (a + b)"
    } else {
        "(a + b) + other"
    };
    let elem = |vname: &str, idx: &str| {
        format!(
            r#"if ({idx} < {slices}) {{
    int off = base + {idx};
    float4 a = args.inner_a.Read(0, 0, off);
    float4 b = args.inner_b.Read(0, 0, off);
    float4 other = args.outer_other.Read(0, 0, off);
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      {vname} = {combine};
    }}
    args.sum_out.Write({vname}, 0, 0, off);
    sum += {vname} * {vname};
  }}"#
        )
    };
    let e0 = elem("v0", "local");
    let e1 = elem("v1", "local + 128");
    let e2 = elem("v2", "local + 256");
    let e3 = elem("v3", "local + 384");
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float partials[4];
  int local = ucl::GetLocalId<0>();
  int lane = local % 32;
  int sg = local / 32;
  int stream = ucl::GetGroupId<2>();
  int base = stream * {slices};
  float4 v0 = float4(0.0f), v1 = float4(0.0f), v2 = float4(0.0f), v3 = float4(0.0f);
  float4 sum = float4(0.0f);
  {e0}
  {e1}
  {e2}
  {e3}
  float sg_sum = ucl::SubGroupReduceAdd(sum.x + sum.y + sum.z + sum.w);
  if (lane == 0) partials[sg] = sg_sum;
  ucl::SyncThreads<WorkGroup, Local>();
  float total = partials[0] + partials[1] + partials[2] + partials[3];
  float rms = sqrt(total / float({width}) + ucl::Reinterpret<uint, float>({eps_bits}u));
  float4 inv = ucl::Init<float4>(rms);
  if (local < {slices}) {{
    float4 sc = {rs0};
    float4 res;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      res = (v0 / inv) * sc;
    }}
    args.norm_out.Write(res, 0, 0, base + local);
  }}
  if (local + 128 < {slices}) {{
    float4 sc = {rs1};
    float4 res;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      res = (v1 / inv) * sc;
    }}
    args.norm_out.Write(res, 0, 0, base + local + 128);
  }}
  if (local + 256 < {slices}) {{
    float4 sc = {rs2};
    float4 res;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      res = (v2 / inv) * sc;
    }}
    args.norm_out.Write(res, 0, 0, base + local + 256);
  }}
  if (local + 384 < {slices}) {{
    float4 sc = {rs3};
    float4 res;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      res = (v3 / inv) * sc;
    }}
    args.norm_out.Write(res, 0, 0, base + local + 384);
  }}
}}
"#
    );
    let ports = [
        (c"inner_a", inner_a),
        (c"inner_b", inner_b),
        (c"outer_other", outer_other),
        (c"scale", scale_port),
    ];
    // SAFETY: 4 workgroups x 128 threads cover all 4*slices disjoint float4 lanes.
    let mut out = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(c"sum_out", sum_out), (c"norm_out", norm_out)],
            Some([128, 1, streams as u32]),
            Some([128, 1, 1]),
        )?
    };
    let norm = out.pop().expect("norm_out");
    let sum = out.pop().expect("sum_out");
    Ok((sum, norm))
}

// ---------------------------------------------------------------------------
// 3. FusedNgramHash: single-token NGramLookup INT64 shift + hash (~21 -> 1)
// ---------------------------------------------------------------------------

pub(super) struct FusedNgramHash {
    pub past_tokens: ValueId,
    pub token_ids: ValueId,
    pub present_tokens: ValueId,
    pub indices: ValueId,
    pub context: usize,
    pub heads_per_order: usize,
    pub eos_token: i64,
    pub multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub skipped: Vec<NodeId>,
}

fn match_slice_1d(
    graph: &Graph,
    node: &Node,
    expected_start: i64,
    expected_end: i64,
) -> Option<ValueId> {
    if !standard(node, "Slice") {
        return None;
    }
    let inputs = node.inputs.as_slice();
    if inputs.len() < 4 || inputs.len() > 5 {
        return None;
    }
    let data = inputs[0]?;
    let starts = read_const_i64_values(graph, inputs[1]?)?;
    let ends = read_const_i64_values(graph, inputs[2]?)?;
    let axes = read_const_i64_values(graph, inputs[3]?)?;
    if starts != [expected_start] || ends != [expected_end] || (axes != [1] && axes != [-1]) {
        return None;
    }
    if let Some(Some(step_id)) = inputs.get(4)
        && read_const_i64_values(graph, *step_id).as_deref() != Some(&[1])
    {
        return None;
    }
    Some(data)
}

pub(super) fn match_ngram_hash(
    graph: &Graph,
    order: &[NodeId],
    order_pos: &HashMap<NodeId, usize>,
    skipped_views: &HashSet<NodeId>,
) -> Vec<(NodeId, FusedNgramHash)> {
    let mut results = Vec::new();
    for &concat_id in order {
        if skipped_views.contains(&concat_id) {
            continue;
        }
        let concat = graph.node(concat_id);
        if !standard(concat, "Concat") {
            continue;
        }
        let Some(axis) = concat.attr("axis").and_then(Attribute::as_int) else {
            continue;
        };
        if axis != -1 && axis != 2 {
            continue;
        }
        let [Some(indices_val)] = concat.outputs.as_slice() else {
            continue;
        };
        if graph.value(*indices_val).dtype != DataType::Int64 {
            continue;
        }
        let Ok(idx_shape) = logical_shape(graph, *indices_val) else {
            continue;
        };
        let [1, 1, total_heads] = idx_shape.as_slice() else {
            continue;
        };
        let total_heads = *total_heads;
        if total_heads < 2 || total_heads % 2 != 0 || total_heads > 64 {
            continue;
        }
        let num_blocks = concat.inputs.len();
        if num_blocks == 0 || num_blocks > 8 || total_heads % num_blocks != 0 {
            continue;
        }
        let heads_per_order = total_heads / num_blocks;
        let context = num_blocks; // size - 1 == num_blocks

        let Some(matched) = (|| -> Option<FusedNgramHash> {
            let mut internal_nodes: HashSet<NodeId> = HashSet::new();
            let mut internal_vals: HashSet<ValueId> = HashSet::new();
            internal_nodes.insert(concat_id);

            let mut head_vocab_sizes = Vec::with_capacity(total_heads);
            let mut head_offsets = Vec::with_capacity(total_heads);
            let mut mixed_vals = Vec::with_capacity(num_blocks);

            for &block_opt in &concat.inputs {
                let block_val = block_opt?;
                let add_node = private_node(graph, block_val, concat_id)?;
                if !standard(add_node, "Add") {
                    return None;
                }
                internal_nodes.insert(add_node.id);
                internal_vals.insert(block_val);

                let [Some(aa), Some(ab)] = add_node.inputs.as_slice() else {
                    return None;
                };
                let (mod_val, offset_vals) = if let Some(off) = read_const_i64_values(graph, *ab) {
                    (*aa, off)
                } else if let Some(off) = read_const_i64_values(graph, *aa) {
                    (*ab, off)
                } else {
                    return None;
                };
                if offset_vals.len() != heads_per_order {
                    return None;
                }
                head_offsets.extend(offset_vals);

                let mod_node = private_node(graph, mod_val, add_node.id)?;
                if !standard(mod_node, "Mod")
                    || mod_node
                        .attr("fmod")
                        .and_then(Attribute::as_int)
                        .unwrap_or(0)
                        != 0
                {
                    return None;
                }
                internal_nodes.insert(mod_node.id);
                internal_vals.insert(mod_val);

                let [Some(expanded_val), Some(vocab_id)] = mod_node.inputs.as_slice() else {
                    return None;
                };
                let vocab_vals = read_const_i64_values(graph, *vocab_id)?;
                if vocab_vals.len() != heads_per_order || vocab_vals.iter().any(|&v| v <= 0) {
                    return None;
                }
                head_vocab_sizes.extend(vocab_vals);

                let unsq_node = private_node(graph, *expanded_val, mod_node.id)?;
                if !standard(unsq_node, "Unsqueeze") {
                    return None;
                }
                let [Some(mix_val), Some(unsq_axes)] = unsq_node.inputs.as_slice() else {
                    return None;
                };
                if read_const_i64_values(graph, *unsq_axes).as_deref() != Some(&[-1])
                    && read_const_i64_values(graph, *unsq_axes).as_deref() != Some(&[2])
                {
                    return None;
                }
                internal_nodes.insert(unsq_node.id);
                internal_vals.insert(*expanded_val);
                mixed_vals.push(*mix_val);
            }

            // Walk backward through mixed_vals[num_blocks - 1 .. 0]:
            // mixed[order] = BitwiseXor(mixed[order - 1], Mul(shifts[order], mult[order]))
            // mixed[0]     = Mul(shifts[0], mult[0])
            let mut multipliers = vec![0i64; num_blocks + 1];
            let mut shift_vals = vec![ValueId(0); num_blocks + 1];
            let mut cur_mix = *mixed_vals.last()?;
            for order_idx in (1..=num_blocks).rev() {
                if cur_mix != mixed_vals[order_idx - 1] {
                    return None;
                }
                let xor_id = graph.value(cur_mix).producer?;
                let xor_node = graph.node(xor_id);
                if !standard(xor_node, "BitwiseXor") {
                    return None;
                }
                internal_nodes.insert(xor_id);
                internal_vals.insert(cur_mix);

                let [Some(xa), Some(xb)] = xor_node.inputs.as_slice() else {
                    return None;
                };
                // Identify which branch is Mul(shifts[order], mult[order]) vs prev_mix.
                let (prev_mix, prod_val) = if order_idx > 1 {
                    let expected_prev = mixed_vals[order_idx - 2];
                    if *xa == expected_prev {
                        (*xa, *xb)
                    } else if *xb == expected_prev {
                        (*xb, *xa)
                    } else {
                        return None;
                    }
                } else {
                    // order_idx == 1: BOTH inputs are Mul! One is Mul(token_ids, m0), the other is Mul(Where(...), m1).
                    let na = graph.node(graph.value(*xa).producer?);
                    let nb = graph.node(graph.value(*xb).producer?);
                    if !standard(na, "Mul") || !standard(nb, "Mul") {
                        return None;
                    }
                    let is_where_mul = |n: &Node| {
                        n.inputs.iter().flatten().any(|&v| {
                            graph
                                .value(v)
                                .producer
                                .is_some_and(|p| standard(graph.node(p), "Where"))
                        })
                    };
                    if is_where_mul(nb) && !is_where_mul(na) {
                        (*xa, *xb)
                    } else if is_where_mul(na) && !is_where_mul(nb) {
                        (*xb, *xa)
                    } else {
                        return None;
                    }
                };

                let mul_node = private_node(graph, prod_val, xor_id)?;
                if !standard(mul_node, "Mul") {
                    return None;
                }
                internal_nodes.insert(mul_node.id);
                internal_vals.insert(prod_val);
                let [Some(ma), Some(mb)] = mul_node.inputs.as_slice() else {
                    return None;
                };
                let (sh_val, m_const) = if let Some(m) = read_const_i64_scalar(graph, *mb) {
                    (*ma, m)
                } else if let Some(m) = read_const_i64_scalar(graph, *ma) {
                    (*mb, m)
                } else {
                    return None;
                };
                multipliers[order_idx] = m_const;
                shift_vals[order_idx] = sh_val;
                cur_mix = prev_mix;
            }

            // cur_mix is now mixed[0] = Mul(token_ids, mult[0]).
            let mul0_id = graph.value(cur_mix).producer?;
            let mul0 = graph.node(mul0_id);
            if !standard(mul0, "Mul") {
                return None;
            }
            internal_nodes.insert(mul0_id);
            internal_vals.insert(cur_mix);
            let [Some(m0a), Some(m0b)] = mul0.inputs.as_slice() else {
                return None;
            };
            let (token_ids, m0) = if let Some(m) = read_const_i64_scalar(graph, *m0b) {
                (*m0a, m)
            } else if let Some(m) = read_const_i64_scalar(graph, *m0a) {
                (*m0b, m)
            } else {
                return None;
            };
            multipliers[0] = m0;
            shift_vals[0] = token_ids;
            if graph.value(token_ids).dtype != DataType::Int64
                || logical_shape(graph, token_ids).ok().as_deref() != Some(&[1, 1])
                || tensor(graph, token_ids).ok().map(|t| t.shape()) != Some([1, 1, 1, 2])
            {
                return None;
            }

            // Match shift_vals[1..=context] (Where(valid, prev, eos)) + valid chain + Slice/Reshape.
            let mut eos_token: Option<i64> = None;
            let mut history_val: Option<ValueId> = None;
            let mut prev_valid: Option<ValueId> = None;
            let mut shape_nodes_to_check: Vec<NodeId> = Vec::new();

            for shift in 1..=context {
                let sh_val = shift_vals[shift];
                let where_id = graph.value(sh_val).producer?;
                let where_node = graph.node(where_id);
                if !standard(where_node, "Where") {
                    return None;
                }
                internal_nodes.insert(where_id);
                internal_vals.insert(sh_val);

                let [Some(cond_val), Some(prev_val), Some(eos_val)] = where_node.inputs.as_slice()
                else {
                    return None;
                };
                let eos = read_const_i64_scalar(graph, *eos_val)?;
                if let Some(prev_eos) = eos_token {
                    if prev_eos != eos {
                        return None;
                    }
                } else {
                    eos_token = Some(eos);
                }

                // prev_val = Reshape(Slice(history, context - shift, -shift), query_shape)
                let prev_reshape_id = graph.value(*prev_val).producer?;
                let prev_reshape = graph.node(prev_reshape_id);
                if !standard(prev_reshape, "Reshape") || !prev_reshape.attributes.is_empty() {
                    return None;
                }
                internal_nodes.insert(prev_reshape_id);
                internal_vals.insert(*prev_val);
                let [Some(sliced_val), Some(qshape_val)] = prev_reshape.inputs.as_slice() else {
                    return None;
                };
                if let Some(sp) = graph.value(*qshape_val).producer
                    && standard(graph.node(sp), "Shape")
                {
                    shape_nodes_to_check.push(sp);
                }
                let slice_node = private_node(graph, *sliced_val, prev_reshape_id)?;
                let h =
                    match_slice_1d(graph, slice_node, (context - shift) as i64, -(shift as i64))?;
                if let Some(prev_h) = history_val {
                    if prev_h != h {
                        return None;
                    }
                } else {
                    history_val = Some(h);
                }
                internal_nodes.insert(slice_node.id);
                internal_vals.insert(*sliced_val);

                // Match cond_val: shift == 1 -> Not(Equal(prev_val, eos));
                //                 shift > 1  -> And(prev_valid, Not(Equal(prev_val, eos)))
                let not_val = if shift == 1 {
                    *cond_val
                } else {
                    let and_id = graph.value(*cond_val).producer?;
                    let and_node = graph.node(and_id);
                    if !standard(and_node, "And") {
                        return None;
                    }
                    internal_nodes.insert(and_id);
                    internal_vals.insert(*cond_val);
                    let [Some(aa), Some(ab)] = and_node.inputs.as_slice() else {
                        return None;
                    };
                    let pv = prev_valid?;
                    if *aa == pv {
                        *ab
                    } else if *ab == pv {
                        *aa
                    } else {
                        return None;
                    }
                };
                let not_id = graph.value(not_val).producer?;
                let not_node = graph.node(not_id);
                if !standard(not_node, "Not") {
                    return None;
                }
                internal_nodes.insert(not_id);
                internal_vals.insert(not_val);

                let [Some(eq_val)] = not_node.inputs.as_slice() else {
                    return None;
                };
                let eq_node = private_node(graph, *eq_val, not_id)?;
                if !standard(eq_node, "Equal") {
                    return None;
                }
                internal_nodes.insert(eq_node.id);
                internal_vals.insert(*eq_val);
                let [Some(ea), Some(eb)] = eq_node.inputs.as_slice() else {
                    return None;
                };
                let eq_ok = (*ea == *prev_val && read_const_i64_scalar(graph, *eb) == Some(eos))
                    || (*eb == *prev_val && read_const_i64_scalar(graph, *ea) == Some(eos));
                if !eq_ok {
                    return None;
                }
                prev_valid = Some(*cond_val);
            }

            let eos_token = eos_token?;
            let history_val = history_val?;
            let hist_concat_id = graph.value(history_val).producer?;
            let hist_concat = graph.node(hist_concat_id);
            if !standard(hist_concat, "Concat")
                || hist_concat.attr("axis").and_then(Attribute::as_int) != Some(1)
            {
                return None;
            }
            let [Some(past_tokens), Some(tok_in)] = hist_concat.inputs.as_slice() else {
                return None;
            };
            if *tok_in != token_ids
                || graph.value(*past_tokens).dtype != DataType::Int64
                || logical_shape(graph, *past_tokens).ok().as_deref() != Some(&[1, context])
                || tensor(graph, *past_tokens).ok().map(|t| t.shape())
                    != Some([1, 1, 1, (2 * context) as i32])
            {
                return None;
            }
            internal_nodes.insert(hist_concat_id);
            internal_vals.insert(history_val);

            // Match present_tokens = Reshape(Slice(history, -context, i64::MAX), history_shape)
            let mut present_slice_id = None;
            let mut present_reshape_id = None;
            let mut present_tokens = None;
            for (use_id, _) in graph.uses(history_val) {
                if internal_nodes.contains(&use_id) {
                    continue;
                }
                let cand = graph.node(use_id);
                if match_slice_1d(graph, cand, -(context as i64), i64::MAX) == Some(history_val) {
                    let [Some(sl_out)] = cand.outputs.as_slice() else {
                        return None;
                    };
                    if graph.outputs.contains(sl_out) || graph.uses(*sl_out).len() != 1 {
                        return None;
                    }
                    let reshape_id = graph.uses(*sl_out)[0].0;
                    let reshape_node = graph.node(reshape_id);
                    if !standard(reshape_node, "Reshape") || !reshape_node.attributes.is_empty() {
                        return None;
                    }
                    let [Some(r_in), Some(r_sh)] = reshape_node.inputs.as_slice() else {
                        return None;
                    };
                    let [Some(pres_out)] = reshape_node.outputs.as_slice() else {
                        return None;
                    };
                    if *r_in != *sl_out
                        || graph.value(*pres_out).dtype != DataType::Int64
                        || logical_shape(graph, *pres_out).ok().as_deref() != Some(&[1, context])
                        || tensor(graph, *pres_out).ok().map(|t| t.shape())
                            != Some([1, 1, 1, (2 * context) as i32])
                    {
                        return None;
                    }
                    if let Some(sp) = graph.value(*r_sh).producer
                        && standard(graph.node(sp), "Shape")
                    {
                        shape_nodes_to_check.push(sp);
                    }
                    internal_nodes.insert(use_id);
                    internal_vals.insert(*sl_out);
                    internal_nodes.insert(reshape_id);
                    present_slice_id = Some(use_id);
                    present_reshape_id = Some(reshape_id);
                    present_tokens = Some(*pres_out);
                    break;
                }
            }
            let (Some(_), Some(_), Some(present_tokens)) =
                (present_slice_id, present_reshape_id, present_tokens)
            else {
                return None;
            };

            // Add private Shape nodes whose only uses are inside internal_nodes.
            for sp in shape_nodes_to_check {
                if let [Some(sv)] = graph.node(sp).outputs.as_slice()
                    && !graph.outputs.contains(sv)
                    && graph
                        .uses(*sv)
                        .iter()
                        .all(|&(u, _)| internal_nodes.contains(&u))
                {
                    internal_nodes.insert(sp);
                    internal_vals.insert(*sv);
                }
            }

            // Ensure NO internal value escapes outside internal_nodes or is a graph output.
            for &v in &internal_vals {
                if graph.outputs.contains(&v) {
                    return None;
                }
                if graph
                    .uses(v)
                    .iter()
                    .any(|&(u, _)| !internal_nodes.contains(&u))
                {
                    return None;
                }
            }

            // Ensure no already-skipped node conflicts, and present_tokens is not consumed before concat_id.
            let anchor_pos = *order_pos.get(&concat_id)?;
            if internal_nodes.iter().any(|n| skipped_views.contains(n)) {
                return None;
            }
            if graph
                .uses(present_tokens)
                .iter()
                .any(|&(u, _)| order_pos.get(&u).is_some_and(|&p| p <= anchor_pos))
            {
                return None;
            }
            let ready = |vid: ValueId| match graph.value(vid).producer {
                None => true,
                Some(pid) => order_pos.get(&pid).is_some_and(|&p| p < anchor_pos),
            };
            if !ready(*past_tokens) || !ready(token_ids) {
                return None;
            }

            let skipped: Vec<NodeId> = internal_nodes
                .into_iter()
                .filter(|&n| n != concat_id)
                .collect();

            Some(FusedNgramHash {
                past_tokens: *past_tokens,
                token_ids,
                present_tokens,
                indices: *indices_val,
                context,
                heads_per_order,
                eos_token,
                multipliers,
                head_vocab_sizes,
                head_offsets,
                skipped,
            })
        })() else {
            continue;
        };

        results.push((concat_id, matched));
    }
    results
}

/// Match a single-token `NGramLookup` hash graph directly from its output
/// `indices` value (used by `RowBinding` to evaluate indices on CPU in ~30 ns
/// instead of spinning up a nested `InferenceSession`).
pub(super) fn match_ngram_hash_for_indices(
    graph: &Graph,
    indices: ValueId,
) -> Option<FusedNgramHash> {
    let concat_id = graph.value(indices).producer?;
    let order = graph.topological_order().ok()?;
    let order_pos: HashMap<NodeId, usize> = order
        .iter()
        .enumerate()
        .map(|(idx, &nid)| (nid, idx))
        .collect();
    let empty = HashSet::new();
    let mut matched = match_ngram_hash(graph, &[concat_id], &order_pos, &empty);
    (matched.len() == 1).then(|| matched.pop().unwrap().1)
}

pub(super) fn emit_ngram_hash(
    builder: &mut Builder,
    spec: &FusedNgramHash,
    past_tokens: &Value,
    token_ids: &Value,
    present_out: Tensor,
    indices_out: Tensor,
) -> Result<(Value, Value)> {
    let context = spec.context;
    let size = context + 1;
    let h = spec.heads_per_order;
    let total_heads = context * h;
    let idx_slices = total_heads / 2;
    let past_slices = (2 * context).div_ceil(4);
    let threads = idx_slices.max(past_slices);

    let eos_lo = spec.eos_token as u32;
    let eos_hi = (spec.eos_token >> 32) as u32;

    let mut mult_lo = String::new();
    let mut mult_hi = String::new();
    for (i, &m) in spec.multipliers.iter().enumerate() {
        if i > 0 {
            mult_lo.push_str(", ");
            mult_hi.push_str(", ");
        }
        write!(&mut mult_lo, "{}u", m as u32).unwrap();
        write!(&mut mult_hi, "{}u", (m >> 32) as u32).unwrap();
    }
    let mut vocab_lo = String::new();
    let mut vocab_hi = String::new();
    let mut off_lo = String::new();
    let mut off_hi = String::new();
    for i in 0..total_heads {
        if i > 0 {
            vocab_lo.push_str(", ");
            vocab_hi.push_str(", ");
            off_lo.push_str(", ");
            off_hi.push_str(", ");
        }
        let v = spec.head_vocab_sizes[i];
        let o = spec.head_offsets[i];
        write!(&mut vocab_lo, "{}u", v as u32).unwrap();
        write!(&mut vocab_hi, "{}u", (v >> 32) as u32).unwrap();
        write!(&mut off_lo, "{}u", o as u32).unwrap();
        write!(&mut off_hi, "{}u", (o >> 32) as u32).unwrap();
    }

    // Build history loading statements for context elements (stored 2 per int4 slice).
    let mut load_hist = String::new();
    for s in 0..past_slices {
        let i0 = 2 * s;
        let i1 = i0 + 1;
        writeln!(
            &mut load_hist,
            "  int4 pv{s} = args.past_tokens.Read(0, 0, {s});"
        )
        .unwrap();
        writeln!(
            &mut load_hist,
            "  hist_lo[{i0}] = ucl::Reinterpret<int, uint>(pv{s}.x); hist_hi[{i0}] = ucl::Reinterpret<int, uint>(pv{s}.y);"
        )
        .unwrap();
        if i1 < context {
            writeln!(
                &mut load_hist,
                "  hist_lo[{i1}] = ucl::Reinterpret<int, uint>(pv{s}.z); hist_hi[{i1}] = ucl::Reinterpret<int, uint>(pv{s}.w);"
            )
            .unwrap();
        }
    }

    // Build present_tokens writing statements: present[k] = (k + 1 < context) ? hist[k + 1] : tok.
    let mut write_present = String::new();
    for s in 0..past_slices {
        let i0 = 2 * s;
        let i1 = i0 + 1;
        let (p0_lo, p0_hi) = if i0 + 1 < context {
            (
                format!("hist_lo[{}]", i0 + 1),
                format!("hist_hi[{}]", i0 + 1),
            )
        } else {
            ("tok_lo".to_owned(), "tok_hi".to_owned())
        };
        let (p1_lo, p1_hi) = if i1 < context {
            if i1 + 1 < context {
                (
                    format!("hist_lo[{}]", i1 + 1),
                    format!("hist_hi[{}]", i1 + 1),
                )
            } else {
                ("tok_lo".to_owned(), "tok_hi".to_owned())
            }
        } else {
            ("0u".to_owned(), "0u".to_owned())
        };
        writeln!(
            &mut write_present,
            "  if (tid == {s}) {{ args.present_tokens.Write(int4(ucl::Reinterpret<uint, int>({p0_lo}), ucl::Reinterpret<uint, int>({p0_hi}), ucl::Reinterpret<uint, int>({p1_lo}), ucl::Reinterpret<uint, int>({p1_hi})), 0, 0, {s}); }}"
        )
        .unwrap();
    }

    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetGlobalId<0>();
  if (tid >= {threads}) return;

  const uint kMultLo[{size}] = {{ {mult_lo} }};
  const uint kMultHi[{size}] = {{ {mult_hi} }};
  const uint kVocabLo[{total_heads}] = {{ {vocab_lo} }};
  const uint kVocabHi[{total_heads}] = {{ {vocab_hi} }};
  const uint kOffLo[{total_heads}] = {{ {off_lo} }};
  const uint kOffHi[{total_heads}] = {{ {off_hi} }};

  uint hist_lo[{context}];
  uint hist_hi[{context}];
{load_hist}
  int4 tv = args.token_ids.Read(0, 0, 0);
  uint tok_lo = ucl::Reinterpret<int, uint>(tv.x);
  uint tok_hi = ucl::Reinterpret<int, uint>(tv.y);

{write_present}

  if (tid >= {idx_slices}) return;

  uint sh_lo[{size}];
  uint sh_hi[{size}];
  sh_lo[0] = tok_lo;
  sh_hi[0] = tok_hi;
  bool valid = true;
  for (int shift = 1; shift <= {context}; ++shift) {{
    uint pl = hist_lo[{context} - shift];
    uint ph = hist_hi[{context} - shift];
    bool not_eos = (pl != {eos_lo}u) || (ph != {eos_hi}u);
    valid = valid && not_eos;
    sh_lo[shift] = valid ? pl : {eos_lo}u;
    sh_hi[shift] = valid ? ph : {eos_hi}u;
  }}

  // Compute mixed_lo/hi[0..context] for orders 1..=context.
  uint mix_lo[{context}];
  uint mix_hi[{context}];
  uint acc_lo = 0u;
  uint acc_hi = 0u;
  {{
    uint al = sh_lo[0], ah = sh_hi[0], bl = kMultLo[0], bh = kMultHi[0];
    uint a0 = al & 65535u, a1 = al >> 16u, b0 = bl & 65535u, b1 = bl >> 16u;
    uint cross = a1 * b0 + ((a0 * b0) >> 16u);
    uint upper = a1 * b1 + (cross >> 16u) + (((cross & 65535u) + a0 * b1) >> 16u);
    acc_lo = al * bl;
    acc_hi = upper + ah * bl + al * bh;
  }}
  for (int ord = 1; ord <= {context}; ++ord) {{
    uint al = sh_lo[ord], ah = sh_hi[ord], bl = kMultLo[ord], bh = kMultHi[ord];
    uint a0 = al & 65535u, a1 = al >> 16u, b0 = bl & 65535u, b1 = bl >> 16u;
    uint cross = a1 * b0 + ((a0 * b0) >> 16u);
    uint upper = a1 * b1 + (cross >> 16u) + (((cross & 65535u) + a0 * b1) >> 16u);
    acc_lo ^= (al * bl);
    acc_hi ^= (upper + ah * bl + al * bh);
    mix_lo[ord - 1] = acc_lo;
    mix_hi[ord - 1] = acc_hi;
  }}

  uint out_lo[2];
  uint out_hi[2];
  for (int pair = 0; pair < 2; ++pair) {{
    int head = tid * 2 + pair;
    int ord = head / {h};
    uint low = mix_lo[ord];
    uint high = mix_hi[ord];
    uint divisor_low = kVocabLo[head];
    uint divisor_high = kVocabHi[head];
    bool value_negative = (high & 0x80000000u) != 0u;
    if (value_negative) {{
      high = 0u - high;
      if (low != 0u) {{ high -= 1u; }}
      low = 0u - low;
    }}
    uint rem_low = 0u;
    uint rem_high = 0u;
    if (high == 0u && divisor_high == 0u) {{
      rem_low = low % divisor_low;
    }} else {{
      for (int bit = 0; bit < 64; ++bit) {{
        rem_high = (rem_high << 1u) | (rem_low >> 31u);
        rem_low = (rem_low << 1u) | (high >> 31u);
        high = (high << 1u) | (low >> 31u);
        low <<= 1u;
        if (rem_high > divisor_high ||
            (rem_high == divisor_high && rem_low >= divisor_low)) {{
          rem_high -= divisor_high;
          if (rem_low < divisor_low) {{ rem_high -= 1u; }}
          rem_low -= divisor_low;
        }}
      }}
    }}
    if ((rem_low != 0u || rem_high != 0u) && value_negative) {{
      rem_high = divisor_high - rem_high;
      if (divisor_low < rem_low) {{ rem_high -= 1u; }}
      rem_low = divisor_low - rem_low;
    }}
    uint ol = kOffLo[head];
    uint oh = kOffHi[head];
    uint sum_lo = rem_low + ol;
    uint sum_hi = rem_high + oh + (sum_lo < rem_low ? 1u : 0u);
    out_lo[pair] = sum_lo;
    out_hi[pair] = sum_hi;
  }}
  args.indices.Write(
      int4(ucl::Reinterpret<uint, int>(out_lo[0]),
           ucl::Reinterpret<uint, int>(out_hi[0]),
           ucl::Reinterpret<uint, int>(out_lo[1]),
           ucl::Reinterpret<uint, int>(out_hi[1])),
      0, 0, tid);
}}
"#
    );
    let past_flat = Tensor::new([1, 1, 1, (2 * context) as i32], Scalar::I32)?;
    let tok_flat = Tensor::new([1, 1, 1, 2], Scalar::I32)?;
    let past_in = builder.reshape(past_tokens, past_flat.shape())?;
    let tok_in = builder.reshape(token_ids, tok_flat.shape())?;
    let pres_flat = Tensor::new([1, 1, 1, (2 * context) as i32], Scalar::I32)?;
    let idx_flat = Tensor::new([1, 1, 1, (2 * total_heads) as i32], Scalar::I32)?;
    // SAFETY: 1 workgroup of `threads` lanes writes disjoint slices of present_tokens and indices.
    let mut out = unsafe {
        builder.shader(
            &source,
            &[(c"past_tokens", &past_in), (c"token_ids", &tok_in)],
            &[(c"present_tokens", pres_flat), (c"indices", idx_flat)],
            Some([threads as u32, 1, 1]),
            Some([threads as u32, 1, 1]),
        )?
    };
    let idx_v = out.pop().expect("indices");
    let pres_v = out.pop().expect("present_tokens");
    let pres_out = if present_out.shape() == pres_flat.shape() {
        pres_v
    } else {
        builder.reshape(&pres_v, present_out.shape())?
    };
    let idx_out = if indices_out.shape() == idx_flat.shape() {
        idx_v
    } else {
        builder.reshape(&idx_v, indices_out.shape())?
    };
    Ok((pres_out, idx_out))
}
