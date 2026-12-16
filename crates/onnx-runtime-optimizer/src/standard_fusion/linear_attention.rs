//! Standard `ai.onnx::LinearAttention` (opset 29) recognition and fusion.
//!
//! Recognizes recurrent linear / gated / delta-rule / gated-delta attention
//! state updates in both single-step (`T = 1`) form and multi-step `Scan` form:
//!
//! - **linear**: `S_t = S_{t-1} + k_t^T @ v_t`, `y_t = scale * (q_t @ S_t)`
//! - **gated**: `S_t = exp(g_t) * S_{t-1} + k_t^T @ v_t`, `y_t = scale * (q_t @ S_t)`
//! - **delta**: `pred = k_t @ S_{t-1}`, `delta = beta_t * (v_t - pred)`,
//!   `S_t = S_{t-1} + k_t^T @ delta`, `y_t = scale * (q_t @ S_t)`
//! - **gated_delta**: `S_dec = exp(g_t) * S_{t-1}`, `pred = k_t @ S_dec`,
//!   `delta = beta_t * (v_t - pred)`, `S_t = S_dec + k_t^T @ delta`,
//!   `y_t = scale * (q_t @ S_t)`
//!
//! Every candidate is validated against `onnx_runtime_ir::linear_attention::Heads::from_node(..., Some(29))`
//! and `onnx_runtime_ir::linear_attention::gate_error(...)` before emission.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use onnx_runtime_ir::graph_rewrite::{PassContext, Result};
use onnx_runtime_ir::linear_attention::{Heads, gate_error};
use onnx_runtime_ir::pattern::{
    BoundaryPolicy, Match, MatchBudgetScope, MatchOptions, MatchSession, Pattern,
};
use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, ValueId};

use super::{
    OPSET_LINEAR_ATTENTION, all_plain_default, apply_group_replacements, extract_scalar_scale,
    has_op, insert_inline_initializer, is_all_zero_const, is_plain_default_node,
    is_supported_float, make_standard_node, region_is_closed,
};
use crate::recognition::capture_value;

// ─── Declarative IR patterns for single-step recurrent state updates ─────────
//
// Each pattern returns `y` structurally; `region_is_closed(..., &[y, s_out])`
// enforces closed `OrtBoundary` semantics with BOTH `y` and `s_out` as external
// outputs (including descendant subgraph lexical captures).

/// Gated-delta step:
///   s_dec = Mul(s_prev, decay_factor)
///   pred = MatMul(k, s_dec)
///   diff = Sub(v, pred)
///   delta = Mul(beta, diff)
///   update = MatMul(k_t, delta) | Mul(k_t, delta)
///   s_out = Add(s_dec, update)
///   y = MatMul(q, s_out)
static GATED_DELTA_STEP: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_native(
        "(s_prev, decay_factor, q, k, k_t, v, beta) => {
            s_dec = Mul(s_prev, decay_factor) | Mul(decay_factor, s_prev)
            pred = MatMul(k, s_dec)
            diff = Sub(v, pred)
            delta = Mul(beta, diff) | Mul(diff, beta)
            update = MatMul(k_t, delta) | Mul(k_t, delta) | Mul(delta, k_t)
            s_out = Add(s_dec, update) | Add(update, s_dec)
            y = MatMul(q, s_out)
            return y
        }",
    )
    .expect("built-in LinearAttention(gated_delta) pattern must compile")
});

/// Delta step (no decay):
static DELTA_STEP: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_native(
        "(s_prev, q, k, k_t, v, beta) => {
            pred = MatMul(k, s_prev)
            diff = Sub(v, pred)
            delta = Mul(beta, diff) | Mul(diff, beta)
            update = MatMul(k_t, delta) | Mul(k_t, delta) | Mul(delta, k_t)
            s_out = Add(s_prev, update) | Add(update, s_prev)
            y = MatMul(q, s_out)
            return y
        }",
    )
    .expect("built-in LinearAttention(delta) pattern must compile")
});

/// Gated linear step (decay, no delta):
static GATED_STEP: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_native(
        "(s_prev, decay_factor, q, k_t, v) => {
            s_dec = Mul(s_prev, decay_factor) | Mul(decay_factor, s_prev)
            update = MatMul(k_t, v) | Mul(k_t, v) | Mul(v, k_t)
            s_out = Add(s_dec, update) | Add(update, s_dec)
            y = MatMul(q, s_out)
            return y
        }",
    )
    .expect("built-in LinearAttention(gated) pattern must compile")
});

/// Plain linear step (no decay, no delta):
static LINEAR_STEP: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_native(
        "(s_prev, q, k_t, v) => {
            update = MatMul(k_t, v) | Mul(k_t, v) | Mul(v, k_t)
            s_out = Add(s_prev, update) | Add(update, s_prev)
            y = MatMul(q, s_out)
            return y
        }",
    )
    .expect("built-in LinearAttention(linear) pattern must compile")
});

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RuleKind {
    Linear,
    Gated,
    Delta,
    GatedDelta,
}

impl RuleKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Gated => "gated",
            Self::Delta => "delta",
            Self::GatedDelta => "gated_delta",
        }
    }
}

// ─── Layout & operand extraction helpers ─────────────────────────────────────

/// Check whether `k_t` (`[B, H_kv, d_k, 1]`) is the transpose/reshape of `k`
/// (`[B, H_kv, 1, d_k]`). Returns `(base_k_4d, optional_k_t_node_to_absorb)`.
fn resolve_key_transpose(
    graph: &Graph,
    k_opt: Option<ValueId>,
    k_t: ValueId,
    expected_b: Dim,
    expected_h: usize,
    expected_dk: usize,
) -> Option<(ValueId, Option<NodeId>)> {
    let kt_shape = graph.value(k_t).tensor_shape()?;
    if kt_shape.len() != 4
        || kt_shape[0] != expected_b
        || kt_shape[1].as_static() != Some(expected_h)
        || kt_shape[2].as_static() != Some(expected_dk)
        || kt_shape[3].as_static() != Some(1)
    {
        return None;
    }
    let prod = graph.value(k_t).producer()?;
    let node = graph.node(prod);
    if !is_plain_default_node(node) {
        return None;
    }
    let candidate_k = match node.op_type.as_str() {
        "Transpose" => {
            if node.attr("perm").and_then(Attribute::as_ints) != Some(&[0, 1, 3, 2]) {
                return None;
            }
            node.inputs().first().copied().flatten()?
        }
        "Reshape" => {
            let src = node.inputs().first().copied().flatten()?;
            let src_shape = graph.value(src).tensor_shape()?;
            let valid_src = (src_shape.len() == 4
                && src_shape[0] == expected_b
                && src_shape[1].as_static() == Some(expected_h)
                && src_shape[2].as_static() == Some(1)
                && src_shape[3].as_static() == Some(expected_dk))
                || (src_shape.len() == 3
                    && src_shape[0] == expected_b
                    && src_shape[1].as_static() == Some(expected_h)
                    && src_shape[2].as_static() == Some(expected_dk));
            if !valid_src {
                return None;
            }
            src
        }
        "Unsqueeze" => {
            let src = node.inputs().first().copied().flatten()?;
            let src_shape = graph.value(src).tensor_shape()?;
            if src_shape.len() != 3
                || src_shape[0] != expected_b
                || src_shape[1].as_static() != Some(expected_h)
                || src_shape[2].as_static() != Some(expected_dk)
            {
                return None;
            }
            src
        }
        _ => return None,
    };
    if let Some(k_expected) = k_opt {
        if candidate_k == k_expected {
            return Some((k_expected, Some(prod)));
        }
        // Also allow `k = Unsqueeze(base, axis=2)` and `k_t = Unsqueeze(base, axis=3)`
        // sharing the same `[B, H, d_k]` base tensor.
        if let Some(k_prod) = graph.value(k_expected).producer() {
            let kn = graph.node(k_prod);
            if is_plain_default_node(kn)
                && matches!(kn.op_type.as_str(), "Unsqueeze" | "Reshape")
                && kn.inputs().first().copied().flatten() == Some(candidate_k)
            {
                return Some((k_expected, Some(prod)));
            }
        }
        return None;
    }
    Some((candidate_k, Some(prod)))
}

/// If `val` is a 4-D tensor `[B, H, 1, D]` produced by reshaping a 3-D packed
/// tensor `[B, 1, H*D]` (or a 2-D Scan step slice `[B, H*D]` when
/// `allow_2d_scan_slice` is true), return `(packed_val, vec_of_adapter_nodes)`.
fn unwrap_4d_to_packed(
    graph: &Graph,
    val: ValueId,
    expected_b: Dim,
    expected_h: usize,
    expected_d: usize,
    allow_2d_scan_slice: bool,
) -> Option<(ValueId, Vec<NodeId>)> {
    let prod = graph.value(val).producer()?;
    let node = graph.node(prod);
    if !is_plain_default_node(node) {
        return None;
    }
    let expected_hidden = expected_h.checked_mul(expected_d)?;
    let shape_matches = |src_shape: &[Dim]| {
        (src_shape.len() == 3
            && src_shape[0] == expected_b
            && src_shape[1].as_static() == Some(1)
            && src_shape[2].as_static() == Some(expected_hidden))
            || (allow_2d_scan_slice
                && src_shape.len() == 2
                && src_shape[0] == expected_b
                && src_shape[1].as_static() == Some(expected_hidden))
    };
    if node.op_type == "Reshape" {
        let src = node.inputs().first().copied().flatten()?;
        let src_shape = graph.value(src).tensor_shape()?;
        if shape_matches(src_shape) {
            return Some((src, vec![prod]));
        }
    }
    if node.op_type == "Transpose"
        && node.attr("perm").and_then(Attribute::as_ints) == Some(&[0, 2, 1, 3])
    {
        let mid = node.inputs().first().copied().flatten()?;
        let mid_prod = graph.value(mid).producer()?;
        let mid_node = graph.node(mid_prod);
        if is_plain_default_node(mid_node) && mid_node.op_type == "Reshape" {
            let src = mid_node.inputs().first().copied().flatten()?;
            let src_shape = graph.value(src).tensor_shape()?;
            if shape_matches(src_shape) {
                return Some((src, vec![mid_prod, prod]));
            }
        }
    }
    None
}

/// Unwrap `decay_factor` (`[B, H, 1, 1]` or `[B, H, d_k, 1]`) produced by `Exp(g)`
/// (with optional `Reshape`/`Unsqueeze` before or after `Exp`) to extract the
/// pre-`Exp` log-decay `g` and adapter nodes.
///
/// Validates the exact NumPy right-aligned broadcast axes at `s_dec = Mul(s_prev, decay_factor)`
/// before peeling any adapters so a gate varying across the value dimension `d_v`
/// (e.g. `[1, 1, 2]` multiplying `[1, 2, 1, 2]`) or missing the head axis is rejected.
fn unwrap_exp_decay_single_step(
    graph: &Graph,
    decay_factor: ValueId,
    expected_b: Dim,
    state_heads: usize,
    d_k: usize,
    dtype: DataType,
) -> Option<(ValueId, bool, Vec<NodeId>)> {
    // Prove broadcast alignment at the Mul against `s_prev` ([B, state_heads, d_k, d_v]).
    let df_shape = graph.value(decay_factor).tensor_shape()?;
    if df_shape.len() > 4 {
        return None;
    }
    let mut aligned = [Dim::Static(1); 4];
    let offset = 4 - df_shape.len();
    for (i, &d) in df_shape.iter().enumerate() {
        aligned[offset + i] = d;
    }
    if aligned[0] != expected_b
        || aligned[1].as_static() != Some(state_heads)
        || aligned[3].as_static() != Some(1)
    {
        return None;
    }
    let per_key_at_mul = match aligned[2].as_static()? {
        1 => false,
        k if k == d_k => true,
        _ => return None,
    };

    // Walk through optional Reshape/Unsqueeze to find `Exp`.
    let mut cur = decay_factor;
    let mut absorbed = Vec::new();
    let mut found_exp = false;
    for _ in 0..4 {
        if graph.value(cur).dtype() != dtype {
            return None;
        }
        let prod = graph.value(cur).producer()?;
        let node = graph.node(prod);
        if !is_plain_default_node(node) {
            break;
        }
        match node.op_type.as_str() {
            "Exp" => {
                let src = node.inputs().first().copied().flatten()?;
                absorbed.push(prod);
                cur = src;
                found_exp = true;
                break;
            }
            "Reshape" | "Unsqueeze" => {
                let src = node.inputs().first().copied().flatten()?;
                absorbed.push(prod);
                cur = src;
            }
            _ => break,
        }
    }
    if !found_exp || graph.value(cur).dtype() != dtype {
        return None;
    }

    // Now unwrap any Reshape/Unsqueeze below `Exp` to find `[B, 1, H]` or `[B, 1, H*d_k]`.
    for _ in 0..3 {
        let shape = graph.value(cur).tensor_shape()?;
        if shape.len() == 3 && shape[0] == expected_b && shape[1].as_static() == Some(1) {
            if !per_key_at_mul && shape[2].as_static() == Some(state_heads) {
                return Some((cur, false, absorbed));
            }
            if (per_key_at_mul || d_k == 1) && shape[2].as_static() == state_heads.checked_mul(d_k)
            {
                return Some((cur, per_key_at_mul, absorbed));
            }
        }
        let Some(prod) = graph.value(cur).producer() else {
            break;
        };
        let node = graph.node(prod);
        if is_plain_default_node(node) && matches!(node.op_type.as_str(), "Reshape" | "Unsqueeze") {
            let src = node.inputs().first().copied().flatten()?;
            absorbed.push(prod);
            cur = src;
        } else {
            break;
        }
    }

    // Check if `cur` is 4-D `[B, H, 1, 1]` or `[B, H, d_k, 1]` or 2-D `[B, H]`.
    let shape = graph.value(cur).tensor_shape()?;
    if !per_key_at_mul {
        let per_head = (shape.len() == 4
            && shape[0] == expected_b
            && shape[1].as_static() == Some(state_heads)
            && shape[2].as_static() == Some(1)
            && shape[3].as_static() == Some(1))
            || (shape.len() == 3
                && shape[0] == expected_b
                && shape[1].as_static() == Some(state_heads)
                && shape[2].as_static() == Some(1))
            || (shape.len() == 2
                && shape[0] == expected_b
                && shape[1].as_static() == Some(state_heads));
        if per_head {
            return Some((cur, false, absorbed));
        }
    }
    if per_key_at_mul || d_k == 1 {
        let per_key = (shape.len() == 4
            && shape[0] == expected_b
            && shape[1].as_static() == Some(state_heads)
            && shape[2].as_static() == Some(d_k)
            && shape[3].as_static() == Some(1))
            || (shape.len() == 3
                && shape[0] == expected_b
                && shape[1].as_static() == Some(state_heads)
                && shape[2].as_static() == Some(d_k));
        if per_key {
            return Some((cur, per_key_at_mul, absorbed));
        }
    }
    None
}

/// Unwrap `beta` (`[B, H, 1, 1]` or `[B, 1, 1, 1]`) to `[B, 1, H]` or `[B, 1, 1]`
/// (or a layout-equivalent tensor we can zero-copy reshape for `T=1`).
///
/// Validates the exact right-aligned broadcast axes at `delta = Mul(beta, diff)`
/// against `diff` (`[B, state_heads, 1, d_v]`) before peeling adapters so a gate
/// varying over `d_v` is rejected.
fn unwrap_beta_single_step(
    graph: &Graph,
    beta_val: ValueId,
    expected_b: Dim,
    state_heads: usize,
    dtype: DataType,
) -> Option<(ValueId, usize, Vec<NodeId>)> {
    let b_shape = graph.value(beta_val).tensor_shape()?;
    if b_shape.len() > 4 {
        return None;
    }
    let mut aligned = [Dim::Static(1); 4];
    let offset = 4 - b_shape.len();
    for (i, &d) in b_shape.iter().enumerate() {
        aligned[offset + i] = d;
    }
    if aligned[0] != expected_b
        || aligned[2].as_static() != Some(1)
        || aligned[3].as_static() != Some(1)
    {
        return None;
    }
    let beta_heads_at_mul = match aligned[1].as_static()? {
        h if h == state_heads => state_heads,
        1 => 1,
        _ => return None,
    };

    let mut cur = beta_val;
    let mut absorbed = Vec::new();
    for _ in 0..3 {
        if graph.value(cur).dtype() != dtype {
            return None;
        }
        let shape = graph.value(cur).tensor_shape()?;
        if shape.len() == 3
            && shape[0] == expected_b
            && shape[1].as_static() == Some(1)
            && shape[2].as_static() == Some(beta_heads_at_mul)
        {
            return Some((cur, beta_heads_at_mul, absorbed));
        }
        let Some(prod) = graph.value(cur).producer() else {
            break;
        };
        let node = graph.node(prod);
        if is_plain_default_node(node) && matches!(node.op_type.as_str(), "Reshape" | "Unsqueeze") {
            let src = node.inputs().first().copied().flatten()?;
            absorbed.push(prod);
            cur = src;
        } else {
            break;
        }
    }
    let shape = graph.value(cur).tensor_shape()?;
    let matches_layout = (shape.len() == 4
        && shape[0] == expected_b
        && shape[1].as_static() == Some(beta_heads_at_mul)
        && shape[2].as_static() == Some(1)
        && shape[3].as_static() == Some(1))
        || (shape.len() == 3
            && shape[0] == expected_b
            && shape[1].as_static() == Some(beta_heads_at_mul)
            && shape[2].as_static() == Some(1))
        || (shape.len() == 2
            && shape[0] == expected_b
            && shape[1].as_static() == Some(beta_heads_at_mul));
    if matches_layout {
        return Some((cur, beta_heads_at_mul, absorbed));
    }
    None
}

// ─── Single-step LinearAttention planning & application ──────────────────────

struct PlannedSingleStep {
    nodes_to_remove: Vec<NodeId>,
    q: ValueId,
    k: ValueId,
    v: ValueId,
    past_state: Option<ValueId>,
    decay: Option<(ValueId, usize)>, // (value, target_last_dim)
    beta: Option<(ValueId, usize)>,  // (value, target_last_dim)
    y_out: ValueId,
    y_is_3d: bool,
    s_out: ValueId,
    batch_dim: Dim,
    q_num_heads: usize,
    kv_num_heads: usize,
    v_num_heads: Option<usize>,
    output_heads: usize,
    d_k: usize,
    d_v: usize,
    update_rule: RuleKind,
    scale: f32,
}

fn try_build_single_step_plan(
    graph: &Graph,
    session: &MatchSession<'_>,
    matched: &Match<'_>,
    rule_kind: RuleKind,
    allow_2d_scan_slice: bool,
    ctx: &PassContext,
) -> Result<Option<PlannedSingleStep>> {
    let core_nodes = matched.nodes();
    if !all_plain_default(graph, core_nodes) {
        return Ok(None);
    }

    let s_prev = capture_value(matched, "s_prev")?;
    let q_4d = capture_value(matched, "q")?;
    let k_t = capture_value(matched, "k_t")?;
    let v_4d = capture_value(matched, "v")?;
    let y_4d = capture_value(matched, "y")?;
    let s_out = capture_value(matched, "s_out")?;

    let dtype = graph.value(q_4d).dtype();
    let state_dtype = graph.value(s_prev).dtype();
    if !is_supported_float(dtype)
        || !is_supported_float(state_dtype)
        || graph.value(k_t).dtype() != dtype
        || graph.value(v_4d).dtype() != dtype
        || graph.value(y_4d).dtype() != dtype
        || graph.value(s_out).dtype() != state_dtype
    {
        return Ok(None);
    }

    // Validate 4-D geometries:
    //   s_prev: [B, state_heads, d_k, d_v]
    //   q_4d:   [B, q_heads, 1, d_k]
    //   v_4d:   [B, state_heads, 1, d_v]
    //   y_4d:   [B, out_heads, 1, d_v]
    let (Some(s_shape), Some(q_shape), Some(v_shape), Some(y_shape)) = (
        graph.value(s_prev).tensor_shape(),
        graph.value(q_4d).tensor_shape(),
        graph.value(v_4d).tensor_shape(),
        graph.value(y_4d).tensor_shape(),
    ) else {
        return Ok(None);
    };
    if s_shape.len() != 4 || q_shape.len() != 4 || v_shape.len() != 4 || y_shape.len() != 4 {
        return Ok(None);
    }
    let batch_dim = s_shape[0];
    let (Some(state_heads), Some(d_k), Some(d_v)) = (
        s_shape[1].as_static(),
        s_shape[2].as_static(),
        s_shape[3].as_static(),
    ) else {
        return Ok(None);
    };
    let Some(q_heads) = q_shape[1].as_static() else {
        return Ok(None);
    };
    let Some(out_heads) = y_shape[1].as_static() else {
        return Ok(None);
    };
    if state_heads == 0 || d_k == 0 || d_v == 0 || q_heads == 0 {
        return Ok(None);
    }
    if q_shape[0] != batch_dim
        || q_shape[2].as_static() != Some(1)
        || q_shape[3].as_static() != Some(d_k)
        || v_shape[0] != batch_dim
        || v_shape[1].as_static() != Some(state_heads)
        || v_shape[2].as_static() != Some(1)
        || v_shape[3].as_static() != Some(d_v)
        || y_shape[0] != batch_dim
        || y_shape[2].as_static() != Some(1)
        || y_shape[3].as_static() != Some(d_v)
        || graph.value(s_out).tensor_shape() != Some(s_shape)
    {
        return Ok(None);
    }

    // Resolve k and k_t relationship.
    let k_opt = match rule_kind {
        RuleKind::Delta | RuleKind::GatedDelta => Some(capture_value(matched, "k")?),
        RuleKind::Linear | RuleKind::Gated => None,
    };
    let Some(kt_shape) = graph.value(k_t).tensor_shape() else {
        return Ok(None);
    };
    let Some(kv_heads) = kt_shape.get(1).and_then(|d| d.as_static()) else {
        return Ok(None);
    };
    let Some((k_4d, k_t_node)) = resolve_key_transpose(graph, k_opt, k_t, batch_dim, kv_heads, d_k)
    else {
        return Ok(None);
    };
    if graph.value(k_4d).dtype() != dtype {
        return Ok(None);
    }

    // Resolve head attributes and validate against canonical opset-29 Heads contract.
    let (q_num_heads, kv_num_heads, v_num_heads) = if kv_heads == state_heads {
        (q_heads, kv_heads, None)
    } else if q_heads == kv_heads && state_heads.is_multiple_of(kv_heads) {
        (q_heads, kv_heads, Some(state_heads))
    } else {
        return Ok(None);
    };
    if out_heads != q_num_heads.max(state_heads) {
        return Ok(None);
    }

    let mut nodes_to_remove: Vec<NodeId> = core_nodes.to_vec();
    if let Some(kt_id) = k_t_node {
        // Absorb k_t producer only if it does not escape.
        let mut probe = nodes_to_remove.clone();
        probe.push(kt_id);
        if region_is_closed(session, &probe, &[y_4d, s_out]) {
            nodes_to_remove.push(kt_id);
        }
    }

    // Resolve optional decay (gated / gated_delta).
    let decay = match rule_kind {
        RuleKind::Gated | RuleKind::GatedDelta => {
            let df = capture_value(matched, "decay_factor")?;
            let Some((g_val, per_key, g_nodes)) =
                unwrap_exp_decay_single_step(graph, df, batch_dim, state_heads, d_k, dtype)
            else {
                return Ok(None);
            };
            let mut probe = nodes_to_remove.clone();
            probe.extend(g_nodes.iter().copied());
            if region_is_closed(session, &probe, &[y_4d, s_out]) {
                nodes_to_remove.extend(g_nodes);
            }
            let target_last = if per_key {
                state_heads * d_k
            } else {
                state_heads
            };
            Some((g_val, target_last))
        }
        RuleKind::Linear | RuleKind::Delta => None,
    };

    // Resolve optional beta (delta / gated_delta).
    let beta = match rule_kind {
        RuleKind::Delta | RuleKind::GatedDelta => {
            let b_val = capture_value(matched, "beta")?;
            let Some((beta_raw, beta_last, b_nodes)) =
                unwrap_beta_single_step(graph, b_val, batch_dim, state_heads, dtype)
            else {
                return Ok(None);
            };
            let mut probe = nodes_to_remove.clone();
            probe.extend(b_nodes.iter().copied());
            if region_is_closed(session, &probe, &[y_4d, s_out]) {
                nodes_to_remove.extend(b_nodes);
            }
            Some((beta_raw, beta_last))
        }
        RuleKind::Linear | RuleKind::Gated => None,
    };

    // Validate gate contract & Heads contract via onnx_runtime_ir::linear_attention.
    if gate_error(rule_kind.as_str(), decay.is_some(), beta.is_some()).is_some() {
        return Ok(None);
    }
    let mut probe_attrs = HashMap::from([
        ("q_num_heads".into(), Attribute::Int(q_num_heads as i64)),
        ("kv_num_heads".into(), Attribute::Int(kv_num_heads as i64)),
        (
            "update_rule".into(),
            Attribute::String(rule_kind.as_str().into()),
        ),
    ]);
    if let Some(vh) = v_num_heads {
        probe_attrs.insert("v_num_heads".into(), Attribute::Int(vh as i64));
    }
    let probe_node = make_standard_node(
        "LinearAttention",
        OPSET_LINEAR_ATTENTION,
        vec![],
        vec![],
        probe_attrs,
    );
    let Ok(heads) = Heads::from_node(&probe_node, Some(OPSET_LINEAR_ATTENTION)) else {
        return Ok(None);
    };
    if heads.state != state_heads || heads.output != out_heads {
        return Ok(None);
    }

    // Check optional post-readout scalar scaling `Mul(y_4d, scale)` / `Div(y_4d, inv)`
    // and optional output Reshape `[B, H, 1, d_v] -> [B, 1, H*d_v]`.
    let mut scale = 1.0f32;
    let mut cur_y = y_4d;
    if !graph.value(cur_y).is_graph_output() && graph.consumers(cur_y).len() == 1 {
        let cons_id = graph.consumers(cur_y)[0];
        let cons = graph.node(cons_id);
        if let Some(s) = extract_scalar_scale(graph, cur_y, cons, ctx)
            && s != 0.0
            && let [Some(scaled_out)] = cons.outputs()
            && graph.value(*scaled_out).dtype() == dtype
        {
            let mut probe = nodes_to_remove.clone();
            probe.push(cons_id);
            if region_is_closed(session, &probe, &[*scaled_out, s_out]) {
                scale = s;
                cur_y = *scaled_out;
                nodes_to_remove.push(cons_id);
            }
        }
    }

    // Absorb optional output Reshape `[B, H, 1, d_v] -> [B, 1, H*d_v]` (or `[B, H*d_v]` in Scan body).
    let mut y_is_3d = false;
    if !graph.value(cur_y).is_graph_output() && graph.consumers(cur_y).len() == 1 {
        let cons_id = graph.consumers(cur_y)[0];
        let cons = graph.node(cons_id);
        if is_plain_default_node(cons)
            && cons.op_type == "Reshape"
            && let [Some(reshaped_out)] = cons.outputs()
            && graph.value(*reshaped_out).dtype() == dtype
            && let Some(r_shape) = graph.value(*reshaped_out).tensor_shape()
            && ((r_shape.len() == 3
                && r_shape[0] == batch_dim
                && r_shape[1].as_static() == Some(1)
                && r_shape[2].as_static() == Some(out_heads * d_v))
                || (allow_2d_scan_slice
                    && r_shape.len() == 2
                    && r_shape[0] == batch_dim
                    && r_shape[1].as_static() == Some(out_heads * d_v)))
        {
            let mut probe = nodes_to_remove.clone();
            probe.push(cons_id);
            if region_is_closed(session, &probe, &[*reshaped_out, s_out]) {
                cur_y = *reshaped_out;
                y_is_3d = r_shape.len() == 3;
                nodes_to_remove.push(cons_id);
            }
        }
    }

    // Absorb optional packed -> 4D input Reshapes on Q, K, V if exclusive.
    let mut q_final = q_4d;
    if let Some((q_packed, q_nodes)) = unwrap_4d_to_packed(
        graph,
        q_4d,
        batch_dim,
        q_num_heads,
        d_k,
        allow_2d_scan_slice,
    ) {
        q_final = q_packed;
        let mut probe = nodes_to_remove.clone();
        probe.extend(q_nodes.iter().copied());
        if region_is_closed(session, &probe, &[cur_y, s_out]) {
            nodes_to_remove.extend(q_nodes);
        }
    }
    let mut k_final = k_4d;
    if let Some((k_packed, k_nodes)) = unwrap_4d_to_packed(
        graph,
        k_4d,
        batch_dim,
        kv_num_heads,
        d_k,
        allow_2d_scan_slice,
    ) {
        k_final = k_packed;
        let mut probe = nodes_to_remove.clone();
        probe.extend(k_nodes.iter().copied());
        if region_is_closed(session, &probe, &[cur_y, s_out]) {
            nodes_to_remove.extend(k_nodes);
        }
    }
    let mut v_final = v_4d;
    if let Some((v_packed, v_nodes)) = unwrap_4d_to_packed(
        graph,
        v_4d,
        batch_dim,
        state_heads,
        d_v,
        allow_2d_scan_slice,
    ) {
        v_final = v_packed;
        let mut probe = nodes_to_remove.clone();
        probe.extend(v_nodes.iter().copied());
        if region_is_closed(session, &probe, &[cur_y, s_out]) {
            nodes_to_remove.extend(v_nodes);
        }
    }

    let past_state = if is_all_zero_const(graph, s_prev, ctx) {
        None
    } else {
        Some(s_prev)
    };

    nodes_to_remove.sort_unstable();
    nodes_to_remove.dedup();
    if !region_is_closed(session, &nodes_to_remove, &[cur_y, s_out]) {
        return Ok(None);
    }

    Ok(Some(PlannedSingleStep {
        nodes_to_remove,
        q: q_final,
        k: k_final,
        v: v_final,
        past_state,
        decay,
        beta,
        y_out: cur_y,
        y_is_3d,
        s_out,
        batch_dim,
        q_num_heads,
        kv_num_heads,
        v_num_heads,
        output_heads: out_heads,
        d_k,
        d_v,
        update_rule: rule_kind,
        scale,
    }))
}

/// Ensure `val` has 3-D shape `[B, 1, last_dim]`, inserting a zero-copy
/// `Reshape(val, [0, 1, last_dim])` only if not already 3-D `[B, 1, last_dim]`.
fn ensure_3d_t1(
    graph: &mut Graph,
    val: ValueId,
    batch_dim: Dim,
    last_dim: usize,
    counter: &mut usize,
    emitted: &mut HashSet<NodeId>,
) -> ValueId {
    let val_ref = graph.value(val);
    let dtype = val_ref.dtype();
    if let Some(shape) = val_ref.tensor_shape()
        && shape.len() == 3
        && shape[0] == batch_dim
        && shape[1].as_static() == Some(1)
        && shape[2].as_static() == Some(last_dim)
    {
        return val;
    }
    let shape_dims: [i64; 3] = [
        batch_dim.as_static().map_or(-1, |b| b as i64),
        1,
        last_dim as i64,
    ];
    let bytes: Vec<u8> = shape_dims.iter().flat_map(|v| v.to_le_bytes()).collect();
    let shape_name = format!("__std_fusion_linattn_shape_{counter}");
    *counter += 1;
    let shape_val = insert_inline_initializer(graph, shape_name, DataType::Int64, vec![3], bytes);
    let out_val = graph.create_value(
        dtype,
        vec![batch_dim, Dim::Static(1), Dim::Static(last_dim)],
    );
    let reshape = make_standard_node(
        "Reshape",
        14,
        vec![Some(val), Some(shape_val)],
        vec![Some(out_val)],
        HashMap::new(),
    );
    let id = graph.insert_node(reshape);
    emitted.insert(id);
    out_val
}

fn apply_single_step_plans(
    graph: &mut Graph,
    plans: Vec<PlannedSingleStep>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    if plans.is_empty() {
        return false;
    }
    let mut counter = 0usize;
    let mut groups: Vec<(Vec<NodeId>, Vec<Node>)> = Vec::with_capacity(plans.len());

    for plan in plans {
        let q = ensure_3d_t1(
            graph,
            plan.q,
            plan.batch_dim,
            plan.q_num_heads * plan.d_k,
            &mut counter,
            emitted,
        );
        let k = ensure_3d_t1(
            graph,
            plan.k,
            plan.batch_dim,
            plan.kv_num_heads * plan.d_k,
            &mut counter,
            emitted,
        );
        let state_heads = plan.v_num_heads.unwrap_or(plan.kv_num_heads);
        let v = ensure_3d_t1(
            graph,
            plan.v,
            plan.batch_dim,
            state_heads * plan.d_v,
            &mut counter,
            emitted,
        );
        let decay = plan.decay.map(|(val, last)| {
            ensure_3d_t1(graph, val, plan.batch_dim, last, &mut counter, emitted)
        });
        let beta = plan.beta.map(|(val, last)| {
            ensure_3d_t1(graph, val, plan.batch_dim, last, &mut counter, emitted)
        });

        let mut inputs = vec![Some(q), Some(k), Some(v)];
        if plan.past_state.is_some() || decay.is_some() || beta.is_some() {
            inputs.push(plan.past_state);
        }
        if decay.is_some() || beta.is_some() {
            inputs.push(decay);
        }
        if beta.is_some() {
            inputs.push(beta);
        }

        let mut attrs = HashMap::from([
            (
                "q_num_heads".into(),
                Attribute::Int(plan.q_num_heads as i64),
            ),
            (
                "kv_num_heads".into(),
                Attribute::Int(plan.kv_num_heads as i64),
            ),
            (
                "update_rule".into(),
                Attribute::String(plan.update_rule.as_str().into()),
            ),
            ("scale".into(), Attribute::Float(plan.scale)),
        ]);
        if let Some(vh) = plan.v_num_heads {
            attrs.insert("v_num_heads".into(), Attribute::Int(vh as i64));
        }

        let mut post_reshape = None;
        let la_y_out = if plan.y_is_3d {
            plan.y_out
        } else {
            let dtype = graph.value(plan.y_out).dtype();
            let tmp_3d = graph.create_value(
                dtype,
                vec![
                    plan.batch_dim,
                    Dim::Static(1),
                    Dim::Static(plan.output_heads * plan.d_v),
                ],
            );
            let out_shape_dims: [i64; 4] = [
                plan.batch_dim.as_static().map_or(-1, |b| b as i64),
                plan.output_heads as i64,
                1,
                plan.d_v as i64,
            ];
            let bytes: Vec<u8> = out_shape_dims
                .iter()
                .flat_map(|d| d.to_le_bytes())
                .collect();
            let shape_name = format!("__std_fusion_linattn_out_shape_{counter}");
            counter += 1;
            let shape_val =
                insert_inline_initializer(graph, shape_name, DataType::Int64, vec![4], bytes);
            post_reshape = Some(make_standard_node(
                "Reshape",
                14,
                vec![Some(tmp_3d), Some(shape_val)],
                vec![Some(plan.y_out)],
                HashMap::new(),
            ));
            tmp_3d
        };

        let fused = make_standard_node(
            "LinearAttention",
            OPSET_LINEAR_ATTENTION,
            inputs,
            vec![Some(la_y_out), Some(plan.s_out)],
            attrs,
        );
        let mut new_nodes = vec![fused];
        if let Some(reshape) = post_reshape {
            new_nodes.push(reshape);
        }
        groups.push((plan.nodes_to_remove, new_nodes));
    }

    apply_group_replacements(graph, groups, emitted)
}

// ─── Multi-step Scan -> LinearAttention collapse ─────────────────────────────

enum ScanOutputLayout {
    /// Outer Scan output is already packed 3-D `[B, T, H_out * d_v]`.
    Packed3D,
    /// Outer Scan output has unpacked shape `[B, T, H_out, 1, d_v]` (body
    /// returned `[B, H_out, 1, d_v]`) or `[B, T, H_out, d_v]` — reshape
    /// `[B, T, H_out * d_v]` back to preserve exact output rank/shape.
    ReshapeTo(Vec<i64>),
}

struct PlannedScanLinearAttention {
    scan_id: NodeId,
    inputs: Vec<Option<ValueId>>,
    y_scan_out: ValueId,
    present_state_out: ValueId,
    attrs: HashMap<String, Attribute>,
    outer_b: Dim,
    outer_t: Dim,
    out_hidden: usize,
    act_dtype: DataType,
    output_layout: ScanOutputLayout,
}

/// Collapse a forward `Scan` node whose body is a pure single-step
/// `LinearAttention` recurrence (on `[B, T, ...]` scan inputs along axis 1)
/// into a single `ai.onnx::LinearAttention` (opset 29) node over the full
/// sequence `T`.
fn fuse_scan_linear_attention(
    graph: &mut Graph,
    ctx: &PassContext,
    emitted: &mut HashSet<NodeId>,
) -> Result<bool> {
    if !has_op(graph, "Scan") {
        return Ok(false);
    }
    let scan_ids: Vec<NodeId> = graph
        .nodes()
        .iter()
        .filter(|(_, n)| is_plain_default_node(n) && n.op_type == "Scan")
        .map(|(id, _)| id)
        .collect();

    let mut planned: Vec<PlannedScanLinearAttention> = Vec::new();
    for scan_id in scan_ids {
        let Some(plan) = try_match_scan_linear_attention(graph, scan_id, ctx)? else {
            continue;
        };
        planned.push(plan);
    }
    if planned.is_empty() {
        return Ok(false);
    }
    let mut counter = 0usize;
    let mut groups: Vec<(Vec<NodeId>, Vec<Node>)> = Vec::with_capacity(planned.len());
    for plan in planned {
        graph.retain_subgraphs(|(owner, _), _| *owner != plan.scan_id);
        let mut new_nodes = Vec::new();
        let la_y_out = match plan.output_layout {
            ScanOutputLayout::Packed3D => plan.y_scan_out,
            ScanOutputLayout::ReshapeTo(target_dims) => {
                let tmp_3d = graph.create_value(
                    plan.act_dtype,
                    vec![plan.outer_b, plan.outer_t, Dim::Static(plan.out_hidden)],
                );
                let bytes: Vec<u8> = target_dims.iter().flat_map(|d| d.to_le_bytes()).collect();
                let shape_name = format!("__std_fusion_scan_linattn_out_shape_{counter}");
                counter += 1;
                let shape_val = insert_inline_initializer(
                    graph,
                    shape_name,
                    DataType::Int64,
                    vec![target_dims.len()],
                    bytes,
                );
                let reshape = make_standard_node(
                    "Reshape",
                    14,
                    vec![Some(tmp_3d), Some(shape_val)],
                    vec![Some(plan.y_scan_out)],
                    HashMap::new(),
                );
                let fused = make_standard_node(
                    "LinearAttention",
                    OPSET_LINEAR_ATTENTION,
                    plan.inputs,
                    vec![Some(tmp_3d), Some(plan.present_state_out)],
                    plan.attrs,
                );
                new_nodes.push(fused);
                new_nodes.push(reshape);
                groups.push((vec![plan.scan_id], new_nodes));
                continue;
            }
        };
        let fused = make_standard_node(
            "LinearAttention",
            OPSET_LINEAR_ATTENTION,
            plan.inputs,
            vec![Some(la_y_out), Some(plan.present_state_out)],
            plan.attrs,
        );
        new_nodes.push(fused);
        groups.push((vec![plan.scan_id], new_nodes));
    }
    Ok(apply_group_replacements(graph, groups, emitted))
}

fn try_match_scan_linear_attention(
    graph: &Graph,
    scan_id: NodeId,
    ctx: &PassContext,
) -> Result<Option<PlannedScanLinearAttention>> {
    let scan = graph.node(scan_id);
    let Some(num_scan_inputs) = scan
        .attr("num_scan_inputs")
        .and_then(Attribute::as_int)
        .and_then(|v| usize::try_from(v).ok())
    else {
        return Ok(None);
    };
    let total_inputs = scan.inputs().len();
    if total_inputs <= num_scan_inputs {
        return Ok(None);
    }
    let num_state = total_inputs - num_scan_inputs;
    // Require exactly 1 recurrent state (`past_state` -> `present_state`) and
    // 1 scan output (`output`) with no extra outputs.
    if num_state != 1 || scan.outputs().len() != 2 {
        return Ok(None);
    }
    let [Some(present_state_out), Some(y_scan_out)] = scan.outputs() else {
        return Ok(None);
    };
    let Some(past_state_in) = scan.inputs()[0] else {
        return Ok(None);
    };

    // All scan input/output axes must be 1 (scanning along sequence axis T of
    // `[B, T, ...]`) and all directions must be 0 (forward).
    let in_axes = scan.attr("scan_input_axes").and_then(Attribute::as_ints);
    let out_axes = scan.attr("scan_output_axes").and_then(Attribute::as_ints);
    if in_axes.is_none_or(|a| a.len() != num_scan_inputs || !a.iter().all(|&x| x == 1))
        || out_axes.is_none_or(|a| a != [1])
    {
        return Ok(None);
    }
    if let Some(dirs) = scan
        .attr("scan_input_directions")
        .and_then(Attribute::as_ints)
        && !dirs.iter().all(|&d| d == 0)
    {
        return Ok(None);
    }
    if let Some(dirs) = scan
        .attr("scan_output_directions")
        .and_then(Attribute::as_ints)
        && !dirs.iter().all(|&d| d == 0)
    {
        return Ok(None);
    }

    let body = match graph.subgraphs().get(&(scan_id, "body".into())) {
        Some(b) => b,
        None => match scan.attr("body") {
            Some(Attribute::Graph(b)) => b.as_ref(),
            _ => return Ok(None),
        },
    };
    if !body.subgraphs().is_empty()
        || body.inputs().len() != total_inputs
        || body.outputs().len() != 2
    {
        return Ok(None);
    }

    // Clone body and check whether our single-step LinearAttention matcher
    // recognizes the ENTIRE body (inputs = [s_prev, ...scan_slices], outputs = [s_out, y_step]).
    let body_s_in = body.inputs()[0];
    let body_s_out = body.outputs()[0];
    let body_y_out = body.outputs()[1];

    // Check outer `[B, T, ...]` shapes on scan inputs.
    let Some(past_shape) = graph.value(past_state_in).tensor_shape() else {
        return Ok(None);
    };
    if past_shape.len() != 4 {
        return Ok(None);
    }
    let outer_b = past_shape[0];
    let (Some(state_heads), Some(d_k), Some(d_v)) = (
        past_shape[1].as_static(),
        past_shape[2].as_static(),
        past_shape[3].as_static(),
    ) else {
        return Ok(None);
    };
    let state_dtype = graph.value(past_state_in).dtype();
    if !is_supported_float(state_dtype) {
        return Ok(None);
    }

    // Every scan input must be `[B, T, ...]`, all sharing the same (B, T) and float dtype.
    let mut scan_in_ids = Vec::with_capacity(num_scan_inputs);
    let mut outer_t: Option<Dim> = None;
    let mut act_dtype: Option<DataType> = None;
    for &slot in &scan.inputs()[1..] {
        let Some(v) = slot else {
            return Ok(None);
        };
        let dt = graph.value(v).dtype();
        if !is_supported_float(dt) {
            return Ok(None);
        }
        if let Some(prev) = act_dtype
            && prev != dt
        {
            return Ok(None);
        }
        act_dtype = Some(dt);
        let Some(shape) = graph.value(v).tensor_shape() else {
            return Ok(None);
        };
        if shape.len() != 3 || shape[0] != outer_b {
            return Ok(None);
        }
        if let Some(prev_t) = outer_t
            && prev_t != shape[1]
        {
            return Ok(None);
        }
        outer_t = Some(shape[1]);
        scan_in_ids.push(v);
    }
    let Some(act_dtype) = act_dtype else {
        return Ok(None);
    };

    // Match the body using our single-step patterns!
    let body_session = MatchSession::new(body)?;
    let structural_opts = MatchOptions {
        boundary: BoundaryPolicy::Structural,
        budget_scope: MatchBudgetScope::Root,
        ..Default::default()
    };
    let rules: &[(&Pattern, RuleKind)] = &[
        (&GATED_DELTA_STEP, RuleKind::GatedDelta),
        (&DELTA_STEP, RuleKind::Delta),
        (&GATED_STEP, RuleKind::Gated),
        (&LINEAR_STEP, RuleKind::Linear),
    ];

    for &(pattern, rule_kind) in rules {
        let candidates = body_session.find_matches(pattern, structural_opts)?;
        for matched in candidates {
            let Some(plan) =
                try_build_single_step_plan(body, &body_session, &matched, rule_kind, true, ctx)?
            else {
                continue;
            };
            // The matched step MUST cover the body's exact state input/output and y output,
            // and consume all body nodes (so no side-effects or extra math are dropped!).
            if plan.past_state != Some(body_s_in)
                || plan.s_out != body_s_out
                || plan.y_out != body_y_out
                || plan.nodes_to_remove.len() != body.num_nodes()
            {
                continue;
            }
            if plan.d_k != d_k
                || plan.d_v != d_v
                || plan.v_num_heads.unwrap_or(plan.kv_num_heads) != state_heads
            {
                continue;
            }

            // Map body scan inputs (q, k, v, optional decay, optional beta) back to outer Scan inputs.
            let map_body_input = |body_val: ValueId| -> Option<ValueId> {
                // Allow a body input directly or after a single Reshape/Unsqueeze
                // that only adds the T=1 axis (which Scan squeezed out).
                let mut cur = body_val;
                for _ in 0..3 {
                    if let Some(pos) = body.inputs()[1..].iter().position(|&id| id == cur) {
                        return Some(scan_in_ids[pos]);
                    }
                    let prod = body.value(cur).producer()?;
                    let n = body.node(prod);
                    if is_plain_default_node(n)
                        && matches!(n.op_type.as_str(), "Reshape" | "Unsqueeze")
                    {
                        cur = n.inputs().first().copied().flatten()?;
                    } else {
                        return None;
                    }
                }
                None
            };

            let (Some(outer_q), Some(outer_k), Some(outer_v)) = (
                map_body_input(plan.q),
                map_body_input(plan.k),
                map_body_input(plan.v),
            ) else {
                continue;
            };
            let outer_decay = match plan.decay {
                Some((d_val, _)) => match map_body_input(d_val) {
                    Some(v) => Some(v),
                    None => continue,
                },
                None => None,
            };
            let outer_beta = match plan.beta {
                Some((b_val, _)) => match map_body_input(b_val) {
                    Some(v) => Some(v),
                    None => continue,
                },
                None => None,
            };

            // Verify outer 3D packed shapes match LinearAttention opset 29 exactly.
            let q_last = graph
                .value(outer_q)
                .tensor_shape()
                .and_then(|s| s.get(2)?.as_static());
            let k_last = graph
                .value(outer_k)
                .tensor_shape()
                .and_then(|s| s.get(2)?.as_static());
            let v_last = graph
                .value(outer_v)
                .tensor_shape()
                .and_then(|s| s.get(2)?.as_static());
            if q_last != Some(plan.q_num_heads * d_k)
                || k_last != Some(plan.kv_num_heads * d_k)
                || v_last != Some(state_heads * d_v)
            {
                continue;
            }
            if let Some(d_outer) = outer_decay {
                let d_last = graph
                    .value(d_outer)
                    .tensor_shape()
                    .and_then(|s| s.get(2)?.as_static());
                if d_last != Some(state_heads) && d_last != Some(state_heads * d_k) {
                    continue;
                }
            }
            if let Some(b_outer) = outer_beta {
                let b_last = graph
                    .value(b_outer)
                    .tensor_shape()
                    .and_then(|s| s.get(2)?.as_static());
                if b_last != Some(state_heads) && b_last != Some(1) {
                    continue;
                }
            }
            if graph.value(*y_scan_out).dtype() != act_dtype
                || graph.value(*present_state_out).dtype() != state_dtype
            {
                continue;
            }
            let Some(outer_t) = outer_t else {
                continue;
            };
            let out_hidden = plan.output_heads * d_v;
            let Some(body_y_shape) = body.value(body_y_out).tensor_shape() else {
                continue;
            };
            let Some(outer_y_shape) = graph.value(*y_scan_out).tensor_shape() else {
                continue;
            };
            // Verify exact output rank/shape contract between Scan body output
            // and outer Scan output along scan_output_axes=[1].
            let output_layout = if body_y_shape.len() == 2
                && body_y_shape[1].as_static() == Some(out_hidden)
                && outer_y_shape.len() == 3
                && outer_y_shape[0] == outer_b
                && outer_y_shape[1] == outer_t
                && outer_y_shape[2].as_static() == Some(out_hidden)
            {
                ScanOutputLayout::Packed3D
            } else if body_y_shape.len() == 4
                && body_y_shape[1].as_static() == Some(plan.output_heads)
                && body_y_shape[2].as_static() == Some(1)
                && body_y_shape[3].as_static() == Some(d_v)
                && outer_y_shape.len() == 5
                && outer_y_shape[0] == outer_b
                && outer_y_shape[1] == outer_t
                && outer_y_shape[2].as_static() == Some(plan.output_heads)
                && outer_y_shape[3].as_static() == Some(1)
                && outer_y_shape[4].as_static() == Some(d_v)
            {
                // Preserve exact 5-D Scan output rank `[B, T, H_out, 1, d_v]`
                // using ONNX Reshape `0` dims so dynamic B/T work cleanly too.
                ScanOutputLayout::ReshapeTo(vec![0, 0, plan.output_heads as i64, 1, d_v as i64])
            } else if body_y_shape.len() == 3
                && body_y_shape[1].as_static() == Some(plan.output_heads)
                && body_y_shape[2].as_static() == Some(d_v)
                && outer_y_shape.len() == 4
                && outer_y_shape[0] == outer_b
                && outer_y_shape[1] == outer_t
                && outer_y_shape[2].as_static() == Some(plan.output_heads)
                && outer_y_shape[3].as_static() == Some(d_v)
            {
                ScanOutputLayout::ReshapeTo(vec![0, 0, plan.output_heads as i64, d_v as i64])
            } else {
                continue;
            };

            let mut inputs = vec![
                Some(outer_q),
                Some(outer_k),
                Some(outer_v),
                Some(past_state_in),
            ];
            if outer_decay.is_some() || outer_beta.is_some() {
                inputs.push(outer_decay);
            }
            if outer_beta.is_some() {
                inputs.push(outer_beta);
            }
            let mut attrs = HashMap::from([
                (
                    "q_num_heads".into(),
                    Attribute::Int(plan.q_num_heads as i64),
                ),
                (
                    "kv_num_heads".into(),
                    Attribute::Int(plan.kv_num_heads as i64),
                ),
                (
                    "update_rule".into(),
                    Attribute::String(plan.update_rule.as_str().into()),
                ),
                ("scale".into(), Attribute::Float(plan.scale)),
            ]);
            if let Some(vh) = plan.v_num_heads {
                attrs.insert("v_num_heads".into(), Attribute::Int(vh as i64));
            }
            return Ok(Some(PlannedScanLinearAttention {
                scan_id,
                inputs,
                y_scan_out: *y_scan_out,
                present_state_out: *present_state_out,
                attrs,
                outer_b,
                outer_t,
                out_hidden,
                act_dtype,
                output_layout,
            }));
        }
    }

    Ok(None)
}

// ─── Entry point ─────────────────────────────────────────────────────────────

pub(super) fn fuse_linear_attention(
    graph: &mut Graph,
    ctx: &PassContext,
    emitted: &mut HashSet<NodeId>,
) -> Result<bool> {
    let mut changed = false;

    // 1. Multi-step `Scan`-looped linear attention collapse.
    if fuse_scan_linear_attention(graph, ctx, emitted)? {
        changed = true;
    }

    // 2. Single-step (`T = 1`) recurrent linear attention updates in main graph.
    if !has_op(graph, "MatMul") || !has_op(graph, "Add") {
        return Ok(changed);
    }

    // Check most-specific patterns first (gated_delta -> delta -> gated -> linear).
    let structural_opts = MatchOptions {
        boundary: BoundaryPolicy::Structural,
        budget_scope: MatchBudgetScope::Root,
        ..Default::default()
    };
    let rules: &[(&Pattern, RuleKind)] = &[
        (&GATED_DELTA_STEP, RuleKind::GatedDelta),
        (&DELTA_STEP, RuleKind::Delta),
        (&GATED_STEP, RuleKind::Gated),
        (&LINEAR_STEP, RuleKind::Linear),
    ];

    for &(pattern, rule_kind) in rules {
        let plans = {
            let session = MatchSession::new(graph)?;
            let mut claimed = HashSet::new();
            let mut plans = Vec::new();
            for matched in session.find_matches(pattern, structural_opts)? {
                if matched.nodes().iter().any(|n| claimed.contains(n)) {
                    continue;
                }
                let Some(plan) =
                    try_build_single_step_plan(graph, &session, &matched, rule_kind, false, ctx)?
                else {
                    continue;
                };
                if plan.nodes_to_remove.iter().any(|n| claimed.contains(n)) {
                    continue;
                }
                claimed.extend(plan.nodes_to_remove.iter().copied());
                plans.push(plan);
            }
            plans
        };
        if apply_single_step_plans(graph, plans, emitted) {
            changed = true;
        }
    }

    Ok(changed)
}
