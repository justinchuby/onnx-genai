//! Lower a split-half rotary layout with its original read order.

use std::sync::LazyLock;

use onnx_runtime_ir::pattern::{Match, MatchSession, Pattern};
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, ValueId};
use onnx_runtime_optimizer::recognition::{capture_node, capture_value};

use super::{
    Result,
    builder::{Builder, Tensor, Value},
    graph::{constant_i64, logical_shape},
    invalid,
    rewrite::{closed_options, compile_pattern, no_artifacts_or_overload},
};

static PARTIAL_ROPE: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(input, cos, sin, f_args:slots[2:*], a_args:slots[2:*], b_args:slots[2:*], t_args:slots[2:*], cos_ax, sin_ax) => {
            front = Slice(input, ...f_args)
            first = Slice(front, ...a_args)
            second = Slice(front, ...b_args)
            neg = Neg(second)
            swapped = Concat(neg, first)
            cos_u = Unsqueeze(cos, cos_ax)
            sin_u = Unsqueeze(sin, sin_ax)
            product = Mul(front, cos_u)
            cross = Mul(swapped, sin_u)
            rotated = Add(product, cross)
            tail = Slice(input, ...t_args)
            out = Concat(rotated, tail)
            return out
        }",
    )
});

static FULL_ROPE: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(input, cos, sin, f_args:slots[2:*], a_args:slots[2:*], b_args:slots[2:*], cos_ax, sin_ax) => {
            front = Slice(input, ...f_args)
            first = Slice(front, ...a_args)
            second = Slice(front, ...b_args)
            neg = Neg(second)
            swapped = Concat(neg, first)
            cos_u = Unsqueeze(cos, cos_ax)
            sin_u = Unsqueeze(sin, sin_ax)
            product = Mul(front, cos_u)
            cross = Mul(swapped, sin_u)
            out = Add(product, cross)
            return out
        }",
    )
});

pub(super) struct FusedRms {
    pub(super) scale: ValueId,
    pub(super) epsilon: f32,
}

pub(super) struct RotaryLayout {
    pub(super) input: ValueId,
    pub(super) cos: ValueId,
    pub(super) sin: ValueId,
    pub(super) output: ValueId,
    pub(super) rms: Option<FusedRms>,
    pub(super) rotary: usize,
    pub(super) removed: Vec<NodeId>,
}

pub(super) fn recognize(
    graph: &Graph,
    root: &Node,
    matcher: &MatchSession<'_>,
    allow_rms: bool,
) -> Option<RotaryLayout> {
    if !root.is_default_domain() {
        return None;
    }
    let (pattern, has_tail) = match root.op_type.as_str() {
        "Concat" => (&*PARTIAL_ROPE, true),
        "Add" => (&*FULL_ROPE, false),
        _ => return None,
    };
    let mut found = None;
    let _ = matcher.visit_at(pattern, root.id, closed_options(), |matched| {
        if let Some(layout) = validate_rope_match(graph, &matched, has_tail, allow_rms) {
            found = Some(layout);
            return Ok(false);
        }
        Ok(true)
    });
    found
}

fn validate_rope_match(
    graph: &Graph,
    matched: &Match<'_>,
    has_tail: bool,
    allow_rms: bool,
) -> Option<RotaryLayout> {
    if !no_artifacts_or_overload(graph, matched) {
        return None;
    }
    let producer = |id| graph.value(id).producer().and_then(|id| graph.try_node(id));
    let plain = |node: &Node| node.is_default_domain() && node.attributes.is_empty();
    let concat_last = |node: &Node| {
        node.is_default_domain()
            && node.attributes.len() == 1
            && node.attr("axis").and_then(|a| a.as_int()) == Some(-1)
    };
    let slice_bounds = |name: &str| -> Option<(usize, usize)> {
        let node = graph.node(capture_node(matched, name).ok()?);
        if !crate::slice::is_slice(node, graph.effective_opset(node)?)
            || !node.attributes.is_empty()
            || node.inputs.len() != 4
            || constant_i64(graph, node, 3).ok()?.as_slice() != [-1]
        {
            return None;
        }
        let [start] = *constant_i64(graph, node, 1).ok()?.as_slice() else {
            return None;
        };
        let [end] = *constant_i64(graph, node, 2).ok()?.as_slice() else {
            return None;
        };
        Some((usize::try_from(start).ok()?, usize::try_from(end).ok()?))
    };
    for name in ["neg", "cos_u", "sin_u", "product", "cross"] {
        if !plain(graph.node(capture_node(matched, name).ok()?)) {
            return None;
        }
    }
    if !concat_last(graph.node(capture_node(matched, "swapped").ok()?)) {
        return None;
    }
    if has_tail {
        if !plain(graph.node(capture_node(matched, "rotated").ok()?))
            || !concat_last(graph.node(capture_node(matched, "out").ok()?))
        {
            return None;
        }
    } else if !plain(graph.node(capture_node(matched, "out").ok()?)) {
        return None;
    }
    if constant_i64(graph, graph.node(capture_node(matched, "cos_u").ok()?), 1)
        .ok()?
        .as_slice()
        != [2]
        || constant_i64(graph, graph.node(capture_node(matched, "sin_u").ok()?), 1)
            .ok()?
            .as_slice()
            != [2]
    {
        return None;
    }
    let (0, rotary) = slice_bounds("front")? else {
        return None;
    };
    let (0, mid) = slice_bounds("first")? else {
        return None;
    };
    let (start, end) = slice_bounds("second")?;
    if start != mid
        || end != rotary
        || mid.checked_mul(2)? != rotary
        || mid == 0
        || !mid.is_multiple_of(4)
    {
        return None;
    }
    let input = capture_value(matched, "input").ok()?;
    let cos = capture_value(matched, "cos").ok()?;
    let sin = capture_value(matched, "sin").ok()?;
    let output = capture_value(matched, "out").ok()?;
    let [1, rows, heads, width] = *logical_shape(graph, input).ok()?.as_slice() else {
        return None;
    };
    if rows == 0
        || heads == 0
        || rotary > width
        || !width.is_multiple_of(4)
        || logical_shape(graph, output).ok()? != [1, rows, heads, width]
        || [cos, sin]
            .into_iter()
            .any(|x| logical_shape(graph, x).ok().as_deref() != Some(&[1, rows, rotary]))
        || [input, cos, sin, output]
            .into_iter()
            .any(|x| graph.value(x).dtype() != DataType::Float32)
    {
        return None;
    }
    if has_tail {
        let (tail_start, tail_end) = slice_bounds("tail")?;
        if tail_start != rotary || tail_end != width {
            return None;
        }
    } else if rotary != width {
        return None;
    }
    let mut removed = matched.nodes().to_vec();
    // Fuse a private preceding `RMSNormalization` (e.g. QSA Q/K RMSNorm ->
    // optional Reshape/no-op Transpose -> RoPE) when width <= 256 so one 32-lane
    // simdgroup normalizes and rotates each head in registers + 1 KB threadgroup
    // scratch without round-tripping through DRAM.
    let mut final_input = input;
    let mut fused_rms = None;
    if allow_rms
        && rows == 1
        && width <= 256
        && !graph.outputs().contains(&input)
        && !graph.value(input).is_graph_input()
        && graph
            .uses(input)
            .iter()
            .all(|&(consumer, _)| removed.contains(&consumer))
    {
        // Unwrap optional private Reshape / no-op Transpose([0,2,1,3]) between RMSNorm and RoPE.
        let mut cur_val = input;
        let mut mid_nodes = Vec::new();
        for _ in 0..2 {
            let Some(p) = producer(cur_val) else { break };
            if !p.is_default_domain() || !p.overload.is_empty() || p.has_runtime_artifact() {
                break;
            }
            if p.op_type == "Reshape"
                && let [Some(src), Some(sh)] = p.inputs.as_slice()
                && graph.is_constant_initializer(*sh)
                && !graph.outputs().contains(src)
                && !graph.value(*src).is_graph_input()
                && graph.uses(*src).as_slice() == [(p.id, 0)]
                && graph.value(*src).dtype() == DataType::Float32
                && logical_shape(graph, *src)
                    .ok()
                    .and_then(|s| s.last().copied())
                    == Some(width)
            {
                mid_nodes.push(p.id);
                cur_val = *src;
            } else if p.op_type == "Transpose"
                && p.attr("perm").and_then(|v| v.as_ints()) == Some(&[0, 2, 1, 3])
                && let [Some(src)] = p.inputs.as_slice()
                && !graph.outputs().contains(src)
                && !graph.value(*src).is_graph_input()
                && graph.uses(*src).as_slice() == [(p.id, 0)]
                && matches!(
                    logical_shape(graph, *src).ok().as_deref(),
                    Some([1, _, 1, w] | [1, 1, _, w]) if *w == width
                )
            {
                mid_nodes.push(p.id);
                cur_val = *src;
            } else {
                break;
            }
        }
        if let Some(norm) = producer(cur_val)
            && norm.is_default_domain()
            && norm.op_type == "RMSNormalization"
            && norm.overload.is_empty()
            && !norm.has_runtime_artifact()
            && let [Some(rms_in), Some(rms_scale)] = norm.inputs.as_slice()
            && let Ok(rms_in_shape) = logical_shape(graph, *rms_in)
            && let Ok(rms_scale_shape) = logical_shape(graph, *rms_scale)
            && let Some(spec) = crate::layer_normalization::Spec::rms(
                norm,
                graph.effective_opset(norm).unwrap_or(0),
                rms_in_shape.len(),
            )
            && graph.value(*rms_in).dtype() == DataType::Float32
            && graph.value(*rms_scale).dtype() == DataType::Float32
            && rms_in_shape.last().copied() == Some(width)
            && onnx_runtime_ir::checked_numel(&rms_in_shape) == Some(heads * width)
            && rms_scale_shape.last().copied() == Some(width)
            && onnx_runtime_ir::checked_numel(&rms_scale_shape) == Some(width)
        {
            removed.extend(mid_nodes);
            removed.push(norm.id);
            final_input = *rms_in;
            // Also unwrap up to 2 private Reshapes on `rms_in` (e.g. [1,1,512]->[1,1,2,256]->[1,1,2,1,256]).
            let mut consumer_id = norm.id;
            for _ in 0..2 {
                if !graph.outputs().contains(&final_input)
                    && !graph.value(final_input).is_graph_input()
                    && graph.uses(final_input).as_slice() == [(consumer_id, 0)]
                    && let Some(rsh) = producer(final_input)
                    && rsh.is_default_domain()
                    && rsh.op_type == "Reshape"
                    && rsh.overload.is_empty()
                    && !rsh.has_runtime_artifact()
                    && let [Some(raw_in), Some(sh)] = rsh.inputs.as_slice()
                    && graph.is_constant_initializer(*sh)
                    && graph.value(*raw_in).dtype() == DataType::Float32
                    && let Ok(raw_shape) = logical_shape(graph, *raw_in)
                    && onnx_runtime_ir::checked_numel(&raw_shape) == Some(heads * width)
                    && matches!(
                        raw_shape.as_slice(),
                        [1, 1, total] if *total == heads * width
                    ) | matches!(
                        raw_shape.as_slice(),
                        [1, 1, h, w] if *h == heads && *w == width
                    )
                {
                    removed.push(rsh.id);
                    consumer_id = rsh.id;
                    final_input = *raw_in;
                } else {
                    break;
                }
            }
            fused_rms = Some(FusedRms {
                scale: *rms_scale,
                epsilon: spec.epsilon_value(),
            });
        }
    }
    Some(RotaryLayout {
        input: final_input,
        cos,
        sin,
        output,
        rms: fused_rms,
        rotary,
        removed,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit(
    builder: &mut Builder,
    layout: &RotaryLayout,
    input: &Value,
    cos: &Value,
    sin: &Value,
    rms_scale: Option<&Value>,
    output: Tensor,
    subgroup: bool,
) -> Result<Value> {
    let [1, rows, heads, width] = output.shape() else {
        return Err(invalid("rotary layout requires batch one"));
    };
    let rotating = layout.rotary / 4;
    let half = rotating / 2;
    if let (Some(rms), Some(scale)) = (&layout.rms, rms_scale) {
        if !subgroup
            || rows != 1
            || width > 256
            || width % 4 != 0
            || !builder.supports_x_workgroup(32)?
        {
            return Err(invalid(
                "fused RMS+rotary requires subgroup support and single-row width <= 256",
            ));
        }
        let slices = width / 4;
        let stored = input.storage_view()?;
        let flat_in = heads
            .checked_mul(width)
            .is_some_and(|total| stored.shape() == [1, 1, 1, total]);
        let height_heads_in = !flat_in && stored.shape() == [1, heads, 1, width];
        let width_heads_in = !flat_in && !height_heads_in && stored.shape() == [1, 1, heads, width];
        let input_port = if flat_in || height_heads_in || width_heads_in {
            stored
        } else {
            builder.reshape(input, [1, 1, heads, width])?
        };
        let read_in = |idx: &str| {
            if flat_in {
                format!("args.input.Read(0, 0, head * {slices} + ({idx}))")
            } else if height_heads_in {
                format!("args.input.Read(0, head, {idx})")
            } else {
                format!("args.input.Read(head, 0, {idx})")
            }
        };
        let scale_wire = builder.reshape(scale, [1, 1, 1, width])?;
        let r0 = read_in("lane");
        let r1 = read_in("lane + 32");
        let eps_bits = rms.epsilon.to_bits();
        let code = format!(
            r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 norm_sh[{slices}];
  int lane = ucl::GetLocalId<0>();
  int head = ucl::GetGlobalId<1>();
  if (head >= {heads}) return;
  float4 v0 = lane < {slices} ? {r0} : float4(0.0f);
  float4 v1 = lane + 32 < {slices} ? {r1} : float4(0.0f);
  float total = ucl::SubGroupReduceAdd(dot(v0, v0) + dot(v1, v1));
  float rms = sqrt(total / float({width}) + ucl::Reinterpret<uint, float>({eps_bits}u));
  if (lane < {slices}) {{
    norm_sh[lane] = (v0 / float4(rms)) * args.scale.Read(0, 0, lane);
  }}
  if (lane + 32 < {slices}) {{
    norm_sh[lane + 32] = (v1 / float4(rms)) * args.scale.Read(0, 0, lane + 32);
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < {slices}) {{
    float4 res = norm_sh[lane];
    if (lane < {rotating}) {{
      int other = (lane + {half}) % {rotating};
      float4 rotated = norm_sh[other];
      if (lane < {half}) rotated = -rotated;
      res = res * args.cos.Read(0, 0, lane) + rotated * args.sin.Read(0, 0, lane);
    }}
    args.output.Write(res, head, 0, lane);
  }}
  if (lane + 32 < {slices}) {{
    int s = lane + 32;
    float4 res = norm_sh[s];
    if (s < {rotating}) {{
      int other = (s + {half}) % {rotating};
      float4 rotated = norm_sh[other];
      if (s < {half}) rotated = -rotated;
      res = res * args.cos.Read(0, 0, s) + rotated * args.sin.Read(0, 0, s);
    }}
    args.output.Write(res, head, 0, s);
  }}
}}
"#
        );
        // SAFETY: one 32-lane simdgroup per head covers all <= 64 float4 slices.
        let mut result = unsafe {
            builder.shader(
                &code,
                &[
                    (c"input", &input_port),
                    (c"scale", &scale_wire),
                    (c"cos", cos),
                    (c"sin", sin),
                ],
                &[(c"output", output)],
                Some([32, heads as u32, 1]),
                Some([32, 1, 1]),
            )
        }?;
        return Ok(result.remove(0));
    }
    let code = format!(
        r#"
MAIN_FUNCTION($0) {{
  int head = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (head >= args.output.Width() || row >= args.output.Height() || slice >= args.output.Slices()) return;
  float4 result = args.input.Read(head, row, slice);
  if (slice < {rotating}) {{
    int other = (slice + {half}) % {rotating};
    float4 rotated = args.input.Read(head, row, other);
    if (slice < {half}) rotated = -rotated;
    float4 c = args.cos.Read(row, 0, slice);
    float4 s = args.sin.Read(row, 0, slice);
    result = result * c + rotated * s;
  }}
  args.output.Write(result, head, row, slice);
}}
"#
    );

    // SAFETY: the match bounds both rotary halves and the coefficient rows.
    // Each invocation writes one output vector.
    let mut result = unsafe {
        builder.shader(
            &code,
            &[(c"input", input), (c"cos", cos), (c"sin", sin)],
            &[(c"output", output)],
            Some([heads as u32, rows as u32, width as u32 / 4]),
            None,
        )
    }?;
    Ok(result.remove(0))
}

/// Fuse two single-row `RMSNorm + RoPE` layouts sharing the exact same
/// `(cos, sin)` and `(width, rotary)` (e.g. QSA Q `16` heads + K `2` heads)
/// into one `(heads_a + heads_b)`-workgroup shader (`-10` dispatches).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_pair(
    builder: &mut Builder,
    layout_a: &RotaryLayout,
    layout_b: &RotaryLayout,
    input_a: &Value,
    input_b: &Value,
    scale_a: &Value,
    scale_b: &Value,
    cos: &Value,
    sin: &Value,
    output_a: Tensor,
    output_b: Tensor,
    subgroup: bool,
) -> Result<(Value, Value)> {
    let [1, 1, heads_a, width] = output_a.shape() else {
        return Err(invalid(
            "paired RMS+rotary requires single-row batch-1 output A",
        ));
    };
    let [1, 1, heads_b, width_b] = output_b.shape() else {
        return Err(invalid(
            "paired RMS+rotary requires single-row batch-1 output B",
        ));
    };
    let (Some(rms_a), Some(rms_b)) = (&layout_a.rms, &layout_b.rms) else {
        return Err(invalid(
            "paired RMS+rotary requires fused RMS on both layouts",
        ));
    };
    if !subgroup
        || width != width_b
        || layout_a.rotary != layout_b.rotary
        || width > 256
        || width % 4 != 0
        || !builder.supports_x_workgroup(32)?
    {
        return Err(invalid("paired RMS+rotary geometry mismatch"));
    }
    let slices = width / 4;
    let rotating = layout_a.rotary / 4;
    let half = rotating / 2;
    let total_heads = heads_a + heads_b;

    let bind_in = |builder: &mut Builder,
                   input: &Value,
                   heads: i32,
                   port: &str,
                   head_expr: &str|
     -> Result<(Value, String, String)> {
        let stored = input.storage_view()?;
        let flat = heads
            .checked_mul(width)
            .is_some_and(|total| stored.shape() == [1, 1, 1, total]);
        let height_h = !flat && stored.shape() == [1, heads, 1, width];
        let width_h = !flat && !height_h && stored.shape() == [1, 1, heads, width];
        let val = if flat || height_h || width_h {
            stored
        } else {
            builder.reshape(input, [1, 1, heads, width])?
        };
        let mk = |idx: &str| {
            if flat {
                format!("args.{port}.Read(0, 0, ({head_expr}) * {slices} + ({idx}))")
            } else if height_h {
                format!("args.{port}.Read(0, {head_expr}, {idx})")
            } else {
                format!("args.{port}.Read({head_expr}, 0, {idx})")
            }
        };
        Ok((val, mk("lane"), mk("lane + 32")))
    };
    let (in_a, ra0, ra1) = bind_in(builder, input_a, heads_a, "input_a", "head")?;
    let (in_b, rb0, rb1) = bind_in(builder, input_b, heads_b, "input_b", "hb")?;
    let sc_a = builder.reshape(scale_a, [1, 1, 1, width])?;
    let sc_b = builder.reshape(scale_b, [1, 1, 1, width])?;
    let eps_a = rms_a.epsilon.to_bits();
    let eps_b = rms_b.epsilon.to_bits();
    let code = format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 norm_sh[{slices}];
  int lane = ucl::GetLocalId<0>();
  int head = ucl::GetGlobalId<1>();
  if (head >= {total_heads}) return;
  bool is_b = head >= {heads_a};
  int hb = head - {heads_a};
  float4 v0 = float4(0.0f);
  float4 v1 = float4(0.0f);
  if (!is_b) {{
    if (lane < {slices}) v0 = {ra0};
    if (lane + 32 < {slices}) v1 = {ra1};
  }} else {{
    if (lane < {slices}) v0 = {rb0};
    if (lane + 32 < {slices}) v1 = {rb1};
  }}
  float total = ucl::SubGroupReduceAdd(dot(v0, v0) + dot(v1, v1));
  float eps = is_b ? ucl::Reinterpret<uint, float>({eps_b}u) : ucl::Reinterpret<uint, float>({eps_a}u);
  float rms = sqrt(total / float({width}) + eps);
  if (lane < {slices}) {{
    float4 sc = is_b ? args.scale_b.Read(0, 0, lane) : args.scale_a.Read(0, 0, lane);
    norm_sh[lane] = (v0 / float4(rms)) * sc;
  }}
  if (lane + 32 < {slices}) {{
    float4 sc = is_b ? args.scale_b.Read(0, 0, lane + 32) : args.scale_a.Read(0, 0, lane + 32);
    norm_sh[lane + 32] = (v1 / float4(rms)) * sc;
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < {slices}) {{
    float4 res = norm_sh[lane];
    if (lane < {rotating}) {{
      int other = (lane + {half}) % {rotating};
      float4 rotated = norm_sh[other];
      if (lane < {half}) rotated = -rotated;
      res = res * args.cos.Read(0, 0, lane) + rotated * args.sin.Read(0, 0, lane);
    }}
    if (!is_b) args.output_a.Write(res, head, 0, lane);
    else args.output_b.Write(res, hb, 0, lane);
  }}
  if (lane + 32 < {slices}) {{
    int s = lane + 32;
    float4 res = norm_sh[s];
    if (s < {rotating}) {{
      int other = (s + {half}) % {rotating};
      float4 rotated = norm_sh[other];
      if (s < {half}) rotated = -rotated;
      res = res * args.cos.Read(0, 0, s) + rotated * args.sin.Read(0, 0, s);
    }}
    if (!is_b) args.output_a.Write(res, head, 0, s);
    else args.output_b.Write(res, hb, 0, s);
  }}
}}
"#
    );
    // SAFETY: one 32-lane simdgroup per head covers all <= 64 slices across both outputs.
    let mut res = unsafe {
        builder.shader(
            &code,
            &[
                (c"input_a", &in_a),
                (c"input_b", &in_b),
                (c"scale_a", &sc_a),
                (c"scale_b", &sc_b),
                (c"cos", cos),
                (c"sin", sin),
            ],
            &[(c"output_a", output_a), (c"output_b", output_b)],
            Some([32, total_heads as u32, 1]),
            Some([32, 1, 1]),
        )
    }?;
    let ob = res.pop().expect("paired rotary output B");
    let oa = res.pop().expect("paired rotary output A");
    Ok((oa, ob))
}
