//! Lower a split-half rotary layout with its original read order.

use onnx_runtime_ir::pattern::MatchSession;
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, ValueId};

use super::{
    Result,
    builder::{Builder, Tensor, Value},
    graph::{constant_i64, logical_shape},
    invalid,
};

pub(super) struct RotaryLayout {
    pub(super) input: ValueId,
    pub(super) cos: ValueId,
    pub(super) sin: ValueId,
    pub(super) output: ValueId,
    rotary: usize,
    pub(super) removed: Vec<NodeId>,
}

pub(super) fn recognize(
    graph: &Graph,
    root: &Node,
    matcher: &MatchSession,
) -> Option<RotaryLayout> {
    let producer = |id| graph.value(id).producer.and_then(|id| graph.try_node(id));
    let plain = |node: &Node, op: &str| {
        node.is_default_domain()
            && node.op_type == op
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && node.attributes.is_empty()
    };
    let concat = |node: &Node| {
        node.is_default_domain()
            && node.op_type == "Concat"
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && node.attributes.len() == 1
            && node.attr("axis").and_then(|a| a.as_int()) == Some(-1)
    };
    let slice = |id| {
        let node = producer(id)?;
        if !crate::slice::is_slice(node, graph.effective_opset(node)?)
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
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
        Some((
            node.id,
            node.inputs[0]?,
            usize::try_from(start).ok()?,
            usize::try_from(end).ok()?,
        ))
    };
    let [Some(output)] = root.outputs.as_slice() else {
        return None;
    };
    let (add, tail) = if concat(root) {
        let [Some(rotated), Some(tail)] = root.inputs.as_slice() else {
            return None;
        };
        (producer(*rotated)?, Some(*tail))
    } else {
        (root, None)
    };
    if !plain(add, "Add") {
        return None;
    }
    let [Some(a), Some(b)] = add.inputs.as_slice() else {
        return None;
    };
    let product = producer(*a)?;
    let cross = producer(*b)?;
    if !plain(product, "Mul") || !plain(cross, "Mul") {
        return None;
    }
    let [Some(front), Some(cos)] = product.inputs.as_slice() else {
        return None;
    };
    let [Some(swapped), Some(sin)] = cross.inputs.as_slice() else {
        return None;
    };
    let (front_node, input, 0, rotary) = slice(*front)? else {
        return None;
    };
    let permutation = producer(*swapped)?;
    if !concat(permutation) {
        return None;
    }
    let [Some(negative), Some(first)] = permutation.inputs.as_slice() else {
        return None;
    };
    let neg = producer(*negative)?;
    if !plain(neg, "Neg") {
        return None;
    }
    let [Some(second)] = neg.inputs.as_slice() else {
        return None;
    };
    let (first_node, first_input, 0, mid) = slice(*first)? else {
        return None;
    };
    let (second_node, second_input, start, end) = slice(*second)?;
    if first_input != *front
        || second_input != *front
        || start != mid
        || end != rotary
        || mid.checked_mul(2)? != rotary
        || mid == 0
        || !mid.is_multiple_of(4)
    {
        return None;
    }
    let unbroadcast = |id| {
        let node = producer(id)?;
        let [Some(input), Some(_)] = node.inputs.as_slice() else {
            return None;
        };
        (plain(node, "Unsqueeze") && constant_i64(graph, node, 1).ok()?.as_slice() == [2])
            .then_some((node.id, *input))
    };
    let (cos_node, cos) = unbroadcast(*cos)?;
    let (sin_node, sin) = unbroadcast(*sin)?;
    let [1, rows, heads, width] = *logical_shape(graph, input).ok()?.as_slice() else {
        return None;
    };
    if rows == 0
        || heads == 0
        || rotary > width
        || !width.is_multiple_of(4)
        || logical_shape(graph, *output).ok()? != [1, rows, heads, width]
        || [cos, sin]
            .into_iter()
            .any(|x| logical_shape(graph, x).ok().as_deref() != Some(&[1, rows, rotary]))
        || [input, cos, sin, *output]
            .into_iter()
            .any(|x| graph.value(x).dtype != DataType::Float32)
    {
        return None;
    }
    let mut removed = vec![
        front_node,
        first_node,
        second_node,
        neg.id,
        permutation.id,
        cos_node,
        sin_node,
        product.id,
        cross.id,
    ];
    if let Some(tail) = tail {
        let (tail_node, source, start, end) = slice(tail)?;
        if source != input || start != rotary || end != width {
            return None;
        }
        removed.extend([tail_node, add.id]);
    } else if rotary != width {
        return None;
    }
    removed.push(root.id);
    if matcher.first_escaping_use(&removed, &[*output]).is_some() {
        return None;
    }
    Some(RotaryLayout {
        input,
        cos,
        sin,
        output: *output,
        rotary,
        removed,
    })
}

pub(super) fn emit(
    builder: &mut Builder,
    layout: &RotaryLayout,
    input: &Value,
    cos: &Value,
    sin: &Value,
    output: Tensor,
) -> Result<Value> {
    let [1, rows, heads, width] = output.shape() else {
        return Err(invalid("rotary layout requires batch one"));
    };
    let rotating = layout.rotary / 4;
    let half = rotating / 2;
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
