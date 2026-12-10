//! Keep row-major FP16 operands packed through narrow broadcast MatMul.

use onnx_runtime_ep_api::Result;
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, ValueId};

use super::builder::{Builder, Tensor, Value};

pub(super) struct Match {
    pub(super) left: ValueId,
    pub(super) right: ValueId,
    pub(super) views: [NodeId; 3],
    pub(super) relu: Option<(NodeId, ValueId)>,
}

impl Match {
    pub(super) fn recognize(graph: &Graph, matmul: &Node) -> Option<Self> {
        if !plain(matmul, "MatMul") || !matmul.attributes.is_empty() {
            return None;
        }
        let ([Some(left), Some(rhs)], [Some(output)]) =
            (matmul.inputs.as_slice(), matmul.outputs.as_slice())
        else {
            return None;
        };
        let shape = |id| super::graph::logical_shape(graph, id).ok();
        let [1, queries, heads, depth] = *shape(*left)?.as_slice() else {
            return None;
        };
        let [1, 1, rhs_depth, keys] = *shape(*rhs)?.as_slice() else {
            return None;
        };
        if !(1..=16).contains(&queries)
            || heads == 0
            || keys == 0
            || depth == 0
            || !depth.is_multiple_of(8)
            || rhs_depth != depth
            || shape(*output)?.as_slice() != [1, queries, heads, keys]
            || [left, rhs, output]
                .into_iter()
                .any(|&id| graph.value(id).dtype != DataType::Float32)
        {
            return None;
        }
        let expand = private_producer(graph, *rhs, matmul.id, 1, "Unsqueeze")?;
        let [Some(transposed), ..] = expand.inputs.as_slice() else {
            return None;
        };
        if shape(*transposed)?.as_slice() != [1, depth, keys] {
            return None;
        }
        // Moving a singleton across another singleton preserves the wire order.
        let transpose = private_producer(graph, *transposed, expand.id, 0, "Transpose")?;
        if transpose.attributes.len() != 1
            || transpose.attr("perm").and_then(|attr| attr.as_ints()) != Some(&[0, 2, 1])
        {
            return None;
        }
        let [Some(widened)] = transpose.inputs.as_slice() else {
            return None;
        };
        let cast = private_producer(graph, *widened, transpose.id, 0, "Cast")?;
        let [Some(right)] = cast.inputs.as_slice() else {
            return None;
        };
        if crate::cast::cast_target(cast, graph.effective_opset(cast)?) != Some(DataType::Float32)
            || graph.value(*right).dtype != DataType::Float16
            || shape(*right)?.as_slice() != [1, keys, depth]
            || shape(*widened)?.as_slice() != [1, keys, depth]
        {
            return None;
        }

        Some(Self {
            left: *left,
            right: *right,
            views: [cast.id, transpose.id, expand.id],
            relu: private_relu(graph, *output),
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
    if graph.outputs.contains(&input) {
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
        || graph.value(*output).dtype != DataType::Float32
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
    if graph.outputs.contains(&input) {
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
        || graph.value(*output).dtype != DataType::Float32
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
    if graph.outputs.contains(&input) {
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
    let onnx_runtime_ir::WeightRef::Inline(value) = graph.initializers.get(&id)? else {
        return None;
    };
    if value.dtype != DataType::Float32 || !value.dims.is_empty() {
        return None;
    }
    Some(f32::from_le_bytes(value.data.as_ref().try_into().ok()?))
}

// An invalid candidate's score is private to this Select, so its dot
// products can be omitted entirely. Keep the original BOOL producer.
pub(super) fn masked_scores(graph: &Graph, input: ValueId) -> Option<MaskedScores> {
    let div = sole_user(graph, input, 0)?;
    let ([Some(_), Some(scale)], [Some(scores)]) = (div.inputs.as_slice(), div.outputs.as_slice())
    else {
        return None;
    };
    if !plain(div, "Div") || !div.attributes.is_empty() || graph.effective_opset(div)? < 7 {
        return None;
    }
    let scale = immutable_f32(graph, *scale)?;
    if !(scale.is_finite() && scale > 0.) {
        return None;
    }
    let select = sole_user(graph, *scores, 1)?;
    let ([Some(mask), Some(_), Some(fill)], [Some(output)]) =
        (select.inputs.as_slice(), select.outputs.as_slice())
    else {
        return None;
    };
    if !plain(select, "Where")
        || !select.attributes.is_empty()
        || graph.effective_opset(select)? < 9
        || immutable_f32(graph, *fill)? != f32::NEG_INFINITY
        || graph.value(*mask).dtype != DataType::Bool
        || [scores, output]
            .into_iter()
            .any(|&id| graph.value(id).dtype != DataType::Float32)
    {
        return None;
    }
    let shape = super::graph::logical_shape(graph, input).ok()?;
    if [*mask, *scores, *output]
        .into_iter()
        .any(|id| super::graph::logical_shape(graph, id).ok().as_ref() != Some(&shape))
    {
        return None;
    }
    Some(MaskedScores {
        divide: div.id,
        select: select.id,
        mask: *mask,
        output: *output,
        scale,
    })
}

fn private_producer<'a>(
    graph: &'a Graph,
    output: ValueId,
    consumer: NodeId,
    slot: u32,
    op: &str,
) -> Option<&'a Node> {
    let producer = graph.node(graph.value(output).producer?);
    (plain(producer, op)
        && producer.outputs.as_slice() == [Some(output)]
        && !graph.outputs.contains(&output)
        && graph.uses(output).as_slice() == [(consumer, slot)])
    .then_some(producer)
}

pub(super) fn emit(
    builder: &mut Builder,
    left: &Value,
    right: &Value,
    output: Tensor,
    relu: bool,
    sum_heads: bool,
    mask: Option<(&Value, f32)>,
) -> Result<Value> {
    let [1, queries, heads, depth] = left.shape() else {
        return Err(super::invalid("packed broadcast MatMul requires batch one"));
    };
    let keys = output.shape()[3];
    let condition = if mask.is_some() {
        format!("key < {keys} && valid[lane / 8] != 0")
    } else {
        format!("key < {keys}")
    };
    let read_mask = if mask.is_some() {
        "int4 valid = args.mask.Read(query, 0, slice);"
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
      int4 words = args.right.Read(0, 0, key * ({depth} / 8) + channel / 2);
      int2 pair = (channel & 1) == 0 ? words.xy : words.zw;
      float4 k = ucl::Convert<float4>(ucl::Reinterpret<int2, half4>(pair));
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
        graph.initializers.insert(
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

        let pattern = Match::recognize(&graph, graph.node(matmul)).unwrap();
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
        assert!(
            Match::recognize(&graph, graph.node(matmul))
                .unwrap()
                .relu
                .is_none()
        );
        graph.set_outputs(vec![activated]);
        assert_eq!(
            Match::recognize(&graph, graph.node(matmul)).unwrap().relu,
            Some((NodeId(4), activated))
        );

        let reduced = graph.create_value(DataType::Float32, static_shape([1, 2, 9]));
        let sum_axes = graph.create_value(DataType::Int64, static_shape([1]));
        graph.initializers.insert(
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
            graph.initializers.insert(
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
        assert!(masked_scores(&graph, reduced).is_none());
        graph.set_outputs(vec![masked]);
        let match_mask = masked_scores(&graph, reduced).unwrap();
        assert_eq!(match_mask.output, masked);
        assert_eq!(match_mask.mask, mask);
        assert_eq!(match_mask.scale, 2.);

        graph.add_output(widened);
        assert!(Match::recognize(&graph, graph.node(matmul)).is_none());
    }
}
