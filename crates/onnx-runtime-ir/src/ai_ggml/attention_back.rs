use super::{arithmetic, emit_float_node, emit_node, glu_scalar, inline_constant, int64_vector};
use crate::{Attribute, DataType, Graph, Node, NodeId, ValueId};

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(q), Some(k), Some(v), Some(dy)], [Some(dq), Some(dk), Some(dv)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err("bind Q, K, transposed V, DY and three outputs DQ, DK, DV".into());
    };
    let causal = match (node.attributes.len(), node.attr("masked")) {
        (0, None) | (1, Some(Attribute::Int(0))) => false,
        (1, Some(Attribute::Int(1))) => true,
        _ => return Err("FlashAttnBack accepts only a masked attribute of 0 or 1".into()),
    };
    if [q, k, v, dy]
        .into_iter()
        .any(|&value| graph.value(value).dtype() != DataType::Float32)
    {
        return Err("FlashAttnBack requires FLOAT inputs".into());
    }
    let q_shape = arithmetic::shape(graph, *q, "Q")?;
    let k_shape = arithmetic::shape(graph, *k, "K")?;
    let (&[batch, heads, queries, depth], &[kv_batch, kv_heads, keys, kv_depth]) =
        (q_shape.as_slice(), k_shape.as_slice())
    else {
        return Err("FlashAttnBack requires rank-four Q and K".into());
    };
    let v_shape = [batch, kv_heads, depth, keys];
    if batch != kv_batch
        || depth != kv_depth
        || keys < queries
        || !heads.is_multiple_of(kv_heads)
        || arithmetic::shape(graph, *v, "V")? != v_shape
        || arithmetic::shape(graph, *dy, "DY")? != q_shape
    {
        return Err("FlashAttnBack needs matching batch and depth, DY shaped as Q, transposed V, K length at least Q length, and an integer query/KV head ratio".into());
    }
    arithmetic::validate_shape(vec![batch, heads, queries, keys], "attention scores")?;
    arithmetic::validate_shape(vec![batch, heads, keys, depth], "expanded K/V")?;
    for (output, shape) in [(*dq, q_shape.as_slice()), (*dk, &k_shape), (*dv, &v_shape)] {
        arithmetic::validate_output(graph, output, "FlashAttnBack", DataType::Float32, shape)?;
    }

    // Legacy ggml back groups query heads by head modulo the KV head count.
    let (expanded_k, expanded_v) = if heads == kv_heads {
        (*k, *v)
    } else {
        let indices = (0..heads)
            .map(|head| (head % kv_heads) as i64)
            .collect::<Vec<_>>();
        let indices = int64_vector(graph, &indices);
        let expand = |graph: &mut Graph, input| {
            emit_node(
                graph,
                "Gather",
                13,
                vec![Some(input), Some(indices)],
                DataType::Float32,
                [("axis", Attribute::Int(1))],
            )
        };
        (expand(graph, *k), expand(graph, *v))
    };
    let kt = transpose(graph, expanded_k);
    let scale = glu_scalar(graph, 1.0 / (depth as f32).sqrt());
    let scores = binary(graph, "MatMul", *q, kt);
    let scores = binary(graph, "Mul", scores, scale);
    let scores = if causal {
        let mask = (0..queries)
            .flat_map(|query| (0..keys).map(move |key| u8::from(key <= keys - queries + query)))
            .collect();
        let mask = inline_constant(graph, DataType::Bool, vec![queries, keys], mask);
        let negative_infinity = glu_scalar(graph, f32::NEG_INFINITY);
        emit_float_node(
            graph,
            "Where",
            16,
            vec![Some(mask), Some(scores), Some(negative_infinity)],
        )
    } else {
        scores
    };
    let probabilities = emit_node(
        graph,
        "Softmax",
        13,
        vec![Some(scores)],
        DataType::Float32,
        [("axis", Attribute::Int(-1))],
    );
    let dp = binary(graph, "MatMul", *dy, expanded_v);
    let products = binary(graph, "Mul", dp, probabilities);
    let sum = reduce(graph, products, -1, true);
    let centered = binary(graph, "Sub", dp, sum);
    let ds = binary(graph, "Mul", centered, probabilities);
    let ds = binary(graph, "Mul", ds, scale);

    let grad_q = binary(graph, "MatMul", ds, expanded_k);
    let dst = transpose(graph, ds);
    let grad_k = binary(graph, "MatMul", dst, *q);
    let dyt = transpose(graph, *dy);
    let grad_v = binary(graph, "MatMul", dyt, probabilities);

    let fold = |graph: &mut Graph, value, rows, columns| {
        if heads == kv_heads {
            return value;
        }
        let shape = int64_vector(
            graph,
            &[
                batch as i64,
                (heads / kv_heads) as i64,
                kv_heads as i64,
                (rows * columns) as i64,
            ],
        );
        let grouped = emit_float_node(graph, "Reshape", 14, vec![Some(value), Some(shape)]);
        let summed = reduce(graph, grouped, 1, false);
        let shape = int64_vector(
            graph,
            &[batch as i64, kv_heads as i64, rows as i64, columns as i64],
        );
        emit_float_node(graph, "Reshape", 14, vec![Some(summed), Some(shape)])
    };
    let grad_k = fold(graph, grad_k, keys, depth);
    let grad_v = fold(graph, grad_v, depth, keys);

    graph.insert_node(identity(*dq, grad_q));
    graph.insert_node(identity(*dk, grad_k));
    let mut result = identity(*dv, grad_v);
    result.name.clone_from(&node.name);
    Ok(result)
}

fn binary(graph: &mut Graph, op: &str, left: ValueId, right: ValueId) -> ValueId {
    let version = if op == "MatMul" { 13 } else { 14 };
    emit_float_node(graph, op, version, vec![Some(left), Some(right)])
}

fn transpose(graph: &mut Graph, value: ValueId) -> ValueId {
    emit_node(
        graph,
        "Transpose",
        13,
        vec![Some(value)],
        DataType::Float32,
        [("perm", Attribute::Ints(vec![0, 1, 3, 2]))],
    )
}

fn reduce(graph: &mut Graph, value: ValueId, axis: i64, keepdims: bool) -> ValueId {
    let axis = int64_vector(graph, &[axis]);
    emit_node(
        graph,
        "ReduceSum",
        13,
        vec![Some(value), Some(axis)],
        DataType::Float32,
        [("keepdims", Attribute::Int(i64::from(keepdims)))],
    )
}

fn identity(output: ValueId, value: ValueId) -> Node {
    let mut node = Node::new(NodeId(0), "Identity", vec![Some(value)], vec![output]);
    node.version = Some(13);
    node
}
