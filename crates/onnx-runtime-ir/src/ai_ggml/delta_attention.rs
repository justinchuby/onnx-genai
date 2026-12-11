use super::{emit_float_node, int64_vector};
use crate::{Attribute, DataType, Dim, Graph, Node, ValueId};

fn scratch(graph: &mut Graph) -> ValueId {
    let value = graph.create_value(DataType::Float32, vec![]);
    graph.mark_value_shape_unknown(value);
    value
}

pub(super) fn lower(
    graph: &mut Graph,
    wire: &Node,
    heads: i64,
    scale: f32,
    vector_gate: bool,
    snapshots: Option<i64>,
) -> Result<Node, String> {
    let [
        Some(q),
        Some(k),
        Some(v),
        Some(prior),
        Some(gate),
        Some(beta),
    ] = wire.inputs.as_slice()
    else {
        return Err("provide all six GatedDeltaNet inputs".into());
    };
    let [Some(y), Some(state)] = wire.outputs.as_slice() else {
        return Err("provide GatedDeltaNet Y and state outputs".into());
    };
    let shape = |id, rank| {
        graph
            .value(id)
            .tensor_shape()
            .filter(|s| s.len() == rank)
            .cloned()
    };
    let s = shape(*prior, 4).ok_or("declare GatedDeltaNet prior state shape [B,H,D,D]")?;
    let v_shape = shape(*v, 3).ok_or("declare GatedDeltaNet V shape [B,T,H*D]")?;
    let depth = s[2]
        .as_static()
        .and_then(|d| i64::try_from(d).ok())
        .filter(|&d| d > 0)
        .ok_or("declare a positive static GatedDeltaNet state depth")?;
    let heads_dim = Dim::Static(heads as usize);
    let matches = |a: Dim, b: Dim| a.as_static().zip(b.as_static()).is_none_or(|(a, b)| a == b);
    if !matches(s[1], heads_dim) || !matches(s[2], s[3]) || !matches(s[0], v_shape[0]) {
        return Err("GatedDeltaNet prior state must match V batch and have shape [B,H,D,D]".into());
    }
    let hidden = heads
        .checked_mul(depth)
        .ok_or("GatedDeltaNet num_heads times state depth exceeds INT64")?;
    if v_shape[2].as_static().is_some_and(|n| n != hidden as usize)
        || v_shape[1].as_static() == Some(0)
    {
        return Err("GatedDeltaNet V must have H*D components and at least one token".into());
    }
    for (port, name, tail) in [
        (
            *gate,
            "log_decay",
            if vector_gate {
                vec![heads_dim, s[2]]
            } else {
                vec![heads_dim]
            },
        ),
        (*beta, "beta", vec![heads_dim]),
    ] {
        let expected: Vec<_> = [v_shape[0], v_shape[1]].into_iter().chain(tail).collect();
        if let Some(actual) = graph.value(port).tensor_shape()
            && !actual.iter().zip(expected).all(|(&a, b)| matches(a, b))
        {
            return Err(format!(
                "GatedDeltaNet {name} dimensions must match V batch, tokens, heads and gate width"
            ));
        }
    }

    let gate = if vector_gate {
        let dims = int64_vector(graph, &[0, 0, hidden]);
        emit_float_node(graph, "Reshape", 14, vec![Some(*gate), Some(dims)])
    } else {
        *gate
    };
    let mut attention = Node::new(
        wire.id,
        "LinearAttention",
        vec![
            Some(*q),
            Some(*k),
            Some(*v),
            Some(*prior),
            Some(gate),
            Some(*beta),
        ],
        vec![*y, *state],
    );
    attention.version = Some(29);
    attention.name.clone_from(&wire.name);
    for name in ["q_num_heads", "kv_num_heads", "v_num_heads"] {
        attention
            .attributes
            .insert(name.into(), Attribute::Int(heads));
    }
    attention.attributes.extend([
        ("scale".into(), Attribute::Float(scale)),
        (
            "update_rule".into(),
            Attribute::String(b"gated_delta".to_vec()),
        ),
    ]);
    let Some(count) = snapshots else {
        return Ok(attention);
    };
    let final_state = scratch(graph);
    attention.outputs[1] = Some(final_state);
    let mut finish = if count == 1 {
        graph.insert_node(attention);
        let axes = int64_vector(graph, &[0]);
        Node::new(
            wire.id,
            "Unsqueeze",
            vec![Some(final_state), Some(axes)],
            vec![*state],
        )
    } else {
        let trajectory = scratch(graph);
        attention.outputs.push(Some(trajectory));
        graph.insert_node(attention);
        // LinearAttention produces oldest-first [B,T,H,K,V]. The wire
        // returns the newest requested states first as [T,B,H,K,V].
        let reversed = if let Some(tokens) = v_shape[1].as_static() {
            let indices = int64_vector(
                graph,
                &(0..tokens as i64)
                    .rev()
                    .take(count as usize)
                    .collect::<Vec<_>>(),
            );
            super::emit_node(
                graph,
                "Gather",
                13,
                vec![Some(trajectory), Some(indices)],
                DataType::Float32,
                [("axis", Attribute::Int(1))],
            )
        } else {
            let starts = int64_vector(graph, &[-1]);
            let ends = int64_vector(graph, &[-(count + 1)]);
            let axes = int64_vector(graph, &[1]);
            let steps = int64_vector(graph, &[-1]);
            emit_float_node(
                graph,
                "Slice",
                13,
                vec![
                    Some(trajectory),
                    Some(starts),
                    Some(ends),
                    Some(axes),
                    Some(steps),
                ],
            )
        };
        let mut transpose = Node::new(wire.id, "Transpose", vec![Some(reversed)], vec![*state]);
        transpose
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0, 2, 3, 4]));
        transpose
    };
    finish.name.clone_from(&wire.name);
    finish.version = Some(13);
    Ok(finish)
}
