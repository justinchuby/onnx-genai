use super::{emit_float_node, emit_node, glu_scalar, int64_vector};
use crate::{Attribute, DataType, Dim, Graph, Node, NodeId, ValueId};

fn binary(graph: &mut Graph, op: &str, a: ValueId, b: ValueId) -> ValueId {
    emit_float_node(graph, op, 14, vec![Some(a), Some(b)])
}

fn expand(graph: &mut Graph, x: ValueId, axis: i64) -> ValueId {
    let axes = int64_vector(graph, &[axis]);
    emit_float_node(graph, "Unsqueeze", 13, vec![Some(x), Some(axes)])
}

fn sum_keys(graph: &mut Graph, x: ValueId) -> ValueId {
    let axis = int64_vector(graph, &[2]);
    emit_node(
        graph,
        "ReduceSum",
        13,
        vec![Some(x), Some(axis)],
        DataType::Float32,
        [("keepdims", Attribute::Int(0))],
    )
}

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

    let reshape = int64_vector(graph, &[0, 0, heads, depth]);
    let [q, k, v] =
        [*q, *k, *v].map(|x| emit_float_node(graph, "Reshape", 14, vec![Some(x), Some(reshape)]));
    let mut body = Graph::new();
    body.opset_imports.insert(String::new(), 18);
    let batch = match v_shape[0] {
        Dim::Static(n) => Dim::Static(n),
        Dim::Symbolic(_) => Dim::Symbolic(body.create_symbol(None)),
    };
    let d = Dim::Static(depth as usize);
    let mut input = |name, dims| {
        let value = body.create_named_value(name, DataType::Float32, dims);
        body.add_input(value);
        value
    };
    let prior_body = input("prior", vec![batch, heads_dim, d, d]);
    let q_body = input("q", vec![batch, heads_dim, d]);
    let k_body = input("k", vec![batch, heads_dim, d]);
    let v_body = input("v", vec![batch, heads_dim, d]);
    let g_body = input(
        "log_decay",
        if vector_gate {
            vec![batch, heads_dim, d]
        } else {
            vec![batch, heads_dim]
        },
    );
    let beta_body = input("beta", vec![batch, heads_dim]);
    let gate_body = emit_float_node(&mut body, "Exp", 13, vec![Some(g_body)]);
    let gate_body = if vector_gate {
        gate_body
    } else {
        expand(&mut body, gate_body, -1)
    };
    let gate_body = expand(&mut body, gate_body, -1);
    let k_body = expand(&mut body, k_body, -1);
    let q_body = expand(&mut body, q_body, -1);
    let beta_body = expand(&mut body, beta_body, -1);
    let decayed = binary(&mut body, "Mul", prior_body, gate_body);
    let prediction = binary(&mut body, "Mul", decayed, k_body);
    let prediction = sum_keys(&mut body, prediction);
    let error = binary(&mut body, "Sub", v_body, prediction);
    let delta = binary(&mut body, "Mul", beta_body, error);
    let delta = expand(&mut body, delta, 2);
    let correction = binary(&mut body, "Mul", k_body, delta);
    let present = binary(&mut body, "Add", decayed, correction);
    let attended = binary(&mut body, "Mul", present, q_body);
    let attended = sum_keys(&mut body, attended);
    let scale = glu_scalar(&mut body, scale);
    let attended = binary(&mut body, "Mul", attended, scale);
    body.add_output(present);
    body.add_output(attended);

    let final_state = if snapshots.is_some() {
        scratch(graph)
    } else {
        *state
    };
    let scan_y = scratch(graph);
    let mut outputs = vec![final_state, scan_y];
    let trace = if snapshots.is_some_and(|k| k > 1) {
        let snapshot = emit_float_node(&mut body, "Identity", 16, vec![Some(present)]);
        body.add_output(snapshot);
        let trace = scratch(graph);
        outputs.push(trace);
        Some(trace)
    } else {
        None
    };
    let mut scan = Node::new(
        NodeId(0),
        "Scan",
        [*prior, q, k, v, *gate, *beta]
            .into_iter()
            .map(Some)
            .collect(),
        outputs,
    );
    scan.version = Some(18);
    scan.attributes
        .insert("num_scan_inputs".into(), Attribute::Int(5));
    scan.attributes
        .insert("scan_input_axes".into(), Attribute::Ints(vec![1; 5]));
    scan.attributes.insert(
        "scan_output_axes".into(),
        Attribute::Ints(if trace.is_some() { vec![1, 0] } else { vec![1] }),
    );
    if trace.is_some() {
        scan.attributes
            .insert("scan_output_directions".into(), Attribute::Ints(vec![0, 1]));
    }
    let scan = graph.insert_node(scan);
    graph.subgraphs.insert((scan, "body".into()), body);

    let flat_shape = int64_vector(graph, &[0, 0, hidden]);
    let mut finish = Node::new(
        wire.id,
        "Reshape",
        vec![Some(scan_y), Some(flat_shape)],
        vec![*y],
    );
    finish.version = Some(14);
    if let Some(count) = snapshots {
        graph.insert_node(finish);
        let (op, inputs) = match (trace, v_shape[1].as_static()) {
            (Some(trace), Some(tokens)) => {
                let positions = int64_vector(
                    graph,
                    &(0..(count as usize).min(tokens))
                        .map(|i| i as i64)
                        .collect::<Vec<_>>(),
                );
                ("Gather", vec![Some(trace), Some(positions)])
            }
            (Some(trace), None) => {
                let start = int64_vector(graph, &[0]);
                let end = int64_vector(graph, &[count]);
                ("Slice", vec![Some(trace), Some(start), Some(end)])
            }
            (None, _) => {
                let axis = int64_vector(graph, &[0]);
                ("Unsqueeze", vec![Some(final_state), Some(axis)])
            }
        };
        finish = Node::new(wire.id, op, inputs, vec![*state]);
        finish.version = Some(13);
    }
    finish.name.clone_from(&wire.name);
    Ok(finish)
}
