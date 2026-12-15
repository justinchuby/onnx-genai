use super::{
    GATED_LINEAR_ATTN, RWKV_WKV6, RWKV_WKV7, emit_float_node, emit_node, glu_scalar, int64_vector,
};
use crate::{Attribute, DataType, Dim, Graph, Node, ValueId};

enum Rule {
    Wkv6 { bonus: ValueId },
    Wkv7 { a: ValueId, b: ValueId },
    GatedLinear { scale: f32 },
}

fn emit(graph: &mut Graph, op: &str, lhs: ValueId, rhs: ValueId) -> ValueId {
    emit_float_node(graph, op, 14, vec![Some(lhs), Some(rhs)])
}

fn expand(graph: &mut Graph, value: ValueId, axis: i64) -> ValueId {
    let axis = int64_vector(graph, &[axis]);
    emit_float_node(graph, "Unsqueeze", 13, vec![Some(value), Some(axis)])
}

fn sum_keys(graph: &mut Graph, value: ValueId, keepdims: bool) -> ValueId {
    let axes = int64_vector(graph, &[2]);
    emit_node(
        graph,
        "ReduceSum",
        13,
        vec![Some(value), Some(axes)],
        DataType::Float32,
        [("keepdims", Attribute::Int(i64::from(keepdims)))],
    )
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let [Some(y), Some(out)] = node.outputs.as_slice() else {
        return Err(format!(
            "provide {} Y and final state outputs",
            node.op_type
        ));
    };
    let ([k, v, q, decay, state], rule) = match (node.op_type.as_str(), node.inputs.as_slice()) {
        (
            RWKV_WKV6,
            [
                Some(k),
                Some(v),
                Some(r),
                Some(bonus),
                Some(decay),
                Some(state),
            ],
        ) => ([*k, *v, *r, *decay, *state], Rule::Wkv6 { bonus: *bonus }),
        (
            RWKV_WKV7,
            [
                Some(r),
                Some(decay),
                Some(k),
                Some(v),
                Some(a),
                Some(b),
                Some(state),
            ],
        ) => ([*k, *v, *r, *decay, *state], Rule::Wkv7 { a: *a, b: *b }),
        (GATED_LINEAR_ATTN, [Some(k), Some(v), Some(q), Some(decay), Some(state)]) => {
            let Some(Attribute::Float(scale)) = node.attr("scale") else {
                return Err("set a finite FLOAT GatedLinearAttn scale".into());
            };
            if !scale.is_finite() {
                return Err("set a finite FLOAT GatedLinearAttn scale".into());
            }
            (
                [*k, *v, *q, *decay, *state],
                Rule::GatedLinear { scale: *scale },
            )
        }
        _ => {
            return Err(format!(
                "provide all {} inputs in ggml operand order",
                node.op_type
            ));
        }
    };
    if node
        .attributes
        .keys()
        .any(|key| !(matches!(rule, Rule::GatedLinear { .. }) && key == "scale"))
    {
        return Err(format!("remove unsupported {} attributes", node.op_type));
    }
    let shape = |port, name, rank| -> Result<Vec<Dim>, String> {
        let value = graph.value(port);
        if value.dtype() == DataType::Float32
            && let Some(shape) = value.tensor_shape()
            && shape.len() == rank
        {
            return Ok(shape.clone());
        }
        Err(format!(
            "declare {} {name} as rank-{rank} FLOAT",
            node.op_type
        ))
    };
    let ks = shape(k, "K", 4)?;
    let ss = shape(state, "state", 4)?;
    let mut seq_shapes = vec![
        shape(v, "V", 4)?,
        shape(q, "query", 4)?,
        shape(decay, "decay", 4)?,
    ];
    if let Rule::Wkv7 { a, b } = rule {
        seq_shapes.push(shape(a, "A", 4)?);
        seq_shapes.push(shape(b, "B", 4)?);
    }
    for (axis, dim) in ks.iter().enumerate() {
        if let Some(want) = dim.as_static()
            && (want == 0
                || seq_shapes
                    .iter()
                    .any(|shape| shape[axis].as_static().is_some_and(|n| n != want)))
        {
            return Err(format!(
                "{} sequence inputs must share positive [B,T,H,D] dimensions at axis {axis}",
                node.op_type
            ));
        }
    }
    let compatible = |a: Dim, b: Dim| match (a.as_static(), b.as_static()) {
        (Some(a), Some(b)) => a == b,
        _ => true,
    };
    if !ss
        .iter()
        .zip([ks[0], ks[2], ks[3], ks[3]])
        .all(|(&a, b)| compatible(a, b))
    {
        return Err(format!(
            "{} state must match the sequence [B,H,D,D] geometry",
            node.op_type
        ));
    }
    if let Rule::Wkv6 { bonus } = rule {
        let bonus_shape = shape(bonus, "time bonus", 2)?;
        if !compatible(bonus_shape[0], ks[2]) || !compatible(bonus_shape[1], ks[3]) {
            return Err("RwkvWkv6 time bonus must match the sequence [H,D] geometry".into());
        }
    }

    let mut body = Graph::new();
    body.opset_imports.insert(String::new(), 18);
    let mut symbols = std::collections::HashMap::new();
    let mut input = |name, dims: &[Dim]| {
        let dims = dims
            .iter()
            .map(|&dim| match dim {
                Dim::Static(_) => dim,
                Dim::Symbolic(symbol) => Dim::Symbolic(
                    *symbols
                        .entry(symbol)
                        .or_insert_with(|| body.create_symbol(None)),
                ),
            })
            .collect();
        let id = body.create_named_value(name, DataType::Float32, dims);
        body.add_input(id);
        id
    };
    let mut inputs = vec![Some(state)];
    let mut outputs = vec![Some(*out)];
    let state = input("state", &ss);
    let bonus_body = if let Rule::Wkv6 { bonus } = rule {
        inputs.push(Some(bonus));
        let unused = graph.create_value(DataType::Float32, graph.value(bonus).shape().to_vec());
        outputs.push(Some(unused));
        Some(input("time_bonus", &[ks[2], ks[3]]))
    } else {
        None
    };
    let step = [ks[0], ks[2], ks[3]];
    let key = input("key", &step);
    let value = input("value", &step);
    let query = input("query", &step);
    let gate = input("decay", &step);
    inputs.extend([k, v, q, decay].into_iter().map(Some));
    let delta = if let Rule::Wkv7 { a, b } = rule {
        inputs.extend([Some(a), Some(b)]);
        Some((input("a", &step), input("b", &step)))
    } else {
        None
    };

    let key = expand(&mut body, key, -1);
    let value = expand(&mut body, value, 2);
    let query = expand(&mut body, query, -1);
    let gate = expand(&mut body, gate, -1);
    let kv = emit(&mut body, "Mul", key, value);
    let old = emit(&mut body, "Mul", state, gate);
    let mut present = emit(&mut body, "Add", old, kv);
    if let Some((a, b)) = delta {
        let a = expand(&mut body, a, -1);
        let b = expand(&mut body, b, -1);
        let gated = emit(&mut body, "Mul", state, a);
        let collapsed = sum_keys(&mut body, gated, true);
        let correction = emit(&mut body, "Mul", b, collapsed);
        present = emit(&mut body, "Add", present, correction);
    }
    body.add_output(present);
    let read_state = if let Some(bonus) = bonus_body {
        let unchanged = emit_float_node(&mut body, "Identity", 16, vec![Some(bonus)]);
        body.add_output(unchanged);
        let bonus = expand(&mut body, bonus, -1);
        let weighted = emit(&mut body, "Mul", kv, bonus);
        emit(&mut body, "Add", state, weighted)
    } else {
        present
    };
    let read = emit(&mut body, "Mul", read_state, query);
    let mut result = sum_keys(&mut body, read, false);
    if let Rule::GatedLinear { scale } = rule {
        let scale = glu_scalar(&mut body, scale);
        result = emit(&mut body, "Mul", result, scale);
    }
    body.add_output(result);

    let scan_count = if delta.is_some() { 6 } else { 4 };
    outputs.push(Some(*y));
    let mut scan = node.clone();
    scan.domain.clear();
    scan.op_type = "Scan".into();
    scan.version = Some(18);
    scan.inputs = inputs;
    scan.outputs = outputs;
    scan.attributes.clear();
    scan.attributes
        .insert("num_scan_inputs".into(), Attribute::Int(scan_count));
    scan.attributes.insert(
        "scan_input_axes".into(),
        Attribute::Ints(vec![1; scan_count as usize]),
    );
    scan.attributes
        .insert("scan_output_axes".into(), Attribute::Ints(vec![1]));
    graph.subgraphs.insert((node.id, "body".into()), body);
    Ok(scan)
}
