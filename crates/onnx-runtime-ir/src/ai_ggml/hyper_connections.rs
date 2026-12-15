use super::{
    DSV4_HC_COMB, DSV4_HC_POST, DSV4_HC_PRE, DSV4_HC_PRE_GATED, emit_float_node, emit_node,
    glu_scalar, inline_constant, int64_vector,
};
use crate::{Attribute, DataType, Dim, Graph, Node, NodeId, ValueId};

fn binary(graph: &mut Graph, op: &str, a: ValueId, b: ValueId) -> ValueId {
    emit_float_node(graph, op, 14, vec![Some(a), Some(b)])
}

fn expand(graph: &mut Graph, x: ValueId, axis: i64) -> ValueId {
    let axes = int64_vector(graph, &[axis]);
    emit_float_node(graph, "Unsqueeze", 13, vec![Some(x), Some(axes)])
}

fn reduce(graph: &mut Graph, x: ValueId, axis: i64, keep: bool) -> ValueId {
    let axes = int64_vector(graph, &[axis]);
    emit_node(
        graph,
        "ReduceSum",
        13,
        vec![Some(x), Some(axes)],
        DataType::Float32,
        [("keepdims", Attribute::Int(i64::from(keep)))],
    )
}

fn normalize(graph: &mut Graph, x: ValueId, axis: i64, eps: ValueId) -> ValueId {
    let sum = reduce(graph, x, axis, true);
    let denominator = binary(graph, "Add", sum, eps);
    binary(graph, "Div", x, denominator)
}

fn float(graph: &mut Graph, value: ValueId, dtype: DataType) -> ValueId {
    if dtype == DataType::Float32 {
        value
    } else {
        emit_node(
            graph,
            "Cast",
            19,
            vec![Some(value)],
            DataType::Float32,
            [("to", Attribute::Int(DataType::Float32 as i64))],
        )
    }
}

fn preserve_shape(actual: &[Dim], expected: &[Dim]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, b)| a.as_static().zip(b.as_static()).is_none_or(|(a, b)| a == b))
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(x), ..], [Some(y)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err("provide hyper-connection inputs and one output".into());
    };
    let dtype = graph.value(*x).dtype();
    if !matches!(dtype, DataType::Float32 | DataType::BFloat16)
        || (node.op_type == DSV4_HC_COMB && dtype != DataType::Float32)
    {
        return Err(format!(
            "{} requires FLOAT tensors or BFLOAT16 for the pre/post operators",
            node.op_type
        ));
    }
    let dims = |graph: &Graph, value, rank| -> Result<Vec<Dim>, String> {
        graph
            .value(value)
            .tensor_shape()
            .filter(|s| s.len() == rank)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "declare {} inputs with the expected rank {rank}",
                    node.op_type
                )
            })
    };
    for port in node.inputs.iter().chain(&node.outputs).flatten() {
        let actual = graph.value(*port).dtype();
        if actual != dtype && actual != DataType::Undefined {
            return Err(format!(
                "{} tensors must share {dtype:?} type",
                node.op_type
            ));
        }
    }
    let result = match (node.op_type.as_str(), node.inputs.as_slice()) {
        (DSV4_HC_PRE | DSV4_HC_PRE_GATED, [Some(x), Some(weights)]) => {
            let gated = node.op_type == DSV4_HC_PRE_GATED;
            let x_shape = dims(graph, *x, 3)?;
            let w_shape = dims(graph, *weights, if gated { 3 } else { 2 })?;
            let reference = if gated {
                x_shape.as_slice()
            } else {
                &x_shape[..2]
            };
            if !preserve_shape(&w_shape, reference) {
                return Err("hyper-connection pre weights must match X token and stream axes, plus hidden size when gated".into());
            }
            let scale = match (gated, node.attr("scale")) {
                (true, Some(Attribute::Float(scale))) if scale.is_finite() => *scale,
                (false, None) => 1.0,
                _ => {
                    return Err(
                        "set a finite FLOAT scale on Dsv4HcPreGated; Dsv4HcPre has no scale".into(),
                    );
                }
            };
            if node.attributes.keys().any(|key| key != "scale") {
                return Err("remove unsupported hyper-connection pre attributes".into());
            }
            let x = float(graph, *x, dtype);
            let weights = float(graph, *weights, dtype);
            let weights = if gated {
                emit_float_node(graph, "Sigmoid", 13, vec![Some(weights)])
            } else {
                expand(graph, weights, -1)
            };
            let product = binary(graph, "Mul", x, weights);
            let sum = reduce(graph, product, 1, false);
            if gated {
                let scale = glu_scalar(graph, scale);
                binary(graph, "Mul", sum, scale)
            } else {
                sum
            }
        }
        (DSV4_HC_POST, [Some(x), Some(residual), Some(post)])
        | (DSV4_HC_POST, [Some(x), Some(residual), Some(post), None])
        | (DSV4_HC_POST, [Some(x), Some(residual), Some(post), Some(_)]) => {
            if !node.attributes.is_empty() {
                return Err("remove attributes from Dsv4HcPost".into());
            }
            let r_shape = dims(graph, *residual, 3)?;
            let [tokens, lanes, width] = [r_shape[0], r_shape[1], r_shape[2]];
            if !preserve_shape(&dims(graph, *x, 2)?, &[tokens, width])
                || !preserve_shape(&dims(graph, *post, 2)?, &[tokens, lanes])
            {
                return Err(
                    "Dsv4HcPost X and post weights must match the residual geometry".into(),
                );
            }
            let x = float(graph, *x, dtype);
            let post = float(graph, *post, dtype);
            let residual = float(graph, *residual, dtype);
            let x = expand(graph, x, 1);
            let post = expand(graph, post, -1);
            let weighted = binary(graph, "Mul", x, post);
            let residual = if let Some(comb) = node.inputs.get(3).copied().flatten() {
                if !preserve_shape(&dims(graph, comb, 3)?, &[tokens, lanes, lanes]) {
                    return Err(
                        "declare Dsv4HcPost comb as [tokens,source streams,destination streams]"
                            .into(),
                    );
                }
                let comb = float(graph, comb, dtype);
                let transposed = emit_node(
                    graph,
                    "Transpose",
                    13,
                    vec![Some(comb)],
                    DataType::Float32,
                    [("perm", Attribute::Ints(vec![0, 2, 1]))],
                );
                emit_float_node(graph, "MatMul", 13, vec![Some(transposed), Some(residual)])
            } else {
                residual
            };
            binary(graph, "Add", weighted, residual)
        }
        (DSV4_HC_COMB, [Some(mixes), Some(scale), Some(base)]) => {
            let mix_shape = dims(graph, *mixes, 2)?;
            let scale_shape = dims(graph, *scale, 1)?;
            let base_shape = dims(graph, *base, 1)?;
            let width = mix_shape[1]
                .as_static()
                .ok_or("declare Dsv4HcComb packed mix width")?;
            let lanes = width
                .checked_add(1)
                .map(usize::isqrt)
                .and_then(|root| root.checked_sub(1))
                .filter(|&n| n > 0 && n.checked_mul(n + 2) == Some(width))
                .ok_or("Dsv4HcComb mix width must be streams * (streams + 2)")?;
            if !preserve_shape(&base_shape, &[mix_shape[1]])
                || scale_shape[0].as_static().is_some_and(|n| n < 3)
            {
                return Err("Dsv4HcComb base must match packed mix width and scale must have at least three entries".into());
            }
            comb(graph, node, *mixes, *scale, *base, mix_shape[0], lanes)?
        }
        _ => {
            return Err(format!(
                "provide operands in {} signature order",
                node.op_type
            ));
        }
    };
    let mut lowered = Node::new(
        node.id,
        if dtype == DataType::Float32 {
            "Identity"
        } else {
            "Cast"
        },
        vec![Some(result)],
        vec![*y],
    );
    lowered.name.clone_from(&node.name);
    lowered.version = Some(19);
    if dtype == DataType::BFloat16 {
        lowered
            .attributes
            .insert("to".into(), Attribute::Int(DataType::BFloat16 as i64));
    }
    Ok(lowered)
}

fn comb(
    graph: &mut Graph,
    node: &Node,
    mixes: ValueId,
    scale: ValueId,
    base: ValueId,
    tokens: Dim,
    lanes: usize,
) -> Result<ValueId, String> {
    if node
        .attributes
        .keys()
        .any(|key| !matches!(key.as_str(), "epsilon" | "iterations"))
    {
        return Err("remove unsupported Dsv4HcComb attributes; use epsilon and iterations".into());
    }
    let Some(Attribute::Float(epsilon)) = node.attr("epsilon") else {
        return Err("set Dsv4HcComb epsilon to a finite nonnegative FLOAT".into());
    };
    if !epsilon.is_finite() || *epsilon < 0.0 {
        return Err("set Dsv4HcComb epsilon to a finite nonnegative FLOAT".into());
    }
    let count = node
        .attr("iterations")
        .and_then(Attribute::as_int)
        .filter(|n| (1..=i64::from(i32::MAX)).contains(n))
        .ok_or("set Dsv4HcComb iterations to a positive INT32-sized integer")?;
    let indices = int64_vector(
        graph,
        &(2 * lanes..lanes * (lanes + 2))
            .map(|i| i as i64)
            .collect::<Vec<_>>(),
    );
    let index = inline_constant(graph, DataType::Int64, vec![], 2i64.to_le_bytes().to_vec());
    let scale = emit_float_node(graph, "Gather", 13, vec![Some(scale), Some(index)]);
    let mixes = emit_node(
        graph,
        "Gather",
        13,
        vec![Some(mixes), Some(indices)],
        DataType::Float32,
        [("axis", Attribute::Int(1))],
    );
    let base = emit_float_node(graph, "Gather", 13, vec![Some(base), Some(indices)]);
    let scaled = binary(graph, "Mul", mixes, scale);
    let logits = binary(graph, "Add", scaled, base);
    let shape = int64_vector(graph, &[0, lanes as i64, lanes as i64]);
    let logits = emit_float_node(graph, "Reshape", 14, vec![Some(logits), Some(shape)]);
    let weights = emit_float_node(graph, "Softmax", 13, vec![Some(logits)]);
    let e = glu_scalar(graph, *epsilon);
    let weights = binary(graph, "Add", weights, e);
    let initial = normalize(graph, weights, 1, e);
    if count == 1 {
        return Ok(initial);
    }

    let mut body = Graph::new();
    body.opset_imports.insert(String::new(), 18);
    let token_dim = match tokens {
        Dim::Static(n) => Dim::Static(n),
        Dim::Symbolic(_) => Dim::Symbolic(body.create_symbol(None)),
    };
    let step = body.create_named_value("iteration", DataType::Int64, vec![]);
    let condition = body.create_named_value("condition", DataType::Bool, vec![]);
    let weights = body.create_named_value(
        "weights",
        DataType::Float32,
        vec![token_dim, Dim::Static(lanes), Dim::Static(lanes)],
    );
    for input in [step, condition, weights] {
        body.add_input(input);
    }
    let eps = glu_scalar(&mut body, *epsilon);
    let row = normalize(&mut body, weights, 2, eps);
    let col = normalize(&mut body, row, 1, eps);
    body.add_output(condition);
    body.add_output(col);
    let count = inline_constant(
        graph,
        DataType::Int64,
        vec![],
        (count - 1).to_le_bytes().to_vec(),
    );
    let condition = inline_constant(graph, DataType::Bool, vec![], vec![1]);
    let output = graph.create_value(
        DataType::Float32,
        vec![tokens, Dim::Static(lanes), Dim::Static(lanes)],
    );
    let mut loop_node = Node::new(
        NodeId(0),
        "Loop",
        vec![Some(count), Some(condition), Some(initial)],
        vec![output],
    );
    loop_node.version = Some(18);
    let owner = graph.insert_node(loop_node);
    graph.subgraphs.insert((owner, "body".into()), body);
    Ok(output)
}
