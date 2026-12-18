use super::{OPT_STEP_SGD, arithmetic, emit_float_node, glu_scalar, inline_constant};
use crate::{DataType, Graph, Node, NodeId, ValueId};

fn binary(graph: &mut Graph, op: &str, a: ValueId, b: ValueId) -> ValueId {
    emit_float_node(graph, op, 13, vec![Some(a), Some(b)])
}

fn parameter(graph: &mut Graph, params: ValueId, index: i64) -> ValueId {
    let index = inline_constant(graph, DataType::Int64, vec![], index.to_le_bytes().to_vec());
    emit_float_node(graph, "Gather", 13, vec![Some(params), Some(index)])
}

fn moment(
    graph: &mut Graph,
    previous: ValueId,
    gradient: ValueId,
    beta: ValueId,
    one: ValueId,
    output: ValueId,
) {
    let keep = binary(graph, "Mul", previous, beta);
    let complement = binary(graph, "Sub", one, beta);
    let add = binary(graph, "Mul", gradient, complement);
    let mut result = Node::new(NodeId(0), "Add", vec![Some(keep), Some(add)], vec![output]);
    result.version = Some(13);
    graph.insert_node(result);
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let op = node.op_type.as_str();
    let (weight, grad, params, updated, moments) =
        match (op, node.inputs.as_slice(), node.outputs.as_slice()) {
            (OPT_STEP_SGD, [Some(w), Some(g), Some(p)], [Some(out)]) => (*w, *g, *p, *out, None),
            (OPT_STEP_SGD, _, _) => {
                return Err("bind OptStepSgd inputs W, G, params and output W_next".into());
            }
            (_, [Some(w), Some(g), Some(m), Some(v), Some(p)], [Some(out), Some(m1), Some(v1)]) => {
                (*w, *g, *p, *out, Some([(*m, *m1), (*v, *v1)]))
            }
            _ => return Err(
                "bind OptStepAdamW inputs W, G, M, V, params and outputs W_next, M_next, V_next"
                    .into(),
            ),
        };
    if !node.attributes.is_empty() {
        return Err(format!(
            "remove {op} attributes and provide parameters as the last input"
        ));
    }
    let dims = arithmetic::shape(graph, weight, "optimizer W")?;
    let validate_state = |id, label| {
        if graph.value(id).dtype() != DataType::Float32
            || arithmetic::shape(graph, id, label)? != dims
        {
            return Err(format!("{op} requires FLOAT {label} with W shape {dims:?}"));
        }
        Ok(())
    };
    validate_state(weight, "W")?;
    validate_state(grad, "G")?;
    arithmetic::validate_output(graph, updated, op, DataType::Float32, &dims)?;
    if let Some([(m, m_next), (v, v_next)]) = moments {
        validate_state(m, "M")?;
        validate_state(v, "V")?;
        for output in [m_next, v_next] {
            arithmetic::validate_output(graph, output, op, DataType::Float32, &dims)?;
        }
    }
    let count = if moments.is_some() { 7 } else { 2 };
    if graph.value(params).dtype() != DataType::Float32
        || arithmetic::shape(graph, params, "optimizer params")? != [count]
    {
        return Err(format!("bind {op} params as FLOAT [{count}]"));
    }

    let one = glu_scalar(graph, 1.0);
    let alpha = parameter(graph, params, 0);
    let wd = parameter(graph, params, if moments.is_some() { 4 } else { 1 });
    let decay = binary(graph, "Mul", alpha, wd);
    let keep = binary(graph, "Sub", one, decay);
    let retained = binary(graph, "Mul", weight, keep);
    let step = if let Some([(m, m_next), (v, v_next)]) = moments {
        let beta1 = parameter(graph, params, 1);
        let beta2 = parameter(graph, params, 2);
        let epsilon = parameter(graph, params, 3);
        let b1h = parameter(graph, params, 5);
        let b2h = parameter(graph, params, 6);
        moment(graph, m, grad, beta1, one, m_next);
        let squared = binary(graph, "Mul", grad, grad);
        moment(graph, v, squared, beta2, one, v_next);
        let corrected_m = binary(graph, "Mul", m_next, b1h);
        let corrected_v = binary(graph, "Mul", v_next, b2h);
        let rms = emit_float_node(graph, "Sqrt", 13, vec![Some(corrected_v)]);
        let divisor = binary(graph, "Add", rms, epsilon);
        let scaled = binary(graph, "Mul", alpha, corrected_m);
        binary(graph, "Div", scaled, divisor)
    } else {
        binary(graph, "Mul", alpha, grad)
    };
    let mut result = Node::new(
        node.id,
        "Sub",
        vec![Some(retained), Some(step)],
        vec![updated],
    );
    result.version = Some(13);
    result.name.clone_from(&node.name);
    Ok(result)
}
