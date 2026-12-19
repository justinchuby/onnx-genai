//! Recognize a trailing-axis transpose on a MatMul's right operand.

use nxrt_ir::{DataType, Graph, Node, NodeId, ValueId, pattern::MatchSession};

use crate::Result;

/// A MatMul using the last two axes of `right` in transposed order.
pub struct TransposedRhsMatMul {
    pub transpose: NodeId,
    pub matmul: NodeId,
    pub left: ValueId,
    pub right: ValueId,
    pub output: ValueId,
}

pub(crate) fn recognize(graph: &Graph, matmul: &Node) -> Option<TransposedRhsMatMul> {
    if !matmul.is_default_domain()
        || matmul.op_type != "MatMul"
        || !matmul.attributes.is_empty()
        || !matmul.overload.is_empty()
        || matmul.has_runtime_artifact()
    {
        return None;
    }
    let [Some(left), Some(right)] = matmul.inputs() else {
        return None;
    };
    let [Some(output)] = matmul.outputs() else {
        return None;
    };
    // Folding the RHS removes its producer. If the LHS is the same
    // value, even a closed group would lose its activation input.
    if left == right {
        return None;
    }
    let transpose = graph.node(graph.value(*right).producer()?);
    if !transpose.is_default_domain()
        || transpose.op_type != "Transpose"
        || !transpose.overload.is_empty()
        || transpose.has_runtime_artifact()
        || transpose.attributes.keys().any(|key| key != "perm")
        || transpose.outputs() != [Some(*right)]
    {
        return None;
    }
    let [Some(source)] = transpose.inputs() else {
        return None;
    };
    let shape = graph.value(*source).tensor_shape()?;
    let rank = shape.len();
    if rank < 2
        || graph.value(*left).tensor_shape()?.len() < 2
        || [*left, *source, *output]
            .into_iter()
            .any(|value| graph.value(value).dtype() != DataType::Float32)
    {
        return None;
    }
    let mut expected: Vec<_> = (0..rank as i64).collect();
    expected.swap(rank - 2, rank - 1);
    match transpose.attr("perm") {
        Some(perm) if perm.as_ints()? == expected => {}
        None if rank == 2 => {}
        _ => return None,
    }
    Some(TransposedRhsMatMul {
        transpose: transpose.id(),
        matmul: matmul.id(),
        left: *left,
        right: *source,
        output: *output,
    })
}

/// Find closed matches that do not compete with packed projections.
pub fn closed_matches(graph: &Graph) -> Result<Vec<TransposedRhsMatMul>> {
    let matcher = MatchSession::new(graph)?;
    let captured = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    Ok(graph
        .nodes()
        .values()
        .filter_map(|node| {
            let matched = recognize(graph, node)?;
            if crate::packed_matmul::projection(graph, node, &captured).is_some() {
                return None;
            }
            matcher
                .first_escaping_use(&[matched.transpose, matched.matmul], &[matched.output])
                .is_none()
                .then_some(matched)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, static_shape};

    #[test]
    fn transpose_matmul_keeps_escaping_and_packed_rhs_intact() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let left = graph.create_named_value("a", DataType::Float32, static_shape([2, 1, 32]));
        let raw = graph.create_named_value("b", DataType::Float32, static_shape([5, 32]));
        let transposed =
            graph.create_named_value("transposed", DataType::Float32, static_shape([32, 5]));
        let result = graph.create_named_value("y", DataType::Float32, static_shape([2, 1, 5]));
        graph.add_input(left);
        graph.add_input(raw);
        graph.add_output(result);
        let transpose = graph.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(raw)],
            vec![transposed],
        ));
        let matmul = graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(left), Some(transposed)],
            vec![result],
        ));

        let mut exposed = graph.clone();
        exposed.add_output(transposed);
        assert!(closed_matches(&exposed).unwrap().is_empty());

        let mut both_inputs = graph.clone();
        both_inputs.value_mut(raw).set_shape(static_shape([32, 32]));
        both_inputs
            .value_mut(transposed)
            .set_shape(static_shape([32, 32]));
        both_inputs
            .value_mut(result)
            .set_shape(static_shape([32, 32]));
        both_inputs.set_node_inputs(matmul, vec![Some(transposed); 2]);
        assert!(closed_matches(&both_inputs).unwrap().is_empty());

        let mut captured = graph.clone();
        let condition = captured.create_value(DataType::Bool, static_shape([]));
        captured.add_input(condition);
        let selected = captured.create_value(DataType::Float32, static_shape([32, 5]));
        captured.add_output(selected);
        let if_node = captured.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(condition)],
            vec![selected],
        ));
        let mut body = Graph::new();
        let capture =
            body.create_named_value("transposed", DataType::Float32, static_shape([32, 5]));
        let returned = body.create_value(DataType::Float32, static_shape([32, 5]));
        body.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(capture)],
            vec![returned],
        ));
        body.add_output(returned);
        captured.set_subgraph(if_node, "then_branch", body.clone());
        captured.set_subgraph(if_node, "else_branch", body);
        assert!(closed_matches(&captured).unwrap().is_empty());

        let mut half = graph.clone();
        half.set_inputs(vec![left]);
        let bank = half.create_named_value("bank", DataType::Float16, static_shape([5, 32]));
        half.add_input(bank);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(bank)], vec![raw]);
        cast.attributes.insert("to".into(), Attribute::Int(1));
        half.insert_node(cast);
        assert!(closed_matches(&half).unwrap().is_empty());

        let matches = closed_matches(&graph).unwrap();
        let [matched] = matches.as_slice() else {
            panic!("expected exactly one closed Transpose/MatMul match");
        };
        assert_eq!([matched.transpose, matched.matmul], [transpose, matmul]);
        assert_eq!(
            [matched.left, matched.right, matched.output],
            [left, raw, result]
        );
    }
}
