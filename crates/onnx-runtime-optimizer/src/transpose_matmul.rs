//! Fold a private trailing-axis transpose into a MatMul's right operand.

use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, graph_rewrite::ClosedReplacement,
    pattern::MatchSession,
};

use crate::{OptimizationPass, PassContext, Result};

pub struct TransposeMatMulFusion;

pub(crate) fn recognize(graph: &Graph, matmul: &Node) -> Option<ClosedReplacement> {
    if !matmul.is_default_domain()
        || matmul.op_type != "MatMul"
        || !matmul.attributes.is_empty()
        || !matmul.overload.is_empty()
        || matmul.has_runtime_artifact()
    {
        return None;
    }
    let [Some(left), Some(right)] = matmul.inputs.as_slice() else {
        return None;
    };
    let [Some(output)] = matmul.outputs.as_slice() else {
        return None;
    };
    let transpose = graph.node(graph.value(*right).producer()?);
    if !transpose.is_default_domain()
        || transpose.op_type != "Transpose"
        || !transpose.overload.is_empty()
        || transpose.has_runtime_artifact()
        || transpose.attributes.keys().any(|key| key != "perm")
        || transpose.outputs.as_slice() != [Some(*right)]
    {
        return None;
    }
    let [Some(source)] = transpose.inputs.as_slice() else {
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
    let mut replacement = Node::new(
        matmul.id,
        "FusedMatMul",
        vec![Some(*left), Some(*source)],
        vec![*output],
    );
    replacement.domain = "com.microsoft".into();
    replacement.version = Some(1);
    replacement.name.clone_from(&matmul.name);
    replacement
        .attributes
        .insert("transB".into(), Attribute::Int(1));
    Some(ClosedReplacement {
        source_nodes: vec![transpose.id, matmul.id],
        replacement,
    })
}

impl OptimizationPass for TransposeMatMulFusion {
    fn name(&self) -> &str {
        "TransposeMatMulFusion"
    }

    fn closed_replacements(&self, graph: &Graph) -> Result<Vec<ClosedReplacement>> {
        let matcher = MatchSession::new(graph)?;
        let captured = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        Ok(graph
            .nodes
            .values()
            .filter_map(|node| {
                let proposal = recognize(graph, node)?;
                if crate::packed_matmul::projection(graph, node, &captured).is_some() {
                    return None;
                }
                let outputs: Vec<_> = proposal.replacement.output_values().collect();
                matcher
                    .first_escaping_use(&proposal.source_nodes, &outputs)
                    .is_none()
                    .then_some(proposal)
            })
            .collect())
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let groups: Vec<(Vec<NodeId>, Node)> = self
            .closed_replacements(graph)?
            .into_iter()
            .map(|proposal| (proposal.source_nodes, proposal.replacement))
            .collect();
        if !groups.is_empty() {
            let outputs = graph.outputs().iter().copied().collect();
            graph.replace_node_groups(groups, &outputs);
            graph
                .opset_imports
                .entry("com.microsoft".into())
                .or_insert(1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::static_shape;

    #[test]
    fn transpose_matmul_keeps_escaping_and_packed_rhs_intact() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 18);
        let left = graph.create_named_value("a", DataType::Float32, static_shape([2, 1, 32]));
        let raw = graph.create_named_value("b", DataType::Float32, static_shape([5, 32]));
        let transposed = graph.create_value(DataType::Float32, static_shape([32, 5]));
        let result = graph.create_named_value("y", DataType::Float32, static_shape([2, 1, 5]));
        graph.add_input(left);
        graph.add_input(raw);
        graph.add_output(result);
        graph.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(raw)],
            vec![transposed],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(left), Some(transposed)],
            vec![result],
        ));

        let pass = TransposeMatMulFusion;
        let mut exposed = graph.clone();
        exposed.add_output(transposed);
        assert!(pass.closed_replacements(&exposed).unwrap().is_empty());

        let mut half = graph.clone();
        half.set_inputs(vec![left]);
        let bank = half.create_named_value("bank", DataType::Float16, static_shape([5, 32]));
        half.add_input(bank);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(bank)], vec![raw]);
        cast.attributes.insert("to".into(), Attribute::Int(1));
        half.insert_node(cast);
        assert!(pass.closed_replacements(&half).unwrap().is_empty());

        let proposal = pass.closed_replacements(&graph).unwrap().pop().unwrap();
        assert_eq!(proposal.source_nodes.len(), 2);
        assert_eq!(proposal.replacement.inputs, [Some(left), Some(raw)]);
        pass.run(&mut graph, &PassContext::new()).unwrap();
        assert_eq!(graph.nodes.len(), 1);
        assert_eq!(graph.nodes.values().next().unwrap().op_type, "FusedMatMul");
        graph.validate().unwrap();
    }
}
