//! Provider-selected dense projections over packed and half-precision weights.

use onnx_runtime_ir::{
    Graph, Node, NodeId, RUNTIME_DOMAIN, dequantize_packed::Format, packed_matmul,
};

use crate::{OptimizationPass, PassContext, Result};

pub struct PackedMatMulFusion {
    accepts: fn(&Node) -> bool,
}

impl PackedMatMulFusion {
    pub fn selecting(accepts: fn(&Node) -> bool) -> Self {
        Self { accepts }
    }
}

impl OptimizationPass for PackedMatMulFusion {
    fn name(&self) -> &str {
        "PackedMatMulFusion"
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let captured = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let anchors: Vec<NodeId> = graph
            .nodes
            .iter()
            .filter_map(|(id, node)| {
                (node.is_default_domain() && node.op_type == "MatMul").then_some(id)
            })
            .collect();
        for id in anchors {
            let source = graph.node(id);
            let (removed, replacement) = if let Ok(pattern) =
                packed_matmul::PackedMatMul::recognize_dynamic(graph, source, &captured, |name| {
                    Format::parse(name).map(Format::block)
                }) {
                let decode =
                    graph.node(*pattern.removed.last().expect("recognizer includes decode"));
                let mut replacement = source.clone();
                replacement.domain = RUNTIME_DOMAIN.into();
                replacement.op_type = packed_matmul::OP.into();
                replacement.version = Some(1);
                replacement.inputs = vec![Some(pattern.activation), Some(pattern.weight)];
                replacement.attributes = decode.attributes.clone();
                (pattern.removed, replacement)
            } else if let Ok(half) = packed_matmul::recognize_half(graph, source, &captured) {
                half
            } else {
                continue;
            };
            if source.has_runtime_artifact()
                || removed
                    .iter()
                    .any(|&node| graph.node(node).has_runtime_artifact())
            {
                continue;
            }
            if !(self.accepts)(&replacement) {
                continue;
            }
            graph.replace_node(id, replacement);
            graph.remove_nodes(&removed);
            graph
                .opset_imports
                .entry(RUNTIME_DOMAIN.into())
                .or_insert(1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, DataType, Dim};

    fn projection(escaped: Option<&str>, extra_consumer: bool) -> Graph {
        let shape = |dims: &[usize]| dims.iter().copied().map(Dim::Static).collect();
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 29);
        let activation = graph.create_named_value("activation", DataType::Float32, shape(&[1, 32]));
        let packed = graph.create_named_value("packed", DataType::Uint8, shape(&[68]));
        let decoded = graph.create_named_value("decoded", DataType::Float32, shape(&[2, 32]));
        let transposed = graph.create_named_value("transposed", DataType::Float32, shape(&[32, 2]));
        let output = graph.create_named_value("output", DataType::Float32, shape(&[1, 2]));
        graph.add_input(activation);
        graph.add_input(packed);
        graph.add_output(output);
        if escaped == Some("decoded") {
            graph.add_output(decoded);
        }
        if escaped == Some("transposed") {
            graph.add_output(transposed);
        }
        if extra_consumer {
            let other = graph.create_value(DataType::Float32, shape(&[2, 32]));
            graph.add_output(other);
            graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(decoded)],
                vec![other],
            ));
        }
        let mut decode = Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(packed)],
            vec![decoded],
        );
        decode
            .attributes
            .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
        decode
            .attributes
            .insert("shape".into(), Attribute::Ints(vec![2, 32]));
        graph.insert_node(decode);
        graph.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(decoded)],
            vec![transposed],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(activation), Some(transposed)],
            vec![output],
        ));
        graph
    }

    #[test]
    fn selected_packed_matmul_rewrites_dynamic_weights_only_when_private() {
        let mut graph = projection(None, false);
        let matmul = graph
            .nodes
            .values()
            .find(|node| node.op_type == "MatMul")
            .unwrap();
        assert!(
            packed_matmul::PackedMatMul::recognize(&graph, matmul, &Default::default(), |name| {
                Format::parse(name).map(Format::block)
            })
            .is_err(),
            "the existing initializer-only recognizer must remain conservative"
        );
        let boundary = (graph.inputs.clone(), graph.outputs.clone());
        PackedMatMulFusion::selecting(|_| true)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!((graph.inputs.clone(), graph.outputs.clone()), boundary);
        assert_eq!(graph.nodes.len(), 1);
        assert_eq!(
            graph.nodes.values().next().unwrap().op_type,
            packed_matmul::OP
        );
        graph.validate().unwrap();

        for (escaped, extra, accepted) in [
            (Some("decoded"), false, true),
            (Some("transposed"), false, true),
            (None, true, true),
            (None, false, false),
        ] {
            let mut graph = projection(escaped, extra);
            PackedMatMulFusion::selecting(if accepted { |_| true } else { |_| false })
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert!(
                graph
                    .nodes
                    .values()
                    .any(|node| node.op_type == "DequantizePacked")
            );
            assert!(
                !graph
                    .nodes
                    .values()
                    .any(|node| node.op_type == packed_matmul::OP)
            );
        }

        for op in ["DequantizePacked", "Transpose", "MatMul"] {
            let mut graph = projection(None, false);
            let id = graph
                .nodes
                .iter()
                .find_map(|(id, node)| (node.op_type == op).then_some(id))
                .unwrap();
            graph
                .node_mut(id)
                .set_runtime_artifact(std::sync::Arc::new(()));
            PackedMatMulFusion::selecting(|_| true)
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert!(
                !graph
                    .nodes
                    .values()
                    .any(|node| node.op_type == packed_matmul::OP)
            );
        }
    }
}
