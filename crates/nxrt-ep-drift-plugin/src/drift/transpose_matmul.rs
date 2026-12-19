use nxrt_ir::graph_rewrite::{ClosedReplacement, OptimizationPass, PassContext, Result};
use nxrt_ir::{Attribute, Graph};

use super::rewrite::{apply_closed_replacements, drift_node};
use crate::fused_matmul;

pub(crate) struct Fuse;

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "TransposeMatMulFusion"
    }

    fn closed_replacements(&self, graph: &Graph) -> Result<Vec<ClosedReplacement>> {
        Ok(nxrt_optimizer::transpose_matmul::closed_matches(graph)?
            .into_iter()
            .map(|matched| {
                let mut replacement = drift_node(
                    matched.matmul,
                    fused_matmul::OP,
                    vec![Some(matched.left), Some(matched.right)],
                    vec![matched.output],
                );
                replacement
                    .name
                    .clone_from(&graph.node(matched.matmul).name);
                replacement
                    .attributes
                    .insert("transB".into(), Attribute::Int(1));
                ClosedReplacement {
                    source_nodes: vec![matched.transpose, matched.matmul],
                    replacement,
                }
            })
            .collect())
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let replacements = self.closed_replacements(graph)?;
        apply_closed_replacements(graph, replacements);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drift::DRIFT_DOMAIN;
    use nxrt_ir::{DataType, Dim, Node, NodeId, static_shape};

    #[test]
    fn transpose_matmul_emits_a_claimable_private_graph_operator() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 18);
        let dtype = DataType::Float32;
        let batch = Dim::Symbolic(graph.intern_symbol("batch"));
        let left = graph.create_named_value("left", dtype, vec![batch, Dim::Static(4)]);
        let right = graph.create_named_value("right", dtype, static_shape([3, 4]));
        let transposed = graph.create_value(dtype, static_shape([4, 3]));
        let out = graph.create_named_value("out", dtype, vec![batch, Dim::Static(3)]);
        graph.set_inputs(vec![left, right]);
        graph.set_outputs(vec![out]);
        let transpose = graph.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(right)],
            vec![transposed],
        ));
        let mut matmul = Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(left), Some(transposed)],
            vec![out],
        );
        matmul.name = "projection".into();
        let matmul = graph.insert_node(matmul);

        let proposals = Fuse.closed_replacements(&graph).unwrap();
        assert_eq!(proposals.len(), 1);
        assert_eq!(proposals[0].source_nodes, [transpose, matmul]);
        assert_eq!(proposals[0].replacement.id(), matmul);

        let mut exposed = graph.clone();
        exposed.add_output(transposed);
        Fuse.run(&mut exposed, &PassContext::new()).unwrap();
        assert_eq!(exposed.num_nodes(), 2);
        assert!(!exposed.opset_imports().contains_key(DRIFT_DOMAIN));

        Fuse.run(&mut graph, &PassContext::new()).unwrap();
        graph.validate().unwrap();
        assert_eq!(graph.num_nodes(), 1);
        assert_eq!(graph.outputs(), [out]);
        assert_eq!(graph.opset_imports().get(DRIFT_DOMAIN), Some(&1));
        assert!(!graph.opset_imports().contains_key("com.microsoft"));
        let fused = graph.node(graph.value(out).producer().unwrap());
        assert_eq!(fused.name, "projection");
        assert_eq!(fused.inputs(), [Some(left), Some(right)]);
        assert_eq!(fused.outputs(), [Some(out)]);
        assert_eq!(fused.attributes.len(), 1);
        assert_eq!(fused.attr("transB").and_then(Attribute::as_int), Some(1));
        assert!(fused_matmul::claims_private(&graph, fused));
        assert!(!fused_matmul::matches(fused, 1));

        let mut invalid = fused.clone();
        invalid
            .attributes
            .insert("transA".into(), Attribute::Int(1));
        assert!(!fused_matmul::claims_private(&graph, &invalid));
        invalid.attributes.clear();
        assert!(!fused_matmul::claims_private(&graph, &invalid));

        let mut contrib = fused.clone();
        contrib.set_domain("com.microsoft");
        assert!(fused_matmul::matches(&contrib, 1));
        assert!(!fused_matmul::claims_private(&graph, &contrib));
    }
}
