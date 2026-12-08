use std::collections::HashSet;

use onnx_runtime_ir::{Graph, Node, NodeId, RUNTIME_DOMAIN, dequantize_packed_gather};

use crate::{OptimizationPass, PassContext, Result};

pub struct DequantizePackedGatherFusion;

pub struct SelectedDequantizePackedGatherFusion {
    accepts: fn(&Node) -> bool,
}

impl DequantizePackedGatherFusion {
    pub fn selecting(accepts: fn(&Node) -> bool) -> SelectedDequantizePackedGatherFusion {
        SelectedDequantizePackedGatherFusion { accepts }
    }
}

/// A recognized packed row gather and its replacement.
pub struct Candidate {
    pub gather: NodeId,
    pub dequantize: NodeId,
    replacement: Node,
}

/// Find the independent, private decoded tables that can be gathered packed.
pub fn candidates(graph: &Graph) -> Result<Vec<Candidate>> {
    let captured: HashSet<_> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    let mut candidates = Vec::new();
    for gather in graph.topological_order().map_err(|error| vec![error])? {
        if let Ok((dequantize, replacement)) =
            dequantize_packed_gather::recognize(graph, graph.node(gather), &|value| {
                captured.contains(&value)
            })
        {
            candidates.push(Candidate {
                gather,
                dequantize,
                replacement,
            });
        }
    }
    Ok(candidates)
}

/// Apply provider-selected candidates to the same graph from which they were recognized.
pub fn fuse_selected(
    graph: &mut Graph,
    candidates: Vec<Candidate>,
    mut select: impl FnMut(&Candidate) -> bool,
) -> bool {
    let mut changed = false;
    for candidate in candidates {
        if select(&candidate) {
            graph.replace_node(candidate.gather, candidate.replacement);
            graph.remove_node(candidate.dequantize);
            changed = true;
        }
    }
    if changed {
        graph
            .opset_imports
            .entry(RUNTIME_DOMAIN.into())
            .or_insert(1);
    }
    changed
}

impl OptimizationPass for DequantizePackedGatherFusion {
    fn name(&self) -> &str {
        "DequantizePackedGatherFusion"
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let candidates = candidates(graph)?;
        fuse_selected(graph, candidates, |_| true);
        Ok(())
    }
}

impl OptimizationPass for SelectedDequantizePackedGatherFusion {
    fn name(&self) -> &str {
        "DequantizePackedGatherFusion"
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let candidates = candidates(graph)?;
        fuse_selected(graph, candidates, |candidate| {
            (self.accepts)(&candidate.replacement)
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, DataType, static_shape};

    #[test]
    fn selecting_independent_packed_gathers_preserves_unselected_pairs() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 29);
        let mut gathers = Vec::new();
        for _ in 0..2 {
            let packed = graph.create_value(DataType::Uint8, static_shape([68]));
            let indices = graph.create_value(DataType::Int64, static_shape([1]));
            let decoded = graph.create_value(DataType::Float32, static_shape([2, 32]));
            let output = graph.create_value(DataType::Float32, static_shape([1, 32]));
            graph.add_input(packed);
            graph.add_input(indices);
            graph.add_output(output);
            let mut dq = Node::new(
                NodeId(0),
                "DequantizePacked",
                vec![Some(packed)],
                vec![decoded],
            );
            dq.attributes
                .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
            dq.attributes
                .insert("shape".into(), Attribute::Ints(vec![2, 32]));
            graph.insert_node(dq);
            gathers.push(graph.insert_node(Node::new(
                NodeId(0),
                "Gather",
                vec![Some(decoded), Some(indices)],
                vec![output],
            )));
        }
        let candidates = candidates(&graph).unwrap();
        assert_eq!(candidates.len(), 2);
        assert!(fuse_selected(&mut graph, candidates, |candidate| {
            candidate.gather == gathers[0]
        }));
        assert_eq!(graph.node(gathers[0]).op_type, dequantize_packed_gather::OP);
        assert_eq!(graph.node(gathers[1]).op_type, "Gather");
        assert_eq!(
            graph
                .nodes
                .values()
                .filter(|node| node.op_type == "DequantizePacked")
                .count(),
            1
        );
        DequantizePackedGatherFusion::selecting(|_| false)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.node(gathers[1]).op_type, "Gather");
        DequantizePackedGatherFusion::selecting(|_| true)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.node(gathers[1]).op_type, dequantize_packed_gather::OP);
    }
}
