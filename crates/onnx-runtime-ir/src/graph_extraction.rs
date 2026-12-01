//! Owning, edge-consistent graph extraction for graph-backed compilation.
use crate::{Graph, IrError, NodeId, ValueId};
use std::collections::HashSet;

impl Graph {
    /// Isolate a closed computation region and its nested bodies. Preserve
    /// graph-local identities, source operator attributes, symbols and storage
    /// owners. Boundary and output order are explicit, independent of node order.
    ///
    /// Every dependency outside `nodes`, including immutable initializers and
    /// lexical captures, must appear in `boundary`. No producer is guessed or
    /// recursively pulled into the region. A boundary cannot also be produced
    /// inside the region. This is cold metadata work and never reads payloads.
    /// Extraction leaves the source intact; deleting or fusing its nodes still
    /// requires a separate check for values consumed outside the region.
    pub fn isolate_region(
        &self,
        nodes: &[NodeId],
        boundary: &[ValueId],
        outputs: &[ValueId],
    ) -> Result<Graph, IrError> {
        let fail = |reason| IrError::GraphExtraction { reason };
        if nodes.is_empty() {
            return Err(fail("region contains no nodes".into()));
        }
        let mut selected = HashSet::new();
        for &node in nodes {
            if self.try_node(node).is_none() {
                return Err(fail(format!("region node {node:?} is not live")));
            }
            if !selected.insert(node) {
                return Err(fail(format!("region repeats node {node:?}")));
            }
        }
        let mut keep = HashSet::new();
        for &value in boundary {
            let source = self
                .try_value(value)
                .ok_or_else(|| fail(format!("boundary value {value:?} is not live")))?;
            if !keep.insert(value) {
                return Err(fail(format!("boundary repeats value {value:?}")));
            }
            if source.producer.is_some_and(|id| selected.contains(&id)) {
                return Err(fail(format!(
                    "boundary value {value:?} is produced inside the region"
                )));
            }
        }
        let captures = self.captured_inputs_by_node();
        for &node in nodes {
            let operation = self.node(node);
            for dependency in operation
                .input_values()
                .chain(captures.get(&node).into_iter().flatten().copied())
            {
                let source = self.try_value(dependency).ok_or_else(|| {
                    fail(format!(
                        "region node {node:?} reads non-live dependency {dependency:?}"
                    ))
                })?;
                // Check the actual boundary, not `keep`: an earlier operation's
                // dependencies do not become permission for an external source.
                if !boundary.contains(&dependency)
                    && !source.producer.is_some_and(|id| selected.contains(&id))
                {
                    return Err(fail(format!(
                        "boundary omits dependency {dependency:?} ({:?}) read by node {node:?}",
                        source.name
                    )));
                }
                keep.insert(dependency);
            }
            keep.extend(operation.output_values());
        }
        let mut seen_outputs = HashSet::new();
        for &value in outputs {
            if !keep.contains(&value) {
                return Err(fail(format!(
                    "output value {value:?} is outside the region and its boundary"
                )));
            }
            if !seen_outputs.insert(value) {
                return Err(fail(format!("output boundary repeats value {value:?}")));
            }
        }
        let mut graph = self.clone();
        graph.set_inputs(boundary.to_vec());
        graph.set_outputs(outputs.to_vec());
        graph.initializers.retain(|value, _| keep.contains(value));
        graph
            .sparse_initializers
            .retain(|value, _| keep.contains(value));
        let removed: Vec<_> = graph
            .nodes
            .keys()
            .filter(|id| !selected.contains(id))
            .collect();
        graph.remove_nodes(&removed);
        let removed: Vec<_> = graph
            .values
            .keys()
            .filter(|value| !keep.contains(value))
            .collect();
        for value in removed {
            graph.values.remove(value);
        }
        graph.validate().map_err(IrError::GraphInvalid)?;
        Ok(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DataType, Node, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    #[test]
    fn region_preserves_internal_edges_output_order_and_shared_constants() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 24);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        graph.add_input(x);
        let a = graph.create_named_value("a", DataType::Float32, static_shape([2]));
        let first = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![a]));
        let w = graph.create_named_value("w", DataType::Float32, static_shape([2]));
        let payload = Arc::new(TensorData::from_raw(DataType::Float32, vec![2], vec![0; 8]));
        graph.set_initializer(w, WeightRef::Inline(payload.clone()));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        let second =
            graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(w)], vec![y]));
        let other = graph.create_named_value("other", DataType::Float32, static_shape([2]));
        let unrelated = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(a)], vec![other]));
        graph.set_outputs(vec![other, y]);
        let extracted = graph
            .isolate_region(&[second, first], &[w, x], &[y, a])
            .unwrap();
        extracted.validate().unwrap();
        assert_eq!(extracted.inputs, [w, x]);
        assert_eq!(extracted.outputs, [y, a]);
        assert_eq!(extracted.topological_order().unwrap(), [first, second]);
        assert_eq!(extracted.value(a).producer, Some(first));
        assert_eq!(extracted.value(a).consumers.nodes(), [second]);
        assert!(extracted.try_node(unrelated).is_none());
        assert!(extracted.try_value(other).is_none());
        let WeightRef::Inline(owner) = &extracted.initializers[&w] else {
            panic!("shared inline weight")
        };
        assert!(Arc::ptr_eq(owner, &payload));
        assert_eq!(graph.nodes.len(), 3);
        assert_eq!(graph.value(a).consumers.nodes().len(), 2);
        for (nodes, inputs, outputs, message) in [
            (vec![], vec![x, w], vec![y], "no nodes"),
            (vec![first, first], vec![x], vec![a], "repeats node"),
            (vec![first, NodeId(u32::MAX)], vec![x], vec![a], "not live"),
            (vec![first, second], vec![x], vec![y], "omits dependency"),
            (
                vec![first, second],
                vec![x, w, a],
                vec![y],
                "produced inside",
            ),
            (vec![first, second], vec![x, w], vec![other], "outside"),
            (vec![first, second], vec![x, w], vec![y, y], "repeats value"),
        ] {
            let error = graph
                .isolate_region(&nodes, &inputs, &outputs)
                .unwrap_err()
                .to_string();
            assert!(error.contains(message), "{error}");
        }
    }

    #[test]
    fn region_retains_nested_bodies_and_internal_lexical_producers() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 24);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
        graph.set_inputs(vec![x, condition]);
        let captured = graph.create_named_value("captured", DataType::Float32, static_shape([2]));
        let first = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![captured]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![y]));
        for name in ["then_branch", "else_branch"] {
            let mut body = Graph::new();
            let outer = body.create_named_value("captured", DataType::Float32, static_shape([2]));
            let output = body.create_named_value("output", DataType::Float32, static_shape([2]));
            body.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(outer)],
                vec![output],
            ));
            body.add_output(output);
            graph.subgraphs.insert((owner, name.into()), body);
        }
        graph.add_output(y);
        let extracted = graph
            .isolate_region(&[first, owner], &[condition, x], &[y])
            .unwrap();
        assert_eq!(extracted.subgraphs.len(), 2);
        assert_eq!(extracted.captured_inputs_by_node()[&owner], [captured]);
        assert_eq!(extracted.value(captured).producer, Some(first));
        assert!(
            graph
                .isolate_region(&[owner], &[condition], &[y])
                .unwrap_err()
                .to_string()
                .contains("captured")
        );
        let isolated = graph
            .isolate_region(&[owner], &[condition, captured], &[y])
            .unwrap();
        assert!(isolated.value(captured).producer.is_none());
        assert_eq!(isolated.subgraphs.len(), 2);
    }

    #[test]
    fn isolation_keeps_only_the_node_boundary_and_shares_owned_initializers() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 24);
        let a = graph.create_named_value("a", DataType::Float32, static_shape([2]));
        graph.add_input(a);
        let intermediate =
            graph.create_named_value("intermediate", DataType::Float32, static_shape([2]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(a)],
            vec![intermediate],
        ));
        let weight = graph.create_named_value("weight", DataType::Float32, static_shape([2]));
        let payload = Arc::new(TensorData::from_raw(DataType::Float32, vec![2], vec![0; 8]));
        graph.set_initializer(weight, WeightRef::Inline(payload.clone()));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([2]));
        let selected = graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(intermediate), Some(weight)],
            vec![output],
        ));
        graph.add_output(output);
        let extracted = graph
            .isolate_region(&[selected], &[intermediate, weight], &[output])
            .unwrap();
        assert_eq!(extracted.nodes.len(), 1);
        assert_eq!(extracted.values.len(), 3);
        assert_eq!(extracted.inputs, [intermediate, weight]);
        assert_eq!(extracted.outputs, [output]);
        assert!(extracted.value(intermediate).producer.is_none());
        let WeightRef::Inline(owner) = &extracted.initializers[&weight] else {
            panic!("inline owner")
        };
        assert!(Arc::ptr_eq(owner, &payload));
        assert!(graph.value(intermediate).producer.is_some());
        for boundary in [
            vec![intermediate],
            vec![intermediate, intermediate],
            vec![intermediate, weight, output],
            vec![ValueId(u32::MAX)],
        ] {
            assert!(
                graph
                    .isolate_region(&[selected], &boundary, &[output])
                    .unwrap_err()
                    .to_string()
                    .contains("boundary")
            );
        }
    }
}
