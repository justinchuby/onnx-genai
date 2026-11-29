//! Owning, edge-consistent graph extraction for graph-backed compilation.
use crate::{Graph, IrError, NodeId, ValueId};
use std::collections::HashSet;

impl Graph {
    /// Isolate one node and all its nested bodies without changing graph-local
    /// identities, symbols, names or ordered output slots. Root inputs are the
    /// explicit boundary; immutable source owners remain shared in initializers.
    pub fn isolate_node(&self, node: NodeId, boundary: &[ValueId]) -> Result<Graph, IrError> {
        let operation = self.try_node(node).ok_or(IrError::UnknownNode(node))?;
        let fail = |reason| IrError::GraphExtraction { node, reason };
        let mut keep = HashSet::new();
        for &value in boundary {
            if self.try_value(value).is_none() {
                return Err(fail(format!("boundary value {value:?} is not live")));
            }
            if !keep.insert(value) {
                return Err(fail(format!("boundary repeats value {value:?}")));
            }
        }
        for dependency in operation.input_values().chain(
            self.captured_inputs_by_node()
                .get(&node)
                .into_iter()
                .flatten()
                .copied(),
        ) {
            if !keep.contains(&dependency) {
                return Err(fail(format!(
                    "boundary omits dependency {dependency:?} ({:?})",
                    self.value(dependency).name
                )));
            }
        }
        let outputs: Vec<_> = operation.output_values().collect();
        for &value in &outputs {
            if keep.contains(&value) {
                return Err(fail(format!(
                    "output {value:?} cannot be an input boundary"
                )));
            }
            keep.insert(value);
        }
        let mut graph = self.clone();
        // Protect retained values from orphan collection while disconnecting
        // every unrelated producer and consumer.
        graph.set_inputs(boundary.to_vec());
        graph.set_outputs(outputs);
        graph.initializers.retain(|value, _| keep.contains(value));
        graph
            .sparse_initializers
            .retain(|value, _| keep.contains(value));
        let removed: Vec<_> = graph.nodes.keys().filter(|&id| id != node).collect();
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
            .isolate_node(selected, &[intermediate, weight])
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
                    .isolate_node(selected, &boundary)
                    .unwrap_err()
                    .to_string()
                    .contains("boundary")
            );
        }
    }
}
