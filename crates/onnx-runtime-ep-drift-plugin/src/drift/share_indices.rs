//! Share identical, deterministic index expressions before Metal lowering.
use std::collections::HashMap;

use onnx_runtime_ir::graph_rewrite::{OptimizationPass, OptimizerError, PassContext, Result};
use onnx_runtime_ir::{Attribute, DataType, Graph, WeightRef, as_static_shape};

pub(super) struct ShareIndexExpressions;

impl OptimizationPass for ShareIndexExpressions {
    fn name(&self) -> &str {
        "ShareIndexExpressions"
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let order = graph
            .topological_order()
            .map_err(|error| OptimizerError::Fusion(error.to_string()))?;
        let mut literals = HashMap::new();
        let mut compiled = HashMap::new();
        let mut redundant = Vec::new();
        for id in order {
            let node = graph.node(id);
            let [Some(output)] = node.outputs() else {
                continue;
            };
            let output = *output;
            if !node.is_default_domain()
                || !node.overload.is_empty()
                || node.has_runtime_artifact()
                || graph.outputs().contains(&output)
                || !matches!(
                    graph.value(output).dtype(),
                    DataType::Int64 | DataType::Bool
                )
                || !matches!(
                    node.op_type.as_str(),
                    "Add"
                        | "Sub"
                        | "Mul"
                        | "Div"
                        | "Mod"
                        | "Min"
                        | "Max"
                        | "Range"
                        | "Slice"
                        | "Concat"
                        | "Gather"
                        | "GatherElements"
                        | "Reshape"
                        | "Unsqueeze"
                        | "Squeeze"
                        | "Expand"
                        | "Shape"
                        | "Where"
                        | "And"
                        | "Or"
                        | "Not"
                        | "Equal"
                        | "Less"
                        | "LessOrEqual"
                        | "Greater"
                        | "GreaterOrEqual"
                )
                || node.inputs().iter().flatten().any(|&input| {
                    !matches!(graph.value(input).dtype(), DataType::Int64 | DataType::Bool)
                })
            {
                continue;
            }
            let Some(mut attributes) = node
                .attributes
                .iter()
                .map(|(key, attr)| {
                    let data = match attr {
                        Attribute::Int(value) => (true, vec![*value]),
                        Attribute::Ints(values) => (false, values.clone()),
                        _ => return None,
                    };
                    Some((key.clone(), data))
                })
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            attributes.sort_unstable();
            let inputs: Vec<_> = node
                .inputs()
                .iter()
                .map(|input| {
                    input.map(|port| {
                        if graph.is_constant_initializer(port)
                            && let Some(WeightRef::Inline(data)) = graph.initializers().get(&port)
                            && data.data.len() <= 64
                        {
                            *literals
                                .entry((data.dtype, data.dims.clone(), data.data.to_vec()))
                                .or_insert(port)
                        } else {
                            port
                        }
                    })
                })
                .collect();
            let value = graph.value(output);
            let Some(shape) = value
                .tensor_shape()
                .and_then(|shape| as_static_shape(shape))
            else {
                continue;
            };
            let key = (
                node.op_type.clone(),
                graph.effective_opset(node),
                attributes,
                inputs,
                value.dtype(),
                shape,
            );
            match compiled.entry(key) {
                std::collections::hash_map::Entry::Occupied(previous) => {
                    graph.replace_all_uses(output, *previous.get());
                    redundant.push(id);
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(output);
                }
            }
        }
        graph.remove_nodes(&redundant);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Node, NodeId, TensorData, static_shape};

    #[test]
    fn shares_typed_integer_literals_and_keeps_output_identity() {
        let mut graph = Graph::default();
        graph.set_opset_import(String::new(), 29);
        let input = graph.create_value(DataType::Int64, static_shape([2]));
        graph.add_input(input);
        let mut out = Vec::new();
        for (id, literal) in [1_i64, 1, 2, 1].into_iter().enumerate() {
            let scalar = graph.create_value(DataType::Int64, static_shape([]));
            let data =
                TensorData::from_raw(DataType::Int64, vec![], literal.to_le_bytes().to_vec());
            graph.set_initializer(scalar, WeightRef::Inline(data.into()));
            let output = graph.create_value(DataType::Int64, static_shape([2]));
            graph.insert_node(Node::new(
                NodeId(id as u32),
                "Add",
                vec![Some(input), Some(scalar)],
                vec![output],
            ));
            out.push(output);
        }
        let result = graph.create_value(DataType::Int64, static_shape([2]));
        graph.insert_node(Node::new(
            NodeId(4),
            "Add",
            vec![Some(out[1]), Some(out[2])],
            vec![result],
        ));
        graph.add_output(result);
        graph.add_output(out[3]);

        ShareIndexExpressions
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.nodes().len(), 4);
        assert_eq!(
            graph.node(NodeId(4)).inputs(),
            &[Some(out[0]), Some(out[2])]
        );
        assert_eq!(graph.outputs(), &[result, out[3]]);
        assert!(graph.validate().is_ok());
    }
}
