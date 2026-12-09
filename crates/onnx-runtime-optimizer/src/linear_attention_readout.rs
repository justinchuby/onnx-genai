//! Recognize a private FP32 normalized, gated readout of LinearAttention.

use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, RUNTIME_DOMAIN, ValueId, WeightRef,
    graph_rewrite::ClosedReplacement, linear_attention::READOUT_OP, pattern::MatchSession,
};

use crate::{OptimizationPass, PassContext, Result};

pub struct LinearAttentionReadoutFusion;

fn standard(graph: &Graph, node: &Node, op: &str, minimum_opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == op
        && graph
            .effective_opset(node)
            .is_some_and(|v| v >= minimum_opset)
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
}

fn reshape(graph: &Graph, node: &Node) -> Option<(ValueId, Vec<i64>)> {
    let [Some(data), Some(target)] = node.inputs.as_slice() else {
        return None;
    };
    if !standard(graph, node, "Reshape", 14)
        || !node
            .attributes
            .iter()
            .all(|(name, value)| name == "allowzero" && value.as_int() == Some(0))
        || graph.value(*target).dtype != DataType::Int64
        || !graph.is_constant_initializer(*target)
    {
        return None;
    }
    let WeightRef::Inline(value) = graph.initializers.get(target)? else {
        return None;
    };
    let values = onnx_runtime_ir::read_vec_le::<i64>(&value.data).ok()?;
    (value.dims.as_slice() == [values.len()]).then_some((*data, values))
}

fn recognize(
    graph: &Graph,
    root: &Node,
    weighted: ValueId,
    activated: ValueId,
) -> Option<ClosedReplacement> {
    let producer = |value| graph.value(value).producer.map(|id| graph.node(id));
    let rms = producer(weighted)?;
    let [Some(readout), Some(scale)] = rms.inputs.as_slice() else {
        return None;
    };
    if !standard(graph, rms, "RMSNormalization", 23)
        || rms.outputs.as_slice() != [Some(weighted)]
        || !rms
            .attributes
            .keys()
            .all(|k| matches!(k.as_str(), "epsilon" | "axis" | "stash_type"))
        || rms
            .attr("axis")
            .is_some_and(|v| !matches!(v.as_int(), Some(-1 | 3)))
        || rms
            .attr("stash_type")
            .is_some_and(|v| v.as_int() != Some(1))
    {
        return None;
    }
    let epsilon = match rms.attr("epsilon") {
        None => 1e-5,
        Some(value) => value.as_float().filter(|e| e.is_finite() && *e >= 0.0)?,
    };
    let act = producer(activated)?;
    let [Some(gate)] = act.inputs.as_slice() else {
        return None;
    };
    let sigmoid = standard(graph, act, "Sigmoid", 13) && act.attributes.is_empty();
    if act.outputs.as_slice() != [Some(activated)]
        || !(sigmoid
            || standard(graph, act, "Swish", 24)
                && act.attributes.iter().all(|(k, v)| {
                    k == "alpha" && matches!(v, Attribute::Float(alpha) if *alpha == 1.0)
                }))
    {
        return None;
    }
    let split = producer(*readout)?;
    let (original, target) = reshape(graph, split)?;
    let [0, 0, heads, width] = target.as_slice() else {
        return None;
    };
    let [Some(input), Some(_)] = root.inputs.as_slice() else {
        return None;
    };
    let [Some(output)] = root.outputs.as_slice() else {
        return None;
    };
    if *heads <= 0 || *width <= 0 {
        return None;
    }
    let reshape_output = [0, 0, heads.checked_mul(*width)?];
    if reshape(graph, root)?.1 != reshape_output {
        return None;
    }
    let shape = graph.value(*readout).tensor_shape()?;
    if [
        *readout, *scale, *gate, weighted, activated, original, *input, *output,
    ]
    .into_iter()
    .any(|id| graph.value(id).dtype != DataType::Float32)
        || graph.value(*gate).tensor_shape()? != shape
        || graph.value(*scale).tensor_shape()?.as_slice()
            != [Dim::Static(usize::try_from(*width).ok()?)]
    {
        return None;
    }
    let attention = producer(original)?;
    if !standard(graph, attention, "LinearAttention", 29)
        || attention.outputs.first().copied().flatten() != Some(original)
        || attention.inputs.len() > 6
    {
        return None;
    }
    let geometry = onnx_runtime_ir::linear_attention::Heads::from_node(attention, Some(29)).ok()?;
    if geometry.output != usize::try_from(*heads).ok()? {
        return None;
    }
    let multiply = producer(*input)?;
    let mut replacement = attention.clone();
    replacement.id = root.id;
    replacement.op_type = READOUT_OP.into();
    replacement.domain = RUNTIME_DOMAIN.into();
    replacement.version = Some(1);
    replacement.inputs.resize(6, None);
    replacement.inputs.extend([Some(*scale), Some(*gate)]);
    replacement.outputs[0] = Some(*output);
    replacement
        .attributes
        .insert("readout_epsilon".into(), Attribute::Float(epsilon));
    replacement
        .attributes
        .insert("readout_gate".into(), Attribute::Int(i64::from(sigmoid)));
    Some(ClosedReplacement {
        source_nodes: vec![attention.id, split.id, rms.id, act.id, multiply.id, root.id],
        replacement,
    })
}

impl OptimizationPass for LinearAttentionReadoutFusion {
    fn name(&self) -> &str {
        "LinearAttentionReadoutFusion"
    }

    fn closed_replacements(&self, graph: &Graph) -> Result<Vec<ClosedReplacement>> {
        let matcher = MatchSession::new(graph)?;
        let mut proposals = Vec::new();
        let mut taken = std::collections::HashSet::new();
        for root in graph
            .nodes
            .values()
            .filter(|node| node.op_type == "Reshape")
        {
            let Some((product, _)) = reshape(graph, root) else {
                continue;
            };
            let Some(mul) = graph.value(product).producer.map(|id| graph.node(id)) else {
                continue;
            };
            let [Some(left), Some(right)] = mul.inputs.as_slice() else {
                continue;
            };
            if !standard(graph, mul, "Mul", 13)
                || !mul.attributes.is_empty()
                || mul.outputs.as_slice() != [Some(product)]
            {
                continue;
            }
            let Some(proposal) = recognize(graph, root, *left, *right)
                .or_else(|| recognize(graph, root, *right, *left))
            else {
                continue;
            };
            let visible: Vec<_> = proposal.replacement.output_values().collect();
            if proposal.source_nodes.iter().all(|id| !taken.contains(id))
                && matcher
                    .first_escaping_use(&proposal.source_nodes, &visible)
                    .is_none()
            {
                taken.extend(proposal.source_nodes.iter().copied());
                proposals.push(proposal);
            }
        }
        Ok(proposals)
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let proposals = self.closed_replacements(graph)?;
        if !proposals.is_empty() {
            let outputs = graph.outputs.iter().copied().collect();
            graph.replace_node_groups(
                proposals
                    .into_iter()
                    .map(|proposal| (proposal.source_nodes, proposal.replacement))
                    .collect(),
                &outputs,
            );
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
    use onnx_runtime_ir::{NodeId, TensorData, static_shape};
    use std::sync::Arc;

    #[test]
    fn readout_preserves_state_and_declines_an_escaping_attention_value() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 29);
        let mut arg = |dims: &[usize]| {
            let id = graph.create_value(DataType::Float32, static_shape(dims.iter().copied()));
            graph.add_input(id);
            id
        };
        let q = arg(&[1, 2, 8]);
        let k = arg(&[1, 2, 8]);
        let v = arg(&[1, 2, 8]);
        let gate = arg(&[1, 2, 2, 4]);
        let scale = arg(&[4]);
        let output = graph.create_value(DataType::Float32, static_shape([1, 2, 8]));
        let state = graph.create_value(DataType::Float32, static_shape([1, 2, 4, 4]));
        let mut attention = Node::new(
            NodeId(0),
            "LinearAttention",
            vec![Some(q), Some(k), Some(v)],
            vec![output, state],
        );
        attention
            .attributes
            .insert("q_num_heads".into(), Attribute::Int(2));
        attention
            .attributes
            .insert("kv_num_heads".into(), Attribute::Int(2));
        attention
            .attributes
            .insert("update_rule".into(), Attribute::String(b"linear".to_vec()));
        graph.insert_node(attention);
        let shape = |graph: &mut Graph, dims: &[i64]| {
            let id = graph.create_value(DataType::Int64, static_shape([dims.len()]));
            let bytes = dims.iter().flat_map(|n| n.to_le_bytes()).collect();
            graph.set_initializer(
                id,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![dims.len()],
                    bytes,
                ))),
            );
            id
        };
        let tensor =
            |graph: &mut Graph| graph.create_value(DataType::Float32, static_shape([1, 2, 2, 4]));
        let split = tensor(&mut graph);
        let split_shape = shape(&mut graph, &[0, 0, 2, 4]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(output), Some(split_shape)],
            vec![split],
        ));
        let rms = tensor(&mut graph);
        graph.insert_node(Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(split), Some(scale)],
            vec![rms],
        ));
        let activated = tensor(&mut graph);
        graph.insert_node(Node::new(
            NodeId(0),
            "Swish",
            vec![Some(gate)],
            vec![activated],
        ));
        let product = tensor(&mut graph);
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(activated), Some(rms)],
            vec![product],
        ));
        let flatten_shape = shape(&mut graph, &[0, 0, 8]);
        let readout = graph.create_value(DataType::Float32, static_shape([1, 2, 8]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(product), Some(flatten_shape)],
            vec![readout],
        ));
        graph.set_outputs(vec![readout, state]);

        let matched = LinearAttentionReadoutFusion
            .closed_replacements(&graph)
            .unwrap();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].source_nodes.len(), 6);
        assert_eq!(matched[0].replacement.outputs, [Some(readout), Some(state)]);
        assert_eq!(
            matched[0].replacement.inputs[6..],
            [Some(scale), Some(gate)]
        );
        graph.add_output(output);
        assert!(
            LinearAttentionReadoutFusion
                .closed_replacements(&graph)
                .unwrap()
                .is_empty()
        );
    }
}
