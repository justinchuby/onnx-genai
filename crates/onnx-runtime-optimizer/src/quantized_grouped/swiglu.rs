//! Fuse two packed projections that share their activation and routing.

use onnx_runtime_ir::graph_rewrite::ClosedReplacement;
use onnx_runtime_ir::pattern::MatchSession;
use onnx_runtime_ir::quantized_grouped::{
    PACKED_EXPERT_MLP_OP, PACKED_OP, PACKED_SWIGLU_OP, recognize_packed,
};
use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, RUNTIME_DOMAIN, ValueId};

use crate::{OptimizationPass, PassContext, Result};

pub struct PackedGroupedSwiGluFusion {
    accepts: fn(&Node) -> bool,
}

impl PackedGroupedSwiGluFusion {
    pub fn selecting(accepts: fn(&Node) -> bool) -> Self {
        Self { accepts }
    }
}

fn producer(graph: &Graph, value: ValueId) -> Option<&Node> {
    graph.value(value).producer().map(|id| graph.node(id))
}

fn is_float32_projection(node: &Node) -> bool {
    onnx_runtime_ir::packed_arithmetic::ActivationArithmetic::from_node(node)
        == Ok(onnx_runtime_ir::packed_arithmetic::ActivationArithmetic::Float32)
        && matches!(node.attr("output_dtype"), None | Some(Attribute::Int(1)))
}

fn projection(graph: &Graph, value: ValueId) -> Option<(Node, Vec<NodeId>, [ValueId; 3])> {
    let node = producer(graph, value)?;
    let (mut source, packed) = if node.domain() == RUNTIME_DOMAIN
        && node.op_type == PACKED_OP
        && node.version == Some(1)
    {
        (Vec::new(), node.clone())
    } else {
        recognize_packed(graph, node).ok()?
    };
    let [Some(x), Some(w), Some(routes)] = packed.inputs() else {
        return None;
    };
    if packed.outputs() != [Some(value)]
        // The fused SwiGLU/ExpertMlp rewrites compute float32 activations and
        // emit float32 outputs; keep declared integer arithmetic or non-f32
        // output_dtype projections standalone so their contracts are preserved.
        || !is_float32_projection(&packed)
    {
        return None;
    }
    source.push(node.id());
    let inputs = [*x, *w, *routes];
    Some((packed, source, inputs))
}

fn recognize(
    graph: &Graph,
    root: &Node,
    activated: ValueId,
    other: ValueId,
) -> Option<ClosedReplacement> {
    let swish = producer(graph, activated)?;
    let [Some(gate_value)] = swish.inputs() else {
        return None;
    };
    if !swish.is_default_domain()
        || swish.op_type != "Swish"
        || graph
            .effective_opset(swish)
            .is_none_or(|version| version < 24)
        || !swish.overload.is_empty()
        || swish.outputs() != [Some(activated)]
        || !(swish.attributes.is_empty()
            || swish.attributes.len() == 1
                && matches!(swish.attr("alpha"), Some(Attribute::Float(alpha)) if *alpha == 1.0))
    {
        return None;
    }
    let (gate, gate_source, [activation, gate_bank, routes]) = projection(graph, *gate_value)?;
    let (up, up_source, [up_activation, up_bank, up_routes]) = projection(graph, other)?;
    if onnx_runtime_ir::quantized_grouped::skips_negative_one(&gate)
        != onnx_runtime_ir::quantized_grouped::skips_negative_one(&up)
        || gate.id() == up.id()
        || activation != up_activation
        || routes != up_routes
        || gate.attr("shape").and_then(Attribute::as_ints)?
            != up.attr("shape").and_then(Attribute::as_ints)?
    {
        return None;
    }
    let mut fused = root.clone();
    fused.set_domain(RUNTIME_DOMAIN);
    fused.op_type = PACKED_SWIGLU_OP.into();
    fused.version = Some(1);
    fused.set_inputs(vec![
        Some(activation),
        Some(gate_bank),
        Some(routes),
        Some(up_bank),
    ]);
    fused.attributes = gate.attributes.clone();
    fused
        .attributes
        .insert("up_format".into(), up.attr("format")?.clone());
    let mut source_nodes = vec![root.id(), swish.id()];
    source_nodes.extend(gate_source);
    source_nodes.extend(up_source);
    source_nodes.sort_unstable();
    source_nodes.dedup();
    Some(ClosedReplacement {
        source_nodes,
        replacement: fused,
    })
}

fn flatten(graph: &Graph, value: ValueId, width: i64) -> Option<(&Node, ValueId)> {
    let reshape = producer(graph, value)?;
    let [Some(data), Some(shape)] = reshape.inputs() else {
        return None;
    };
    (reshape.is_default_domain()
        && reshape.op_type == "Reshape"
        && reshape.overload.is_empty()
        && (reshape.attributes.is_empty()
            || reshape.attributes.len() == 1
                && reshape.attr("allowzero").and_then(Attribute::as_int) == Some(0))
        && super::literal(graph, &PassContext::new(), *shape)?.as_slice() == [-1, width])
    .then_some((reshape, *data))
}

fn gate_up(graph: &Graph, root: &Node) -> Option<ClosedReplacement> {
    if root.domain() == RUNTIME_DOMAIN
        && root.op_type == PACKED_SWIGLU_OP
        && root.version == Some(1)
        && is_float32_projection(root)
    {
        return Some(ClosedReplacement {
            source_nodes: vec![root.id()],
            replacement: root.clone(),
        });
    }
    let [Some(left), Some(right)] = root.inputs() else {
        return None;
    };
    if !root.is_default_domain()
        || root.op_type != "Mul"
        || !root.overload.is_empty()
        || !root.attributes.is_empty()
    {
        return None;
    }
    recognize(graph, root, *left, *right).or_else(|| recognize(graph, root, *right, *left))
}

fn expert_mlp(graph: &Graph, output: ValueId) -> Option<ClosedReplacement> {
    let (down, down_nodes, [flattened, down_bank, flattened_routes]) = projection(graph, output)?;
    let [groups, _, width] = down.attr("shape")?.as_ints()? else {
        return None;
    };
    let (reshape_activation, intermediate) = flatten(graph, flattened, *width)?;
    let (reshape_routes, routes) = flatten(graph, flattened_routes, 1)?;
    let gate = gate_up(graph, producer(graph, intermediate)?)?;
    let [gate_groups, gate_width, _] = gate.replacement.attr("shape")?.as_ints()? else {
        return None;
    };
    if onnx_runtime_ir::quantized_grouped::skips_negative_one(&down)
        != onnx_runtime_ir::quantized_grouped::skips_negative_one(&gate.replacement)
        || groups != gate_groups
        || width != gate_width
        || gate.replacement.inputs().get(2).copied().flatten() != Some(routes)
    {
        return None;
    }
    let mut fused = down.clone();
    fused.op_type = PACKED_EXPERT_MLP_OP.into();
    fused.set_inputs(gate.replacement.inputs().to_vec());
    fused.attributes = gate.replacement.attributes;
    fused
        .attributes
        .insert("down_format".into(), down.attr("format")?.clone());
    fused
        .attributes
        .insert("down_shape".into(), down.attr("shape")?.clone());
    fused.push_input(Some(down_bank));
    let mut source_nodes = gate.source_nodes;
    source_nodes.extend(down_nodes);
    source_nodes.extend([reshape_activation.id(), reshape_routes.id()]);
    source_nodes.sort_unstable();
    source_nodes.dedup();
    Some(ClosedReplacement {
        source_nodes,
        replacement: fused,
    })
}

fn standard<'a>(graph: &'a Graph, value: ValueId, op: &str) -> Option<&'a Node> {
    let node = producer(graph, value)?;
    (node.is_default_domain() && node.op_type == op && node.overload.is_empty()).then_some(node)
}

fn expert_mixture(graph: &Graph, output: ValueId) -> Option<ClosedReplacement> {
    let reduce = standard(graph, output, "ReduceSum")?;
    let [Some(product), Some(axes)] = reduce.inputs() else {
        return None;
    };
    if reduce.attributes.len() != 1
        || reduce.attr("keepdims").and_then(Attribute::as_int) != Some(0)
        || super::literal(graph, &PassContext::new(), *axes)?.as_slice() != [1]
    {
        return None;
    }
    let mul = standard(graph, *product, "Mul")?;
    let [Some(a), Some(b)] = mul.inputs() else {
        return None;
    };
    if !mul.attributes.is_empty() {
        return None;
    }
    let match_inputs = |projected, mixture| {
        let reshape = standard(graph, projected, "Reshape")?;
        let [Some(down), Some(shape)] = reshape.inputs() else {
            return None;
        };
        let [minus_one, selections, width] = super::literal(graph, &PassContext::new(), *shape)?
            .try_into()
            .ok()?;
        if minus_one != -1 || selections < 1 || width < 1 || !reshape.attributes.is_empty() {
            return None;
        }
        let weights = standard(graph, mixture, "Reshape")?;
        let [Some(coefficients), Some(shape)] = weights.inputs() else {
            return None;
        };
        if !weights.attributes.is_empty()
            || super::literal(graph, &PassContext::new(), *shape)?.as_slice() != [-1, selections, 1]
        {
            return None;
        }
        let mut mlp = expert_mlp(graph, *down)?;
        let [_, output_width, _] = mlp.replacement.attr("down_shape")?.as_ints()? else {
            return None;
        };
        let routes = mlp.replacement.inputs()[2]?;
        let route_info = graph.value(routes);
        let coefficient_info = graph.value(*coefficients);
        if *output_width != width
            || coefficient_info.dtype() != DataType::Float32
            || coefficient_info.shape() != route_info.shape()
            || !matches!(route_info.shape(), [_, Dim::Static(count)] if *count == selections as usize)
        {
            return None;
        }
        mlp.source_nodes
            .extend([reduce.id(), mul.id(), reshape.id(), weights.id()]);
        mlp.replacement.set_id(reduce.id());
        mlp.replacement.set_outputs(vec![Some(output)]);
        mlp.replacement.push_input(Some(*coefficients));
        mlp.replacement
            .attributes
            .insert("mixture_selections".into(), Attribute::Int(selections));
        Some(mlp)
    };
    match_inputs(*a, *b).or_else(|| match_inputs(*b, *a))
}

impl OptimizationPass for PackedGroupedSwiGluFusion {
    fn name(&self) -> &str {
        "PackedGroupedSwiGluFusion"
    }

    fn closed_replacements(&self, graph: &Graph) -> Result<Vec<ClosedReplacement>> {
        let matcher = MatchSession::new(graph)?;
        let mut taken = std::collections::HashSet::new();
        let mut proposals = Vec::new();
        for recognize in [
            expert_mixture as fn(&Graph, ValueId) -> Option<ClosedReplacement>,
            expert_mlp,
            |graph, output| gate_up(graph, producer(graph, output)?),
        ] {
            for root in graph.nodes().values() {
                let [Some(output)] = root.outputs() else {
                    continue;
                };
                let Some(proposal) = recognize(graph, *output) else {
                    continue;
                };
                if proposal.source_nodes.len() > 1
                    && proposal.source_nodes.iter().all(|id| !taken.contains(id))
                    && matcher
                        .first_escaping_use(&proposal.source_nodes, &[*output])
                        .is_none()
                    && (self.accepts)(&proposal.replacement)
                {
                    taken.extend(proposal.source_nodes.iter().copied());
                    proposals.push(proposal);
                }
            }
        }
        Ok(proposals)
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        for ClosedReplacement {
            source_nodes,
            replacement,
        } in self.closed_replacements(graph)?
        {
            let root = replacement.id();
            let dead: Vec<_> = source_nodes.into_iter().filter(|&id| id != root).collect();
            graph.replace_node(root, replacement);
            graph.remove_nodes(&dead);
            graph.ensure_opset_import(RUNTIME_DOMAIN, 1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gated(arithmetic: Option<(&str, i64)>) -> Graph {
        let shape = |dims: &[usize]| dims.iter().copied().map(Dim::Static).collect();
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 24);
        graph.set_opset_import(RUNTIME_DOMAIN, 1);
        let x = graph.create_named_value("x", DataType::Float32, shape(&[3, 32]));
        let routes = graph.create_named_value("routes", DataType::Int64, shape(&[3, 2]));
        let gate_bank = graph.create_named_value("gate_bank", DataType::Uint8, shape(&[272]));
        let up_bank = graph.create_named_value("up_bank", DataType::Uint8, shape(&[272]));
        let projected = || shape(&[3, 2, 4]);
        let gate = graph.create_value(DataType::Float32, projected());
        let up = graph.create_value(DataType::Float32, projected());
        let activated = graph.create_value(DataType::Float32, projected());
        let output = graph.create_named_value("output", DataType::Float32, projected());
        for value in [x, routes, gate_bank, up_bank] {
            graph.add_input(value);
        }
        graph.add_output(output);
        for (bank, projected) in [(gate_bank, gate), (up_bank, up)] {
            let mut node = Node::new(
                NodeId(0),
                PACKED_OP,
                vec![Some(x), Some(bank), Some(routes)],
                vec![projected],
            );
            node.set_domain(RUNTIME_DOMAIN);
            node.version = Some(1);
            node.attributes
                .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
            node.attributes
                .insert("shape".into(), Attribute::Ints(vec![2, 4, 32]));
            if let Some((name, layout)) = arithmetic {
                node.attributes.insert(
                    onnx_runtime_ir::packed_arithmetic::ATTRIBUTE.into(),
                    Attribute::String(name.as_bytes().to_vec()),
                );
                node.attributes.insert(
                    onnx_runtime_ir::packed_arithmetic::LAYOUT_ATTRIBUTE.into(),
                    Attribute::Int(layout),
                );
            }
            graph.insert_node(node);
        }
        graph.insert_node(Node::new(
            NodeId(0),
            "Swish",
            vec![Some(gate)],
            vec![activated],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(activated), Some(up)],
            vec![output],
        ));
        graph
    }

    #[test]
    fn swiglu_fuses_float32_projections_and_declines_declared_integer_arithmetic() {
        for (arithmetic, fused) in [
            (None, true),
            (Some(("float32", 1)), true),
            (Some(("q8_0", 2)), false),
            (Some(("q8_k", 3)), false),
        ] {
            let mut graph = gated(arithmetic);
            PackedGroupedSwiGluFusion::selecting(|_| true)
                .run(&mut graph, &PassContext::new())
                .unwrap();
            let swiglu = graph
                .nodes()
                .values()
                .filter(|node| node.op_type == PACKED_SWIGLU_OP)
                .count();
            let standalone = graph
                .nodes()
                .values()
                .filter(|node| node.op_type == PACKED_OP)
                .count();
            assert_eq!(
                (swiglu, standalone),
                if fused { (1, 0) } else { (0, 2) },
                "{arithmetic:?}"
            );
            graph.validate().unwrap();
        }

        // Non-Float32 `output_dtype` (e.g. FLOAT16 = 10) must not be silently dropped by fusion.
        let mut half_out = gated(Some(("float32", 1)));
        for mut node in half_out.nodes_mut() {
            if node.op_type == PACKED_OP {
                node.attributes_mut()
                    .insert("output_dtype".into(), Attribute::Int(10));
            }
        }
        PackedGroupedSwiGluFusion::selecting(|_| true)
            .run(&mut half_out, &PassContext::new())
            .unwrap();
        assert_eq!(
            half_out
                .nodes()
                .values()
                .filter(|node| node.op_type == PACKED_SWIGLU_OP)
                .count(),
            0
        );
    }
}
