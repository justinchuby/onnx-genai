//! Fuse two packed projections that share their activation and routing.

use onnx_runtime_ir::graph_rewrite::ClosedReplacement;
use onnx_runtime_ir::pattern::MatchSession;
use onnx_runtime_ir::quantized_grouped::{
    PACKED_EXPERT_MLP_OP, PACKED_OP, PACKED_SWIGLU_OP, recognize_packed,
};
use onnx_runtime_ir::{Attribute, Graph, Node, NodeId, RUNTIME_DOMAIN, ValueId};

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
    graph.value(value).producer.map(|id| graph.node(id))
}

fn projection(graph: &Graph, value: ValueId) -> Option<(Node, Vec<NodeId>, [ValueId; 3])> {
    let node = producer(graph, value)?;
    let (mut source, packed) =
        if node.domain == RUNTIME_DOMAIN && node.op_type == PACKED_OP && node.version == Some(1) {
            (Vec::new(), node.clone())
        } else {
            recognize_packed(graph, node).ok()?
        };
    let [Some(x), Some(w), Some(routes)] = packed.inputs.as_slice() else {
        return None;
    };
    if packed.outputs.as_slice() != [Some(value)] {
        return None;
    }
    source.push(node.id);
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
    let [Some(gate_value)] = swish.inputs.as_slice() else {
        return None;
    };
    if !swish.is_default_domain()
        || swish.op_type != "Swish"
        || graph
            .effective_opset(swish)
            .is_none_or(|version| version < 24)
        || !swish.overload.is_empty()
        || swish.outputs.as_slice() != [Some(activated)]
        || !(swish.attributes.is_empty()
            || swish.attributes.len() == 1
                && matches!(swish.attr("alpha"), Some(Attribute::Float(alpha)) if *alpha == 1.0))
    {
        return None;
    }
    let (gate, gate_source, [activation, gate_bank, routes]) = projection(graph, *gate_value)?;
    let (up, up_source, [up_activation, up_bank, up_routes]) = projection(graph, other)?;
    if gate.id == up.id
        || activation != up_activation
        || routes != up_routes
        || gate.attr("shape").and_then(Attribute::as_ints)?
            != up.attr("shape").and_then(Attribute::as_ints)?
    {
        return None;
    }
    let mut fused = root.clone();
    fused.domain = RUNTIME_DOMAIN.into();
    fused.op_type = PACKED_SWIGLU_OP.into();
    fused.version = Some(1);
    fused.inputs = vec![
        Some(activation),
        Some(gate_bank),
        Some(routes),
        Some(up_bank),
    ];
    fused.attributes = gate.attributes.clone();
    fused
        .attributes
        .insert("up_format".into(), up.attr("format")?.clone());
    let mut source_nodes = vec![root.id, swish.id];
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
    let [Some(data), Some(shape)] = reshape.inputs.as_slice() else {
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
    if root.domain == RUNTIME_DOMAIN && root.op_type == PACKED_SWIGLU_OP && root.version == Some(1)
    {
        return Some(ClosedReplacement {
            source_nodes: vec![root.id],
            replacement: root.clone(),
        });
    }
    let [Some(left), Some(right)] = root.inputs.as_slice() else {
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
    if groups != gate_groups
        || width != gate_width
        || gate.replacement.inputs.get(2).copied().flatten() != Some(routes)
    {
        return None;
    }
    let mut fused = down.clone();
    fused.op_type = PACKED_EXPERT_MLP_OP.into();
    fused.attributes = gate.replacement.attributes;
    fused
        .attributes
        .insert("down_format".into(), down.attr("format")?.clone());
    fused
        .attributes
        .insert("down_shape".into(), down.attr("shape")?.clone());
    fused.inputs = gate.replacement.inputs;
    fused.inputs.push(Some(down_bank));
    let mut source_nodes = gate.source_nodes;
    source_nodes.extend(down_nodes);
    source_nodes.extend([reshape_activation.id, reshape_routes.id]);
    source_nodes.sort_unstable();
    source_nodes.dedup();
    Some(ClosedReplacement {
        source_nodes,
        replacement: fused,
    })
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
            expert_mlp as fn(&Graph, ValueId) -> Option<ClosedReplacement>,
            |graph, output| gate_up(graph, producer(graph, output)?),
        ] {
            for root in graph.nodes.values() {
                let [Some(output)] = root.outputs.as_slice() else {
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
            let root = replacement.id;
            let dead: Vec<_> = source_nodes.into_iter().filter(|&id| id != root).collect();
            graph.replace_node(root, replacement);
            graph.remove_nodes(&dead);
            graph
                .opset_imports
                .entry(RUNTIME_DOMAIN.into())
                .or_insert(1);
        }
        Ok(())
    }
}
