//! Fuse two packed projections that share their activation and routing.

use onnx_runtime_ir::graph_rewrite::ClosedReplacement;
use onnx_runtime_ir::pattern::MatchSession;
use onnx_runtime_ir::quantized_grouped::{PACKED_OP, PACKED_SWIGLU_OP, recognize_packed};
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

impl OptimizationPass for PackedGroupedSwiGluFusion {
    fn name(&self) -> &str {
        "PackedGroupedSwiGluFusion"
    }

    fn closed_replacements(&self, graph: &Graph) -> Result<Vec<ClosedReplacement>> {
        let matcher = MatchSession::new(graph)?;
        Ok(graph
            .nodes
            .values()
            .filter_map(|root| {
                let ([Some(left), Some(right)], [Some(output)]) =
                    (root.inputs.as_slice(), root.outputs.as_slice())
                else {
                    return None;
                };
                if !root.is_default_domain()
                    || root.op_type != "Mul"
                    || !root.overload.is_empty()
                    || !root.attributes.is_empty()
                {
                    return None;
                }
                let proposal = recognize(graph, root, *left, *right)
                    .or_else(|| recognize(graph, root, *right, *left))?;
                (matcher
                    .first_escaping_use(&proposal.source_nodes, &[*output])
                    .is_none()
                    && (self.accepts)(&proposal.replacement))
                .then_some(proposal)
            })
            .collect())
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
