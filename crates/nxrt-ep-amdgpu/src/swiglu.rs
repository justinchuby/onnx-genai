use std::{collections::HashSet, sync::LazyLock};

use nxrt_ir::graph_rewrite::{self, ClosedReplacement, OptimizationPass, PassContext};
use nxrt_ir::pattern::{BoundaryPolicy, MatchBudgetScope, MatchOptions, MatchSession, Pattern};
use nxrt_ir::{Attribute, Graph, Node, ValueId};

use crate::fp32_pair;

const DOMAIN: &str = "pkg.nxrt._private.amdgpu";
pub(crate) const OP: &str = "SwishMul";

static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        r"
        (gate, up) => {
            activated = Swish(gate)
            y = Mul(activated, up) | Mul(up, activated)
            return y
        }",
    )
    .expect("AMD SwishMul region pattern must compile")
});

pub(crate) struct Fuse;

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "amdgpu-fuse-swish-mul"
    }

    fn run(&self, _: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
        // The strict Device adapter owns validation and binding of the proposal.
        Ok(())
    }

    fn closed_replacements(&self, graph: &Graph) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
        if graph.opset_import("") != Some(crate::ONNX_OPSET) {
            return Ok(Vec::new());
        }
        let session = MatchSession::new(graph)?;
        let mut claimed = HashSet::new();
        let mut replacements = Vec::new();
        for matched in session.find_matches(
            &PATTERN,
            MatchOptions {
                boundary: BoundaryPolicy::OrtBoundary,
                budget_scope: MatchBudgetScope::Root,
                ..Default::default()
            },
        )? {
            if matched.nodes().iter().any(|id| {
                let node = graph.node(*id);
                claimed.contains(id)
                    || node.has_runtime_artifact()
                    || !node.overload.is_empty()
                    || graph.effective_opset(node) != Some(crate::ONNX_OPSET)
                    || match node.op_type.as_str() {
                        "Swish" => node.attributes.iter().any(|(name, attr)| {
                            name != "alpha"
                                || !matches!(attr, Attribute::Float(alpha) if *alpha == 1.0)
                        }),
                        _ => !node.attributes.is_empty(),
                    }
            }) {
                continue;
            }
            let capture = |name| {
                matched.value(name).map(|value| {
                    value
                        .expect("fixed SwishMul pattern captures every slot")
                        .id()
                })
            };
            let (gate, up, activated, y) = (
                capture("gate")?,
                capture("up")?,
                capture("activated")?,
                capture("y")?,
            );
            if (!graph.value(y).is_graph_output() && graph.uses(y).is_empty())
                || !check_metadata(graph, [gate, up, activated, y])
            {
                continue;
            }
            let mut replacement = Node::new(
                graph
                    .value(y)
                    .producer()
                    .expect("pattern output has a producer"),
                OP,
                vec![Some(gate), Some(up)],
                vec![y],
            );
            replacement.set_domain(DOMAIN);
            replacement.version = Some(1);
            replacement.set_required_runtime_artifact(std::sync::Arc::new(Slots { gate, up, y }));
            claimed.extend(matched.nodes().iter().copied());
            replacements.push(ClosedReplacement {
                source_nodes: matched.nodes().to_vec(),
                replacement,
            });
        }
        Ok(replacements)
    }
}

fn check_metadata<const N: usize>(graph: &Graph, operands: [ValueId; N]) -> bool {
    let Some((&gate, others)) = operands.split_first() else {
        return false;
    };
    others
        .iter()
        .all(|&id| fp32_pair::check_values(OP, graph.value(gate), graph.value(id)).is_ok())
}

#[derive(PartialEq, Eq)]
struct Slots {
    gate: ValueId,
    up: ValueId,
    y: ValueId,
}

pub(crate) fn matches(node: &Node) -> bool {
    node.domain() == DOMAIN && node.op_type == OP
}

pub(crate) fn check_node(graph: &Graph, node: &Node, opset: u64) -> Result<(), &'static str> {
    let ([Some(gate), Some(up)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return Err("bind the two proved SwishMul operands and one result");
    };
    let slots = Slots {
        gate: *gate,
        up: *up,
        y: *y,
    };
    if !matches(node)
        || opset != 1
        || !node.overload.is_empty()
        || !node.attributes.is_empty()
        || !graph.owns_required_runtime_artifact(node)
        || node.runtime_artifact::<Slots>() != Some(&slots)
    {
        return Err(
            "SwishMul requires graph-owned proof and original ordered slots; compile the closed standard Swish and Mul source nodes",
        );
    }
    if !check_metadata(graph, [*gate, *up, *y]) {
        return Err("bind equally shaped dense FP32 gate, up and result tensors to SwishMul");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Dim, NodeId};

    fn fixture(reverse: bool, alpha: Option<f32>, bad_shape: bool, escape: bool) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let s = Dim::Symbolic(graph.intern_symbol("s"));
        let shape = vec![1.into(), s, 9.into()];
        let gate = graph.create_value(DataType::Float32, shape.clone());
        let up = graph.create_value(
            DataType::Float32,
            if bad_shape {
                vec![9.into()]
            } else {
                shape.clone()
            },
        );
        let act = graph.create_value(DataType::Float32, shape.clone());
        let y = graph.create_value(DataType::Float32, shape);
        graph.set_inputs(vec![gate, up]);
        graph.set_outputs(if escape { vec![y, act] } else { vec![y] });
        let mut swish = Node::new(NodeId(0), "Swish", vec![Some(gate)], vec![act]);
        if let Some(alpha) = alpha {
            swish
                .attributes
                .insert("alpha".into(), Attribute::Float(alpha));
        }
        graph.insert_node(swish);
        let inputs = if reverse { [up, act] } else { [act, up] };
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            inputs.map(Some).to_vec(),
            vec![y],
        ));
        graph
    }

    #[test]
    fn both_operand_orders_require_closed_default_alpha_and_equal_shapes() {
        for (reverse, alpha) in [(false, None), (true, Some(1.0))] {
            let graph = fixture(reverse, alpha, false, false);
            let [proposal] = Fuse
                .closed_replacements(&graph)
                .unwrap()
                .try_into()
                .ok()
                .unwrap();
            assert_eq!(
                proposal.replacement.input_values().collect::<Vec<_>>(),
                graph.inputs()
            );
            assert_eq!(
                proposal.replacement.output_values().collect::<Vec<_>>(),
                graph.outputs()
            );
            assert_eq!(proposal.source_nodes.len(), 2);
            assert!(check_node(&graph, &proposal.replacement, 1).is_err());
        }
        for graph in [
            fixture(false, Some(2.0), false, false),
            fixture(false, Some(f32::NAN), false, false),
            fixture(false, None, true, false),
            fixture(false, None, false, true),
        ] {
            assert!(Fuse.closed_replacements(&graph).unwrap().is_empty());
        }
    }
}
