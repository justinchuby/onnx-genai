//! Fold proved expert-bank transposes into standard GroupedMatMul orientation.
//! This removes no routing, bias, or arithmetic boundary and owns no payloads.
use std::collections::HashSet;

use onnx_runtime_ir::{Attribute, Graph, Node, NodeId, ValueId};

use crate::{OptimizationPass, OptimizerError, PassContext, Result};

pub struct GroupedMatMulTransposeFusion;

struct Candidate {
    replacement: Node,
    bypassed: Vec<NodeId>,
}

fn candidate(graph: &Graph, root: &Node) -> std::result::Result<Candidate, &'static str> {
    if root.op_type != "GroupedMatMul"
        || !root.is_default_domain()
        || !root.overload.is_empty()
        || graph.effective_opset(root) != Some(29)
        || root.attributes.keys().any(|key| key != "transB")
    {
        return Err("expected standard GroupedMatMul-29 with only transB");
    }
    let op = onnx_runtime_ir::packed_routed::Op::from_node(root)
        .map_err(|_| "transB must be an INT; preserve the standard orientation contract")?;
    let onnx_runtime_ir::packed_routed::Op::GroupedMatMul { mut transposed } = op else {
        return Err("expected a grouped projection orientation");
    };
    let (x, mut weight, routes, bias) = match root.inputs() {
        [Some(x), Some(w), Some(routes)] => (*x, *w, *routes, None),
        [Some(x), Some(w), Some(routes), bias] => (*x, *w, *routes, *bias),
        _ => return Err("expected activation, bank, routes and optional bias inputs"),
    };
    let [Some(output)] = root.outputs() else {
        return Err("expected one grouped output");
    };
    for id in root
        .inputs()
        .iter()
        .flatten()
        .chain(std::iter::once(output))
    {
        if graph.try_value(*id).is_none() {
            return Err("grouped input/output is not live; supply a complete graph");
        }
    }
    let mut dtypes = vec![
        graph.value(x).dtype(),
        graph.value(weight).dtype(),
        graph.value(routes).dtype(),
    ];
    if let Some(bias) = bias {
        dtypes.push(graph.value(bias).dtype());
    }
    op.validate_dtypes(&dtypes).map_err(
        |_| "grouped operands must retain matching supported floating dtypes and integer routes",
    )?;
    if graph.value(*output).dtype() != graph.value(x).dtype() {
        return Err("grouped output dtype must match activation; preserve source dtype");
    }
    let mut bypassed = Vec::new();
    while let Some(id) = graph.value(weight).producer() {
        // run() rejects cycles topologically; explain_at() must also remain
        // bounded when diagnosing an invalid source graph on its own.
        if bypassed.len() >= graph.num_nodes() {
            return Err("bank transpose chain is cyclic; validate and repair the source graph");
        }
        let node = graph
            .try_node(id)
            .ok_or("bank producer is not live; validate and repair the source graph edges")?;
        if node.op_type != "Transpose" {
            break;
        }
        if !node.is_default_domain()
            || !node.overload.is_empty()
            || !matches!(graph.effective_opset(node), Some(1..=29))
            || node.attributes.len() != 1
            || node.attr("perm").and_then(Attribute::as_ints) != Some(&[0, 2, 1])
        {
            return Err(
                "bank Transpose must have a known supported standard opset 1 through 29 and exactly perm [0,2,1]",
            );
        }
        let ([Some(input)], [Some(out)]) = (node.inputs(), node.outputs()) else {
            return Err("bank Transpose must have exactly one input and output");
        };
        if *out != weight || graph.try_value(*input).is_none() {
            return Err("bank Transpose edge is not a complete live source");
        }
        let source = graph.value(*input);
        let target = graph.value(weight);
        let (Some(source_shape), Some(target_shape)) =
            (source.tensor_shape(), target.tensor_shape())
        else {
            return Err("bank Transpose requires declared source and output rank-three geometry");
        };
        if source.dtype() != target.dtype()
            || source_shape.len() != 3
            || target_shape.len() != 3
            || [source_shape[0], source_shape[2], source_shape[1]].as_slice()
                != target_shape.as_slice()
        {
            return Err(
                "bank Transpose dtype and exact permuted rank-three dimensions must match, including symbolic identities",
            );
        }
        bypassed.push(id);
        weight = *input;
        transposed = !transposed;
    }
    if bypassed.is_empty() {
        return Err("weight input has no proved rank-three bank Transpose");
    }
    let mut replacement = root.clone();
    replacement.set_input(1, Some(weight));
    replacement
        .attributes
        .insert("transB".into(), Attribute::Int(i64::from(transposed)));
    Ok(Candidate {
        replacement,
        bypassed,
    })
}

/// Explain a cold proof or rejection without changing the source graph.
pub fn explain_at(graph: &Graph, _ctx: &PassContext, anchor: NodeId) -> Result<String> {
    let node = graph.try_node(anchor).ok_or_else(|| {
        OptimizerError::Fusion(format!(
            "GroupedMatMul transpose anchor {anchor:?} is not live; select a node from this graph"
        ))
    })?;
    Ok(match candidate(graph, node) {
        Ok(candidate) => format!(
            "GroupedMatMul node {anchor:?} '{}': eligible to fold {} bank transpose(s)",
            node.name,
            candidate.bypassed.len()
        ),
        Err(reason) => format!(
            "GroupedMatMul node {anchor:?} '{}': {reason}; retain the original graph",
            node.name
        ),
    })
}

impl OptimizationPass for GroupedMatMulTransposeFusion {
    fn name(&self) -> &str {
        "GroupedMatMulTransposeFusion"
    }
    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> Result<()> {
        let captures = graph.captured_inputs_by_node();
        let order = graph
            .topological_order_with_captured_inputs(&captures)
            .map_err(|error| vec![error])?;
        let captured: HashSet<ValueId> = captures.into_values().flatten().collect();
        let mut bypassed = HashSet::new();
        for &id in &order {
            let Some(root) = graph
                .try_node(id)
                .filter(|node| node.op_type == "GroupedMatMul")
            else {
                continue;
            };
            if let Ok(candidate) = candidate(graph, root) {
                bypassed.extend(candidate.bypassed);
                graph.replace_node(id, candidate.replacement);
            }
        }
        // Only bypassed transposes are candidates. Reverse topology removes
        // consumers first, allowing now-unused shared chains to be pruned.
        for &id in order.iter().rev() {
            if !bypassed.contains(&id) {
                continue;
            }
            let node = graph.node(id);
            if node.outputs().iter().flatten().all(|&value| {
                graph.value(value).consumers().is_empty()
                    && !graph.outputs().contains(&value)
                    && !captured.contains(&value)
            }) {
                graph.remove_node(id);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{DataType, Dim, static_shape};

    fn fixture(
        transposed: bool,
        bias: bool,
        chain: usize,
    ) -> (Graph, NodeId, ValueId, Vec<NodeId>) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let x = graph.create_value(DataType::Float32, static_shape([2, 5]));
        graph.add_input(x);
        let mut dims = if transposed {
            vec![3, 5, 4]
        } else {
            vec![3, 4, 5]
        };
        if chain.is_multiple_of(2) {
            dims.swap(1, 2);
        }
        let original = graph.create_value(DataType::Float32, static_shape(dims.clone()));
        graph.add_input(original);
        let mut weight = original;
        let mut nodes = Vec::new();
        for index in 0..chain {
            dims.swap(1, 2);
            let out = graph.create_named_value(
                format!("bank_{index}"),
                DataType::Float32,
                static_shape(dims.clone()),
            );
            let mut node = Node::new(NodeId(0), "Transpose", vec![Some(weight)], vec![out]);
            node.attributes
                .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
            nodes.push(graph.insert_node(node));
            weight = out;
        }
        let routes = graph.create_value(DataType::Int64, static_shape([2, 2]));
        graph.add_input(routes);
        let y = graph.create_value(DataType::Float32, static_shape([2, 2, 4]));
        graph.add_output(y);
        let mut inputs = vec![Some(x), Some(weight), Some(routes)];
        if bias {
            let b = graph.create_value(DataType::Float32, static_shape([3, 4]));
            graph.add_input(b);
            inputs.push(Some(b));
        }
        let mut root = Node::new(NodeId(0), "GroupedMatMul", inputs, vec![y]);
        root.attributes
            .insert("transB".into(), Attribute::Int(i64::from(transposed)));
        let root = graph.insert_node(root);
        (graph, root, original, nodes)
    }
    fn run(graph: &mut Graph) {
        GroupedMatMulTransposeFusion
            .run(graph, &PassContext::default())
            .unwrap();
    }

    #[test]
    fn standalone_diagnostics_bound_cycles_and_report_missing_anchors() {
        let (mut graph, root, _, nodes) = fixture(false, false, 2);
        let last = graph.node(nodes[1]).outputs()[0].unwrap();
        graph.replace_input(nodes[0], 0, Some(last));
        let message = explain_at(&graph, &PassContext::default(), root).unwrap();
        assert!(
            message.contains("cyclic") && message.contains("repair"),
            "{message}"
        );
        assert!(explain_at(&graph, &PassContext::default(), NodeId(u32::MAX)).is_err());
        let before = format!("{:?}", graph.nodes());
        assert!(
            GroupedMatMulTransposeFusion
                .run(&mut graph, &PassContext::default())
                .is_err()
        );
        assert_eq!(format!("{:?}", graph.nodes()), before);
    }

    #[test]
    fn folds_both_orientations_bias_and_chain_parity_idempotently() {
        for transposed in [false, true] {
            for bias in [false, true] {
                for chain in [1, 2, 3] {
                    let (mut graph, root, original, nodes) = fixture(transposed, bias, chain);
                    let before = graph.node(root).clone();
                    run(&mut graph);
                    assert_eq!(graph.node(root).inputs()[1], Some(original));
                    assert_eq!(graph.node(root).inputs()[3..], before.inputs()[3..]);
                    assert_eq!(graph.node(root).outputs(), before.outputs());
                    assert_eq!(
                        graph.node(root).attr("transB").and_then(Attribute::as_int),
                        Some(i64::from(transposed ^ (chain % 2 == 1)))
                    );
                    assert!(nodes.iter().all(|&id| graph.try_node(id).is_none()));
                    let count = graph.num_nodes();
                    run(&mut graph);
                    assert_eq!(graph.num_nodes(), count);
                    graph.validate().unwrap();
                }
            }
        }
    }

    #[test]
    fn canonical_nonzero_orientation_and_known_transpose_versions_fold() {
        for version in [1, 13, 21, 23, 28, 29] {
            for orientation in [None, Some(0), Some(2), Some(-1)] {
                let transposed = orientation.is_some_and(|value| value != 0);
                let (mut graph, root, original, nodes) = fixture(transposed, true, 1);
                match orientation {
                    Some(value) => {
                        graph
                            .node_mut(root)
                            .attributes_mut()
                            .insert("transB".into(), Attribute::Int(value));
                    }
                    None => {
                        graph.node_mut(root).attributes_mut().remove("transB");
                    }
                }
                graph.node_mut(nodes[0]).set_version(Some(version));
                run(&mut graph);
                assert_eq!(graph.node(root).inputs()[1], Some(original));
                assert_eq!(
                    graph.node(root).attr("transB").and_then(Attribute::as_int),
                    Some(i64::from(!transposed))
                );
                assert!(graph.try_node(nodes[0]).is_none());
                graph.validate().unwrap();
            }
        }
    }

    #[test]
    fn shared_transpose_prunes_only_after_all_grouped_uses_are_rebound() {
        let (mut graph, root, original, nodes) = fixture(false, true, 1);
        let mut second = graph.node(root).clone();
        let y = graph.create_value(DataType::Float32, static_shape([2, 2, 4]));
        graph.add_output(y);
        second.set_outputs(vec![Some(y)]);
        let second = graph.insert_node(second);
        run(&mut graph);
        assert_eq!(graph.node(root).inputs()[1], Some(original));
        assert_eq!(graph.node(second).inputs()[1], Some(original));
        assert!(graph.try_node(nodes[0]).is_none());
        graph.validate().unwrap();
    }

    #[test]
    fn remaining_positional_graph_output_and_lexical_uses_keep_transpose() {
        for protection in 0..3 {
            let (mut graph, root, original, nodes) = fixture(false, false, 1);
            let weight = graph.node(root).inputs()[1].unwrap();
            match protection {
                0 => {
                    let y =
                        graph.create_value(DataType::Float32, graph.value(weight).shape().to_vec());
                    graph.insert_node(Node::new(
                        NodeId(0),
                        "Identity",
                        vec![Some(weight)],
                        vec![y],
                    ));
                    graph.add_output(y);
                }
                1 => graph.add_output(weight),
                _ => {
                    let condition = graph.create_value(DataType::Bool, static_shape([]));
                    graph.add_input(condition);
                    let y =
                        graph.create_value(DataType::Float32, graph.value(weight).shape().to_vec());
                    let owner = graph.insert_node(Node::new(
                        NodeId(0),
                        "If",
                        vec![Some(condition)],
                        vec![y],
                    ));
                    graph.add_output(y);
                    let mut body = Graph::new();
                    let captured = body.create_named_value(
                        "bank_0",
                        DataType::Float32,
                        graph.value(weight).shape().to_vec(),
                    );
                    body.add_output(captured);
                    graph.set_subgraph(owner, "then_branch", body);
                }
            }
            run(&mut graph);
            assert_eq!(graph.node(root).inputs()[1], Some(original));
            assert!(graph.try_node(nodes[0]).is_some());
        }
    }

    #[test]
    fn rejects_unproved_transpose_and_grouped_contracts_without_mutation() {
        for change in 0..9 {
            let (mut graph, root, _, nodes) = fixture(false, false, 1);
            let transpose = nodes[0];
            match change {
                0 => graph.node_mut(transpose).set_domain("custom"),
                1 => graph.node_mut(transpose).set_version(Some(30)),
                2 => {
                    graph
                        .node_mut(transpose)
                        .attributes_mut()
                        .insert("perm".into(), Attribute::Ints(vec![2, 1, 0]));
                }
                3 => graph.node_mut(root).set_overload("custom"),
                4 => {
                    graph
                        .node_mut(root)
                        .attributes_mut()
                        .insert("transB".into(), Attribute::Float(2.0));
                }
                5 => {
                    let w = graph.node(root).inputs()[1].unwrap();
                    graph.value_mut(w).set_dtype(DataType::Float64);
                }
                6 => {
                    let w = graph.node(root).inputs()[1].unwrap();
                    graph.value_mut(w).set_shape(static_shape([3, 5]));
                }
                7 => {
                    let w = graph.node(root).inputs()[1].unwrap();
                    let s = graph.intern_symbol("unknown_width");
                    graph.value_mut(w).set_dim(1, Dim::Symbolic(s));
                }
                _ => {
                    graph.push_input(transpose, None);
                }
            }
            let input = graph.node(root).inputs()[1];
            assert!(
                explain_at(&graph, &PassContext::default(), root)
                    .unwrap()
                    .contains("retain the original graph")
            );
            run(&mut graph);
            assert_eq!(graph.node(root).inputs()[1], input);
            assert!(graph.try_node(transpose).is_some());
        }
    }

    #[test]
    fn shared_symbolic_permutation_is_proved_but_distinct_symbols_are_not() {
        let (mut graph, root, original, nodes) = fixture(false, false, 1);
        let symbol = Dim::Symbolic(graph.intern_symbol("bank_axis"));
        let out = graph.node(root).inputs()[1].unwrap();
        graph.value_mut(original).set_dim(2, symbol);
        graph.value_mut(out).set_dim(1, symbol);
        run(&mut graph);
        assert_eq!(graph.node(root).inputs()[1], Some(original));
        assert!(graph.try_node(nodes[0]).is_none());
    }
}
