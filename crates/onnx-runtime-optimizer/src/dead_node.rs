//! Dead-node elimination: remove nodes whose outputs are not transitively
//! consumed by any graph output (see `docs/architecture/ORT2.md` §18.1).

use std::collections::HashSet;

use onnx_runtime_ir::{Graph, NodeId, ValueId};

use onnx_runtime_ir::graph_rewrite::Result;
use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};

/// Removes nodes that do not contribute to any graph output.
///
/// A node is *live* if any of its outputs is (transitively) required to compute
/// a value in [`Graph::outputs`]. Liveness is found by walking backwards from
/// the graph outputs through producer edges; every node not reached is removed
/// via [`Graph::remove_nodes`], which keeps producer/consumer edges consistent
/// and garbage-collects orphaned values. Graph inputs and initializers are left
/// untouched.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeadNodeElimination;

impl DeadNodeElimination {
    /// Node ids reachable (via producer edges) from the graph outputs.
    fn live_nodes(graph: &Graph) -> HashSet<NodeId> {
        let mut live: HashSet<NodeId> = HashSet::new();
        let mut seen_values: HashSet<ValueId> = HashSet::new();
        let mut stack: Vec<ValueId> = graph.outputs().to_vec();
        let captures = graph.captured_inputs_by_node();

        while let Some(v) = stack.pop() {
            if !seen_values.insert(v) {
                continue;
            }
            let Some(val) = graph.try_value(v) else {
                continue;
            };
            if let Some(prod) = val.producer()
                && live.insert(prod)
            {
                stack.extend(graph.node(prod).input_values());
                stack.extend(captures.get(&prod).into_iter().flatten().copied());
            }
        }
        live
    }
}

impl OptimizationPass for DeadNodeElimination {
    fn name(&self) -> &str {
        "DeadNodeElimination"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> Result<()> {
        let live = Self::live_nodes(graph);
        let dead: Vec<NodeId> = graph
            .nodes
            .keys()
            .filter(|nid| !live.contains(nid))
            .collect();
        graph.remove_nodes(&dead);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{DataType, Node, NodeId, static_shape};

    /// `a -> Relu -> b -> Add(b, c) -> d(out)`, plus a dangling
    /// `a -> Neg -> e` branch whose result `e` feeds nothing.
    fn graph_with_dangling_branch() -> (Graph, NodeId, NodeId) {
        let mut g = Graph::new();
        g.opset_imports.insert(String::new(), 17);
        let a = g.create_named_value("a", DataType::Float32, static_shape([4]));
        let c = g.create_named_value("c", DataType::Float32, static_shape([4]));
        g.add_input(a);
        g.add_input(c);

        let b = g.create_value(DataType::Float32, static_shape([4]));
        let relu = g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(a)], vec![b]));

        let d = g.create_named_value("d", DataType::Float32, static_shape([4]));
        g.insert_node(Node::new(NodeId(0), "Add", vec![Some(b), Some(c)], vec![d]));
        g.add_output(d);

        // Dangling branch: consumes `a`, produces `e`, which nothing reads.
        let e = g.create_value(DataType::Float32, static_shape([4]));
        let neg = g.insert_node(Node::new(NodeId(0), "Neg", vec![Some(a)], vec![e]));

        (g, relu, neg)
    }

    fn captured_body(name: &str, shadow: bool) -> Graph {
        let mut body = Graph::new();
        let capture = body.create_named_value(name, DataType::Float32, static_shape([4]));
        if shadow {
            body.add_input(capture);
        }
        let out = body.create_value(DataType::Float32, static_shape([4]));
        body.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(capture)],
            vec![out],
        ));
        body.add_output(out);
        body
    }

    fn capture_graph(nested: bool, shadow: bool, owner_live: bool) -> (Graph, NodeId, NodeId) {
        let mut graph = Graph::new();
        let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
        graph.add_input(x);
        let captured = graph.create_named_value("captured", DataType::Float32, static_shape([4]));
        let producer =
            graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![captured]));
        let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
        graph.add_input(condition);
        let out = graph.create_value(DataType::Float32, static_shape([4]));
        let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![out]));
        let mut body = captured_body("captured", shadow);
        if nested {
            let mut enclosing = Graph::new();
            let local_condition =
                enclosing.create_named_value("condition", DataType::Bool, static_shape([]));
            let local_out = enclosing.create_value(DataType::Float32, static_shape([4]));
            let inner = enclosing.insert_node(Node::new(
                NodeId(0),
                "If",
                vec![Some(local_condition)],
                vec![local_out],
            ));
            enclosing.add_output(local_out);
            enclosing
                .subgraphs
                .insert((inner, "then_branch".into()), body);
            body = enclosing;
        }
        graph.subgraphs.insert((owner, "then_branch".into()), body);
        graph.add_output(if owner_live { out } else { x });
        (graph, producer, owner)
    }

    #[test]
    fn keeps_transitive_producers_of_live_lexical_captures() {
        for nested in [false, true] {
            let (mut graph, producer, owner) = capture_graph(nested, false, true);
            assert_eq!(
                graph.captured_inputs_by_node()[&owner].len(),
                if nested { 2 } else { 1 }
            );
            DeadNodeElimination
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert!(
                graph.try_node(producer).is_some(),
                "nested={nested}: captured producer was removed"
            );
            assert!(graph.try_node(owner).is_some());
            assert!(graph.validate().is_ok());
        }
    }

    #[test]
    fn shadowed_names_and_dead_owners_do_not_retain_outer_producers() {
        for (shadow, owner_live) in [(true, true), (false, false)] {
            let (mut graph, producer, owner) = capture_graph(false, shadow, owner_live);
            DeadNodeElimination
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert!(graph.try_node(producer).is_none());
            assert_eq!(graph.try_node(owner).is_some(), owner_live);
            assert_eq!(graph.subgraphs.len(), usize::from(owner_live));
            assert!(graph.validate().is_ok());
        }
    }

    #[test]
    fn removes_dangling_branch() {
        let (mut g, _relu, neg) = graph_with_dangling_branch();
        assert_eq!(g.num_nodes(), 3);
        DeadNodeElimination
            .run(&mut g, &PassContext::new())
            .unwrap();
        assert_eq!(g.num_nodes(), 2);
        assert!(g.try_node(neg).is_none());
        assert!(g.validate().is_ok());
    }

    #[test]
    fn keeps_live_nodes() {
        let (mut g, relu, _neg) = graph_with_dangling_branch();
        DeadNodeElimination
            .run(&mut g, &PassContext::new())
            .unwrap();
        // Relu and Add remain.
        assert!(g.try_node(relu).is_some());
        assert!(g.validate().is_ok());
    }

    #[test]
    fn dead_value_is_garbage_collected() {
        let (mut g, _relu, _neg) = graph_with_dangling_branch();
        let before = g.num_values();
        DeadNodeElimination
            .run(&mut g, &PassContext::new())
            .unwrap();
        // `e` had no other consumer, so removing Neg should GC it.
        assert!(g.num_values() < before);
    }

    #[test]
    fn noop_on_all_live_graph() {
        let mut g = Graph::new();
        g.opset_imports.insert(String::new(), 17);
        let a = g.create_named_value("a", DataType::Float32, static_shape([2]));
        g.add_input(a);
        let b = g.create_named_value("b", DataType::Float32, static_shape([2]));
        g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(a)], vec![b]));
        g.add_output(b);

        DeadNodeElimination
            .run(&mut g, &PassContext::new())
            .unwrap();
        assert_eq!(g.num_nodes(), 1);
        assert!(g.validate().is_ok());
    }

    #[test]
    fn removes_transitively_dead_chain() {
        // a(in) -> Relu -> b -> Neg -> e ; and a -> Abs -> out. b/e are dead.
        let mut g = Graph::new();
        g.opset_imports.insert(String::new(), 17);
        let a = g.create_named_value("a", DataType::Float32, static_shape([2]));
        g.add_input(a);

        let b = g.create_value(DataType::Float32, static_shape([2]));
        g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(a)], vec![b]));
        let e = g.create_value(DataType::Float32, static_shape([2]));
        g.insert_node(Node::new(NodeId(0), "Neg", vec![Some(b)], vec![e]));

        let out = g.create_named_value("out", DataType::Float32, static_shape([2]));
        g.insert_node(Node::new(NodeId(0), "Abs", vec![Some(a)], vec![out]));
        g.add_output(out);

        DeadNodeElimination
            .run(&mut g, &PassContext::new())
            .unwrap();
        assert_eq!(g.num_nodes(), 1); // only Abs survives
        assert!(g.validate().is_ok());
    }
}
