use onnx_runtime_ir::{Attribute, DataType, Graph, GraphAttribute, Node, NodeId, static_shape};
use onnx_runtime_loader::{Model, encode_model, encode_model_proto};

fn named(graph: &mut Graph, name: &str) -> onnx_runtime_ir::ValueId {
    graph.create_named_value(name, DataType::Float32, static_shape([2]))
}
fn leaf(capture: &str, formal: bool) -> Graph {
    let mut graph = Graph::new();
    let value = named(&mut graph, capture);
    if formal {
        graph.add_input(value);
    }
    // Directly returning a capture is still an implicit read.
    graph.add_output(value);
    graph
}
fn attach(graph: &mut Graph, owner: NodeId, body: Graph, indexed: bool, list: bool) {
    if indexed {
        let key = if list {
            GraphAttribute::element("body", 0)
        } else {
            GraphAttribute::single("body")
        };
        graph.subgraphs.insert((owner, key), body);
    } else {
        graph.node_mut(owner).attributes.insert(
            "body".into(),
            if list {
                Attribute::Graphs(vec![body])
            } else {
                Attribute::Graph(Box::new(body))
            },
        );
    }
}
fn parent(body: Graph, indexed: bool, list: bool) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let x = named(&mut graph, "x");
    graph.add_input(x);
    let capture = named(&mut graph, "capture");
    let y = named(&mut graph, "result");
    let mut owner = Node::new(NodeId(0), "Scope", vec![Some(x)], vec![y]);
    owner.name = "owner".into();
    let owner = graph.insert_node(owner);
    attach(&mut graph, owner, body, indexed, list);
    let mut producer = Node::new(NodeId(0), "Identity", vec![Some(x)], vec![capture]);
    producer.name = "producer".into();
    graph.insert_node(producer);
    graph.add_output(y);
    graph
}
fn node_names(graph: &Graph) -> Vec<String> {
    encode_model_proto(&Model::new(graph))
        .unwrap()
        .graph
        .unwrap()
        .node
        .into_iter()
        .map(|node| node.name)
        .collect()
}

#[test]
fn reused_arena_slots_are_exported_after_their_producers_without_mutating_ir() {
    let mut graph = Graph::new();
    let x = named(&mut graph, "x");
    graph.add_input(x);
    let dead = named(&mut graph, "dead");
    let hole = graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![dead]));
    let y = named(&mut graph, "y");
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    graph.remove_node(hole);
    let z = graph.create_value(DataType::Float32, static_shape([2]));
    let consumer = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![z]));
    assert_eq!(consumer, hole);
    graph.add_output(z);
    let model = Model::new(&graph);
    let proto = encode_model_proto(&model).unwrap().graph.unwrap();
    assert_eq!(
        proto
            .node
            .iter()
            .map(|node| node.op_type.as_str())
            .collect::<Vec<_>>(),
        ["Relu", "Neg"]
    );
    assert_eq!(proto.node[0].output, proto.node[1].input);
    assert_eq!(proto.node[1].output[0], proto.output[0].name);
    assert_eq!(graph.nodes.values().next().unwrap().op_type, "Neg");
    assert!(graph.value(z).name.is_none());
    assert_eq!(encode_model(&model).unwrap(), encode_model(&model).unwrap());
}

#[test]
fn effective_inline_and_indexed_captures_order_their_owners_after_producers() {
    for indexed in [false, true] {
        for list in [false, true] {
            let graph = parent(leaf("capture", false), indexed, list);
            assert_eq!(node_names(&graph), ["producer", "owner"]);
            let mut middle = Graph::new();
            let output = named(&mut middle, "middle");
            let node = middle.insert_node(Node::new(NodeId(0), "Scope", vec![], vec![output]));
            attach(&mut middle, node, leaf("capture", false), indexed, list);
            middle.add_output(output);
            // No local ValueId for "capture" in the middle scope.
            let graph = parent(middle, indexed, list);
            assert_eq!(node_names(&graph), ["producer", "owner"]);
        }
    }
}

#[test]
fn formal_shadowing_and_unread_metadata_do_not_add_capture_dependencies() {
    for indexed in [false, true] {
        let graph = parent(leaf("capture", true), indexed, false);
        assert_eq!(node_names(&graph), ["owner", "producer"]);
        let mut body = leaf("formal", true);
        named(&mut body, "capture"); // A value_info name alone is not an implicit read.
        assert_eq!(
            node_names(&parent(body, indexed, false)),
            ["owner", "producer"]
        );
    }
}

#[test]
fn lexical_cycles_fail_actionably_but_inactive_inline_bodies_do_not_create_cycles() {
    for indexed in [false, true] {
        for list in [false, true] {
            let graph = parent(leaf("result", false), indexed, list);
            let error = encode_model(&Model::new(&graph)).unwrap_err().to_string();
            assert!(
                error.contains("cycle")
                    && error.contains("disconnect")
                    && error.contains("model graph"),
                "{error}"
            );
        }
    }
    let mut graph = parent(leaf("result", false), false, false);
    let owner = graph.nodes.keys().next().unwrap();
    graph
        .subgraphs
        .insert((owner, "body".into()), leaf("x", false));
    assert_eq!(node_names(&graph), ["owner", "producer"]);
}

#[test]
fn positional_cycles_are_rejected_before_writing_an_invalid_model() {
    let mut graph = Graph::new();
    let x = named(&mut graph, "x");
    let y = named(&mut graph, "y");
    graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(y)], vec![x]));
    graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y]));
    graph.add_output(y);
    let error = encode_model(&Model::new(&graph)).unwrap_err().to_string();
    assert!(
        error.contains("dataflow") && error.contains("cycle") && error.contains("disconnect"),
        "{error}"
    );
}

#[test]
fn anonymous_function_boundaries_resolve_captures_under_their_exported_formal_names() {
    use onnx_runtime_ir::{ModelFunction, ModelFunctionKey};
    use onnx_runtime_loader::proto::onnx::{FunctionProto, OperatorSetIdProto};
    let mut body = Graph::new();
    let x = body.create_value(DataType::Float32, static_shape([2]));
    let mid = body.create_value(DataType::Float32, static_shape([2]));
    let result = body.create_value(DataType::Float32, static_shape([2]));
    body.add_input(x);
    body.set_outputs(vec![mid, result]);
    let owner = body.insert_node(Node::new(NodeId(0), "Scope", vec![Some(x)], vec![result]));
    attach(&mut body, owner, leaf("formal_mid", false), false, false);
    body.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![mid]));
    let mut graph = Graph::new();
    graph.model_functions.insert(
        ModelFunctionKey::new("local", "F", ""),
        ModelFunction {
            declaration: FunctionProto {
                domain: "local".into(),
                name: "F".into(),
                input: vec!["formal_x".into()],
                output: vec!["formal_mid".into(), "formal_result".into()],
                opset_import: vec![OperatorSetIdProto {
                    domain: String::new(),
                    version: 17,
                }],
                ..Default::default()
            },
            body,
        },
    );
    let proto = encode_model_proto(&Model::new(&graph)).unwrap();
    let nodes = &proto.functions[0].node;
    assert_eq!(
        nodes
            .iter()
            .map(|node| node.op_type.as_str())
            .collect::<Vec<_>>(),
        ["Identity", "Scope"]
    );
    assert_eq!(nodes[0].output, ["formal_mid"]);
    assert_eq!(nodes[1].output, ["formal_result"]);
}
