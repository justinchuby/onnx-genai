use onnx_runtime_ir::{Attribute, DataType, Graph, ModelFunction, Node, NodeId, static_shape};
use onnx_runtime_loader::{Model, encode_model_proto, proto::onnx};

fn identity(version: Option<i64>) -> Graph {
    let mut graph = Graph::new();
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y]);
    node.name = "rewritten_identity".into();
    node.version = version;
    graph.insert_node(node);
    graph
}

fn with_body(body: Graph, indexed: bool, list: bool) -> Graph {
    let mut graph = identity(None);
    let owner = graph.nodes.keys().next().unwrap();
    if indexed {
        let location = if list {
            onnx_runtime_ir::GraphAttribute::element("body", 0)
        } else {
            "body".into()
        };
        graph.subgraphs.insert((owner, location), body);
    } else {
        let attribute = if list {
            Attribute::Graphs(vec![body])
        } else {
            Attribute::Graph(Box::new(body))
        };
        graph
            .node_mut(owner)
            .attributes
            .insert("body".into(), attribute);
    }
    graph
}

fn rejection(graph: &Graph, expected: &[&str]) {
    let error = encode_model_proto(&Model::new(graph))
        .unwrap_err()
        .to_string();
    for text in expected {
        assert!(error.contains(text), "missing {text:?}: {error}");
    }
}

#[test]
fn nested_node_versions_are_checked_against_the_serialized_model_scope() {
    for indexed in [false, true] {
        for list in [false, true] {
            let mut graph = with_body(with_body(identity(Some(24)), indexed, list), indexed, list);
            graph.opset_imports.insert(String::new(), 13);
            rejection(&graph, &["rewritten_identity", "24", "13", "body"]);
        }
    }
}

#[test]
fn nested_matching_versions_inherit_model_imports_without_local_import_tables() {
    let mut graph = with_body(identity(Some(13)), true, false);
    graph.opset_imports.insert(String::new(), 13);
    let encoded = encode_model_proto(&Model::new(&graph)).unwrap();
    assert_eq!(encoded.opset_import[0].version, 13);
    assert_eq!(
        encoded.graph.unwrap().node[0].attribute[0]
            .g
            .as_ref()
            .unwrap()
            .node
            .len(),
        1
    );
}

#[test]
fn nested_local_imports_cannot_silently_change_implicit_node_versions() {
    let mut body = identity(None);
    body.opset_imports.insert(String::new(), 24);
    let mut graph = with_body(body, false, false);
    graph.opset_imports.insert(String::new(), 13);
    rejection(
        &graph,
        &["rewritten_identity", "24", "13", "body", "import"],
    );
}

fn function_model(body: Graph, declared_version: i64) -> Graph {
    let mut graph = identity(None);
    graph.opset_imports.insert(String::new(), 24);
    graph.model_functions.insert(
        onnx_runtime_ir::ModelFunctionKey::new("local", "F", ""),
        ModelFunction {
            declaration: onnx::FunctionProto {
                name: "F".into(),
                domain: "local".into(),
                input: vec!["x".into()],
                output: vec!["y".into()],
                opset_import: vec![onnx::OperatorSetIdProto {
                    domain: String::new(),
                    version: declared_version,
                }],
                ..Default::default()
            },
            body,
        },
    );
    graph
}

#[test]
fn function_uses_its_own_declared_imports_including_nested_bodies() {
    let graph = function_model(with_body(identity(Some(13)), true, false), 13);
    let encoded = encode_model_proto(&Model::new(&graph)).unwrap();
    assert_eq!(encoded.opset_import[0].version, 24);
    assert_eq!(encoded.functions[0].opset_import[0].version, 13);
    assert_eq!(
        encoded.functions[0].node[0].attribute[0]
            .g
            .as_ref()
            .unwrap()
            .node
            .len(),
        1
    );

    let graph = function_model(with_body(identity(Some(24)), false, true), 13);
    rejection(&graph, &["local::F", "body", "24", "13"]);
}

#[test]
fn function_body_imports_cannot_override_the_serialized_declaration() {
    for version in [None, Some(24)] {
        let mut body = identity(version);
        body.opset_imports.insert(String::new(), 24);
        rejection(
            &function_model(body, 13),
            &["local::F", "24", "13", "import"],
        );
    }
}

#[test]
fn generated_default_model_import_is_used_for_version_checks() {
    let encoded = encode_model_proto(&Model::new(&identity(Some(24)))).unwrap();
    assert_eq!(encoded.opset_import[0].version, 24);
}

#[test]
fn only_effective_indexed_bodies_are_checked_and_explicit_versions_take_precedence() {
    let mut graph = with_body(identity(Some(24)), false, false);
    graph.opset_imports.insert(String::new(), 13);
    let owner = graph.nodes.keys().next().unwrap();
    let mut active = identity(Some(13));
    active.opset_imports.insert(String::new(), 24);
    graph.subgraphs.insert((owner, "body".into()), active);
    let encoded = encode_model_proto(&Model::new(&graph)).unwrap();
    assert_eq!(
        encoded.graph.unwrap().node[0].attribute[0]
            .g
            .as_ref()
            .unwrap()
            .node
            .len(),
        1
    );
}

#[test]
fn canonical_domain_names_are_used_for_nested_import_checks() {
    let mut body = identity(None);
    body.opset_imports.insert("ai.onnx".into(), 24);
    let mut graph = with_body(body, true, true);
    graph.opset_imports.insert(String::new(), 13);
    rejection(&graph, &["local opset 24", "imports 13", "body"]);
    let mut body = identity(Some(13));
    body.nodes.values_mut().next().unwrap().domain = "ai.onnx".into();
    let mut graph = with_body(body, true, false);
    graph.opset_imports.insert("ai.onnx".into(), 13);
    assert!(encode_model_proto(&Model::new(&graph)).is_ok());
}

#[test]
fn missing_or_invalid_import_versions_fail_actionably() {
    let mut body = identity(Some(0));
    body.nodes.values_mut().next().unwrap().domain = "custom".into();
    let graph = with_body(body, true, false);
    rejection(&graph, &["custom", "opset version 0", "body"]);
    let mut graph = function_model(identity(None), 0);
    rejection(&graph, &["local::F", "positive version"]);
    graph
        .model_functions
        .values_mut()
        .next()
        .unwrap()
        .declaration
        .opset_import
        .push(onnx::OperatorSetIdProto {
            domain: "ai.onnx".into(),
            version: 13,
        });
    graph
        .model_functions
        .values_mut()
        .next()
        .unwrap()
        .declaration
        .opset_import[0]
        .version = 13;
    rejection(&graph, &["local::F", "duplicate opset"]);
}

#[test]
fn invalid_nested_import_tables_are_rejected_at_the_body_location() {
    for version in [0, u64::MAX] {
        let mut body = identity(None);
        body.opset_imports.insert(String::new(), version);
        rejection(
            &with_body(body, true, false),
            &["body", "invalid opset", "positive version"],
        );
    }
    let mut body = identity(None);
    body.opset_imports.insert(String::new(), 24);
    body.opset_imports.insert("ai.onnx".into(), 24);
    rejection(
        &with_body(body, false, false),
        &[
            "body",
            "duplicate canonical",
            "declare each canonical domain once",
        ],
    );
}
