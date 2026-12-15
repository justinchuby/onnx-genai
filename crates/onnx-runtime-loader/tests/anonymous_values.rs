use onnx_runtime_ir::{
    Attribute, DataType, Graph, ModelFunction, Node, NodeId, TensorData, WeightRef, static_shape,
};
use onnx_runtime_loader::{
    Model, encode_model, encode_model_proto, load_model_ir_bytes, load_model_ir_bytes_with_weights,
    proto::onnx,
};
use prost::Message;

#[test]
fn anonymous_edges_boundaries_and_weights_survive_without_changing_optional_holes() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_value(DataType::Float32, static_shape([2]));
    graph.add_input(x);
    let weight = graph.create_value(DataType::Float32, static_shape([2]));
    graph.set_initializer(
        weight,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![2],
                vec![1f32.to_le_bytes(); 2].into_iter().flatten().collect(),
            )
            .into(),
        ),
    );
    let mid = graph.create_value(DataType::Float32, static_shape([2]));
    graph.value_mut(mid).set_name(Some(String::new()));
    let y = graph.create_named_value("__nxrt_value_0", DataType::Float32, static_shape([2]));
    let inverse = graph.create_value(DataType::Float32, static_shape([1]));
    graph.create_value(DataType::Undefined, static_shape([])); // Dead anonymous metadata stays omitted.
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(weight)],
        vec![mid],
    ));
    let mut norm = Node::new(
        NodeId(0),
        "LayerNormalization",
        vec![Some(mid), Some(weight), None],
        vec![y],
    );
    norm.set_outputs(vec![Some(y), None, Some(inverse)]);
    graph.insert_node(norm);
    graph.add_output(y);
    graph.add_output(inverse);
    let proto = encode_model_proto(&Model::new(&graph)).unwrap();
    let encoded = proto.graph.as_ref().unwrap();
    assert!(!encoded.name.is_empty());
    assert_eq!(encoded.input[0].name, "__nxrt_value_1");
    assert_eq!(encoded.output[0].name, "__nxrt_value_0");
    assert!(!encoded.output[1].name.is_empty());
    assert_eq!(encoded.node[0].input[0], encoded.input[0].name);
    assert_eq!(encoded.node[0].input[1], encoded.initializer[0].name);
    assert_eq!(encoded.node[0].output[0], encoded.node[1].input[0]);
    assert_eq!(encoded.node[1].input[2], "");
    assert_eq!(encoded.node[1].output[1], "");
    assert_eq!(encoded.node[1].output[2], encoded.output[1].name);
    assert_eq!(encoded.value_info.len(), 1);
    assert_eq!(encoded.value_info[0].name, encoded.node[0].output[0]);
    let bytes = proto.encode_to_vec();
    assert_eq!(bytes, encode_model(&Model::new(&graph)).unwrap());
    assert!(graph.value(x).name.is_none());
    assert_eq!(graph.value(mid).name.as_deref(), Some(""));
    let (loaded, _) = load_model_ir_bytes_with_weights(&bytes, ".", &Default::default()).unwrap();
    let nodes = loaded.nodes().values().collect::<Vec<_>>();
    assert_eq!(nodes[0].outputs()[0], nodes[1].inputs()[0]);
    assert!(nodes[1].inputs()[2].is_none() && nodes[1].outputs()[1].is_none());
    assert_eq!(nodes[1].outputs()[2], Some(loaded.outputs()[1]));
}
fn branch(last: &str) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let capture = graph.create_named_value("__nxrt_value_0", DataType::Float32, static_shape([2]));
    let local = graph.create_named_value("__nxrt_value_1", DataType::Float32, static_shape([2]));
    let mid = graph.create_value(DataType::Float32, static_shape([2]));
    let out = graph.create_value(DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(capture)],
        vec![local],
    ));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(local)], vec![mid]));
    graph.insert_node(Node::new(NodeId(0), last, vec![Some(mid)], vec![out]));
    graph.add_output(out);
    graph
}
#[test]
fn nested_scope_names_reserve_explicit_names_and_preserve_indexed_captures() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
    graph.add_input(cond);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    let mid = graph.create_value(DataType::Float32, static_shape([2]));
    let capture = graph.create_named_value("__nxrt_value_0", DataType::Float32, static_shape([2]));
    let y = graph.create_value(DataType::Float32, static_shape([2]));
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![mid]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(mid)],
        vec![capture],
    ));
    let mut choose = Node::new(NodeId(0), "If", vec![Some(cond)], vec![y]);
    for key in ["then_branch", "else_branch"] {
        choose
            .attributes
            .insert(key.into(), Attribute::Graph(Box::new(branch("Identity"))));
    }
    let id = graph.insert_node(choose);
    graph.set_subgraph(id, "else_branch", branch("Neg"));
    let proto = encode_model_proto(&Model::new(&graph)).unwrap();
    let encoded = proto.graph.as_ref().unwrap();
    assert_eq!(encoded.node[0].output[0], "__nxrt_value_2");
    let mut generated = std::collections::HashSet::new();
    generated.insert(encoded.node[0].output[0].clone());
    generated.insert(encoded.output[0].name.clone());
    for attribute in &encoded.node[2].attribute {
        let body = attribute.g.as_ref().unwrap();
        assert_eq!(body.node[0].input[0], "__nxrt_value_0");
        assert_eq!(body.node[0].output[0], "__nxrt_value_1");
        assert!(generated.insert(body.node[1].output[0].clone()));
        assert!(generated.insert(body.output[0].name.clone()));
        assert_eq!(body.node[1].output[0], body.node[2].input[0]);
        assert_eq!(body.node[2].output[0], body.output[0].name);
        assert_eq!(
            body.node[2].op_type,
            if attribute.name == "else_branch" {
                "Neg"
            } else {
                "Identity"
            }
        );
    }
    let loaded = load_model_ir_bytes(&proto.encode_to_vec(), &Default::default()).unwrap();
    let choose = loaded
        .nodes()
        .values()
        .find(|node| node.op_type == "If")
        .unwrap();
    for key in ["then_branch", "else_branch"] {
        let body = &loaded.subgraphs()[&(choose.id(), key.into())];
        assert_eq!(
            body.required_outer_names(),
            std::collections::HashSet::from(["__nxrt_value_0".to_owned()])
        );
        assert_eq!(body.num_nodes(), 3);
    }
    assert_eq!(
        proto.encode_to_vec(),
        encode_model(&Model::new(&graph)).unwrap()
    );
}
fn function_model() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import("local", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut call = Node::new(NodeId(0), "F", vec![Some(x)], vec![y]);
    call.set_domain("local");
    graph.insert_node(call);
    let mut body = Graph::new();
    body.set_opset_import(String::new(), 17);
    let input = body.create_value(DataType::Float32, static_shape([2]));
    let mid = body.create_value(DataType::Float32, static_shape([2]));
    let output = body.create_value(DataType::Float32, static_shape([2]));
    body.add_input(input);
    body.add_output(output);
    body.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(input)],
        vec![mid],
    ));
    body.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(mid)],
        vec![output],
    ));
    let declaration = onnx::FunctionProto {
        domain: "local".into(),
        name: "F".into(),
        input: vec!["formal_x".into()],
        output: vec!["formal_y".into()],
        opset_import: vec![onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        attribute_proto: vec![onnx::AttributeProto {
            name: "default_graph".into(),
            r#type: onnx::attribute_proto::AttributeType::Graph as i32,
            g: Some(onnx::GraphProto {
                input: vec![onnx::ValueInfoProto {
                    name: "__nxrt_value_0".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    };
    let function = ModelFunction { declaration, body };
    graph.model_functions.insert(function.key(), function);
    graph
}
#[test]
fn function_anonymous_formals_use_declared_names_and_defaults_remain_intact() {
    let graph = function_model();
    let function = graph.model_functions.values().next().unwrap();
    let proto = encode_model_proto(&Model::new(&graph)).unwrap();
    let encoded = &proto.functions[0];
    assert_eq!(encoded.input, ["formal_x"]);
    assert_eq!(encoded.output, ["formal_y"]);
    assert_eq!(encoded.node[0].input, ["formal_x"]);
    assert_eq!(encoded.node[1].output, ["formal_y"]);
    assert_eq!(encoded.node[0].output, encoded.node[1].input);
    assert_eq!(encoded.node[0].output, ["__nxrt_value_1"]);
    assert_eq!(
        encoded.attribute_proto,
        function.declaration.attribute_proto
    );
    let loaded = load_model_ir_bytes(&proto.encode_to_vec(), &Default::default()).unwrap();
    assert_eq!(loaded.model_functions.len(), 1);
    assert!(
        function
            .body
            .value(function.body.inputs()[0])
            .name
            .is_none()
    );
}
#[test]
fn invalid_value_bindings_fail_actionably_instead_of_becoming_holes() {
    for mode in ["dangling", "duplicate", "free"] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        graph.add_input(x);
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        graph.add_output(y);
        let identity = graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y]));
        let expected = match mode {
            "dangling" => {
                let bad = Node::new(
                    NodeId(0),
                    "Identity",
                    vec![Some(onnx_runtime_ir::ValueId(999))],
                    vec![y],
                );
                graph.replace_node(identity, bad);
                "input slot 0 references missing value"
            }
            "duplicate" => {
                graph.value_mut(y).set_name(Some("x".into()));
                "assign unique names"
            }
            _ => {
                graph.value_mut(x).set_name(None);
                graph.set_inputs(Vec::new());
                "name its outer-scope capture"
            }
        };
        let error = encode_model_proto(&Model::new(&graph))
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{mode}: {error}");
    }
}
#[test]
fn inconsistent_function_formals_are_rejected_before_exporting_invalid_edges() {
    for mode in ["count", "empty", "mismatch", "alias"] {
        let mut graph = function_model();
        let function = graph.model_functions.values_mut().next().unwrap();
        let expected = match mode {
            "count" => {
                function.declaration.input.clear();
                "align declaration and body boundaries"
            }
            "empty" => {
                function.declaration.input[0].clear();
                "nonempty name"
            }
            "mismatch" => {
                let input = function.body.inputs()[0];
                function
                    .body
                    .value_mut(input)
                    .set_name(Some("other".into()));
                "align declaration and body names"
            }
            _ => {
                let first_input = function.body.inputs()[0];
                let mut outputs = function.body.outputs().to_vec();
                outputs[0] = first_input;
                function.body.set_outputs(outputs);
                "use a distinct SSA value"
            }
        };
        let error = encode_model_proto(&Model::new(&graph))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("function local::F") && error.contains(expected),
            "{mode}: {error}"
        );
    }
}

#[test]
fn index_only_graph_attributes_are_exported_with_their_typed_locations() {
    use onnx_runtime_ir::GraphAttribute;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import("local", 1);
    let x = graph.create_named_value("__nxrt_value_0", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "Custom", vec![Some(x)], vec![y]);
    node.set_domain("local");
    let id = graph.insert_node(node);
    graph.set_subgraph(id, GraphAttribute::single("choice"), branch("Relu"));
    graph.set_subgraph(id, GraphAttribute::element("bodies", 0), branch("Identity"));
    graph.set_subgraph(id, GraphAttribute::element("bodies", 1), branch("Neg"));
    // A bracketed literal name is independent of the list element location.
    graph.set_subgraph(id, GraphAttribute::single("bodies[0]"), branch("Relu"));
    let proto = encode_model_proto(&Model::new(&graph)).unwrap();
    let attrs = &proto.graph.as_ref().unwrap().node[0].attribute;
    assert_eq!(
        attrs
            .iter()
            .map(|attr| attr.name.as_str())
            .collect::<Vec<_>>(),
        ["bodies", "bodies[0]", "choice"]
    );
    assert_eq!(attrs[0].graphs.len(), 2);
    assert_eq!(attrs[0].graphs[0].node[2].op_type, "Identity");
    assert_eq!(attrs[0].graphs[1].node[2].op_type, "Neg");
    assert_eq!(attrs[1].g.as_ref().unwrap().node[2].op_type, "Relu");
    assert_eq!(attrs[2].g.as_ref().unwrap().node[2].op_type, "Relu");
    for body in attrs[0]
        .graphs
        .iter()
        .chain(attrs[1].g.iter())
        .chain(attrs[2].g.iter())
    {
        assert!(!body.output[0].name.is_empty());
        assert_eq!(body.output[0].name, body.node[2].output[0]);
    }
    assert_eq!(
        proto.encode_to_vec(),
        encode_model(&Model::new(&graph)).unwrap()
    );
}

#[test]
fn invalid_body_registrations_fail_without_allocating_for_missing_list_elements() {
    use onnx_runtime_ir::GraphAttribute;
    for mode in ["scalar", "mixed", "kind", "gap", "huge_gap", "owner"] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        graph.add_input(x);
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        graph.add_output(y);
        let id = graph.insert_node(Node::new(NodeId(0), "Custom", vec![Some(x)], vec![y]));
        let expected = match mode {
            "scalar" => {
                graph
                    .node_mut(id)
                    .attributes_mut()
                    .insert("body".into(), Attribute::Int(1));
                graph.set_subgraph(id, GraphAttribute::single("body"), branch("Identity"));
                "non-graph attribute"
            }
            "mixed" => {
                graph.set_subgraph(id, GraphAttribute::single("body"), branch("Identity"));
                graph.set_subgraph(id, GraphAttribute::element("body", 0), branch("Identity"));
                "choose one attribute kind"
            }
            "kind" => {
                graph.node_mut(id).attributes_mut().insert(
                    "body".into(),
                    Attribute::Graph(Box::new(branch("Identity"))),
                );
                graph.set_subgraph(id, GraphAttribute::element("body", 0), branch("Identity"));
                "align the declaration"
            }
            "owner" => {
                let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    graph.set_subgraph(
                        NodeId(999),
                        GraphAttribute::single("body"),
                        branch("Identity"),
                    );
                }));
                assert!(
                    err.is_err(),
                    "set_subgraph must reject non-live owner node 999"
                );
                continue;
            }
            _ => {
                graph.set_subgraph(id, GraphAttribute::element("body", 0), branch("Identity"));
                let index = if mode == "gap" { 2 } else { usize::MAX };
                graph.set_subgraph(
                    id,
                    GraphAttribute::element("body", index),
                    branch("Identity"),
                );
                "missing index 1"
            }
        };
        let error = encode_model_proto(&Model::new(&graph))
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{mode}: {error}");
    }
}
