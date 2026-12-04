//! Export/reload anonymous edges and index-only control-flow bodies through the
//! actual native session boundary, including repeated lexical capture binding.
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};

fn branch(negative: bool) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let x = graph.create_named_value("capture", DataType::Float32, static_shape([2]));
    let mid = graph.create_value(DataType::Float32, static_shape([2]));
    let out = graph.create_value(DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![mid]));
    graph.insert_node(Node::new(
        NodeId(0),
        if negative { "Neg" } else { "Identity" },
        vec![Some(mid)],
        vec![out],
    ));
    graph.add_output(out);
    graph
}
#[test]
fn exported_anonymous_edges_and_index_only_branches_execute_through_native_sessions() {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let cond = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    graph.add_input(cond);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    let mid = graph.create_value(DataType::Float32, static_shape([2]));
    let captured = graph.create_named_value("capture", DataType::Float32, static_shape([2]));
    let out = graph.create_value(DataType::Float32, static_shape([2]));
    graph.add_output(out);
    graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![mid]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(mid)],
        vec![captured],
    ));
    let choose = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![out]));
    graph
        .subgraphs
        .insert((choose, "then_branch".into()), branch(false));
    graph
        .subgraphs
        .insert((choose, "else_branch".into()), branch(true));
    let bytes =
        onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph)).unwrap();
    let mut session = InferenceSession::builder()
        .model_bytes(bytes.to_vec())
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    for condition in [true, false, true, false] {
        let flag = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(condition)]).unwrap();
        let x = Tensor::from_f32(&[2], &[2., 3.]).unwrap();
        let result = session.run(&[("condition", &flag), ("x", &x)]).unwrap();
        let expected: Vec<u8> = (if condition { [2f32, 3.] } else { [-2f32, -3.] })
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].as_bytes(), expected);
    }
    assert!(graph.value(mid).name.is_none() && graph.value(out).name.is_none());
}
