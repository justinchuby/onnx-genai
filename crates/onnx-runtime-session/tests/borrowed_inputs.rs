use onnx_runtime_ir::{DataType, Dim, Graph, Node, NodeId};
use onnx_runtime_session::{HostTensorRef, InferenceSession};

fn dynamic_relu() -> InferenceSession {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let n = graph.intern_symbol("n");
    let input = graph.create_named_value("input", DataType::Float32, vec![Dim::Symbolic(n)]);
    graph.add_input(input);
    let out = graph.create_named_value("output", DataType::Float32, vec![Dim::Symbolic(n)]);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(input)], vec![out]));
    graph.add_output(out);
    InferenceSession::from_graph(graph).unwrap()
}

#[test]
fn public_host_input_run_rebinds_dynamic_geometry_and_ignores_padding() {
    let mut session = dynamic_relu();
    let bytes: Vec<u8> = [-1f32, 2., -3., 4.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    for count in [4, 2, 0, 3] {
        let shape = [count];
        let input = HostTensorRef::new(DataType::Float32, &shape, &bytes).unwrap();
        let outputs = session.run_host_inputs(&[("input", input)]).unwrap();
        assert_eq!(outputs[0].shape, [count]);
        assert_eq!(outputs[0].to_vec_f32(), [0., 2., 0., 4.][..count]);
    }
}

#[test]
fn borrowed_host_inputs_keep_existing_name_dtype_and_required_input_checks() {
    let mut session = dynamic_relu();
    let bytes = 1i32.to_le_bytes();
    let wrong_dtype = HostTensorRef::new(DataType::Int32, &[1], &bytes).unwrap();
    let error = session
        .run_host_inputs(&[("input", wrong_dtype)])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("input") && error.contains("Float32") && error.contains("Int32"),
        "{error}"
    );
    let input = HostTensorRef::new(DataType::Float32, &[1], &bytes).unwrap();
    let error = session
        .run_host_inputs(&[("unknown", input)])
        .unwrap_err()
        .to_string();
    assert!(error.contains("unknown"), "{error}");
    let error = session.run_host_inputs(&[]).unwrap_err().to_string();
    assert!(error.contains("input"), "{error}");
    let zero = [0u8; 4];
    let input = HostTensorRef::new(DataType::Float32, &[1], &zero).unwrap();
    assert_eq!(
        session.run_host_inputs(&[("input", input)]).unwrap()[0].to_vec_f32(),
        [0.]
    );
}

#[test]
fn host_input_tensor_only_api_reports_sequence_outputs_after_safe_cleanup() {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let input = graph.create_named_value("input", DataType::Float32, vec![1.into()]);
    graph.add_input(input);
    let sequence = graph.create_value(DataType::Float32, vec![]);
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceConstruct",
        vec![Some(input)],
        vec![sequence],
    ));
    graph.add_output(sequence);
    let mut session = InferenceSession::from_graph(graph).unwrap();
    let bytes = 1f32.to_le_bytes();
    let input = HostTensorRef::new(DataType::Float32, &[1], &bytes).unwrap();
    let error = session
        .run_host_inputs(&[("input", input)])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("run_host_inputs")
            && error.contains("Sequence")
            && error.contains("run_outputs"),
        "{error}"
    );
    let owned = onnx_runtime_session::Tensor::from_f32(&[1], &[2.]).unwrap();
    let outputs = session.run_outputs(&[("input", &owned)]).unwrap();
    assert!(matches!(
        &outputs[0],
        onnx_runtime_session::SessionOutput::Sequence(_)
    ));
}
