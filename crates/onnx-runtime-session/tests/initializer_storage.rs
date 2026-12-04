use onnx_runtime_ir::{DataType, Graph, Node, NodeId, WeightRef, static_shape};
use onnx_runtime_session::InferenceSession;

#[test]
fn metadata_only_initializer_cannot_execute_until_storage_is_bound() {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let weight = graph.create_named_value("expert_bank", DataType::Float32, static_shape([2]));
    graph.set_initializer(
        weight,
        WeightRef::Unresolved {
            dtype: DataType::Float32,
            dims: vec![2],
        },
    );
    let out = graph.create_named_value("Y", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(weight)],
        vec![out],
    ));
    graph.add_output(out);
    let error = onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("expert_bank") && error.contains("bind inline or external storage"),
        "{error}"
    );
    let error = match InferenceSession::from_graph(graph.clone()) {
        Ok(_) => panic!("unresolved storage must never fabricate executable weights"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("expert_bank")
            && error.contains("bind unresolved")
            && error.contains("WeightStore"),
        "{error}"
    );
    graph.set_initializer(
        weight,
        WeightRef::Inline(
            onnx_runtime_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [1f32, 2.].into_iter().flat_map(f32::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    let bytes =
        onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph)).unwrap();
    let mut session = InferenceSession::from_graph(
        onnx_runtime_loader::load_model_bytes(
            &bytes,
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(session.run(&[]).unwrap()[0].to_vec_f32(), [1., 2.]);
}
