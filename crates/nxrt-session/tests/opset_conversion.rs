use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
use nxrt_session::{InferenceSession, SessionError, Tensor};

fn softmax_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 2, 3]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2, 3]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]));
    graph
}

#[test]
fn strict_conversion_runs_before_native_fusion_and_preserves_softmax_semantics() {
    let graph = softmax_graph();
    let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
    let mut baseline = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .option("optimization", "none")
        .build()
        .unwrap();
    let mut converted = InferenceSession::builder()
        .model_graph(graph, weights)
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(converted.graph().opset_import(""), Some(29));
    let tensor = Tensor::from_f32(&[1, 2, 3], &[0.5, -1.0, 2.0, -0.5, 1.5, 0.25]).unwrap();
    let reference = baseline.run(&[("x", &tensor)]).unwrap();
    let actual = converted.run(&[("x", &tensor)]).unwrap();
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0].shape, reference[0].shape);
    for (actual, reference) in actual[0].to_vec_f32().iter().zip(reference[0].to_vec_f32()) {
        assert!(
            (actual - reference).abs() <= 1e-6,
            "{actual} != {reference}"
        );
    }
    assert!((actual[0].to_vec_f32().iter().sum::<f32>() - 1.0).abs() <= 1e-6);
}

#[test]
fn strict_unknown_node_reports_scope_and_invalid_policy_is_explicit() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "FutureOp", vec![Some(x)], vec![y]);
    node.name = "future".into();
    graph.insert_node(node);
    let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
    let error = match InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .option("opset_conversion", "strict")
        .build()
    {
        Err(error) => error,
        Ok(_) => panic!("strict conversion must reject an unknown standard operator"),
    };
    assert!(
        matches!(error, SessionError::OpsetConversion { diagnostics } if diagnostics.contains("model/future") && diagnostics.contains("FutureOp"))
    );
    assert!(matches!(
        InferenceSession::builder().model_graph(graph, weights).option("opset_conversion", "invalid").build(),
        Err(SessionError::InvalidOption { key, .. }) if key == "opset_conversion"
    ));
}

#[test]
fn hamming_window_conversion_keeps_legacy_coefficients_bit_exact() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let x = graph.create_named_value("x", DataType::Int64, static_shape([]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([8]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "HammingWindow",
        vec![Some(x)],
        vec![y],
    ));
    let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
    let mut baseline = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .option("optimization", "none")
        .build()
        .unwrap();
    let mut converted = InferenceSession::builder()
        .model_graph(graph, weights)
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(converted.graph().opset_import(""), Some(29));
    let node = converted
        .graph()
        .nodes()
        .values()
        .find(|node| node.op_type == "HammingWindow")
        .unwrap();
    assert_eq!(
        node.attr("alpha").and_then(Attribute::as_float),
        Some((25.0f64 / 46.0) as f32)
    );
    let input = Tensor::from_raw(DataType::Int64, vec![], &8i64.to_le_bytes()).unwrap();
    let old = baseline.run(&[("x", &input)]).unwrap();
    let new = converted.run(&[("x", &input)]).unwrap();
    assert_eq!(old[0].to_vec_f32(), new[0].to_vec_f32());
}

#[test]
fn auto_retains_fp16_group_norm_when_rewrite_is_not_claimed() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    let x = graph.create_named_value("x", DataType::Float16, static_shape([1, 4, 3]));
    let scale = graph.create_named_value("scale", DataType::Float16, static_shape([2]));
    let bias = graph.create_named_value("bias", DataType::Float16, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float16, static_shape([1, 4, 3]));
    for value in [x, scale, bias] {
        graph.add_input(value);
    }
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "GroupNormalization",
        vec![Some(x), Some(scale), Some(bias)],
        vec![y],
    );
    node.attributes
        .insert("num_groups".into(), Attribute::Int(2));
    graph.insert_node(node);
    let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
    let auto = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .build()
        .unwrap();
    assert_eq!(auto.graph().opset_import(""), Some(18));
    let strict = match InferenceSession::builder()
        .model_graph(graph, weights)
        .option("opset_conversion", "strict")
        .build()
    {
        Err(error) => error,
        Ok(_) => {
            panic!("strict conversion must report the unsupported rewritten GroupNormalization")
        }
    };
    assert!(
        matches!(strict, SessionError::OpsetConversion { diagnostics } if diagnostics.contains("GroupNormalization") && diagnostics.contains("stash_type=10"))
    );
}
