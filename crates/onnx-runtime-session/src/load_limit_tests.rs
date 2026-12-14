use super::*;
use onnx_runtime_ir::{DataType, Dim, Graph, Node, NodeId};
use onnx_runtime_loader::{LoaderError, Model, ModelMetadata, OnnxLoadLimits, encode_model};
use std::num::NonZeroUsize;

fn model() -> Vec<u8> {
    relu_model(Some(2))
}

fn relu_model(extent: Option<usize>) -> Vec<u8> {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let dim = extent.map_or_else(|| Dim::Symbolic(graph.intern_symbol("n")), Dim::Static);
    let x = graph.create_named_value("x", DataType::Float32, vec![dim]);
    let y = graph.create_named_value("y", DataType::Float32, vec![dim]);
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    encode_model(&Model::new(&graph).with_metadata(ModelMetadata {
        producer_name: "load-limits-recovery".into(),
        ..Default::default()
    }))
    .unwrap()
}

#[test]
fn owned_model_bytes_apply_final_limits_before_metadata_and_allow_healthy_retry() {
    let bytes = model();
    let ptr = bytes.as_ptr();
    let builder = InferenceSession::builder().model_bytes(bytes);
    assert!(matches!(
        builder.model_source.as_ref(),
        Some(crate::ModelSource::Bytes(owned)) if owned.as_ptr() == ptr
    ));
    let limits = OnnxLoadLimits {
        binary_bytes: NonZeroUsize::new(1).unwrap(),
        ..Default::default()
    };
    let error = builder
        .load_limits(limits)
        .build()
        .err()
        .expect("tiny byte cap must reject");
    assert!(
        matches!(
            error,
            SessionError::Load(LoaderError::LoadLimit {
                limit: "binary_bytes",
                ..
            })
        ),
        "{error}"
    );
    let mut healthy = InferenceSession::builder()
        .model_bytes(model())
        .build()
        .unwrap();
    assert_eq!(
        healthy.model_metadata().producer_name,
        "load-limits-recovery"
    );
    let x = Tensor::from_f32(&[2], &[-2., 3.]).unwrap();
    assert_eq!(healthy.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0., 3.]);
}

#[test]
fn session_metadata_cannot_bypass_custom_wire_item_limit() {
    let limits = OnnxLoadLimits {
        proto_items: NonZeroUsize::new(1).unwrap(),
        ..Default::default()
    };
    let error = InferenceSession::builder()
        .load_limits(limits)
        .model_bytes(model())
        .build()
        .err()
        .expect("metadata decode must admit wire items");
    assert!(
        matches!(
            error,
            SessionError::Load(LoaderError::LoadLimit {
                limit: "proto_items",
                ..
            })
        ),
        "{error}"
    );
    assert!(InferenceSession::load_bytes(model()).is_ok());
}

#[test]
fn prepared_model_rebuilds_profiles_with_original_weight_owner_and_metadata() {
    let source = InferenceSession::builder()
        .model_bytes(relu_model(None))
        .prepare_model()
        .unwrap();
    let weights = std::sync::Arc::clone(&source.weights);
    for values in [&[-2., 3.][..], &[-4., 5., -6.][..]] {
        let mut session = InferenceSession::builder()
            .prepared_model(source.clone())
            .dimension_override("x", 0, values.len())
            .build()
            .unwrap();
        assert!(std::sync::Arc::ptr_eq(
            session.initializer_store(),
            &weights
        ));
        assert_eq!(
            session.model_metadata().producer_name,
            "load-limits-recovery"
        );
        let x = Tensor::from_f32(&[values.len()], values).unwrap();
        let y = session.run(&[("x", &x)]).unwrap();
        assert_eq!(y[0].shape, [values.len()]);
        let expected: Vec<_> = values.iter().map(|x| x.max(0.0)).collect();
        assert_eq!(y[0].to_vec_f32(), expected);
    }
}
