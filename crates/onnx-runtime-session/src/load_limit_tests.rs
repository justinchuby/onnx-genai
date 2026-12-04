use super::*;
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_loader::{LoaderError, Model, ModelMetadata, OnnxLoadLimits, encode_model};
use std::num::NonZeroUsize;

fn model() -> Vec<u8> {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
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
    assert_eq!(builder.model_bytes.as_ref().unwrap().as_ptr(), ptr);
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
