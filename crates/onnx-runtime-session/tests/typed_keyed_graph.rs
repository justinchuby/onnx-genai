//! Real Native execution of directly constructed IR with canonical keyed weights.
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, WeightRef, static_shape};
use onnx_runtime_loader::{KeyedWeightFile, WeightStore};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{path::PathBuf, sync::Arc};

fn model() -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert("".into(), 21);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 3]));
    let w = graph.create_named_value("weight", DataType::Float32, static_shape([3, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
    graph.add_input(x);
    graph.set_initializer(
        w,
        WeightRef::Unresolved {
            dtype: DataType::Float32,
            dims: vec![3, 2],
        },
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    graph.add_output(y);
    graph
}
fn weights() -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("typed_keyed_graph_session");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("weights.safetensors");
    let mut header = br#"{"source":{"dtype":"F32","shape":[3,2],"data_offsets":[0,24]}}"#.to_vec();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend((1..=6).flat_map(|n| (n as f32).to_le_bytes()));
    std::fs::write(&path, bytes).unwrap();
    path
}
#[test]
fn typed_keyed_graph_executes_real_native_matmul_without_serialization_and_retries() {
    let path = weights();
    let mut wrong = model();
    let id = *wrong.initializers().keys().next().unwrap();
    wrong.set_initializer(
        id,
        WeightRef::Unresolved {
            dtype: DataType::Float32,
            dims: vec![2, 3],
        },
    );
    assert!(
        InferenceSession::builder()
            .model_graph_with_keyed_weights(
                wrong,
                vec![KeyedWeightFile::safetensors(&path).rename("source", "weight")]
            )
            .device(DevicePreference::Cpu)
            .build()
            .is_err()
    );
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            model(),
            vec![KeyedWeightFile::safetensors(&path).rename("source", "weight")],
        )
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    for (input, expected) in [([1., 2., 3.], [22., 28.]), ([3., 2., 1.], [14., 20.])] {
        let input = Tensor::from_f32(&[1, 3], &input).unwrap();
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].to_vec_f32(), expected);
    }
    let weight = session
        .initializer_store()
        .named_initializer("weight")
        .unwrap();
    assert!(
        session
            .initializer_store()
            .external_mmap_provenance(weight.weight())
            .is_some()
    );
    assert!(!path.parent().unwrap().join("model.onnx").exists());
}
#[test]
fn bound_model_graph_refuses_ambiguous_keyed_file_instead_of_ignoring_it() {
    let error = InferenceSession::builder()
        .model_graph(model(), Arc::new(WeightStore::new()))
        .keyed_weight_file(KeyedWeightFile::safetensors("must-not-open.safetensors"))
        .device(DevicePreference::Cpu)
        .build()
        .err()
        .expect("bound graph and keyed source are contradictory");
    assert!(
        error.to_string().contains("model_graph_with_keyed_weights"),
        "{error}"
    );
}
