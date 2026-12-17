use super::*;
use onnx::type_proto;
use std::{
    num::NonZeroUsize,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "nxrt-declared-ports-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}
fn tensor(shape: Option<onnx::TensorShapeProto>) -> onnx::TypeProto {
    onnx::TypeProto {
        value: Some(type_proto::Value::TensorType(type_proto::Tensor {
            // The declaration reader must not be limited by an ORT dtype enum.
            elem_type: 11,
            shape,
        })),
        ..Default::default()
    }
}
fn port(name: &str, declared_type: Option<onnx::TypeProto>) -> onnx::ValueInfoProto {
    onnx::ValueInfoProto {
        name: name.into(),
        r#type: declared_type,
        ..Default::default()
    }
}
fn model(graph: onnx::GraphProto) -> Vec<u8> {
    onnx::ModelProto {
        ir_version: 9,
        graph: Some(graph),
        ..Default::default()
    }
    .encode_to_vec()
}
#[test]
fn declarations_preserve_rank_symbols_zero_unset_and_missing_types() {
    use onnx::tensor_shape_proto::{Dimension, dimension::Value};
    let shaped = tensor(Some(onnx::TensorShapeProto {
        dim: vec![
            Dimension {
                value: Some(Value::DimParam("batch".into())),
                ..Default::default()
            },
            Dimension {
                value: Some(Value::DimValue(0)),
                ..Default::default()
            },
            Dimension::default(),
        ],
    }));
    let unknown = tensor(None);
    let scalar = tensor(Some(onnx::TensorShapeProto { dim: vec![] }));
    let bytes = model(onnx::GraphProto {
        input: vec![
            port("shaped", Some(shaped.clone())),
            port("unknown", Some(unknown.clone())),
            port("scalar", Some(scalar.clone())),
            port("untyped", None),
        ],
        output: vec![port("result", Some(shaped.clone()))],
        ..Default::default()
    });
    let declarations = declared_graph_ports(&bytes, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(
        declarations
            .inputs
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>(),
        ["shaped", "unknown", "scalar", "untyped"]
    );
    assert_eq!(declarations.inputs[0].declared_type, Some(shaped.clone()));
    assert_eq!(declarations.inputs[1].declared_type, Some(unknown));
    assert_eq!(declarations.inputs[2].declared_type, Some(scalar));
    assert_eq!(declarations.inputs[3].declared_type, None);
    assert_eq!(declarations.outputs[0].declared_type, Some(shaped));
    assert!(declarations.inputs.iter().all(|p| !p.has_initializer));
}
#[test]
fn declarations_keep_non_dense_types_and_dense_sparse_initializer_inputs_without_weight_io() {
    let directory = Directory::new();
    let path = directory.0.join("model.onnx");
    let text = r#"ir_version: 9
        graph {
          input { name: "dense" type { tensor_type { elem_type: 1 shape {} } } }
          input { name: "sparse" type { sparse_tensor_type { elem_type: 1 shape {} } } }
          input { name: "sequence" type { sequence_type { elem_type { tensor_type { elem_type: 1 shape {} } } } } }
          output { name: "result" type { sequence_type { elem_type { tensor_type { elem_type: 1 shape {} } } } } }
          initializer { name: "dense" data_type: 1 data_location: EXTERNAL
            external_data { key: "location" value: "missing-dense.bin" } }
          sparse_initializer { values { name: "sparse" dims: 1 data_type: 1 data_location: EXTERNAL
            external_data { key: "location" value: "missing-sparse.bin" } }
            indices { dims: 1 data_type: 7 int64_data: 0 } dims: 1 }
        }"#;
    let limits = OnnxLoadLimits::default();
    let bytes = crate::proto::textproto_to_binary(text, &limits).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    let declarations = read_declared_graph_ports(&path, &limits).unwrap();
    assert_eq!(declarations, declared_graph_ports(&bytes, &limits).unwrap());
    assert_eq!(declarations.inputs.len(), 3);
    assert!(declarations.inputs[0].has_initializer);
    assert!(declarations.inputs[1].has_initializer);
    assert!(!declarations.inputs[2].has_initializer);
    assert!(matches!(
        declarations.inputs[1].declared_type.as_ref().unwrap().value,
        Some(type_proto::Value::SparseTensorType(_))
    ));
    assert!(matches!(
        declarations.inputs[2].declared_type.as_ref().unwrap().value,
        Some(type_proto::Value::SequenceType(_))
    ));
    assert_eq!(
        declarations.inputs[2].declared_type,
        declarations.outputs[0].declared_type
    );
    assert!(!directory.0.join("missing-dense.bin").exists());
    assert!(!directory.0.join("missing-sparse.bin").exists());
    let text_path = directory.0.join("model.textproto");
    std::fs::write(&text_path, text).unwrap();
    assert_eq!(
        read_declared_graph_ports(&text_path, &limits).unwrap(),
        declarations
    );
    let tiny = OnnxLoadLimits {
        text_bytes: NonZeroUsize::new(4).unwrap(),
        ..limits
    };
    assert!(matches!(
        read_declared_graph_ports(&text_path, &tiny),
        Err(LoaderError::LoadLimit {
            limit: "text_bytes",
            ..
        })
    ));
}
#[test]
fn skipped_inline_payloads_still_obey_admission_and_healthy_retry() {
    let directory = Directory::new();
    let path = directory.0.join("model.onnx");
    let bytes = model(onnx::GraphProto {
        input: vec![port("x", Some(tensor(None)))],
        initializer: vec![onnx::TensorProto {
            name: "unused_weight".into(),
            data_type: 1,
            dims: vec![16],
            raw_data: vec![0; 64],
            ..Default::default()
        }],
        ..Default::default()
    });
    std::fs::write(&path, &bytes).unwrap();
    let limits = OnnxLoadLimits {
        inline_tensor_bytes: NonZeroUsize::new(32).unwrap(),
        ..Default::default()
    };
    for result in [
        declared_graph_ports(&bytes, &limits),
        read_declared_graph_ports(&path, &limits),
    ] {
        assert!(matches!(
            result,
            Err(LoaderError::LoadLimit {
                limit: "inline_tensor_bytes",
                ..
            })
        ));
    }
    let healthy = OnnxLoadLimits::default();
    assert_eq!(
        read_declared_graph_ports(&path, &healthy).unwrap(),
        declared_graph_ports(&bytes, &healthy).unwrap()
    );
    let too_short = OnnxLoadLimits {
        binary_bytes: NonZeroUsize::new(bytes.len() - 1).unwrap(),
        ..healthy
    };
    assert!(matches!(
        read_declared_graph_ports(&path, &too_short),
        Err(LoaderError::LoadLimit {
            limit: "binary_bytes",
            ..
        })
    ));
}
#[test]
fn declaration_paths_keep_typed_io_errors_and_explain_empty_models() {
    let directory = Directory::new();
    let path = directory.0.join("missing.onnx");
    assert!(
        matches!(read_declared_graph_ports(&path, &OnnxLoadLimits::default()),
        Err(LoaderError::Io { path: actual, .. }) if actual == path)
    );
    std::fs::write(&path, []).unwrap();
    let error = read_declared_graph_ports(&path, &OnnxLoadLimits::default()).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("empty") && message.contains(&path.display().to_string()),
        "{message}"
    );
    assert!(matches!(
        declared_graph_ports(&[], &OnnxLoadLimits::default()),
        Err(LoaderError::GraphBuild(_))
    ));
}
