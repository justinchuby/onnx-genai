use prost::Message as _;
use serde_json::{Value, json};
use std::path::Path;

/// The copied tiny tokenizer preserves short prompts, but the VLM decoder has
/// a larger output vocabulary. Every decoder output ID needs a real spelling.
pub fn complete_tokenizer(root: &Path, metadata: &mut Value) {
    let widths = metadata["pipeline"]["workflow"]["components"]
        .as_object()
        .expect("fixture declares its workflow components")
        .values()
        .filter_map(|component| {
            let port = component["ports"]["roles"]["logits"].as_str()?;
            // A sampler may name logits as an input role. Only a declared
            // output head supplies this fixture's vocabulary contract.
            let output = component["ports"]["outputs"].as_object()?.get(port)?;
            let declared = output["shape"]
                .as_array()
                .and_then(|shape| shape.last())
                .and_then(Value::as_u64)
                .and_then(|width| usize::try_from(width).ok())
                .filter(|width| *width > 0);
            let graph_width = component["implementation"]["artifact"]
                .as_str()
                .and_then(|artifact| {
                    use onnx_runtime_loader::proto::onnx;
                    let bytes = onnx_runtime_loader::read_model_binary(root.join(artifact), &onnx_runtime_loader::OnnxLoadLimits::default())
                        .expect("read the declared fixture logits producer");
                    let model = onnx::ModelProto::decode(bytes.as_slice())
                        .expect("decode the real fixture logits graph");
                    let graph = model.graph.as_ref().expect("fixture producer has a graph");
                    let output = graph
                        .output
                        .iter()
                        .find(|output| output.name == port)
                        .expect("declared logits role names a real graph output");
                    let Some(onnx::type_proto::Value::TensorType(tensor)) =
                        output.r#type.as_ref().and_then(|kind| kind.value.as_ref())
                    else {
                        panic!("fixture logits output must declare a tensor type");
                    };
                    let dimension = tensor
                        .shape
                        .as_ref()
                        .and_then(|shape| shape.dim.last())
                        .and_then(|dim| dim.value.as_ref());
                    match dimension {
                        Some(onnx::tensor_shape_proto::dimension::Value::DimValue(width))
                            if *width > 0 =>
                        {
                            usize::try_from(*width).ok()
                        }
                        _ => None,
                    }
                });
            if let (Some(declared), Some(actual)) = (declared, graph_width) {
                assert_eq!(declared, actual, "fixture graph and logits contract disagree");
            }
            Some(graph_width.or(declared).expect(
                "fixture logits graph or output contract must declare its positive vocabulary width",
            ))
        })
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(widths.len(), 1, "fixture declares one output vocabulary");
    let width = *widths.first().unwrap();
    // This generated package replaces the source fixture's tokenizer with
    // the tiny prompt vocabulary. Author the replacement vocabulary from its
    // real logits producer rather than retaining an unrelated source value.
    metadata["package"]["tokenizer"]["vocab_size"] = json!(width);
    let path = root.join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let original = tokenizer.clone();
    assert_eq!(tokenizer["model"]["type"], "WordLevel");
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    let existing: std::collections::BTreeSet<_> =
        vocab.values().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!(
        existing.len(),
        vocab.len(),
        "fixture token IDs must be unique"
    );
    assert!(existing.iter().all(|&id| id < width as u64));
    for id in 0..width {
        if !existing.contains(&(id as u64)) {
            assert!(vocab.insert(format!("tok{id}"), json!(id)).is_none());
        }
    }
    assert_eq!(vocab.len(), width);
    for (spelling, id) in original["model"]["vocab"].as_object().unwrap() {
        assert_eq!(vocab.get(spelling), Some(id), "preserve original token IDs");
    }
    for field in [
        "decoder",
        "normalizer",
        "pre_tokenizer",
        "post_processor",
        "added_tokens",
    ] {
        assert_eq!(
            tokenizer[field], original[field],
            "preserve tokenizer {field}"
        );
    }
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
}
