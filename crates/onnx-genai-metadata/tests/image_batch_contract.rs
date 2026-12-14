//! Versioned, explicit indexed encoded-image transport contracts.
use onnx_genai_metadata::extensions::{IMAGE_PREPROCESS_V3, PreprocessingOutputScope};
use onnx_genai_metadata::lowering::compile_workflow;
use onnx_genai_metadata::{InferenceMetadata, validate_metadata};
use serde_json::{Value, json};

fn authored() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/onnx_genai_workflows/image_batch_decoder/inference_metadata.yaml"
    ))
    .unwrap()
}
#[test]
fn indexed_images_keep_declared_boundaries_and_component_local_output_scope() {
    let value = authored();
    let metadata: InferenceMetadata = serde_json::from_value(value).unwrap();
    validate_metadata(&metadata).unwrap();
    compile_workflow(metadata.pipeline.unwrap().workflow.view()).unwrap();
    assert_eq!(
        PreprocessingOutputScope::for_adapter(
            IMAGE_PREPROCESS_V3.identity,
            IMAGE_PREPROCESS_V3.version
        )
        .unwrap(),
        PreprocessingOutputScope::ComponentPort
    );
}
#[test]
fn indexed_image_offsets_reject_missing_wrong_dtype_rank_short_extent_and_extra_port() {
    for (label, offsets) in [
        ("missing", Value::Null),
        ("dtype", json!({"dtype":"uint8","shape":["boundaries"]})),
        ("rank", json!({"dtype":"int64","shape":[1,"boundaries"]})),
        ("short", json!({"dtype":"int64","shape":[1]})),
    ] {
        let mut value = authored();
        let ports =
            value["pipeline"]["workflow"]["components"]["image_preprocess"]["ports"]["inputs"]
                .as_object_mut()
                .unwrap();
        if offsets.is_null() {
            ports.remove("offsets");
        } else {
            ports.insert("offsets".into(), offsets);
        }
        let metadata: InferenceMetadata = serde_json::from_value(value).unwrap();
        let errors = validate_metadata(&metadata).unwrap_err().join("\n");
        assert!(
            errors.contains("offsets") && errors.contains("version 3"),
            "{label}: {errors}"
        );
    }
    let mut value = authored();
    value["pipeline"]["workflow"]["components"]["image_preprocess"]["ports"]["inputs"]["unowned_file"] =
        json!({"dtype":"uint8","shape":["bytes"]});
    let metadata: InferenceMetadata = serde_json::from_value(value).unwrap();
    let errors = validate_metadata(&metadata).unwrap_err().join("\n");
    assert!(
        errors.contains("exactly 'encoded' and 'offsets'"),
        "{errors}"
    );
}
#[test]
fn output_scope_uses_the_registered_adapter_pair_without_inventing_other_abis() {
    for abi in [
        "onnx-genai.image-preprocess",
        "onnx-genai.audio-preprocess",
        "onnx-genai.video-preprocess",
    ] {
        assert_eq!(
            PreprocessingOutputScope::for_adapter(abi, "1").unwrap(),
            PreprocessingOutputScope::WorkflowValue
        );
    }
    for (abi, version) in [
        ("onnx-genai.audio-preprocess", "3"),
        ("onnx-genai.video-preprocess", "2"),
        ("onnx-genai.image-preprocess", "4"),
        ("unregistered-preprocess", "1"),
    ] {
        let error = PreprocessingOutputScope::for_adapter(abi, version).unwrap_err();
        assert!(error.contains(&format!("{abi}@{version}")), "{error}");
    }
}
