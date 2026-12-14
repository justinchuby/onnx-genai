use onnx_genai_metadata::TokenizerArtifactFormat;
use onnx_genai_metadata::schema::TokenizerArtifact;

#[test]
fn tokenizer_source_is_declared_independently_of_container_filename() {
    let embedded: TokenizerArtifact = serde_json::from_value(serde_json::json!({
        "location": "weights.data",
        "format": "gguf_hugging_face_json"
    }))
    .unwrap();
    assert_eq!(
        embedded.format,
        TokenizerArtifactFormat::GgufHuggingFaceJson
    );
    let vocabulary: TokenizerArtifact = serde_json::from_value(serde_json::json!({
        "location": "raw.data", "format": "gguf_vocabulary"
    }))
    .unwrap();
    assert_eq!(vocabulary.format, TokenizerArtifactFormat::GgufVocabulary);
    assert!(!vocabulary.format.is_standalone_json());
    let standalone: TokenizerArtifact = serde_json::from_value(serde_json::json!({
        "location": "tokenizer.gguf",
        "format": "hugging_face_json"
    }))
    .unwrap();
    assert_eq!(standalone.format, TokenizerArtifactFormat::HuggingFaceJson);
    let legacy: TokenizerArtifact =
        serde_json::from_str(r#"{"location":"tokenizer.json"}"#).unwrap();
    assert_eq!(legacy.format, TokenizerArtifactFormat::HuggingFaceJson);
}

#[test]
fn tokenizer_source_rejects_unknown_formats_and_undeclared_selector_fields() {
    for value in [
        serde_json::json!({"location":"weights.gguf","format":"ggml_vocabulary"}),
        serde_json::json!({"location":"weights.gguf","format":"gguf_hugging_face_json","key":"other"}),
        serde_json::json!({"location":"tokenizer.json","format":null}),
    ] {
        assert!(serde_json::from_value::<TokenizerArtifact>(value).is_err());
    }
}

#[test]
fn standalone_default_serialization_keeps_older_package_documents_unchanged() {
    let artifact: TokenizerArtifact =
        serde_json::from_str(r#"{"location":"tokenizer.json"}"#).unwrap();
    assert_eq!(
        serde_json::to_value(artifact).unwrap(),
        serde_json::json!({"location":"tokenizer.json"})
    );
}

#[test]
fn explicit_container_format_requires_its_declared_schema_version() {
    // Both actual container representations have the same authored floor;
    // a misleading file extension must not choose or bypass that representation.
    for (format, expected) in [
        (
            "gguf_hugging_face_json",
            TokenizerArtifactFormat::GgufHuggingFaceJson,
        ),
        ("gguf_vocabulary", TokenizerArtifactFormat::GgufVocabulary),
    ] {
        let mut document = serde_json::json!({
            "model":{"vocab_size":8},
            "package":{"tokenizer":{"byte_level":false,"artifacts":[
                {"location":"tokenizer.json", "format":format}
            ]}}
        });
        for version in ["v1.1", "v1.22"] {
            document["schema_version"] = serde_json::json!(version);
            let error = onnx_genai_metadata::parse_metadata_json(&document)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("v1.23") && error.contains("package.tokenizer.artifacts"),
                "{error}"
            );
        }
        document["schema_version"] = serde_json::json!("v1.23");
        let mut metadata = onnx_genai_metadata::parse_metadata_json(&document).unwrap();
        assert_eq!(
            metadata
                .package
                .as_ref()
                .unwrap()
                .tokenizer
                .as_ref()
                .unwrap()
                .artifacts[0]
                .format,
            expected
        );
        metadata.schema_version = Some("v1.22".into());
        let errors = onnx_genai_metadata::validate_metadata(&metadata)
            .expect_err("typed callers cannot bypass the container format floor");
        assert!(
            errors
                .iter()
                .any(|error| error.contains("v1.23")
                    && error.contains("package.tokenizer.artifacts")),
            "{errors:?}"
        );
    }
}
