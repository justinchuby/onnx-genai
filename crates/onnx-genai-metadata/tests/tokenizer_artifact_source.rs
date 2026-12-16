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
        serde_json::json!({"location":"tokenizer.json","format":"hugging_face_json"})
    );
}

#[test]
fn explicit_container_format_requires_its_declared_schema_version() {
    for (format, expected) in [
        (
            "gguf_hugging_face_json",
            TokenizerArtifactFormat::GgufHuggingFaceJson,
        ),
        ("gguf_vocabulary", TokenizerArtifactFormat::GgufVocabulary),
    ] {
        let document = serde_json::json!({
            "schema_version": "v1",
            "model":{"vocab_size":8},
            "package":{"tokenizer":{"byte_level":false,"artifacts":[
                {"location":"tokenizer.json", "format":format}
            ]}}
        });
        let metadata = onnx_genai_metadata::parse_metadata_json(&document).unwrap();
        onnx_genai_metadata::validate_metadata(&metadata).unwrap();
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
    }
}
