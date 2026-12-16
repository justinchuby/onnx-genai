//! Unified `v1` schema version and output-protocol invariants.

use onnx_genai_metadata::{
    MetadataError, SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS,
    SchemaDocumentContext, SchemaFamily, SchemaVersion, WorkflowOutputFamily,
    WorkflowPublicationMode, parse_metadata, validate_metadata, version,
};

const PLAIN: &str = "model:\n  vocab_size: 32000\n";

fn with_version(document: &str, spelling: Option<&str>) -> String {
    match spelling {
        Some(spelling) => format!("schema_version: \"{spelling}\"\n{document}"),
        None => document.to_string(),
    }
}

#[test]
fn every_v1_spelling_loads_and_normalizes_to_supported_version() {
    for spelling in [None, Some("v1"), Some("1"), Some("1.0"), Some("v1.0")] {
        let document = with_version(PLAIN, spelling);
        let metadata = parse_metadata(&document, Some("yaml"))
            .unwrap_or_else(|error| panic!("{spelling:?} must load: {error}"));
        validate_metadata(&metadata).expect("plain v1 metadata validates");
        assert_eq!(
            version::normalize(metadata.schema_version.as_deref()).unwrap(),
            SUPPORTED_SCHEMA_VERSION
        );
    }
}

#[test]
fn emitter_constant_matches_supported_version() {
    assert_eq!(SCHEMA_VERSION, "v1");
    assert_eq!(
        version::normalize(Some(SCHEMA_VERSION)).unwrap(),
        SUPPORTED_SCHEMA_VERSION
    );
    assert_eq!(SUPPORTED_SCHEMA_VERSION.to_string(), "v1.0");
}

#[test]
fn newer_minor_and_major_versions_are_refused_before_serde() {
    let newer_minor = format!("schema_version: \"v1.1\"\nfuture_field: true\n{PLAIN}");
    let error = parse_metadata(&newer_minor, Some("yaml")).expect_err("v1.1 is unsupported");
    let MetadataError::UnsupportedSchema(unsupported) = &error else {
        panic!("expected UnsupportedSchema, got {error:?}");
    };
    assert_eq!(unsupported.family, SchemaFamily::InferenceMetadata);
    assert_eq!(unsupported.observed, SchemaVersion::new(1, 1));
    assert_eq!(unsupported.supported, SUPPORTED_SCHEMA_VERSIONS);
    assert_eq!(unsupported.document, SchemaDocumentContext::InMemory);
    assert!(!error.to_string().contains("unknown field"), "{error}");

    let newer_major = format!("schema_version: \"v2.0\"\nfuture_field: true\n{PLAIN}");
    let error = parse_metadata(&newer_major, Some("yaml")).expect_err("v2.0 is unsupported");
    assert!(matches!(error, MetadataError::UnsupportedSchema(_)));
}

#[test]
fn output_family_defaults_to_materialized_and_enforces_legal_emit_modes() {
    let yaml = r#"
schema_version: v1
pipeline:
  workflow:
    manifest: {}
    inputs:
      x: { contract: { dtype: int64, shape: [1] }, role: { kind: opaque }, source: { kind: literal }, required: false, default: 1 }
    outputs:
      answer:
        contract: { dtype: int64, shape: [1] }
        role: tensor
        stage: pre_adapter
    components: {}
    steps:
      - kind: emit
        value: x
        output: answer
        mode: event
"#;
    let metadata = parse_metadata(yaml, Some("yaml")).expect("parses");
    assert_eq!(
        metadata.pipeline.as_ref().unwrap().workflow.outputs["answer"].family,
        WorkflowOutputFamily::Materialized
    );
    assert_eq!(
        metadata
            .pipeline
            .as_ref()
            .unwrap()
            .workflow
            .publication_mode,
        WorkflowPublicationMode::CommitOnly
    );
    let errors = validate_metadata(&metadata).expect_err("event emit into materialized must fail");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("Event") && e.contains("Materialized")),
        "{errors:#?}"
    );
}

#[test]
fn provisional_revisions_require_revision_family_on_all_outputs() {
    let yaml = r#"
schema_version: v1
pipeline:
  workflow:
    manifest: {}
    publication_mode: provisional_revisions
    outputs:
      answer:
        contract: { dtype: int64, shape: [1] }
        role: tensor
        family: { kind: materialized }
        stage: pre_adapter
    components: {}
    steps: []
"#;
    let metadata = parse_metadata(yaml, Some("yaml")).expect("parses");
    let errors =
        validate_metadata(&metadata).expect_err("provisional_revisions requires revisions family");
    assert!(
        errors.iter().any(|e| e.contains("provisional_revisions")),
        "{errors:#?}"
    );
}

#[test]
fn world_model_video_and_action_roles_validate_in_v1() {
    let yaml = r#"
schema_version: v1
pipeline:
  workflow:
    manifest: {}
    inputs:
      num_frames:
        contract: { dtype: int64, shape: [1] }
        role: { kind: runtime, version: "1.0", role: num_frames }
        source: { kind: request }
        required: false
        default: 8
      video_ref:
        contract: { dtype: uint8, shape: [video_bytes] }
        role: { kind: runtime, version: "1.0", role: video_media }
        source: { kind: request }
        required: false
        present_as: has_video
    outputs:
      video:
        contract: { dtype: float32, shape: [1, 3, frames, height, width], batch_layout: { kind: request_aligned, axis: 0 } }
        role: video
        value_range: negative_one_to_one
        stage: pre_adapter
      action:
        contract: { dtype: float32, shape: [1, steps, action_dim], batch_layout: { kind: request_aligned, axis: 0 } }
        role: action
        stage: pre_adapter
    components:
      world:
        implementation: { kind: onnx, artifact: world.onnx }
        ports:
          inputs:
            num_frames: { dtype: int64, shape: [1] }
          outputs:
            video: { dtype: float32, shape: [1, 3, frames, height, width], batch_layout: { kind: request_aligned, axis: 0 } }
            action: { dtype: float32, shape: [1, steps, action_dim], batch_layout: { kind: request_aligned, axis: 0 } }
    steps:
      - kind: invoke
        component: world
        inputs: { num_frames: num_frames }
        outputs: { video: out.video, action: out.action }
      - kind: emit
        value: out.video
        output: video
        mode: replace
      - kind: emit
        value: out.action
        output: action
        mode: replace
"#;
    let metadata = parse_metadata(yaml, Some("yaml")).expect("world-model workflow parses");
    validate_metadata(&metadata).expect("world-model workflow validates");

    let missing_range = yaml.replace("        value_range: negative_one_to_one\n", "");
    let bad = parse_metadata(&missing_range, Some("yaml")).expect("parses");
    let errors = validate_metadata(&bad).expect_err("video output must declare value_range");
    assert!(
        errors.iter().any(|e| e.contains("value_range")),
        "{errors:#?}"
    );
}
