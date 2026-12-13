//! What a document's declared schema version buys, and what it has to cost.
//!
//! Every structure in this schema denies unknown fields, so absence — not
//! tolerance — is the compatibility mechanism: a package that uses nothing new
//! keeps loading on every runtime it loaded on before, and one that uses
//! something new needs a reader that knows it. Two things follow, and both are
//! tested here. A reader has to compare versions *before* it deserializes, or a
//! newer document is reported as a typo. And a document has to declare the
//! version whose fields it actually uses, or the comparison is made against a
//! number that is not true.
//!
//! One limit on the first sentence, tested in `encoder_batching.rs` rather than
//! here: it holds for fields that were *added*, not for a field that was
//! reshaped. While this schema is pre-release a field may change shape outright
//! — `token_packed` moved its ownership pair into a `levels` chain — and then a
//! document using nothing new still does not load, because the spelling it uses
//! is gone rather than merely older. That is a refusal naming the migration,
//! never a silent reinterpretation, and it is not something a version number
//! arbitrates.

use onnx_genai_metadata::{
    INITIAL_SCHEMA_VERSION, InferenceMetadata, MetadataError, SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS, SchemaDocumentContext, SchemaFamily,
    SchemaVersion, WorkflowOutputFamily, WorkflowPublicationMode, parse_metadata,
    parse_metadata_json, validate_metadata, version,
};

/// The smallest document that says nothing new.
const PLAIN: &str = "model:\n  vocab_size: 32000\n";

/// The smallest document that uses a field 1.1 introduced.
const PADDED: &str = r#"
pipeline:
  workflow:
    manifest: {}
    inputs:
      pixel_values:
        contract:
          dtype: float32
          shape: [batch, tiles, hidden]
          batch_layout: { kind: request_aligned, axis: 0 }
          padding: [{ dimension: tiles, valid_lengths: tile_lengths }]
        role: { kind: opaque }
        source: { kind: application, name: pixel_values }
      tile_lengths:
        contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: application, name: tile_lengths }
    outputs:
      tokens:
        contract: { dtype: int64, shape: [batch, generated], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tokens
        stage: pre_adapter
    components:
      vision:
        implementation: { kind: onnx, artifact: vision.onnx }
        ports:
          inputs:
            pixels:
              dtype: float32
              shape: [batch, tiles, hidden]
              batch_layout: { kind: request_aligned, axis: 0 }
              padding: [{ dimension: tiles, valid_lengths: lengths }]
            lengths: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            token: { dtype: int64, shape: [batch, generated], batch_layout: { kind: request_aligned, axis: 0 } }
    steps:
      - kind: invoke
        component: vision
        inputs: { pixels: pixel_values, lengths: tile_lengths }
        outputs: { token: raw }
      - kind: emit
        value: raw
        output: tokens
        mode: replace
"#;

const OUTPUT_WITHOUT_FAMILY: &str = r#"
pipeline:
  workflow:
    manifest: {}
    outputs:
      answer:
        contract: { dtype: int64, shape: [sequence] }
        role: tensor
        stage: pre_adapter
    components: {}
    steps: []
"#;

fn with_version(document: &str, spelling: Option<&str>) -> String {
    match spelling {
        Some(spelling) => format!("schema_version: \"{spelling}\"\n{document}"),
        None => document.to_string(),
    }
}

#[test]
fn every_spelling_the_first_version_was_ever_written_in_still_loads() {
    // Nothing ever forced a canonical spelling, so four exist. A reader that
    // compared strings would refuse three correct packages.
    for spelling in [None, Some("v1"), Some("1"), Some("1.0"), Some("v1.0")] {
        let document = with_version(PLAIN, spelling);
        parse_metadata(&document, Some("yaml"))
            .unwrap_or_else(|error| panic!("{spelling:?} must still load: {error}"));
    }
}

#[test]
fn v1_8_does_not_require_optional_compressed_state() {
    let document = with_version(PLAIN, Some("v1.8"));
    let metadata = parse_metadata(&document, Some("yaml"))
        .expect("the compressed-state schema floor does not require the optional feature");
    validate_metadata(&metadata).expect("plain v1.8 metadata remains valid");
}

#[test]
fn the_constant_an_emitter_stamps_is_the_one_it_already_stamped() {
    // Changing this would rewrite the version string of every document a writer
    // touches, and with it the semantic identity, to say something no reader
    // distinguishes from what it said before.
    assert_eq!(SCHEMA_VERSION, "v1");
    assert_eq!(
        version::normalize(Some(SCHEMA_VERSION)).expect("the emitted constant is a version"),
        INITIAL_SCHEMA_VERSION
    );
    assert_eq!(INITIAL_SCHEMA_VERSION.to_string(), "v1.0");
    assert_eq!(SUPPORTED_SCHEMA_VERSION.to_string(), "v1.27");
}

#[test]
fn a_newer_document_is_refused_by_version_rather_than_by_the_first_field_it_uses() {
    // This is the whole point of reading the version first. The document below
    // is well formed at 1.28 and merely unreadable here; without the gate the
    // reader would report `unknown field` and send someone hunting for a typo.
    let document =
        format!("schema_version: \"1.28\"\nfuture_section: {{ shape: circular }}\n{PLAIN}");
    let error = parse_metadata(&document, Some("yaml")).expect_err("1.28 is newer than this build");
    let unsupported = match &error {
        MetadataError::UnsupportedSchema(unsupported) => unsupported,
        other => panic!("future schema must be typed unsupported, got {other:?}"),
    };
    assert_eq!(unsupported.family, SchemaFamily::InferenceMetadata);
    assert_eq!(unsupported.observed, SchemaVersion::new(1, 28));
    assert_eq!(unsupported.supported, SUPPORTED_SCHEMA_VERSIONS);
    assert_eq!(unsupported.document, SchemaDocumentContext::InMemory);
    let error = error.to_string();
    assert!(
        error.contains("schema version v1.28") && error.contains("reads up to v1.27"),
        "{error}"
    );
    assert!(
        !error.contains("unknown field"),
        "a newer document is not a malformed one: {error}"
    );
}

#[test]
fn v1_4_without_family_keeps_legacy_materialized_round_trip() {
    let document = with_version(OUTPUT_WITHOUT_FAMILY, Some("v1.4"));
    let metadata = parse_metadata(&document, Some("yaml")).expect("legacy output parses");
    let output = &metadata
        .pipeline
        .as_ref()
        .expect("pipeline")
        .workflow
        .outputs["answer"];
    assert_eq!(output.family, WorkflowOutputFamily::Materialized);
    assert!(!output.family_authored);

    let round_trip = serde_yaml::to_string(output).expect("legacy output serializes");
    assert!(
        !round_trip.contains("family:"),
        "serialization must not upgrade a v1.4 output by adding v1.5 semantics: {round_trip}"
    );
    let reparsed: onnx_genai_metadata::WorkflowOutput =
        serde_yaml::from_str(&round_trip).expect("legacy output round-trip parses");
    assert!(!reparsed.family_authored);
}

#[test]
fn v1_4_rejects_each_explicit_output_family_at_the_version_boundary() {
    for family in [
        "{ kind: materialized }",
        "{ kind: events }",
        "{ kind: revisions, version: \"1\" }",
    ] {
        let document = with_version(
            &OUTPUT_WITHOUT_FAMILY.replace(
                "stage: pre_adapter",
                &format!("family: {family}\n        stage: pre_adapter"),
            ),
            Some("v1.4"),
        );
        let error = parse_metadata(&document, Some("yaml"))
            .expect_err("v1.4 must not opt into output-family semantics");
        let reported = error.to_string();
        assert!(
            reported.contains("pipeline.workflow.outputs.answer.family")
                && reported.contains("authored schema version v1.4")
                && reported.contains("minimum schema version v1.5")
                && reported.contains("migrate/re-emit"),
            "{family}: {reported}"
        );
    }
}

#[test]
fn typed_deserialization_retains_authored_family_for_validation_and_admission() {
    let document = with_version(
        &OUTPUT_WITHOUT_FAMILY.replace(
            "stage: pre_adapter",
            "family: { kind: materialized }\n        stage: pre_adapter",
        ),
        Some("v1.4"),
    );
    let metadata: onnx_genai_metadata::InferenceMetadata =
        serde_yaml::from_str(&document).expect("typed deserializer retains the declaration");
    assert!(
        metadata
            .pipeline
            .as_ref()
            .expect("pipeline")
            .workflow
            .outputs["answer"]
            .family_authored
    );
    let errors = validate_metadata(&metadata).expect_err("typed validation must apply the gate");
    assert!(
        errors
            .join("\n")
            .contains("pipeline.workflow.outputs.answer.family"),
        "{errors:#?}"
    );
}

#[test]
fn typed_validation_gates_other_v1_5_output_protocol_fields() {
    for authored in [
        "stream: named\n        mode: append",
        "mode: retract",
        "mode: finalize",
    ] {
        let document = with_version(
            &OUTPUT_WITHOUT_FAMILY.replace(
                "steps: []",
                &format!(
                    "steps:\n      - kind: emit\n        value: produced\n        output: answer\n        {authored}"
                ),
            ),
            Some("v1.4"),
        );
        let metadata: onnx_genai_metadata::InferenceMetadata =
            serde_yaml::from_str(&document).expect("typed deserializer retains the emit");
        let errors =
            validate_metadata(&metadata).expect_err("typed validation must apply the v1.5 gate");
        assert!(
            errors
                .iter()
                .any(|error| error.contains("minimum schema version v1.5")),
            "{authored}: {errors:#?}"
        );
    }
}

#[test]
fn v1_5_requires_family_and_valid_families_round_trip() {
    let without_family = with_version(OUTPUT_WITHOUT_FAMILY, Some("v1.5"));
    let error = parse_metadata(&without_family, Some("yaml"))
        .expect_err("v1.5 output protocol must name an output family");
    assert!(
        error
            .to_string()
            .contains("pipeline.workflow.outputs.answer.family is required"),
        "{error}"
    );

    for family in [
        "{ kind: materialized }",
        "{ kind: events }",
        "{ kind: revisions, version: \"1\" }",
    ] {
        let document = with_version(
            &OUTPUT_WITHOUT_FAMILY.replace(
                "stage: pre_adapter",
                &format!("family: {family}\n        stage: pre_adapter"),
            ),
            Some("v1.5"),
        );
        let metadata = parse_metadata(&document, Some("yaml")).expect("v1.5 family parses");
        let output = &metadata
            .pipeline
            .as_ref()
            .expect("pipeline")
            .workflow
            .outputs["answer"];
        let serialized = serde_yaml::to_string(output).expect("v1.5 family serializes");
        assert!(serialized.contains("family:"), "{family}: {serialized}");
        let reparsed: onnx_genai_metadata::WorkflowOutput =
            serde_yaml::from_str(&serialized).expect("v1.5 family round-trips");
        assert!(reparsed.family_authored);
        assert_eq!(reparsed.family, output.family);
    }

    let unsupported_revision_version = with_version(
        &OUTPUT_WITHOUT_FAMILY.replace(
            "stage: pre_adapter",
            "family: { kind: revisions, version: \"2\" }\n        stage: pre_adapter",
        ),
        Some("v1.5"),
    );
    let metadata =
        parse_metadata(&unsupported_revision_version, Some("yaml")).expect("typed document parses");
    let errors = validate_metadata(&metadata).expect_err("unknown revision version is refused");
    assert!(
        errors
            .join("\n")
            .contains("outputs.answer.family.version is '2'"),
        "{errors:#?}"
    );
}

#[test]
fn publication_mode_has_an_exact_v1_7_boundary() {
    let revision_output = OUTPUT_WITHOUT_FAMILY.replace(
        "stage: pre_adapter",
        "family: { kind: revisions, version: \"1\" }\n        stage: pre_adapter",
    );
    let provisional = revision_output.replace(
        "manifest: {}",
        "manifest: {}\n    publication_mode: provisional_revisions",
    );

    let older = with_version(&provisional, Some("v1.6"));
    let typed_older: InferenceMetadata =
        serde_yaml::from_str(&older).expect("typed serde accepts before semantic validation");
    assert!(
        typed_older
            .pipeline
            .as_ref()
            .expect("pipeline")
            .workflow
            .publication_mode_authored
    );
    let errors = validate_metadata(&typed_older)
        .expect_err("direct typed validation must reject a v1.7 field in v1.6");
    let expected = "pipeline.workflow.publication_mode is not legal in authored schema version \
                    v1.6; `pipeline.workflow.publication_mode` begins and is required in schema \
                    version v1.7. Remove `pipeline.workflow.publication_mode` to keep a pre-v1.7 \
                    document, or upgrade `schema_version` to \"v1.7\" and author a valid mode \
                    (`commit_only` or `provisional_revisions`)";
    assert_eq!(
        errors
            .iter()
            .filter(|error| error.as_str() == expected)
            .count(),
        1,
        "typed validation must report the canonical diagnostic exactly once: {errors:#?}"
    );
    let error = parse_metadata(&older, Some("yaml"))
        .expect_err("v1.6 must reject the later publication mode");
    assert_eq!(
        error.to_string(),
        format!("Parse error: {expected}"),
        "the parser path must preserve the exact actionable migration"
    );

    let missing = with_version(&revision_output, Some("v1.7"));
    let typed_missing: InferenceMetadata =
        serde_yaml::from_str(&missing).expect("compatibility default remains deserializable");
    assert!(
        !typed_missing
            .pipeline
            .as_ref()
            .expect("pipeline")
            .workflow
            .publication_mode_authored
    );
    let errors = validate_metadata(&typed_missing)
        .expect_err("direct typed validation must require publication_mode in v1.7");
    assert!(
        errors
            .join("\n")
            .contains("pipeline.workflow.publication_mode is required"),
        "{errors:#?}"
    );
    let error =
        parse_metadata(&missing, Some("yaml")).expect_err("v1.7 must require an explicit mode");
    assert!(
        error.to_string().contains("publication_mode is required"),
        "{error}"
    );

    let metadata = parse_metadata(&with_version(&provisional, Some("v1.7")), Some("yaml"))
        .expect("v1.7 provisional workflow parses");
    let workflow = &metadata.pipeline.as_ref().expect("pipeline").workflow;
    assert_eq!(
        workflow.publication_mode,
        WorkflowPublicationMode::ProvisionalRevisions
    );
    assert!(workflow.publication_mode_authored);
    let serialized = serde_yaml::to_string(workflow).expect("authored mode serializes");
    assert!(
        serialized.contains("publication_mode: provisional_revisions"),
        "{serialized}"
    );
    let reparsed: onnx_genai_metadata::WorkflowSpec =
        serde_yaml::from_str(&serialized).expect("authored mode round-trips");
    assert_eq!(&reparsed, workflow);

    let commit_only = revision_output.replace(
        "manifest: {}",
        "manifest: {}\n    publication_mode: commit_only",
    );
    let commit_only = parse_metadata(&with_version(&commit_only, Some("v1.7")), Some("yaml"))
        .expect("an explicitly authored commit-only mode parses");
    let workflow = &commit_only.pipeline.as_ref().expect("pipeline").workflow;
    let serialized = serde_yaml::to_string(workflow).expect("authored default serializes");
    assert!(
        serialized.contains("publication_mode: commit_only"),
        "{serialized}"
    );
    let reparsed: onnx_genai_metadata::WorkflowSpec =
        serde_yaml::from_str(&serialized).expect("authored default round-trips");
    assert_eq!(&reparsed, workflow);
}

#[test]
fn v1_4_rejects_stream_and_typed_revision_only_emit_operations() {
    for authored in [
        "stream: named\n        mode: append",
        "mode: retract",
        "mode: finalize",
    ] {
        let document = with_version(
            &OUTPUT_WITHOUT_FAMILY.replace(
                "steps: []",
                &format!(
                    "steps:\n      - kind: emit\n        value: produced\n        output: answer\n        {authored}"
                ),
            ),
            Some("v1.4"),
        );
        let error = parse_metadata(&document, Some("yaml"))
            .expect_err("v1.5-only emit declarations must fail below the boundary");
        let reported = error.to_string();
        assert!(
            reported.contains("authored schema version v1.4")
                && reported.contains("minimum schema version v1.5")
                && reported.contains("pipeline.workflow.steps[0]"),
            "{authored}: {reported}"
        );
    }
}

#[test]
fn output_family_rejects_an_illegal_emit_at_its_authored_site() {
    let document = r#"
schema_version: "v1.5"
pipeline:
  workflow:
    manifest: {}
    outputs:
      answer:
        contract: { dtype: int64, shape: [sequence] }
        role: tensor
        family: { kind: materialized }
        stage: pre_adapter
    components: {}
    steps:
      - kind: emit
        value: produced
        output: answer
        mode: event
"#;
    let metadata = parse_metadata(document, Some("yaml")).expect("document parses");
    let errors = validate_metadata(&metadata).expect_err("event is not materialized");
    let reported = errors.join("\n");
    assert!(
        reported.contains("pipeline.workflow.steps[0] selects Event for output 'answer'"),
        "{reported}"
    );
}

#[test]
fn retired_streaming_emit_is_rejected_with_output_family_migration_guidance() {
    let document = r#"
pipeline:
  workflow:
    manifest:
      capabilities: [streaming_emit]
    components: {}
    steps: []
"#;
    let error = parse_metadata(document, Some("yaml"))
        .expect_err("retired streaming capability has no parallel authority");
    let reported = error.to_string();
    assert!(
        reported.contains("retired capability `streaming_emit`")
            && reported.contains("canonical `family`"),
        "{reported}"
    );
}

#[test]
fn a_different_major_version_is_a_different_contract() {
    let error = parse_metadata(&with_version(PLAIN, Some("2.0")), Some("yaml"))
        .expect_err("2.0 is a different contract");
    assert!(error.to_string().contains("major version"), "{error}");
}

#[test]
fn a_version_no_one_can_compare_says_how_to_write_one() {
    let error = parse_metadata(&with_version(PLAIN, Some("latest")), Some("yaml"))
        .expect_err("'latest' is not a version");
    let error = error.to_string();
    assert!(error.contains("'v<major>.<minor>'"), "{error}");
    assert!(
        error.contains(&SUPPORTED_SCHEMA_VERSION.to_string()),
        "{error}"
    );

    // Three components is not this grammar either, however plausible it looks.
    assert!(parse_metadata(&with_version(PLAIN, Some("v1.2.3")), Some("yaml")).is_err());
}

#[test]
fn the_gate_is_on_the_path_a_file_takes() {
    // The gate is worth nothing if a loader can go around it, so this exercises
    // the real file entry point rather than the string one.
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("inference_metadata.yaml");
    std::fs::write(&path, with_version(PLAIN, Some("1.28"))).expect("write the document");
    let error =
        onnx_genai_metadata::load_metadata(&path).expect_err("1.28 is newer than this build");
    assert!(error.to_string().contains("reads up to v1.27"), "{error}");

    std::fs::write(&path, with_version(PLAIN, Some("v1"))).expect("write the document");
    onnx_genai_metadata::load_metadata(&path).expect("an old spelling still loads from a file");
}

#[test]
fn the_gate_is_on_the_path_a_document_built_in_memory_takes() {
    // A lowering that builds its own document is exactly as capable of stamping
    // a version it does not mean as a file on disk is.
    let mut document = serde_json::json!({ "model": { "vocab_size": 32000 } });
    document["schema_version"] = serde_json::json!("1.28");
    let error = parse_metadata_json(&document).expect_err("1.28 is newer than this build");
    assert!(error.to_string().contains("reads up to v1.27"), "{error}");

    document["schema_version"] = serde_json::json!(SCHEMA_VERSION);
    parse_metadata_json(&document).expect("the canonical base version parses");
}

#[test]
fn a_document_that_uses_a_batching_field_declares_the_version_that_introduced_it() {
    for spelling in [None, Some("v1"), Some("1.0")] {
        let document = with_version(PADDED, spelling);
        let metadata = parse_metadata(&document, Some("yaml")).expect("the document parses");
        let errors = validate_metadata(&metadata).expect_err("the declared version is not true");
        let reported = errors.join("\n");
        assert!(
            reported.contains("declares padding on"),
            "{spelling:?}: {reported}"
        );
        assert!(
            reported.contains("which schema version v1.1 introduced"),
            "{spelling:?}: {reported}"
        );
    }
}

#[test]
fn declaring_the_version_the_fields_belong_to_is_all_it_takes() {
    // `v1.1` is the canonical spelling a new batching document emits, and `1.1`
    // is an accepted synonym on read for the same reason the four spellings of
    // the first version are.
    for spelling in ["v1.1", "1.1"] {
        let metadata = parse_metadata(&with_version(PADDED, Some(spelling)), Some("yaml"))
            .expect("the document parses");
        validate_metadata(&metadata)
            .unwrap_or_else(|errors| panic!("'{spelling}' is truthful: {errors:#?}"));
        assert_eq!(
            version::normalize(metadata.schema_version.as_deref()).expect("a version"),
            version::BATCHING_SCHEMA_VERSION
        );
    }
}

#[test]
fn a_document_that_uses_nothing_new_is_free_to_say_nothing() {
    // The compatibility promise runs the other way too: absence must stay valid,
    // or every existing package would have to be re-emitted to keep loading.
    let metadata = parse_metadata(PLAIN, Some("yaml")).expect("the document parses");
    assert!(metadata.schema_version.is_none());
    validate_metadata(&metadata).expect("an unversioned plain document is valid");
}

#[test]
fn tokenizer_special_tokens_require_the_version_that_introduced_them() {
    let document = r#"
schema_version: v1.1
package:
  tokenizer:
    special_tokens:
      eos_token_id: [2]
"#;
    let metadata = parse_metadata(document, Some("yaml")).expect("the document parses");
    let errors = validate_metadata(&metadata).expect_err("the declared version is not true");
    assert!(
        errors
            .iter()
            .any(|error| error.contains("schema version v1.2 introduced")),
        "{errors:?}"
    );

    let document = r#"
schema_version: v1.2
package:
  tokenizer:
    special_tokens:
      eos_token_id: [2]
"#;
    let metadata = parse_metadata(document, Some("yaml")).expect("the document parses");
    validate_metadata(&metadata).expect("v1.2 truthfully declares token facts");
}

#[test]
fn the_canonical_spelling_of_a_new_batching_document_carries_the_v() {
    // Two versions are in play and they are canonically spelled the same way.
    // `v1` is what a writer stamps on a document that uses nothing new; `v1.1`
    // is what a document using a batching field must say. Dropping the `v` from
    // the newer one would leave one schema with two house styles.
    assert_eq!(SCHEMA_VERSION, "v1");
    assert_eq!(version::BATCHING_SCHEMA_VERSION.to_string(), "v1.1");
    assert_eq!(SUPPORTED_SCHEMA_VERSION.to_string(), "v1.27");

    // And it is the spelling the document is *told* to write, not merely one the
    // reader tolerates.
    let errors = validate_metadata(&parse_metadata(PADDED, Some("yaml")).expect("parses"))
        .expect_err("an unversioned batching document is not truthful");
    let reported = errors.join("\n");
    assert!(
        reported.contains("declare schema_version 'v1.1'"),
        "{reported}"
    );
}

#[test]
fn a_synonym_is_read_but_is_not_the_canonical_spelling() {
    // `1.1` normalizes to the same version for the same reason the four
    // spellings of the first version do — a reader compares versions, not
    // strings — but a writer emitting a new batching document writes `v1.1`.
    assert_eq!(
        version::normalize(Some("1.1")).expect("a synonym is a version"),
        version::BATCHING_SCHEMA_VERSION
    );
    assert_ne!("1.1", version::BATCHING_SCHEMA_VERSION.to_string());
}

#[test]
fn reading_a_document_never_rewrites_the_version_it_declares() {
    // A version string is part of a package's semantic identity, so normalizing
    // for comparison must not become normalizing on disk. A reader that
    // helpfully rewrote `v1` to `1.0` would change what every existing package
    // hashes to in exchange for nothing a reader can observe — so the spelling
    // survives the load verbatim, and two spellings of one version stay two
    // distinct identities rather than being silently merged.
    let mut identities = std::collections::BTreeSet::new();
    for spelling in [None, Some("v1"), Some("1"), Some("1.0"), Some("v1.0")] {
        let document = with_version(PLAIN, spelling);
        let metadata = parse_metadata(&document, Some("yaml"))
            .unwrap_or_else(|error| panic!("{spelling:?} loads: {error}"));
        assert_eq!(metadata.schema_version.as_deref(), spelling, "{spelling:?}");
        identities.insert(
            onnx_genai_metadata::semantic_identity_of_str(&document)
                .unwrap_or_else(|error| panic!("{spelling:?} has an identity: {error}")),
        );
    }
    assert_eq!(
        identities.len(),
        5,
        "normalizing for comparison must not collapse the identities on disk"
    );
}

#[test]
fn multimodal_reranking_schema_floor_applies_to_yaml_json_and_typed_admission() {
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/onnx_genai_workflows/reranking_multimodal/inference_metadata.yaml"
    ));
    let older = source.replacen("schema_version: v1.12", "schema_version: v1.11", 1);
    let error = parse_metadata(&older, Some("yaml"))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("minimum schema version v1.12") && error.contains("reranking"),
        "{error}"
    );
    let tree: serde_yaml::Value = serde_yaml::from_str(&older).unwrap();
    let json = serde_json::to_value(tree).unwrap();
    let error = parse_metadata_json(&json).unwrap_err().to_string();
    assert!(error.contains("minimum schema version v1.12"), "{error}");
    let typed: onnx_genai_metadata::InferenceMetadata = serde_yaml::from_str(&older).unwrap();
    let errors = onnx_genai_metadata::validate_metadata(&typed)
        .unwrap_err()
        .join("; ");
    assert!(errors.contains("minimum schema version v1.12"), "{errors}");
}

#[test]
fn image_feature_port_roles_require_their_exact_core_floor_without_an_optional_flag() {
    let mut document: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/onnx_genai_workflows/mixed_media_decoder/inference_metadata.yaml"
    )))
    .unwrap();
    document["schema_version"] = serde_json::json!("v1.21");
    let metadata =
        parse_metadata_json(&document).expect("known role parses into the current typed reader");
    let errors =
        validate_metadata(&metadata).expect_err("image_features cannot retain an older header");
    let error = errors.join("\n");
    assert!(
        error.contains("image_features")
            && error.contains("v1.22")
            && error.contains("image_pixels"),
        "{error}"
    );
    document["schema_version"] = serde_json::json!("v1.22");
    validate_metadata(&parse_metadata_json(&document).unwrap())
        .expect("truthful visual role header admits the actual mixed profile");
    document["schema_version"] = serde_json::json!("v1.21");
    document["pipeline"]["workflow"]["components"]["decoder"]["ports"]["roles"]
        .as_object_mut()
        .unwrap()
        .remove("image_pixels");
    validate_metadata(&parse_metadata_json(&document).unwrap())
        .expect("absence of the new role does not force an old document to upgrade");
    document["schema_version"] = serde_json::json!("v1.28");
    document["future_nonexistent_field"] = serde_json::json!(true);
    assert!(
        matches!(
            parse_metadata_json(&document).unwrap_err(),
            MetadataError::UnsupportedSchema(_)
        ),
        "future version is rejected before a typed unknown-field error"
    );
}

#[test]
fn prepared_graph_declaration_requires_its_actual_schema_version() {
    let body = r#"
model: { vocab_size: 7 }
pipeline:
  workflow:
    manifest: {}
    publication_mode: commit_only
    inputs:
      x:
        contract: { dtype: int64, shape: [1, 1], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: application, name: x }
    outputs:
      tokens:
        contract: { dtype: int64, shape: [1, 1], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tokens
        family: { kind: materialized }
        stage: pre_adapter
    components:
      actual:
        implementation: { kind: graph }
        ports:
          inputs:
            x: { dtype: int64, shape: [1, 1], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            y: { dtype: int64, shape: [1, 1], batch_layout: { kind: request_aligned, axis: 0 } }
    steps:
      - { kind: invoke, component: actual, inputs: { x: x }, outputs: { y: result } }
      - { kind: emit, value: result, output: tokens, mode: replace }
"#;
    for hint in [Some("yaml"), None] {
        let error = parse_metadata(&format!("schema_version: 'v1.25'\n{body}"), hint)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("v1.26") && error.contains("implementation"),
            "{error}"
        );
        let metadata = parse_metadata(&format!("schema_version: 'v1.26'\n{body}"), hint).unwrap();
        assert!(matches!(
            metadata.pipeline.unwrap().workflow.components["actual"].implementation,
            onnx_genai_metadata::ComponentImplementation::Graph
        ));
    }
}

#[test]
fn no_filename_yaml_keeps_typed_field_cause_and_same_api_retries() {
    let bad = "model:\n  vocab_size: not-a-number\n";
    let explicit = parse_metadata(bad, Some("yaml")).unwrap_err().to_string();
    let automatic = parse_metadata(bad, None).unwrap_err().to_string();
    assert_eq!(automatic, explicit);
    assert!(automatic.contains("model.vocab_size"), "{automatic}");
    assert!(
        !automatic.contains("expected value at line 1 column 1"),
        "{automatic}"
    );
    let healthy = parse_metadata("model:\n  vocab_size: 7\n", None).unwrap();
    assert_eq!(healthy.model.unwrap().vocab_size, Some(7));
}
#[test]
fn no_filename_valid_json_keeps_json_typed_cause_and_same_api_retries() {
    let bad = r#"{"model":{"vocab_size":"not-a-number"}}"#;
    let explicit = parse_metadata(bad, Some("json")).unwrap_err().to_string();
    let automatic = parse_metadata(bad, None).unwrap_err().to_string();
    assert_eq!(automatic, explicit);
    assert!(automatic.contains("model.vocab_size"), "{automatic}");
    assert!(automatic.contains("line 1 column"), "{automatic}");
    let healthy = parse_metadata(r#"{"model":{"vocab_size":7}}"#, None).unwrap();
    assert_eq!(healthy.model.unwrap().vocab_size, Some(7));
}
#[test]
fn no_filename_invalid_syntax_preserves_both_parser_locations_then_retries() {
    let error = parse_metadata("{\n  \"model\": [\n", None)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("YAML:") && error.contains("JSON:"),
        "{error}"
    );
    assert!(
        error.contains("line") && error.contains("column"),
        "{error}"
    );
    assert!(parse_metadata("model: {vocab_size: 7}", None).is_ok());
}

fn parse_unhinted_feature_document(
    document: &serde_json::Value,
) -> Vec<Result<InferenceMetadata, MetadataError>> {
    let yaml = serde_yaml::to_string(document).unwrap();
    vec![
        parse_metadata(&yaml, Some("yaml")),
        parse_metadata(&yaml, None),
        parse_metadata(&document.to_string(), None),
        parse_metadata_json(document),
    ]
}
fn program_feature_document() -> serde_json::Value {
    serde_json::json!({"schema_version":"v1.25","model":{"vocab_size":7},"pipeline":{"workflow":{"manifest":{},"publication_mode":"commit_only","steps":[]}}})
}
#[test]
fn named_workflow_preparse_gates_nonempty_program_map_in_all_reader_modes() {
    let mut document = program_feature_document();
    document["pipeline"]["additional_workflows"] =
        serde_json::json!({"judge":{"manifest":{},"publication_mode":"commit_only","steps":[]}});
    for result in parse_unhinted_feature_document(&document) {
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains("pipeline.additional_workflows") && error.contains("v1.26"),
            "{error}"
        );
    }
    document["schema_version"] = serde_json::json!("v1.26");
    for result in parse_unhinted_feature_document(&document) {
        assert_eq!(
            result.unwrap().pipeline.unwrap().additional_workflows.len(),
            1
        );
    }
    // Parser gating also inspects Graph declarations inside named program
    // documents; full shared-registry admission remains the typed validator's job.
    document["pipeline"]["additional_workflows"]["judge"]["components"] =
        serde_json::json!({"actual":{"implementation":{"kind":"graph"}}});
    for result in parse_unhinted_feature_document(&document) {
        assert!(result.is_ok());
    }
    document["schema_version"] = serde_json::json!("v1.25");
    for result in parse_unhinted_feature_document(&document) {
        assert!(result.unwrap_err().to_string().contains("v1.26"));
    }
}
#[test]
fn named_workflow_selector_preparse_gates_nonnull_but_not_null_or_empty_map() {
    let mut document = program_feature_document();
    document["pipeline"]["additional_workflows"] = serde_json::json!({});
    document["profiles"] = serde_json::json!({"judge":{"kind":"decision","version":"1","decision":{"workflow":null,"max_options":2,"variants":"direct","choice_confidence":"uniform_margin","score_confidence":"mode_distance","score":"expected_level"}}});
    document["profiles"]["judge"]["decision"]["input_policy"] = serde_json::json!({
        "state":"any",
        "instructions":{"kind":"required","payload":"any"},
        "choice":{"kind":"dynamic","minimum":1,"order":"lexical","descriptions":"any","nonempty_keys":true},
        "score":{"minimum":2,"maximum":10,"descriptions":"any","legend":"structured"},
        "noul":{"order":"false_first","criteria":{"kind":"strict","descriptions":"any"}}
    });
    for result in parse_unhinted_feature_document(&document) {
        let metadata = result.unwrap();
        assert!(metadata.pipeline.unwrap().additional_workflows.is_empty());
        assert!(
            metadata.profiles["judge"]
                .decision
                .as_ref()
                .unwrap()
                .workflow
                .is_none()
        );
    }
    document["profiles"]["judge"]["decision"]["workflow"] = serde_json::json!("judge");
    for result in parse_unhinted_feature_document(&document) {
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains("profiles.judge.decision.workflow") && error.contains("v1.26"),
            "{error}"
        );
    }
    document["schema_version"] = serde_json::json!("v1.26");
    for result in parse_unhinted_feature_document(&document) {
        assert_eq!(
            result.unwrap().profiles["judge"]
                .decision
                .as_ref()
                .unwrap()
                .workflow
                .as_deref(),
            Some("judge")
        );
    }
}
#[test]
fn prepared_graph_preparse_json_tree_gate_matches_yaml_and_none() {
    let mut document = program_feature_document();
    document["pipeline"]["workflow"]["components"] =
        serde_json::json!({"actual":{"implementation":{"kind":"graph"}}});
    for result in parse_unhinted_feature_document(&document) {
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains("pipeline.workflow.components.actual.implementation")
                && error.contains("v1.26"),
            "{error}"
        );
    }
    document["schema_version"] = serde_json::json!("v1.26");
    for result in parse_unhinted_feature_document(&document) {
        assert!(result.is_ok());
    }
}

#[test]
fn null_named_program_map_keeps_its_typed_error_without_a_false_feature_gate() {
    let mut document = program_feature_document();
    document["pipeline"]["additional_workflows"] = serde_json::Value::Null;
    for result in parse_unhinted_feature_document(&document) {
        let error = result.unwrap_err().to_string();
        assert!(error.contains("additional_workflows"), "{error}");
        assert!(
            !error.contains("requires minimum schema version"),
            "{error}"
        );
    }
}

#[test]
fn world_model_roles_and_video_value_range_require_v1_27_and_validate() {
    let body = r#"
pipeline:
  workflow:
    manifest: {}
    publication_mode: commit_only
    inputs:
      num_frames:
        contract: { dtype: int64, shape: [1] }
        role: { kind: runtime, version: "1.0", role: num_frames }
        source: { kind: request }
        required: false
        default: 17
      fps:
        contract: { dtype: float32, shape: [1] }
        role: { kind: runtime, version: "1.0", role: fps }
        source: { kind: request }
        required: false
        default: 24.0
      enable_audio:
        contract: { dtype: bool, shape: [1] }
        role: { kind: runtime, version: "1.0", role: enable_audio }
        source: { kind: request }
        required: false
        default: false
      action_in:
        contract: { dtype: float32, shape: [1, steps, 64], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: action_input }
        source: { kind: request }
        required: false
        present_as: has_action
      action_domain:
        contract: { dtype: int64, shape: [1] }
        role: { kind: runtime, version: "1.0", role: action_domain_id }
        source: { kind: request }
        required: false
        default: 0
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
        family: { kind: materialized }
        value_range: negative_one_to_one
        stage: pre_adapter
      audio:
        contract: { dtype: float32, shape: [1, 2, samples], batch_layout: { kind: request_aligned, axis: 0 } }
        role: audio
        family: { kind: materialized }
        stage: pre_adapter
        media:
          container: raw
          encoding: pcm_f32_le
          sample_rate_hz: 48000
          channels: 2
      actions:
        contract: { dtype: float32, shape: [1, steps, 64], batch_layout: { kind: request_aligned, axis: 0 } }
        role: action
        family: { kind: materialized }
        stage: pre_adapter
    components:
      world_gen:
        implementation: { kind: onnx, artifact: world.onnx }
        ports:
          inputs:
            num_frames: { dtype: int64, shape: [1] }
            fps: { dtype: float32, shape: [1] }
            enable_audio: { dtype: bool, shape: [1] }
            action_domain: { dtype: int64, shape: [1] }
          outputs:
            video: { dtype: float32, shape: [1, 3, frames, height, width], batch_layout: { kind: request_aligned, axis: 0 } }
            audio: { dtype: float32, shape: [1, 2, samples], batch_layout: { kind: request_aligned, axis: 0 } }
            actions: { dtype: float32, shape: [1, steps, 64], batch_layout: { kind: request_aligned, axis: 0 } }
    steps:
      - kind: invoke
        component: world_gen
        inputs: { num_frames: num_frames, fps: fps, enable_audio: enable_audio, action_domain: action_domain }
        outputs: { video: v_out, audio: a_out, actions: act_out }
      - kind: emit
        value: v_out
        output: video
        mode: replace
      - kind: emit
        value: a_out
        output: audio
        mode: replace
      - kind: emit
        value: act_out
        output: actions
        mode: replace
"#;

    let old = parse_metadata(&format!("schema_version: \"v1.26\"\n{body}"), Some("yaml"))
        .expect("typed parse succeeds before semantic version gating");
    let errors = validate_metadata(&old).expect_err("v1.26 must reject v1.27 world-model roles");
    let joined = errors.join("\n");
    assert!(joined.contains("v1.27"), "{joined}");

    let current = parse_metadata(&format!("schema_version: \"v1.27\"\n{body}"), Some("yaml"))
        .expect("v1.27 world-model metadata parses");
    validate_metadata(&current).expect("v1.27 world-model metadata validates cleanly");

    let missing_range = body.replace("        value_range: negative_one_to_one\n", "");
    let missing_range = parse_metadata(
        &format!("schema_version: \"v1.27\"\n{missing_range}"),
        Some("yaml"),
    )
    .expect("parses");
    let errors = validate_metadata(&missing_range)
        .expect_err("video output without value_range must be rejected");
    assert!(
        errors
            .join("\n")
            .contains("workflow video output 'video' must declare value_range"),
        "{errors:?}"
    );
}

