//! Forward-evolution contract tests for `onnx-genai-metadata`.
//!
//! Proves that:
//! - Unknown `requirement: ignorable` reverse-DNS extensions (package-level and
//!   component-level) and future `ignorable` task profiles with arbitrary domain
//!   `config` payloads parse, validate, serialize self-contained, and leave
//!   `semantic_identity` unchanged.
//! - Unknown `requirement: required` extensions and profiles fail closed with
//!   actionable diagnostics naming the exact `id@version`, and succeed when
//!   explicitly admitted via `validate_metadata_with_extensions`.
//! - Typed `StateGroupProperties::Extension` and
//!   `SpeculativeProposalExecution::Extension` enforce reverse-DNS identifiers
//!   and fail closed unless admitted.
//! - Future core `schema_version` (`v1.1`, `v2.0`) fails before `serde` with a
//!   typed `UnsupportedSchemaVersion` refusal rather than a misleading unknown
//!   field error.

use std::collections::BTreeMap;

use onnx_genai_metadata::{
    ExtensionRequirement, MetadataBuilder, MetadataError, MetadataExtension, TensorContract,
    WorkflowBuilder, WorkflowOutputRole, dim_fixed, dim_sym, is_valid_extension_id, parse_metadata,
    semantic_identity_of_str, validate_metadata, validate_metadata_with_extensions,
};

const BASE_ENCODER: &str = r#"
schema_version: v1
pipeline:
  workflow:
    inputs:
      input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
    outputs:
      embeddings:
        contract: { dtype: float32, shape: [batch, sequence, 64], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tensor
        stage: pre_adapter
    components:
      encoder:
        implementation: { kind: onnx, artifact: encoder.onnx }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            embeddings: { dtype: float32, shape: [batch, sequence, 64], batch_layout: { kind: request_aligned, axis: 0 } }
    steps:
      - kind: invoke
        component: encoder
        inputs: { input_ids: input_ids }
        outputs: { embeddings: out.embeddings }
      - kind: emit
        value: out.embeddings
        output: embeddings
        mode: replace
"#;

#[test]
fn reverse_dns_extension_id_validation_rules() {
    for valid in [
        "org.onnx.genai.audio-codec",
        "com.apple.coreml_hint",
        "io.github.org1.ext_v2",
        "a.b",
    ] {
        assert!(is_valid_extension_id(valid), "expected valid: {valid}");
    }
    for invalid in [
        "",
        "single",
        "Org.Onnx.Feature",
        ".leading.dot",
        "trailing.dot.",
        "double..dot",
        "1digit.first",
        "org.onnx.has space",
    ] {
        assert!(
            !is_valid_extension_id(invalid),
            "expected invalid: {invalid}"
        );
    }
}

#[test]
fn ignorable_package_extension_parses_validates_and_preserves_semantic_identity() {
    let with_ignorable = format!(
        r#"{BASE_ENCODER}
extensions:
  com.vendor.ane-palettization:
    version: "1.0"
    requirement: ignorable
    config:
      bits: 4
      lut_mode: per_channel
"#
    );

    let parsed = parse_metadata(&with_ignorable, Some("yaml")).expect("parses");
    validate_metadata(&parsed).expect("ignorable extension must pass strict validation");
    assert_eq!(
        semantic_identity_of_str(BASE_ENCODER).unwrap(),
        semantic_identity_of_str(&with_ignorable).unwrap(),
        "ignorable package extension must not alter semantic_identity"
    );
}

#[test]
fn required_package_extension_fails_closed_unless_explicitly_admitted() {
    let with_required = format!(
        r#"{BASE_ENCODER}
extensions:
  org.onnx.genai.custom-codec:
    version: "2.0"
    requirement: required
    config:
      codebooks: 8
"#
    );

    let parsed = parse_metadata(&with_required, Some("yaml")).expect("parses");
    let errors =
        validate_metadata(&parsed).expect_err("unimplemented required extension must fail closed");
    assert!(
        errors.iter().any(|e| {
            e.contains("extensions.org.onnx.genai.custom-codec")
                && e.contains("org.onnx.genai.custom-codec@2.0")
        }),
        "{errors:?}"
    );

    // Admitting the exact (id, version) succeeds; wrong version still fails closed.
    validate_metadata_with_extensions(&parsed, &[("org.onnx.genai.custom-codec", "2.0")])
        .expect("exact extension pair must be admitted");
    assert!(
        validate_metadata_with_extensions(&parsed, &[("org.onnx.genai.custom-codec", "1.0")])
            .is_err(),
        "mismatched version must still fail closed"
    );

    assert_ne!(
        semantic_identity_of_str(BASE_ENCODER).unwrap(),
        semantic_identity_of_str(&with_required).unwrap(),
        "required package extension must affect semantic_identity"
    );
}

#[test]
fn component_level_extensions_honor_required_vs_ignorable_and_identity() {
    let with_ignorable_comp_ext = BASE_ENCODER.replace(
        "implementation: { kind: onnx, artifact: encoder.onnx }",
        r#"implementation: { kind: onnx, artifact: encoder.onnx }
        extensions:
          com.qualcomm.qnn.htp-hint:
            version: "1"
            requirement: ignorable
            config:
              precision: w8a16"#,
    );

    let parsed = parse_metadata(&with_ignorable_comp_ext, Some("yaml")).expect("parses");
    validate_metadata(&parsed).expect("ignorable component extension passes");
    assert_eq!(
        semantic_identity_of_str(BASE_ENCODER).unwrap(),
        semantic_identity_of_str(&with_ignorable_comp_ext).unwrap(),
        "ignorable component extension must not alter semantic_identity"
    );

    let with_required_comp_ext =
        with_ignorable_comp_ext.replace("requirement: ignorable", "requirement: required");
    let parsed_req = parse_metadata(&with_required_comp_ext, Some("yaml")).expect("parses");
    let errors = validate_metadata(&parsed_req)
        .expect_err("required component extension must fail closed unless admitted");
    assert!(
        errors.iter().any(|e| {
            e.contains("pipeline.workflow.components.encoder.extensions.com.qualcomm.qnn.htp-hint")
                && e.contains("com.qualcomm.qnn.htp-hint@1")
        }),
        "{errors:?}"
    );
    validate_metadata_with_extensions(&parsed_req, &[("com.qualcomm.qnn.htp-hint", "1")])
        .expect("admitted required component extension validates");
    assert_ne!(
        semantic_identity_of_str(BASE_ENCODER).unwrap(),
        semantic_identity_of_str(&with_required_comp_ext).unwrap(),
        "required component extension must affect semantic_identity"
    );
}

#[test]
fn future_ignorable_task_profile_carries_arbitrary_config_without_breaking_older_readers() {
    let with_future_profile = format!(
        r#"{BASE_ENCODER}
profiles:
  spatial_world:
    kind: world_rollout
    version: "1.0"
    requirement: ignorable
    config:
      horizon_frames: 64
      camera_rig: {{ stereo: true, fov_deg: 90 }}
"#
    );

    let parsed = parse_metadata(&with_future_profile, Some("yaml")).expect("parses");
    validate_metadata(&parsed).expect("future ignorable profile with config must validate");
    assert_eq!(
        semantic_identity_of_str(BASE_ENCODER).unwrap(),
        semantic_identity_of_str(&with_future_profile).unwrap(),
        "ignorable future profile must not alter semantic_identity"
    );

    let required_future =
        with_future_profile.replace("requirement: ignorable", "requirement: required");
    let parsed_req = parse_metadata(&required_future, Some("yaml")).expect("parses");
    let err =
        validate_metadata(&parsed_req).expect_err("unknown required profile must fail closed");
    assert!(
        err.iter().any(|e| e.contains("profiles.spatial_world")),
        "{err:?}"
    );

    // Built-in known profiles at supported versions still reject unexpected config keys.
    let bad_builtin = format!(
        r#"{BASE_ENCODER}
profiles:
  embed:
    kind: embedding
    version: "1"
    requirement: required
    outputs: {{ embedding: embeddings }}
    config:
      typo_key: true
"#
    );
    let parsed_bad = parse_metadata(&bad_builtin, Some("yaml")).expect("parses");
    let err = validate_metadata(&parsed_bad)
        .expect_err("unexpected config on built-in supported profile must fail closed");
    assert!(
        err.iter().any(|e| e.contains("profiles.embed.config")),
        "{err:?}"
    );
}

#[test]
fn state_group_and_speculative_extension_variants_fail_closed_unless_admitted() {
    let yaml = r#"
schema_version: v1
pipeline:
  workflow:
    inputs:
      request.input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
      package.active:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: true
      package.done:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: false
      package.accepted_len:
        contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0
    outputs:
      tokens:
        contract: { dtype: int64, shape: [batch, accepted], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tokens
        stage: pre_adapter
    components:
      proposer:
        implementation: { kind: onnx, artifact: proposer.onnx }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            draft_tokens: { dtype: int64, shape: [batch, proposal], batch_layout: { kind: request_aligned, axis: 0 } }
          roles: { input_ids: token_ids }
      verifier:
        implementation: { kind: onnx, artifact: verifier.onnx }
        ports:
          inputs:
            prompt_tokens: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
            draft_tokens: { dtype: int64, shape: [batch, proposal], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            accepted_tokens: { dtype: int64, shape: [batch, accepted], batch_layout: { kind: request_aligned, axis: 0 } }
    state:
      active:       { contract: { dtype: bool,  shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.active,       recurrence: { kind: invariant } }
      done:         { contract: { dtype: bool,  shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.done,         recurrence: { kind: invariant } }
      accepted_len: { contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.accepted_len, recurrence: { kind: invariant } }
    serving:
      active: package.active
      done: package.done
      accepted_len: package.accepted_len
      state_service:
        groups:
          ring_kv:
            kind: full_attention
            properties:
              kind: extension
              identity: org.onnx.genai.ring-kv
              version: "1"
              config: { ring_chunks: 4 }
            sequence_axis: 2
            layout: bnsh
            ports: {}
    steps:
      - kind: invoke
        component: proposer
        inputs: { input_ids: request.input_ids }
        outputs: { draft_tokens: draft.tokens }
      - kind: invoke
        component: verifier
        inputs: { prompt_tokens: request.input_ids, draft_tokens: draft.tokens }
        outputs: { accepted_tokens: verified.tokens }
      - kind: emit
        value: verified.tokens
        output: tokens
        mode: replace
speculative:
  identity: onnx-genai.speculative
  version: "1"
  proposer: proposer
  target: verifier
  proposal_execution:
    kind: extension
    identity: org.onnx.genai.medusa-heads
    version: "1"
    config: { num_heads: 5 }
  vocabulary: { kind: identical }
  max_proposal_width: 5
  distribution_preserving: false
  verification:
    target_output: { component: verifier, output: accepted_tokens }
    accepted_path: { kind: component, value: { component: verifier, output: accepted_tokens } }
"#;

    let parsed = parse_metadata(yaml, Some("yaml")).expect("extension variants parse");
    let errors = validate_metadata(&parsed).expect_err("unadmitted extensions must fail closed");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("org.onnx.genai.ring-kv@1")),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("org.onnx.genai.medusa-heads@1")),
        "{errors:?}"
    );

    validate_metadata_with_extensions(
        &parsed,
        &[
            ("org.onnx.genai.ring-kv", "1"),
            ("org.onnx.genai.medusa-heads", "1"),
        ],
    )
    .expect("admitted state-group and speculative extensions validate");
}

#[test]
fn future_schema_versions_fail_before_serde_with_typed_refusal() {
    for future in ["v1.1", "v2", "v2.0"] {
        let doc = format!("schema_version: \"{future}\"\nfuture_core_section: {{ x: 1 }}\n");
        let err = parse_metadata(&doc, Some("yaml")).expect_err("future schema must fail");
        assert!(
            matches!(err, MetadataError::UnsupportedSchema(_)),
            "expected typed UnsupportedSchema refusal for {future}, got {err:?}"
        );
    }
}

#[test]
fn builder_serializes_extensions_self_contained_with_explicit_requirement() {
    let prompt =
        TensorContract::new("int64", [dim_sym("batch"), dim_sym("seq")]).request_aligned(0);
    let emb = TensorContract::new("float32", [dim_sym("batch"), dim_sym("seq"), dim_fixed(64)])
        .request_aligned(0);

    let wf = WorkflowBuilder::new()
        .runtime_input(
            "input_ids",
            onnx_genai_metadata::RuntimeInputRole::PromptTokens,
            prompt.clone(),
        )
        .output("embeddings", WorkflowOutputRole::Tensor, emb.clone())
        .onnx_component(
            "encoder",
            "encoder.onnx",
            onnx_genai_metadata::ComponentPorts {
                inputs: BTreeMap::from([("input_ids".into(), prompt)]),
                outputs: BTreeMap::from([("embeddings".into(), emb)]),
                roles: BTreeMap::new(),
            },
        )
        .component_extension(
            "encoder",
            "com.apple.ane-hint",
            MetadataExtension {
                version: "1".into(),
                requirement: ExtensionRequirement::Ignorable,
                config: BTreeMap::from([("compute_units".into(), serde_json::json!("cpu_and_ne"))]),
            },
        )
        .invoke(
            "encoder",
            BTreeMap::from([("input_ids".into(), "input_ids".into())]),
            BTreeMap::from([("embeddings".into(), "out.embeddings".into())]),
        )
        .emit(
            "embeddings",
            "out.embeddings",
            onnx_genai_metadata::WorkflowEmitMode::Replace,
        )
        .build()
        .expect("workflow builds");

    let yaml = MetadataBuilder::new()
        .ignorable_extension(
            "org.onnx.genai.package-notes",
            "1",
            BTreeMap::from([("exported_by".into(), serde_json::json!("onnxscript"))]),
        )
        .workflow(wf)
        .to_yaml()
        .expect("serializes cleanly");

    assert!(yaml.contains("requirement: ignorable"), "{yaml}");
    assert!(yaml.contains("com.apple.ane-hint"), "{yaml}");
    assert!(yaml.contains("org.onnx.genai.package-notes"), "{yaml}");

    let reparsed = parse_metadata(&yaml, Some("yaml")).expect("reparses");
    validate_metadata(&reparsed).expect("validates");
}

#[test]
fn duplicate_extension_keys_are_rejected_at_parse_time() {
    let dup = format!(
        r#"{BASE_ENCODER}
extensions:
  org.onnx.genai.must-run:
    version: "1"
    requirement: required
  org.onnx.genai.must-run:
    version: "1"
    requirement: ignorable
"#
    );
    let err = parse_metadata(&dup, Some("yaml"))
        .expect_err("duplicate extension key must fail closed instead of downgrading");
    assert!(err.to_string().contains("duplicate extension"), "{err}");
}

#[test]
fn opaque_extension_and_profile_configs_bypass_core_parser_shape_and_capability_checks() {
    let doc = format!(
        r#"{BASE_ENCODER}
extensions:
  com.vendor.opaque:
    version: "1"
    requirement: ignorable
    config:
      dtype: fp8
      capabilities: [streaming_emit]
profiles:
  future_gen:
    kind: generation
    version: "99"
    requirement: ignorable
    config:
      dtype: fp4
      capabilities: [streaming_emit]
"#
    );
    let parsed = parse_metadata(&doc, Some("yaml")).expect("opaque configs must parse cleanly");
    validate_metadata(&parsed).expect("ignorable opaque configs and future generation v99 pass");
}

#[test]
fn required_extension_opaque_config_preserves_empty_arrays_and_nulls_in_semantic_identity() {
    let omitted = format!(
        r#"{BASE_ENCODER}
extensions:
  org.onnx.genai.opt:
    version: "1"
    requirement: required
"#
    );
    let empty_layers = format!(
        r#"{BASE_ENCODER}
extensions:
  org.onnx.genai.opt:
    version: "1"
    requirement: required
    config:
      layers: []
"#
    );
    let null_layers = format!(
        r#"{BASE_ENCODER}
extensions:
  org.onnx.genai.opt:
    version: "1"
    requirement: required
    config:
      layers: null
"#
    );
    let id_omitted = semantic_identity_of_str(&omitted).unwrap();
    let id_empty = semantic_identity_of_str(&empty_layers).unwrap();
    let id_null = semantic_identity_of_str(&null_layers).unwrap();
    assert_ne!(
        id_omitted, id_empty,
        "empty array in required config must affect identity"
    );
    assert_ne!(
        id_omitted, id_null,
        "explicit null in required config must affect identity"
    );
    assert_ne!(
        id_empty, id_null,
        "empty array vs null in required config must differ"
    );
}

#[test]
fn standalone_validate_pipeline_spec_enforces_component_extension_admission() {
    let with_req_comp = BASE_ENCODER.replace(
        "implementation: { kind: onnx, artifact: encoder.onnx }",
        r#"implementation: { kind: onnx, artifact: encoder.onnx }
        extensions:
          com.vendor.mandatory:
            version: "1"
            requirement: required"#,
    );
    let parsed = parse_metadata(&with_req_comp, Some("yaml")).expect("parses");
    let pipeline = parsed.pipeline.as_ref().expect("pipeline");
    let err = onnx_genai_metadata::validate_pipeline_spec(pipeline).expect_err(
        "standalone validate_pipeline_spec must reject unadmitted required component extension",
    );
    assert!(
        err.errors
            .iter()
            .any(|e| e.contains("com.vendor.mandatory@1")),
        "{:?}",
        err.errors
    );
}

#[test]
fn builder_rejects_component_extension_on_unknown_component() {
    let err = WorkflowBuilder::new()
        .component_extension(
            "nonexistent",
            "com.vendor.hint",
            MetadataExtension {
                version: "1".into(),
                requirement: ExtensionRequirement::Required,
                config: BTreeMap::new(),
            },
        )
        .build()
        .expect_err("unknown component target must fail closed on build");
    assert!(err.to_string().contains("nonexistent"), "{err}");
}
