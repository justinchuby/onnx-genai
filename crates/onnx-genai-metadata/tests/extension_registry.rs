use onnx_genai_metadata::{
    extensions::{
        ATEM_XML_V1, BUILTIN_EXTENSIONS, CORE_CONFORMANCE, DFLASH_FLAT_BLOCK_V1,
        ExtensionAdmissionError, ExtensionConsumerSupport, ExtensionSurface, FallbackClass,
        KV_CHECKPOINT_V1, SPECULATIVE_V1, SupportStatus, TAGGED_JSON_V1, TOKEN_CONTEXT_V1,
        admit_exact, extension_registry_markdown_bytes, find,
    },
    inference_metadata_schema_json, parse_metadata,
    version::SUPPORTED_SCHEMA_VERSION,
};

#[test]
fn committed_extension_registry_is_generated_from_the_machine_source() {
    let generated = extension_registry_markdown_bytes();
    assert!(std::str::from_utf8(&generated).is_ok());
    assert!(
        !generated.contains(&b'\r'),
        "generated registry must use LF even on Windows"
    );
    assert!(
        generated.ends_with(b"\n") && !generated.ends_with(b"\n\n"),
        "generated registry must have exactly one final LF"
    );
    assert_eq!(
        include_bytes!("../../../docs/genai/METADATA_EXTENSION_REGISTRY.md"),
        generated.as_slice(),
        "regenerate with `cargo run -p onnx-genai-metadata --bin gen_extension_registry`"
    );
    let check = std::process::Command::new(env!("CARGO_BIN_EXE_gen_extension_registry"))
        .arg("--check")
        .output()
        .expect("run extension-registry exact-byte check");
    assert!(
        check.status.success(),
        "extension-registry exact-byte check failed: {}",
        String::from_utf8_lossy(&check.stderr)
    );
}

#[test]
fn registry_lists_exact_current_optional_semantic_extensions() {
    for id in [
        TAGGED_JSON_V1,
        ATEM_XML_V1,
        TOKEN_CONTEXT_V1,
        SPECULATIVE_V1,
        DFLASH_FLAT_BLOCK_V1,
    ] {
        assert_eq!(
            find(id.identity, id.version).map(|descriptor| descriptor.id),
            Some(id),
            "{}@{} must have one registry row",
            id.identity,
            id.version
        );
    }
    assert_eq!(
        BUILTIN_EXTENSIONS
            .iter()
            .filter(|descriptor| descriptor.id == DFLASH_FLAT_BLOCK_V1)
            .count(),
        1,
        "an identity/version pair must be unambiguous"
    );
    assert!(
        BUILTIN_EXTENSIONS
            .iter()
            .all(|descriptor| descriptor.fallback == FallbackClass::SemanticRequired),
        "runtime optimizations are not package extension requirements"
    );
    let unique = BUILTIN_EXTENSIONS
        .iter()
        .map(|descriptor| (descriptor.id.identity, descriptor.id.version))
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        unique.len(),
        BUILTIN_EXTENSIONS.len(),
        "every extension identity/version pair must have exactly one authoritative row"
    );
    assert!(BUILTIN_EXTENSIONS.iter().any(|descriptor| {
        descriptor.id.identity == "onnx-genai.dflash-flat-block"
            && descriptor.status == SupportStatus::KnownButUnavailable
    }));
    for id in [
        TAGGED_JSON_V1,
        TOKEN_CONTEXT_V1,
        SPECULATIVE_V1,
        DFLASH_FLAT_BLOCK_V1,
    ] {
        assert_eq!(
            find(id.identity, id.version)
                .expect("registered extension")
                .schema_floor,
            SUPPORTED_SCHEMA_VERSION
        );
    }
}

#[test]
fn core_conformance_covers_unified_v1_schema() {
    assert_eq!(CORE_CONFORMANCE.len(), 1);
    assert_eq!(CORE_CONFORMANCE[0].0, SUPPORTED_SCHEMA_VERSION);
    assert!(!CORE_CONFORMANCE[0].1.trim().is_empty());
}

#[test]
fn explicit_infill_fixture_validates() {
    let metadata = parse_metadata(
        include_str!("fixtures/infill_context_v1_18.json"),
        Some("json"),
    )
    .unwrap();
    onnx_genai_metadata::validate_metadata(&metadata).unwrap();
    let infill = metadata.package.unwrap().infill.unwrap();
    assert_eq!(infill.order, onnx_genai_metadata::InfillOrder::Spm);
    assert_eq!(infill.additional_stop_tokens, vec!["<END>"]);
}

#[test]
fn publication_mode_is_not_an_optional_extension() {
    assert!(
        BUILTIN_EXTENSIONS
            .iter()
            .all(|descriptor| descriptor.declaration != "pipeline.workflow.publication_mode"),
        "publication_mode is core schema conformance, not an optional semantic extension"
    );
}

#[test]
fn exact_pair_admission_separates_registry_knowledge_from_consumer_support() {
    let admitted = admit_exact(
        ExtensionSurface::ToolProtocol,
        TAGGED_JSON_V1.identity,
        TAGGED_JSON_V1.version,
        "package.tool_protocol",
        ExtensionConsumerSupport::Supported {
            scope: "tagged-json v1 envelopes",
        },
        "select a supported tool protocol",
    )
    .expect("an exact implemented pair with a matching reader is admitted");
    assert_eq!(admitted.descriptor.id, TAGGED_JSON_V1);

    let error = admit_exact(
        ExtensionSurface::ToolProtocol,
        TAGGED_JSON_V1.identity,
        TAGGED_JSON_V1.version,
        "package.tool_protocol",
        ExtensionConsumerSupport::Unsupported {
            scope: "CPU profile",
            reason: "the requested backend/profile is outside this reader's support scope",
            guidance: "select the supported backend/profile",
        },
        "select a supported tool protocol",
    )
    .expect_err("registry-known must not imply runtime-supported");
    assert!(matches!(
        *error,
        ExtensionAdmissionError::ConsumerUnavailable { .. }
    ));
    let message = error.to_string();
    assert!(
        message.contains("tagged-json@v1")
            && message.contains("CPU profile")
            && message.contains("backend/profile"),
        "{message}"
    );
}

#[test]
fn checkpoint_exact_pairs_fail_closed_with_registry_guidance() {
    let support = ExtensionConsumerSupport::Unsupported {
        scope: "portable state checkpoint adapters on every backend/profile",
        reason: "no portable checkpoint adapter is installed",
        guidance: "omit checkpoint to keep state private",
    };
    let known = admit_exact(
        ExtensionSurface::StateCheckpoint,
        KV_CHECKPOINT_V1.identity,
        KV_CHECKPOINT_V1.version,
        "pipeline.workflow.serving.state_service.groups.decoder_cache.checkpoint",
        support,
        "use a registered implemented checkpoint pair or omit checkpoint",
    )
    .expect_err("known unavailable checkpoint must fail closed");
    assert!(matches!(
        *known,
        ExtensionAdmissionError::RegistryUnavailable { .. }
    ));

    let version = admit_exact(
        ExtensionSurface::StateCheckpoint,
        KV_CHECKPOINT_V1.identity,
        "2",
        "pipeline.workflow.serving.state_service.groups.decoder_cache.checkpoint",
        support,
        "use a registered implemented checkpoint pair or omit checkpoint",
    )
    .expect_err("unknown checkpoint version must fail closed");
    assert!(matches!(
        *version,
        ExtensionAdmissionError::UnknownVersion { .. }
    ));

    let identity = admit_exact(
        ExtensionSurface::StateCheckpoint,
        "onnx-genai.tensor-checkpoint",
        "1",
        "pipeline.workflow.serving.state_service.groups.decoder_cache.checkpoint",
        support,
        "use a registered implemented checkpoint pair or omit checkpoint",
    )
    .expect_err("invented checkpoint identity must fail closed");
    assert!(matches!(
        *identity,
        ExtensionAdmissionError::UnknownIdentity { .. }
    ));
    let message = identity.to_string();
    assert!(
        message.contains("onnx-genai.tensor-checkpoint@1")
            && message.contains("onnx-genai.kv-checkpoint@1")
            && message.contains("decoder_cache"),
        "{message}"
    );
}

#[test]
fn schema_no_longer_exposes_negotiable_core_capability_lists() {
    let schema = inference_metadata_schema_json().expect("schema serializes");
    assert!(
        !schema.contains("\"required_capabilities\""),
        "core conformance must be selected by schema_version, not a top-level list"
    );
    let manifest = &serde_json::to_string(
        &serde_json::from_str::<serde_json::Value>(&schema).expect("schema is JSON")["$defs"]
            ["WorkflowManifest"],
    )
    .expect("manifest serializes");
    assert!(
        !manifest.contains("\"capabilities\""),
        "workflow structure must not redundantly advertise core semantics"
    );
}

#[test]
fn retired_capability_lists_have_actionable_typed_extension_migration() {
    let error = parse_metadata(
        "schema_version: v1\nrequired_capabilities: [workflow_ssa]\n",
        None,
    )
    .expect_err("the core capability list is retired")
    .to_string();
    assert!(
        error.contains("required_capabilities")
            && error.contains("schema_version")
            && error.contains("typed identity/version"),
        "{error}"
    );

    let error = parse_metadata(
        "schema_version: v1\npipeline:\n  workflow:\n    manifest:\n      capabilities: [typed_emit]\n",
        None,
    )
    .expect_err("workflow core capability list is retired")
    .to_string();
    assert!(
        error.contains("manifest.capabilities") && error.contains("typed workflow"),
        "{error}"
    );
}

#[test]
fn adapter_fixtures_validate_against_unified_v1_core() {
    assert_eq!(
        find("onnx-genai.adapters.gguf", "1").unwrap().schema_floor,
        SUPPORTED_SCHEMA_VERSION
    );
    assert!(find("onnx-genai.adapters.gguf", "2").is_none());
    for raw in [
        include_str!("fixtures/gguf_adapter_v1_19.json"),
        include_str!("fixtures/gguf_factor_storage_v1_20.json"),
        include_str!("fixtures/signed_adapter_alpha_v1_21.json"),
        include_str!("fixtures/automatic_adapter_targets_v1_22.json"),
    ] {
        let metadata = parse_metadata(raw, Some("json")).unwrap();
        onnx_genai_metadata::validate_metadata(&metadata).unwrap();
    }
}
