//! Authoring a discovery request is not claiming an executable catalogue.
use onnx_genai_metadata::{
    AdapterSelectionContract, AdapterTargetRequest, parse_metadata_json, validate_metadata,
};
use serde_json::{Value, json};
fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "fixtures/automatic_adapter_targets_v1_22.json"
    ))
    .unwrap()
}

#[test]
fn runtime_target_intent_has_no_fabricated_manifest_or_workflow_selection_ports() {
    let metadata = parse_metadata_json(&fixture()).unwrap();
    validate_metadata(&metadata).unwrap();
    let service = metadata.adapters.as_ref().unwrap();
    assert!(matches!(
        service.targets,
        AdapterTargetRequest::Discover { .. }
    ));
    assert!(service.targets.explicit_manifest().is_none());
    assert!(matches!(
        service.selection,
        AdapterSelectionContract::Request { max_adapters: 2 }
    ));
    assert!(service.selection.workflow_ports().is_none());
    assert!(
        service
            .artifacts
            .values()
            .all(|artifact| artifact.bindings.is_empty())
    );
    assert_eq!(
        serde_json::to_value(service).unwrap()["targets"]["kind"],
        "discover"
    );
}

#[test]
fn runtime_target_and_request_selection_declarations_require_their_schema_floor() {
    let mut doc = fixture();
    doc["schema_version"] = json!("v1.21");
    let error = parse_metadata_json(&doc).unwrap_err().to_string();
    assert!(
        error.contains("v1.22") && error.contains("adapters.targets"),
        "{error}"
    );
    let mut typed = parse_metadata_json(&fixture()).unwrap();
    typed.schema_version = Some("v1.21".into());
    let errors = validate_metadata(&typed).unwrap_err().join("\n");
    assert!(
        errors.contains("v1.22") && errors.contains("adapters.targets"),
        "{errors}"
    );
}

#[test]
fn runtime_discovery_rejects_manual_mappings_port_fallback_and_missing_source_contracts() {
    for (pointer, value, expected) in [
        (
            "/adapters/targets/component",
            json!(""),
            "targets.component",
        ),
        (
            "/adapters/targets/source_identity/metadata_property",
            json!(""),
            "source_identity.metadata_property",
        ),
        (
            "/adapters/targets/source_storage/metadata_property",
            json!(""),
            "source_storage.metadata_property",
        ),
        (
            "/adapters/portable_fallback",
            json!(true),
            "portable_fallback",
        ),
        (
            "/adapters/artifacts/delta/bindings",
            json!([{"target":"manual","weight_key":"manual"}]),
            "manual artifact.bindings",
        ),
        (
            "/adapters/selection",
            json!({"kind":"workflow_ports","segments":"request.ids","adapter_counts":"request.counts","scales":"request.scales","max_adapters":2}),
            "selection.kind: request",
        ),
    ] {
        let mut doc = fixture();
        if pointer.ends_with("/bindings") {
            doc["adapters"]["artifacts"]["delta"]["bindings"] = value;
        } else {
            *doc.pointer_mut(pointer).unwrap() = value;
        }
        let metadata = parse_metadata_json(&doc).unwrap();
        let error = validate_metadata(&metadata).unwrap_err().join("\n");
        assert!(error.contains(expected), "{pointer}: {error}");
    }
}

#[test]
fn runtime_discovery_accepts_explicit_uniform_axes_and_rejects_retired_tooling_flags() {
    for kind in ["out_in", "in_out"] {
        let mut doc = fixture();
        doc["adapters"]["targets"]["source_storage"] = json!({"kind":kind});
        validate_metadata(&parse_metadata_json(&doc).unwrap()).unwrap();
    }
    let mut doc = fixture();
    doc["adapters"]["discovery_fallback"] = json!("tooling_only");
    let error = parse_metadata_json(&doc).unwrap_err().to_string();
    assert!(error.contains("discovery_fallback"), "{error}");
    let mut doc = fixture();
    doc["adapters"]["target_manifest"] = json!({"targets":[]});
    let error = parse_metadata_json(&doc).unwrap_err().to_string();
    assert!(error.contains("target_manifest"), "{error}");
}
