use onnx_genai_metadata::{parse_metadata_json, validate_metadata};
use serde_json::json;
fn document() -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/adapter/inference_metadata.yaml");
    let yaml: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut doc = serde_json::to_value(yaml).unwrap();
    doc["schema_version"] = json!("1.19");
    doc["pipeline"]["workflow"]["publication_mode"] = json!("commit_only");
    doc["pipeline"]["workflow"]["outputs"]["result"]["family"] = json!({"kind":"materialized"});
    doc["adapters"]["artifacts"]["peft"]["weights"] = json!([{"format":"gguf","location":"adapters/peft/adapter.gguf","loader_capability":"onnx-genai.adapters.gguf@1","scale_encoding":"alpha_over_rank"}]);
    doc
}
#[test]
fn gguf_adapter_format_has_explicit_schema_floor_and_exact_loader_contract() {
    let doc = document();
    let metadata = parse_metadata_json(&doc).unwrap();
    validate_metadata(&metadata).unwrap();
    let mut old = doc.clone();
    old["schema_version"] = json!("1.18");
    let error = parse_metadata_json(&old).unwrap_err().to_string();
    assert!(
        error.contains("adapters.artifacts.peft.weights[0].format") && error.contains("1.19"),
        "{error}"
    );
    let mut authored = metadata;
    authored.schema_version = Some("1.18".into());
    let error = validate_metadata(&authored).unwrap_err().join("\n");
    assert!(
        error.contains("GGUF") || error.contains("gguf") || error.contains("1.19"),
        "{error}"
    );
    for (field, value, message) in [
        (
            "loader_capability",
            json!("onnx-genai.adapters.hf-peft@1"),
            "loader_capability",
        ),
        (
            "config_location",
            json!("adapters/peft/config.json"),
            "other formats forbid",
        ),
    ] {
        let mut bad = doc.clone();
        bad["adapters"]["artifacts"]["peft"]["weights"][0][field] = value;
        let error = validate_metadata(&parse_metadata_json(&bad).unwrap())
            .unwrap_err()
            .join("\n");
        assert!(error.contains(message), "{field}: {error}");
    }
}

#[test]
fn gguf_baked_is_explicit_while_manifest_alpha_policies_stay_positive() {
    let mut doc = document();
    doc["adapters"]["artifacts"]["peft"]["weights"][0]["scale_encoding"] = json!("baked");
    validate_metadata(&parse_metadata_json(&doc).unwrap()).unwrap();
    doc["adapters"]["artifacts"]["peft"]["alpha"] = json!(0);
    let error = validate_metadata(&parse_metadata_json(&doc).unwrap())
        .unwrap_err()
        .join("\n");
    assert!(
        error.contains("alpha must be finite and greater than zero"),
        "{error}"
    );
}

#[test]
fn per_factor_storage_requires_new_schema_exact_loader_and_gguf_only_source() {
    let mut doc = document();
    doc["schema_version"] = json!("1.20");
    doc["adapters"]["artifacts"]["peft"]["bindings"][0]["factor_storage"] =
        json!({"a":"gguf:q8_0","b":"float16"});
    doc["adapters"]["artifacts"]["peft"]["weights"][0]["loader_capability"] =
        json!("onnx-genai.adapters.gguf@1");
    validate_metadata(&parse_metadata_json(&doc).unwrap()).unwrap();
    let mut old = doc.clone();
    old["schema_version"] = json!("1.19");
    let error = parse_metadata_json(&old).unwrap_err().to_string();
    assert!(
        error.contains("bindings[0].factor_storage") && error.contains("1.20"),
        "{error}"
    );
    let mut typed = parse_metadata_json(&doc).unwrap();
    typed.schema_version = Some("1.19".into());
    assert!(
        validate_metadata(&typed)
            .unwrap_err()
            .join("\n")
            .contains("factor_storage")
    );
    let mut wrong = doc.clone();
    wrong["adapters"]["artifacts"]["peft"]["weights"][0]["loader_capability"] =
        json!("onnx-genai.adapters.gguf@2");
    assert!(
        validate_metadata(&parse_metadata_json(&wrong).unwrap())
            .unwrap_err()
            .join("\n")
            .contains("gguf@1")
    );
    let mut wrong = doc.clone();
    wrong["adapters"]["artifacts"]["peft"]["weights"][0]["format"] = json!("safetensors");
    wrong["adapters"]["artifacts"]["peft"]["weights"][0]["loader_capability"] =
        json!("onnx-genai.adapters.safetensors@1");
    assert!(
        validate_metadata(&parse_metadata_json(&wrong).unwrap())
            .unwrap_err()
            .join("\n")
            .contains("GGUF-only")
    );
    let mut wrong = doc.clone();
    wrong["adapters"]["artifacts"]["peft"]["bindings"][0]["factor_storage"]["a"] =
        json!("gguf:iq2_s");
    assert!(
        parse_metadata_json(&wrong)
            .unwrap_err()
            .to_string()
            .contains("factor_storage")
    );
    let mut wrong = doc;
    wrong["adapters"]["artifacts"]["peft"]["bindings"][0]["factor_storage"] =
        json!({"a":"gguf:q8_0"});
    assert!(
        parse_metadata_json(&wrong)
            .unwrap_err()
            .to_string()
            .contains("factor_storage")
    );
}

#[test]
fn q4_q5_factor_storage_retains_explicit_pair_floor_and_exact_loader_contract() {
    for storage in ["gguf:q4_0", "gguf:q4_1", "gguf:q5_0", "gguf:q5_1"] {
        let mut doc = document();
        doc["schema_version"] = json!("1.20");
        doc["adapters"]["artifacts"]["peft"]["bindings"][0]["factor_storage"] =
            json!({"a":storage,"b":"float16"});
        let metadata = parse_metadata_json(&doc).unwrap();
        validate_metadata(&metadata).unwrap();
        let mut old = doc.clone();
        old["schema_version"] = json!("1.19");
        let error = parse_metadata_json(&old).unwrap_err().to_string();
        assert!(
            error.contains("factor_storage") && error.contains("1.20"),
            "{storage}: {error}"
        );
        let mut old = metadata;
        old.schema_version = Some("1.19".into());
        assert!(
            validate_metadata(&old)
                .unwrap_err()
                .join("\n")
                .contains("factor_storage")
        );
        let mut wrong = doc.clone();
        wrong["adapters"]["artifacts"]["peft"]["bindings"][0]["factor_storage"]["a"] =
            json!("gguf:q8_1");
        assert!(parse_metadata_json(&wrong).is_err());
        let mut wrong = doc;
        wrong["adapters"]["artifacts"]["peft"]["weights"][0]["loader_capability"] =
            json!("onnx-genai.adapters.gguf@2");
        assert!(
            validate_metadata(&parse_metadata_json(&wrong).unwrap())
                .unwrap_err()
                .join("\n")
                .contains("gguf@1")
        );
    }
}

#[test]
fn k_factor_storage_requires_explicit_pair_schema_floor_and_exact_loader() {
    for storage in [
        "gguf:q2_k",
        "gguf:q3_k",
        "gguf:q4_k",
        "gguf:q5_k",
        "gguf:q6_k",
    ] {
        let mut doc = document();
        doc["schema_version"] = json!("1.20");
        doc["adapters"]["artifacts"]["peft"]["bindings"][0]["factor_storage"] =
            json!({"a":storage,"b":"float16"});
        let metadata = parse_metadata_json(&doc).unwrap();
        validate_metadata(&metadata).unwrap();
        let mut old = doc.clone();
        old["schema_version"] = json!("1.19");
        let error = parse_metadata_json(&old).unwrap_err().to_string();
        assert!(
            error.contains("factor_storage") && error.contains("1.20"),
            "{storage}: {error}"
        );
        let mut old = metadata;
        old.schema_version = Some("1.19".into());
        assert!(
            validate_metadata(&old)
                .unwrap_err()
                .join("\n")
                .contains("factor_storage")
        );
        let mut wrong = doc.clone();
        wrong["adapters"]["artifacts"]["peft"]["weights"][0]["loader_capability"] =
            json!("onnx-genai.adapters.gguf@2");
        assert!(
            validate_metadata(&parse_metadata_json(&wrong).unwrap())
                .unwrap_err()
                .join("\n")
                .contains("gguf@1")
        );
        let mut wrong = doc.clone();
        wrong["adapters"]["artifacts"]["peft"]["weights"][0]["format"] = json!("safetensors");
        wrong["adapters"]["artifacts"]["peft"]["weights"][0]["loader_capability"] =
            json!("onnx-genai.adapters.safetensors@1");
        assert!(
            validate_metadata(&parse_metadata_json(&wrong).unwrap())
                .unwrap_err()
                .join("\n")
                .contains("GGUF-only")
        );
        for activation_only in ["gguf:q8_1", "gguf:q8_k"] {
            let mut wrong = doc.clone();
            wrong["adapters"]["artifacts"]["peft"]["bindings"][0]["factor_storage"]["a"] =
                json!(activation_only);
            assert!(parse_metadata_json(&wrong).is_err());
        }
    }
}
