//! Authored Native CPU frontdoor acceptance for the exact function-key dialect.
//! Source only until discovered and actually executed on the frozen revision.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ServerConfig, app};
use serde_json::{Value, json};
use std::path::Path;
use tower::ServiceExt;
// Shared fixture module also exposes constructors used by other test binaries.
#[allow(dead_code)]
mod decoder {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_literal_decoder.rs"
    ));
}
fn fixture(good: &str, bad: &str) -> (tempfile::TempDir, axum::Router) {
    let root = tempfile::tempdir().unwrap();
    decoder::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        false,
    );
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["decoder"]["decoders"][2]["content"] = json!(good);
    tokenizer["decoder"]["decoders"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type":"Replace","pattern":{"String":"@bad@"},"content":bad}));
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        json!({"chat_template":"{% if tools is defined and tools %}{{ tools[0].function.name }} {% endif %}{{ messages[-1].content }}"})
            .to_string(),
    )
    .unwrap();
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    metadata["schema_version"] = serde_yaml::Value::String("v1.3".into());
    metadata["package"]["tokenizer"]["special_tokens"]["eos_token_id"] =
        serde_yaml::to_value(vec![3_u32]).unwrap();
    metadata["package"]["tool_protocol"] =
        serde_yaml::to_value(json!({"identity":"function-key-json","version":"v1"})).unwrap();
    std::fs::write(path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
    let router = app(AppState::load_with_config(
        root.path(),
        Some("literal".into()),
        ServerConfig {
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());
    (root, router)
}
async fn request(router: axum::Router, body: Value) -> (StatusCode, String) {
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}
fn body(stream: bool, parallel: bool) -> Value {
    json!({"model":"literal","messages":[{"role":"user","content":"hello"}],"max_tokens":1,"temperature":0,"logit_bias":{"22":1000,"23":1001},"stream":stream,"stream_options":{"include_usage":true},"parallel_tool_calls":parallel,"tool_choice":"required","tools":[
        {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"city":{"const":"Paris"}},"required":["city"],"additionalProperties":false}}},
        {"type":"function","function":{"name":"read_more","parameters":{"type":"object","properties":{"city":{"const":"Rome"}},"required":["city"],"additionalProperties":false}}}
    ]})
}
fn events(wire: &str) -> Vec<Value> {
    wire.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}
#[tokio::test]
async fn native_function_key_wrong_schema_is_masked_and_content_call_content_publish_in_order() {
    check_function_key_terminal(false).await;
}
#[tokio::test]
async fn native_function_key_explicit_word_stop_preserves_calls_content_and_single_token_usage() {
    check_function_key_terminal(true).await;
}
async fn check_function_key_terminal(word_stop: bool) {
    const MARKER: &str = "<|native_fixture_stop_7e51|>";
    let expected_finish = if word_stop { "tool_calls" } else { "length" };
    for (parallel, good, count) in [
        (
            false,
            "before<|tools_prefix|>[{\"read\":{\"city\":\"Paris\"}}]<|tools_suffix|>after",
            1,
        ),
        (
            true,
            "before<|tools_prefix|>[{\"read\":{\"city\":\"Paris\"}},{\"read_more\":{\"city\":\"Rome\"}}]after",
            2,
        ),
    ] {
        let bad = "before<|tools_prefix|>[{\"read\":{\"city\":\"wrong\"}}]<|tools_suffix|>after";
        let suffix = if word_stop { MARKER } else { "" };
        let (_root, router) = fixture(&format!("{good}{suffix}"), &format!("{bad}{suffix}"));
        for stream in [false, true] {
            for invalid in [false, true, false] {
                let mut current = body(stream, parallel);
                if word_stop {
                    current["max_tokens"] = json!(4);
                    current["stop"] = json!([MARKER]);
                }
                if invalid {
                    current["tools"][0]["function"]["parameters"] =
                        json!({"type":"not-a-schema-type"});
                }
                let (status, wire) = request(router.clone(), current).await;
                if invalid {
                    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
                    assert!(
                        !wire.contains("data:"),
                        "schema refusal precedes SSE: {wire}"
                    );
                    continue;
                }
                assert_eq!(status, StatusCode::OK, "{wire}");
                if stream {
                    let chunks = events(&wire);
                    let mut text = String::new();
                    let mut names = std::collections::BTreeMap::<u64, String>::new();
                    let mut args = std::collections::BTreeMap::<u64, String>::new();
                    let mut prefix_at = None;
                    let mut call_at = None;
                    let mut suffix_at = None;
                    let mut finish_at = None;
                    for (i, c) in chunks.iter().enumerate() {
                        if let Some(content) = c["choices"][0]["delta"]["content"].as_str() {
                            assert!(!content.contains("<|tools_"), "raw envelope leaked: {c}");
                            text.push_str(content);
                            if content == "before" {
                                prefix_at = Some(i);
                            }
                            if content == "after" {
                                suffix_at = Some(i);
                            }
                        }
                        if let Some(calls) = c["choices"][0]["delta"]["tool_calls"].as_array() {
                            call_at.get_or_insert(i);
                            for call in calls {
                                let index = call["index"].as_u64().unwrap();
                                if let Some(n) = call["function"]["name"].as_str() {
                                    names.entry(index).or_default().push_str(n);
                                }
                                if let Some(a) = call["function"]["arguments"].as_str() {
                                    args.entry(index).or_default().push_str(a);
                                }
                            }
                        }
                        if !c["choices"][0]["finish_reason"].is_null() {
                            assert_eq!(c["choices"][0]["finish_reason"], expected_finish, "{wire}");
                            finish_at = Some(i);
                        }
                    }
                    assert_eq!(text, "beforeafter");
                    assert_eq!(names.len(), count);
                    assert_eq!(names[&0], "read");
                    assert_eq!(
                        serde_json::from_str::<Value>(&args[&0]).unwrap(),
                        json!({"city":"Paris"})
                    );
                    if count == 2 {
                        assert_eq!(names[&1], "read_more");
                        assert_eq!(
                            serde_json::from_str::<Value>(&args[&1]).unwrap(),
                            json!({"city":"Rome"})
                        );
                    }
                    assert!(
                        prefix_at.unwrap() < call_at.unwrap()
                            && call_at.unwrap() < suffix_at.unwrap()
                            && suffix_at.unwrap() < finish_at.unwrap(),
                        "{wire}"
                    );
                    assert!(wire.contains("data: [DONE]"));
                    assert_eq!(chunks.last().unwrap()["usage"]["completion_tokens"], 1);
                } else {
                    let response: Value = serde_json::from_str(&wire).unwrap();
                    assert_eq!(response["choices"][0]["message"]["content"], "beforeafter");
                    assert_eq!(
                        response["choices"][0]["message"]["tool_calls"]
                            .as_array()
                            .unwrap()
                            .len(),
                        count
                    );
                    let calls = response["choices"][0]["message"]["tool_calls"]
                        .as_array()
                        .unwrap();
                    assert_eq!(calls[0]["function"]["name"], "read");
                    assert_eq!(
                        serde_json::from_str::<Value>(
                            calls[0]["function"]["arguments"].as_str().unwrap()
                        )
                        .unwrap(),
                        json!({"city":"Paris"})
                    );
                    if count == 2 {
                        assert_eq!(calls[1]["function"]["name"], "read_more");
                        assert_eq!(
                            serde_json::from_str::<Value>(
                                calls[1]["function"]["arguments"].as_str().unwrap()
                            )
                            .unwrap(),
                            json!({"city":"Rome"})
                        );
                    }
                    assert_eq!(response["choices"][0]["finish_reason"], expected_finish);
                    assert_eq!(response["usage"]["completion_tokens"], 1);
                }
            }
        }
    }
}
#[tokio::test]
async fn native_function_key_none_and_response_json_keep_markup_as_ordinary_data() {
    let raw = "<|tools_prefix|>[{\"read\":{\"city\":\"Paris\"}}]<|tools_suffix|>";
    let (_root, router) = fixture(raw, raw);
    let mut current = body(false, false);
    current["tool_choice"] = json!("none");
    let (status, wire) = request(router, current).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let value: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(value["choices"][0]["message"]["content"], raw);
    assert!(value["choices"][0]["message"]["tool_calls"].is_null());
    let json_text = json!({"text":"<|tools_prefix|>ordinary JSON string"}).to_string();
    let (_root, router) = fixture(&json_text, "not-json");
    let mut current = body(false, false);
    current["response_format"] = json!({"type":"json_schema","json_schema":{"name":"response","schema":{"const":{"text":"<|tools_prefix|>ordinary JSON string"}}}});
    let (status, wire) = request(router, current).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let value: Value = serde_json::from_str(&wire).unwrap();
    assert!(value["choices"][0]["message"]["tool_calls"].is_null());
    assert_eq!(
        serde_json::from_str::<Value>(value["choices"][0]["message"]["content"].as_str().unwrap())
            .unwrap(),
        json!({"text":"<|tools_prefix|>ordinary JSON string"})
    );
}
