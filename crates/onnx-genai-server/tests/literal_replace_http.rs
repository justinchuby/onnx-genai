//! Real Native decoded-content constraints; raw grammar keeps raw vocabulary semantics.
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
mod decoder {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_literal_decoder.rs"
    ));
}
fn load_router(root: &Path) -> axum::Router {
    app(AppState::load_with_config(
        root,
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
    .unwrap())
}
fn empty_fixture() -> (tempfile::TempDir, axum::Router) {
    let root = tempfile::tempdir().unwrap();
    decoder::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        false,
    );
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["decoder"]["decoders"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type":"Replace","pattern":{"String":""},"content":" "}));
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let router = load_router(root.path());
    (root, router)
}
fn unicode_probability_fixture() -> (tempfile::TempDir, axum::Router, String) {
    let root = tempfile::tempdir().unwrap();
    decoder::invalid_group(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        true,
    );
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["decoder"]["decoders"][2] =
        json!({"type":"Replace","pattern":{"String":""},"content":"|"});
    std::fs::write(&path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    // Independent canonical tokenizer oracle, not the streaming transform.
    let canonical = onnx_genai_model_io::Tokenizer::from_file(&path)
        .unwrap()
        .decode(&[22, 23, 24])
        .unwrap();
    assert_eq!(canonical, "|é|�|");
    let router = load_router(root.path());
    (root, router, canonical)
}
fn fixture(split: bool) -> (tempfile::TempDir, axum::Router) {
    let root = tempfile::tempdir().unwrap();
    decoder::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        split,
    );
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
    let wire = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, String::from_utf8(wire.to_vec()).unwrap())
}
#[tokio::test]
async fn native_literal_replace_masks_decoded_content_and_streams_canonical_output() {
    for split in [false, true] {
        let (_root, router) = fixture(split);
        for stream in [false, true] {
            let (status,wire)=request(router.clone(),json!({"model":"literal","messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_schema","json_schema":{"name":"seven","schema":{"const":7}}},"max_tokens":if split {2} else {1},"temperature":0,"logit_bias":if split {json!({"22":1000,"23":999,"24":1001,"3":1002})} else {json!({"22":1000,"23":1001,"3":1002})},"stream":stream,"stream_options":{"include_usage":true}})).await;
            assert_eq!(status, StatusCode::OK, "{wire}");
            if stream {
                assert!(wire.contains("data: [DONE]"), "{wire}");
                let mut text = String::new();
                let mut tokens = None;
                for line in wire
                    .lines()
                    .filter_map(|l| l.strip_prefix("data: "))
                    .filter(|l| *l != "[DONE]")
                {
                    let event: Value = serde_json::from_str(line).unwrap();
                    if let Some(delta) = event["choices"][0]["delta"]["content"].as_str() {
                        text.push_str(delta);
                    }
                    if let Some(n) = event["usage"]["completion_tokens"].as_u64() {
                        tokens = Some(n);
                    }
                }
                assert_eq!(text, "7");
                assert_eq!(tokens, Some(if split { 2 } else { 1 }));
            } else {
                let result: Value = serde_json::from_str(&wire).unwrap();
                assert_eq!(result["choices"][0]["message"]["content"], "7");
                assert_eq!(
                    result["usage"]["completion_tokens"],
                    if split { 2 } else { 1 }
                );
            }
        }
    }
}
#[tokio::test]
async fn native_literal_replace_preserves_raw_grammar_input_bytes() {
    let (_root, router) = fixture(false);
    let (status,wire)=request(router,json!({"model":"literal","messages":[{"role":"user","content":"hello"}],"grammar":"root ::= \"@source@\"","max_tokens":1,"temperature":0,"logit_bias":{"22":1000,"23":1001}})).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let result: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(result["choices"][0]["message"]["content"], "7");
    assert_eq!(result["usage"]["completion_tokens"], 1);
}

#[tokio::test]
async fn native_literal_byte_runs_match_canonical_replacement_at_eof_in_buffered_and_sse() {
    for byte_level in [false, true] {
        let root = tempfile::tempdir().unwrap();
        decoder::invalid_group(
            root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            byte_level,
        );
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
        for stream in [false, true] {
            let (status,wire)=request(router.clone(),json!({"model":"literal","messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_schema","json_schema":{"name":"seven","schema":{"const":7}}},"max_tokens":3,"temperature":0,"stream":stream,"stream_options":{"include_usage":true}})).await;
            assert_eq!(status, StatusCode::OK, "{wire}");
            if stream {
                assert!(wire.contains("data: [DONE]"), "{wire}");
                let mut content = String::new();
                let mut count = None;
                for data in wire
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|data| *data != "[DONE]")
                {
                    let event: Value = serde_json::from_str(data).unwrap();
                    if let Some(text) = event["choices"][0]["delta"]["content"].as_str() {
                        content.push_str(text);
                    }
                    if let Some(n) = event["usage"]["completion_tokens"].as_u64() {
                        count = Some(n);
                    }
                }
                assert_eq!(content, "7");
                assert_eq!(count, Some(3));
            } else {
                let result: Value = serde_json::from_str(&wire).unwrap();
                assert_eq!(result["choices"][0]["message"]["content"], "7");
                assert_eq!(result["usage"]["completion_tokens"], 3);
            }
        }
    }
}

#[tokio::test]
async fn native_literal_workspace_denial_is_json_before_sse_and_valid_independent_request_recovers()
{
    workspace_denial_case(false).await;
}
#[tokio::test]
async fn native_empty_replace_workspace_denial_precedes_sse_and_independent_request_recovers() {
    workspace_denial_case(true).await;
}
async fn workspace_denial_case(empty: bool) {
    let root = tempfile::tempdir().unwrap();
    decoder::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        false,
    );
    if empty {
        let path = root.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        tokenizer["decoder"]["decoders"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"Replace","pattern":{"String":""},"content":" "}));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    }
    let load = |cap| {
        app(AppState::load_with_config(
            root.path(),
            Some("literal".into()),
            ServerConfig {
                parallel: onnx_genai_server::ParallelWorkerCount::ONE,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    limits: onnx_genai_engine::ResourceLimits {
                        host_ram_limit: onnx_genai_engine::ResourceLimit::Bytes(cap),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap())
    };
    let body = json!({"model":"literal","messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_schema","json_schema":{"name":"seven","schema":{"const":7}}},"max_tokens":1,"temperature":0,"logit_bias":{"22":1000,"23":1001},"stream":true,"stream_options":{"include_usage":true}});
    let denied = load(160 * 1024 * 1024);
    for _ in 0..2 {
        let response = denied
            .clone()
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
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()[header::RETRY_AFTER], "1");
        assert!(
            !response
                .headers()
                .get(header::CONTENT_TYPE)
                .unwrap()
                .to_str()
                .unwrap()
                .contains("text/event-stream")
        );
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let error: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(error["error"]["type"] == "resource_limit_error", "{error}");
    }
    let (status, wire) = request(load(512 * 1024 * 1024), body).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    assert!(wire.contains("data: [DONE]"));
    let mut text = String::new();
    let mut count = None;
    for data in wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
    {
        let event: Value = serde_json::from_str(data).unwrap();
        if let Some(delta) = event["choices"][0]["delta"]["content"].as_str() {
            text.push_str(delta);
        }
        if let Some(n) = event["usage"]["completion_tokens"].as_u64() {
            count = Some(n);
        }
    }
    assert_eq!(text, if empty { " 7 " } else { "7" });
    assert_eq!(count, Some(1));
}

#[tokio::test]
async fn native_literal_deferred_semantic_errors_precede_sse_and_valid_retry_remains_usable() {
    let (_root, router) = fixture(false);
    let base = json!({"model":"literal","messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_schema","json_schema":{"name":"seven","schema":{"const":7}}},"max_tokens":1,"temperature":0,"logit_bias":{"22":1000,"23":1001},"stream":true,"stream_options":{"include_usage":true}});
    let mut invalid = base.clone();
    invalid["response_format"]["json_schema"]["schema"] = json!({"type":"not-a-json-schema-type"});
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(invalid.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(
        !response
            .headers()
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let error = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    assert!(String::from_utf8_lossy(&error).contains("processor configuration"));
    let (status, wire) = request(router.clone(), base.clone()).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    assert!(wire.contains("data: [DONE]"));
    let regex_root = tempfile::tempdir().unwrap();
    decoder::build(
        regex_root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        false,
    );
    let path = regex_root.path().join("tokenizer.json");
    let mut config: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    config["decoder"]["decoders"][2]["pattern"] = json!({"Regex":"@source@+"});
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    // Independent, exact upstream tokenizer semantics, not the maintained
    // streaming transform or a hard-coded model-identity assumption.
    let oracle = upstream_tokenizers::Tokenizer::from_file(&path).unwrap();
    let canonical = oracle.decode(&[22], true).unwrap();
    let higher_bias_canonical = oracle.decode(&[23], true).unwrap();
    assert_eq!(canonical, "7");
    assert_eq!(serde_json::from_str::<Value>(&canonical).unwrap(), json!(7));
    assert_eq!(higher_bias_canonical, "@bad@");
    assert!(serde_json::from_str::<Value>(&higher_bias_canonical).is_err());
    let regex_router = load_router(regex_root.path());
    // The valid Regex decoder does not erase invalid-schema preflight errors.
    // Exercise the same owner that is subsequently retried successfully.
    let response = regex_router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(invalid.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(
        !response
            .headers()
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let error = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    assert!(String::from_utf8_lossy(&error).contains("processor configuration"));
    // Both buffered and SSE requests must mask the higher-biased invalid token
    // and publish the independent canonical JSON7 with one selected token.
    // Repeated buffered execution also proves same-owner healthy retry.
    for stream in [false, true, false] {
        let mut body = base.clone();
        body["stream"] = json!(stream);
        assert_eq!(body["logit_bias"]["22"], 1000);
        assert_eq!(body["logit_bias"]["23"], 1001);
        let (status, wire) = request(regex_router.clone(), body).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let (text, count) = if stream {
            assert_eq!(
                wire.lines().filter(|line| *line == "data: [DONE]").count(),
                1,
                "{wire}"
            );
            let mut text = String::new();
            let mut count = None;
            for data in wire
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|data| *data != "[DONE]")
            {
                let event: Value = serde_json::from_str(data).unwrap();
                assert!(event.get("error").is_none(), "{event}");
                if let Some(delta) = event["choices"][0]["delta"]["content"].as_str() {
                    text.push_str(delta);
                }
                if let Some(n) = event["usage"]["completion_tokens"].as_u64() {
                    count = Some(n);
                }
            }
            (text, count)
        } else {
            let result: Value = serde_json::from_str(&wire).unwrap();
            (
                result["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
                result["usage"]["completion_tokens"].as_u64(),
            )
        };
        assert_eq!(text, canonical, "{wire}");
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), json!(7));
        assert_eq!(count, Some(1), "{wire}");
    }
    let mut unforced = base.clone();
    unforced.as_object_mut().unwrap().remove("response_format");
    unforced["stream"] = json!(false);
    unforced["logit_bias"] = json!({"22":1000});
    let (status, wire) = request(regex_router, unforced).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let result: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(result["choices"][0]["message"]["content"], canonical);
    assert_eq!(result["usage"]["completion_tokens"], 1);
    let (status, wire) = request(router, base).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    assert!(wire.contains("data: [DONE]"));
}

#[tokio::test]
async fn native_literal_tool_lark_masks_decoded_envelope_before_http_and_sse_publication() {
    tool_lark_case(false).await;
}
#[tokio::test]
async fn native_empty_replace_tool_projection_preserves_committed_calls_and_static_rejection() {
    tool_lark_case(true).await;
}
async fn tool_lark_case(empty: bool) {
    let root = tempfile::tempdir().unwrap();
    decoder::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        false,
    );
    let envelope =
        "<tool_call>\n{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>";
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["decoder"]["decoders"][2]["content"] = json!(envelope);
    if empty {
        let stages = tokenizer["decoder"]["decoders"].as_array_mut().unwrap();
        stages.push(json!({"type":"Replace","pattern":{"String":""},"content":"|"}));
        // A following ordinary literal consumes the genuinely inserted scalar
        // boundaries. Ignoring insertion leaves this authored pattern unmatched.
        let inserted = format!(
            "|{}",
            envelope
                .chars()
                .map(|c| format!("{c}|"))
                .collect::<String>()
        );
        stages.push(json!({"type":"Replace","pattern":{"String":inserted},"content":envelope}));
    }

    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    // Keep the authored tool prompt within this real fixture's 16-token context.
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        json!({"chat_template":"{{ tools[0].function.name }} {{ messages[-1].content }}"})
            .to_string(),
    )
    .unwrap();
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    metadata["schema_version"] = serde_yaml::Value::String("v1.3".into());
    // An explicit package declaration also owns the fixture's generation EOS.
    metadata["package"]["tokenizer"]["special_tokens"]["eos_token_id"] =
        serde_yaml::to_value(vec![3_u32]).unwrap();
    metadata["package"]["tool_protocol"] =
        serde_yaml::to_value(json!({"identity":"tagged-json","version":"v1"})).unwrap();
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
    for stream in [false, true] {
        let body = json!({"model":"literal","messages":[{"role":"user","content":"hello"}],"max_tokens":1,"temperature":0,"logit_bias":{"22":1000,"23":1001},"stream":stream,"stream_options":{"include_usage":true},"tool_choice":"required","tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"const":"Paris"}},"required":["city"],"additionalProperties":false}}}]});
        for invalid in [false, true, false] {
            let mut current = body.clone();
            if invalid {
                current["tools"][0]["function"]["parameters"] = json!({"type":"not-a-schema-type"});
            }
            let (status, wire) = request(router.clone(), current).await;
            if invalid {
                assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
                assert!(!wire.contains("data:"), "{wire}");
                continue;
            }
            assert_eq!(status, StatusCode::OK, "{wire}");
            let mut name = String::new();
            let mut arguments = String::new();
            let mut usage = None;
            if stream {
                assert!(wire.contains("data: [DONE]"), "{wire}");
                for line in wire
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|line| *line != "[DONE]")
                {
                    let event: Value = serde_json::from_str(line).unwrap();
                    assert!(
                        event["choices"][0]["delta"]["content"]
                            .as_str()
                            .is_none_or(str::is_empty),
                        "raw envelope leaked: {event}"
                    );
                    if let Some(calls) = event["choices"][0]["delta"]["tool_calls"].as_array() {
                        for call in calls {
                            assert_eq!(call["index"], 0);
                            if let Some(value) = call["function"]["name"].as_str() {
                                name.push_str(value);
                            }
                            if let Some(value) = call["function"]["arguments"].as_str() {
                                arguments.push_str(value);
                            }
                        }
                    }
                    if let Some(value) = event["usage"]["completion_tokens"].as_u64() {
                        usage = Some(value);
                    }
                }
            } else {
                let event: Value = serde_json::from_str(&wire).unwrap();
                assert_eq!(event["choices"][0]["finish_reason"], "tool_calls");
                assert!(event["choices"][0]["message"]["content"].is_null());
                let call = &event["choices"][0]["message"]["tool_calls"][0];
                name = call["function"]["name"].as_str().unwrap().into();
                arguments = call["function"]["arguments"].as_str().unwrap().into();
                usage = event["usage"]["completion_tokens"].as_u64();
            }
            assert_eq!(name, "weather");
            assert_eq!(
                serde_json::from_str::<Value>(&arguments).unwrap(),
                json!({"city":"Paris"})
            );
            assert_eq!(usage, Some(1));
        }
    }
}

#[tokio::test]
async fn native_literal_probability_results_without_callbacks_and_sse_render_precommitted_text_and_retry()
 {
    probability_case(false).await;
}
#[tokio::test]
async fn native_empty_replace_json_buffered_sse_and_logprobs_use_canonical_boundaries() {
    probability_case(true).await;
}
async fn probability_case(empty: bool) {
    let (_root, router) = if empty {
        empty_fixture()
    } else {
        fixture(false)
    };
    let expected = if empty { " 7 " } else { "7" };
    for stream in [false, true, false] {
        let body = json!({"model":"literal","messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_schema","json_schema":{"name":"seven","schema":{"const":7}}},"max_tokens":1,"temperature":0,"logit_bias":{"22":1000,"23":1001},"logprobs":true,"top_logprobs":2,"stream":stream,"stream_options":{"include_usage":true}});
        let (status, wire) = request(router.clone(), body).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        if stream {
            assert!(wire.contains("data: [DONE]"), "{wire}");
            let mut text = String::new();
            let mut scores = 0;
            let mut count = None;
            for data in wire
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|data| *data != "[DONE]")
            {
                let value: Value = serde_json::from_str(data).unwrap();
                if let Some(delta) = value["choices"][0]["delta"]["content"].as_str() {
                    text.push_str(delta);
                }
                if let Some(entries) = value["choices"][0]["logprobs"]["content"].as_array() {
                    for entry in entries {
                        assert_eq!(entry["token"], expected);
                        assert!(entry["logprob"].as_f64().unwrap().is_finite());
                        scores += 1;
                    }
                }
                if let Some(tokens) = value["usage"]["completion_tokens"].as_u64() {
                    count = Some(tokens);
                }
            }
            assert_eq!(text, expected);
            assert_eq!(scores, 1);
            assert_eq!(count, Some(1));
        } else {
            let value: Value = serde_json::from_str(&wire).unwrap();
            assert_eq!(value["choices"][0]["message"]["content"], expected);
            assert_eq!(value["usage"]["completion_tokens"], 1);
            let entries = value["choices"][0]["logprobs"]["content"]
                .as_array()
                .unwrap();
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0]["token"], expected);
            assert!(entries[0]["logprob"].as_f64().unwrap().is_finite());
        }
    }
}

#[tokio::test]
async fn native_empty_replace_raw_gbnf_and_lark_keep_original_vocabulary_bytes() {
    let (_root, router) = empty_fixture();
    for grammar in [
        "root ::= \"@source@\"",
        "%llguidance {\"no_forcing\":true}\nstart: \"@source@\"",
    ] {
        for stream in [false, true] {
            let (status, wire) = request(router.clone(), json!({"model":"literal","messages":[{"role":"user","content":"hello"}],"grammar":grammar,"max_tokens":1,"temperature":0,"logit_bias":{"22":1000,"23":1001},"stream":stream})).await;
            assert_eq!(status, StatusCode::OK, "{wire}");
            if stream {
                let content = wire
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|line| *line != "[DONE]")
                    .map(|line| serde_json::from_str::<Value>(line).unwrap())
                    .filter_map(|value| {
                        value["choices"][0]["delta"]["content"]
                            .as_str()
                            .map(str::to_owned)
                    })
                    .collect::<String>();
                assert_eq!(content, " 7 ");
                assert!(wire.contains("data: [DONE]"));
            } else {
                let value: Value = serde_json::from_str(&wire).unwrap();
                assert_eq!(value["choices"][0]["message"]["content"], " 7 ");
                assert_eq!(value["usage"]["completion_tokens"], 1);
            }
        }
    }
}

#[tokio::test]
async fn native_empty_replace_unicode_and_invalid_eof_match_canonical_decoder_and_logprobs() {
    let (_root, router, canonical) = unicode_probability_fixture();
    for stream in [false, true] {
        let (status,wire)=request(router.clone(),json!({"model":"literal","messages":[{"role":"user","content":"hello"}],"max_tokens":3,"temperature":0,"stream":stream,"logprobs":true,"top_logprobs":2})).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let values = if stream {
            wire.lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|line| *line != "[DONE]")
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .collect::<Vec<_>>()
        } else {
            vec![serde_json::from_str::<Value>(&wire).unwrap()]
        };
        let mut text = String::new();
        let mut probability_text = String::new();
        let mut count = 0;
        for value in &values {
            let field = if stream { "delta" } else { "message" };
            if let Some(content) = value["choices"][0][field]["content"].as_str() {
                text.push_str(content);
            }
            if let Some(entries) = value["choices"][0]["logprobs"]["content"].as_array() {
                for entry in entries {
                    let selected = ["", "|é|", "�|"][count];
                    let alternative = ["|<|p|a|d|>|", "|�|<|p|a|d|>|", "<|p|a|d|>|"][count];
                    assert_eq!(
                        entry["token"], selected,
                        "each selected ID must use its actual committed delta: {wire}"
                    );
                    assert_eq!(entry["bytes"], json!(selected.as_bytes()), "{wire}");
                    assert_eq!(
                        entry["top_logprobs"][0]["token"], selected,
                        "selected top item must share the exact committed delta: {wire}"
                    );
                    assert_eq!(
                        entry["top_logprobs"][1]["token"], alternative,
                        "unchosen top item must fork the existing Unicode/insertion state: {wire}"
                    );
                    probability_text.push_str(entry["token"].as_str().unwrap());
                    assert!(entry["logprob"].as_f64().unwrap().is_finite());
                    count += 1;
                }
            }
        }
        assert_eq!(text, canonical, "{wire}");
        assert_eq!(probability_text, canonical, "{wire}");
        assert_eq!(count, 3, "{wire}");
        if stream {
            assert!(wire.contains("data: [DONE]"));
        }
    }
}

#[tokio::test]
async fn native_empty_replace_declared_reasoning_projection_constrains_only_published_json() {
    // Ordinary implicit assistant prefill uses PrefixOutput::Include;
    // only explicit continue_final_message excludes it. Compare the exact
    // same Native/template contract without the new decoder stage first.
    for empty in [false, true] {
        let root = tempfile::tempdir().unwrap();
        decoder::build(
            root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            false,
        );
        let path = root.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        tokenizer["decoder"]["decoders"][2]["content"] = json!("[/r]7");
        let stages = tokenizer["decoder"]["decoders"].as_array_mut().unwrap();
        stages.push(json!({"type":"Replace","pattern":{"String":"@bad@"},"content":"[/r]8"}));
        if empty {
            stages.push(json!({"type":"Replace","pattern":{"String":""},"content":" "}));
        }
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let closer = if empty { " [ / r ] " } else { "[/r]" };
        std::fs::write(root.path().join("tokenizer_config.json"),json!({"chat_template":"A[r]old","response_template":{"start_anchor":"A","fields":{"reasoning_content":{"open":"[r]","close":closer},"content":{"content_args":{"strip":false}}}}}).to_string()).unwrap();
        let router = load_router(root.path());
        for stream in [false, true] {
            let (status,wire)=request(router.clone(),json!({"model":"literal","messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_schema","json_schema":{"name":"seven","schema":{"const":7}}},"max_tokens":1,"temperature":0,"logit_bias":{"22":1000,"23":1001},"stream":stream})).await;
            assert_eq!(status, StatusCode::OK, "{wire}");
            let values = if stream {
                wire.lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|line| *line != "[DONE]")
                    .map(|line| serde_json::from_str::<Value>(line).unwrap())
                    .collect::<Vec<_>>()
            } else {
                vec![serde_json::from_str::<Value>(&wire).unwrap()]
            };
            let mut content = String::new();
            let mut reasoning = String::new();
            for value in values {
                let field = if stream { "delta" } else { "message" };
                if let Some(text) = value["choices"][0][field]["content"].as_str() {
                    content.push_str(text);
                }
                if let Some(text) = value["choices"][0][field]["reasoning_content"].as_str() {
                    reasoning.push_str(text);
                }
            }
            assert_eq!(content, if empty { "7 " } else { "7" }, "{wire}");
            assert_eq!(
                reasoning, "old",
                "implicit prefill must follow the established Include contract, with no generated marker leaking: {wire}"
            );
            if stream {
                assert!(wire.contains("data: [DONE]"));
            }
        }
    }
}

#[tokio::test]
async fn native_contextual_probability_legacy_offsets_and_score_only_sse_keep_selected_ids() {
    let (_root, router, canonical) = unicode_probability_fixture();
    for stream in [false, true] {
        let response = router.clone().oneshot(Request::post("/v1/completions").header(header::CONTENT_TYPE,"application/json").body(Body::from(json!({"model":"literal","prompt":[4],"max_tokens":3,"temperature":0,"stream":stream,"logprobs":2,"stream_options":{"include_usage":true}}).to_string())).unwrap()).await.unwrap();
        let status = response.status();
        let wire = String::from_utf8(
            to_bytes(response.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert_eq!(status, StatusCode::OK, "{wire}");
        let values = if stream {
            wire.lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|line| *line != "[DONE]")
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .collect::<Vec<_>>()
        } else {
            vec![serde_json::from_str::<Value>(&wire).unwrap()]
        };
        let mut text = String::new();
        let mut tokens = Vec::new();
        let mut offsets = Vec::new();
        let mut alternatives = Vec::new();
        for value in &values {
            if let Some(fragment) = value["choices"][0]["text"].as_str() {
                text.push_str(fragment);
            }
            if let Some(entries) = value["choices"][0]["logprobs"]["tokens"].as_array() {
                tokens.extend(entries.iter().map(|v| v.as_str().unwrap().to_owned()));
            }
            if let Some(entries) = value["choices"][0]["logprobs"]["text_offset"].as_array() {
                offsets.extend(entries.iter().map(|v| v.as_u64().unwrap()));
            }
            if let Some(entries) = value["choices"][0]["logprobs"]["top_logprobs"].as_array() {
                alternatives.extend(entries.iter().cloned());
            }
        }
        assert_eq!(text, canonical, "{wire}");
        assert_eq!(
            tokens,
            ["", "|é|", "�|"],
            "one score for every selected ID, including the first pending UTF8 piece: {wire}"
        );
        assert_eq!(
            offsets,
            [0, 0, 4],
            "offsets must follow committed bytes, not isolated-token decoding: {wire}"
        );
        assert_eq!(alternatives.len(), 3, "{wire}");
        for (index, alternative) in alternatives.iter().enumerate() {
            assert!(
                alternative.get(tokens[index].as_str()).is_some(),
                "selected alternative must use committed delta: {wire}"
            );
            let other = ["|<|p|a|d|>|", "|�|<|p|a|d|>|", "<|p|a|d|>|"][index];
            assert!(
                alternative.get(other).is_some(),
                "counterfactual must use the actual prefix: {wire}"
            );
        }
        if stream {
            assert_eq!(wire.matches("data: [DONE]").count(), 1);
        }
    }
}

#[tokio::test]
async fn native_legacy_pending_byte_collision_preserves_selected_score_buffered_and_sse() {
    let (root, _, _) = unicode_probability_fixture();
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    assert_eq!(vocab.remove("ÿ"), Some(json!(24)));
    assert!(vocab.insert("Â".into(), json!(24)).is_none()); // C2 and selected C3 both remain pending.
    let width = vocab.len();
    std::fs::write(&path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let model = root.path().join("model.onnx.textproto");
    let source = std::fs::read_to_string(&model).unwrap();
    let mut values = String::new();
    for row in 0..width {
        let selected = if row == 22 { 23 } else { 22 };
        for col in 0..width {
            // Finite alternative score, negligible but nonzero mass. The
            // selected CDF rounds to one, so sampling retains the intended ID.
            values.push_str(if col == selected {
                " float_data: 14"
            } else if col == 24 {
                " float_data: -86"
            } else {
                " float_data: -1000"
            });
        }
    }
    assert_eq!(
        source
            .lines()
            .filter(|line| line.contains("initializer {name:\"literal_transition\""))
            .count(),
        1
    );
    let source = source.lines().map(|line| if line.contains("initializer {name:\"literal_transition\"") {
        format!("  initializer {{name:\"literal_transition\" dims:{width} dims:{width} data_type:1 {values}}}")
    } else { line.to_owned() }).collect::<Vec<_>>().join("\n");
    std::fs::write(model, source).unwrap();
    let router = load_router(root.path());
    for stream in [false, true] {
        for chat in [false, true] {
            let mut body = json!({"model":"literal","max_tokens":2,"temperature":1,"samplers":["temperature"],"seed":1,"stream":stream});
            let endpoint = if chat {
                body["messages"] = json!([{"role":"user","content":"hello"}]);
                body["logprobs"] = json!(true);
                body["top_logprobs"] = json!(2);
                "/v1/chat/completions"
            } else {
                body["prompt"] = json!([4]);
                body["logprobs"] = json!(2);
                "/v1/completions"
            };
            let response = router
                .clone()
                .oneshot(
                    Request::post(endpoint)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let wire = String::from_utf8(
                to_bytes(response.into_body(), 1024 * 1024)
                    .await
                    .unwrap()
                    .to_vec(),
            )
            .unwrap();
            assert_eq!(status, StatusCode::OK, "{wire}");
            let frames = if stream {
                assert_eq!(wire.matches("data: [DONE]").count(), 1);
                wire.lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|line| *line != "[DONE]")
                    .map(|line| serde_json::from_str::<Value>(line).unwrap())
                    .collect::<Vec<_>>()
            } else {
                vec![serde_json::from_str::<Value>(&wire).unwrap()]
            };
            if chat {
                let rows = frames
                    .iter()
                    .filter_map(|frame| frame["choices"][0]["logprobs"]["content"].as_array())
                    .flatten()
                    .collect::<Vec<_>>();
                assert_eq!(rows.len(), 2, "{wire}");
                assert_eq!(rows[0]["token"], "", "{wire}");
                let top = rows[0]["top_logprobs"].as_array().unwrap();
                assert_eq!(
                    top.len(),
                    2,
                    "Chat must preserve separate candidate IDs: {wire}"
                );
                assert!(top.iter().all(|row| row["token"] == ""), "{wire}");
                assert_eq!(top[0]["logprob"], rows[0]["logprob"], "{wire}");
                assert_eq!(top[0]["logprob"].as_f64(), Some(0.0), "{wire}");
                assert_eq!(top[1]["logprob"].as_f64(), Some(-100.0), "{wire}");
            } else {
                let scores = frames
                    .iter()
                    .filter_map(|frame| {
                        frame["choices"][0]["logprobs"]["token_logprobs"].as_array()
                    })
                    .flatten()
                    .collect::<Vec<_>>();
                let tokens = frames
                    .iter()
                    .filter_map(|frame| frame["choices"][0]["logprobs"]["tokens"].as_array())
                    .flatten()
                    .collect::<Vec<_>>();
                let tops = frames
                    .iter()
                    .filter_map(|frame| frame["choices"][0]["logprobs"]["top_logprobs"].as_array())
                    .flatten()
                    .collect::<Vec<_>>();
                assert_eq!(tokens, [&json!(""), &json!("|é|")], "{wire}");
                assert_eq!(scores.len(), 2, "{wire}");
                assert_eq!(tops.len(), 2, "{wire}");
                assert_eq!(
                    tops[0].as_object().unwrap().len(),
                    1,
                    "two lead IDs collapse to one Legacy key: {wire}"
                );
                for index in 0..2 {
                    assert_eq!(
                        &tops[index][tokens[index].as_str().unwrap()],
                        scores[index],
                        "selected key must retain selected score: {wire}"
                    );
                    assert_eq!(scores[index].as_f64(), Some(0.0), "{wire}");
                }
            }
        }
    }
}
