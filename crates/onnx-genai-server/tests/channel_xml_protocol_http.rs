//! Actual Native inference acceptance. Run only after registry activation on
//! the final source revision; these definitions are not runtime evidence.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_metadata::tool_protocol::channel_xml as wire;
use onnx_genai_server::{AppState, ServerConfig, app};
use serde_json::{Value, json};
use std::path::Path;
use tower::ServiceExt;
#[allow(dead_code)]
mod decoder {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_literal_decoder.rs"
    ));
}
fn fixture(good: &str, bad: &str) -> (tempfile::TempDir, axum::Router) {
    fixture_contract(good, bad, false)
}
fn fixture_contract(
    good: &str,
    bad: &str,
    context_limited: bool,
) -> (tempfile::TempDir, axum::Router) {
    let (root, router, _) = fixture_contract_with_gate(good, bad, context_limited, None);
    (root, router)
}
fn fixture_contract_with_gate(
    good: &str,
    bad: &str,
    context_limited: bool,
    gate: Option<onnx_genai_engine::test_support::NativeStreamTestGate>,
) -> (
    tempfile::TempDir,
    axum::Router,
    std::sync::Arc<onnx_genai_engine::execution_metrics::ExecutionMetrics>,
) {
    let root = tempfile::tempdir().unwrap();
    decoder::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        false,
    );
    let path = root.path().join("tokenizer.json");
    let mut tok: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tok["decoder"]["decoders"][2]["content"] = json!(good);
    tok["decoder"]["decoders"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type":"Replace","pattern":{"String":"@bad@"},"content":bad}));
    let vocab = tok["model"]["vocab"].as_object_mut().unwrap();
    let framing = [
        "<|im_start|>",
        "<|im_end|>",
        "<|channel_start|>",
        "<|channel_end|>",
        "<|content|>",
        wire::ASSISTANT_OPEN,
        wire::ANALYSIS_OPEN,
        wire::FINAL_OPEN,
        wire::TOOLS_OPEN,
    ];
    for (index, text) in framing.into_iter().enumerate() {
        let id = (index + 10) as u64;
        let old = vocab
            .iter()
            .find_map(|(key, value)| (value.as_u64() == Some(id)).then(|| key.clone()))
            .unwrap();
        vocab.remove(&old);
        vocab.insert(text.into(), json!(id));
    }
    tok["pre_tokenizer"] = json!({"type":"WhitespaceSplit"});
    tok["post_processor"] = Value::Null;
    std::fs::write(path, serde_json::to_vec(&tok).unwrap()).unwrap();
    std::fs::write(
        root.path().join("chat_template.jinja"),
        format!("{}{}", wire::ASSISTANT_OPEN, wire::ANALYSIS_OPEN),
    )
    .unwrap();
    let path = root.path().join("inference_metadata.yaml");
    let mut meta: serde_yaml::Value =
        serde_yaml::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    meta["schema_version"] = serde_yaml::Value::String("v1.3".into());
    meta["package"]["tool_protocol"] =
        serde_yaml::to_value(json!({"identity":"channel-xml","version":"v1"})).unwrap();
    meta["package"]["tokenizer"]["special_tokens"]["eos_token_id"] =
        serde_yaml::to_value(vec![3_u32]).unwrap();
    if context_limited {
        let tokenizer =
            onnx_genai_model_io::Tokenizer::from_file(root.path().join("tokenizer.json")).unwrap();
        let prompt = format!("{}{}", wire::ASSISTANT_OPEN, wire::ANALYSIS_OPEN);
        let ids = tokenizer
            .encode_with_options(
                &prompt,
                onnx_genai_model_io::TokenizationOptions {
                    add_special: true,
                    parse_special: true,
                },
            )
            .unwrap();
        assert!(!ids.is_empty());
        meta["model"]["max_sequence_length"] = serde_yaml::to_value(ids.len() + 1).unwrap();
    }
    std::fs::write(path, serde_yaml::to_string(&meta).unwrap()).unwrap();
    let metrics =
        std::sync::Arc::new(onnx_genai_engine::execution_metrics::ExecutionMetrics::default());
    let state = AppState::load_with_config(
        root.path(),
        Some("channel".into()),
        ServerConfig {
            execution_metrics: metrics.clone(),
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            }
            .with_native_stream_test_gate(gate),
            ..Default::default()
        },
    )
    .unwrap();
    (root, app(state), metrics)
}
fn body(stream: bool) -> Value {
    json!({"model":"channel","messages":[{"role":"user","content":"hello"}],"max_tokens":1,"temperature":0,"ignore_eos":true,"stream":stream,"tool_choice":"required","parallel_tool_calls":false,"logit_bias":{"22":1000,"23":1100,"3":-1000},"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"v":{"const":1}},"required":["v"],"additionalProperties":false}}}]})
}
async fn request(router: axum::Router, body: Value) -> (StatusCode, String) {
    request_to(router, "/v1/chat/completions", body).await
}
async fn request_to(router: axum::Router, path: &str, body: Value) -> (StatusCode, String) {
    let response = router
        .oneshot(
            Request::post(path)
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
fn events(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}
#[tokio::test]
async fn native_channel_xml_buffered_and_sse_mask_bad_arguments_preserve_real_id_and_retry() {
    let good = format!(
        "thought{}{}answer{}{}<toolcalls><call id=\"from_model\"><name>lookup</name><arguments>{{\"v\":1}}</arguments></call></toolcalls>{}",
        wire::CHANNEL_END,
        wire::FINAL_OPEN,
        wire::CHANNEL_END,
        wire::TOOLS_OPEN,
        wire::CHANNEL_END
    );
    let bad = good.replace("\"v\":1", "\"v\":2");
    let (_root, router) = fixture(&good, &bad);
    for stream in [false, true] {
        for invalid in [false, true, false] {
            let mut input = body(stream);
            if invalid {
                input["tools"][0]["function"]["parameters"] = json!({"type":"invalid-schema"});
            }
            let (status, text) = request(router.clone(), input).await;
            if invalid {
                assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
                assert!(!text.contains("data:"));
                continue;
            }
            assert_eq!(status, StatusCode::OK, "{text}");
            if !stream {
                let value: Value = serde_json::from_str(&text).unwrap();
                let message = &value["choices"][0]["message"];
                assert_eq!(message["content"], "answer");
                assert_eq!(message["reasoning_content"], "thought");
                assert_eq!(value["choices"][0]["finish_reason"], "length");
                assert_eq!(message["tool_calls"][0]["id"], "from_model");
                assert_eq!(
                    serde_json::from_str::<Value>(
                        message["tool_calls"][0]["function"]["arguments"]
                            .as_str()
                            .unwrap()
                    )
                    .unwrap(),
                    json!({"v":1})
                );
            } else {
                let chunks = events(&text);
                let mut content = String::new();
                let mut reasoning = String::new();
                let mut args = String::new();
                let mut id = String::new();
                let mut name = String::new();
                for chunk in &chunks {
                    let d = &chunk["choices"][0]["delta"];
                    if let Some(s) = d["content"].as_str() {
                        content.push_str(s);
                    }
                    if let Some(s) = d["reasoning_content"].as_str() {
                        reasoning.push_str(s);
                    }
                    for call in d["tool_calls"].as_array().into_iter().flatten() {
                        if let Some(s) = call["id"].as_str() {
                            id.push_str(s);
                        }
                        if let Some(s) = call["function"]["name"].as_str() {
                            name.push_str(s);
                        }
                        if let Some(s) = call["function"]["arguments"].as_str() {
                            args.push_str(s);
                        }
                    }
                }
                assert_eq!(content, "answer");
                assert_eq!(reasoning, "thought");
                assert_eq!(id, "from_model");
                assert_eq!(name, "lookup");
                assert_eq!(
                    serde_json::from_str::<Value>(&args).unwrap(),
                    json!({"v":1})
                );
                assert!(text.contains("[DONE]"));
                assert!(
                    chunks
                        .iter()
                        .any(|chunk| chunk["choices"][0]["finish_reason"] == "length")
                );
            }
        }
    }
}
#[tokio::test]
async fn native_channel_xml_final_markup_is_content_and_structured_final_beats_tools() {
    for (final_text, structured) in [("show <toolcalls></toolcalls>", false), ("{\"v\":1}", true)] {
        let good = format!(
            "thought{}{}{}{}",
            wire::CHANNEL_END,
            wire::FINAL_OPEN,
            final_text,
            wire::CHANNEL_END
        );
        let bad = if structured {
            good.replace("\"v\":1", "\"v\":2")
        } else {
            // Plain text is a viable unfinished analysis channel at Length.
            // Give the higher-biased candidate an actually forbidden tools
            // channel so canonical masking must select the final-content token.
            format!(
                "{}{}<toolcalls><call id=\"disabled\"><name>lookup</name><arguments>{{\"v\":1}}</arguments></call></toolcalls>{}",
                wire::CHANNEL_END,
                wire::TOOLS_OPEN,
                wire::CHANNEL_END
            )
        };
        let (_root, router) = fixture(&good, &bad);
        for stream in [false, true] {
            let mut input = body(stream);
            input["tool_choice"] = json!("none");
            if structured {
                input["tool_choice"] = json!("required");
                input["response_format"] = json!({"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object","properties":{"v":{"const":1}},"required":["v"],"additionalProperties":false}}});
            }
            let (status, text) = request(router.clone(), input).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            if stream {
                let chunks = events(&text);
                let content = chunks
                    .iter()
                    .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
                    .collect::<String>();
                assert_eq!(content, final_text);
                assert!(
                    chunks
                        .iter()
                        .all(|chunk| chunk["choices"][0]["delta"]["tool_calls"].is_null())
                );
            } else {
                let value: Value = serde_json::from_str(&text).unwrap();
                assert_eq!(value["choices"][0]["message"]["content"], final_text);
                assert!(value["choices"][0]["message"]["tool_calls"].is_null());
            }
        }
    }
}

#[tokio::test]
async fn native_channel_xml_responses_and_messages_consume_typed_channels_without_reparsing() {
    let good = format!(
        "thought{}{}answer{}{}<toolcalls><call id=\"from_model\"><name>lookup</name><arguments>{{\"v\":1}}</arguments></call></toolcalls>{}",
        wire::CHANNEL_END,
        wire::FINAL_OPEN,
        wire::CHANNEL_END,
        wire::TOOLS_OPEN,
        wire::CHANNEL_END
    );
    let bad = good.replace("\"v\":1", "\"v\":2");
    let (_root, router) = fixture(&good, &bad);
    for path in ["/v1/responses", "/v1/messages"] {
        for stream in [false, true] {
            let mut input = body(stream);
            let parameters = input["tools"][0]["function"]["parameters"].clone();
            if path == "/v1/responses" {
                input.as_object_mut().unwrap().remove("messages");
                input.as_object_mut().unwrap().remove("max_tokens");
                input["input"] = json!("hello");
                input["max_output_tokens"] = json!(1);
                input["tools"] =
                    json!([{"type":"function","name":"lookup","parameters":parameters}]);
            } else {
                input["tools"] = json!([{"name":"lookup","input_schema":parameters}]);
                input["tool_choice"] = json!({"type":"any","disable_parallel_tool_use":true});
            }
            let (status, text) = request_to(router.clone(), path, input).await;
            assert_eq!(status, StatusCode::OK, "{path}: {text}");
            if !stream {
                let output: Value = serde_json::from_str(&text).unwrap();
                if path == "/v1/responses" {
                    let call = output["output"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|item| item["type"] == "function_call")
                        .unwrap();
                    assert_eq!(output["status"], "incomplete");
                    assert_eq!(call["status"], "completed");
                    assert_eq!(call["call_id"], "from_model");
                    assert_eq!(call["name"], "lookup");
                    assert_eq!(
                        serde_json::from_str::<Value>(call["arguments"].as_str().unwrap()).unwrap(),
                        json!({"v":1})
                    );
                    assert!(
                        output["output"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|item| item["type"] == "message"
                                && item["content"][0]["text"] == "answer")
                    );
                } else {
                    let content = output["content"].as_array().unwrap();
                    let call = content
                        .iter()
                        .find(|item| item["type"] == "tool_use")
                        .unwrap();
                    assert_eq!(output["stop_reason"], "max_tokens");
                    assert_eq!(call["id"], "from_model");
                    assert_eq!(call["name"], "lookup");
                    assert_eq!(call["input"], json!({"v":1}));
                    assert!(
                        content
                            .iter()
                            .any(|item| item["type"] == "text" && item["text"] == "answer")
                    );
                }
            } else {
                let chunks = events(&text);
                let mut args = String::new();
                for event in &chunks {
                    if event["type"] == "response.function_call_arguments.delta" {
                        args.push_str(event["delta"].as_str().unwrap());
                    } else if event["type"] == "content_block_delta"
                        && event["delta"]["type"] == "input_json_delta"
                    {
                        args.push_str(event["delta"]["partial_json"].as_str().unwrap());
                    }
                }
                assert_eq!(
                    serde_json::from_str::<Value>(&args).unwrap(),
                    json!({"v":1}),
                    "{path}: {text}"
                );
                assert!(text.contains("from_model"));
                assert!(text.contains("answer"));
                assert!(text.contains("thought"));
            }
        }
    }
}

#[tokio::test]
async fn native_channel_generation_limit_after_inner_or_outer_close_preserves_final_admission_across_transports()
 {
    let inner = format!(
        "{}{}<toolcalls><call id=\"from_model\"><name>lookup</name><arguments>{{\"v\":1}}</arguments></call>",
        wire::CHANNEL_END,
        wire::TOOLS_OPEN
    );
    let outer = format!("</toolcalls>{}", wire::CHANNEL_END);
    for closed in [false, true] {
        let good = if closed {
            format!("{inner}{outer}")
        } else {
            inner.clone()
        };
        let bad = good.replace("\"v\":1", "\"v\":2");
        let (_root, router) = fixture_contract(&good, &bad, true);
        for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
            for stream in [false, true] {
                let mut input = body(stream);
                input["max_tokens"] = json!(1);
                let parameters = input["tools"][0]["function"]["parameters"].clone();
                if path == "/v1/responses" {
                    input.as_object_mut().unwrap().remove("messages");
                    input.as_object_mut().unwrap().remove("max_tokens");
                    input["input"] = json!("hello");
                    input["max_output_tokens"] = json!(1);
                    input["tools"] =
                        json!([{"type":"function","name":"lookup","parameters":parameters}]);
                } else if path == "/v1/messages" {
                    input["tools"] = json!([{"name":"lookup","input_schema":parameters}]);
                    input["tool_choice"] = json!({"type":"any","disable_parallel_tool_use":true});
                }
                let (status, text) = request_to(router.clone(), path, input).await;
                assert_eq!(status, StatusCode::OK, "closed={closed} {path}: {text}");
                if !stream {
                    let value: Value = serde_json::from_str(&text).unwrap();
                    match path {
                        "/v1/chat/completions" => {
                            assert_eq!(value["choices"][0]["finish_reason"], "length");
                            assert_eq!(value["usage"]["completion_tokens"], 1);
                            assert_eq!(
                                value["choices"][0]["message"]["tool_calls"]
                                    .as_array()
                                    .map_or(0, Vec::len),
                                usize::from(closed)
                            );
                        }
                        "/v1/responses" => {
                            assert_eq!(value["status"], "incomplete");
                            assert_eq!(value["incomplete_details"]["reason"], "max_output_tokens");
                            let calls = value["output"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .filter(|item| item["type"] == "function_call")
                                .collect::<Vec<_>>();
                            assert_eq!(calls.len(), usize::from(closed));
                            assert!(calls.iter().all(|call| call["status"] == "completed"));
                        }
                        _ => {
                            assert_eq!(value["stop_reason"], "max_tokens");
                            assert_eq!(
                                value["content"]
                                    .as_array()
                                    .unwrap()
                                    .iter()
                                    .filter(|item| item["type"] == "tool_use")
                                    .count(),
                                usize::from(closed)
                            );
                        }
                    }
                } else {
                    let chunks = events(&text);
                    match path {
                        "/v1/chat/completions" => assert!(
                            chunks
                                .iter()
                                .any(|event| event["choices"][0]["finish_reason"] == "length")
                        ),
                        "/v1/responses" => {
                            assert!(
                                chunks
                                    .iter()
                                    .any(|event| event["type"] == "response.incomplete")
                            );
                            assert_eq!(
                                chunks
                                    .iter()
                                    .filter(|event| event["type"]
                                        == "response.function_call_arguments.done")
                                    .count(),
                                usize::from(closed)
                            );
                            let done = chunks
                                .iter()
                                .find(|event| event["type"] == "response.incomplete")
                                .unwrap();
                            assert!(
                                done["response"]["output"]
                                    .as_array()
                                    .unwrap()
                                    .iter()
                                    .filter(|item| item["type"] == "function_call")
                                    .all(|item| item["status"]
                                        == if closed { "completed" } else { "incomplete" })
                            );
                        }
                        _ => assert!(chunks.iter().any(|event| event["type"] == "message_delta"
                            && event["delta"]["stop_reason"] == "max_tokens")),
                    }
                    assert!(
                        !chunks.iter().any(|event| event["type"] == "error"),
                        "{text}"
                    );
                }
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_multiple_choices_keep_independent_reasoning_and_tool_parsers() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let good = format!(
        "thought{}{}answer{}{}<toolcalls><call id=\"from_model\"><name>lookup</name><arguments>{{\"v\":1}}</arguments></call></toolcalls>{}",
        wire::CHANNEL_END,
        wire::FINAL_OPEN,
        wire::CHANNEL_END,
        wire::TOOLS_OPEN,
        wire::CHANNEL_END
    );
    let bad = good.replace("\"v\":1", "\"v\":2");
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = forwards.clone();
    let gate = onnx_genai_engine::test_support::NativeStreamTestGate::new(move |count, _| {
        observed.fetch_add(count, Ordering::SeqCst);
    });
    let (_root, router, metrics) = fixture_contract_with_gate(&good, &bad, false, Some(gate));
    for stream in [false, true] {
        let before = forwards.load(Ordering::SeqCst);
        let execution_before = metrics.snapshot();
        let mut input = body(stream);
        input["n"] = json!(2);
        input["cache_prompt"] = json!(false);
        input["stream_options"] = json!({"include_usage":true});
        let (status, text) = request(router.clone(), input).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        let execution_after = metrics.snapshot();
        assert_eq!(
            execution_after.ordinary_forwards - execution_before.ordinary_forwards,
            2,
            "both cold one-token branches execute an actual Native provider forward"
        );
        assert_eq!(
            execution_after.predicted_tokens - execution_before.predicted_tokens,
            2
        );
        assert_eq!(
            forwards.load(Ordering::SeqCst) - before,
            if stream { 2 } else { 0 },
            "streaming-only batch hook is not a buffered execution witness"
        );
        if !stream {
            let value: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(value["choices"].as_array().unwrap().len(), 2);
            for (index, choice) in value["choices"].as_array().unwrap().iter().enumerate() {
                assert_eq!(choice["index"], index);
                assert_eq!(choice["message"]["content"], "answer");
                assert_eq!(choice["message"]["reasoning_content"], "thought");
                let call = &choice["message"]["tool_calls"][0];
                // Repeated IDs are genuinely emitted by the model; do not invent
                // IDs or execute a tool to manufacture independence evidence.
                assert_eq!(call["id"], "from_model");
                assert_eq!(call["function"]["name"], "lookup");
                assert_eq!(
                    serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap())
                        .unwrap(),
                    json!({"v":1})
                );
            }
        } else {
            let mut content = [String::new(), String::new()];
            let mut reasoning = [String::new(), String::new()];
            let mut args = [String::new(), String::new()];
            let mut ids = [String::new(), String::new()];
            let mut names = [String::new(), String::new()];
            let mut finished = [0, 0];
            for chunk in events(&text) {
                assert!(chunk["error"].is_null(), "{chunk}");
                if chunk.get("publication").is_some() {
                    assert!(
                        chunk["prompt_index"]
                            .as_u64()
                            .is_some_and(|index| index < 2)
                    );
                    continue;
                }
                for choice in chunk["choices"].as_array().unwrap() {
                    let index = usize::try_from(choice["index"].as_u64().unwrap()).unwrap();
                    assert!(index < 2);
                    let delta = &choice["delta"];
                    content[index].push_str(delta["content"].as_str().unwrap_or(""));
                    reasoning[index].push_str(delta["reasoning_content"].as_str().unwrap_or(""));
                    for call in delta["tool_calls"].as_array().into_iter().flatten() {
                        assert_eq!(
                            call["index"], 0,
                            "each choice owns its first tool-call index"
                        );
                        ids[index].push_str(call["id"].as_str().unwrap_or(""));
                        names[index].push_str(call["function"]["name"].as_str().unwrap_or(""));
                        args[index].push_str(call["function"]["arguments"].as_str().unwrap_or(""));
                    }
                    if !choice["finish_reason"].is_null() {
                        finished[index] += 1;
                    }
                }
            }
            for index in 0..2 {
                assert_eq!(content[index], "answer");
                assert_eq!(reasoning[index], "thought");
                assert_eq!(ids[index], "from_model");
                assert_eq!(names[index], "lookup");
                assert_eq!(
                    serde_json::from_str::<Value>(&args[index]).unwrap(),
                    json!({"v":1})
                );
                assert_eq!(finished[index], 1);
            }
            assert_eq!(text.matches("data: [DONE]").count(), 1);
        }
    }
}
