//! Actual native probability wire output preserves sparse original IDs.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use tower::ServiceExt;

fn package(no_zero: bool) -> (tempfile::TempDir, Vec<f32>, u32) {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/hosted_token_policy");
    let root = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(&source).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), root.path().join(entry.file_name())).unwrap();
    }
    let mut raw = vec![-20f32; 64];
    raw[40] = 5.;
    raw[63] = 9.;
    let vocab = if no_zero {
        raw[2] = 1.;
        json!({"[UNK]":2,"forty":40,"input":200})
    } else {
        raw[0] = 1.;
        raw[1] = -1.;
        raw[2] = -2.;
        raw[4] = 2.;
        raw[12] = 0.;
        json!({"[UNK]":0,"one":1,"two":2,"":4,"input":12,"forty":40})
    };
    let tokenizer = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":{"type":"Fuse"},"model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"}});
    std::fs::write(
        root.path().join("tokenizer.json"),
        serde_json::to_vec(&tokenizer).unwrap(),
    )
    .unwrap();
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    fn widen(value: &mut Value) {
        match value {
            Value::Array(values) => {
                for value in values {
                    widen(value);
                }
            }
            Value::Object(map) => {
                for value in map.values_mut() {
                    widen(value);
                }
            }
            value if *value == json!(32) => *value = json!(64),
            _ => {}
        }
    }
    widen(&mut metadata);
    metadata["package"]["tokenizer"]["vocab_size"] = json!(if no_zero { 201 } else { 41 });
    metadata["package"]["tokenizer"]["special_tokens"] =
        json!({"bos_token_id":2,"eos_token_id":[2]});
    let contract = metadata["pipeline"]["workflow"]["inputs"]["request.media"]["contract"].clone();
    metadata["pipeline"]["workflow"]["inputs"]["request.media"] = json!({"contract":contract,"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":raw});
    std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
    let path = root.path().join("negate.onnx.textproto");
    let graph = std::fs::read_to_string(&path).unwrap();
    assert!(graph.contains("dim_value: 32"));
    std::fs::write(path, graph.replace("dim_value: 32", "dim_value: 64")).unwrap();
    (root, raw, if no_zero { 200 } else { 12 })
}
async fn request(router: &axum::Router, path: &str, body: Value) -> (StatusCode, Vec<u8>) {
    let response = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        router.clone().oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        ),
    )
    .await
    .unwrap()
    .unwrap();
    let status = response.status();
    let bytes = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        to_bytes(response.into_body(), 1 << 20),
    )
    .await
    .unwrap()
    .unwrap();
    (status, bytes.to_vec())
}
async fn exercise(stream: bool) {
    for no_zero in [false, true] {
        let (root, raw, input_id) = package(no_zero);
        let router = app(AppState::load_with_config(
            root.path(),
            Some("sparse-native".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        let (status, bytes) = request(
            &router,
            "/tokenize",
            json!({"content":"input","add_special":false,"parse_special":false}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["tokens"],
            json!([input_id])
        );
        let (status, bytes) = request(&router, "/detokenize", json!({"tokens":[input_id]})).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["content"],
            "input"
        );
        for path in ["/completion", "/completions"] {
            for post in [false, true] {
                for empty in [false, true] {
                    if no_zero && empty {
                        continue;
                    }
                    let selected = if empty { 4 } else { 40 };
                    let text = if empty { "" } else { "forty" };
                    let mut body = json!({"prompt":[input_id],"n_predict":1,"temperature":0,"n_probs":64,"post_sampling_probs":post,"stream":stream,"return_tokens":true});
                    if empty {
                        body["logit_bias"] = json!({"4":100.0});
                    }
                    let (status, bytes) = request(&router, path, body).await;
                    assert_eq!(
                        status,
                        StatusCode::OK,
                        "no_zero={no_zero} post={post} stream={stream}: {}",
                        String::from_utf8_lossy(&bytes)
                    );
                    let values = if stream {
                        String::from_utf8(bytes.clone())
                            .unwrap()
                            .lines()
                            .filter_map(|line| line.strip_prefix("data: "))
                            .filter(|data| *data != "[DONE]")
                            .map(|data| serde_json::from_str::<Value>(data).unwrap())
                            .collect::<Vec<_>>()
                    } else {
                        vec![serde_json::from_slice::<Value>(&bytes).unwrap()]
                    };
                    assert!(!values.is_empty());
                    assert!(
                        values.iter().all(|value| value.get("error").is_none()),
                        "{values:?}"
                    );
                    assert_eq!(
                        values
                            .iter()
                            .filter_map(|value| value["content"].as_str())
                            .collect::<String>(),
                        text,
                        "{values:?}"
                    );
                    let tokens = values
                        .iter()
                        .filter_map(|value| value["tokens"].as_array())
                        .flatten()
                        .filter_map(Value::as_u64)
                        .collect::<Vec<_>>();
                    assert_eq!(tokens, vec![selected as u64], "{values:?}");
                    let reports = values
                        .iter()
                        .filter_map(|value| value["completion_probabilities"].as_array())
                        .flatten()
                        .collect::<Vec<_>>();
                    assert!(
                        !reports.is_empty(),
                        "empty pieces still publish actual probability events: {values:?}"
                    );
                    for report in reports {
                        assert_eq!(report["id"], selected);
                        assert_eq!(report["token"], text);
                        assert_eq!(report["bytes"], json!(text.as_bytes()));
                        let score = report[if post { "prob" } else { "logprob" }]
                            .as_f64()
                            .unwrap();
                        if post {
                            assert_eq!(score, 1.0);
                        } else {
                            let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                            let logsum = max
                                + raw
                                    .iter()
                                    .map(|value| ((*value as f64) - max).exp())
                                    .sum::<f64>()
                                    .ln();
                            let expected = raw[selected as usize] as f64 - logsum;
                            assert!(
                                (score - expected).abs() < 1e-4,
                                "raw physical hole63 mass must remain: {score} vs {expected}"
                            );
                        }
                        let top = report[if post { "top_probs" } else { "top_logprobs" }]
                            .as_array()
                            .unwrap();
                        assert_eq!(
                            top.len(),
                            if post {
                                1
                            } else if no_zero {
                                2
                            } else {
                                6
                            }
                        );
                        let mut ids = Vec::new();
                        for alternative in top {
                            let id = alternative["id"].as_u64().unwrap() as u32;
                            assert!(
                                if no_zero {
                                    [2, 40].contains(&id)
                                } else {
                                    [0, 1, 2, 4, 12, 40].contains(&id)
                                },
                                "fabricated hole/input-only ID: {alternative}"
                            );
                            assert!(!ids.contains(&id));
                            ids.push(id);
                            if id == 40 {
                                assert_eq!(alternative["token"], "forty");
                                assert_eq!(alternative["bytes"], json!(b"forty"));
                            }
                            if id == 4 {
                                assert_eq!(alternative["token"], "");
                                assert_eq!(alternative["bytes"], json!([]));
                            }
                        }
                        assert!(ids.contains(&selected));
                        assert!(!ids.contains(&63));
                        assert!(!ids.contains(&200));
                        if !post && !no_zero {
                            assert!(ids.contains(&4));
                        }
                    }
                }
            }
        }
    }
}
#[tokio::test]
async fn native_completion_sparse_probabilities_buffered_preserve_ids_empty_pieces_and_model_mass()
{
    exercise(false).await;
}
#[tokio::test]
async fn native_completion_sparse_probabilities_sse_preserve_ids_empty_pieces_and_model_mass() {
    exercise(true).await;
}

fn raw_logprob(raw: &[f32], id: usize) -> f64 {
    let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let normalizer = max
        + raw
            .iter()
            .map(|&v| (f64::from(v) - max).exp())
            .sum::<f64>()
            .ln();
    f64::from(raw[id]) - normalizer
}
fn assert_raw_score(value: &Value, expected: f64) {
    let actual = value.as_f64().unwrap();
    assert!(
        actual.is_finite() && (actual - expected).abs() < 1e-4,
        "raw model score {actual} != {expected}"
    );
    assert!(
        actual < -1.,
        "temperature0/bias sampling point mass must not replace model score"
    );
}
async fn exercise_openai_model_scores(stream: bool) {
    let (root, raw, _) = package(false);
    let router = app(AppState::load_with_config(
        root.path(),
        Some("oai-model-native".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());
    // Token1 has low actual model logit -1. The unmodified width64 model also
    // assigns mass to physical hole63=9, which must stay in normalization.
    assert!(raw[1] < raw[40] && raw[40] < raw[63]);
    let selected = raw_logprob(&raw, 1);
    let alternative = raw_logprob(&raw, 40);
    for chat in [true, false] {
        let mut body = json!({"model":"oai-model-native","max_tokens":1,"temperature":0,
            "logit_bias":{"1":1000},"stream":stream,"stream_options":{"include_usage":true}});
        let path = if chat {
            body["messages"] = json!([{"role":"user","content":"input"}]);
            body["logprobs"] = json!(true);
            body["top_logprobs"] = json!(6);
            "/v1/chat/completions"
        } else {
            body["prompt"] = json!("input");
            body["logprobs"] = json!(5);
            "/v1/completions"
        };
        let (status, bytes) = request(&router, path, body).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{path}: {}",
            String::from_utf8_lossy(&bytes)
        );
        let events = if stream {
            String::from_utf8(bytes)
                .unwrap()
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|line| *line != "[DONE]")
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .collect::<Vec<_>>()
        } else {
            vec![serde_json::from_slice::<Value>(&bytes).unwrap()]
        };
        assert!(!events.is_empty());
        assert!(
            events.iter().all(|v| v.get("error").is_none()),
            "{events:?}"
        );
        let text = events
            .iter()
            .filter_map(|v| {
                if chat {
                    v["choices"][0][if stream { "delta" } else { "message" }]["content"].as_str()
                } else {
                    v["choices"][0]["text"].as_str()
                }
            })
            .collect::<String>();
        assert_eq!(text, "one", "{path}: {events:?}");
        if chat {
            let records = events
                .iter()
                .filter_map(|v| v["choices"][0]["logprobs"]["content"].as_array())
                .flatten()
                .collect::<Vec<_>>();
            assert_eq!(records.len(), 1, "{events:?}");
            let record = records[0];
            assert_eq!(record["token"], "one");
            assert_eq!(record["bytes"], json!(b"one"));
            assert_raw_score(&record["logprob"], selected);
            let top = record["top_logprobs"].as_array().unwrap();
            assert_eq!(top.len(), 6);
            let forty = top.iter().find(|v| v["token"] == "forty").unwrap();
            assert_raw_score(&forty["logprob"], alternative);
            let one = top.iter().find(|v| v["token"] == "one").unwrap();
            assert_raw_score(&one["logprob"], selected);
        } else {
            let records = events
                .iter()
                .filter_map(|v| v["choices"][0].get("logprobs"))
                .filter(|v| v.is_object())
                .collect::<Vec<_>>();
            assert_eq!(records.len(), 1, "{events:?}");
            let record = records[0];
            assert_eq!(record["tokens"], json!(["one"]));
            assert_eq!(record["token_logprobs"].as_array().unwrap().len(), 1);
            assert_raw_score(&record["token_logprobs"][0], selected);
            let top = record["top_logprobs"][0].as_object().unwrap();
            assert_eq!(top.len(), 5);
            assert_raw_score(&top["forty"], alternative);
            assert_raw_score(&top["one"], selected);
        }
    }
}
#[tokio::test]
async fn openai_chat_and_legacy_native_temperature_zero_bias_report_raw_model_probs_buffered() {
    exercise_openai_model_scores(false).await;
}
#[tokio::test]
async fn openai_chat_and_legacy_native_temperature_zero_bias_report_raw_model_probs_sse() {
    exercise_openai_model_scores(true).await;
}

async fn exercise_responses_model_scores(stream: bool) {
    let (root, raw, _) = package(false);
    let router = app(AppState::load_with_config(
        root.path(),
        Some("oai-model-native".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());

    let body = json!({"model":"oai-model-native","input":"input","max_output_tokens":1,
        "temperature":0,"logit_bias":{"1":1000},"stream":stream,
        "include":["message.output_text.logprobs"],"top_logprobs":6});
    // A projected stop domain has no token-domain receipt yet. Reject before
    // generation, then exercise a healthy request on the same loaded worker.
    let mut unsupported = body.clone();
    unsupported["stop"] = json!(["never"]);
    let (status, bytes) = request(&router, "/v1/responses", unsupported).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(String::from_utf8_lossy(&bytes).contains("per-token final-domain"));
    let (status, bytes) = request(&router, "/v1/responses", body).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let events = if stream {
        String::from_utf8(bytes)
            .unwrap()
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|line| *line != "[DONE]")
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>()
    } else {
        vec![serde_json::from_slice::<Value>(&bytes).unwrap()]
    };
    assert!(!events.is_empty());
    assert!(
        events
            .iter()
            .all(|v| v.get("error").is_none_or(Value::is_null)),
        "{events:?}"
    );
    let response = if stream {
        let terminal = events
            .iter()
            .find(|v| {
                matches!(
                    v["type"].as_str(),
                    Some("response.completed" | "response.incomplete")
                )
            })
            .expect("terminal response");
        let deltas = events
            .iter()
            .filter(|v| v["type"] == "response.output_text.delta")
            .collect::<Vec<_>>();
        assert_eq!(
            deltas
                .iter()
                .filter_map(|v| v["delta"].as_str())
                .collect::<String>(),
            "one"
        );
        let scores = deltas
            .iter()
            .flat_map(|v| v["logprobs"].as_array().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(scores.len(), 1);
        assert_eq!(scores[0]["token"], "one");
        assert_raw_score(&scores[0]["logprob"], raw_logprob(&raw, 1));
        assert!(
            scores[0].get("bytes").is_none(),
            "event schema does not carry bytes"
        );
        let done = events
            .iter()
            .find(|v| v["type"] == "response.output_text.done")
            .unwrap();
        assert_eq!(done["logprobs"].as_array().unwrap().len(), 1);
        assert_raw_score(&done["logprobs"][0]["logprob"], raw_logprob(&raw, 1));
        &terminal["response"]
    } else {
        &events[0]
    };
    let message = response["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["type"] == "message")
        .unwrap();
    let part = &message["content"][0];
    assert_eq!(part["type"], "output_text");
    assert_eq!(part["text"], "one");
    let records = part["logprobs"].as_array().unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["token"], "one");
    assert_eq!(records[0]["bytes"], json!(b"one"));
    assert_raw_score(&records[0]["logprob"], raw_logprob(&raw, 1));
    let top = records[0]["top_logprobs"].as_array().unwrap();
    assert_eq!(top.len(), 6);
    assert_raw_score(
        &top.iter().find(|v| v["token"] == "forty").unwrap()["logprob"],
        raw_logprob(&raw, 40),
    );
    assert_raw_score(
        &top.iter().find(|v| v["token"] == "one").unwrap()["logprob"],
        raw_logprob(&raw, 1),
    );
}
#[tokio::test]
async fn responses_native_standard_logprob_include_buffered_and_cold_refusal_retry() {
    exercise_responses_model_scores(false).await;
}
#[tokio::test]
async fn responses_native_standard_logprob_include_sse_and_cold_refusal_retry() {
    exercise_responses_model_scores(true).await;
}

// Distinguish actual special-token suppression from the independent EOS stop
// policy. Every case runs a real Native graph, not a fabricated Chat response.
async fn exercise_responses_terminal_probability_text(stream: bool) {
    for (registered, selected, expected_text, expected_samples, expected_status) in [
        (true, 2u32, "", 1usize, "completed"),
        (false, 2u32, "two", 1usize, "completed"),
        (true, 1u32, "", 2usize, "incomplete"),
    ] {
        let (root, raw, _) = package(false);
        if registered {
            let path = root.path().join("tokenizer.json");
            let mut tokenizer: Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let piece = if selected == 2 { "two" } else { "one" };
            assert_eq!(tokenizer["model"]["vocab"][piece], selected);
            tokenizer["added_tokens"] = json!([{
                "id":selected,"content":piece,"single_word":false,"lstrip":false,
                "rstrip":false,"normalized":false,"special":true
            }]);
            std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        }
        let router = app(AppState::load_with_config(
            root.path(),
            Some("eos-probability-native".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        let mut bias = serde_json::Map::new();
        bias.insert(selected.to_string(), json!(1000));
        let body = json!({"model":"eos-probability-native","input":"input",
            "max_output_tokens":2,"temperature":0,"logit_bias":bias,"stream":stream,
            "include":["message.output_text.logprobs"],"top_logprobs":6});
        let (status, bytes) = request(&router, "/v1/responses", body).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "special={registered} selected={selected}: {}",
            String::from_utf8_lossy(&bytes)
        );
        let events = if stream {
            String::from_utf8(bytes)
                .unwrap()
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|line| *line != "[DONE]")
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .collect::<Vec<_>>()
        } else {
            vec![serde_json::from_slice::<Value>(&bytes).unwrap()]
        };
        assert!(!events.is_empty());
        assert!(
            events
                .iter()
                .all(|event| event.get("error").is_none_or(Value::is_null)),
            "{events:?}"
        );
        let response = if stream {
            let deltas = events
                .iter()
                .filter(|event| event["type"] == "response.output_text.delta")
                .collect::<Vec<_>>();
            assert_eq!(deltas.len(), expected_samples, "{events:?}");
            for delta in deltas {
                assert_eq!(delta["delta"], expected_text);
                let records = delta["logprobs"].as_array().unwrap();
                assert_eq!(records.len(), 1);
                assert_eq!(records[0]["token"], expected_text);
                assert!(records[0].get("bytes").is_none());
                assert_raw_score(&records[0]["logprob"], raw_logprob(&raw, selected as usize));
            }
            let done = events
                .iter()
                .find(|event| event["type"] == "response.output_text.done")
                .unwrap();
            assert_eq!(done["text"], expected_text);
            assert_eq!(done["logprobs"].as_array().unwrap().len(), expected_samples);
            let terminal = events
                .iter()
                .filter(|event| {
                    matches!(
                        event["type"].as_str(),
                        Some("response.completed" | "response.incomplete")
                    )
                })
                .collect::<Vec<_>>();
            assert_eq!(terminal.len(), 1);
            terminal[0]["response"].clone()
        } else {
            events[0].clone()
        };
        assert_eq!(response["status"], expected_status);
        assert_eq!(response["usage"]["output_tokens"], expected_samples);
        let output = response["output"].as_array().unwrap();
        assert_eq!(
            output.len(),
            1,
            "score-bearing empty output remains an actual message"
        );
        let part = &output[0]["content"][0];
        assert_eq!(part["type"], "output_text");
        assert_eq!(part["text"], expected_text);
        let scores = part["logprobs"].as_array().unwrap();
        assert_eq!(scores.len(), expected_samples);
        for score in scores {
            assert_eq!(score["token"], expected_text);
            assert_eq!(score["bytes"], json!(expected_text.as_bytes()));
            assert_raw_score(&score["logprob"], raw_logprob(&raw, selected as usize));
        }
        // A non-special, non-EOS selection on the same loaded worker remains
        // visible and retains the unmodified physical-row Model denominator.
        let (status, healthy) = request(
            &router,
            "/v1/responses",
            json!({
                "model":"eos-probability-native","input":"input","max_output_tokens":1,
                "temperature":0,"logit_bias":{"40":1000},
                "include":["message.output_text.logprobs"],"top_logprobs":6
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&healthy)
        );
        let healthy: Value = serde_json::from_slice(&healthy).unwrap();
        assert_eq!(healthy["output"][0]["content"][0]["text"], "forty");
        assert_raw_score(
            &healthy["output"][0]["content"][0]["logprobs"][0]["logprob"],
            raw_logprob(&raw, 40),
        );
    }
}

#[tokio::test]
async fn responses_native_eos_and_special_tokens_keep_actual_empty_scores_buffered() {
    exercise_responses_terminal_probability_text(false).await;
}
#[tokio::test]
async fn responses_native_eos_and_special_tokens_keep_actual_empty_scores_sse() {
    exercise_responses_terminal_probability_text(true).await;
}
