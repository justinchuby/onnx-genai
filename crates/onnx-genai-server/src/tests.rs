#[cfg(feature = "native-backend")]
mod context_limit_errors {
    include!("tests_context_limit_errors.rs");
}

#[cfg(feature = "native-backend")]
mod systemone_sets {
    include!("tests_systemone_sets.rs");
}

#[cfg(feature = "native-backend")]
mod speech_sampling {
    include!("tests_speech_sampling.rs");
}

#[cfg(feature = "native-backend")]
mod speech_multipart {
    include!("tests_speech_multipart.rs");
}

use crate::{
    AppState, ParallelWorkerCount, ServerConfig,
    api::{
        ChatCompletionRequest, CompletionRequest, EmbeddingEncodingFormat, EmbeddingInput,
        EmbeddingRequest, EmbeddingResponse, EmbeddingUsage, EmbeddingVector,
    },
    app,
    driver::{DriverCommand, EngineDriver},
    models_config::ModelSpec,
    request_builder::build_generate_request,
    routes::{CompletionGeneration, collect_generation_result, prepare_completion},
    sse::StopBoundaryBuffer,
    sse::{content_chunk, done_chunk, tool_call_delta_chunks},
    types::{ChatMessageToolCall, ChatMessageToolCallFunction},
};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
#[cfg(feature = "native-backend")]
use onnx_genai_engine::EngineDecodeBackend;
use onnx_genai_engine::{Engine, EngineConfig};
use serde_json::{Value, json};
use std::{collections::BTreeMap, io::Cursor, path::PathBuf, sync::Arc, time::Duration};
use tokio::time::timeout;
use tower::ServiceExt;

fn tiny_state() -> AppState {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load fixture")
}

/// A real tokenizer registration, rather than nonexistent FIM role spellings.
fn tiny_fim_state() -> (tempfile::TempDir, AppState) {
    let scratch = tempfile::tempdir().unwrap();
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    copy_tree(&source, scratch.path());
    let path = scratch.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for (id, role) in [(29, "<PRE>"), (30, "<MID>"), (31, "<SUF>")] {
        tokenizer["model"]["vocab"]
            .as_object_mut()
            .unwrap()
            .remove(&format!("tok{id}"));
        tokenizer["model"]["vocab"][role] = json!(id);
        tokenizer["added_tokens"].as_array_mut().unwrap().push(json!({"id":id,"content":role,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}));
    }
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let config = onnx_genai_engine::FimConfig {
        prefix_token: "<PRE>".into(),
        middle_token: "<MID>".into(),
        suffix_token: "<SUF>".into(),
        extra_context_template: None,
        additional_stop_tokens: Vec::new(),
        format: onnx_genai_engine::InfillOrder::Psm,
    };
    let tokenizer =
        onnx_genai_model_io::Tokenizer::from_file(scratch.path().join("tokenizer.json")).unwrap();
    assert_eq!(
        tokenizer
            .encode_with_options(
                &config.format_prompt("hello", "world"),
                onnx_genai_model_io::TokenizationOptions {
                    add_special: false,
                    parse_special: true
                }
            )
            .unwrap(),
        vec![29, 4, 31, 5, 30]
    );
    let state = AppState::load_with_config(
        scratch.path(),
        Some("tiny-llm".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load registered FIM fixture")
    .with_default_fim_config(Some(config));
    (scratch, state)
}

async fn assert_fim_ok(response: axum::response::Response) -> axum::response::Response {
    if response.status() != StatusCode::OK {
        let status = response.status();
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        panic!(
            "FIM request returned {status}: {}",
            String::from_utf8_lossy(&body)
        );
    }
    response
}

#[tokio::test]
async fn raw_grammar_strip_wire_matches_native_and_ort_publication() {
    for backend in [
        onnx_genai_engine::EngineDecodeBackend::Native,
        onnx_genai_engine::EngineDecodeBackend::Ort,
    ] {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        copy_tree(&source, scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("tok22");
        vocab.insert(" \"A\" ".into(), json!(22));
        tokenizer["decoder"] = json!({"type":"Sequence","decoders":[
            {"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Strip","content":" ","start":1,"stop":1}
        ]});
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        std::fs::write(
            scratch.path().join("tokenizer_config.json"),
            json!({"chat_template":"{% for m in messages %}{{ m.content }} {% endfor %}"})
                .to_string(),
        )
        .unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("strip".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                engine_config: onnx_genai_engine::EngineConfig {
                    decode_backend: backend,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            let chat = path.ends_with("/chat/completions");
            for mode in 0..4 {
                for stream in [false, true] {
                    let mut body = if chat {
                        json!({"messages":[{"role":"user","content":"hello"}]})
                    } else {
                        json!({"prompt":"hello"})
                    };
                    if mode == 3 {
                        body["response_format"] = json!({"type":"json_schema","json_schema":{"name":"a","schema":{"const":"A"}}});
                    } else {
                        body["grammar"] = json!(if mode == 1 {
                            format!(
                                "%llguidance {{}}\nstart: {}",
                                serde_json::to_string(" \"A\" ").unwrap()
                            )
                        } else {
                            format!("root ::= {}", serde_json::to_string(" \"A\" ").unwrap())
                        });
                    }
                    if mode >= 2 {
                        body["grammar_lazy"] = json!(true);
                        body["grammar_triggers"] = json!([{"type":0,"token":22,"value":" \"A\" "}]);
                    }
                    body["max_tokens"] = json!(1);
                    body["temperature"] = json!(0);
                    body["logit_bias"] = json!({"22":1000});
                    body["stream"] = json!(stream);
                    let response = router
                        .clone()
                        .oneshot(
                            Request::post(path)
                                .header(header::CONTENT_TYPE, "application/json")
                                .body(Body::from(body.to_string()))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    let status = response.status();
                    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                    assert!(
                        status.is_success(),
                        "{backend:?} {path} mode={mode} stream={stream}: {}",
                        String::from_utf8_lossy(&bytes)
                    );
                    let content = if stream {
                        String::from_utf8_lossy(&bytes)
                            .lines()
                            .filter_map(|line| line.strip_prefix("data: "))
                            .filter(|data| *data != "[DONE]")
                            .map(|data| {
                                let event: Value = serde_json::from_str(data).unwrap();
                                assert!(event.get("error").is_none(), "{event}");
                                if path == "/completion" {
                                    event["content"].as_str().unwrap_or("").to_owned()
                                } else if chat {
                                    event["choices"][0]["delta"]["content"]
                                        .as_str()
                                        .unwrap_or("")
                                        .to_owned()
                                } else {
                                    event["choices"][0]["text"]
                                        .as_str()
                                        .unwrap_or("")
                                        .to_owned()
                                }
                            })
                            .collect::<String>()
                    } else {
                        let event: Value = serde_json::from_slice(&bytes).unwrap();
                        if path == "/completion" {
                            event["content"].as_str().unwrap().to_owned()
                        } else if chat {
                            event["choices"][0]["message"]["content"]
                                .as_str()
                                .unwrap()
                                .to_owned()
                        } else {
                            event["choices"][0]["text"].as_str().unwrap().to_owned()
                        }
                    };
                    assert_eq!(
                        content, "\"A\"",
                        "{backend:?} {path} mode={mode} stream={stream}"
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn json_object_domain_wire_matches_schema_wrappers_in_native_and_ort() {
    for backend in [
        onnx_genai_engine::EngineDecodeBackend::Native,
        onnx_genai_engine::EngineDecodeBackend::Ort,
    ] {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        copy_tree(&source, scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for (id, piece) in [
            (4, "{\"n\":1}"),
            (5, "7"),
            (22, "prefix{\"n\":1}"),
            (23, "prefix7"),
        ] {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(id))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            vocab.insert(piece.into(), json!(id));
        }
        tokenizer["decoder"] = json!({"type":"ByteFallback"});
        tokenizer["added_tokens"] = json!([{"id":3,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        std::fs::write(
            scratch.path().join("tokenizer_config.json"),
            json!({"chat_template":"{% for m in messages %}{{ m.content }} {% endfor %}"})
                .to_string(),
        )
        .unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("json-domain".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                engine_config: onnx_genai_engine::EngineConfig {
                    decode_backend: backend,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        let formats = [
            (json!({"json_schema":{}}), true),
            (json!({"response_format":{"type":"json_object"}}), true),
            (
                json!({"response_format":{"type":"json_object","schema":{}}}),
                true,
            ),
            (json!({"response_format":{"type":"json_schema"}}), true),
            (
                json!({"response_format":{"type":"json_schema","schema":{}}}),
                true,
            ),
            (
                json!({"response_format":{"type":"json_schema","json_schema":{"schema":{}}}}),
                true,
            ),
            (json!({"json_schema":true}), false),
            (
                json!({"response_format":{"type":"json_object","schema":{"const":7}}}),
                false,
            ),
            (
                json!({"response_format":{"type":"json_schema","schema":true}}),
                false,
            ),
            (
                json!({"response_format":{"type":"json_schema","json_schema":{"schema":{"const":7}}}}),
                false,
            ),
            (
                json!({"json_schema":{"const":7},"response_format":{"type":"json_object"}}),
                false,
            ),
            (
                json!({"json_schema":{"const":7},"response_format":{"type":"json_object","schema":{}}}),
                true,
            ),
            (
                json!({"json_schema":true,"response_format":{"type":"text"}}),
                false,
            ),
        ];
        for path in [
            "/completion",
            "/v1/completions",
            "/v1/chat/completions",
            "/v1/responses",
        ] {
            let responses = path == "/v1/responses";
            let chat = path.ends_with("/chat/completions");
            for (format, object) in &formats {
                for lazy in [false, true] {
                    for stream in [false, true] {
                        let mut body = if responses {
                            json!({"input":"hello"})
                        } else if chat {
                            json!({"messages":[{"role":"user","content":"hello"}]})
                        } else {
                            json!({"prompt":"hello"})
                        };
                        body.as_object_mut()
                            .unwrap()
                            .extend(format.as_object().unwrap().clone());
                        if responses
                            && let Some(mut format) =
                                body.as_object_mut().unwrap().remove("response_format")
                        {
                            if format["type"] == "json_schema"
                                && format.get("json_schema").is_some()
                            {
                                format = format["json_schema"].clone();
                                format["type"] = json!("json_schema");
                            }
                            body["text"] = json!({"format":format});
                        }
                        if responses {
                            body["max_output_tokens"] = json!(1);
                        } else {
                            body["max_tokens"] = json!(1);
                        }

                        body["temperature"] = json!(0);
                        body["stream"] = json!(stream);
                        body["logit_bias"] = if lazy {
                            if *object {
                                json!({"22":1000})
                            } else {
                                json!({"23":1000})
                            }
                        } else {
                            json!({"5":1000,"4":900})
                        };
                        if lazy {
                            body["grammar_lazy"] = json!(true);
                            body["grammar_triggers"] = json!([{"type":2,"value":"prefix(.)"}]);
                        }
                        let response = router
                            .clone()
                            .oneshot(
                                Request::post(path)
                                    .header(header::CONTENT_TYPE, "application/json")
                                    .body(Body::from(body.to_string()))
                                    .unwrap(),
                            )
                            .await
                            .unwrap();
                        let status = response.status();
                        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                        assert_eq!(
                            status,
                            StatusCode::OK,
                            "{backend:?} {path}: {body}: {}",
                            String::from_utf8_lossy(&bytes)
                        );
                        let expected = format!(
                            "{}{}",
                            if lazy { "prefix" } else { "" },
                            if *object { "{\"n\":1}" } else { "7" }
                        );
                        if stream {
                            let events = sse_json_events(&bytes);
                            assert!(
                                events.iter().all(|event| event.get("error").is_none()),
                                "{backend:?} {path}: {events:?}"
                            );
                            let content = events
                                .iter()
                                .filter_map(|event| {
                                    if responses {
                                        if event["type"] == "response.output_text.delta" {
                                            event["delta"].as_str()
                                        } else {
                                            None
                                        }
                                    } else if path == "/completion" {
                                        event["content"].as_str()
                                    } else if chat {
                                        event["choices"][0]["delta"]["content"].as_str()
                                    } else {
                                        event["choices"][0]["text"].as_str()
                                    }
                                })
                                .collect::<String>();
                            assert_eq!(content, expected, "{backend:?} {path}: {body}");
                        } else {
                            let result: Value = serde_json::from_slice(&bytes).unwrap();
                            let content = if responses {
                                &result["output"][0]["content"][0]["text"]
                            } else if path == "/completion" {
                                &result["content"]
                            } else if chat {
                                &result["choices"][0]["message"]["content"]
                            } else {
                                &result["choices"][0]["text"]
                            };
                            assert_eq!(
                                content,
                                &json!(expected),
                                "{backend:?} {path}: {body}: {result}"
                            );
                        }
                    }
                }
            }
        }
        for schema in [
            json!({"json_schema":false}),
            json!({"response_format":{"type":"json_object","schema":false}}),
            json!({"response_format":{"type":"json_schema","schema":false}}),
            json!({"response_format":{"type":"json_schema","json_schema":{"schema":false}}}),
        ] {
            let mut body = json!({"messages":[{"role":"user","content":"hello"}],"stream":true,"max_tokens":1});
            body.as_object_mut()
                .unwrap()
                .extend(schema.as_object().unwrap().clone());
            let response = router
                .clone()
                .oneshot(
                    Request::post("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "{backend:?}: false schema must fail before SSE: {body}"
            );
            assert!(
                response
                    .headers()
                    .get(header::CONTENT_TYPE)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .starts_with("application/json")
            );
        }
        for lazy in [false, true] {
            let body = json!({"messages":[{"role":"assistant","content":"7"}],"continue_final_message":true,"response_format":{"type":"json_object"},"max_tokens":1,"temperature":0,"grammar_lazy":lazy,"grammar_triggers":if lazy {json!([{"type":2,"value":"prefix(.)"}])} else {json!([])},"logit_bias":{"22":1000}});
            let response = router
                .clone()
                .oneshot(
                    Request::post("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            if lazy {
                assert_eq!(response.status(), StatusCode::OK);
                let result = json_body(response).await;
                assert_eq!(
                    result["choices"][0]["message"]["content"], "prefix{\"n\":1}",
                    "{result}"
                );
            } else {
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            }
        }
        for stream in [false, true] {
            let body = json!({"prompt":"hello","json_schema":{},"grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"prefix(.)"}],"max_tokens":1,"temperature":0,"logit_bias":{"23":1000},"stream":stream});
            let response = router
                .clone()
                .oneshot(
                    Request::post("/completion")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            if stream {
                let events = sse_json_events(&bytes);
                assert!(
                    events.iter().any(|event| event.get("error").is_some()),
                    "{events:?}"
                );
                assert!(
                    events
                        .iter()
                        .all(|event| event["content"].as_str().is_none_or(str::is_empty)),
                    "{events:?}"
                );
            } else {
                assert!(!status.is_success(), "{}", String::from_utf8_lossy(&bytes));
            }
        }
    }
}

#[tokio::test]
async fn lazy_json_wire_validates_raw_triggers_before_final_token_publication() {
    for backend in [
        onnx_genai_engine::EngineDecodeBackend::Native,
        onnx_genai_engine::EngineDecodeBackend::Ort,
    ] {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        copy_tree(&source, scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for (id, piece) in [
            (22, "prefix{\"n\":"),
            (23, "{\"n\":1}"),
            (24, "1}"),
            (25, "2}"),
            (26, "prefix{\"n\":2}"),
        ] {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(id))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            vocab.insert(piece.into(), json!(id));
        }
        tokenizer["decoder"] = json!({"type":"ByteFallback"});
        tokenizer["added_tokens"] = json!([{"id":3,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        std::fs::write(
            scratch.path().join("tokenizer_config.json"),
            json!({"chat_template":"{% for m in messages %}{{ m.content }} {% endfor %}"})
                .to_string(),
        )
        .unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("lazy-json".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                engine_config: onnx_genai_engine::EngineConfig {
                    decode_backend: backend,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            let chat = path.ends_with("/chat/completions");
            for schema in [false, true] {
                for kind in [0, 1, 2, 3] {
                    for stream in [false, true] {
                        let pattern = kind >= 2;
                        let trigger = match kind {
                            0 => json!({"type":0,"token":23,"value":"{\"n\":1}"}),
                            1 => json!({"type":1,"value":"{\"n\":1}"}),
                            2 => json!({"type":2,"value":"prefix(\\{)"}),
                            _ => json!({"type":3,"value":"prefix(\\{)\"n\":"}),
                        };
                        let mut body = if chat {
                            json!({"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"not-json"}],"continue_final_message":true})
                        } else {
                            json!({"prompt":"hello"})
                        };
                        body["response_format"] = if schema {
                            json!({"type":"json_schema","json_schema":{"name":"n","schema":{"const":{"n":1}}}})
                        } else {
                            json!({"type":"json_object"})
                        };
                        if path == "/completion" && schema {
                            let schema = body["response_format"]["json_schema"]["schema"].clone();
                            body.as_object_mut().unwrap().remove("response_format");
                            body["json_schema"] = schema;
                        }
                        body["grammar_lazy"] = json!(true);
                        body["grammar_triggers"] = json!([trigger]);
                        body["preserved_tokens"] = json!(["{\"n\":1}"]);
                        body["logit_bias"] = if pattern {
                            json!({"22":1000,"25":700,"24":500,"3":900})
                        } else {
                            json!({"23":1000,"25":700,"24":500,"3":900})
                        };
                        body["temperature"] = json!(0);
                        body["max_tokens"] = json!(4);
                        body["stream"] = json!(stream);
                        let response = router
                            .clone()
                            .oneshot(
                                Request::post(path)
                                    .header(header::CONTENT_TYPE, "application/json")
                                    .body(Body::from(body.to_string()))
                                    .unwrap(),
                            )
                            .await
                            .unwrap();
                        let status = response.status();
                        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                        let expected = format!(
                            "{}{{\"n\":{}}}",
                            if pattern { "prefix" } else { "" },
                            if schema || !pattern { 1 } else { 2 }
                        );
                        assert_eq!(
                            status,
                            StatusCode::OK,
                            "{backend:?} {path}: {}",
                            String::from_utf8_lossy(&bytes)
                        );
                        if stream {
                            let events = sse_json_events(&bytes);
                            assert!(
                                events.iter().all(|event| event.get("error").is_none()),
                                "{backend:?} {path}: {events:?}"
                            );
                            let content = events
                                .iter()
                                .filter_map(|event| {
                                    if path == "/completion" {
                                        event["content"].as_str()
                                    } else if chat {
                                        event["choices"][0]["delta"]["content"].as_str()
                                    } else {
                                        event["choices"][0]["text"].as_str()
                                    }
                                })
                                .collect::<String>();
                            assert_eq!(content, expected, "{backend:?} {path}");
                        } else {
                            let result: Value = serde_json::from_slice(&bytes).unwrap();
                            let content = if path == "/completion" {
                                &result["content"]
                            } else if chat {
                                &result["choices"][0]["message"]["content"]
                            } else {
                                &result["choices"][0]["text"]
                            };
                            assert_eq!(content, &json!(expected), "{backend:?} {path}: {result}");
                        }
                    }
                }
            }
        }
        for extra in [
            json!({"response_format":{"type":"json_schema","json_schema":{"name":"bad","schema":{"type":42}}}}),
            json!({"ignore_eos":true}),
            json!({"grammar_triggers":[{"type":2,"value":"(?<=x)y"}]}),
        ] {
            let mut body = json!({"messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_object"},"grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"prefix(\\{)"}],"stream":true,"max_tokens":1});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let response = router
                .clone()
                .oneshot(
                    Request::post("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "{backend:?}: {body}"
            );
            assert!(
                response
                    .headers()
                    .get(header::CONTENT_TYPE)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .starts_with("application/json")
            );
        }
        // The only selected token triggers an invalid complete JSON value. No
        // subsequent mask call is available to catch it at the length limit.
        for stream in [false, true] {
            let body = json!({"prompt":"hello","response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"const":{"n":1}}}},"grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"prefix(\\{)"}],"max_tokens":1,"temperature":0,"logit_bias":{"26":1000},"stream":stream});
            let response = router
                .clone()
                .oneshot(
                    Request::post("/v1/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            if stream {
                let events = sse_json_events(&bytes);
                assert!(
                    events.iter().any(|event| event.get("error").is_some()),
                    "{events:?}"
                );
                assert!(
                    events.iter().all(|event| event["choices"][0]["text"]
                        .as_str()
                        .is_none_or(str::is_empty)),
                    "{events:?}"
                );
            } else {
                assert!(!status.is_success(), "{}", String::from_utf8_lossy(&bytes));
            }
            let mut retry = body.clone();
            retry["stream"] = json!(false);
            retry["grammar_triggers"] = json!([{"type":0,"token":23,"value":"{\"n\":1}"}]);
            retry["logit_bias"] = json!({"23":1000});
            let response = router
                .clone()
                .oneshot(
                    Request::post("/v1/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(retry.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "{backend:?}: retry after rejected selected trigger"
            );
            let result = json_body(response).await;
            assert_eq!(result["choices"][0]["text"], "{\"n\":1}", "{result}");
        }
    }
}

#[tokio::test]
async fn fused_trailing_strip_constrains_real_native_output_before_buffered_and_sse_publication() {
    async fn request(router: axum::Router, path: &str, body: Value) -> axum::response::Response {
        router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }
    let scratch = tempfile::tempdir().unwrap();
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    copy_tree(&source, scratch.path());
    let path = scratch.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    for (id, piece) in [(4, r#"{"ok":1}x"#), (5, r#"{"ok":2}x"#)] {
        let old = vocab
            .iter()
            .find(|(_, value)| value.as_u64() == Some(id))
            .unwrap()
            .0
            .clone();
        vocab.remove(&old);
        assert!(vocab.insert(piece.into(), json!(id)).is_none());
    }
    tokenizer["model"] = json!({"type":"BPE","vocab":tokenizer["model"]["vocab"],"merges":[],"unk_token":"<unk>","byte_fallback":true});
    tokenizer["decoder"] = json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},
        {"type":"Strip","content":"x","start":0,"stop":1}]});
    std::fs::write(&path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    std::fs::write(
        scratch.path().join("tokenizer_config.json"),
        r#"{"chat_template":"."}"#,
    )
    .unwrap();
    let router = app(AppState::load_with_config(
        scratch.path(),
        Some("tail-strip".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .unwrap());
    for stream in [false, true] {
        for logprobs in [false, true] {
            let response=request(router.clone(),"/v1/chat/completions",json!({
                "messages":[{"role":"user","content":"hello"}],"max_tokens":1,"temperature":0,
                "stream":stream,"logprobs":logprobs,"top_logprobs":if logprobs {json!(2)} else {Value::Null},
                "response_format":{"type":"json_schema","json_schema":{"name":"constant","schema":{"const":{"ok":1}}}},
                "logit_bias":{"3":150,"5":100,"4":90}
            })).await;
            let status = response.status();
            let content = if stream {
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                let events = sse_json_events(&bytes);
                assert_eq!(
                    status,
                    StatusCode::OK,
                    "{}",
                    String::from_utf8_lossy(&bytes)
                );
                assert!(
                    events.iter().all(|event| event.get("error").is_none()),
                    "{events:?}"
                );
                events
                    .iter()
                    .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                    .collect::<String>()
            } else {
                let body = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{body}");
                body["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            };
            assert_eq!(
                content, r#"{"ok":1}"#,
                "stream={stream}, logprobs={logprobs}"
            );
        }
    }
}

mod gbnf_wire {
    use super::*;

    #[test]
    fn gbnf_public_request_builders_reject_conflicting_controls() {
        let tokenizer = onnx_genai_model_io::Tokenizer::from_file(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        )
        .unwrap();
        for fields in [
            json!({"tool_choice":"required"}),
            json!({"response_format":{"type":"json_object"}}),
            json!({"ignore_eos":true}),
        ] {
            let mut body = json!({"messages":[{"role":"user","content":"hello"}], "grammar":"root ::= \"hello\""});
            body.as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            let error = build_generate_request(&request, &tokenizer).unwrap_err();
            assert!(format!("{error:#}").contains("grammar"), "{error:#}");
        }
        let options = onnx_genai_engine::GenerateOptions {
            constraint: Some(onnx_genai_engine::GenerateConstraint::Gbnf {
                activation: None,
                grammar: "root ::= \"hello\"".into(),
            }),
            ..Default::default()
        };
        let error = options.validate_processors(&tokenizer).unwrap_err();
        assert!(format!("{error:#}").contains("decoder"), "{error:#}");
    }

    #[test]
    fn lazy_wire_trigger_tags_are_typed_and_require_valid_fields() {
        for (wire, expected) in [
            (
                json!({"type":0,"value":"hello","token":4}),
                onnx_genai_engine::GrammarTrigger::Token(4),
            ),
            (
                json!({"type":1,"value":"hello"}),
                onnx_genai_engine::GrammarTrigger::Word("hello".into()),
            ),
            (
                json!({"type":2,"value":"(hello)"}),
                onnx_genai_engine::GrammarTrigger::Pattern("(hello)".into()),
            ),
            (
                json!({"type":3,"value":"hello"}),
                onnx_genai_engine::GrammarTrigger::PatternFull("hello".into()),
            ),
        ] {
            let request: ChatCompletionRequest = serde_json::from_value(
                json!({"messages":[],"grammar_lazy":true,"grammar_triggers":[wire]}),
            )
            .unwrap();
            assert_eq!(
                request.grammar_activation().unwrap().unwrap().triggers(),
                &[expected]
            );
        }
        for wire in [
            json!({"type":0,"value":"hello"}),
            json!({"type":0,"value":"hello","token":-1}),
            json!({"type":4,"value":"hello"}),
            json!({"type":"0","value":"hello","token":4}),
            json!({"type":1}),
        ] {
            assert!(
                serde_json::from_value::<ChatCompletionRequest>(
                    json!({"messages":[],"grammar_triggers":[wire]})
                )
                .is_err()
            );
        }
    }

    #[test]
    fn grammar_collation_is_explicit_and_has_a_stable_default() {
        for (value, expected) in [
            (json!(null), onnx_genai_engine::GrammarCollation::Libcxx),
            (json!("libcxx"), onnx_genai_engine::GrammarCollation::Libcxx),
            (
                json!("libstdcxx"),
                onnx_genai_engine::GrammarCollation::Libstdcxx,
            ),
        ] {
            let request:ChatCompletionRequest=serde_json::from_value(json!({"messages":[],"grammar_lazy":true,
                "grammar_trigger_collation":value,"grammar_triggers":[{"type":2,"value":"[[=a=]]"}]})).unwrap();
            assert_eq!(
                request.grammar_activation().unwrap().unwrap().collation(),
                expected
            );
        }
        let request: ChatCompletionRequest =
            serde_json::from_value(json!({"messages":[],"grammar_lazy":true,
            "grammar_triggers":[{"type":2,"value":"[[=a=]]"}]}))
            .unwrap();
        assert_eq!(
            request.grammar_activation().unwrap().unwrap().collation(),
            onnx_genai_engine::GrammarCollation::Libcxx
        );
    }

    #[tokio::test]
    async fn gbnf_wire_ort_preserves_raw_framing_and_validates_before_sse() {
        run(onnx_genai_engine::EngineDecodeBackend::Ort).await;
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn gbnf_wire_native_preserves_raw_framing_and_validates_before_sse() {
        run(onnx_genai_engine::EngineDecodeBackend::Native).await;
    }

    async fn run(backend: onnx_genai_engine::EngineDecodeBackend) {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        let tokenizer_path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value =
            serde_json::from_slice(&std::fs::read(&tokenizer_path).unwrap()).unwrap();
        tokenizer["decoder"] = json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false});
        tokenizer["added_tokens"] = json!([
            {"id":3,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":24,"content":"tok24","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":23,"content":"tok23","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
        ]);
        std::fs::write(tokenizer_path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        // Assistant prefill is already inside reasoning. GBNF must begin with
        // the generated closer, rather than consume prefill or see content-only bytes.
        std::fs::write(
            scratch.path().join("tokenizer_config.json"),
            json!({
                "chat_template":"{% for m in messages %}{{ m.content }} {% endfor %}anchor tok22",
                "response_template":{"start_anchor":"anchor","fields":{
                    "reasoning_content":{"open":"tok22","close":"tok23"},"content":{"close":"<eos>"}
                }}
            })
            .to_string(),
        )
        .unwrap();
        let state = AppState::load_with_config(
            scratch.path(),
            Some("gbnf-wire".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                engine_config: onnx_genai_engine::EngineConfig {
                    decode_backend: backend,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let router = app(state);
        let properties = json_body(
            router
                .clone()
                .oneshot(Request::get("/props").body(Body::empty()).unwrap())
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(
            properties["default_generation_settings"]["params"]["grammar_trigger_collation"],
            "libcxx"
        );
        assert_eq!(
            properties["nxrt_capabilities"]["grammar_trigger_collations"],
            json!(["libcxx", "libstdcxx"])
        );

        for path in ["/v1/chat/completions", "/v1/completions", "/completion"] {
            for raw_lark in [false, true] {
                for stream in [false, true] {
                    let chat = path == "/v1/chat/completions";
                    let mut body = if chat {
                        json!({"messages":[{"role":"user","content":"hello"}], "grammar":"root ::= <[23]> <[4]>", "logprobs":true})
                    } else {
                        json!({"prompt":"hello", "grammar":"root ::= <[4]>", "logprobs":1})
                    };
                    if raw_lark {
                        body["grammar"] = if chat {
                            json!("%llguidance {\"no_forcing\":true}\nstart: <[23]> <[4]>")
                        } else {
                            json!("%llguidance {\"no_forcing\":true}\nstart: <[4]>")
                        };
                    }
                    if path == "/completion" {
                        body.as_object_mut().unwrap().remove("logprobs");
                    }
                    body["grammar_lazy"] = json!(false);
                    body["grammar_triggers"] = json!([]);
                    body["preserved_tokens"] = json!([]);
                    body["stream"] = json!(stream);
                    body["max_tokens"] = json!(4);
                    body["temperature"] = json!(0);
                    let response = router
                        .clone()
                        .oneshot(
                            Request::post(path)
                                .header(header::CONTENT_TYPE, "application/json")
                                .body(Body::from(body.to_string()))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    let status = response.status();
                    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                    let text = std::str::from_utf8(&bytes).unwrap();
                    assert_eq!(
                        status,
                        StatusCode::OK,
                        "{backend:?} {path} stream={stream}: {text}"
                    );
                    if stream {
                        let events = sse_json_events(&bytes);
                        assert!(!events.is_empty(), "{text}");
                        assert!(
                            !events.iter().any(|event| event.get("error").is_some()),
                            "{text}"
                        );
                        let content = events
                            .iter()
                            .filter_map(|event| {
                                if path == "/completion" {
                                    event["content"].as_str()
                                } else if chat {
                                    event["choices"][0]["delta"]["content"].as_str()
                                } else {
                                    event["choices"][0]["text"].as_str()
                                }
                            })
                            .collect::<String>();
                        assert_eq!(content.trim(), "hello", "{path}: {text}");
                    } else {
                        let result: Value = serde_json::from_slice(&bytes).unwrap();
                        let content = if path == "/completion" {
                            &result["content"]
                        } else if chat {
                            &result["choices"][0]["message"]["content"]
                        } else {
                            &result["choices"][0]["text"]
                        };
                        assert_eq!(
                            content.as_str().unwrap().trim(),
                            "hello",
                            "{path}: {result}"
                        );
                    }
                }
            }
        }
        // Exercise all native trigger tags through real generation and SSE.
        // A large bias selects the unconstrained trigger; grammar alone then
        // selects the different successor and permits only a completed EOS.
        for collation in ["libcxx", "libstdcxx"] {
            for path in [
                "/completion",
                "/completions",
                "/v1/completions",
                "/v1/chat/completions",
                "/chat/completions",
            ] {
                let chat = path.ends_with("/chat/completions");
                let id = if chat { 23 } else { 4 };
                let word = if chat { "tok23" } else { "hello" };
                for kind in 0..=3 {
                    for stream in [false, true] {
                        let trigger = match kind {
                            0 => json!({"type":0,"value":word,"token":id}),
                            1 => json!({"type":1,"value":word}),
                            2 => {
                                json!({"type":2,"value":if chat { if collation=="libstdcxx" {"[[=T=]]ok([[.two.]][[=three=]])"} else {"tok([[.two.]][[=three=]])"} } else {if collation=="libstdcxx" {"[[.h.]]([[=E=]]llo)"} else {"[[.h.]]([[=e=]]llo)"}}})
                            }
                            _ => {
                                json!({"type":3,"value":if chat {if collation=="libstdcxx" {"[[=T=]]ok[[.two.]][[.three.]]"} else {"[[=t=]]ok[[.two.]][[.three.]]"}} else {if collation=="libstdcxx" {"[[=H=]]ello"} else {"[[.h.]]ello"}}})
                            }
                        };
                        let mut body = if chat {
                            json!({"messages":[{"role":"user","content":"hello"}],"grammar":"root ::= <[23]> <[4]> <[5]>","reasoning_budget_tokens":0})
                        } else {
                            json!({"prompt":"hello","grammar":"root ::= <[4]> <[5]>"})
                        };
                        body["grammar_lazy"] = json!(true);
                        body["grammar_trigger_collation"] = json!(collation);
                        body["grammar_triggers"] = json!([trigger]);
                        body["preserved_tokens"] = json!([word]);
                        body["logit_bias"] = json!({"4":100.0});
                        body["max_tokens"] = json!(4);
                        body["temperature"] = json!(0);
                        body["stream"] = json!(stream);
                        let response = router
                            .clone()
                            .oneshot(
                                Request::post(path)
                                    .header(header::CONTENT_TYPE, "application/json")
                                    .body(Body::from(body.to_string()))
                                    .unwrap(),
                            )
                            .await
                            .unwrap();
                        let status = response.status();
                        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                        let text = String::from_utf8_lossy(&bytes);
                        assert_eq!(
                            status,
                            StatusCode::OK,
                            "{backend:?} {path} lazy kind={kind} stream={stream}: {text}"
                        );
                        let content = if stream {
                            let events = sse_json_events(&bytes);
                            assert!(
                                !events.iter().any(|event| event.get("error").is_some()),
                                "{text}"
                            );
                            events
                                .iter()
                                .filter_map(|event| {
                                    if matches!(path, "/completion" | "/completions") {
                                        event["content"].as_str()
                                    } else if chat {
                                        event["choices"][0]["delta"]["content"].as_str()
                                    } else {
                                        event["choices"][0]["text"].as_str()
                                    }
                                })
                                .collect::<String>()
                        } else {
                            let value: Value = serde_json::from_slice(&bytes).unwrap();
                            if matches!(path, "/completion" | "/completions") {
                                value["content"].as_str()
                            } else if chat {
                                value["choices"][0]["message"]["content"].as_str()
                            } else {
                                value["choices"][0]["text"].as_str()
                            }
                            .unwrap()
                            .to_owned()
                        };
                        assert_eq!(
                            content.trim(),
                            "helloworld",
                            "{backend:?} {path} lazy kind={kind} stream={stream}: {text}"
                        );
                    }
                }
            }
        }
        // The pinned %llguidance branch is eager even with lazy flags; token
        // and pattern effects are deliberately ignored there, not reinterpreted.
        let response = router.clone().oneshot(Request::post("/completion")
            .header(header::CONTENT_TYPE,"application/json")
            .body(Body::from(json!({"prompt":"hello", "grammar":"%llguidance {\"no_forcing\":true}\nstart: <[4]> <[5]>",
                "grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"(?<=x)y"}],
                "max_tokens":4,"temperature":0,"logit_bias":{"4":100.0}}).to_string())).unwrap()).await.unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["content"],
            "helloworld"
        );
        for stream in [false, true] {
            let body = json!({"messages":[{"role":"user","content":"hello"}],
                "grammar":"root ::= <[4]> <[23]> <[5]>", "reasoning_budget_tokens":1,
                "max_tokens":4,"stream":stream,"logprobs":true,"temperature":0});
            let response = router
                .clone()
                .oneshot(
                    Request::post("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert_eq!(
                status,
                StatusCode::OK,
                "{}",
                String::from_utf8_lossy(&bytes)
            );
            if stream {
                let events = sse_json_events(&bytes);
                assert!(
                    !events.iter().any(|event| event.get("error").is_some()),
                    "{events:?}"
                );
                let reasoning = events
                    .iter()
                    .filter_map(|event| event["choices"][0]["delta"]["reasoning_content"].as_str())
                    .collect::<String>();
                let content = events
                    .iter()
                    .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                    .collect::<String>();
                assert_eq!(reasoning, "hello");
                assert_eq!(content, "world");
            } else {
                let result: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(
                    result["choices"][0]["message"]["reasoning_content"], "hello",
                    "{result}"
                );
                assert_eq!(
                    result["choices"][0]["message"]["content"], "world",
                    "{result}"
                );
            }
        }
        for path in ["/v1/chat/completions", "/v1/completions", "/completion"] {
            for preserved in [false, true] {
                for stream in [false, true] {
                    for logprobs in [false, true] {
                        let chat = path == "/v1/chat/completions";
                        let mut body = if chat {
                            json!({"messages":[{"role":"user","content":"hello"}],"grammar":"root ::= <[23]> <[24]>"})
                        } else {
                            json!({"prompt":"hello","grammar":"root ::= <[24]>"})
                        };
                        body["preserved_tokens"] = if preserved {
                            json!(["tok24", "tok24"])
                        } else {
                            json!([])
                        };
                        body["stream"] = json!(stream);
                        body["max_tokens"] = json!(4);
                        body["temperature"] = json!(0);
                        if logprobs {
                            if chat {
                                body["logprobs"] = json!(true);
                            } else if path == "/completion" {
                                body["n_probs"] = json!(2);
                            } else {
                                body["logprobs"] = json!(1);
                            }
                        }
                        let response = router
                            .clone()
                            .oneshot(
                                Request::post(path)
                                    .header(header::CONTENT_TYPE, "application/json")
                                    .body(Body::from(body.to_string()))
                                    .unwrap(),
                            )
                            .await
                            .unwrap();
                        let status = response.status();
                        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                        assert_eq!(
                            status,
                            StatusCode::OK,
                            "{backend:?} {path}: {}",
                            String::from_utf8_lossy(&bytes)
                        );
                        let content = if stream {
                            let events = sse_json_events(&bytes);
                            assert!(
                                !events.iter().any(|event| event.get("error").is_some()),
                                "{events:?}"
                            );
                            events
                                .iter()
                                .filter_map(|event| {
                                    if path == "/completion" {
                                        event["content"].as_str()
                                    } else if chat {
                                        event["choices"][0]["delta"]["content"].as_str()
                                    } else {
                                        event["choices"][0]["text"].as_str()
                                    }
                                })
                                .collect::<String>()
                        } else {
                            let result: Value = serde_json::from_slice(&bytes).unwrap();
                            if path == "/completion" {
                                result["content"].as_str()
                            } else if chat {
                                result["choices"][0]["message"]["content"].as_str()
                            } else {
                                result["choices"][0]["text"].as_str()
                            }
                            .unwrap_or_default()
                            .to_owned()
                        };
                        assert_eq!(
                            content,
                            if preserved { "tok24" } else { "" },
                            "{backend:?} {path} stream={stream} logprobs={logprobs}"
                        );
                    }
                }
            }
        }
        for post in [false, true] {
            for stream in [false, true] {
                let body = json!({"prompt":"hello", "n_predict":1, "temperature":0,
                    "n_probs":2, "post_sampling_probs":post, "stream":stream,
                    "logit_bias":{"5":1000.0}});
                let response = router
                    .clone()
                    .oneshot(
                        Request::post("/completion")
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                assert_eq!(
                    status,
                    StatusCode::OK,
                    "{}",
                    String::from_utf8_lossy(&bytes)
                );
                let value: Value = if stream {
                    let events = sse_json_events(&bytes);
                    assert!(
                        !events.iter().any(|event| event.get("error").is_some()),
                        "{events:?}"
                    );
                    events
                        .into_iter()
                        .find(|event| event.get("completion_probabilities").is_some())
                        .expect("stream token has probabilities")
                } else {
                    serde_json::from_slice(&bytes).unwrap()
                };
                let selected = &value["completion_probabilities"][0];
                assert_eq!(selected["id"], 5, "{value}");
                assert_eq!(selected["bytes"], json!(b"world"), "{value}");
                let score_key = if post { "prob" } else { "logprob" };
                let top_key = if post { "top_probs" } else { "top_logprobs" };
                let score = selected[score_key]
                    .as_f64()
                    .expect("finite selected probability");
                assert!(if post { score > 0.99 } else { score < -0.1 }, "{value}");
                let top = selected[top_key]
                    .as_array()
                    .expect("native top probabilities");
                assert!(!top.is_empty() && top.len() <= 2, "{value}");
                assert!(
                    top.iter()
                        .all(|token| token[score_key].is_number() && token["bytes"].is_array()),
                    "{value}"
                );
            }
        }
        let response=router.clone().oneshot(Request::post("/completion").header(header::CONTENT_TYPE,"application/json")
            .body(Body::from(json!({"prompt":"hello","n_predict":1,"temperature":0,"n_probs":2,"post_sampling_probs":true}).to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["completion_probabilities"][0]["prob"], 1.0, "{value}");
        let body = json!({"prompt":"hello","n_predict":1,"temperature":0,"n_probs":2,
            "stop":["world"],"logit_bias":{"5":1000.0}});
        let response = router
            .clone()
            .oneshot(
                Request::post("/completion")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["content"], "");
        assert_eq!(value["completion_probabilities"], json!([]));
        for fields in [
            json!({"n_probs":-1}),
            json!({"n_probs":"2"}),
            json!({"post_sampling_probs":1}),
        ] {
            let mut body = json!({"prompt":"hello","stream":true,"n_predict":1});
            body.as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let response = router
                .clone()
                .oneshot(
                    Request::post("/completion")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
        for fields in [
            json!({"grammar":"root ::= \"hello\"", "grammar_lazy":true}),
            json!({"grammar":"root ::= \"hello\"", "grammar_triggers":[{"type":0,"value":"hello"}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_lazy":true,"grammar_triggers":[{"type":0,"value":"absent","token":9999}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"(?<=x)y"}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_triggers":[{"type":1,"value":"hello"}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_triggers":[{"type":4,"value":"hello"}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"[[.missing.]]"}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"[[=missing=]]"}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"[[.a]]"}]}),
            json!({"grammar_trigger_collation":"unknown"}),
            json!({"grammar_trigger_collation":true}),
            json!({"grammar_trigger_collation":{"libcxx":null}}),
            json!({"response_format":{"type":"json_object"},"grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"(?<=x)y"}]}),
            json!({"grammar":"%llguidance {}\nstart: <[4]>", "grammar_lazy":true,"grammar_triggers":[{"type":1,"value":"hello"}]}),
            json!({"grammar":"root ::= \"hello\"", "ignore_eos":true}),
            json!({"grammar":"%llguidance {}\nstart: missing"}),
            json!({"grammar":"%llguidance {}\nstart: <[9999]>"}),
            json!({"grammar":"%llguidance {broken}\nstart: \"hello\""}),
            json!({"grammar":"root ::= missing"}),
            json!({"grammar":"root ::= [z-a]"}),
            json!({"grammar":"root ::= <[9999]>"}),
            json!({"grammar":"root ::= <unknown tokens>"}),
            json!({"grammar":"root ::= \"hello\"", "response_format":{"type":"json_object"}}),
            json!({"grammar":"root ::= \"hello\"", "tool_choice":"required"}),
        ] {
            for path in ["/v1/chat/completions", "/v1/completions", "/completion"] {
                let mut body = json!({"messages":[{"role":"user","content":"hello"}],"prompt":"hello","stream":true,"max_tokens":1});
                body.as_object_mut()
                    .unwrap()
                    .extend(fields.as_object().unwrap().clone());
                if path == "/v1/chat/completions" {
                    body.as_object_mut().unwrap().remove("prompt");
                } else {
                    body.as_object_mut().unwrap().remove("messages");
                }
                let response = router
                    .clone()
                    .oneshot(
                        Request::post(path)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                let result: Value = serde_json::from_slice(&bytes)
                    .expect("invalid grammar must fail before SSE headers");
                assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {result}");
                assert!(
                    result["error"]["message"].as_str().unwrap().contains(
                        if fields.get("tool_choice").is_some() {
                            "tool"
                        } else {
                            "grammar"
                        }
                    ),
                    "{path}: {result}"
                );
            }
        }
    }
}

fn tiny_state_with_debug() -> AppState {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            enable_debug_endpoints: true,
            ..ServerConfig::default()
        },
    )
    .expect("load fixture with debug")
}

fn resource_state(allow_runtime_override: bool) -> AppState {
    let model_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
    let engine_config = EngineConfig {
        allow_runtime_override,
        ..EngineConfig::default()
    };
    AppState::load_with_config(
        &model_dir,
        Some("tiny-mtp-full".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            enable_admin_endpoints: true,
            engine_config,
            ..ServerConfig::default()
        },
    )
    .expect("load resource API fixture")
}

fn sse_json_events(body: &[u8]) -> Vec<Value> {
    std::str::from_utf8(body)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}

fn sse_events_from_chunks(
    chunks: impl IntoIterator<Item = crate::sse::ChatCompletionChunk>,
) -> Vec<Value> {
    let body = chunks
        .into_iter()
        .map(|chunk| format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap()))
        .collect::<String>();
    sse_json_events(body.as_bytes())
}

fn test_tool_call(id: &str, name: &str, arguments: &str) -> ChatMessageToolCall {
    ChatMessageToolCall {
        id: id.to_string(),
        kind: "function".to_string(),
        function: ChatMessageToolCallFunction {
            name: name.to_string(),
            arguments: arguments.to_string(),
        },
    }
}

#[test]
fn tool_call_stream_deltas_emit_metadata_arguments_and_distinct_indices() {
    let calls = vec![
        test_tool_call("call_weather", "weather", r#"{"city":"Paris"}"#),
        test_tool_call("call_time", "time", r#"{"timezone":"UTC"}"#),
    ];
    let mut chunks = tool_call_delta_chunks("chatcmpl-test", 1, "test", calls.clone());
    chunks.push(done_chunk("chatcmpl-test", 1, "test", "tool_calls"));
    let events = sse_events_from_chunks(chunks);

    let tool_deltas = events
        .iter()
        .filter_map(|event| event["choices"][0]["delta"]["tool_calls"].as_array())
        .map(|calls| &calls[0])
        .collect::<Vec<_>>();
    let metadata = tool_deltas
        .iter()
        .filter(|call| call["function"]["name"].is_string())
        .collect::<Vec<_>>();
    assert_eq!(metadata.len(), calls.len());
    for (index, call) in calls.iter().enumerate() {
        assert_eq!(metadata[index]["index"], index);
        assert_eq!(metadata[index]["id"], call.id);
        assert_eq!(metadata[index]["type"], "function");
        assert_eq!(metadata[index]["function"]["name"], call.function.name);
        assert_eq!(metadata[index]["function"]["arguments"], "");
    }

    let mut arguments_by_index = BTreeMap::new();
    for call in tool_deltas
        .iter()
        .filter(|call| call["function"]["name"].is_null())
    {
        let index = call["index"].as_u64().unwrap() as usize;
        arguments_by_index
            .entry(index)
            .or_insert_with(String::new)
            .push_str(call["function"]["arguments"].as_str().unwrap());
        assert!(call.get("id").is_none());
        assert!(call.get("type").is_none());
    }
    for (index, call) in calls.iter().enumerate() {
        assert_eq!(arguments_by_index[&index], call.function.arguments);
    }
    assert_eq!(
        events.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );
}

#[test]
fn content_only_stream_deltas_remain_content_with_stop_finish_reason() {
    let events = sse_events_from_chunks([
        content_chunk(
            "chatcmpl-test",
            1,
            "test",
            "normal content".to_string(),
            None,
        ),
        done_chunk("chatcmpl-test", 1, "test", "stop"),
    ]);

    assert_eq!(
        events[0]["choices"][0]["delta"]["content"],
        "normal content"
    );
    assert!(events[0]["choices"][0]["delta"]["tool_calls"].is_null());
    assert_eq!(events[1]["choices"][0]["finish_reason"], "stop");
}

fn tiny_png_data_uri() -> String {
    png_data_uri(3, 4)
}

fn png_data_uri(width: u32, height: u32) -> String {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};

    let image = RgbImage::from_pixel(width, height, Rgb([64, 128, 255]));
    let mut png = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(image)
        .write_to(&mut png, ImageFormat::Png)
        .unwrap();
    format!(
        "data:image/png;base64,{}",
        STANDARD.encode(png.into_inner())
    )
}

fn tiny_wav_bytes() -> Vec<u8> {
    let samples = [0_i16; 1_280];
    let data_len = (samples.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&16_000_u32.to_le_bytes());
    wav.extend_from_slice(&32_000_u32.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

fn tiny_wav_base64() -> String {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    STANDARD.encode(tiny_wav_bytes())
}

fn multipart_audio_body(response_format: &str) -> (String, Vec<u8>) {
    multipart_audio_body_for_model("tiny-whisper", response_format)
}

fn multipart_audio_body_for_model(model: &str, response_format: &str) -> (String, Vec<u8>) {
    let boundary = "onnx-genai-audio-boundary";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n{response_format}\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"tiny.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&tiny_wav_bytes());
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (boundary.to_string(), body)
}

#[test]
fn multimodal_message_parses_text_and_data_image_parts() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "tiny-vlm",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What is shown?"},
                {"type": "image_url", "image_url": {"url": tiny_png_data_uri()}}
            ]
        }]
    }))
    .unwrap();

    assert_eq!(
        request.messages[0]
            .content
            .as_ref()
            .expect("content")
            .text(),
        "What is shown?"
    );
    assert_eq!(request.image_urls().len(), 1);
    assert!(request.image_urls()[0].starts_with("data:image/png;base64,"));
}

#[test]
fn multimodal_message_parses_base64_wav_input_audio_part() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "tiny-whisper",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Transcribe this"},
                {"type": "input_audio", "input_audio": {
                    "data": tiny_wav_base64(),
                    "format": "wav"
                }}
            ]
        }]
    }))
    .unwrap();

    assert_eq!(
        request.messages[0]
            .content
            .as_ref()
            .expect("content")
            .text(),
        "Transcribe this"
    );
    let audio = request.input_audio();
    assert_eq!(audio.len(), 1);
    assert_eq!(audio[0].format, "wav");
    assert!(!audio[0].data.is_empty());
}

#[test]
fn chat_sampling_controls_round_trip_into_generate_options() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "tiny-llm",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.8,
        "top_p": 0.9,
        "top_k": 40,
        "min_p": 0.1,
        "top_a": 0.2,
        "typ_p": 0.7,
        "repeat_penalty": 1.15,
        "frequency_penalty": 0.3,
        "presence_penalty": 0.4,
        "seed": 1234,
        "dry_multiplier": 0.5,
        "dry_base": 1.75,
        "dry_allowed_length": 3,
        "dry_sequence_breakers": ["hello world"],
        "dry_penalty_last_n": 7,
        "mirostat": 2,
        "mirostat_tau": 4.5,
        "mirostat_eta": 0.2,
        "xtc_probability": 0.6,
        "xtc_threshold": 0.15
    }))
    .unwrap();

    let options = build_generate_request(&request, &fixture_tokenizer())
        .unwrap()
        .options;
    assert_eq!(options.temperature, 0.8);
    assert_eq!(options.top_p, 0.9);
    assert_eq!(options.top_k, 40);
    assert_eq!(options.min_p, 0.1);
    assert_eq!(options.top_a, 0.2);
    assert_eq!(options.typical_p, 0.7);
    assert_eq!(options.repetition_penalty, 1.15);
    assert_eq!(options.frequency_penalty, 0.3);
    assert_eq!(options.presence_penalty, 0.4);
    assert!(!options.greedy);
    assert_eq!(options.seed, Some(1234));

    let dry = options.dry.expect("DRY enabled");
    assert_eq!(dry.multiplier, 0.5);
    assert_eq!(dry.base, 1.75);
    assert_eq!(dry.allowed_length, 3);
    assert_eq!(
        dry.sequence_breakers,
        vec![
            fixture_tokenizer()
                .inner()
                .encode("hello world", false)
                .unwrap()
                .get_ids()
                .to_vec()
        ]
    );

    assert_eq!(dry.window, Some(7));
    assert!(dry.sequence_breakers[0].len() > 1);

    let mirostat = options.mirostat.expect("Mirostat enabled");
    assert_eq!(mirostat.tau, 4.5);
    assert_eq!(mirostat.eta, 0.2);
    assert_eq!(mirostat.version, onnx_genai_engine::MirostatVersion::V2);

    let xtc = options.xtc.expect("XTC enabled");
    assert_eq!(xtc.probability, 0.6);
    assert_eq!(xtc.threshold, 0.15);
}

#[test]
fn chat_sampling_defaults_stay_greedy_while_seed_enables_sampling() {
    let request = |seed| {
        serde_json::from_value::<ChatCompletionRequest>(json!({
            "model": "tiny-llm",
            "messages": [{"role": "user", "content": "hello"}],
            "seed": seed
        }))
        .unwrap()
    };

    assert!(
        build_generate_request(&request(Value::Null), &fixture_tokenizer())
            .unwrap()
            .options
            .greedy
    );
    let seeded = build_generate_request(&request(json!(17)), &fixture_tokenizer())
        .unwrap()
        .options;
    assert!(!seeded.greedy);
    assert_eq!(seeded.seed, Some(17));
}

#[test]
fn transcription_json_response_has_llama_usage_and_openai_text() {
    let response = crate::types::TranscriptResponse::Done {
        text: "hello".into(),
        usage: crate::types::TranscriptTokenUsage {
            input_tokens: 3,
            output_tokens: 1,
            total_tokens: 4,
            input_tokens_details: crate::types::TranscriptInputTokenDetails {
                cached_tokens: 0,
                audio_frames: None,
            },
        },
    };
    assert_eq!(
        serde_json::to_value(response).unwrap(),
        json!({"type":"transcript.text.done","text":"hello","usage":{"type":"tokens","input_tokens":3,"output_tokens":1,"total_tokens":4,"input_tokens_details":{"cached_tokens":0}}})
    );
}

#[test]
fn embedding_request_accepts_openai_input_variants_and_defaults_to_float() {
    let single: EmbeddingRequest = serde_json::from_value(json!({
        "model": "embedder",
        "input": "hello"
    }))
    .unwrap();
    assert!(matches!(single.input, EmbeddingInput::String(_)));
    assert_eq!(single.encoding_format, EmbeddingEncodingFormat::Float);

    let strings: EmbeddingRequest = serde_json::from_value(json!({
        "model": "embedder",
        "input": ["hello", "world"],
        "encoding_format": "base64",
        "dimensions": 64
    }))
    .unwrap();
    assert!(matches!(strings.input, EmbeddingInput::Strings(_)));
    assert_eq!(strings.encoding_format, EmbeddingEncodingFormat::Base64);
    assert_eq!(strings.dimensions, Some(64));

    let tokens: EmbeddingRequest = serde_json::from_value(json!({
        "model": "embedder",
        "input": [[1, 2], [3, 4]]
    }))
    .unwrap();
    assert!(matches!(tokens.input, EmbeddingInput::TokenArrays(_)));

    assert!(
        serde_json::from_value::<EmbeddingRequest>(json!({
            "model": "embedder",
            "input": "hello",
            "encoding_format": "hex"
        }))
        .is_err()
    );
}

#[tokio::test]
async fn chat_logprobs_match_openai_shape_and_are_opt_in() {
    let router = app(tiny_state());
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 2,
                        "temperature": 0.0,
                        "logprobs": true,
                        "top_logprobs": 2
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    let content = body["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap();
    assert_eq!(
        content.len(),
        body["usage"]["completion_tokens"].as_u64().unwrap() as usize
    );
    for token in content {
        let token_text = token["token"].as_str().unwrap();
        let bytes = token["bytes"].as_array().unwrap();
        assert_eq!(
            bytes
                .iter()
                .map(|byte| byte.as_u64().unwrap() as u8)
                .collect::<Vec<_>>(),
            token_text.as_bytes()
        );
        assert!(token["logprob"].is_number());
        let top_logprobs = token["top_logprobs"].as_array().unwrap();
        assert!(top_logprobs.len() <= 2);
        for alternative in top_logprobs {
            let token_text = alternative["token"].as_str().unwrap();
            assert_eq!(
                alternative["bytes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|byte| byte.as_u64().unwrap() as u8)
                    .collect::<Vec<_>>(),
                token_text.as_bytes()
            );
        }
    }

    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 1,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert!(body["choices"][0]["logprobs"].is_null());
}

#[tokio::test]
async fn completion_logprobs_match_legacy_openai_shape() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "prompt": "hello",
                        "max_tokens": 3,
                        "temperature": 0.0,
                        "logprobs": 2
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    let logprobs = &body["choices"][0]["logprobs"];
    let tokens = logprobs["tokens"].as_array().unwrap();
    let token_logprobs = logprobs["token_logprobs"].as_array().unwrap();
    let top_logprobs = logprobs["top_logprobs"].as_array().unwrap();
    let offsets = logprobs["text_offset"].as_array().unwrap();
    assert_eq!(tokens.len(), 3);
    assert_eq!(token_logprobs.len(), tokens.len());
    assert_eq!(top_logprobs.len(), tokens.len());
    assert_eq!(offsets.len(), tokens.len());
    let mut expected_offset = 0;
    for index in 0..tokens.len() {
        assert_eq!(offsets[index].as_u64().unwrap() as usize, expected_offset);
        expected_offset += tokens[index].as_str().unwrap().len();
        assert!(top_logprobs[index].as_object().unwrap().len() <= 2);
    }
}

#[tokio::test]
async fn buffered_and_sse_routes_deliver_only_committed_workflow_publications() {
    let request = |stream| {
        Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": "tiny-llm",
                    "prompt": "hello",
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "stream": stream
                })
                .to_string(),
            ))
            .unwrap()
    };

    let buffered = app(tiny_state()).oneshot(request(false)).await.unwrap();
    assert_eq!(buffered.status(), StatusCode::OK);
    let buffered: Value =
        serde_json::from_slice(&to_bytes(buffered.into_body(), usize::MAX).await.unwrap()).unwrap();
    let publications = buffered["workflow_outputs"]
        .as_array()
        .expect("buffered route exposes committed workflow publications");
    assert!(!publications.is_empty());
    assert!(
        publications
            .iter()
            .all(|publication| publication["finality"] == "final"),
        "{publications:#?}"
    );

    let streamed = app(tiny_state()).oneshot(request(true)).await.unwrap();
    assert_eq!(streamed.status(), StatusCode::OK);
    let body = to_bytes(streamed.into_body(), usize::MAX).await.unwrap();
    let text = std::str::from_utf8(&body).unwrap();
    let streamed_publications = text
        .split("\n\n")
        .filter(|event| event.lines().any(|line| line == "event: workflow_output"))
        .map(|event| {
            let data = event
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .expect("workflow output event has data");
            serde_json::from_str::<Value>(data).expect("workflow output event is JSON")
        })
        .collect::<Vec<_>>();
    assert_eq!(streamed_publications.as_slice(), publications.as_slice());
}

#[tokio::test]
async fn streaming_chat_and_completion_chunks_include_logprobs() {
    let chat = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 2,
                        "temperature": 0.0,
                        "stream": true,
                        "logprobs": true,
                        "top_logprobs": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let events = sse_json_events(&to_bytes(chat.into_body(), usize::MAX).await.unwrap());
    let content_events = events
        .iter()
        .filter(|event| event["choices"][0]["delta"]["content"].is_string())
        .collect::<Vec<_>>();
    assert_eq!(content_events.len(), 2);
    for event in content_events {
        let record = &event["choices"][0]["logprobs"]["content"][0];
        // Probability text follows the live decoder, including boundary spaces.
        let text = event["choices"][0]["delta"]["content"].as_str().unwrap();
        assert_eq!(text, record["token"].as_str().unwrap());
        assert_eq!(record["bytes"], json!(text.as_bytes()));
        assert_eq!(record["top_logprobs"].as_array().unwrap().len(), 1);
        assert_eq!(record["top_logprobs"][0]["token"], record["token"]);
        assert_eq!(record["top_logprobs"][0]["logprob"], record["logprob"]);
    }

    let completion = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "prompt": "hello",
                        "max_tokens": 2,
                        "temperature": 0.0,
                        "stream": true,
                        "logprobs": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let events = sse_json_events(&to_bytes(completion.into_body(), usize::MAX).await.unwrap());
    let token_events = events
        .iter()
        .filter(|event| {
            !event["choices"][0]["text"]
                .as_str()
                .unwrap_or_default()
                .is_empty()
        })
        .collect::<Vec<_>>();
    assert_eq!(token_events.len(), 2);
    let mut offset = 0;
    for event in token_events {
        let logprobs = &event["choices"][0]["logprobs"];
        let text = event["choices"][0]["text"].as_str().unwrap();
        assert_eq!(logprobs["tokens"].as_array().unwrap().len(), 1);
        assert_eq!(logprobs["tokens"][0].as_str().unwrap(), text);
        assert_eq!(logprobs["token_logprobs"].as_array().unwrap().len(), 1);
        assert_eq!(logprobs["top_logprobs"].as_array().unwrap().len(), 1);
        assert_eq!(
            logprobs["top_logprobs"][0][text],
            logprobs["token_logprobs"][0]
        );
        assert_eq!(logprobs["text_offset"].as_array().unwrap().len(), 1);
        assert_eq!(logprobs["text_offset"][0], json!(offset));
        offset += text.len();
    }
}

#[tokio::test]
async fn accepted_streams_preserve_first_chunk_and_chat_protocol_order() {
    let chat = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 2,
                        "temperature": 0.0,
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(chat.status(), StatusCode::OK);
    let chat_events = sse_json_events(&to_bytes(chat.into_body(), usize::MAX).await.unwrap());
    assert_eq!(
        chat_events[0]["choices"][0]["delta"]["role"], "assistant",
        "the role chunk must remain first after admission"
    );
    assert_eq!(
        chat_events
            .iter()
            .filter(|event| event["choices"][0]["delta"]["content"].is_string())
            .count(),
        2,
        "the admission handshake must not consume the first content token"
    );

    let completion = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "prompt": "hello",
                        "max_tokens": 2,
                        "temperature": 0.0,
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(completion.status(), StatusCode::OK);
    let completion_events =
        sse_json_events(&to_bytes(completion.into_body(), usize::MAX).await.unwrap());
    assert_eq!(
        completion_events
            .iter()
            .filter(|event| {
                !event["choices"][0]["text"]
                    .as_str()
                    .unwrap_or_default()
                    .is_empty()
            })
            .count(),
        2,
        "the admission handshake must not consume the first completion token"
    );
}

#[tokio::test]
async fn logprobs_validation_enforces_openai_limits() {
    for body in [
        json!({
            "model": "tiny-llm",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 1,
            "top_logprobs": 1
        }),
        json!({
            "model": "tiny-llm",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 1,
            "logprobs": true,
            "top_logprobs": 21
        }),
    ] {
        let response = app(tiny_state())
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
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "prompt": "hello",
                        "max_tokens": 1,
                        "logprobs": 6
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn chat_sampling_controls_reject_invalid_ranges() {
    for (field, value) in [
        ("min_p", json!(1.1)),
        ("top_a", json!(-0.1)),
        ("typ_p", json!(1.1)),
        ("repeat_penalty", json!(0.0)),
        ("dry_base", json!(0.5)),
        ("mirostat", json!(3)),
        ("xtc_probability", json!(1.1)),
        ("xtc_threshold", json!(-0.1)),
    ] {
        let mut body = json!({
            "model": "tiny-llm",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 1
        });
        body[field] = value;
        let response = app(tiny_state())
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
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "{field} should be rejected"
        );
    }
}

#[test]
fn embedding_response_serializes_float_and_base64_vectors() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};

    let float = EmbeddingResponse {
        object: "list",
        data: vec![crate::api::EmbeddingData {
            object: "embedding",
            embedding: EmbeddingVector::from_floats(
                vec![1.0, -2.0],
                EmbeddingEncodingFormat::Float,
            ),
            index: 0,
        }],
        model: "embedder".to_string(),
        usage: EmbeddingUsage {
            prompt_tokens: 2,
            total_tokens: 2,
        },
    };
    let float = serde_json::to_value(float).unwrap();
    assert_eq!(float["object"], "list");
    assert_eq!(float["data"][0]["object"], "embedding");
    assert_eq!(float["data"][0]["embedding"], json!([1.0, -2.0]));
    assert_eq!(float["data"][0]["index"], 0);
    assert_eq!(float["model"], "embedder");
    assert_eq!(
        float["usage"],
        json!({"prompt_tokens": 2, "total_tokens": 2})
    );

    let base64 = EmbeddingVector::from_floats(vec![1.0, -2.0], EmbeddingEncodingFormat::Base64);
    let encoded = serde_json::to_value(base64).unwrap();
    let expected = STANDARD.encode(
        [1.0_f32, -2.0_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    );
    assert_eq!(encoded, expected);
}

#[tokio::test]
async fn embeddings_valid_inputs_fail_on_logits_only_model() {
    let router = app(tiny_state());
    for input in [
        json!("hello"),
        json!(["hello", "world"]),
        json!([[1, 2], [3, 4]]),
    ] {
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "tiny-llm",
                            "input": input,
                            "encoding_format": "base64"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        // tiny-llm is a logits-only model; the engine rejects embedding requests
        // with a descriptive error rather than NOT_IMPLEMENTED.
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("hidden-state output"),
            "{body}"
        );
    }

    for (body, message) in [
        (
            json!({"model": "tiny-llm", "input": []}),
            "embedding input array must not be empty",
        ),
        (
            json!({"model": "tiny-llm", "input": "hello", "dimensions": 0}),
            "dimensions must be greater than zero",
        ),
    ] {
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["message"], message);
    }
}

#[tokio::test]
async fn embeddings_success_path_returns_openai_compatible_response() {
    let model_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-mtp-full".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load tiny-mtp-full fixture");
    let router = app(state);

    // Single string input → one embedding entry
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-mtp-full",
                        "input": "hello"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(body["object"], "list");
    assert_eq!(body["model"], "tiny-mtp-full");
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 1);
    assert_eq!(data[0]["object"], "embedding");
    assert_eq!(data[0]["index"], 0);
    assert!(data[0]["embedding"].is_array());
    assert!(!data[0]["embedding"].as_array().unwrap().is_empty());
    let usage = &body["usage"];
    assert!(usage["prompt_tokens"].as_u64().unwrap() > 0);
    assert_eq!(usage["prompt_tokens"], usage["total_tokens"]);

    // Array of strings → one entry per input, indices in order, correct token count
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-mtp-full",
                        "input": ["hello", "world"]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[0]["index"], 0);
    assert_eq!(data[1]["index"], 1);

    // base64 encoding format → embedding is a string, not an array
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-mtp-full",
                        "input": "hello",
                        "encoding_format": "base64"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert!(body["data"][0]["embedding"].is_string());
}

#[tokio::test]
async fn transcription_multipart_against_non_audio_model_returns_501() {
    // Send the correct model name (tiny-llm) so routing succeeds, then the handler
    // returns 501 because tiny-llm declares no transcription capability.
    let (boundary, body) = multipart_audio_body_for_model("tiny-llm", "json");
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("What:"), "message: {message}");
    assert!(message.contains("How:"), "message: {message}");
    assert!(
        message.contains("audio input"),
        "the missing contract must be named: {message}"
    );
}

#[tokio::test]
async fn speech_endpoint_rejects_streaming_before_execution() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "input": "lyrics",
                        "instructions": "music description",
                        "response_format": "wav",
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("stream=true")
    );
}

#[tokio::test]
async fn speech_endpoint_rejects_unsupported_output_encoding() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "input": "lyrics",
                        "response_format": "mp3"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("response_format must be wav or pcm")
    );
}

#[tokio::test]
async fn non_speech_registry_entry_does_not_expose_speech_route() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "tiny-llm",
                        "input": "lyrics",
                        "instructions": "music",
                        "response_format": "wav",
                        "stream": false
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = String::from_utf8(body.to_vec()).expect("UTF-8");
    assert!(
        body.contains("compatible buffered PCM16 WAV output"),
        "{body}"
    );
}

fn speech_state() -> AppState {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/speech_wav");
    AppState::load_with_config(
        &model_dir,
        Some("speech-wav".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load speech fixture")
}

/// Raw `/v1/audio/speech` conformance against an ONNX-owned, self-contained
/// workflow package: a text prompt assembled by a generic text-assembly adapter
/// is synthesized into a buffered PCM16 WAV that honours the package's declared
/// `media` contract (audio/wav, two channels, 24 kHz, 16-bit). The runtime only
/// consumes canonical metadata fields, so this holds for any package that
/// declares the same contract.
#[tokio::test]
async fn speech_endpoint_synthesizes_buffered_pcm16_wav() {
    let response = app(speech_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "speech-wav",
                        "input": "hello world",
                        "instructions": "the quick brown fox",
                        "response_format": "wav",
                        "stream": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("audio/wav")
    );

    let wav = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert!(wav.len() > 44, "WAV must carry a header plus PCM samples");
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[12..16], b"fmt ");
    // Audio format tag 1 == PCM.
    assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1);
    // Channel count and sample rate come from the declared media contract.
    assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 2);
    assert_eq!(
        u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
        24000
    );
    // pcm_s16_le is 16-bit.
    assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16);
    assert_eq!(&wav[36..40], b"data");
}

/// The optional `max_output_units` budget is honoured against the package's
/// declared ceiling. The value is read from the canonical text-assembly
/// contract (`speech_processor.json`), not from any model-family default, so an
/// explicit in-range budget still renders a valid buffered WAV.
#[tokio::test]
async fn speech_endpoint_honors_explicit_max_output_units() {
    let response = app(speech_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "speech-wav",
                        "input": "hello world",
                        "instructions": "the quick brown fox",
                        "response_format": "wav",
                        "stream": false,
                        "max_output_units": 3
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("audio/wav")
    );
    let wav = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
}

/// The raw speech route fails closed when `max_output_units` falls outside the
/// canonical `[1, max_output_units]` budget declared by the package. Both the
/// zero and over-ceiling cases are rejected before any execution, and the error
/// names the declared ceiling generically (no model-specific constant).
#[tokio::test]
async fn speech_endpoint_rejects_out_of_range_max_output_units() {
    for units in [0_usize, 9999_usize] {
        let response = app(speech_state())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "speech-wav",
                            "input": "hello world",
                            "response_format": "wav",
                            "stream": false,
                            "max_output_units": units
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "max_output_units={units} must be rejected"
        );
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("max_output_units must be between 1 and"),
            "message: {}",
            body["error"]["message"]
        );
    }
}

/// The declared ceiling itself is exactly the inclusive upper bound: a request
/// for the full budget (64) renders a valid WAV, while the first value beyond it
/// (65) fails closed with an error that names the declared ceiling verbatim.
#[tokio::test]
async fn speech_endpoint_enforces_declared_max_output_units_ceiling() {
    // The package declares `max_output_units: 64`; 64 is admitted.
    let response = app(speech_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "speech-wav",
                        "input": "hello world",
                        "response_format": "wav",
                        "stream": false,
                        "max_output_units": 64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "the declared ceiling of 64 must be admitted"
    );
    let wav = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");

    // 65 is the first value beyond the ceiling and must be rejected.
    let response = app(speech_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "speech-wav",
                        "input": "hello world",
                        "response_format": "wav",
                        "stream": false,
                        "max_output_units": 65
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    let message = body["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("64"),
        "error must name the declared ceiling of 64: {message}"
    );
}

fn speech_state_from(fixture: &str, id: &str) -> AppState {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows")
        .join(fixture);
    AppState::load_with_config(
        &model_dir,
        Some(id.to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load speech fixture")
}

fn try_load_speech_fixture(fixture: &str, id: &str) -> anyhow::Result<AppState> {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows")
        .join(fixture);
    AppState::load_with_config(
        &model_dir,
        Some(id.to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
}

/// Admission and execution must bind the *exact* compatible output resolved at
/// load time, not merely "any" role: audio output. The mixed fixture declares
/// two role: audio outputs where the map-first key (`audio`) is an incompatible
/// raw float stream and only the second (`waveform`) is a compatible buffered
/// PCM16 WAV (mono, 16 kHz, 64 samples => 128 bytes of PCM). A correct binding
/// encodes `waveform`; the old "first role: audio" behaviour would have selected
/// the incompatible `audio` output instead.
#[tokio::test]
async fn speech_endpoint_encodes_resolved_output_not_map_first_role_audio() {
    let response = app(speech_state_from("speech_wav_mixed_audio", "speech-mixed"))
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "speech-mixed",
                        "input": "hello world",
                        "instructions": "the quick brown fox",
                        "response_format": "wav",
                        "stream": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("audio/wav")
    );
    let wav = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[12..16], b"fmt ");
    // The resolved `waveform` output is mono at 16 kHz; the incompatible,
    // map-first `audio` output would have been stereo at 24 kHz.
    assert_eq!(
        u16::from_le_bytes([wav[22], wav[23]]),
        1,
        "must encode the resolved mono waveform output, not the stereo audio output"
    );
    assert_eq!(
        u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
        16000,
        "must encode the resolved output's 16 kHz sample rate"
    );
    assert_eq!(&wav[36..40], b"data");
    // 64 samples * 1 channel * 2 bytes (pcm_s16_le) == 128 bytes of PCM data.
    assert_eq!(
        u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]),
        128,
        "must carry exactly the resolved mono output's PCM payload"
    );
}

/// Fail closed when more than one workflow output declares a compatible buffered
/// PCM16 WAV audio contract: the load cannot decide which output the speech
/// adapter binds to, so it rejects with a clear error naming both candidates.
#[test]
fn speech_load_rejects_ambiguous_audio_outputs() {
    let error = match try_load_speech_fixture("speech_wav_two_audio", "speech-two-audio") {
        Ok(_) => panic!("ambiguous compatible audio outputs must be rejected at load"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("exactly one is required to bind the speech text-assembly adapter"),
        "error must explain the ambiguity: {error}"
    );
}

/// Fail closed when more than one component implements the text-assembly
/// contract: the speech processor cannot be resolved unambiguously, so the load
/// rejects with a clear error.
#[test]
fn speech_load_rejects_multiple_text_assembly_adapters() {
    let error = match try_load_speech_fixture("speech_wav_two_adapters", "speech-two-adapters") {
        Ok(_) => panic!("multiple text-assembly adapters must be rejected at load"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("exactly one is required for speech synthesis"),
        "error must explain the adapter ambiguity: {error}"
    );
}

#[tokio::test]
#[ignore = "synthetic Whisper-contract smoke test; run explicitly for audio server validation"]
async fn audio_endpoints_route_through_tiny_whisper_pipeline() {
    let model_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-whisper");
    let router = app(AppState::load_with_config(
        &model_dir,
        Some("tiny-whisper".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load Whisper fixture"));

    let chat_response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-whisper",
                        "messages": [{
                            "role": "user",
                            "content": [{
                                "type": "input_audio",
                                "input_audio": {
                                    "data": tiny_wav_base64(),
                                    "format": "wav"
                                }
                            }]
                        }],
                        "max_tokens": 2,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(chat_response.status(), StatusCode::OK);
    let chat_body = to_bytes(chat_response.into_body(), usize::MAX)
        .await
        .unwrap();
    let chat_body: Value = serde_json::from_slice(&chat_body).unwrap();
    assert!(chat_body["choices"][0]["message"]["content"].is_string());

    let (boundary, body) = multipart_audio_body("json");
    let transcription_response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(transcription_response.status(), StatusCode::OK);
    let transcription_body = to_bytes(transcription_response.into_body(), usize::MAX)
        .await
        .unwrap();
    let transcription_body: Value = serde_json::from_slice(&transcription_body).unwrap();
    assert!(transcription_body["text"].is_string());

    let (boundary, body) = multipart_audio_body("text");
    let text_response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(text_response.status(), StatusCode::OK);
    assert_eq!(
        text_response.headers()[header::CONTENT_TYPE],
        "text/plain; charset=utf-8"
    );
    let text_body = to_bytes(text_response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(!text_body.is_empty());
}

#[tokio::test]
async fn status_reports_node_status_contract() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .uri("/v1/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();

    // node_id is present, non-empty, and NOT the model id (model-agnostic).
    let node_id = body["node_id"].as_str().expect("node_id is a string");
    assert!(!node_id.is_empty(), "node_id must not be empty");
    assert_ne!(node_id, "tiny-llm", "node_id must not be the model id");

    assert_eq!(body["healthy"], true);
    // Real metrics serialize with the right JSON types.
    assert!(body["queue_depth"].is_u64());
    assert!(body["active_sessions"].is_u64());
    assert!(body["paused_sessions"].is_u64());
    assert!(body["kv_usage"].is_number());
    assert!(body["kv_pages_used"].is_u64());
    assert!(body["kv_pages_total"].is_u64());
    assert!(body["kv_pages_shared"].is_u64());
    assert!(body["tokens_per_second"].is_number());
    assert!(body["batch_utilization"].is_number());
    assert!(body["sessions"].is_array());
    assert!(body["prefix_hashes"].is_array());
    let workers = body["workers"].as_array().expect("workers is an array");
    assert_eq!(workers.len(), 1);
    assert_eq!(workers[0]["worker_id"], 0);
    assert!(workers[0]["active_turns"].is_u64());
    assert!(workers[0]["live_sessions"].is_u64());
    assert_eq!(workers[0]["health"], "healthy");
}

#[tokio::test]
async fn status_reports_each_configured_ort_worker() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            engine_config: EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
                ..Default::default()
            },
            parallel: ParallelWorkerCount::new(2).unwrap(),
            ..ServerConfig::default()
        },
    )
    .expect("load fixture with two ORT workers");

    let response = app(state)
        .oneshot(
            Request::builder()
                .uri("/v1/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    let workers = body["workers"].as_array().expect("workers is an array");
    assert_eq!(workers.len(), 2);
    assert_eq!(workers[0]["worker_id"], 0);
    assert_eq!(workers[1]["worker_id"], 1);
    assert!(workers.iter().all(|worker| worker["health"] == "healthy"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn resources_and_metrics_track_worker1_host_release_without_worker0_command() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            engine_config: EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
                ..Default::default()
            },
            parallel: ParallelWorkerCount::new(2).unwrap(),
            ..ServerConfig::default()
        },
    )
    .expect("load fixture with two ORT workers");
    let handle = state.registry.resolve("").unwrap().unwrap();
    let worker0_at_ready = handle
        .engine
        .resource_snapshot
        .lock()
        .unwrap()
        .clone()
        .unwrap()
        .host_ram
        .used
        .checked_sub(
            handle
                .engine
                .parallel_policy
                .backing
                .as_ref()
                .unwrap()
                .startup_readiness_payload_bytes,
        )
        .unwrap();
    let router = app(state.clone());

    let before = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/resources")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let before = json_body(before).await;
    let both_workers = before["host_ram"]["used"].as_u64().unwrap();
    assert!(
        both_workers > worker0_at_ready,
        "worker 1 allocation must be visible through /v1/resources"
    );

    handle
        .engine
        .workers
        .sender_for(crate::worker::WorkerId::new(1))
        .unwrap()
        .send(DriverCommand::Panic)
        .await
        .unwrap();
    timeout(Duration::from_secs(5), async {
        loop {
            if handle.engine.worker_statuses()[1].worker.health
                == crate::worker::WorkerHealth::Failed
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("worker 1 reports failure");

    let after = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/resources")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let after = json_body(after).await;
    let worker0_only = after["host_ram"]["used"].as_u64().unwrap();
    assert_eq!(worker0_only, worker0_at_ready);

    let metrics = router
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let metrics = String::from_utf8(
        to_bytes(metrics.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(
        metrics.contains(&format!("onnx_genai_host_ram_used_bytes {worker0_only}\n")),
        "metrics must use the same live shared-ledger snapshot:\n{metrics}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multiple_workers_still_refuse_a_second_turn_on_one_session() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            engine_config: EngineConfig {
                #[cfg(feature = "native-backend")]
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                #[cfg(feature = "native-backend")]
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                #[cfg(not(feature = "native-backend"))]
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
                ..Default::default()
            },
            parallel: ParallelWorkerCount::new(2).unwrap(),
            ..ServerConfig::default()
        },
    )
    .expect("load fixture with two test workers");
    let router = app(state.clone());
    let session = "sess-two-workers";
    let (status, first) = chat_turn_for(router.clone(), "tiny-llm", Some(session), "hello").await;
    assert_eq!(status, StatusCode::OK, "{first}");

    let held = state
        .sessions
        .acquire(binding_of(&state, session), session)
        .expect("an idle session is leasable");
    let (status, conflict) = chat_turn_for(router, "tiny-llm", Some(session), "again").await;
    assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
    assert_eq!(conflict["error"]["type"], "conflict_error");
    drop(held);
}

#[test]
fn multiple_ort_workers_fail_closed_for_composite_workflows() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/vlm");
    let error = match AppState::load_with_config(
        &model_dir,
        Some("composite".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            engine_config: EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
                ..Default::default()
            },
            ..ServerConfig::default()
        },
    ) {
        Ok(_) => panic!("composite execution must not silently fall back to one worker"),
        Err(error) => error,
    };
    let message = format!("{error:#}");
    assert!(message.contains("composite pipeline"), "{message}");
    assert!(message.contains("--parallel 1"), "{message}");
}

#[cfg(feature = "native-backend")]
#[test]
fn multiple_native_cpu_workers_have_distinct_physical_slots() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-scalar-gqa");
    let state = AppState::load_with_config(
        &model_dir,
        Some("native".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
            ..ServerConfig::default()
        },
    )
    .expect("independent Native CPU engines must load without ORT fallback");
    let handle = state
        .registry
        .resolve("native")
        .expect("resolve Native model")
        .expect("loaded Native model");
    assert_eq!(handle.engine.worker_statuses().len(), 2);
    assert_eq!(handle.engine.native_slots.len(), 2);
    let first = handle.engine.native_slots[0].as_ref().unwrap();
    let second = handle.engine.native_slots[1].as_ref().unwrap();
    assert!(
        !Arc::ptr_eq(first, second),
        "physical status is per owner, not one shared logical slot"
    );
    handle.engine.shutdown();
}

#[cfg(feature = "native-backend")]
pub(crate) fn external_weight_mtp_worker_fixture() -> tempfile::TempDir {
    use onnx_runtime_loader::proto::onnx;
    use prost::Message;
    let source =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("mtp")).unwrap();
    for file in [
        "tokenizer.json",
        "embedding.f32",
        "lm_head.f32",
        "mtp/model.onnx.textproto",
    ] {
        std::fs::copy(source.join(file), root.path().join(file)).unwrap();
    }
    let metadata = std::fs::read_to_string(source.join("inference_metadata.yaml")).unwrap();
    std::fs::write(
        root.path().join("inference_metadata.yaml"),
        metadata.replace("artifact: model.onnx.textproto", "artifact: model.onnx"),
    )
    .unwrap();
    let bytes = onnx_runtime_loader::read_model_binary(
        source.join("model.onnx.textproto"),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut model = onnx::ModelProto::decode(bytes.as_slice()).unwrap();
    let tensor = model
        .graph
        .as_mut()
        .unwrap()
        .initializer
        .iter_mut()
        .find(|tensor| tensor.name == "transformer.wte.weight")
        .unwrap();
    let payload = std::mem::take(&mut tensor.raw_data);
    assert!(!payload.is_empty());
    // The exact original tensor payload is unchanged. Padding is real mapped
    // backing whose full capacity must be preadmitted, not a guessed model bill.
    let referenced = payload.len();
    let mut backing = payload;
    backing.resize(backing.len().max(64 * 1024), 0);
    std::fs::write(root.path().join("weights.bin"), backing).unwrap();
    tensor.data_location = onnx::tensor_proto::DataLocation::External as i32;
    tensor.external_data = [
        ("location", "weights.bin".to_owned()),
        ("offset", "0".to_owned()),
        ("length", referenced.to_string()),
    ]
    .into_iter()
    .map(|(key, value)| onnx::StringStringEntryProto {
        key: key.into(),
        value,
    })
    .collect();
    std::fs::write(root.path().join("model.onnx"), model.encode_to_vec()).unwrap();
    root
}

#[cfg(feature = "native-backend")]
pub(crate) fn explicit_native_mtp_worker_config(path: &std::path::Path) -> EngineConfig {
    // Opt into the existing canonical MTP loader without altering the fixture's
    // false distribution-preserving declaration or the production defaults.
    let metadata: serde_yaml::Value =
        serde_yaml::from_slice(&std::fs::read(path.join("inference_metadata.yaml")).unwrap())
            .unwrap();
    assert_eq!(
        metadata["speculative"]["distribution_preserving"].as_bool(),
        Some(false)
    );
    let proposer = metadata["speculative"]["proposer"].as_str().unwrap();
    let execution = &metadata["speculative"]["proposal_execution"];
    let head =
        metadata["pipeline"]["workflow"]["components"][proposer]["implementation"]["artifact"]
            .as_str()
            .unwrap();
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
        speculative_mode: onnx_genai_engine::SpeculativeMode::Mtp(onnx_genai_engine::MtpConfig {
            head_model: path.join(head),
            target_hidden_output: execution["target_hidden"]["output"]
                .as_str()
                .unwrap()
                .into(),
            embedding_weights: path.join("embedding.f32"),
            lm_head_weights: path.join("lm_head.f32"),
            vocab_size: usize::try_from(metadata["model"]["vocab_size"].as_u64().unwrap()).unwrap(),
            hidden_size: usize::try_from(execution["hidden_size"].as_u64().unwrap()).unwrap(),
            kv_mode: onnx_genai_ort::MtpDraftKvMode::HiddenThreaded,
            num_speculative_tokens: EngineConfig::default().num_speculative_tokens,
        }),
        ..Default::default()
    }
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_parallel_shared_host_quota_rolls_back_failed_model_and_same_load_retries() {
    use onnx_genai_engine::MemoryAuthorityProvider;
    use onnx_runtime_memory_api::Tier;
    let package = external_weight_mtp_worker_fixture();
    let path = package.path().to_path_buf();
    let spec = |id: &str, eager| ModelSpec {
        preset: None,
        id: id.into(),
        path: path.clone().into(),
        package_variant: None,
        eager,
        warmup: false,
    };
    let mut config = ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        engine_config: explicit_native_mtp_worker_config(&path),
        enable_admin_endpoints: true,
        ..Default::default()
    };
    // Measure the fixture's real governed allocation, rather than guessing a
    // model-shaped byte constant or treating duplicated weights as shared.
    let authorities = Arc::new(crate::state::ServerMemoryAuthorities::new(
        config.engine_config.limits.vram_limit,
    ));
    let manager = authorities.process_memory_manager();
    let measured = crate::state::build_handle_with_authorities(
        &spec("measure", true),
        &config,
        authorities.clone(),
    )
    .unwrap();
    let one = manager.process_used(Tier::Host);
    let allocations = manager.snapshot().unwrap();
    assert!(
        allocations
            .external_capacities
            .iter()
            .any(
                |allocation| allocation.role == onnx_runtime_memory_api::MemoryRole::Weights
                    && allocation.bytes > 0
            ),
        "the explicit canonical MTP loader must own real governed CPU Weights, not merely pool metadata"
    );
    assert!(
        one > 0,
        "the Native fixture must actually allocate governed CPU weights"
    );
    let readiness = measured
        .engine
        .parallel_policy
        .backing
        .as_ref()
        .unwrap()
        .startup_readiness_payload_bytes;
    measured.engine.shutdown();
    drop(measured);
    assert_eq!(
        manager.process_used(Tier::Host),
        0,
        "shutdown must release independent CPU owner allocations"
    );
    let budget = one
        .checked_mul(3)
        .and_then(|bytes| {
            readiness
                .checked_mul(2)
                .and_then(|staging| bytes.checked_add(staging))
        })
        .unwrap();
    // Three steady owner payloads plus real two-owner startup readiness staging.
    // Auto's four-owner candidate is capability-based, not quota-adaptive.
    // Three copies' real governed budget must reject instead of shrinking.
    let mut automatic = config.clone();
    automatic.parallel = ParallelWorkerCount::Auto;
    automatic.engine_config.limits.host_ram_limit = onnx_genai_engine::ResourceLimit::Bytes(budget);
    let automatic_authorities = Arc::new(crate::state::ServerMemoryAuthorities::new(
        automatic.engine_config.limits.vram_limit,
    ));
    let automatic_manager = automatic_authorities.process_memory_manager();
    let rejected = crate::state::build_handle_with_authorities(
        &spec("automatic", true),
        &automatic,
        automatic_authorities,
    );
    let error = match rejected {
        Ok(handle) => {
            handle.engine.shutdown();
            panic!("Auto must not reduce its four-owner policy to fit three copies")
        }
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("--parallel"),
        "quota refusal must give a smaller-worker remedy: {error}"
    );
    assert_eq!(
        automatic_manager.process_used(Tier::Host),
        0,
        "failed Auto startup must release every ready owner"
    );
    config.parallel = ParallelWorkerCount::new(2).unwrap();
    config.engine_config.limits.host_ram_limit = onnx_genai_engine::ResourceLimit::Bytes(budget);
    let state =
        AppState::load_from_specs(vec![spec("alpha", true), spec("beta", false)], config).unwrap();
    let alpha = state.registry.lookup_loaded("alpha").unwrap().unwrap();
    let before = alpha
        .engine
        .resource_snapshot()
        .await
        .unwrap()
        .host_ram
        .used;
    assert!(
        before >= one * 2,
        "each CPU owner must charge its actual independent allocation: {before} vs one {one}"
    );
    let router = app(state.clone());
    let load = || {
        Request::post("/v1/admin/models/beta/load")
            .body(Body::empty())
            .unwrap()
    };
    let rejected = router.clone().oneshot(load()).await.unwrap();
    assert!(
        !rejected.status().is_success(),
        "a second two-owner model must not bypass the shared host quota"
    );
    let error = json_body(rejected).await;
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("host")
                || message.contains("Host")
                || message.contains("memory")),
        "{error}"
    );
    assert!(
        state.registry.lookup_loaded("beta").unwrap().is_none(),
        "partial startup must never publish a model"
    );
    assert_eq!(
        alpha
            .engine
            .resource_snapshot()
            .await
            .unwrap()
            .host_ram
            .used,
        before,
        "failed additional workers must release their allocations without touching alpha"
    );
    drop(alpha);
    let removed = router
        .clone()
        .oneshot(
            Request::delete("/v1/admin/models/alpha")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(removed.status(), StatusCode::NO_CONTENT);
    // Same model, same config, same HTTP load request: removing another owner
    // frees the canonical quota rather than requiring a special retry path.
    let retry = router.oneshot(load()).await.unwrap();
    assert!(retry.status().is_success(), "{}", json_body(retry).await);
    let beta = state.registry.lookup_loaded("beta").unwrap().unwrap();
    assert_eq!(beta.engine.native_slots.len(), 2);
    assert!(beta.engine.native_slots.iter().all(Option::is_some));
    beta.engine.shutdown();
}

#[tokio::test]
async fn status_node_id_reflects_configured_value() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            node_id: "gpu-7".to_string(),
            ..ServerConfig::default()
        },
    )
    .expect("load fixture with node id");

    let response = app(state)
        .oneshot(
            Request::builder()
                .uri("/v1/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["node_id"], "gpu-7");
}

#[tokio::test]
async fn status_active_sessions_reflect_real_state() {
    let state = tiny_state();
    let handle = state.registry.resolve("").unwrap().unwrap();
    // Create a real engine session and register it, mirroring the session route.
    let engine_session = handle
        .engine
        .create_session()
        .await
        .expect("create engine session");
    let client_id = state.sessions.next_client_id().unwrap();
    state
        .sessions
        .insert(client_id, handle.engine.binding(engine_session))
        .expect("register session");

    let response = app(state)
        .oneshot(
            Request::builder()
                .uri("/v1/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert!(
        body["active_sessions"].as_u64().unwrap() >= 1,
        "active_sessions must reflect the registered session"
    );
    let sessions = body["sessions"].as_array().unwrap();
    assert!(
        !sessions.is_empty(),
        "sessions list must include the registered session"
    );
    assert!(sessions[0]["id"].as_str().unwrap().starts_with("sess-"));
}

#[tokio::test]
async fn debug_endpoints_expose_config_sessions_cache_and_trace_state() {
    let router = app(tiny_state_with_debug());

    let config = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/debug/config")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(config.status(), StatusCode::OK);
    let config: Value =
        serde_json::from_slice(&to_bytes(config.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(config["model_id"], "tiny-llm");
    assert_eq!(config["max_queue_depth"], 256);
    // Facts about the package's serialized workflow, not about which executor
    // the runtime chose for a declared step.
    assert_eq!(config["workflow_components"], 2);
    assert_eq!(config["workflow_graph_components"], 1);
    assert_eq!(config["workflow_declares_generation_loop"], true);

    let created = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::OK);
    let created: Value =
        serde_json::from_slice(&to_bytes(created.into_body(), usize::MAX).await.unwrap()).unwrap();

    let sessions = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/debug/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sessions.status(), StatusCode::OK);
    let sessions: Value =
        serde_json::from_slice(&to_bytes(sessions.into_body(), usize::MAX).await.unwrap()).unwrap();
    // The list must contain a redacted entry for the created session, but must NOT
    // contain the raw bearer credential (full capability ID).
    let raw_id = created["id"].as_str().unwrap();
    let session_list = sessions["sessions"].as_array().unwrap();
    assert!(
        !session_list.iter().any(|v| v.as_str() == Some(raw_id)),
        "raw session ID must not appear in debug/sessions response"
    );
    // Redacted form starts with "sess-" and ends with "…"
    assert!(
        session_list.iter().any(|v| v
            .as_str()
            .is_some_and(|s| s.starts_with("sess-") && s.ends_with('…'))),
        "expected a redacted session entry (sess-<prefix>…) in debug/sessions"
    );

    let cache = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/debug/kv")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cache.status(), StatusCode::OK);
    let cache: Value =
        serde_json::from_slice(&to_bytes(cache.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert!(cache["prefix_cache_hits"].is_u64());
    assert!(cache["pending_queue_depth"].is_u64());
    assert!(cache["available_admission_slots"].is_u64());

    let trace = router
        .oneshot(
            Request::builder()
                .uri("/v1/debug/trace")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(trace.status(), StatusCode::OK);
    let trace: Value =
        serde_json::from_slice(&to_bytes(trace.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(trace["tracing_span"], "http.request");
    assert!(trace["latest_trace_id"].is_string());
    assert_eq!(
        trace["perfetto_export"]["endpoint"],
        "/v1/debug/trace/perfetto"
    );
    assert!(trace["perfetto_export"]["recorded_events"].is_u64());
    assert!(trace["perfetto_export"]["collecting"].is_boolean());
    assert!(
        trace["otlp_export"].as_str().unwrap().contains("deferred"),
        "OTLP export must be reported as deferred"
    );
}

#[tokio::test]
async fn debug_endpoints_report_no_loaded_model_without_panicking() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_debug_endpoints: true,
        ..ServerConfig::default()
    });
    state
        .registry
        .unload("model-a")
        .expect("unload the only loaded model");
    let router = app(state);

    for path in ["/v1/debug/config", "/v1/debug/kv"] {
        let response = router
            .clone()
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(error_message(&body), "no model loaded");
    }
}

#[tokio::test]
async fn debug_trace_perfetto_returns_well_formed_chrome_trace() {
    let router = app(tiny_state_with_debug());

    let resp = router
        .oneshot(
            Request::builder()
                .uri("/v1/debug/trace/perfetto")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    assert!(
        resp.headers()
            .get(header::CONTENT_DISPOSITION)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.contains("onnx-genai-trace.json")),
        "Perfetto export must be served as a downloadable attachment"
    );
    let doc: Value =
        serde_json::from_slice(&to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    // Chrome Trace Event Format: an object with a `traceEvents` array. It may be
    // empty (no spans recorded in this process) but must be well-formed so it
    // opens directly in https://ui.perfetto.dev.
    assert!(
        doc["traceEvents"].is_array(),
        "Perfetto document must contain a traceEvents array"
    );
    assert_eq!(doc["displayTimeUnit"], "ms");
}

#[tokio::test]
async fn debug_endpoints_return_404_when_gate_is_off() {
    // Default state has enable_debug_endpoints = false; routes must not be registered.
    let router = app(tiny_state());
    for path in &[
        "/v1/debug/config",
        "/v1/debug/sessions",
        "/v1/debug/kv",
        "/v1/debug/trace",
        "/v1/debug/trace/perfetto",
    ] {
        let resp = router
            .clone()
            .oneshot(Request::builder().uri(*path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::NOT_FOUND,
            "{path} must return 404 when debug endpoints are disabled"
        );
    }
}

#[cfg(feature = "metrics")]
#[tokio::test]
async fn metrics_exposes_prometheus_families_and_request_counter_increments() {
    let router = app(tiny_state());
    let before = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let before = to_bytes(before.into_body(), usize::MAX).await.unwrap();
    let before = String::from_utf8(before.to_vec()).unwrap();
    let before_health = prometheus_sample(
        &before,
        "onnx_genai_requests_total{endpoint=\"/health\",status=\"200\"}",
    );

    for _ in 0..2 {
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    let response = router
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/plain; version=0.0.4; charset=utf-8"
    );
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = String::from_utf8(body.to_vec()).unwrap();
    assert!(body.contains("# TYPE onnx_genai_requests_total counter"));
    assert!(body.contains("# TYPE onnx_genai_time_to_first_token_seconds histogram"));
    assert!(body.contains("# TYPE onnx_genai_e2e_request_latency_seconds histogram"));
    assert!(body.contains("onnx_genai_sessions_active"));
    assert!(body.contains("onnx_genai_requests_waiting"));
    assert!(body.contains("onnx_genai_batch_size_current"));
    assert!(body.contains("onnx_genai_prefix_cache_hit_rate"));
    assert!(body.contains("onnx_genai_rejections_total"));
    assert!(body.contains("onnx_genai_vram_used_bytes"));
    assert!(body.contains("onnx_genai_vram_limit_bytes"));
    assert!(body.contains("onnx_genai_host_ram_used_bytes"));
    assert!(body.contains("onnx_genai_host_ram_limit_bytes"));
    assert!(body.contains("onnx_genai_kv_budget_bytes"));
    let after_health = prometheus_sample(
        &body,
        "onnx_genai_requests_total{endpoint=\"/health\",status=\"200\"}",
    );
    assert!(after_health >= before_health + 2);
}

/// `/metrics` must say WHICH case a scrape is in when the governor family is
/// absent.
///
/// The handler previously used `if let Ok(snapshot) = ...`, so an unreadable
/// governor dropped the whole `onnx_genai_*` family with no trace. In Prometheus
/// a series that simply stops is indistinguishable from a scrape gap, a
/// restart, or a relabel -- the graph just ends, which is the one shape an
/// operator reads as "nothing to see". An absent resource ceiling is exactly
/// the condition you most need to alert on, so it must be published, not
/// omitted.
///
/// This asserts the INVARIANT BINDING the marker to the family, not merely that
/// a string is present: the marker must be 1 exactly when the gauges are there.
///
/// ⚠️ WHAT THIS TEST CANNOT PROVE, stated because I measured it rather than
/// assumed it: `tiny_state`'s governor ALWAYS resolves, so this exercises only
/// the success branch. Reverting the handler to the old silent-omission form
/// leaves this test GREEN -- verified by mutation, not by reasoning. The
/// absent branch is covered by
/// `an_unreadable_governor_is_published_as_absent_not_omitted`, which drives
/// the encoder directly because no route-level fixture can make the governor
/// fail on demand.
///
/// Note this deliberately does NOT use `prometheus_sample`, whose `unwrap_or(0)`
/// renders an ABSENT metric as the value `0` -- the precise absent/zero
/// conflation this test exists to detect. It would report success on a handler
/// that emitted nothing at all.
#[cfg(feature = "metrics")]
#[tokio::test]
async fn metrics_states_governor_availability_rather_than_dropping_the_family() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = String::from_utf8(body.to_vec()).unwrap();

    let marker = crate::metrics::RESOURCE_GOVERNOR_AVAILABLE;
    let available = body
        .lines()
        .find_map(|line| line.strip_prefix(marker)?.trim().parse::<u64>().ok())
        .unwrap_or_else(|| {
            panic!(
                "{marker} is absent. Every scrape must state whether the \
                 resource-governor gauges are real; without it an unreadable \
                 governor is indistinguishable from a scrape gap.\n{body}"
            )
        });

    // The family and its marker must agree in BOTH directions, which is what
    // makes this a guard rather than a spelling check.
    let family_present = body.contains("onnx_genai_vram_limit_bytes");
    match available {
        1 => assert!(
            family_present,
            "{marker} is 1 but the governor gauges are absent; the marker \
             promises readings that are not there"
        ),
        0 => assert!(
            !family_present,
            "{marker} is 0 but the governor gauges are present; the marker \
             disclaims readings that ARE there, so operators would discard \
             good data"
        ),
        other => panic!("{marker} must be 0 or 1, got {other}"),
    }
}

/// The unavailable branch, driven directly because no route fixture reaches it.
///
/// This is the half that carries the fix. It is mutation-verified: deleting the
/// `RESOURCE_GOVERNOR_AVAILABLE` gauge from `encode_resource_governor_unavailable`
/// (i.e. returning the empty string, which is what the old handler effectively
/// did) reddens this and nothing else in the suite.
#[cfg(feature = "metrics")]
#[test]
fn an_unreadable_governor_is_published_as_absent_not_omitted() {
    let marker = crate::metrics::RESOURCE_GOVERNOR_AVAILABLE;
    let output = crate::metrics::encode_resource_governor_unavailable();

    assert!(
        output.contains(&format!("{marker} 0\n")),
        "an unreadable governor must publish {marker} 0. Emitting nothing \
         makes a broken governor look identical to a scrape gap, and the \
         resource ceilings are exactly what an operator needs to alert on \
         when they cannot be read.\ngot: {output:?}"
    );
    assert!(
        output.contains(&format!("# TYPE {marker} gauge")),
        "the marker must carry its TYPE line or Prometheus will not scrape \
         it as a gauge:\n{output}"
    );

    // The disclaimer must not be accompanied by the readings it disclaims.
    assert!(
        !output.contains("onnx_genai_vram_limit_bytes"),
        "the unavailable path emitted governor gauges; a 0 marker beside real \
         readings would make operators discard good data:\n{output}"
    );
}

#[tokio::test]
async fn resources_get_and_admin_vram_override_report_governor_state() {
    let router = app(resource_state(true));
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/resources")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    for key in [
        "configured_limits",
        "resolved_limits",
        "derived_kv_budget",
        "vram",
        "host_ram",
        "disk_spill",
    ] {
        assert!(body.get(key).is_some(), "missing resource key {key}");
    }
    for key in ["used", "limit", "headroom"] {
        assert!(body["vram"].get(key).is_some(), "missing VRAM key {key}");
        assert!(
            body["host_ram"].get(key).is_some(),
            "missing host RAM key {key}"
        );
    }

    // #755: the resolved memory strategy (strategy, offload state, managed
    // no-spill VMM state, resolved budget) must be observable over /v1/resources.
    let memory_strategy = body
        .get("memory_strategy")
        .expect("resources must report the resolved memory strategy");
    for key in [
        "strategy",
        "weight_offload_enabled",
        "managed_no_spill",
        "auto_enabled",
    ] {
        assert!(
            memory_strategy.get(key).is_some(),
            "missing memory_strategy key {key}"
        );
    }
    assert!(
        memory_strategy["strategy"].is_string(),
        "memory strategy must be named: {body}"
    );
    // #874: the reported strategy must be the one the platform default actually
    // selects, not merely a well-formed string. The keys above were already
    // asserted before #874 changed the *value* on Windows, so a silent revert of
    // that decision would not have failed any test — exactly the shape of gap
    // that let `device_policy` go unnoticed for months (#678).
    //
    // This model fits, so both platforms must infer `FullResident` with offload
    // off. The platform split only appears for an over-budget model: Windows/WDDM
    // prefers the OS shared-memory path (`Compatibility`), while Linux keeps
    // managed streaming because there is no fallback there and the alternative is
    // "does not run" (#783 — do not inherit a WDDM-specific conclusion).
    assert_eq!(
        memory_strategy["strategy"], "FullResident",
        "a fitting model must stay fully resident on every platform: {body}"
    );
    assert_eq!(
        memory_strategy["weight_offload_enabled"], false,
        "a fitting model must not enable weight offload: {body}"
    );
    assert_eq!(
        memory_strategy["auto_enabled"], false,
        "nothing should be auto-enabled from a vram limit for a fitting model: {body}"
    );
    let impossible = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/resources/vram-limit")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"limit": "1"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(impossible.status(), StatusCode::CONFLICT);
    let impossible = json_body(impossible).await;
    assert!(
        impossible["error"]["message"]
            .as_str()
            .unwrap()
            .contains("cannot satisfy lowered resource limit")
    );
    // A 409 is never a fault: nothing broke and the caller can act on it.
    assert_eq!(
        impossible["error"]["type"].as_str(),
        Some("conflict_error"),
        "{impossible}"
    );

    let valid = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/resources/vram-limit")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"limit": "auto"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(valid.status(), StatusCode::OK);
    assert!(json_body(valid).await["vram"]["limit"].is_number());
}

#[tokio::test]
async fn explicit_max_batch_above_one_is_refused_on_non_batching_backend() {
    // tiny-llm is a plain past/present model with no shared KV buffer on the CPU
    // EP, so it cannot batch. An explicit `--max-batch 4` must be refused at
    // startup (issue #750), not silently accepted and served one-at-a-time.
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let error = match AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            max_batch: Some(4),
            ..ServerConfig::default()
        },
    ) {
        Ok(_) => panic!("explicit --max-batch 4 must be refused on a non-batching backend"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("failed to start engine worker 0")
            && error.contains("engine worker initialization failed")
            && error.contains("--max-batch 4")
            && error.contains("cannot be honored"),
        "the worker's typed initialization failure must reach model loading with context: {error}"
    );
}

#[tokio::test]
async fn default_max_batch_is_silently_clamped_on_non_batching_backend() {
    // With no explicit `--max-batch`, the same non-batching model must still load
    // (the default width is clamped, not refused), and `/v1/resources` must
    // report the honest capability so an operator is not left guessing.
    let router = app(tiny_state());
    let response = router
        .oneshot(
            Request::builder()
                .uri("/v1/resources")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(
        body["batching"]["supported"], false,
        "tiny-llm cannot batch on the CPU EP"
    );
    assert_eq!(
        body["batching"]["effective_max_batch"], 1,
        "non-batching backend must clamp the effective width to 1"
    );
    assert!(
        body["batching"]["reason"]
            .as_str()
            .is_some_and(|r| !r.is_empty()),
        "batching report must carry a non-empty reason"
    );
}

#[tokio::test]
async fn admin_vram_override_requires_engine_runtime_override() {
    let response = app(resource_state(false))
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/resources/vram-limit")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"limit": "auto"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let body = json_body(response).await;
    assert_eq!(body["error"]["type"], "permission_error");
    assert_eq!(body["error"]["code"], 403);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("allow_runtime_override")
    );
}

#[cfg(feature = "metrics")]
fn prometheus_sample(body: &str, metric: &str) -> u64 {
    body.lines()
        .find_map(|line| {
            line.strip_prefix(metric)
                .and_then(|value| value.trim().parse().ok())
        })
        .unwrap_or(0)
}

#[tokio::test]
#[ignore = "requires gitignored models/tiny-vlm; run scripts/build_tiny_vlm.py first"]
async fn vision_request_routes_through_tiny_vlm_pipeline() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-vlm");
    if !model_dir.is_dir() {
        eprintln!("skipping tiny VLM server test: fixture is absent");
        return;
    }
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-vlm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load fixture");
    let response = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-vlm",
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe"},
                                {"type": "image_url", "image_url": {"url": tiny_png_data_uri()}}
                            ]
                        }],
                        "max_tokens": 1,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert!(body["choices"][0]["message"]["content"].is_string());
}

#[test]
fn completion_suffix_maps_to_fim_generation() {
    let (_package, state) = tiny_fim_state();
    let handle = state.registry.resolve("").unwrap().unwrap();
    let request: CompletionRequest = serde_json::from_value(json!({
        "model": "tiny-llm",
        "prompt": "prefix",
        "suffix": "suffix",
        "max_tokens": 7,
        "min_p": 0.2,
        "frequency_penalty": 0.3,
        "presence_penalty": 0.4
    }))
    .unwrap();

    let prepared = prepare_completion(&request, &handle, &ServerConfig::default()).unwrap();
    match prepared.generation {
        CompletionGeneration::Fim { tokens, options } => {
            assert_eq!(
                tokens,
                handle
                    .tokenizer
                    .encode(
                        &handle
                            .fim_config
                            .as_ref()
                            .unwrap()
                            .format_prompt("prefix", "suffix")
                    )
                    .unwrap()
            );
            assert_eq!(options.max_new_tokens, 7);
            assert_eq!(options.min_p, 0.2);
            assert_eq!(options.frequency_penalty, 0.3);
            assert_eq!(options.presence_penalty, 0.4);
        }
        CompletionGeneration::Plain(_) => panic!("suffix must route to FIM generation"),
    }
}

#[tokio::test]
async fn completion_suffix_uses_fim_and_returns_text_completion() {
    let (_package, state) = tiny_fim_state();

    let response = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "prompt": "prefix",
                        "suffix": "suffix",
                        "max_tokens": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    let response = assert_fim_ok(response).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["object"], "text_completion");
    assert!(json["choices"][0]["text"].is_string());
    assert!(json["choices"][0]["logprobs"].is_null());
}

#[test]
fn stop_boundary_buffer_holds_partial_stop_sequence() {
    let mut buffer = StopBoundaryBuffer::new(vec!["tok20".to_string()]);
    assert_eq!(buffer.push("to"), "");
    assert_eq!(buffer.push("k"), "");
    assert_eq!(buffer.push("2"), "");
    assert_eq!(buffer.push("1"), "tok21");
    assert_eq!(buffer.finish("tok21").unwrap(), "");
}

#[test]
fn stop_boundary_buffer_suppresses_matched_stop_sequence() {
    let mut buffer = StopBoundaryBuffer::new(vec!["tok20".to_string()]);
    assert_eq!(buffer.push("hello tok"), "hello ");
    assert_eq!(buffer.push("20"), "");
    assert_eq!(buffer.finish("hello tok20").unwrap(), "");
}

#[tokio::test]
async fn fim_stream_returns_headers_before_generation_finishes() {
    let (_package, state) = tiny_fim_state();
    let request = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "tiny-llm",
                "prompt": "prefix",
                "suffix": "suffix",
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": true
            })
            .to_string(),
        ))
        .unwrap();

    // The property is that headers follow *admission* rather than a completed
    // generation — the bug this guards against withheld them until the whole
    // FIM response was decoded, which is seconds on a real request.
    //
    // The budget is deliberately far wider than the thing being measured. At
    // 100 ms it was measuring the machine: on a saturated box under
    // `--test-threads=$(nproc)` it fails while the request itself takes
    // milliseconds. A whole probe run — load plus six 64-token generations —
    // measures 115 ms, so two seconds separates "after admission" from "after
    // generation" with room the scheduler cannot eat.
    let response = timeout(Duration::from_secs(2), app(state).oneshot(request))
        .await
        .expect("SSE headers must follow admission, not completed FIM generation")
        .unwrap();
    let response = assert_fim_ok(response).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = timeout(
        Duration::from_secs(10),
        to_bytes(response.into_body(), usize::MAX),
    )
    .await
    .expect("FIM stream did not terminate")
    .unwrap();
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .ends_with("data: [DONE]\n\n")
    );
}

#[tokio::test]
async fn accepted_zero_visible_output_stream_returns_headers_and_terminates() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "prompt": "hello",
                        "max_tokens": 1,
                        "temperature": 0.0,
                        "stop": "tok22",
                        "logprobs": 1,
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let events = sse_json_events(&body);
    assert!(
        events.iter().all(|event| event["choices"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .is_empty()),
        "the stop sequence must suppress all visible token text: {}",
        std::str::from_utf8(&body).unwrap()
    );
    assert_eq!(
        events.last().unwrap()["choices"][0]["finish_reason"],
        "stop"
    );
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .ends_with("data: [DONE]\n\n")
    );
}

#[tokio::test]
async fn loaded_server_model_reports_nonzero_device_ledger_usage() {
    let state = tiny_state();
    let handle = state.registry.resolve("").unwrap().unwrap();
    let snapshot = handle.engine.resource_snapshot().await.unwrap();

    assert!(
        snapshot.breakdown.model_weights_bytes > 0,
        "fixture must charge a quantity, not just emit a load event"
    );
    assert!(
        snapshot.vram.used > 0,
        "server metrics must read the engine ledger after load; a zero here recreates #706"
    );
}

#[tokio::test]
async fn queue_depth_admission_limit_returns_429_with_retry_after() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            max_output_tokens: 16,
            max_sessions: 8,
            max_queue_depth: 1,
            enable_debug_endpoints: false,
            ..ServerConfig::default()
        },
    )
    .unwrap();
    let handle = state.registry.resolve("").unwrap().unwrap();
    let _occupied = handle
        .engine
        .generation_capacity
        .clone()
        .try_acquire_owned()
        .unwrap();

    let response = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()[header::RETRY_AFTER], "1");
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("generation capacity exceeded")
    );
}

#[tokio::test]
async fn stalled_output_route_does_not_block_another_completion() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let (driver, ()) = EngineDriver::start(
        move || Ok((Engine::from_dir(&model_dir, EngineConfig::default())?, ())),
        2,
        2,
        Arc::new(Default::default()),
    )
    .unwrap();
    let slow_request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "tiny-llm",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8
    }))
    .unwrap();
    let fast_request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "tiny-llm",
        "messages": [{"role": "user", "content": "world"}],
        "max_tokens": 2
    }))
    .unwrap();
    let (slow_tx, _slow_rx) = crate::driver::driver_event_channel(1);
    let (slow_admission, _slow_admission_rx) = tokio::sync::oneshot::channel();
    let slow_permit = driver
        .generation_capacity
        .clone()
        .try_acquire_owned()
        .unwrap();
    driver
        .workers
        .primary_sender()
        .expect("driver worker is running")
        .send(DriverCommand::Generate {
            delivery_mode: crate::driver::GenerationDelivery::Buffered,
            input: None,
            session_id: None,
            lease: None,
            request: Box::new(build_generate_request(&slow_request, &fixture_tokenizer()).unwrap()),
            tool_call_policy: onnx_genai_engine::ToolCallPolicy::Disabled,
            admission: slow_admission,
            events: slow_tx,
            permit: crate::driver::WorkerPermit::untracked(slow_permit),
        })
        .await
        .unwrap();
    let fast_rx = driver
        .generate_on(
            None,
            build_generate_request(&fast_request, &fixture_tokenizer()).unwrap(),
            onnx_genai_engine::ToolCallPolicy::Disabled,
            None,
            crate::driver::GenerationDelivery::Buffered,
            None,
        )
        .await
        .unwrap();

    let fast_result = timeout(
        Duration::from_secs(5),
        collect_generation_result(fast_rx.events),
    )
    .await
    .expect("fast request timed out behind stalled consumer")
    .expect("fast request failed");
    assert_eq!(fast_result.token_ids.len(), 2);
}

#[cfg(feature = "native-backend")]
#[tokio::test]
async fn native_driver_sessions_generate_through_server_path() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-sub4-engine");
    let (driver, ()) = EngineDriver::start(
        move || {
            Ok((
                Engine::from_dir(
                    &model_dir,
                    EngineConfig {
                        decode_backend: EngineDecodeBackend::Native,
                        ..EngineConfig::default()
                    },
                )?,
                (),
            ))
        },
        2,
        4,
        Arc::new(Default::default()),
    )
    .unwrap();
    let session_id = driver.create_session().await.unwrap();
    let leases = crate::lease::SessionLeases::with_shards(1);

    let mut request =
        onnx_genai_engine::GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![
            0,
        ]));
    request.options.max_new_tokens = 2;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    let generation = driver
        .generate_on(
            Some(
                leases
                    .acquire(driver.binding(session_id), "native-session")
                    .expect("a session with no turn in flight is leasable"),
            ),
            request,
            onnx_genai_engine::ToolCallPolicy::Disabled,
            None,
            crate::driver::GenerationDelivery::Buffered,
            None,
        )
        .await
        .unwrap();
    let result = timeout(
        Duration::from_secs(5),
        collect_generation_result(generation.events),
    )
    .await
    .expect("native session generation timed out")
    .expect("native session generation failed");

    assert_eq!(result.token_ids, vec![1, 1]);
    assert_eq!(driver.session_token_count(session_id).await.unwrap(), 3);
    // The route that holds the turn's lease is dropped by the driver *after*
    // it sends `Finished`, so a returned result does not by itself imply a
    // released lease — it only implies the release is imminent. Poll rather
    // than assume: this still fails if the release never happens, without
    // racing the driver thread when it does.
    let mut lease = None;
    for _ in 0..200 {
        match leases.acquire(driver.binding(session_id), "native-session-close") {
            Ok(guard) => {
                lease = Some(guard);
                break;
            }
            Err(_) => tokio::time::sleep(Duration::from_millis(25)).await,
        }
    }
    let lease = lease.expect("the finished turn never released its lease");
    driver.close_session(lease).await.unwrap();
}

// ── KV cache dtype CLI/env surface tests ─────────────────────────────────────

/// Parse each accepted KV-cache dtype string using the same function that the
/// server binary uses (`parse_kv_cache_dtype`), and verify that the result is
/// threaded through `ServerConfig.engine_config.kv_cache_dtype`.
#[test]
fn kv_cache_dtype_parses_all_accepted_values() {
    use crate::state::parse_kv_cache_dtype;
    use onnx_genai_engine::KvDType;

    for (input, expected) in [
        ("f32", KvDType::F32),
        ("fp32", KvDType::F32),
        ("float32", KvDType::F32),
        ("int8", KvDType::Int8),
        ("fp8_e4m3fn", KvDType::Fp8E4M3Fn),
        ("float8_e4m3fn", KvDType::Fp8E4M3Fn),
        ("fp8_e5m2", KvDType::Fp8E5M2),
        ("float8_e5m2", KvDType::Fp8E5M2),
    ] {
        let parsed = parse_kv_cache_dtype(input)
            .unwrap_or_else(|_| panic!("expected '{input}' to parse successfully"));
        assert_eq!(parsed, expected, "'{input}' should parse to {expected:?}");
    }
}

#[test]
fn kv_cache_dtype_rejects_garbage_values() {
    use crate::state::parse_kv_cache_dtype;

    for bad in ["fp4", "nope", "", "int4", "float64"] {
        assert!(
            parse_kv_cache_dtype(bad).is_err(),
            "'{bad}' should be rejected as an invalid KV dtype"
        );
    }
}

#[cfg(feature = "native-cuda")]
#[test]
fn native_device_parser_accepts_cuda_index() {
    use crate::state::parse_native_device;
    use onnx_genai_engine::NativeDecodeDevice;

    assert_eq!(parse_native_device("cpu").unwrap(), NativeDecodeDevice::Cpu);
    assert_eq!(
        parse_native_device("cuda").unwrap(),
        NativeDecodeDevice::Cuda { index: None }
    );
    assert_eq!(
        parse_native_device("cuda:3").unwrap(),
        NativeDecodeDevice::Cuda { index: Some(3) }
    );
    assert!(parse_native_device("webgpu").is_err());
}

#[cfg(all(feature = "native-backend", not(feature = "native-cuda")))]
#[test]
fn native_device_parser_rejects_cuda_without_cuda_feature() {
    use crate::state::parse_native_device;

    assert!(parse_native_device("cpu").is_ok());
    // Assert the facts, not the sentence: the message must name the feature that
    // actually gates this path and give a usable rebuild command. The previous
    // assertion pinned `'cuda' feature`, a name that no longer exists, so it kept
    // passing after the rename while the message became unactionable.
    let message = parse_native_device("cuda:0").unwrap_err();
    assert!(
        message.contains("native-cuda"),
        "message must name the real gating feature: {message}"
    );
    assert!(
        message.contains("--features native-cuda"),
        "message must give a usable rebuild command: {message}"
    );
}

#[test]
fn server_config_engine_config_kv_cache_dtype_defaults_to_f32() {
    use onnx_genai_engine::KvDType;
    let config = ServerConfig::default();
    assert_eq!(
        config.engine_config.kv_cache_dtype,
        KvDType::F32,
        "default ServerConfig must use F32 KV storage"
    );
}

#[test]
fn server_config_engine_config_kv_cache_dtype_can_be_set() {
    use onnx_genai_engine::KvDType;
    let config = ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        engine_config: EngineConfig {
            kv_cache_dtype: KvDType::Fp8E4M3Fn,
            ..EngineConfig::default()
        },
        ..ServerConfig::default()
    };
    assert_eq!(config.engine_config.kv_cache_dtype, KvDType::Fp8E4M3Fn);
}

// ── M2: multi-model routing tests ────────────────────────────────────────────

/// Load the tiny-llm fixture twice under two different ids to exercise
/// multi-model routing without requiring a second distinct fixture.
fn two_model_state() -> AppState {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-a".to_string(),
            path: path.clone().into(),
            eager: true,
            warmup: false,
        },
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-b".to_string(),
            path: path.clone().into(),
            eager: true,
            warmup: false,
        },
    ];
    AppState::load_from_specs(specs, ServerConfig::default()).expect("load two tiny-llm fixtures")
}

#[tokio::test]
async fn named_model_routes_to_the_correct_handle() {
    let router = app(two_model_state());
    // Request for model-a returns 200 and echoes model-a in the response.
    let resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "model-a",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 1,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(body["model"], "model-a");
}

#[tokio::test]
async fn unknown_named_model_returns_404() {
    let router = app(two_model_state());
    let resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "does-not-exist",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let body: Value =
        serde_json::from_slice(&to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("does-not-exist"),
        "error should name the unknown model: {body}"
    );
}

#[tokio::test]
async fn empty_model_field_falls_back_to_default() {
    let router = app(two_model_state());
    // Sending an empty string for model should resolve to the first loaded model.
    let resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 1,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    // Should succeed (200) – empty model falls back to the default, not 404.
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn models_endpoint_lists_all_loaded_models() {
    let router = app(two_model_state());
    let resp = router
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    let ids: Vec<&str> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|obj| obj["id"].as_str().unwrap())
        .collect();
    assert!(
        ids.contains(&"model-a"),
        "model-a not in /v1/models: {body}"
    );
    assert!(
        ids.contains(&"model-b"),
        "model-b not in /v1/models: {body}"
    );
    assert_eq!(ids.len(), 2);
}

#[tokio::test]
async fn unknown_model_returns_404_on_completions_endpoint() {
    let router = app(tiny_state());
    let resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "no-such-model",
                        "prompt": "hello",
                        "max_tokens": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn single_model_startup_still_works_via_load_with_config() {
    // Regression guard: the existing load_with_config / single-model path must
    // behave identically to M1.
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig::default(),
    )
    .expect("single-model load must still work");
    // Registry has exactly one entry with the expected id.
    assert_eq!(state.registry.ids().unwrap().len(), 1);
    assert_eq!(
        state.registry.default_id().unwrap().as_deref(),
        Some("tiny-llm")
    );

    let resp = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "messages": [{"role": "user", "content": "ping"}],
                        "max_tokens": 1,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

// ── M3: runtime load/unload + LRU eviction + lazy load tests ─────────────────

/// Build a two-model state where `model-a` is eager and `model-b` is lazy.
/// Both are backed by the tiny-llm fixture. `config` lets callers toggle admin
/// endpoints and the loaded-model cap.
fn lazy_state(config: ServerConfig) -> AppState {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-a".to_string(),
            path: path.clone().into(),
            eager: true,
            warmup: false,
        },
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-b".to_string(),
            path: path.clone().into(),
            eager: false,
            warmup: false,
        },
    ];
    AppState::load_from_specs(specs, config).expect("load lazy two-model state")
}

#[cfg(feature = "metrics")]
#[tokio::test]
async fn metrics_keep_shared_vram_after_default_model_unload() {
    let state = lazy_state(ServerConfig::default());
    state.registry.load("model-b").await.unwrap();
    state.registry.unload("model-a").unwrap();

    let response = app(state)
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = String::from_utf8(body.to_vec()).unwrap();
    let used = prometheus_sample(&body, "onnx_genai_vram_used_bytes");
    let limit = prometheus_sample(&body, "onnx_genai_vram_limit_bytes");
    let headroom = prometheus_sample(&body, "onnx_genai_vram_headroom_bytes");
    assert!(used > 0);
    assert!(limit > used);
    assert_eq!(headroom, limit - used);
}

#[tokio::test]
async fn admin_vram_update_with_no_loaded_models_sets_future_policy() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        engine_config: EngineConfig {
            allow_runtime_override: true,
            ..EngineConfig::default()
        },
        ..ServerConfig::default()
    });
    state.registry.unload("model-a").unwrap();

    let response = app(state.clone())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/resources/vram-limit")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"limit": "7GiB"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);

    let loaded = state.registry.load("model-b").await.unwrap();
    assert_eq!(
        loaded.engine.resource_snapshot().await.unwrap().vram.limit,
        7 << 30
    );
}

fn chat_request(model: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 1,
                "temperature": 0.0
            })
            .to_string(),
        ))
        .unwrap()
}

async fn json_body(resp: axum::response::Response) -> Value {
    serde_json::from_slice(&to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap()
}

#[tokio::test]
async fn lazy_model_is_loaded_on_first_request() {
    let state = lazy_state(ServerConfig::default());
    // Only the eager model is loaded at startup.
    assert_eq!(state.registry.ids().unwrap(), vec!["model-a"]);
    assert!(state.registry.contains_available("model-b").unwrap());

    // Routing to the lazy model triggers a load and succeeds.
    let resp = app(state.clone())
        .oneshot(chat_request("model-b"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["model"], "model-b");

    // The shared registry now has both models loaded.
    let mut ids = state.registry.ids().unwrap();
    ids.sort();
    assert_eq!(ids, vec!["model-a", "model-b"]);
}

#[tokio::test]
async fn admin_load_then_route_to_lazy_model() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });

    // Admin-load the lazy model.
    let resp = app(state.clone())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/model-b/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(state.registry.resolve("model-b").unwrap().is_some());

    // Subsequent routing works without re-loading.
    let resp = app(state.clone())
        .oneshot(chat_request("model-b"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn admin_warmup_loaded_model_returns_success_and_is_idempotent() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });

    let first_response = app(state.clone())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/model-a/warm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(first_response.status(), StatusCode::OK);
    let first_body = json_body(first_response).await;
    assert_eq!(first_body["id"], "model-a");
    assert_eq!(first_body["warmed"], true);
    assert!(first_body["duration_ms"].is_number());

    let second_response = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/model-a/warm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(second_response.status(), StatusCode::OK);
    let second_body = json_body(second_response).await;
    assert_eq!(second_body["duration_ms"], 0);
}

#[tokio::test]
async fn admin_warmup_unknown_model_returns_404() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    let response = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/no-such-model/warm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn admin_warmup_loaded_model_generation_failure_returns_500() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        max_queue_depth: 1,
        ..ServerConfig::default()
    });
    let handle = state.registry.resolve("model-a").unwrap().unwrap();
    let _occupied = handle
        .engine
        .generation_capacity
        .clone()
        .try_acquire_owned()
        .unwrap();

    let response = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/model-a/warm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
}

#[tokio::test]
async fn configured_warmup_runs_when_an_eager_model_loads() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_from_specs(
        vec![ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-a".to_string(),
            path: path.into(),
            eager: true,
            warmup: true,
        }],
        ServerConfig::default(),
    )
    .expect("load and warm tiny model");
    assert!(state.registry.is_warmed_for_test("model-a"));
}

#[tokio::test]
async fn admin_unload_then_lazy_reload() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    // Unload the eager, default model.
    let resp = app(state.clone())
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/admin/models/model-a")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NO_CONTENT);
    assert!(state.registry.resolve("model-a").unwrap().is_none());
    // The spec is retained for lazy reload.
    assert!(state.registry.contains_available("model-a").unwrap());

    // A subsequent request for the default (empty model) lazily reloads it.
    let resp = app(state.clone()).oneshot(chat_request("")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(state.registry.resolve("model-a").unwrap().is_some());
}

#[tokio::test]
async fn admin_unload_unknown_model_returns_404() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    // model-b is available but not loaded → unload is a 404.
    let resp = app(state)
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/admin/models/model-b")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn admin_unload_distinguishes_poisoned_registry_from_absent_model() {
    let absent_model_state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    let absent_model_response = app(absent_model_state)
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/admin/models/model-b")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(absent_model_response.status(), StatusCode::NOT_FOUND);
    let body: Value = serde_json::from_slice(
        &to_bytes(absent_model_response.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_well_formed_error_without_internal_path(&body, "not_found_error");
    assert_eq!(error_message(&body), "model 'model-b' is not loaded");

    let poisoned_registry_state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    poisoned_registry_state.registry.poison_for_test();
    let poisoned_registry_response = app(poisoned_registry_state)
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/admin/models/model-a")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .expect("poisoned registry must produce an HTTP response");
    assert_eq!(
        poisoned_registry_response.status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    let body: Value = serde_json::from_slice(
        &to_bytes(poisoned_registry_response.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_well_formed_error_without_internal_path(&body, "server_error");
    assert_eq!(error_message(&body), "model registry failed");
}

#[tokio::test]
async fn admin_load_unknown_model_returns_404() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    let resp = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/no-such-model/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn max_loaded_models_evicts_least_recently_used() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        max_loaded_models: Some(1),
        ..ServerConfig::default()
    });
    // model-a is loaded at startup (cap = 1).
    assert_eq!(state.registry.ids().unwrap(), vec!["model-a"]);

    // Loading model-b must evict model-a to respect the cap.
    let resp = app(state.clone())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/model-b/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        state.registry.ids().unwrap(),
        vec!["model-b"],
        "model-a should be evicted"
    );
    assert!(state.registry.contains_available("model-a").unwrap());
}

#[tokio::test]
async fn admin_list_reports_loaded_and_available() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    let resp = app(state)
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/admin/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    let entries = body["data"].as_array().unwrap();
    assert_eq!(entries.len(), 2);
    let a = entries.iter().find(|e| e["id"] == "model-a").unwrap();
    let b = entries.iter().find(|e| e["id"] == "model-b").unwrap();
    assert_eq!(a["loaded"], true);
    assert_eq!(a["is_default"], true);
    assert!(a["last_request_at"].is_number());
    assert_eq!(b["loaded"], false);
    assert_eq!(b["is_default"], false);
    assert!(b["last_request_at"].is_null());
}

#[tokio::test]
async fn admin_endpoints_return_404_when_gate_is_off() {
    // Admin endpoints disabled (default): routes are not mounted.
    let state = lazy_state(ServerConfig::default());
    for (method, uri) in [
        ("GET", "/v1/admin/models"),
        ("POST", "/v1/admin/models/model-b/load"),
        ("POST", "/v1/admin/models/model-a/warm"),
        ("DELETE", "/v1/admin/models/model-a"),
        ("POST", "/v1/admin/resources/vram-limit"),
    ] {
        let resp = app(state.clone())
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::NOT_FOUND,
            "{method} {uri} must 404 when admin endpoints are disabled"
        );
    }
}

#[tokio::test]
async fn empty_model_field_falls_back_to_default_on_embeddings() {
    // An empty `model` field on /v1/embeddings must resolve to the registry's
    // default model and return 200, not 400.
    let model_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-mtp-full".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load tiny-mtp-full fixture");
    let resp = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "",
                        "input": "hello"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn unknown_model_returns_404_on_embeddings_endpoint() {
    let model_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-mtp-full".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load tiny-mtp-full fixture");
    let resp = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "no-such-model",
                        "input": "hello"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn concurrent_lazy_loads_of_same_id_load_once() {
    let state = lazy_state(ServerConfig::default());
    // Fire many concurrent requests for the same lazy model.
    let mut handles = Vec::new();
    for _ in 0..8 {
        let state = state.clone();
        handles.push(tokio::spawn(async move {
            app(state)
                .oneshot(chat_request("model-b"))
                .await
                .unwrap()
                .status()
        }));
    }
    for handle in handles {
        assert_eq!(handle.await.unwrap(), StatusCode::OK);
    }
    // Exactly one loaded instance of model-b exists in the registry.
    assert!(state.registry.resolve("model-b").unwrap().is_some());
    let mut ids = state.registry.ids().unwrap();
    ids.sort();
    assert_eq!(ids, vec!["model-a", "model-b"]);
}

async fn post_json(state: AppState, uri: &str, body: Value) -> (StatusCode, Value) {
    let response = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}

fn error_message(body: &Value) -> String {
    body["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

fn assert_well_formed_error_without_internal_path(body: &Value, expected_kind: &str) {
    let message = body["error"]["message"]
        .as_str()
        .expect("error response must contain a message");
    assert!(!message.is_empty());
    assert_eq!(body["error"]["type"], expected_kind);
    assert!(
        !message.contains(env!("CARGO_MANIFEST_DIR")),
        "error must not expose the crate path: {body}"
    );
    assert!(
        !message.contains("tests/fixtures"),
        "error must not expose an internal fixture path: {body}"
    );
}

fn assert_actionable(message: &str) {
    assert!(message.contains("What:"), "message: {message}");
    assert!(message.contains("Why:"), "message: {message}");
    assert!(message.contains("How:"), "message: {message}");
}

#[tokio::test]
async fn unknown_content_part_types_are_rejected_by_name() {
    let (status, body) = post_json(
        tiny_state(),
        "/v1/chat/completions",
        json!({
            "model": "tiny-llm",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "input_video", "input_video": {"data": "..."}}
                ]
            }],
            "max_tokens": 1
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = error_message(&body);
    assert_actionable(&message);
    assert!(
        message.contains("input_video") && message.contains("content part 1"),
        "the offending part and its index must be named: {message}"
    );
    assert!(
        message.contains("image_url"),
        "the accepted types must be listed: {message}"
    );
}

#[tokio::test]
async fn a_malformed_image_url_part_names_the_part_and_the_expected_shape() {
    // A common client mistake: image_url sent as a bare string.
    let (status, body) = post_json(
        tiny_state(),
        "/v1/chat/completions",
        json!({
            "model": "tiny-llm",
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": "https://example.invalid/cat.png"}]
            }],
            "max_tokens": 1
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = error_message(&body);
    assert_actionable(&message);
    assert!(
        message.contains("content part 0") && message.contains("image_url"),
        "message: {message}"
    );
}

#[tokio::test]
async fn content_parts_must_be_objects_with_a_type() {
    for (content, expected) in [
        (json!(["just a string"]), "content part 0"),
        (json!([{"text": "no type here"}]), "`type`"),
        (json!(42), "content"),
    ] {
        let (status, body) = post_json(
            tiny_state(),
            "/v1/chat/completions",
            json!({
                "model": "tiny-llm",
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 1
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
        let message = error_message(&body);
        assert_actionable(&message);
        assert!(message.contains(expected), "message: {message}");
    }
}

#[tokio::test]
async fn poisoned_model_registry_returns_http_500() {
    let state = tiny_state();
    state.registry.poison_for_test();

    let response = app(state)
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .expect("poisoned registry must produce an HTTP response");
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_well_formed_error_without_internal_path(&body, "server_error");
    assert_eq!(error_message(&body), "model registry failed");
}

#[tokio::test]
async fn a_json_syntax_error_is_reported_as_an_actionable_400() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{\"model\": "))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_actionable(&error_message(&body));
}

#[test]
fn serde_position_suffixes_are_stripped_from_rejection_messages() {
    use crate::routes::strip_serde_position;

    assert_eq!(
        strip_serde_position("What: bad part. How: fix it. at line 1 column 74"),
        "What: bad part. How: fix it."
    );
    // A message that merely mentions a line is left alone.
    assert_eq!(
        strip_serde_position("What: something at line boundaries"),
        "What: something at line boundaries"
    );
}

#[test]
fn content_parts_render_images_where_they_were_written() {
    use crate::types::ChatMessageContent;

    let content: ChatMessageContent = serde_json::from_value(json!([
        {"type": "text", "text": "compare "},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
        {"type": "text", "text": " with "},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,BB"}},
        {"type": "text", "text": "."}
    ]))
    .expect("content parts parse");

    assert_eq!(
        content.render(Some("<image>")).unwrap(),
        "compare <image> with <image>.",
        "each image must be written where it appeared"
    );
    // Without an image contract the parts are dropped, as before; such a
    // request is rejected moments later by the admission check.
    assert_eq!(content.render(None).unwrap(), "compare  with .");
}

async fn get_body(uri: &str) -> Value {
    let response = app(tiny_state_with_debug())
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK, "GET {uri}");
    serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap()
}

#[tokio::test]
async fn debug_profile_reports_stage_totals() {
    // Asking a running server where its time went should not require a trace
    // viewer, so the aggregate is served as data.
    let body = get_body("/v1/debug/profile").await;

    assert!(body["stages"].is_array(), "body: {body}");
    assert!(
        body["collecting"].is_boolean(),
        "whether anything is being collected must be stated, not inferred from \
         an empty list: {body}"
    );
    assert!(
        body["note"]
            .as_str()
            .is_some_and(|note| note.contains("ONNX_GENAI_PROFILE")),
        "an empty profile must say how to fill it: {body}"
    );
    let plans = body["memory_strategy_plans"]
        .as_array()
        .expect("profile must expose model memory strategy plans");
    assert_eq!(plans.len(), 1, "body: {body}");
    assert_eq!(plans[0]["model_id"], "tiny-llm");
    assert!(
        plans[0]["plan"]["strategy"].is_string(),
        "the effective strategy must be present: {body}"
    );
    assert!(
        plans[0]["plan"]["decisions"]
            .as_array()
            .is_some_and(|decisions| decisions.iter().all(|decision| {
                decision["source"].is_string()
                    && decision["reason"].is_string()
                    && decision["evidence"].is_string()
            })),
        "every strategy decision must include provenance: {body}"
    );
}

#[tokio::test]
async fn an_uncollected_profile_is_empty_rather_than_invented() {
    // Tests run without ONNX_GENAI_PROFILE, so this is the real state.
    let body = get_body("/v1/debug/profile").await;
    assert_eq!(body["collecting"], false, "nothing enabled it: {body}");
    assert_eq!(
        body["stages"].as_array().map(Vec::len),
        Some(0),
        "an uncollected profile must be empty, not fabricated: {body}"
    );
}

#[tokio::test]
async fn the_trace_endpoint_points_at_the_aggregate_profile() {
    // A caller who found the trace endpoint should be able to discover the
    // cheaper question from it.
    let body = get_body("/v1/debug/trace").await;
    assert_eq!(
        body["aggregate_profile"], "/v1/debug/profile",
        "body: {body}"
    );
}

/// `/v1/resources` reports on a running batch, so parking its snapshot until the
/// batch drains makes it readable only when there is nothing to report. This is
/// asserted against `handle_or_defer_during_batch` rather than through the HTTP
/// stack on purpose: the test fixtures generate in under a millisecond, so a
/// racing integration test cannot land a request inside the batch window and
/// passes whether or not the bug is present.
#[tokio::test]
async fn resource_snapshots_are_answered_during_a_batch_not_deferred() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let engine = Engine::from_dir(&model_dir, EngineConfig::default()).unwrap();

    // The mirror is what the driver refreshes between steps; a batch in flight
    // holds `&mut Engine`, so the answer has to come from here.
    let mirror = std::sync::Mutex::new(Some(engine.resource_snapshot()));

    let (reply, rx) = tokio::sync::oneshot::channel();
    let deferred = crate::driver::handle_or_defer_during_batch(
        &mirror,
        crate::driver::DriverCommand::ResourceSnapshot(reply),
    );

    assert!(
        deferred.is_none(),
        "a resource snapshot was pushed to the deferred queue; /v1/resources will \
         appear to hang until every in-flight generation completes"
    );
    rx.await
        .expect("the snapshot reply channel was dropped without an answer")
        .expect("the snapshot itself failed");
}

/// Before the driver has ever refreshed the mirror there is nothing truthful to
/// report, so the snapshot must be deferred rather than answered with a
/// fabricated or default value.
#[tokio::test]
async fn an_empty_snapshot_mirror_defers_rather_than_fabricating() {
    let mirror: std::sync::Mutex<Option<onnx_genai_engine::GovernorSnapshot>> =
        std::sync::Mutex::new(None);

    let (reply, _rx) = tokio::sync::oneshot::channel();
    let deferred = crate::driver::handle_or_defer_during_batch(
        &mirror,
        crate::driver::DriverCommand::ResourceSnapshot(reply),
    );

    assert!(
        matches!(
            deferred,
            Some(crate::driver::DriverCommand::ResourceSnapshot(_))
        ),
        "an unpopulated mirror must defer, not invent a snapshot"
    );
}

/// The complement: commands that *reconfigure* the engine must still be parked until the/// batch drains. This pins the helper's contract to "answer read-only observability",
/// not "answer anything".
#[tokio::test]
async fn mutating_commands_are_still_deferred() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let engine = Engine::from_dir(&model_dir, EngineConfig::default()).unwrap();

    let mirror = std::sync::Mutex::new(Some(engine.resource_snapshot()));

    let (reply, _rx) = tokio::sync::oneshot::channel();
    let deferred = crate::driver::handle_or_defer_during_batch(
        &mirror,
        crate::driver::DriverCommand::SetVramLimit {
            limit: onnx_genai_engine::ResourceLimit::Auto,
            reply,
        },
    );

    assert!(
        matches!(
            deferred,
            Some(crate::driver::DriverCommand::SetVramLimit { .. })
        ),
        "a command requiring &mut Engine must stay deferred"
    );
}

/// Sessions work for a package whose components the interpreter invokes.
///
/// `/v1/sessions` used to reject these outright, on the grounds that they own
/// no decode-core KV sequence. That conflated two different things: a session
/// is the conversation a client is having, and where the runtime keeps it —
/// a paged KV sequence, or the `scope: session` cells the workflow declares —
/// is not something a client can act on. A client that opened a session against
/// one package and got a 400 against another would have to know which kind it
/// was talking to, which is exactly the caller-side split this removes.
#[tokio::test]
async fn sessions_open_and_close_for_an_interpreted_package() {
    let state = speech_state_from("speech_wav", "workflow-sessions");
    let router = app(state);

    let created = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        created.status(),
        StatusCode::OK,
        "a package the interpreter drives still has conversations"
    );
    let created: Value =
        serde_json::from_slice(&to_bytes(created.into_body(), usize::MAX).await.unwrap()).unwrap();
    let id = created["id"].as_str().expect("session id").to_string();

    let deleted = router
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/sessions/{id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
}

fn copy_tree(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).expect("create package directory");
    for entry in std::fs::read_dir(from).expect("read fixture") {
        let entry = entry.expect("fixture entry");
        let target = to.join(entry.file_name());
        if entry.file_type().expect("file type").is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).expect("copy fixture file");
        }
    }
}

mod workflow_tokenizer_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_workflow_tokenizer.rs"
    ));
}

fn install_workflow_text_tokenizer(fixtures: &std::path::Path, package: &std::path::Path) {
    let metadata: Value = serde_yaml::from_str(
        &std::fs::read_to_string(package.join("inference_metadata.yaml")).unwrap(),
    )
    .unwrap();
    let mut widths = std::collections::BTreeSet::new();
    for component in metadata["pipeline"]["workflow"]["components"]
        .as_object()
        .unwrap()
        .values()
    {
        let Some(outputs) = component["ports"]["outputs"].as_object() else {
            continue;
        };
        for (port, contract) in outputs {
            if component["ports"]["roles"][port].as_str() == Some("logits") {
                let width = contract["shape"]
                    .as_array()
                    .and_then(|shape| shape.last())
                    .and_then(Value::as_u64)
                    .expect("fixture semantic logits output declares its actual vocabulary");
                widths.insert(usize::try_from(width).unwrap());
            }
        }
    }
    assert_eq!(
        widths.len(),
        1,
        "fixture text outputs must declare one unambiguous vocabulary"
    );
    let width = *widths.first().unwrap();
    workflow_tokenizer_fixture::install(fixtures, package, width).unwrap();
    let tokenizer =
        onnx_genai_model_io::Tokenizer::from_file(package.join("tokenizer.json")).unwrap();
    assert!(
        tokenizer.contiguous_token_id_prefix_len() >= width,
        "all real graph output IDs must have tokenizer spellings"
    );
}

/// An interpreted package's conversation survives the HTTP boundary.
///
/// A session is what a client holds across requests, so the property has to be
/// checked where a client actually is: three `POST /v1/completions` carrying the
/// same `X-Session-Id`, compared against one request carrying the whole
/// conversation. The engine-level test pins the same property; this one pins
/// that nothing between the socket and the interpreter drops the session.
fn workflow_session_package(scratch: &tempfile::TempDir) -> PathBuf {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let source = fixtures.join("onnx_genai_workflows/decoder");
    let destination = scratch.path().join("package");
    copy_tree(&source, &destination);
    // HTTP output must be decodable too, not only its prompt. Retain the tiny
    // prompt IDs while covering the actual graph's complete output head.
    install_workflow_text_tokenizer(&fixtures, &destination);
    destination
}

/// The same package with its declared conversation removed — what every
/// migrated interpreted decoder package looked like before this.
fn workflow_package_without_conversation(scratch: &tempfile::TempDir) -> PathBuf {
    let destination = workflow_session_package(scratch);
    let metadata = destination.join("inference_metadata.yaml");
    let mut document: Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata).expect("read metadata"))
            .expect("parse metadata");
    document["pipeline"]["workflow"]["state"]
        .as_object_mut()
        .expect("workflow declares state")
        .remove("conversation")
        .expect("the fixture declares a conversation");
    std::fs::write(
        &metadata,
        serde_yaml::to_string(&document).expect("serialize metadata"),
    )
    .expect("write metadata");
    destination
}

async fn chat_turn(
    router: axum::Router,
    session: Option<&str>,
    prompt: &str,
) -> (StatusCode, Value) {
    chat_turn_for(router, "workflow-multi-turn", session, prompt).await
}

async fn chat_turn_for(
    router: axum::Router,
    model: &str,
    session: Option<&str>,
    prompt: &str,
) -> (StatusCode, Value) {
    let mut builder = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(session) = session {
        builder = builder.header("x-session-id", session);
    }
    let response = router
        .oneshot(
            builder
                .body(Body::from(
                    json!({
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 3,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    (status, body)
}

fn session_tokens(body: &Value) -> u64 {
    body["session_token_count"]
        .as_u64()
        .unwrap_or_else(|| panic!("a session response reports its token count: {body}"))
}

/// Three turns in one session accumulate one conversation; a fourth id does not
/// see it; deleting the session releases it.
///
/// The arithmetic is what makes this non-vacuous. `usage.prompt_tokens` is what
/// this turn was actually prefilled with — the conversation plus the request —
/// and `session_token_count` is what the session holds afterwards, so the two
/// differ by exactly this turn's generation. A turn that restarted would be
/// prefilled with its own request alone, and both numbers would be short by
/// everything said before it.
#[tokio::test]
async fn chat_completions_continue_a_conversation_across_requests() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);

    let session = "sess-multi-turn";
    let mut turns = Vec::new();
    let mut previous = 0u64;
    for (index, prompt) in ["hello world", "the quick", "brown fox"].iter().enumerate() {
        let (status, body) = chat_turn(router.clone(), Some(session), prompt).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let prefill = body["usage"]["prompt_tokens"]
            .as_u64()
            .expect("prompt tokens");
        let generated = body["usage"]["completion_tokens"]
            .as_u64()
            .expect("completion tokens");
        assert!(
            prefill > previous,
            "turn {} is prefilled with the conversation ({previous}) and its own request: {body}",
            index + 1
        );
        assert_eq!(
            session_tokens(&body),
            prefill + generated,
            "the conversation after turn {} is what it was prefilled with plus what it \
             generated: {body}",
            index + 1
        );
        previous = prefill + generated;
        turns.push(body);
    }
    let third = turns.pop().expect("three turns");
    assert_eq!(third["session_id"].as_str(), Some(session));

    // A different id is a different conversation, from its first turn.
    let (status, isolated) = chat_turn(router.clone(), Some("sess-other"), "brown fox").await;
    assert_eq!(status, StatusCode::OK, "{isolated}");
    assert!(
        session_tokens(&isolated) < session_tokens(&third),
        "an independent session starts its own conversation"
    );
    assert_eq!(
        session_tokens(&isolated),
        isolated["usage"]["prompt_tokens"].as_u64().unwrap()
            + isolated["usage"]["completion_tokens"].as_u64().unwrap(),
        "a first turn is prefilled with its own request and nothing else"
    );

    // And the session the server handed out is released when it is deleted.
    let created = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::OK);
    let created: Value =
        serde_json::from_slice(&to_bytes(created.into_body(), usize::MAX).await.unwrap()).unwrap();
    let id = created["id"].as_str().expect("session id").to_string();
    let deleted = router
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/sessions/{id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
    let missing = router
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/sessions/{id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        missing.status(),
        StatusCode::NOT_FOUND,
        "a deleted session is gone, not emptied"
    );
}

/// A request with no session is unchanged by the package declaring one.
#[tokio::test]
async fn chat_completions_without_a_session_stay_stateless() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);

    let (first_status, first) = chat_turn(router.clone(), None, "hello world").await;
    let (second_status, second) = chat_turn(router.clone(), None, "hello world").await;
    assert_eq!(first_status, StatusCode::OK, "{first}");
    assert_eq!(second_status, StatusCode::OK, "{second}");
    assert!(first["session_token_count"].is_null());
    assert_eq!(
        first["usage"], second["usage"],
        "a stateless request leaves nothing behind for the next one"
    );
    assert_eq!(
        first["choices"][0]["message"]["content"],
        second["choices"][0]["message"]["content"]
    );
}

/// A package that cannot continue a conversation says so with a status a client
/// can act on.
///
/// 500 told a caller the server had failed and to retry something that will
/// never succeed. 409 says the request and the loaded package disagree, which
/// is what happened.
#[tokio::test]
async fn sessions_are_refused_with_a_conflict_for_a_package_that_cannot_continue_one() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_package_without_conversation(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);

    // The direct session endpoint.
    let created = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::CONFLICT);
    let body: Value =
        serde_json::from_slice(&to_bytes(created.into_body(), usize::MAX).await.unwrap()).unwrap();
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("scope: session"),
        "the refusal names what the package has to declare: {body}"
    );

    // And a completion that carries a session id, which creates one implicitly.
    let (status, chat) = chat_turn(router.clone(), Some("sess-refused"), "hello world").await;
    assert_eq!(status, StatusCode::CONFLICT, "{chat}");

    let completion = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-session-id", "sess-refused")
                .body(Body::from(
                    json!({
                        "model": "workflow-multi-turn",
                        "prompt": "hello world",
                        "max_tokens": 3,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(completion.status(), StatusCode::CONFLICT);

    // Stateless generation against the same package is unaffected: a package
    // with no conversation answers one question at a time, which is a fact
    // about it rather than a fault.
    let (status, stateless) = chat_turn(router, None, "hello world").await;
    assert_eq!(status, StatusCode::OK, "{stateless}");
}

/// A non-token workflow keeps its session handle.
///
/// A speech package has no conversation to lose, so refusing it a session would
/// make "sessions" a property of which package shape was loaded — which is the
/// caller-side split this runtime does not have.
#[tokio::test]
async fn sessions_still_open_for_a_package_that_publishes_no_tokens() {
    let router = app(speech_state_from("speech_wav", "workflow-sessions-speech"));
    let created = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::OK);
}

/// Concurrent turns of one conversation cannot lose an update.
///
/// Two turns that both read the conversation before either writes it would
/// leave the loser's prompt and generation nowhere, and nothing would report
/// that they were lost. The routing lease settles it by refusing, so each
/// racing turn either ran or said out loud that it did not: the conversation is
/// exactly what the *admitted* turns produce in series, and every turn that was
/// not admitted answered with a typed conflict naming the session.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_turns_on_one_session_do_not_lose_a_conversation() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());
    let session = "sess-concurrent";

    // The same prompt every time, so each admitted turn contributes an
    // identical number of request tokens and the expected total is exact
    // arithmetic rather than a bound.
    const TURNS: usize = 4;
    // A barrier rather than four spawns in a row: every task is released into
    // the router at the same instant, on a runtime with real threads, so the
    // race the lease exists to settle is actually run.
    let start = Arc::new(tokio::sync::Barrier::new(TURNS));
    let mut inflight = Vec::new();
    for _ in 0..TURNS {
        let router = router.clone();
        let start = start.clone();
        inflight.push(tokio::spawn(async move {
            start.wait().await;
            chat_turn(router, Some(session), "hello world").await
        }));
    }
    let mut generated = 0u64;
    let mut first_turn_prefill = u64::MAX;
    let mut conversation = 0u64;
    let mut admitted = 0u64;
    let mut refused = 0u64;
    for handle in inflight {
        let (status, body) = handle.await.expect("turn completed");
        match status {
            StatusCode::OK => {
                admitted += 1;
                generated += body["usage"]["completion_tokens"]
                    .as_u64()
                    .expect("generated");
                // Whichever turn ran first was prefilled with its own request
                // alone.
                first_turn_prefill = first_turn_prefill
                    .min(body["usage"]["prompt_tokens"].as_u64().expect("prefill"));
                conversation = conversation.max(session_tokens(&body));
            }
            StatusCode::CONFLICT => {
                refused += 1;
                assert_eq!(body["error"]["type"], "conflict_error", "{body}");
                assert!(
                    body["error"]["message"]
                        .as_str()
                        .expect("a refusal explains itself")
                        .contains(session),
                    "a refusal names the conversation it is about: {body}"
                );
            }
            other => panic!("a racing turn is admitted or refused, not {other}: {body}"),
        }
    }
    assert!(admitted >= 1, "somebody has to win the race");
    assert_eq!(admitted + refused, TURNS as u64);

    // Every admitted turn's request is in the conversation exactly once, and so
    // is every token it generated. A lost update leaves the total short by the
    // turn whose write was overwritten; a silently queued turn leaves it long.
    assert_eq!(
        conversation,
        first_turn_prefill * admitted + generated,
        "the conversation is every admitted turn's request and generation, once each"
    );

    // The race is over, so nothing may still be holding a lease.
    assert_eq!(leases_held(&state), 0, "a finished race leaves no lease");
    assert!(
        state.sessions.get(session).expect("registry").is_some(),
        "a refused turn does not take the conversation with it"
    );
}

/// How many sessions currently hold a turn lease, across every loaded model.
///
/// One map for the whole server, so this is the honest total rather than one
/// engine's view of it.
fn leases_held(state: &AppState) -> usize {
    state.sessions.leases().held()
}

/// The model-qualified binding a client id currently resolves to.
fn binding_of(state: &AppState, client_id: &str) -> crate::lease::ModelSessionPlacement {
    state
        .sessions
        .get(client_id)
        .expect("registry")
        .unwrap_or_else(|| panic!("{client_id} is registered"))
}

/// A turn already in flight refuses the next one instead of queueing it.
///
/// This is the whole of Phase 2 in one assertion. The lease a live turn holds
/// is taken here directly, which is exactly the guard a live turn carries, and
/// a second turn is raced against it on another thread: it must come back 409
/// *while the first is still holding*, not later and not 200. Queueing it
/// behind the first would be the pre-Phase-2 behaviour — a slow success that
/// reads a conversation the first turn is part-way through replacing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_second_turn_on_a_busy_session_is_refused_rather_than_queued() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());
    let session = "sess-busy";

    // One sequential turn establishes the conversation and its placement.
    let (status, first) = chat_turn(router.clone(), Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let established = session_tokens(&first);

    let engine = state
        .registry
        .resolve("")
        .expect("resolve default model")
        .expect("a model is loaded")
        .engine
        .clone();
    // Stand in for a turn in flight: this is the same guard `generate` carries.
    let held = state
        .sessions
        .acquire(binding_of(&state, session), session)
        .expect("an idle session is leasable");

    let start = Arc::new(tokio::sync::Barrier::new(2));
    let racer = tokio::spawn({
        let router = router.clone();
        let start = start.clone();
        async move {
            start.wait().await;
            chat_turn(router, Some(session), "hello world").await
        }
    });
    start.wait().await;
    let (status, body) = racer.await.expect("the racing turn answered");
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "a busy session refuses, it does not queue: {body}"
    );
    assert_eq!(body["error"]["type"], "conflict_error", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .expect("a refusal explains itself")
            .contains(session),
        "{body}"
    );

    // And the refused turn did no work on its way to being refused: it never
    // charged an admission permit, which is what distinguishes a refusal taken
    // before enqueue from one taken after the request was already queued.
    assert_eq!(
        engine.generation_capacity.available_permits(),
        usize::try_from(engine.generation_capacity_size).expect("capacity fits"),
        "a refused turn occupies no queue slot"
    );

    // The refusal cost the conversation nothing.
    assert_eq!(
        state
            .sessions
            .get(session)
            .expect("registry")
            .map(|binding| binding.placement().engine_session_id),
        Some(held.placement().engine_session_id),
        "a refused turn leaves the binding exactly where it was"
    );

    // And when the turn that held it ends, the session is ordinary again.
    drop(held);
    assert_eq!(leases_held(&state), 0);
    let (status, resumed) = chat_turn(router, Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{resumed}");
    assert!(
        session_tokens(&resumed) > established,
        "the conversation continued from where it was: {resumed}"
    );
}

/// Two different conversations do not refuse each other.
///
/// The lease is keyed by session, so distinct sessions are behaviour-identical
/// to before: both are admitted. They may still execute one after the other —
/// this phase adds no parallelism — but neither is ever told it conflicts.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn turns_on_distinct_sessions_are_all_admitted() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());

    const SESSIONS: [&str; 4] = ["sess-a", "sess-b", "sess-c", "sess-d"];
    let start = Arc::new(tokio::sync::Barrier::new(SESSIONS.len()));
    let mut inflight = Vec::new();
    for session in SESSIONS {
        let router = router.clone();
        let start = start.clone();
        inflight.push(tokio::spawn(async move {
            start.wait().await;
            chat_turn(router, Some(session), "hello world").await
        }));
    }
    for handle in inflight {
        let (status, body) = handle.await.expect("turn completed");
        assert_eq!(
            status,
            StatusCode::OK,
            "distinct conversations never conflict: {body}"
        );
    }
    assert_eq!(leases_held(&state), 0);
    for session in SESSIONS {
        assert!(
            state.sessions.get(session).expect("registry").is_some(),
            "{session} kept its binding"
        );
    }
}

/// A stateless request is untouched by any of this.
///
/// Requests that carry no session take no lease, so racing them cannot refuse
/// them — including while a session on the same engine is mid-turn.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stateless_requests_take_no_lease_and_are_never_refused() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());

    let (status, first) =
        chat_turn(router.clone(), Some("sess-stateless-peer"), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let held = state
        .sessions
        .acquire(
            binding_of(&state, "sess-stateless-peer"),
            "sess-stateless-peer",
        )
        .expect("an idle session is leasable");

    let start = Arc::new(tokio::sync::Barrier::new(3));
    let mut inflight = Vec::new();
    for _ in 0..2 {
        let router = router.clone();
        let start = start.clone();
        inflight.push(tokio::spawn(async move {
            start.wait().await;
            chat_turn(router, None, "hello world").await
        }));
    }
    start.wait().await;
    for handle in inflight {
        let (status, body) = handle.await.expect("turn completed");
        assert_eq!(
            status,
            StatusCode::OK,
            "a stateless turn is never refused: {body}"
        );
    }
    assert_eq!(leases_held(&state), 1, "only the held session has a lease");
    drop(held);
    assert_eq!(leases_held(&state), 0);
}

/// Deleting a session mid-turn is refused, not raced.
///
/// Close is a mutation of the conversation, so it takes the same lease a turn
/// does. A delete that raced a live turn would free the engine session the turn
/// is still writing, and would let the client id be handed to a new
/// conversation while the old one was still running.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deleting_a_session_during_a_turn_is_refused_and_the_session_survives() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());
    let session = "sess-delete-race";

    let (status, first) = chat_turn(router.clone(), Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let held = state
        .sessions
        .acquire(binding_of(&state, session), session)
        .expect("an idle session is leasable");

    let start = Arc::new(tokio::sync::Barrier::new(2));
    let deleter = tokio::spawn({
        let router = router.clone();
        let start = start.clone();
        async move {
            start.wait().await;
            let response = router
                .oneshot(
                    Request::builder()
                        .method("DELETE")
                        .uri(format!("/v1/sessions/{session}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let body: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                    .unwrap();
            (status, body)
        }
    });
    start.wait().await;
    let (status, body) = deleter.await.expect("the delete answered");
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["type"], "conflict_error", "{body}");
    assert!(
        state.sessions.get(session).expect("registry").is_some(),
        "a refused delete does not remove the binding"
    );

    // Once the turn ends the delete goes through, and the id is free again.
    drop(held);
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/sessions/{session}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    assert!(state.sessions.get(session).expect("registry").is_none());
    assert_eq!(leases_held(&state), 0);
}

// ── Phase 2: one lease map, across every loaded model ───────────────────────

fn handle_for(state: &AppState, model: &str) -> Arc<crate::registry::ModelHandle> {
    state
        .registry
        .resolve(model)
        .expect("registry")
        .unwrap_or_else(|| panic!("{model} is loaded"))
}

/// Two loaded models, one real engine session opened and bound in each.
///
/// The fixture exists to reproduce the collision that makes a model-blind lease
/// key wrong. Every engine numbers its sessions from its own counter and every
/// worker pool starts at worker 0. The first sessions therefore have identical
/// worker/local numbers, but distinct model-instance authorities. Return both
/// actual placements so every operation uses its owner's provenance while
/// still reproducing the collision a model-blind key would get wrong.
async fn colliding_two_model_sessions(
    config: ServerConfig,
) -> (
    AppState,
    (
        crate::worker::SessionPlacement,
        crate::worker::SessionPlacement,
    ),
) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-a".to_string(),
            path: path.clone().into(),
            eager: true,
            warmup: false,
        },
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-b".to_string(),
            path: path.into(),
            eager: true,
            warmup: false,
        },
    ];
    let state = AppState::load_from_specs(specs, config).expect("load two tiny-llm fixtures");
    let a = handle_for(&state, "model-a");
    let b = handle_for(&state, "model-b");
    let placement_a = a.engine.create_session().await.expect("model-a session");
    let placement_b = b.engine.create_session().await.expect("model-b session");
    assert_eq!(
        placement_a.worker, placement_b.worker,
        "both real pools start at worker zero"
    );
    assert_eq!(
        placement_a.engine_session_id, placement_b.engine_session_id,
        "the fixture must reproduce actual worker-local session ID collisions"
    );
    assert_ne!(
        placement_a.instance(),
        placement_b.instance(),
        "distinct model incarnations must remain separate authorities even when worker/local IDs collide"
    );
    state
        .sessions
        .insert("sess-on-a".to_string(), a.engine.binding(placement_a))
        .expect("bind model-a's session");
    state
        .sessions
        .insert("sess-on-b".to_string(), b.engine.binding(placement_b))
        .expect("bind model-b's session");
    (state, (placement_a, placement_b))
}

/// `DELETE` closes the conversation on the model that owns it.
///
/// The route used to resolve the *default* model and close there. With two
/// models loaded and their placements collided, that closed model-a's
/// conversation whenever a client deleted model-b's — destroying a live
/// conversation nobody asked about while leaving the one that was asked about
/// running, and orphaned.
#[tokio::test]
async fn deleting_a_session_closes_it_on_the_model_that_owns_it() {
    let (state, (placement_a, placement_b)) =
        colliding_two_model_sessions(ServerConfig::default()).await;
    let router = app(state.clone());
    let a = handle_for(&state, "model-a");
    let b = handle_for(&state, "model-b");

    let response = router
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/sessions/sess-on-b")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    assert!(state.sessions.get("sess-on-b").expect("registry").is_none());
    assert_eq!(leases_held(&state), 0, "the close released its lease");

    // model-b's engine no longer has the session, because that is the one that
    // was closed.
    let lease = state
        .sessions
        .acquire(b.engine.binding(placement_b), "sess-on-b")
        .expect("nothing holds it");
    let error = b
        .engine
        .close_session(lease)
        .await
        .expect_err("the DELETE already closed it on model-b");
    assert!(error.to_string().contains("not found"), "{error}");

    // model-a's identically placed conversation was never touched.
    let lease = state
        .sessions
        .acquire(a.engine.binding(placement_a), "sess-on-a")
        .expect("idle");
    a.engine
        .close_session(lease)
        .await
        .expect("model-a's session is exactly where it was");
}

/// A lease taken on one model cannot be spent on another.
///
/// The guard names the model it leased, and the driver checks that name before
/// it destroys anything. This is the backstop for the whole model-qualified
/// key: even if a future caller resolved the wrong engine, the close is refused
/// rather than performed on the wrong conversation.
#[tokio::test]
async fn a_lease_from_one_model_cannot_close_another_models_session() {
    let (state, (placement_a, _placement_b)) =
        colliding_two_model_sessions(ServerConfig::default()).await;
    let a = handle_for(&state, "model-a");
    let b = handle_for(&state, "model-b");

    let lease = state
        .sessions
        .acquire(a.engine.binding(placement_a), "sess-on-a")
        .expect("idle");
    let error = b
        .engine
        .close_session(lease)
        .await
        .expect_err("model-b must refuse a lease it did not issue");
    assert!(
        error
            .to_string()
            .contains("cannot be closed on model 'model-b'"),
        "{error}"
    );

    // And the conversation the refused close named is still there.
    let lease = state
        .sessions
        .acquire(a.engine.binding(placement_a), "sess-on-a")
        .expect("the refused close released its lease");
    a.engine
        .close_session(lease)
        .await
        .expect("model-a's session survived the refusal");
}

/// Eviction never takes another model's live conversation, refuses when every
/// binding is busy, and closes what it does take on the right engine.
///
/// Three properties in one arc, because they are one arc: a full registry has
/// to choose a victim, that choice has to skip whatever has a turn in flight
/// regardless of which model it belongs to, and when there is nothing to choose
/// the answer is a refusal rather than a quiet overshoot of `max_sessions`.
#[tokio::test]
async fn eviction_across_models_skips_live_conversations_and_refuses_when_all_are_busy() {
    let (state, (placement_a, placement_b)) = colliding_two_model_sessions(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        max_sessions: 2,
        ..ServerConfig::default()
    })
    .await;
    let a = handle_for(&state, "model-a");
    let b = handle_for(&state, "model-b");

    // A turn in flight on model-b's session, and model-b's binding made the
    // least recently accessed one: the obvious victim, and the wrong one.
    let turn_on_b = state
        .sessions
        .acquire(b.engine.binding(placement_b), "sess-on-b")
        .expect("a turn on model-b");
    state
        .sessions
        .get("sess-on-a")
        .expect("registry")
        .expect("still bound");

    let second_on_a = a
        .engine
        .create_session()
        .await
        .expect("another model-a session");
    let evicted = state
        .sessions
        .insert("sess-on-a-2".to_string(), a.engine.binding(second_on_a))
        .expect("room can be made")
        .expect("something had to go");
    assert_eq!(
        evicted.model().as_str(),
        "model-a",
        "the live model-b conversation is skipped, however old it is",
    );
    assert_eq!(evicted.placement(), placement_a);
    // Closed on the model the guard names — which for a collided placement is
    // the only thing that distinguishes it from destroying model-b's.
    a.engine
        .close_session(evicted)
        .await
        .expect("the evicted conversation is closed on its own engine");
    assert_eq!(state.sessions.len(), 2, "the bound holds");

    // Now every bound conversation has a turn in flight, so there is no victim.
    let turn_on_a = state
        .sessions
        .acquire(a.engine.binding(second_on_a), "sess-on-a-2")
        .expect("a turn on model-a");
    let second_on_b = b
        .engine
        .create_session()
        .await
        .expect("another model-b session");
    let refused = state
        .sessions
        .insert("sess-on-b-2".to_string(), b.engine.binding(second_on_b))
        .expect_err("a bound that yields under load is not a bound");
    assert!(matches!(
        refused,
        crate::session::SessionRegistryError::AtCapacity { bound: 2 }
    ));
    assert_eq!(
        state.sessions.len(),
        2,
        "the registry never went over its bound, even transiently",
    );

    // The refusal is transient: model-b's turn ends, and its binding becomes
    // the victim it always was — closed on model-b's engine.
    drop(turn_on_b);
    let evicted = state
        .sessions
        .insert("sess-on-b-2".to_string(), b.engine.binding(second_on_b))
        .expect("room can be made again")
        .expect("something had to go");
    assert_eq!(evicted.model().as_str(), "model-b");
    assert_eq!(evicted.placement(), placement_b);
    b.engine
        .close_session(evicted)
        .await
        .expect("model-b's conversation is closed on model-b");
    assert_eq!(state.sessions.len(), 2);

    drop(turn_on_a);
    assert_eq!(leases_held(&state), 0, "nothing leaked a lease");
}

/// A session id from one model is refused on another, not silently continued
/// into whatever conversation shares its placement there.
#[tokio::test]
async fn a_session_bound_to_one_model_is_refused_on_another() {
    let (state, _placement) = colliding_two_model_sessions(ServerConfig::default()).await;
    let router = app(state.clone());

    let (status, body) = chat_turn_for(router, "model-a", Some("sess-on-b"), "hello").await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "model-a must not generate into model-b's conversation: {body}"
    );
    assert_eq!(body["error"]["type"], "conflict_error", "{body}");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains("model-b"), "{body}");
    assert!(message.contains("model-a"), "{body}");
    assert_eq!(leases_held(&state), 0, "a refusal takes no lease with it");
}

/// A full registry whose every conversation is busy refuses a new session
/// instead of admitting one over the bound.
///
/// `max_sessions` is what an operator sized the server's session memory
/// against. Admitting one anyway left the registry permanently at `max + k` —
/// nothing ever walks it back down, because the next insert evicts one and adds
/// one. The refusal is a 429 for the same reason every other "at capacity"
/// answer here is: the request succeeds unchanged once any turn ends.
#[tokio::test]
async fn creating_a_session_when_every_conversation_is_busy_is_refused_not_overshot() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            max_sessions: 1,
            ..ServerConfig::default()
        },
    )
    .expect("load fixture with a one-session bound");
    let router = app(state.clone());

    let first = create_http_session(&router).await;
    assert_eq!(state.sessions.len(), 1);
    let turn = state
        .sessions
        .acquire(binding_of(&state, &first), &first)
        .expect("a turn on the only session");

    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(
        response.headers().contains_key("retry-after"),
        "a transient capacity refusal says when to come back",
    );
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(body["error"]["type"], "resource_limit_error", "{body}");
    assert_eq!(
        state.sessions.len(),
        1,
        "the refused create left the registry at its bound, not over it",
    );
    assert!(
        state.sessions.get(&first).expect("registry").is_some(),
        "and it did not close the live conversation to make room",
    );

    // Once the turn ends the same request succeeds, by evicting — and the
    // registry is still at exactly its bound.
    drop(turn);
    let second = create_http_session(&router).await;
    assert_ne!(second, first);
    assert_eq!(state.sessions.len(), 1);
    assert!(state.sessions.get(&first).expect("registry").is_none());
    assert_eq!(leases_held(&state), 0);
}

async fn create_http_session(router: &axum::Router) -> String {
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    body["id"].as_str().expect("a session id").to_string()
}

/// A request that fails admission must not open a session, and must not evict
/// somebody else's.
///
/// Counting the conversation before admission is right; *creating* the session
/// before admission was not. A client whose requests are all rejected would
/// otherwise destroy one live conversation per rejection once the registry is
/// full, and strand an engine session it never used.
#[tokio::test]
async fn a_rejected_request_neither_opens_nor_evicts_a_session() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());

    // A live conversation.
    let (status, first) = chat_turn(router.clone(), Some("sess-live"), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let live = state
        .sessions
        .get("sess-live")
        .expect("registry")
        .expect("the live session is registered");

    // A request that cannot be admitted: more output than the model's context.
    let rejected = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-session-id", "sess-rejected")
                .body(Body::from(
                    json!({
                        "model": "workflow-multi-turn",
                        "messages": [{"role": "user", "content": "hello world"}],
                        "max_tokens": 1_000_000,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rejected.status(), StatusCode::BAD_REQUEST);

    assert_eq!(
        state.sessions.get("sess-rejected").expect("registry"),
        None,
        "a rejected request opens no session"
    );
    assert_eq!(
        state.sessions.get("sess-live").expect("registry"),
        Some(live),
        "a rejected request evicts nobody"
    );

    // And the live conversation still continues.
    let (status, second) = chat_turn(router, Some("sess-live"), "the quick").await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert!(session_tokens(&second) > session_tokens(&first));
}

/// A fill-in-the-middle completion is not a turn in a conversation, and never
/// opens one.
///
/// The route refuses the combination outright, and `conversational_session_id`
/// is the second answer to the same question for any caller that reaches
/// `run_completion` another way: the FIM submit path takes no session, so
/// opening one would claim an LRU slot — closing another client's live
/// conversation once the registry is full — for a request that never touches it.
#[tokio::test]
async fn a_fim_completion_carrying_a_session_id_opens_no_session() {
    let (_package, state) = tiny_fim_state();
    let router = app(state.clone());

    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-session-id", "sess-fim")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "prompt": "prefix",
                        "suffix": "suffix",
                        "max_tokens": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        StatusCode::BAD_REQUEST,
        "a FIM completion cannot be a turn in a conversation"
    );
    assert_eq!(
        state.sessions.get("sess-fim").expect("registry"),
        None,
        "and it opens no session on its way to being refused"
    );

    // Without the header the same request is an ordinary FIM completion.
    let plain = app(state.clone())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "prompt": "prefix",
                        "suffix": "suffix",
                        "max_tokens": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let plain = assert_fim_ok(plain).await;
    assert_eq!(plain.status(), StatusCode::OK);
}

/// An ORT decode-core session appends each request behind its retained KV.
#[tokio::test]
async fn an_ort_decode_core_session_is_charged_for_what_it_attends() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("load fixture");
    let router = app(state);
    let session = "sess-decode-core";

    let (status, first) = chat_turn_for(router.clone(), "tiny-llm", Some(session), "hello").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let first_prompt = first["usage"]["prompt_tokens"]
        .as_u64()
        .expect("prompt tokens");
    let retained = session_tokens(&first);
    assert_eq!(
        retained,
        first_prompt
            + first["usage"]["completion_tokens"]
                .as_u64()
                .expect("generated"),
        "the session retains this turn's prompt and generation: {first}"
    );

    let (status, second) = chat_turn_for(router, "tiny-llm", Some(session), "hello").await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_eq!(
        second["usage"]["prompt_tokens"]
            .as_u64()
            .expect("prompt tokens"),
        first_prompt + retained,
        "the continuing turn is charged the sequence it is appended to: {second}"
    );
}

/// A conversation beyond the model window is refused rather than returning an
/// empty successful completion.
#[tokio::test]
async fn a_decode_core_conversation_past_the_window_is_refused_not_answered_empty() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("load fixture");
    let router = app(state);
    let session = "sess-decode-core-window";
    let message = "the quick brown fox jumps over the lazy dog";

    let (status, first) = chat_turn_for(router.clone(), "tiny-llm", Some(session), message).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert!(
        first["usage"]["completion_tokens"]
            .as_u64()
            .expect("generated")
            > 0,
        "the first turn generates: {first}"
    );

    let (status, second) = chat_turn_for(router, "tiny-llm", Some(session), message).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{second}");
    assert!(
        second["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("context limit"),
        "the refusal names the limit it hit: {second}"
    );
}

/// A lease the graph carries is not in front of the prompt, so it is not
/// charged.
///
/// This is the half of the accounting that is genuinely zero: a loop-carried or
/// group-held lease lives in a cache the package bounds itself. Charging a
/// request for it would refuse turns for context they do not occupy.
#[tokio::test]
async fn a_graph_carried_lease_is_not_charged_against_the_prompt() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    // Drop the prompt continuation and session-scope a loop-carried cache cell,
    // so the session is carried inside the graph instead.
    let metadata = package.join("inference_metadata.yaml");
    let mut document: Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata).expect("read metadata"))
            .expect("parse metadata");
    let state_cells = document["pipeline"]["workflow"]["state"]
        .as_object_mut()
        .expect("workflow declares state");
    state_cells.remove("conversation").expect("a conversation");
    let cache = state_cells.get_mut("cache_0").expect("a cache cell");
    cache["scope"] = Value::String("session".into());
    cache["release_boundary"] = Value::String("session".into());
    std::fs::write(
        &metadata,
        serde_yaml::to_string(&document).expect("serialize metadata"),
    )
    .expect("write metadata");

    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);
    let session = "sess-graph-carried";

    let (status, first) = chat_turn(router.clone(), Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let first_prompt = first["usage"]["prompt_tokens"]
        .as_u64()
        .expect("prompt tokens");

    let (status, second) = chat_turn(router, Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_eq!(
        second["usage"]["prompt_tokens"]
            .as_u64()
            .expect("prompt tokens"),
        first_prompt,
        "a lease carried inside the graph is not in front of the prompt: {second}"
    );
}

/// A prompt-continuation package *is* charged for the conversation, because it
/// really is prefilled again.
///
/// The same two-turn shape as the decode-core case, and the opposite answer:
/// here the second turn's prompt is its own request *plus* everything the first
/// turn left behind, because that is what the runtime puts in front of it.
#[tokio::test]
async fn a_prompt_continuation_turn_is_charged_for_what_is_prepended() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);
    let session = "sess-prepended";

    let (status, first) = chat_turn(router.clone(), Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let first_prompt = first["usage"]["prompt_tokens"]
        .as_u64()
        .expect("prompt tokens");
    let conversation = session_tokens(&first);

    let (status, second) = chat_turn(router, Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{second}");
    let second_prompt = second["usage"]["prompt_tokens"]
        .as_u64()
        .expect("prompt tokens");

    assert_eq!(
        second_prompt,
        first_prompt + conversation,
        "a prepended conversation is part of what the turn is prefilled with"
    );
    assert_eq!(
        session_tokens(&second),
        second_prompt
            + second["usage"]["completion_tokens"]
                .as_u64()
                .expect("generated"),
        "and the conversation it leaves is what it was prefilled with plus what it generated"
    );
}

/// A capability refusal is not a server error, and its body says so.
///
/// `error.type` is what a client branches on. Reporting a package that will
/// never serve a request under the same `server_error` as a crash told callers
/// to retry something that cannot succeed.
#[tokio::test]
async fn a_capability_refusal_body_names_the_disagreement_not_a_fault() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_package_without_conversation(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");

    let created = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::CONFLICT);
    let body: Value =
        serde_json::from_slice(&to_bytes(created.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(
        body["error"]["type"].as_str(),
        Some("conflict_error"),
        "a capability refusal is a conflict, not a server fault: {body}"
    );
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("scope: session"),
        "and it names what the package has to declare: {body}"
    );
}

/// A conversation past the bound its package declares is refused 4xx, typed.
///
/// The status is read off the engine's own error variant, so it cannot drift
/// with the wording of a message — which is how it used to be decided.
#[tokio::test]
async fn a_conversation_past_its_bound_is_a_typed_client_error() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    // Narrow only the conversation's own bound, so the caches keep theirs.
    let metadata = package.join("inference_metadata.yaml");
    let mut document: Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata).expect("read metadata"))
            .expect("parse metadata");
    document["pipeline"]["workflow"]["inputs"]["package.conversation_limit"] = json!({
        "contract": {"dtype": "int64", "shape": [1]},
        "role": {"kind": "opaque"},
        "source": {"kind": "literal"},
        "required": false,
        "default": 6
    });
    document["pipeline"]["workflow"]["state"]["conversation"]["recurrence"]["max"] =
        Value::String("package.conversation_limit".into());
    std::fs::write(
        &metadata,
        serde_yaml::to_string(&document).expect("serialize metadata"),
    )
    .expect("write metadata");

    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);
    let session = "sess-over-bound";

    // The first turn fits; the second cannot.
    let (status, first) = chat_turn(router.clone(), Some(session), "hello").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (status, second) = chat_turn(router, Some(session), "hello").await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "a conversation past its declared bound is the caller's to shorten: {second}"
    );
    assert_eq!(
        second["error"]["type"].as_str(),
        Some("invalid_request_error"),
        "{second}"
    );
    assert!(
        second["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("declares a bound of 6"),
        "the refusal names the bound: {second}"
    );
}

/// A turn that fails gives the lease back.
///
/// The refusal a failed turn deserves is the one it failed for. If the guard
/// leaked on the error path, the *next* turn on that session would be answered
/// 409 forever, and the conversation would be unusable without a delete.
#[tokio::test]
async fn a_failed_turn_releases_its_lease() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    // Narrow the conversation's own bound so the second turn cannot fit.
    let metadata = package.join("inference_metadata.yaml");
    let mut document: Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata).expect("read metadata"))
            .expect("parse metadata");
    document["pipeline"]["workflow"]["inputs"]["package.conversation_limit"] = json!({
        "contract": {"dtype": "int64", "shape": [1]},
        "role": {"kind": "opaque"},
        "source": {"kind": "literal"},
        "required": false,
        "default": 6
    });
    document["pipeline"]["workflow"]["state"]["conversation"]["recurrence"]["max"] =
        Value::String("package.conversation_limit".into());
    std::fs::write(
        &metadata,
        serde_yaml::to_string(&document).expect("serialize metadata"),
    )
    .expect("write metadata");

    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());
    let session = "sess-failing";

    let (status, first) = chat_turn(router.clone(), Some(session), "hello").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_eq!(leases_held(&state), 0, "a finished turn holds nothing");

    for attempt in 0..3 {
        let (status, body) = chat_turn(router.clone(), Some(session), "hello").await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "attempt {attempt} must fail for the bound it broke, not for a leaked lease: {body}"
        );
        assert_eq!(
            body["error"]["type"].as_str(),
            Some("invalid_request_error"),
            "{body}"
        );
        assert_eq!(
            leases_held(&state),
            0,
            "attempt {attempt} left a lease behind"
        );
    }
}

/// A client that walks away does not lock its own conversation out.
///
/// Dropping the request future is the cancellation path: the guard is not held
/// by that future, it rides in the command, so the worker that is part-way
/// through the turn still releases it exactly once when the turn ends. A guard
/// held by the route future instead would either leak here or — worse — be
/// released while the engine was still writing the conversation.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cancelled_client_does_not_leak_its_session_lease() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());
    let session = "sess-cancelled";

    // Establish the conversation so the abandoned turn is a continuation.
    let (status, first) = chat_turn(router.clone(), Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");

    // The abort has to land while the lease is held, which is the window the
    // guard exists to survive. Hitting that window from outside is racy — a turn
    // this small can finish before `abort` is delivered — so wait for the lease
    // to appear before aborting and retry when the turn wins anyway. Retrying is
    // what makes the test deterministic without making it a timing assertion:
    // the invariant below is checked on every attempt, and the loop only exists
    // to guarantee at least one attempt was a real mid-turn cancellation.
    let mut cancelled_mid_turn = false;
    let mut admitted = None;
    for attempt in 0..32 {
        let abandoned = tokio::spawn({
            let router = router.clone();
            async move { chat_turn(router, Some(session), "hello world").await }
        });

        for _ in 0..1_000 {
            if leases_held(&state) == 1 {
                break;
            }
            tokio::task::yield_now().await;
        }
        abandoned.abort();

        match abandoned.await {
            Err(joined) if joined.is_cancelled() => cancelled_mid_turn = true,
            Err(joined) => std::panic::resume_unwind(joined.into_panic()),
            // The turn beat the abort. Not the case under test, but the lease
            // still has to have come back, so fall through and check it.
            Ok((status, body)) => {
                assert_eq!(status, StatusCode::OK, "attempt {attempt}: {body}");
            }
        }

        // The turn that was abandoned may still be running on the worker. What
        // must be true is that it ends, and that ending gives the lease back —
        // so the next turn is admitted rather than refused forever.
        let mut next = None;
        for _ in 0..200 {
            let (status, body) = chat_turn(router.clone(), Some(session), "hello world").await;
            match status {
                StatusCode::OK => {
                    next = Some(body);
                    break;
                }
                StatusCode::CONFLICT => tokio::time::sleep(Duration::from_millis(25)).await,
                other => panic!("attempt {attempt}: unexpected {other}: {body}"),
            }
        }
        let next = next.unwrap_or_else(|| {
            panic!("attempt {attempt}: the abandoned turn never released its lease")
        });
        assert_eq!(
            leases_held(&state),
            0,
            "attempt {attempt} left a lease behind",
        );
        admitted = Some(next);

        if cancelled_mid_turn {
            break;
        }
    }

    assert!(
        cancelled_mid_turn,
        "no attempt managed to abort a turn while its lease was held",
    );
    let admitted = admitted.expect("at least one attempt ran");
    assert!(session_tokens(&admitted) > 0, "{admitted}");
    assert_eq!(leases_held(&state), 0, "nothing is left leased");
    assert!(
        state.sessions.get(session).expect("registry").is_some(),
        "and the conversation is still registered"
    );
}

/// A busy exclusive session is a 409 a client can retry; an over-bound
/// conversation is a 400 it cannot.
///
/// Both are the same engine type and the same driver failure kind, so the status
/// has to come from the variant. Pinning them together is what stops a later
/// edit collapsing them onto one code.
#[test]
fn capability_refusals_map_to_the_status_their_variant_means() {
    use onnx_genai_engine::PackageExecutionError;

    let dynamic = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::RuntimeSamplingUnavailable {
            field: "dynatemp_range".into(),
            reason: onnx_genai_engine::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
        },
    ));
    let response = crate::routes::generation_failure(dynamic);
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    assert!(response.message.contains("dynatemp_range"));

    let replacement = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::NativePromptReplacementUnavailable,
    ));
    let response = crate::routes::generation_failure(replacement);
    assert_eq!(response.status, StatusCode::CONFLICT);
    assert!(response.message.contains("refused before mutation"));

    let no_state = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::NoSessionState,
    ));
    let response = crate::routes::generation_failure(no_state);
    assert_eq!(response.status, StatusCode::CONFLICT);
    assert_eq!(response.kind, "conflict_error");

    let dflash = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::DFlashExecutionUnavailable {
            version: "1".to_string(),
        },
    ));
    let response = crate::routes::generation_failure(dflash);
    assert_eq!(response.status, StatusCode::CONFLICT);
    assert_eq!(response.kind, "conflict_error");
    assert!(response.message.contains("onnx-genai.dflash-flat-block@1"));

    let candidate_tree = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::CandidateTreeExecutionUnavailable {
            version: "2".to_string(),
            reason: "unsupported verifier ABI".to_string(),
        },
    ));
    let response = crate::routes::generation_failure(candidate_tree);
    assert_eq!(response.status, StatusCode::CONFLICT);
    assert_eq!(response.kind, "conflict_error");
    assert!(response.message.contains("onnx-genai.speculative@2"));

    let dflash_raw = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::DFlashRawWorkflowApi {
            operation: "run_pipeline".to_string(),
        },
    ));
    let response = crate::routes::generation_failure(dflash_raw);
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    assert_eq!(response.kind, "invalid_request_error");
    assert!(response.message.contains("run_pipeline"));

    let busy = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::ExclusiveLeaseConflict {
            session: "shared".to_string(),
        },
    ));
    let response = crate::routes::generation_failure(busy);
    assert_eq!(response.status, StatusCode::CONFLICT);
    assert_eq!(response.kind, "conflict_error");
    // The structured field, not the sentence: nothing may depend on wording.
    assert!(response.message.contains("shared"));

    let over_bound = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::ConversationOverBound {
            cell: "conversation".to_string(),
            requested: 12,
            bound: 6,
        },
    ));
    let response = crate::routes::generation_failure(over_bound);
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    assert_eq!(response.kind, "invalid_request_error");
    assert_eq!(
        response.message,
        PackageExecutionError::ConversationOverBound {
            cell: "conversation".to_string(),
            requested: 12,
            bound: 6,
        }
        .to_string()
    );

    // An ordinary failure is still a server error, so the new kind cannot
    // swallow a real fault.
    let internal =
        crate::driver::DriverFailure::from_engine_error(&anyhow::anyhow!("forward pass failed"));
    let response = crate::routes::generation_failure(internal);
    assert_eq!(response.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(response.kind, "server_error");
}

/// All three session refusals, on both paths that can raise them, asserted on
/// status *and* on the body a client branches on.
///
/// One test, because the three are only meaningful against each other: a client
/// has to tell "this package will never do that" (409, and it is `NoSessionState`
/// on `/v1/sessions` or on an `X-Session-Id` request) from "shorten this turn"
/// (400) from "try again in a moment" (409). Statuses come from the typed
/// variant, never from a message.
#[tokio::test]
async fn every_session_refusal_reports_a_status_and_a_type_a_client_can_branch_on() {
    // 1. NoSessionState — the package declares no conversation at all.
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_package_without_conversation(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);

    for (path, response) in [
        (
            "/v1/sessions",
            router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/sessions")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap(),
        ),
        (
            "x-session-id chat",
            router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .header("x-session-id", "sess-no-state")
                        .body(Body::from(
                            json!({
                                "model": "workflow-multi-turn",
                                "messages": [{"role": "user", "content": "hello world"}],
                                "max_tokens": 2
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap(),
        ),
        (
            "x-session-id completions",
            router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .header("x-session-id", "sess-no-state")
                        .body(Body::from(
                            json!({
                                "model": "workflow-multi-turn",
                                "prompt": "hello world",
                                "max_tokens": 2
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap(),
        ),
    ] {
        assert_eq!(response.status(), StatusCode::CONFLICT, "{path}");
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(
            body["error"]["type"].as_str(),
            Some("conflict_error"),
            "{path}: {body}"
        );
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("scope: session"),
            "{path}: {body}"
        );
    }

    // 2. ConversationOverBound — a turn the package's own bound refuses.
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let metadata = package.join("inference_metadata.yaml");
    let mut document: Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata).expect("read metadata"))
            .expect("parse metadata");
    document["pipeline"]["workflow"]["inputs"]["package.conversation_limit"] = json!({
        "contract": {"dtype": "int64", "shape": [1]},
        "role": {"kind": "opaque"},
        "source": {"kind": "literal"},
        "required": false,
        "default": 6
    });
    document["pipeline"]["workflow"]["state"]["conversation"]["recurrence"]["max"] =
        Value::String("package.conversation_limit".into());
    std::fs::write(
        &metadata,
        serde_yaml::to_string(&document).expect("serialize metadata"),
    )
    .expect("write metadata");
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());

    let (status, first) = chat_turn(router.clone(), Some("sess-bound"), "hello").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (status, second) = chat_turn(router.clone(), Some("sess-bound"), "hello").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{second}");
    assert_eq!(
        second["error"]["type"].as_str(),
        Some("invalid_request_error"),
        "{second}"
    );
    assert!(
        second["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("declares a bound of 6"),
        "{second}"
    );

    // 3. ExclusiveLeaseConflict — a real turn on a session that already has
    //    one, answered over HTTP rather than constructed by hand. This is the
    //    variant that used to be unreachable, and the same session is used on
    //    purpose: an over-bound conversation answers 400 when it is idle and
    //    409 when it is busy, because the lease is decided in the routing layer
    //    before the turn is ever evaluated against the package.
    let busy = state
        .sessions
        .acquire(binding_of(&state, "sess-bound"), "sess-bound")
        .expect("an idle session is leasable");
    let (status, conflict) = chat_turn(router, Some("sess-bound"), "hello").await;
    assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
    assert_eq!(
        conflict["error"]["type"].as_str(),
        Some("conflict_error"),
        "{conflict}"
    );
    assert!(
        conflict["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("sess-bound"),
        "{conflict}"
    );
    drop(busy);
}

fn fixture_tokenizer() -> onnx_genai_model_io::Tokenizer {
    onnx_genai_model_io::Tokenizer::from_file(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
    )
    .unwrap()
}

mod llama_compat {
    use super::*;

    async fn call(
        router: axum::Router,
        method: &str,
        path: &str,
        body: Value,
    ) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    fn startup_constraint_fixture() -> tempfile::TempDir {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        copy_tree(&source, scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for (id, text) in [(5, "\"world\""), (6, "\"hello\""), (7, "{}")] {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(id))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            vocab.insert(text.into(), json!(id));
        }
        // GBNF consumes actual bytes; declare the lossless decoder contract
        // used by the dedicated gbnf_wire fixture rather than guessing pieces.
        tokenizer["decoder"] = json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false});
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        scratch
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn preset_output_defaults_isolate_real_native_models_and_protocol_presence() {
        let scratch = startup_constraint_fixture();
        let parsed = crate::model_preset::ModelPresets::parse(
            std::path::Path::new("two-model-policy.ini"),
            br#"[*]
grammar=root ::= "\"world\""
[WORLD]
json-schema={"const":"world"}
[HELLO]
grammar=root ::= "\"hello\""
"#,
        )
        .unwrap();
        let specs = ["WORLD", "HELLO"]
            .into_iter()
            .map(|id| crate::ModelSpec {
                id: id.into(),
                path: std::sync::Arc::from(scratch.path()),
                package_variant: None,
                eager: true,
                warmup: false,
                preset: Some(
                    crate::ModelPresetRuntime::resolve(
                        &parsed.layered(id, &Default::default()).unwrap(),
                    )
                    .unwrap(),
                ),
            })
            .collect();
        let router = app(AppState::load_from_specs(
            specs,
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                // The actual resolved per-model policy must beat this fallback.
                output_constraint: Some(
                    crate::OutputConstraintDefault::json_schema(r#"{"const":"fallback"}"#).unwrap(),
                ),
                engine_config: onnx_genai_engine::EngineConfig {
                    decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        for (model, word) in [("WORLD", "world"), ("HELLO", "hello")] {
            let (status, props) = call(
                router.clone(),
                "GET",
                &format!("/props?model={model}"),
                Value::Null,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{props}");
            if model == "WORLD" {
                assert_eq!(
                    props["default_generation_settings"]["params"]["json_schema"],
                    json!({"const":word})
                );
            } else {
                assert_eq!(
                    props["default_generation_settings"]["params"]["grammar"],
                    json!(r#"root ::= "\"hello\"""#)
                );
            }
            for (endpoint, payload, pointer) in [
                ("/completion", json!({"prompt":"hello"}), "/content"),
                (
                    "/v1/completions",
                    json!({"prompt":"hello"}),
                    "/choices/0/text",
                ),
                (
                    "/v1/chat/completions",
                    json!({"messages":[{"role":"user","content":"hello"}]}),
                    "/choices/0/message/content",
                ),
                (
                    "/v1/responses",
                    json!({"input":"hello"}),
                    "/output/0/content/0/text",
                ),
                (
                    "/v1/messages",
                    json!({"messages":[{"role":"user","content":"hello"}]}),
                    "/content/0/text",
                ),
            ] {
                let mut body = payload;
                body["model"] = json!(model);
                body["max_tokens"] = json!(1);
                body["temperature"] = json!(0);
                body["logit_bias"] = json!({"5":1000,"6":2000,"3":3000,"7":4000});
                let (status, result) = call(router.clone(), "POST", endpoint, body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{model}/{endpoint}: {result}");
                assert_eq!(
                    result.pointer(pointer),
                    Some(&json!(format!("\"{word}\""))),
                    "{model}/{endpoint}: {result}"
                );
                let mut override_body = body.clone();
                override_body["json_schema"] =
                    json!({"const":if word=="world"{"hello"}else{"world"}});
                let (status, result) = call(router.clone(), "POST", endpoint, override_body).await;
                assert_eq!(status, StatusCode::OK, "{result}");
                assert_eq!(
                    result.pointer(pointer),
                    Some(&json!(format!(
                        "\"{}\"",
                        if word == "world" { "hello" } else { "world" }
                    ))),
                    "{result}"
                );
                let mut empty = body.clone();
                empty["grammar"] = json!("");
                let (status, result) = call(router.clone(), "POST", endpoint, empty).await;
                assert_eq!(status, StatusCode::OK, "{result}");
                assert_eq!(
                    result.pointer(pointer),
                    Some(&json!(format!("\"{word}\""))),
                    "{result}"
                );
                for (field, value) in [
                    ("grammar", Value::Null),
                    ("json_schema", Value::Null),
                    ("response_format", json!({"type":"text"})),
                ] {
                    let mut controlled = body.clone();
                    controlled[field] = value;
                    let (status, result) = call(router.clone(), "POST", endpoint, controlled).await;
                    assert_eq!(
                        status,
                        StatusCode::OK,
                        "{model}/{endpoint}/{field}: {result}"
                    );
                    let native = matches!(endpoint, "/completion" | "/v1/completions");
                    let expected = if field == "json_schema" && native
                        || field == "response_format" && !native && model == "WORLD"
                    {
                        "{}".to_owned()
                    } else {
                        format!("\"{word}\"")
                    };
                    assert_eq!(
                        result.pointer(pointer),
                        Some(&json!(expected)),
                        "{model}/{endpoint}/{field}: {result}"
                    );
                }
                let mut invalid = body.clone();
                invalid["grammar"] = json!("root ::= ?");
                invalid["stream"] = json!(true);
                let (status, result) = call(router.clone(), "POST", endpoint, invalid).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{endpoint}: {result}");
                // A failed explicit override must not change either model's
                // owner or poison the next real admitted streaming request.
                body["stream"] = json!(true);
                body["timings_per_token"] = json!(true);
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
                assert_eq!(response.status(), StatusCode::OK, "{endpoint}");
                let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                let events = sse_json_events(&bytes);
                assert!(
                    events.iter().all(|e| e.get("error").is_none()),
                    "{events:?}"
                );
                let content = events
                    .iter()
                    .filter_map(|e| match endpoint {
                        "/completion" => e["content"].as_str(),
                        "/v1/completions" => e["choices"][0]["text"].as_str(),
                        "/v1/chat/completions" => e["choices"][0]["delta"]["content"].as_str(),
                        "/v1/responses" if e["type"] == "response.output_text.delta" => {
                            e["delta"].as_str()
                        }
                        "/v1/messages" if e["type"] == "content_block_delta" => {
                            e["delta"]["text"].as_str()
                        }
                        _ => None,
                    })
                    .collect::<String>();
                assert_eq!(
                    content,
                    format!("\"{word}\""),
                    "{model}/{endpoint}: {events:?}"
                );
            }
        }
        for value in [json!(1), Value::Null, json!({})] {
            let (status, result) = call(
                router.clone(),
                "POST",
                "/v1/chat/completions",
                json!({"model":value,"messages":[{"role":"user","content":"hello"}]}),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
            assert!(result.to_string().contains("model"));
        }
    }

    #[tokio::test]
    async fn startup_schema_constrains_real_generation_and_explicit_requests_override_it() {
        let scratch = startup_constraint_fixture();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("startup-schema".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                output_constraint: Some(
                    crate::OutputConstraintDefault::json_schema(r#"{"const":"world"}"#).unwrap(),
                ),
                ..Default::default()
            },
        )
        .unwrap());
        let (status, props) = call(router.clone(), "GET", "/props", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{props}");
        assert_eq!(
            props["default_generation_settings"]["params"]["json_schema"],
            json!({"const":"world"})
        );
        for (endpoint, payload, content_path) in [
            (
                "/v1/chat/completions",
                json!({"messages":[{"role":"user","content":"hello"}]}),
                "/choices/0/message/content",
            ),
            (
                "/v1/completions",
                json!({"prompt":"hello"}),
                "/choices/0/text",
            ),
            ("/completion", json!({"prompt":"hello"}), "/content"),
            (
                "/v1/responses",
                json!({"input":"hello"}),
                "/output/0/content/0/text",
            ),
            (
                "/v1/messages",
                json!({"messages":[{"role":"user","content":"hello"}]}),
                "/content/0/text",
            ),
        ] {
            let mut body = payload;
            body["max_tokens"] = json!(1);
            body["temperature"] = json!(0);
            body["logit_bias"] = json!({"5":1000,"6":2000,"3":3000,"7":4000});
            let (status, result) = call(router.clone(), "POST", endpoint, body.clone()).await;
            assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
            assert_eq!(
                result.pointer(content_path),
                Some(&json!("\"world\"")),
                "{endpoint}: {result}"
            );
            if endpoint == "/v1/messages" {
                assert_eq!(result["timings"]["predicted_n"], 1, "{result}");
                assert!(result["timings"]["predicted_ms"].as_f64().unwrap() > 0.0);
            } else if endpoint == "/v1/responses" {
                assert!(result.get("timings").is_none(), "{result}");
            }
            body["json_schema"] = json!({"const":"hello"});
            let (status, result) = call(router.clone(), "POST", endpoint, body.clone()).await;
            assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
            assert_eq!(
                result.pointer(content_path),
                Some(&json!("\"hello\"")),
                "{endpoint}: {result}"
            );
            body["json_schema"] = Value::Null;
            let (status, result) = call(router.clone(), "POST", endpoint, body.clone()).await;
            assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
            let expected = if matches!(endpoint, "/completion" | "/v1/completions") {
                "{}"
            } else {
                "\"world\""
            };
            assert_eq!(
                result.pointer(content_path),
                Some(&json!(expected)),
                "{endpoint}: {result}"
            );
            if matches!(endpoint, "/completion" | "/v1/completions") {
                body.as_object_mut().unwrap().remove("json_schema");
                for format in [
                    json!({"type":"json_object"}),
                    json!({"type":"json_schema","json_schema":{"name":"hello","schema":{"const":"hello"}}}),
                ] {
                    for grammar in [None, Some(json!(""))] {
                        let mut formatted = body.clone();
                        formatted["response_format"] = format.clone();
                        if let Some(grammar) = grammar {
                            formatted["grammar"] = grammar;
                        }
                        let (status, result) =
                            call(router.clone(), "POST", endpoint, formatted).await;
                        assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
                        assert_eq!(
                            result.pointer(content_path),
                            Some(&json!("\"world\"")),
                            "{endpoint}: {result}"
                        );
                    }
                }
                for grammar in ["", r#"root ::= "{}""#] {
                    body["grammar"] = json!(grammar);
                    body["json_schema"] = json!(false);
                    let (status, result) =
                        call(router.clone(), "POST", endpoint, body.clone()).await;
                    assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
                    let expected = if grammar.is_empty() {
                        "\"world\""
                    } else {
                        "{}"
                    };
                    assert_eq!(
                        result.pointer(content_path),
                        Some(&json!(expected)),
                        "{endpoint}: {result}"
                    );
                }
                body.as_object_mut().unwrap().remove("grammar");
            }
            body.as_object_mut().unwrap().remove("json_schema");
            body["stream"] = json!(true);
            body["timings_per_token"] = json!(true);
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
            assert_eq!(response.status(), StatusCode::OK, "{endpoint}");
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let events = sse_json_events(&bytes);
            assert!(
                events.iter().all(|event| event.get("error").is_none()),
                "{endpoint}: {events:?}"
            );
            let content = events
                .iter()
                .filter_map(|event| match endpoint {
                    "/completion" => event["content"].as_str(),
                    "/v1/completions" => event["choices"][0]["text"].as_str(),
                    "/v1/chat/completions" => event["choices"][0]["delta"]["content"].as_str(),
                    "/v1/responses" if event["type"] == "response.output_text.delta" => {
                        event["delta"].as_str()
                    }
                    "/v1/messages" if event["type"] == "content_block_delta" => {
                        event["delta"]["text"].as_str()
                    }
                    _ => None,
                })
                .collect::<String>();
            assert_eq!(content, "\"world\"", "{endpoint}: {events:?}");
            if matches!(endpoint, "/v1/messages" | "/v1/responses") {
                let terminal_type = if endpoint == "/v1/messages" {
                    "message_delta"
                } else {
                    "response.incomplete"
                };
                let terminal = events
                    .iter()
                    .find(|event| event["type"] == terminal_type)
                    .unwrap_or_else(|| panic!("{endpoint}: {events:?}"));
                assert_eq!(terminal["timings"]["predicted_n"], 1, "{terminal}");
                assert!(terminal["timings"]["predicted_ms"].as_f64().unwrap() > 0.0);
                if endpoint == "/v1/messages" {
                    let stop = events
                        .iter()
                        .find(|event| event["type"] == "message_stop")
                        .unwrap();
                    assert_eq!(stop, &json!({"type":"message_stop"}));
                } else {
                    assert!(terminal["response"].get("timings").is_none());
                    let partial = events
                        .iter()
                        .find(|event| event["type"] == "response.output_text.delta")
                        .unwrap();
                    assert_eq!(partial["timings"]["predicted_n"], 1, "{partial}");
                }
            }
        }
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("without-startup-constraint".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for (endpoint, content_path) in [
            ("/completion", "/content"),
            ("/v1/completions", "/choices/0/text"),
        ] {
            for (grammar, schema, expected) in [
                (None, Value::Null, "{}"),
                (Some(Value::Null), json!(false), "\"world\""),
                (Some(json!("")), json!(false), "\"world\""),
                (Some(json!(r#"root ::= "{}""#)), json!(false), "{}"),
            ] {
                let mut body = json!({"prompt":"hello","max_tokens":1,"temperature":0,"logit_bias":{"5":5000,"7":4000,"3":3000,"6":2000},"json_schema":schema});
                if let Some(grammar) = grammar {
                    body["grammar"] = grammar;
                }
                let (status, result) = call(router.clone(), "POST", endpoint, body).await;
                assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
                assert_eq!(
                    result.pointer(content_path),
                    Some(&json!(expected)),
                    "{endpoint}: {result}"
                );
            }
        }
    }

    #[tokio::test]
    async fn startup_deferred_lark_error_retains_file_origin_before_sse_and_allows_override_retry()
    {
        use clap::Parser;
        #[derive(Parser)]
        struct StartupCli {
            #[command(flatten)]
            serve: crate::cli_support::ServeArgs,
        }
        let scratch = startup_constraint_fixture();
        let grammar = scratch.path().join("bad-default.lark");
        std::fs::write(&grammar, "%llguidance\nstart: ?").unwrap();
        let cli = StartupCli::try_parse_from([
            std::ffi::OsString::from("test"),
            scratch.path().as_os_str().to_owned(),
            "--grammar-file".into(),
            grammar.as_os_str().to_owned(),
        ])
        .unwrap();
        let constraint = crate::startup_constraint_arg::resolve(&cli.serve).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("deferred-origin".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                output_constraint: constraint,
                ..Default::default()
            },
        )
        .unwrap());
        std::fs::remove_file(&grammar).unwrap();
        for (endpoint, payload, content_path) in [
            (
                "/v1/chat/completions",
                json!({"messages":[{"role":"user","content":"hello"}]}),
                "/choices/0/message/content",
            ),
            (
                "/v1/completions",
                json!({"prompt":"hello"}),
                "/choices/0/text",
            ),
            ("/completion", json!({"prompt":"hello"}), "/content"),
            (
                "/v1/responses",
                json!({"input":"hello"}),
                "/output/0/content/0/text",
            ),
            (
                "/v1/messages",
                json!({"messages":[{"role":"user","content":"hello"}]}),
                "/content/0/text",
            ),
        ] {
            let mut body = payload;
            body["max_tokens"] = json!(1);
            body["temperature"] = json!(0);
            body["logit_bias"] = json!({"5":5000,"7":4000,"3":3000});
            for stream in [false, true] {
                body["stream"] = json!(stream);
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
                assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{endpoint}");
                assert!(
                    response.headers()[header::CONTENT_TYPE]
                        .to_str()
                        .unwrap()
                        .starts_with("application/json"),
                    "{endpoint}"
                );
                let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                let error: Value = serde_json::from_slice(&bytes).unwrap();
                let message = error["error"]["message"].as_str().unwrap();
                assert!(
                    message.contains("--grammar-file") && message.contains("bad-default.lark"),
                    "{endpoint}: {error}"
                );
                assert_eq!(
                    message.matches("selected startup constraint").count(),
                    1,
                    "{endpoint}: {error}"
                );
            }
            body["stream"] = json!(false);
            body["grammar"] = json!(r#"root ::= "{}""#);
            let (status, result) = call(router.clone(), "POST", endpoint, body).await;
            assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
            assert_eq!(
                result.pointer(content_path),
                Some(&json!("{}")),
                "{endpoint}: {result}"
            );
        }
    }

    #[tokio::test]
    async fn model_props_source_path_is_independent_of_alias_and_router_selection() {
        let router = app(two_model_state());
        let (status, router_props) = call(router.clone(), "GET", "/props", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(router_props["role"], "router");
        assert!(router_props.get("model_path").is_none());
        let expected =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for alias in ["model-a", "model-b"] {
            let (status, props) = call(
                router.clone(),
                "GET",
                &format!("/props?model={alias}&autoload=false"),
                Value::Null,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{props}");
            assert_eq!(props["model_alias"], alias);
            assert_eq!(props["model_path"], expected.to_string_lossy().as_ref());
        }
    }

    #[tokio::test]
    async fn discovery_and_properties_describe_the_admitted_model() {
        let state = tiny_state();
        let handle = state.registry.lookup_loaded("").unwrap().unwrap();
        handle
            .last_request_at
            .store(42, std::sync::atomic::Ordering::Relaxed);
        let router = app(state);
        for path in ["/health", "/v1/health"] {
            let (status, body) = call(router.clone(), "GET", path, Value::Null).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(body["status"], "ok");
        }
        let (_, models) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(models["data"][0]["id"], "tiny-llm");
        let (status, props) =
            call(router.clone(), "GET", "/props?autoload=false", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(props["role"], "model");
        assert_eq!(props["model_alias"], "tiny-llm");
        assert_eq!(
            props["model_path"],
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm")
                .to_string_lossy()
                .as_ref()
        );
        assert_eq!(props["modalities"]["vision"], false);
        assert!(props["chat_template"].is_string());
        assert_eq!(
            props["endpoint_slots"],
            handle.engine.native_slots.iter().any(Option::is_some)
        );
        assert_eq!(
            handle
                .last_request_at
                .load(std::sync::atomic::Ordering::Relaxed),
            42,
            "metadata polling must not refresh the model's LRU inference timestamp"
        );
        let (status, error) = call(
            router,
            "GET",
            "/props?model=missing&autoload=false",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("missing")
        );
    }

    #[tokio::test]
    async fn tokenizer_round_trip_and_invalid_ids_are_explicit() {
        let router = app(tiny_state());
        let (status, encoded) = call(
            router.clone(),
            "POST",
            "/tokenize",
            json!({"content": "hello", "add_special": false}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (_, decoded) = call(
            router.clone(),
            "POST",
            "/detokenize",
            json!({"tokens": encoded["tokens"]}),
        )
        .await;
        assert_eq!(decoded["content"], "hello");
        let (_, pieces) = call(
            router.clone(),
            "POST",
            "/tokenize",
            json!({"content": "hello", "with_pieces": true}),
        )
        .await;
        assert!(pieces["tokens"][0]["id"].is_number());
        assert!(pieces["tokens"][0]["piece"].is_string());
        let (status, error) = call(
            router,
            "POST",
            "/detokenize",
            json!({"tokens": [4294967295_u32]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("4294967295")
        );
    }

    #[tokio::test]
    async fn named_templates_drive_props_prompt_counts_and_real_tool_generation() {
        let base = "ordinary";
        let tool = "assistant {{ tools[0].function.name }}";
        for format in ["list", "map", "files"] {
            let scratch = tempfile::tempdir().unwrap();
            let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-tool-call");
            for entry in std::fs::read_dir(source).unwrap() {
                let entry = entry.unwrap();
                if entry.file_type().unwrap().is_file() {
                    std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
                }
            }
            let config = match format {
                "list" => {
                    json!({"chat_template":[{"name":"default","template":base},{"name":"tool_use","template":tool}]})
                }
                "map" => json!({"chat_template":{"default":base,"tool_use":tool}}),
                _ => {
                    std::fs::write(scratch.path().join("chat_template.jinja"), base).unwrap();
                    std::fs::create_dir(scratch.path().join("chat_templates")).unwrap();
                    std::fs::write(scratch.path().join("chat_templates/tool_use.jinja"), tool)
                        .unwrap();
                    json!({"chat_template":"ignored config source"})
                }
            };
            std::fs::write(
                scratch.path().join("tokenizer_config.json"),
                config.to_string(),
            )
            .unwrap();
            let router = app(AppState::load_with_config(
                scratch.path(),
                Some("named-tools".into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    ..Default::default()
                },
            )
            .unwrap());
            let (status, props) = call(router.clone(), "GET", "/props", Value::Null).await;
            assert_eq!(status, StatusCode::OK, "{props}");
            assert_eq!(props["chat_template"], base);
            assert_eq!(props["chat_template_tool_use"], tool);
            for has_tools in [false, true] {
                let mut body = json!({"messages":[{"role":"user","content":"ordinary"}],"max_tokens":1,"temperature":0});
                if has_tools {
                    body["tools"] = json!([{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]);
                    body["logit_bias"] = json!({"5":1000});
                } else {
                    body["tools"] = json!([]);
                    body["logit_bias"] = json!({"7":1000});
                }
                let (status, prompt) =
                    call(router.clone(), "POST", "/apply-template", body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{prompt}");
                assert_eq!(
                    prompt["prompt"],
                    if has_tools { "assistant weather" } else { base }
                );
                let (status, count) = call(
                    router.clone(),
                    "POST",
                    "/v1/chat/completions/input_tokens",
                    body.clone(),
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{count}");
                assert_eq!(count["input_tokens"], if has_tools { 2 } else { 1 });
                let (status, result) =
                    call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{format}: {result}");
                assert_eq!(result["usage"]["prompt_tokens"], count["input_tokens"]);
                assert_eq!(result["usage"]["completion_tokens"], 1);
                if has_tools {
                    assert_eq!(
                        result["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
                        "weather",
                        "{result}"
                    );
                    body["stream"] = json!(true);
                    body["stream_options"] = json!({"include_usage":true});
                    let response = router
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
                    assert_eq!(response.status(), StatusCode::OK);
                    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                    let events = sse_json_events(&bytes);
                    assert!(
                        !events.iter().any(|event| event.get("error").is_some()),
                        "{events:?}"
                    );
                    assert!(events.iter().any(|event|event["choices"][0]["delta"]["tool_calls"][0]["function"]["name"]=="weather"),"{events:?}");
                    assert!(
                        events
                            .iter()
                            .all(|event| event["choices"][0]["delta"]["content"]
                                .as_str()
                                .is_none_or(str::is_empty)),
                        "{events:?}"
                    );
                    assert!(
                        events
                            .iter()
                            .any(|event| event["usage"]["prompt_tokens"] == 2
                                && event["usage"]["completion_tokens"] == 1),
                        "{events:?}"
                    );
                } else {
                    assert_eq!(
                        result["choices"][0]["message"]["content"], "Results accepted.",
                        "{result}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn template_endpoint_renders_model_template_and_protects_structural_variables() {
        let router = app(tiny_state());
        let (status, result) = call(
            router.clone(),
            "POST",
            "/apply-template",
            json!({
                "messages": [{"role": "user", "content": "hello"}], "add_generation_prompt": true
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let request: ChatCompletionRequest =
            serde_json::from_value(json!({"messages": [{"role": "user", "content": "hello"}]}))
                .unwrap();
        let expected = crate::request_builder::build_prompt(&request).unwrap();
        assert_eq!(result["prompt"], expected);
        let (status, error) = call(router, "POST", "/apply-template", json!({
            "messages": [{"role": "user", "content": "hello"}], "chat_template_kwargs": {"messages": []}
        })).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("reserved")
        );
    }

    #[tokio::test]
    async fn assistant_continuation_uses_the_same_prompt_for_template_count_and_generation() {
        let router = app(tiny_state());
        let mut body = json!({"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"world"}],"continue_final_message":true,"add_generation_prompt":false,"max_tokens":2,"temperature":0});
        let (status, rendered) =
            call(router.clone(), "POST", "/apply-template", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{rendered}");
        assert_eq!(rendered["prompt"], "<|user|>\nhello\n<|assistant|>\nworld");
        body["continue_final_message"] = json!("content");
        let (status, count) = call(
            router.clone(),
            "POST",
            "/v1/chat/completions/input_tokens",
            body.clone(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{count}");
        let (status, generated) =
            call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{generated}");
        assert_eq!(generated["usage"]["prompt_tokens"], count["input_tokens"]);
        body["stream"] = json!(true);
        let response = router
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
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(
            std::str::from_utf8(&bytes)
                .unwrap()
                .ends_with("data: [DONE]\n\n")
        );
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("x-session-id", "continuation-prefix")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("session"),
            "{error}"
        );
        for (field, value, expected) in [
            (
                "continue_final_message",
                json!("reasoning_content"),
                "requires nonempty final assistant reasoning_content",
            ),
            ("continue_final_message", json!("auto"), "must be null"),
            ("continue_final_message", json!(1), "must be null"),
            (
                "messages",
                json!([{"role":"user","content":"hello"}]),
                "final assistant",
            ),
            (
                "messages",
                json!([{"role":"assistant","content":"world","tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]}]),
                "tool_calls",
            ),
            (
                "messages",
                json!([{"role":"assistant","content":"","reasoning_content":"unfinished"}]),
                "content requires nonempty final assistant content",
            ),
        ] {
            let mut invalid = body.clone();
            invalid[field] = value;
            let (status, error) =
                call(router.clone(), "POST", "/v1/chat/completions", invalid).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(expected),
                "{error}"
            );
        }
        let mut unsupported = body.clone();
        unsupported["continue_final_message"] = json!(true);
        unsupported["messages"] = json!([{"role":"assistant","reasoning_content":"unfinished"}]);
        let (status, error) = call(router, "POST", "/v1/chat/completions", unsupported).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("requires a declared response_template"),
            "{error}"
        );
    }

    #[test]
    fn continuation_public_request_builders_enforce_the_same_mode_validation() {
        let mut request: ChatCompletionRequest = serde_json::from_value(json!({
            "messages":[{"role":"assistant","content":"world"}],
            "continue_final_message":"content","add_generation_prompt":false
        }))
        .unwrap();
        let generated = build_generate_request(&request, &fixture_tokenizer()).unwrap();
        assert!(
            matches!(generated.prompt,onnx_genai_engine::GeneratePrompt::Text(ref text) if text=="<|assistant|>\nworld")
        );
        request.add_generation_prompt = true;
        let generated = build_generate_request(&request, &fixture_tokenizer()).unwrap();
        assert!(
            matches!(generated.prompt,onnx_genai_engine::GeneratePrompt::Text(ref text) if text=="<|assistant|>\nworld")
        );
        request.continue_final_message = crate::api::ChatContinuation::Reasoning;
        request.messages.last_mut().unwrap().reasoning_content = Some("unfinished".into());
        assert!(
            build_generate_request(&request, &fixture_tokenizer())
                .unwrap_err()
                .to_string()
                .contains("requires a declared response_template")
        );
    }

    #[tokio::test]
    async fn reasoning_continuation_resumes_declared_channel_without_echoing_prefill() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        let old = vocab
            .iter()
            .find(|(_, id)| id.as_u64() == Some(22))
            .unwrap()
            .0
            .clone();
        vocab.remove(&old);
        vocab.insert("new[/r]{\"n\":1}".into(), json!(22));
        let old = vocab
            .iter()
            .find(|(_, id)| id.as_u64() == Some(23))
            .unwrap()
            .0
            .clone();
        vocab.remove(&old);
        vocab.insert("new[/r]{\"n\":2}".into(), json!(23));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        std::fs::write(scratch.path().join("tokenizer_config.json"),json!({
            "chat_template":"{% for m in messages %}[assistant][r]{{ m.reasoning_content }}[/r]{{ m.content }}[end]{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}",
            "response_template":{"start_anchor":"[assistant]","fields":{
                "reasoning_content":{"open":"[r]","close":"[/r]","content":"text"},"content":{"content":"text"}
            }}
        }).to_string()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("reasoning-prefill".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for format in [
            serde_json::Value::Null,
            json!({"type":"json_object"}),
            json!({"type":"json_schema","json_schema":{"name":"n","schema":{"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false}}}),
        ] {
            for (mode, content) in [
                (json!("reasoning_content"), Some("discarded")),
                (json!(true), None),
            ] {
                let mut message = json!({"role":"assistant","reasoning_content":"old "});
                if let Some(content) = content {
                    message["content"] = json!(content);
                }
                // An explicit continuation overrides even the default true generation-prompt flag.
                let mut body = json!({"messages":[message],"continue_final_message":mode,"max_tokens":1,"temperature":0,"logit_bias":{"22":1000}});
                if !format.is_null() {
                    body["response_format"] = format.clone();
                    if format["type"] == "json_schema" {
                        // The invalid value has the highest score and must be masked.
                        body["logit_bias"]["23"] = json!(2000);
                    }
                }
                let (status, prompt) =
                    call(router.clone(), "POST", "/apply-template", body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{prompt}");
                assert_eq!(prompt["prompt"], "[assistant][r]old ");
                let (status, count) = call(
                    router.clone(),
                    "POST",
                    "/v1/chat/completions/input_tokens",
                    body.clone(),
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{count}");
                for logprobs in [false, true] {
                    let mut request = body.clone();
                    request["logprobs"] = json!(logprobs);
                    let (status, result) = call(
                        router.clone(),
                        "POST",
                        "/v1/chat/completions",
                        request.clone(),
                    )
                    .await;
                    assert_eq!(status, StatusCode::OK, "{result}");
                    assert_eq!(
                        result["choices"][0]["message"]["reasoning_content"], "new",
                        "{result}"
                    );
                    assert_eq!(
                        result["choices"][0]["message"]["content"], "{\"n\":1}",
                        "{result}"
                    );
                    assert_eq!(result["usage"]["completion_tokens"], 1);
                    assert_eq!(result["usage"]["prompt_tokens"], count["input_tokens"]);
                    request["stream"] = json!(true);
                    let response = router
                        .clone()
                        .oneshot(
                            Request::builder()
                                .method("POST")
                                .uri("/v1/chat/completions")
                                .header(header::CONTENT_TYPE, "application/json")
                                .body(Body::from(request.to_string()))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(response.status(), StatusCode::OK);
                    let events =
                        sse_json_events(&to_bytes(response.into_body(), usize::MAX).await.unwrap());
                    assert!(
                        !events.iter().any(|event| event.get("error").is_some()),
                        "{events:?}"
                    );
                    let reasoning = events
                        .iter()
                        .filter_map(|event| {
                            event["choices"][0]["delta"]["reasoning_content"].as_str()
                        })
                        .collect::<String>();
                    let content = events
                        .iter()
                        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                        .collect::<String>();
                    assert_eq!(reasoning, "new", "{events:?}");
                    assert_eq!(content, "{\"n\":1}", "{events:?}");
                }
                let mut invalid = body.clone();
                invalid["messages"][0]["reasoning_content"] = json!("old[/r]");
                let (status, error) =
                    call(router.clone(), "POST", "/v1/chat/completions", invalid).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
                assert!(
                    error["error"]["message"]
                        .as_str()
                        .unwrap()
                        .contains("leave response_template field"),
                    "{error}"
                );
            }
        }
        // Capability rejection must precede SSE headers and model execution.
        let config_path = scratch.path().join("tokenizer_config.json");
        let mut config: Value =
            serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        config["response_template"]["fields"]["reasoning_content"]
            .as_object_mut()
            .unwrap()
            .remove("close");
        config["response_template"]["fields"]["reasoning_content"]["close_pattern"] =
            json!(r"\[/r\]");
        // The same real model must admit regex-framed reasoning+schema output.
        config["response_template"]["fields"]["reasoning_content"]["close_pattern"] =
            json!(r"\[/r\]\s*");
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let regex_router = app(AppState::load_with_config(
            scratch.path(),
            Some("regex-reasoning".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for stream in [false, true] {
            let body = json!({"messages":[{"role":"assistant","reasoning_content":"old ","content":"discarded"}],
                "continue_final_message":"reasoning_content","response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false}}},
                "stream":stream,"logprobs":true,"max_tokens":1,"temperature":0,"logit_bias":{"22":1000,"23":2000}});
            if stream {
                let response = regex_router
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
                assert_eq!(response.status(), StatusCode::OK);
                let events =
                    sse_json_events(&to_bytes(response.into_body(), usize::MAX).await.unwrap());
                assert!(
                    !events.iter().any(|event| event.get("error").is_some()),
                    "{events:?}"
                );
                assert_eq!(
                    events
                        .iter()
                        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                        .collect::<String>(),
                    r#"{"n":1}"#
                );
                assert_eq!(
                    events
                        .iter()
                        .filter_map(
                            |event| event["choices"][0]["delta"]["reasoning_content"].as_str()
                        )
                        .collect::<String>(),
                    "new"
                );
            } else {
                let (status, result) =
                    call(regex_router.clone(), "POST", "/v1/chat/completions", body).await;
                assert_eq!(status, StatusCode::OK, "{result}");
                assert_eq!(result["choices"][0]["message"]["content"], r#"{"n":1}"#);
                assert_eq!(result["choices"][0]["message"]["reasoning_content"], "new");
            }
        }
        // The prepared prefix matcher supports Unicode word assertions. Place
        // the boundary before '[': generated "new[/r]" has a word/nonword edge.
        config["response_template"]["fields"]["reasoning_content"]["close_pattern"] =
            json!(r"\b\[/r\]");
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let unicode_router = app(AppState::load_with_config(
            scratch.path(),
            Some("unicode-reasoning".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let valid = json!({"messages":[{"role":"assistant","reasoning_content":"old "}],"continue_final_message":"reasoning_content","response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false}}},"max_tokens":1,"temperature":0,"logit_bias":{"22":1000,"23":2000}});
        let (status, result) = call(unicode_router, "POST", "/v1/chat/completions", valid).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["choices"][0]["message"]["content"], r#"{"n":1}"#);
        assert_eq!(result["choices"][0]["message"]["reasoning_content"], "new");

        // Moving the assertion after ']' cannot close before '{': both sides
        // are nonword. Preserve the real grammar refusal, never fabricate JSON.
        config["response_template"]["fields"]["reasoning_content"]["close_pattern"] =
            json!(r"\[/r\]\b");
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("reasoning-prefill".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let mut body = json!({"messages":[{"role":"assistant","reasoning_content":"old "}],"continue_final_message":"reasoning_content","response_format":{"type":"json_object"},"max_tokens":1,"temperature":0,"logit_bias":{"22":1000}});
        let (status, error) =
            call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("json_constraint leaves no finite selectable token"),
            "{error}"
        );
        assert!(error.get("choices").is_none(), "{error}");
        body["stream"] = json!(true);
        let response = router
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
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let events = sse_json_events(&bytes);
        assert!(
            events.iter().any(|event| event["error"]["code"] == 500
                && event["error"]["message"].as_str().is_some_and(
                    |text| text.contains("json_constraint leaves no finite selectable token")
                )),
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert!(
            events.iter().all(
                |event| event["choices"]
                    .as_array()
                    .is_none_or(
                        |choices| choices
                            .iter()
                            .all(|choice| choice["finish_reason"].is_null()
                                && choice["delta"]["content"]
                                    .as_str()
                                    .is_none_or(str::is_empty))
                    )
            ),
            "grammar refusal must not fabricate a successful completion: {}",
            String::from_utf8_lossy(&bytes)
        );
        // The existing single-choice transport uses DONE as its terminal
        // sentinel after either success or error; the error remains authoritative.
        let wire = String::from_utf8_lossy(&bytes);
        assert_eq!(wire.matches("data: [DONE]").count(), 1, "{wire}");
        assert!(
            wire.find("event: error").unwrap() < wire.find("data: [DONE]").unwrap(),
            "single-choice terminal sentinel must follow its real grammar error: {wire}"
        );
        body["stream"] = json!(false);
        // The same model/owner remains usable when no JSON constraint is asked
        // to force an impossible transition out of the reasoning channel.
        body.as_object_mut().unwrap().remove("response_format");
        let (status, retry) = call(router, "POST", "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::OK, "{retry}");
        assert_eq!(retry["usage"]["completion_tokens"], 1);
        assert!(retry.get("error").is_none(), "{retry}");
    }

    #[tokio::test]
    async fn json_unicode_prefill_selects_schema_valid_suffix_in_buffered_and_sse() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for (id, text) in [
            (22, "1\""),
            (23, "2\""),
            (24, "1\":0}"),
            (25, "2\":0}"),
            (26, "e00\""),
            (27, "f00\""),
            (28, "f\":0}"),
            (29, "e\":0}"),
            (30, "0}"),
            (31, "1}"),
        ] {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(id))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            vocab.insert(text.into(), json!(id));
        }
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        for declared in [false, true] {
            let mut config = json!({"chat_template":"{% for m in messages %}[assistant]{{ m.content }}[end]{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}"});
            if declared {
                config["response_template"] =
                    json!({"start_anchor":"[assistant]","fields":{"content":{}}});
            }
            std::fs::write(
                scratch.path().join("tokenizer_config.json"),
                config.to_string(),
            )
            .unwrap();
            let router = app(AppState::load_with_config(
                scratch.path(),
                Some("unicode-prefill".into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    ..Default::default()
                },
            )
            .unwrap());
            for (prefix, schema, valid, invalid, suffix) in [
                (r#""\u004"#, json!({"const":"A"}), 22, 23, "1\""),
                (
                    r#"{"\u004"#,
                    json!({"type":"object","properties":{"A":{"const":0}},"required":["A"],"additionalProperties":false}),
                    24,
                    25,
                    "1\":0}",
                ),
                (
                    r#"{"\u007"#,
                    json!({"type":"object","properties":{"\u{7f}":{"const":0}},"required":["\u{7f}"],"additionalProperties":false}),
                    28,
                    29,
                    "f\":0}",
                ),
                (
                    r#"{"\u007F":"#,
                    json!({"type":"object","properties":{"\u{7f}":{"const":0}},"additionalProperties":{"const":1}}),
                    30,
                    31,
                    "0}",
                ),
                (r#""\ud83d\ud"#, json!({"const":"😀"}), 26, 27, "e00\""),
            ] {
                let mut bias = serde_json::Map::new();
                bias.insert(valid.to_string(), json!(1000));
                bias.insert(invalid.to_string(), json!(2000));
                bias.insert("3".into(), json!(3000));
                let mut body = json!({"messages":[{"role":"assistant","content":prefix}],"continue_final_message":true,
                "response_format":{"type":"json_schema","json_schema":{"name":"escaped","schema":schema}},
                "max_tokens":1,"temperature":0,"logprobs":true,"logit_bias":bias});
                let (status, result) =
                    call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{result}");
                assert_eq!(result["choices"][0]["message"]["content"], suffix);
                assert_eq!(result["usage"]["completion_tokens"], 1);
                body["stream"] = json!(true);
                let response = router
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
                assert_eq!(response.status(), StatusCode::OK);
                let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                let events = sse_json_events(&bytes);
                assert!(
                    events.iter().all(|event| event.get("error").is_none()),
                    "{events:?}"
                );
                let content = events
                    .iter()
                    .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                    .collect::<String>();
                assert_eq!(content, suffix);
                assert!(serde_json::from_str::<Value>(&format!("{prefix}{content}")).is_ok());
            }
        }
    }

    #[tokio::test]
    async fn json_continuation_generates_only_the_valid_missing_suffix() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("world");
        vocab.insert("}".into(), json!(5));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("json-prefix".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let mut body = json!({"messages":[{"role":"assistant","content":"{"}],"continue_final_message":true,
            "add_generation_prompt":false,"response_format":{"type":"json_object"},"max_tokens":1,"temperature":0,"logit_bias":{"5":1000,"3":10000}});
        let (status, result) =
            call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["choices"][0]["message"]["content"], "}");
        assert_eq!(result["usage"]["completion_tokens"], 1);
        let schema = json!({"type":"json_schema","json_schema":{"name":"empty_object","schema":{"type":"object","additionalProperties":false}}});
        body["response_format"] = schema;
        let (status, schema_result) =
            call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{schema_result}");
        assert_eq!(schema_result["choices"][0]["message"]["content"], "}");
        assert_eq!(schema_result["usage"]["completion_tokens"], 1);
        for (prefix, value_schema) in [
            (
                r#"{"\u006e":1"#,
                json!({"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false}),
            ),
            (
                r#"{"x":"\u005br]\ud83d\udca1\/""#,
                json!({"type":"object","properties":{"x":{"const":"[r]💡/"}},"required":["x"],"additionalProperties":false}),
            ),
        ] {
            let mut escaped = body.clone();
            escaped["messages"][0]["content"] = json!(prefix);
            escaped["response_format"] = json!({"type":"json_schema","json_schema":{"name":"escaped","schema":value_schema}});
            escaped["logprobs"] = json!(true);
            let (status, prompt) =
                call(router.clone(), "POST", "/apply-template", escaped.clone()).await;
            assert_eq!(status, StatusCode::OK, "{prompt}");
            assert!(
                prompt["prompt"].as_str().unwrap().ends_with(prefix),
                "{prompt}"
            );
            let (status, count) = call(
                router.clone(),
                "POST",
                "/v1/chat/completions/input_tokens",
                escaped.clone(),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{count}");
            let (status, result) = call(
                router.clone(),
                "POST",
                "/v1/chat/completions",
                escaped.clone(),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{result}");
            assert_eq!(result["choices"][0]["message"]["content"], "}");
            assert_eq!(result["usage"]["prompt_tokens"], count["input_tokens"]);
            assert_eq!(result["usage"]["completion_tokens"], 1);
            escaped["stream"] = json!(true);
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(escaped.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let events = sse_json_events(&bytes);
            assert!(
                events.iter().all(|event| event.get("error").is_none()),
                "{events:?}"
            );
            let content = events
                .iter()
                .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                .collect::<String>();
            assert_eq!(content, "}");
        }
        let mut invalid_schema_prefix = body.clone();
        invalid_schema_prefix["messages"][0]["content"] = json!("{\"b\":");
        let (status, error) = call(
            router.clone(),
            "POST",
            "/v1/chat/completions",
            invalid_schema_prefix,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("prefix accepted by this grammar"),
            "{error}"
        );
        body["stream"] = json!(true);
        let response = router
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
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let text = sse_json_events(&bytes)
            .iter()
            .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
            .collect::<String>();
        assert_eq!(text, "}");
        body["messages"][0]["content"] = json!("not JSON");
        let (status, error) = call(router, "POST", "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("valid partial JSON"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn json_constraints_return_actual_partial_text_at_budget_and_user_stop() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for (id, text) in [(22, "\"key\":"), (23, "{")] {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(id))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            vocab.insert(text.into(), json!(id));
        }
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("partial-json".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for format in [
            json!({"type":"json_object"}),
            json!({"type":"json_schema","json_schema":{"name":"key","schema":{
                "type":"object","properties":{"key":{"type":"integer"}},"required":["key"],"additionalProperties":false
            }}}),
        ] {
            for (continuation, stop, budget, expected, reason) in [
                (false, false, 1, "{", "length"),
                (true, false, 1, "\"key\":", "length"),
                (true, true, 4, "\"key\"", "stop"),
            ] {
                let mut body = json!({"messages":[{"role":"user","content":"hello"}],"response_format":format,
                    "max_tokens":budget,"temperature":0,"logit_bias":{"23":1000,"22":900,"3":10000}});
                if continuation {
                    body["messages"] = json!([{"role":"assistant","content":"{"}]);
                    body["continue_final_message"] = json!(true);
                    body["add_generation_prompt"] = json!(false);
                }
                if stop {
                    body["stop"] = json!(":");
                }
                let (status, value) =
                    call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{body}: {value}");
                assert_eq!(
                    value["choices"][0]["message"]["content"], expected,
                    "{value}"
                );
                assert_eq!(value["choices"][0]["finish_reason"], reason, "{value}");
                assert_eq!(value["usage"]["completion_tokens"], 1, "{value}");
                body["stream"] = json!(true);
                body["stream_options"] = json!({"include_usage":true});
                let response = router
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
                assert_eq!(response.status(), StatusCode::OK);
                let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                let events = sse_json_events(&bytes);
                assert!(
                    !events.iter().any(|event| event.get("error").is_some()),
                    "{}",
                    String::from_utf8_lossy(&bytes)
                );
                let text = events
                    .iter()
                    .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                    .collect::<String>();
                assert_eq!(text, expected, "{body}: {events:?}");
                assert!(
                    events
                        .iter()
                        .any(|event| event["choices"][0]["finish_reason"] == reason),
                    "{events:?}"
                );
                assert!(
                    events
                        .iter()
                        .any(|event| event["usage"]["completion_tokens"] == 1),
                    "{events:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn json_grammar_failure_is_not_replaced_with_fabricated_success() {
        let router = app(tiny_state());
        let mut body = json!({"messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_object"},"max_tokens":1,"temperature":0});
        let (status, error) =
            call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("no finite selectable token"),
            "{error}"
        );
        assert!(error.get("choices").is_none(), "{error}");
        body["stream"] = json!(true);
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
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let events = sse_json_events(&bytes);
        assert!(
            events.iter().any(|event| event["error"]["code"] == 500
                && event["error"]["message"]
                    .as_str()
                    .is_some_and(|text| text.contains("no finite selectable token"))),
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert!(
            !events
                .iter()
                .any(|event| event["choices"][0]["delta"]["content"] == "{}"),
            "{}",
            String::from_utf8_lossy(&bytes)
        );
    }

    #[tokio::test]
    async fn sse_ping_policy_is_advertised_and_validated_across_generation_protocols() {
        let router = app(tiny_state());
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/props")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            json_body(response).await["default_generation_settings"]["params"]["sse_ping_interval"],
            30
        );
        for (path, body) in [
            ("/completion", json!({"prompt":"hello","n_predict":1})),
            ("/v1/completions", json!({"prompt":"hello","max_tokens":1})),
            (
                "/v1/chat/completions",
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1}),
            ),
            (
                "/v1/responses",
                json!({"input":"hello","max_output_tokens":1}),
            ),
            (
                "/v1/messages",
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1}),
            ),
        ] {
            for (value, valid) in [
                (json!(-1), true),
                (json!(0), true),
                (json!(1), true),
                (json!(null), true),
                (json!(0.5), true),
                (json!(1.5), true),
                (json!(-1.9), true),
                (json!(2147483647.9), true),
                (json!(-2), false),
                (json!(-2.1), false),
                (json!(2147483648u64), false),
                (json!(true), false),
                (json!("1"), false),
                (json!(u64::MAX), false),
            ] {
                let mut body = body.clone();
                body["sse_ping_interval"] = value;
                body["stream"] = json!(true);
                let response = router
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri(path)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    response.status(),
                    if valid {
                        StatusCode::OK
                    } else {
                        StatusCode::BAD_REQUEST
                    },
                    "{path}"
                );
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                if valid {
                    assert!(
                        std::str::from_utf8(&bytes).unwrap().contains("data:"),
                        "{path}"
                    );
                } else {
                    assert!(
                        std::str::from_utf8(&bytes)
                            .unwrap()
                            .contains("sse_ping_interval"),
                        "{path}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn upstream_chat_payload_streams_usage_and_rejects_unsupported_controls() {
        let router = app(tiny_state());
        let body = json!({
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2, "seed": -1, "repeat_penalty": 1.0,
            "repeat_last_n": -1, "typ_p": 1.0,
            "reasoning_format": "auto", "reasoning_control": true, "thinking_budget_tokens": 32,
            "return_progress": true, "sse_ping_interval": 1,
            "dynatemp_range": 0.0, "dynatemp_exponent": 1.0,
            "stream": true, "stream_options": {"include_usage": true},
            "chat_template_kwargs": {"enable_thinking": false}
        });
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let events = sse_json_events(&bytes);
        let usage = events.last().unwrap();
        assert_eq!(usage["choices"], json!([]));
        assert!(usage["usage"]["completion_tokens"].as_u64().unwrap() <= 2);
        assert!(
            std::str::from_utf8(&bytes)
                .unwrap()
                .ends_with("data: [DONE]\n\n")
        );
        for (key, value) in [
            ("dynatemp_range", json!(-0.2)),
            ("samplers", json!(["unknown"])),
            ("thinking_budget_tokens", json!(-2)),
        ] {
            let mut body = json!({"messages": [{"role": "user", "content": "hello"}]});
            body[key] = value;
            let (status, error) = call(router.clone(), "POST", "/v1/chat/completions", body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(error["error"]["type"], "invalid_request_error");
            assert!(error["error"]["message"].as_str().unwrap().contains(key));
        }
    }

    #[test]
    fn llama_sentinels_and_parameter_spellings_are_preserved() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [], "max_tokens": -1, "seed": -1,
            "repeat_penalty": 1.2, "typ_p": 0.8
        }))
        .unwrap();
        assert_eq!(request.output_budget(123), 123);
        assert_eq!(request.seed, None);
        assert_eq!(request.repetition_penalty().unwrap(), 1.2);
        assert_eq!(request.typical_p, 0.8);
        for body in [
            json!({"messages": [], "max_tokens": -2}),
            json!({"messages": [], "seed": -2}),
        ] {
            assert!(serde_json::from_value::<ChatCompletionRequest>(body).is_err());
        }
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn repetition_penalty_alias_survives_http_validation_and_reports_effective_value() {
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let router = app(AppState::load_with_config(
            &model_dir,
            Some("tiny-llm".to_string()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                engine_config: onnx_genai_engine::EngineConfig {
                    decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .expect("load Native CPU fixture"));
        for fields in [
            json!({"repetition_penalty":1.25}),
            json!({"repeat_penalty":null,"repetition_penalty":1.25}),
            json!({"repeat_penalty":1.25,"repetition_penalty":"ignored"}),
        ] {
            let mut request = json!({"prompt":"hello","n_predict":1,"temperature":0});
            request
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let (status, response) = call(router.clone(), "POST", "/completion", request).await;
            assert_eq!(status, StatusCode::OK, "{response}");
            assert_eq!(
                response["generation_settings"]["repeat_penalty"],
                json!(1.25),
                "{response}"
            );
        }
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            let mut request = if path.ends_with("chat/completions") {
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1})
            } else {
                json!({"prompt":"hello","max_tokens":1})
            };
            request["repetition_penalty"] = json!(-1);
            let (status, response) = call(router.clone(), "POST", path, request).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {response}");
            assert!(
                response["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("repetition_penalty"),
                "{path}: {response}"
            );
        }
        // Rejected requests leave the same worker available for a valid retry.
        let (status, response) = call(
            router,
            "POST",
            "/completion",
            json!({"prompt":"hello","n_predict":1,"repetition_penalty":1.0}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{response}");
    }

    #[test]
    fn repetition_penalty_alias_preserves_canonical_non_null_precedence() {
        // A direct integer-to-f32 conversion must not double-round via f64.
        let integer_halfway = (1_u64 << 63) + (1_u64 << 39) + 1;
        for (mut body, expected) in [
            (json!({}), 1.0),
            (json!({"repetition_penalty":1.2}), 1.2),
            (json!({"repeat_penalty":1.3,"repetition_penalty":1.2}), 1.3),
            (json!({"repeat_penalty":null,"repetition_penalty":1.2}), 1.2),
            (
                json!({"repeat_penalty":null,"repetition_penalty":null}),
                1.0,
            ),
            (
                json!({"repeat_penalty":1.0,"repetition_penalty":"ignored"}),
                1.0,
            ),
            (
                json!({"repeat_penalty":1.25,"repetition_penalty":-10}),
                1.25,
            ),
            (
                json!({"repetition_penalty":integer_halfway}),
                integer_halfway as f32,
            ),
        ] {
            body["messages"] = json!([{"role":"user","content":"hello"}]);
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            assert_eq!(request.repetition_penalty().unwrap(), expected);
            let options = build_generate_request(&request, &fixture_tokenizer())
                .unwrap()
                .options;
            assert_eq!(options.repetition_penalty, expected);
        }
        for value in [
            json!(0),
            json!(-1),
            json!("1.2"),
            json!(true),
            json!({}),
            json!([]),
            json!(1e100),
        ] {
            let request: ChatCompletionRequest = serde_json::from_value(json!({
                "messages":[{"role":"user","content":"hello"}],"repetition_penalty":value
            }))
            .unwrap();
            assert!(
                request
                    .repetition_penalty()
                    .unwrap_err()
                    .to_string()
                    .contains("repetition_penalty")
            );
            assert!(build_generate_request(&request, &fixture_tokenizer()).is_err());
        }
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "messages":[],"repeat_penalty":0,"repetition_penalty":1.2
        }))
        .unwrap();
        assert!(
            request
                .repetition_penalty()
                .unwrap_err()
                .to_string()
                .contains("repeat_penalty")
        );
        assert!(
            serde_json::from_value::<ChatCompletionRequest>(json!({
                "messages":[],"repeat_penalty":"invalid","repetition_penalty":1.2
            }))
            .is_err()
        );
    }

    #[tokio::test]
    async fn bundled_ui_and_disabled_features_have_correct_http_contracts() {
        let router = app(tiny_state());
        let response = router
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/html; charset=utf-8"
        );
        assert_eq!(
            response.headers()["cross-origin-opener-policy"],
            "same-origin"
        );
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(
            std::str::from_utf8(&bytes)
                .unwrap()
                .contains("_app/immutable/")
        );
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/_app/does-not-exist.js")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }
}

mod llama_router_compat {
    use super::*;
    use tokio_stream::StreamExt;

    #[tokio::test]
    async fn tools_are_owned_by_external_harnesses_not_server_routes() {
        let state = lazy_state(ServerConfig::default());
        let router = app(state.clone());
        let discovery = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/tools")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(discovery.status(), StatusCode::FORBIDDEN);
        let disabled = json_body(discovery).await;
        assert_eq!(disabled["error"]["type"], "permission_error");
        assert!(
            disabled["error"]["message"]
                .as_str()
                .unwrap()
                .contains("external harness")
        );
        for (path, methods) in [
            ("/tools", &["POST"][..]),
            ("/cors-proxy", &["GET", "POST"][..]),
        ] {
            for method in methods.iter().copied() {
                let response = router.clone().oneshot(Request::builder()
                    .method(method).uri(path)
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"tool":"exec_shell_command","params":{"command":"echo should-not-run"}}"#))
                    .unwrap()).await.unwrap();
                assert_eq!(response.status(), StatusCode::NOT_FOUND, "{method} {path}");
                assert!(
                    response
                        .headers()
                        .get("access-control-allow-origin")
                        .is_none()
                );
                assert_eq!(
                    json_body(response).await["error"]["type"],
                    "not_found_error"
                );
            }
        }
        let response = router
            .oneshot(
                Request::builder()
                    .uri("/props?autoload=false")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let props = json_body(response).await;
        assert_eq!(props["nxrt_capabilities"]["server_tools"], false);
        assert_eq!(props["cors_proxy_enabled"], false);
    }

    #[tokio::test]
    async fn disabled_tool_discovery_requires_authentication_and_never_enables_execution() {
        let state = lazy_state(ServerConfig {
            api_keys: crate::ApiKeys::from_keys(["discovery-test-key"]).unwrap(),
            ..Default::default()
        });
        let router = app(state);
        for (key, expected) in [
            (None, StatusCode::UNAUTHORIZED),
            (Some("Bearer discovery-test-key"), StatusCode::FORBIDDEN),
        ] {
            let mut request = Request::builder().uri("/tools");
            if let Some(key) = key {
                request = request.header("authorization", key);
            }
            let response = router
                .clone()
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), expected);
            let value = json_body(response).await;
            assert!(
                value["error"]["message"]
                    .as_str()
                    .is_some_and(|message| !message.is_empty())
            );
        }
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/tools")
                    .header("authorization", "Bearer discovery-test-key")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"tool":"exec_shell_command","params":{"command":"must-not-run"}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            json_body(response).await["error"]["type"],
            "not_found_error"
        );
    }

    #[tokio::test]
    async fn props_acknowledgement_matches_upstream_without_loading_or_mutation() {
        for enabled in [false, true] {
            let state = lazy_state(ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                endpoint_props: enabled,
                ..Default::default()
            });
            let router = app(state.clone());
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/props?autoload=false")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let before = json_body(response).await;
            assert_eq!(before["endpoint_props"], enabled);
            assert_eq!(before["nxrt_capabilities"]["server_tools"], false);
            for payload in ["", "not-json", r#"{"temperature":0.9,"n_predict":1}"#] {
                let response = router
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/props?model=not-a-model")
                            .body(Body::from(payload))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let value = json_body(response).await;
                if enabled {
                    assert_eq!(status, StatusCode::OK);
                    assert_eq!(value, json!({"success":true}));
                } else {
                    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
                    assert_eq!(value["error"]["type"], "not_supported_error");
                    assert_eq!(value["error"]["code"], 501);
                    assert!(
                        value["error"]["message"]
                            .as_str()
                            .unwrap()
                            .contains("--props")
                    );
                }
            }
            let response = router
                .oneshot(
                    Request::builder()
                        .uri("/props?autoload=false")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(json_body(response).await, before);
            assert!(state.registry.resolve("model-b").unwrap().is_none());
        }
        for enabled in [false, true] {
            let mut state = tiny_state();
            state.config.endpoint_props = enabled;
            let router = app(state);
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/props")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let before = json_body(response).await;
            assert_eq!(before["endpoint_props"], enabled);
            assert_eq!(before["nxrt_capabilities"]["server_tools"], false);
            assert_eq!(before["cors_proxy_enabled"], false);
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/props")
                        .body(Body::from(r#"{"temperature":0.9,"n_predict":1}"#))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                if enabled {
                    StatusCode::OK
                } else {
                    StatusCode::NOT_IMPLEMENTED
                }
            );
            let response = router
                .oneshot(
                    Request::builder()
                        .uri("/props")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(json_body(response).await, before);
        }
    }

    #[tokio::test]
    async fn router_discovery_lifecycle_and_events_follow_registry_state() {
        let state = lazy_state(ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            enable_admin_endpoints: true,
            ..ServerConfig::default()
        });
        let router = app(state.clone());
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/props?autoload=false")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(json_body(response).await["role"], "router");
        assert!(
            state.registry.resolve("model-b").unwrap().is_none(),
            "discovery must not lazy-load"
        );
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = json_body(response).await;
        assert_eq!(body["data"].as_array().unwrap().len(), 2);
        assert_eq!(body["data"][1]["status"]["value"], "unloaded");
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/models/sse")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut stream = response.into_body().into_data_stream();
        let first = timeout(Duration::from_secs(5), stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(
            std::str::from_utf8(&first)
                .unwrap()
                .contains("model_status")
        );
        drop(stream);
        for (path, loaded) in [("/models/load", true), ("/models/unload", false)] {
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(json!({"model": "model-b"}).to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(json_body(response).await["success"], true);
            assert_eq!(state.registry.resolve("model-b").unwrap().is_some(), loaded);
        }
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/models/load")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"model": "model-b", "extra_args": ["--ctx-size", "1024"]})
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("extra_args")
        );
    }

    #[tokio::test]
    async fn malformed_props_query_and_template_overrides_are_actionable_before_inference() {
        let router = app(tiny_state());
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/props?autoload=perhaps")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("autoload")
        );
        let response = router.oneshot(Request::builder().method("POST").uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({"messages": [{"role": "user", "content": "hello"}], "chat_template_kwargs": {"messages": []}}).to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("reserved")
        );
    }
}

mod native_compat {
    use super::*;
    async fn request(router: axum::Router, path: &str, body: Value) -> axum::response::Response {
        router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }
    #[tokio::test]
    async fn indentation_stops_native_buffered_and_streamed_real_generation() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        copy_tree(&source, scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("tok22");
        vocab.insert("head\n bad".into(), json!(22));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("indent".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for stream in [false, true] {
            for budget in [1, 8] {
                let response=request(router.clone(),"/completion",json!({"prompt":[2,4,3],"n_predict":budget,
                    "n_indent":2,"temperature":0,"ignore_eos":true,"logit_bias":{"22":100},"stream":stream})).await;
                assert_eq!(response.status(), StatusCode::OK);
                let expected = if budget == 1 { "head\n bad" } else { "head\n " };
                let result = if stream {
                    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                    let events = sse_json_events(&bytes);
                    assert!(
                        !std::str::from_utf8(&bytes)
                            .unwrap()
                            .contains("event: error"),
                        "{}",
                        String::from_utf8_lossy(&bytes)
                    );
                    let content = events
                        .iter()
                        .filter_map(|event| event["content"].as_str())
                        .collect::<String>();
                    assert_eq!(content, expected);
                    events.last().unwrap().clone()
                } else {
                    let value = json_body(response).await;
                    assert_eq!(value["content"], expected);
                    value
                };
                assert_eq!(result["tokens_predicted"], if budget == 1 { 1 } else { 3 });
                assert_eq!(result["stop_type"], "limit");
                assert_eq!(result["generation_settings"]["n_indent"], 2);
            }
        }
    }

    #[tokio::test]
    async fn indentation_openai_streams_preserve_held_text_on_early_word_stops() {
        let scratch = tempfile::tempdir().unwrap();
        copy_tree(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
            scratch.path(),
        );
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("tok22");
        vocab.insert("title\n bad".into(), json!(22));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        std::fs::write(
            scratch.path().join("tokenizer_config.json"),
            r#"{"chat_template":"."}"#,
        )
        .unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("indent".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for chat in [false, true] {
            for stream in [false, true] {
                for (budget, word, expected) in [
                    (1, false, "title\n bad"),
                    (8, false, "title\n "),
                    (8, true, "title\n b"),
                ] {
                    let mut body = json!({"max_tokens":budget,"n_indent":2,"temperature":0,"ignore_eos":true,"logit_bias":{"22":100},"stream":stream});
                    let path = if chat {
                        body["messages"] = json!([{"role":"user","content":"hello"}]);
                        "/v1/chat/completions"
                    } else {
                        body["prompt"] = json!([2, 4, 3]);
                        "/v1/completions"
                    };
                    if word {
                        body["stop"] = json!(["ad"]);
                    }
                    let response = request(router.clone(), path, body).await;
                    if response.status() != StatusCode::OK {
                        panic!(
                            "{path} chat={chat} stream={stream}: {}",
                            json_body(response).await
                        );
                    }
                    let content = if stream {
                        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                        assert!(
                            !std::str::from_utf8(&bytes)
                                .unwrap()
                                .contains("event: error"),
                            "{}",
                            String::from_utf8_lossy(&bytes)
                        );
                        sse_json_events(&bytes)
                            .iter()
                            .filter_map(|event| {
                                if chat {
                                    event["choices"][0]["delta"]["content"].as_str()
                                } else {
                                    event["choices"][0]["text"].as_str()
                                }
                            })
                            .collect::<String>()
                    } else {
                        let value = json_body(response).await;
                        if chat {
                            value["choices"][0]["message"]["content"]
                                .as_str()
                                .unwrap()
                                .to_owned()
                        } else {
                            value["choices"][0]["text"].as_str().unwrap().to_owned()
                        }
                    };
                    assert_eq!(
                        content, expected,
                        "chat={chat} stream={stream} word={word} budget={budget}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn indentation_wire_bounds_are_shared_across_generation_protocols() {
        let router = app(tiny_state());
        for (path, base) in [
            ("/completion", json!({"prompt":"hello","n_predict":1})),
            ("/v1/completions", json!({"prompt":"hello","max_tokens":1})),
            (
                "/v1/chat/completions",
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1}),
            ),
            (
                "/v1/responses",
                json!({"input":"hello","max_output_tokens":1}),
            ),
            (
                "/v1/messages",
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1}),
            ),
        ] {
            for (value, valid) in [
                (json!(null), true),
                (json!(0), true),
                (json!(2.9), true),
                (json!(-0.5), true),
                (json!(i32::MAX), true),
                (json!(-1), false),
                (json!(2147483648_u64), false),
                (json!(true), false),
                (json!("2"), false),
            ] {
                let mut body = base.clone();
                body["n_indent"] = value;
                body["stream"] = json!(true);
                let response = request(router.clone(), path, body).await;
                assert_eq!(
                    response.status(),
                    if valid {
                        StatusCode::OK
                    } else {
                        StatusCode::BAD_REQUEST
                    },
                    "{path}"
                );
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                if !valid {
                    assert!(
                        std::str::from_utf8(&bytes).unwrap().contains("n_indent"),
                        "{path}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn prediction_time_limit_wire_domain_is_shared_across_generation_protocols() {
        let router = app(tiny_state());
        for (path, body) in [
            ("/completion", json!({"prompt":"hello","n_predict":1})),
            ("/v1/completions", json!({"prompt":"hello","max_tokens":1})),
            (
                "/v1/chat/completions",
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1}),
            ),
            (
                "/v1/responses",
                json!({"input":"hello","max_output_tokens":1}),
            ),
            (
                "/v1/messages",
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1}),
            ),
        ] {
            for (value, valid) in [
                (json!(-1), true),
                (json!(0), true),
                (json!(1), true),
                (json!(i64::MAX), true),
                (json!(null), true),
                (json!(1.5), true),
                (json!(-1.9), true),
                (json!(-2), false),
                (json!(true), false),
                (json!("1"), false),
                (json!(u64::MAX), false),
            ] {
                let mut body = body.clone();
                body["t_max_predict_ms"] = value;
                body["stream"] = json!(true);
                let response = request(router.clone(), path, body).await;
                assert_eq!(
                    response.status(),
                    if valid {
                        StatusCode::OK
                    } else {
                        StatusCode::BAD_REQUEST
                    },
                    "{path}"
                );
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                if valid {
                    assert!(
                        std::str::from_utf8(&bytes).unwrap().contains("data:"),
                        "{path}"
                    );
                } else {
                    assert!(
                        std::str::from_utf8(&bytes)
                            .unwrap()
                            .contains("t_max_predict_ms"),
                        "{path}"
                    );
                }
            }
        }
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":[2,4,3],"n_predict":0,"t_max_predict_ms":1}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["tokens_predicted"], 0);
    }

    #[tokio::test]
    async fn native_final_metadata_reports_prepared_settings_prompt_and_visible_stop_state() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        copy_tree(&source, scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("tok22");
        vocab.insert("line\nENDtail".into(), json!(22));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("metadata".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for stream in [false, true] {
            for (stop, budget, visible_newline) in [
                ("END", 4, true),
                ("line\nENDtail", 4, false),
                ("END", 0, false),
            ] {
                let body = json!({"prompt":[2,4,3],"n_predict":budget,"stream":stream,
                    "temperature":0,"top_k":7,"top_p":0.5,"seed":17,"ignore_eos":true,
                    "samplers":["top_k","temperature"],"logit_bias":{"22":100},"stop":["tail",stop]});
                let response = request(router.clone(), "/completion", body.clone()).await;
                let response = assert_fim_ok(response).await;
                assert_eq!(response.status(), StatusCode::OK);
                let value = if stream {
                    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                    sse_json_events(&bytes).last().unwrap().clone()
                } else {
                    json_body(response).await
                };
                assert_eq!(value["prompt"], "<bos> hello <eos>");
                assert_eq!(value["has_new_line"], visible_newline);
                assert_eq!(value["tokens_predicted"], if budget == 0 { 0 } else { 1 });
                assert_eq!(value["stopping_word"], if budget == 0 { "" } else { stop });
                #[cfg(feature = "native-backend")]
                assert_eq!(value["id_slot"], 0);
                let settings = &value["generation_settings"];
                assert_eq!(settings["top_k"], 7);
                assert_eq!(settings["top_p"], 0.5);
                assert_eq!(settings["temperature"], 0.0);
                assert_eq!(settings["seed"], 17);
                assert_eq!(settings["n_predict"], budget);
                assert_eq!(settings["max_tokens"], budget);
                assert_eq!(settings["ignore_eos"], true);
                assert_eq!(settings["stream"], stream);
                assert_eq!(settings["samplers"], json!(["top_k", "temperature"]));
                assert_eq!(settings["logit_bias"], json!([{"token":22,"bias":100.0}]));
                let mut projected = body;
                projected["response_fields"] = json!([
                    "prompt",
                    "generation_settings/top_k",
                    "has_new_line",
                    "stopping_word"
                ]);
                let response = request(router.clone(), "/completion", projected).await;
                let response = assert_fim_ok(response).await;
                assert_eq!(response.status(), StatusCode::OK);
                let projected = if stream {
                    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                    sse_json_events(&bytes).last().unwrap().clone()
                } else {
                    json_body(response).await
                };
                assert_eq!(
                    projected,
                    json!({"prompt":value["prompt"],"generation_settings/top_k":7,"has_new_line":visible_newline,"stopping_word":value["stopping_word"]})
                );
            }
        }
        for path in ["/v1/completions", "/v1/chat/completions"] {
            for stream in [false, true] {
                let chat = path.contains("/chat/");
                let mut body = json!({"max_tokens":4,"temperature":0,"logit_bias":{"22":100},
                    "stop":["tail","END"],"stream":stream});
                if chat {
                    body["messages"] = json!([{"role":"user","content":"hello"}]);
                    body["logprobs"] = json!(true);
                    body["top_logprobs"] = json!(1);
                } else {
                    body["prompt"] = json!("hello");
                    body["logprobs"] = json!(1);
                }
                let response = request(router.clone(), path, body).await;
                let response = assert_fim_ok(response).await;
                assert_eq!(response.status(), StatusCode::OK);
                if stream {
                    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                    let events = sse_json_events(&bytes);
                    assert!(
                        events
                            .iter()
                            .any(|event| event["choices"][0]["finish_reason"] == "stop")
                    );
                    let text = events
                        .iter()
                        .filter_map(|event| {
                            if chat {
                                event["choices"][0]["delta"]["content"].as_str()
                            } else {
                                event["choices"][0]["text"].as_str()
                            }
                        })
                        .collect::<String>();
                    assert_eq!(text, "line\n");
                } else {
                    let value = json_body(response).await;
                    assert_eq!(value["choices"][0]["finish_reason"], "stop");
                    assert_eq!(value["usage"]["completion_tokens"], 1);
                    let text = if chat {
                        &value["choices"][0]["message"]["content"]
                    } else {
                        &value["choices"][0]["text"]
                    };
                    assert_eq!(text, "line\n");
                }
            }
        }
        for stream in [false, true] {
            let response = request(
                router.clone(),
                "/completion",
                json!({
                    "prompt":["hello","world"],"n_predict":1,"stream":stream,
                    "response_fields":["prompt","generation_settings/n_predict"]
                }),
            )
            .await;
            let response = assert_fim_ok(response).await;
            assert_eq!(response.status(), StatusCode::OK);
            let rows = if stream {
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                sse_json_events(&bytes)
                    .into_iter()
                    .filter(|row| row.get("prompt").is_some())
                    .collect::<Vec<_>>()
            } else {
                json_body(response).await.as_array().unwrap().clone()
            };
            assert_eq!(rows.len(), 2);
            for (row, text) in rows.iter().zip(["hello", "world"]) {
                assert!(row["prompt"].as_str().unwrap().contains(text));
                assert_eq!(row["generation_settings/n_predict"], 1);
            }
        }
        let (_package, state) = tiny_fim_state();
        let fim = app(state);
        for stream in [false, true] {
            let response = request(
                fim.clone(),
                "/infill",
                json!({
                    "input_prefix":"hello","input_suffix":"world","n_predict":1,"stream":stream,
                    "response_fields":["prompt","generation_settings/n_predict"]
                }),
            )
            .await;
            let response = assert_fim_ok(response).await;
            assert_eq!(response.status(), StatusCode::OK);
            let row = if stream {
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                sse_json_events(&bytes).last().unwrap().clone()
            } else {
                json_body(response).await
            };
            let prompt = row["prompt"].as_str().unwrap();
            assert!(
                prompt.contains("hello") && prompt.contains("world"),
                "{prompt}"
            );
            assert_eq!(row["generation_settings/n_predict"], 1);
        }
    }

    #[tokio::test]
    async fn native_stop_word_diagnostic_survives_a_real_eos_priority_override() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        copy_tree(&source, scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("tok22");
        vocab.insert("line\nENDtail".into(), json!(22));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let path = scratch.path().join("inference_metadata.yaml");
        let mut metadata: serde_yaml::Value =
            serde_yaml::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        metadata["schema_version"] = serde_yaml::Value::String("v1.9".into());
        metadata["pipeline"]["workflow"]["publication_mode"] =
            serde_yaml::Value::String("commit_only".into());
        for output in metadata["pipeline"]["workflow"]["outputs"]
            .as_mapping_mut()
            .unwrap()
            .values_mut()
        {
            output["family"] = serde_yaml::to_value(json!({"kind":"materialized"})).unwrap();
        }
        metadata["package"] = serde_yaml::to_value(json!({"tokenizer":{
            "algorithm":"wordlevel","vocab_size":32,"byte_level":false,
            "artifacts":[{"location":"tokenizer.json"}],"special_tokens":{"eos_token_id":[22]}
        }}))
        .unwrap();
        std::fs::write(path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("stop-eos".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for stream in [false, true] {
            let response = request(
                router.clone(),
                "/completion",
                json!({
                    "prompt":"hello","n_predict":4,"temperature":0,"logit_bias":{"22":100},
                    "preserved_tokens":["line\nENDtail"],"stop":["tail","END"],"stream":stream
                }),
            )
            .await;
            let status = response.status();
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            assert_eq!(
                status,
                StatusCode::OK,
                "{}",
                String::from_utf8_lossy(&bytes)
            );
            let result = if stream {
                sse_json_events(&bytes).last().unwrap().clone()
            } else {
                serde_json::from_slice::<Value>(&bytes).unwrap()
            };
            assert_eq!(result["stop_type"], "eos");
            assert_eq!(result["stopping_word"], "END");
            assert_eq!(result["tokens_predicted"], 1);
            assert_eq!(result["has_new_line"], true);
        }
    }

    #[tokio::test]
    async fn native_response_fields_project_actual_results_and_preserve_stream_batch_completion() {
        let router = app(tiny_state());
        let baseline = request(
            router.clone(),
            "/completion",
            json!({"prompt":"hello","n_predict":1,"return_tokens":true,"response_fields":[]}),
        )
        .await;
        assert_eq!(baseline.status(), StatusCode::OK);
        let baseline = json_body(baseline).await;
        let response=request(router.clone(),"/completion",json!({"prompt":"hello","n_predict":1,"return_tokens":true,"response_fields":["content","tokens","timings/predicted_n","missing","tokens/0"]})).await;
        let response = assert_fim_ok(response).await;
        assert_eq!(response.status(), StatusCode::OK);
        let selected = json_body(response).await;
        assert_eq!(
            selected,
            json!({"content":baseline["content"],"tokens":baseline["tokens"],"timings/predicted_n":1})
        );
        for stream in [false, true] {
            let response=request(router.clone(),"/completion",json!({"prompt":["hello","world"],"n_predict":1,"stream":stream,"response_fields":["tokens_predicted"]})).await;
            let response = assert_fim_ok(response).await;
            assert_eq!(response.status(), StatusCode::OK);
            if stream {
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                let events = sse_json_events(&bytes);
                let final_count = events
                    .iter()
                    .filter(|value| **value == json!({"tokens_predicted":1}))
                    .count();
                assert_eq!(final_count, 2, "{}", String::from_utf8_lossy(&bytes));
                assert!(
                    events
                        .iter()
                        .filter(|value| value.get("stop").is_some())
                        .all(|value| value["stop"] == false)
                );
            } else {
                assert_eq!(
                    json_body(response).await,
                    json!([{"tokens_predicted":1},{"tokens_predicted":1}])
                );
            }
        }
        for stream in [false, true] {
            let response=request(router.clone(),"/completion",json!({"prompt":[2,4,3],"n_predict":0,"stream":stream,"response_fields":["tokens_predicted","timings/predicted_n"]})).await;
            let response = assert_fim_ok(response).await;
            assert_eq!(response.status(), StatusCode::OK);
            let expected = json!({"tokens_predicted":0,"timings/predicted_n":0});
            if stream {
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                assert_eq!(sse_json_events(&bytes), vec![expected]);
            } else {
                assert_eq!(json_body(response).await, expected);
            }
        }
        let (_package, state) = tiny_fim_state();
        let fim = app(state);
        let response=request(fim,"/infill",json!({"input_prefix":"hello","input_suffix":"world","n_predict":1,"response_fields":["tokens_predicted"]})).await;
        let response = assert_fim_ok(response).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await, json!({"tokens_predicted":1}));
        for fields in [json!(null), json!("content"), json!(["content", 1])] {
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":"hello","response_fields":fields}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("response_fields")
            );
        }
    }

    #[tokio::test]
    async fn native_dynamic_temperature_matches_the_entropy_interval_endpoint() {
        let router = app(tiny_state());
        // Exponent zero maps every distribution to the upper endpoint. A real
        // seeded decoder must agree with that fixed temperature, not the base.
        let mut changed_from_base = false;
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    match id {
                        5 => json!(1.0),
                        6 => json!(0.0),
                        _ => json!(false),
                    },
                )
            })
            .collect();
        for seed in 0..8 {
            let mut dynamic = json!({"prompt":"hello","n_predict":4,"temperature":0.1,
                "dynatemp_range":1.4,"dynatemp_exponent":0.0,"seed":seed,"return_tokens":true,"ignore_eos":true,"logit_bias":bias});
            let response = request(router.clone(), "/completion", dynamic.clone()).await;
            let status = response.status();
            let actual = json_body(response).await;
            assert_eq!(status, StatusCode::OK, "{actual}");
            dynamic["temperature"] = json!(1.5);
            dynamic["dynatemp_range"] = json!(0.0);
            let response = request(router.clone(), "/completion", dynamic.clone()).await;
            assert_eq!(response.status(), StatusCode::OK);
            let expected = json_body(response).await;
            assert_eq!(actual["tokens"], expected["tokens"], "seed {seed}");
            assert_eq!(actual["content"], expected["content"], "seed {seed}");
            dynamic["temperature"] = json!(0.1);
            let response = request(router.clone(), "/completion", dynamic).await;
            assert_eq!(response.status(), StatusCode::OK);
            changed_from_base |= actual["tokens"] != json_body(response).await["tokens"];
        }
        assert!(
            changed_from_base,
            "this fixture must distinguish active dynamic temperature from an ignored range"
        );
        for (field, value) in [
            ("dynatemp_range", json!(-1)),
            ("dynatemp_exponent", json!(-0.1)),
            ("dynatemp_exponent", json!("steep")),
            ("dynatemp_range", json!(1e100)),
        ] {
            let mut body = json!({"prompt":"hello","n_predict":1});
            body[field] = value;
            let response = request(router.clone(), "/completion", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(field)
            );
        }
    }

    #[tokio::test]
    async fn infill_sampler_merges_token_prefixes_and_selects_real_endings() {
        let router = app(tiny_state());
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    match id {
                        3 | 5 => json!(1e20),
                        _ => json!(false),
                    },
                )
            })
            .collect();
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            for seed in 0..8 {
                let mut body =
                    json!({"max_tokens":4,"samplers":["infill"],"logit_bias":bias,"seed":seed});
                if path == "/v1/chat/completions" {
                    body["messages"] = json!([{"role":"user","content":"world"}]);
                } else {
                    body["prompt"] = json!([5]);
                }
                if path == "/completion" {
                    body["return_tokens"] = json!(true);
                }
                let response = request(router.clone(), path, body).await;
                let status = response.status();
                let value = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{path}: {value}");
                if path == "/completion" {
                    assert_eq!(value["tokens"], json!([3]), "{value}");
                    assert_eq!(value["stop_type"], "eos");
                } else {
                    assert_eq!(value["choices"][0]["finish_reason"], "stop");
                    assert_eq!(value["usage"]["completion_tokens"], 1);
                }
            }
        }
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("world");
        vocab.remove("the");
        vocab.insert("a".into(), json!(5));
        vocab.insert("ab".into(), json!(6));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let metadata_path = scratch.path().join("inference_metadata.yaml");
        let mut metadata: serde_yaml::Value =
            serde_yaml::from_slice(&std::fs::read(&metadata_path).unwrap()).unwrap();
        metadata["schema_version"] = serde_yaml::Value::String("v1.9".into());
        metadata["pipeline"]["workflow"]["publication_mode"] =
            serde_yaml::Value::String("commit_only".into());
        for output in metadata["pipeline"]["workflow"]["outputs"]
            .as_mapping_mut()
            .unwrap()
            .values_mut()
        {
            output["family"] = serde_yaml::to_value(json!({"kind":"materialized"})).unwrap();
        }
        metadata["package"]=serde_yaml::to_value(json!({"tokenizer":{"algorithm":"wordlevel","vocab_size":32,"byte_level":false,"artifacts":[{"location":"tokenizer.json"}],"special_tokens":{"eos_token_id":[3,2],"eot_token_id":2}}})).unwrap();
        std::fs::write(metadata_path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("prefix-fixture".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    if id == 5 || id == 6 {
                        json!(1e20)
                    } else {
                        json!(false)
                    },
                )
            })
            .collect();
        let mut raw_selected_second = false;
        for seed in 0..16 {
            for stages in [json!([]), json!(["infill"])] {
                let response=request(router.clone(),"/completion",json!({"prompt":[5],"max_tokens":1,"samplers":stages,"logit_bias":bias,"seed":seed,"return_tokens":true,"ignore_eos":true})).await;
                let status = response.status();
                let value = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{value}");
                if stages == json!(["infill"]) {
                    assert_eq!(value["tokens"], json!([5]), "{value}");
                } else {
                    raw_selected_second |= value["tokens"] == json!([6]);
                }
            }
        }
        assert!(
            raw_selected_second,
            "raw categorical sampling must retain both prefix-related candidates"
        );
        let fallback_bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    if [4, 5, 7, 8, 9, 10].contains(&id) {
                        json!(1e20)
                    } else if id == 2 || id == 3 {
                        json!(0)
                    } else {
                        json!(false)
                    },
                )
            })
            .collect();
        let response=request(router,"/completion",json!({"prompt":[5],"max_tokens":1,"samplers":["infill"],"logit_bias":fallback_bias,"return_tokens":true})).await;
        let status = response.status();
        let value = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(
            value["tokens"],
            json!([2]),
            "declared end-of-turn role must take precedence over primary EOS 3: {value}"
        );
        assert_eq!(value["stop_type"], "eos");
    }

    #[tokio::test]
    async fn adaptive_p_selects_low_probability_tokens_through_all_generation_protocols() {
        let router = app(tiny_state());
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    match id {
                        5 => json!(100),
                        6 => json!(0),
                        _ => json!(false),
                    },
                )
            })
            .collect();
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            for (samplers, target, expected) in [
                (json!(["adaptive_p"]), 0.0, "the the the the"),
                (json!(["adaptive-p"]), -1.0, "world world world world"),
                (json!([]), 0.0, "world world world world"),
            ] {
                let mut body = json!({"max_tokens":4,"seed":7,"samplers":samplers,
                    "adaptive_target":target,"adaptive_decay":0.9,
                    "logit_bias":bias,"ignore_eos":true});
                if path == "/v1/chat/completions" {
                    body["messages"] = json!([{"role":"user","content":"world"}]);
                } else {
                    body["prompt"] = json!([5]);
                }
                let response = request(router.clone(), path, body).await;
                let status = response.status();
                let value = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{path}: {value}");
                let text = if path == "/completion" {
                    &value["content"]
                } else if path == "/v1/completions" {
                    &value["choices"][0]["text"]
                } else {
                    &value["choices"][0]["message"]["content"]
                };
                assert_eq!(text, expected, "{path} target={target}: {value}");
            }
        }
        // Every wire scalar is finite and one token remains available before
        // processing, but count-weighted penalties overflow that last logit.
        // The adaptive stage must return its real inference error, not token 0.
        let one_available: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    if id == 5 { json!(100) } else { json!(false) },
                )
            })
            .collect();
        let response=request(router.clone(),"/completion",json!({"prompt":[5,5],"max_tokens":1,"samplers":["penalties","adaptive_p"],"adaptive_target":0.0,"frequency_penalty":3e38,"repeat_last_n":-1,"logit_bias":one_available})).await;
        let status = response.status();
        let error = json_body(response).await.to_string();
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
        assert!(
            error.contains("adaptive_p") && error.contains("finite unmasked"),
            "{error}"
        );
        for (field, value) in [
            ("adaptive_target", json!(1.1)),
            ("adaptive_decay", json!(-0.1)),
            ("adaptive_decay", json!(1.0)),
        ] {
            let mut body = json!({"prompt":[5],"max_tokens":1,"samplers":["adaptive_p"]});
            body[field] = value;
            let response = request(router.clone(), "/completion", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(json_body(response).await.to_string().contains(field));
        }
    }

    #[tokio::test]
    async fn penalties_window_counts_prompt_and_disables_all_penalties_across_protocols() {
        let router = app(tiny_state());
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/props")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            json_body(response).await["default_generation_settings"]["params"]["repeat_last_n"],
            64
        );
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    match id {
                        5 => json!(100),
                        6 => json!(99),
                        _ => json!(false),
                    },
                )
            })
            .collect();
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            for field in ["frequency_penalty", "presence_penalty"] {
                let cases: &[(i64, &str)] = if field == "frequency_penalty" {
                    &[(-1, "the"), (1, "world"), (0, "world")]
                } else {
                    &[(-1, "the"), (0, "world")]
                };
                for &(window, expected) in cases {
                    let mut body = json!({"max_tokens":1,"temperature":0,
                        "samplers":["penalties","temperature"], "repeat_last_n":window,
                        "logit_bias":bias,"ignore_eos":true});
                    body[field] = json!(2.0);
                    let (prompt, text) = if field == "frequency_penalty" {
                        (json!([5, 5, 6]), "world world the")
                    } else {
                        (json!([5]), "world")
                    };
                    if path == "/v1/chat/completions" {
                        body["messages"] = json!([{"role":"user","content":text}]);
                    } else {
                        body["prompt"] = prompt;
                    }
                    let response = request(router.clone(), path, body).await;
                    let status = response.status();
                    let value = json_body(response).await;
                    assert_eq!(status, StatusCode::OK, "{path} {field}: {value}");
                    let text = if path == "/completion" {
                        &value["content"]
                    } else if path == "/v1/completions" {
                        &value["choices"][0]["text"]
                    } else {
                        &value["choices"][0]["message"]["content"]
                    };
                    assert_eq!(text, expected, "{path} {field} window={window}: {value}");
                }
            }
            let response = request(
                router.clone(),
                path,
                if path == "/v1/chat/completions" {
                    json!({"messages":[{"role":"user","content":"world"}],"repeat_last_n":-2})
                } else {
                    json!({"prompt":[5],"repeat_last_n":-2})
                },
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response)
                    .await
                    .to_string()
                    .contains("repeat_last_n")
            );
        }
    }

    #[tokio::test]
    async fn native_top_k_ties_retain_exactly_the_requested_candidates() {
        let router = app(tiny_state());
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    if id == 5 || id == 6 {
                        json!(1e20)
                    } else {
                        json!(false)
                    },
                )
            })
            .collect();
        // The finite bias rounds both model logits to the same f32 value.
        // With k=1, the second token can never survive; k=2 keeps both.
        let mut second_selected = false;
        for k in [1, 2] {
            for seed in 0..16 {
                let response = request(
                    router.clone(),
                    "/completion",
                    json!({
                        "prompt":[5], "max_tokens":1, "samplers":["top_k"],
                        "top_k":k, "logit_bias":bias, "seed":seed,
                        "ignore_eos":true, "return_tokens":true
                    }),
                )
                .await;
                let status = response.status();
                let value = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{value}");
                if k == 1 {
                    assert_eq!(value["tokens"], json!([5]), "seed={seed}: {value}");
                } else {
                    assert!(value["tokens"] == json!([5]) || value["tokens"] == json!([6]));
                    second_selected |= value["tokens"] == json!([6]);
                }
            }
        }
        assert!(second_selected, "k=2 must permit the tied second candidate");
    }

    #[tokio::test]
    async fn native_sampler_order_changes_actual_generation_across_protocols() {
        let router = app(tiny_state());
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/props")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let properties = json_body(response).await;
        assert_eq!(
            properties["nxrt_capabilities"]["custom_sampler_order"],
            true
        );
        assert_eq!(
            properties["default_generation_settings"]["params"]["samplers"],
            json!([
                "penalties",
                "dry",
                "top_n_sigma",
                "top_k",
                "typ_p",
                "top_p",
                "min_p",
                "xtc",
                "temperature"
            ])
        );
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    match id {
                        5 => json!(100),
                        6 => json!(99),
                        _ => json!(false),
                    },
                )
            })
            .collect();
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            let mut outputs = Vec::new();
            for samplers in [
                json!(["penalties", "temperature"]),
                json!(["temperature", "penalties"]),
            ] {
                let mut body = json!({"max_tokens":1,"temperature":0,"repeat_penalty":2.0,"repeat_last_n":-1,"samplers":samplers,"logit_bias":bias,"ignore_eos":true});
                if path == "/v1/chat/completions" {
                    body["messages"] = json!([{"role":"user","content":"world"}]);
                } else {
                    body["prompt"] = json!([5]);
                }
                let response = request(router.clone(), path, body).await;
                let status = response.status();
                let value = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{path}: {value}");
                let text = if path == "/completion" {
                    value["content"].clone()
                } else if path == "/v1/completions" {
                    value["choices"][0]["text"].clone()
                } else {
                    value["choices"][0]["message"]["content"].clone()
                };
                outputs.push(text);
            }
            assert_eq!(
                outputs,
                json!(["the", "world"]).as_array().unwrap().clone(),
                "{path}"
            );
        }
        let mut categorical_selected_second = false;
        for seed in 0..16 {
            let response=request(router.clone(),"/completion",json!({"prompt":[5],"max_tokens":1,"temperature":0,"samplers":[],"logit_bias":bias,"seed":seed,"ignore_eos":true,"return_tokens":true})).await;
            assert_eq!(response.status(), StatusCode::OK);
            let value = json_body(response).await;
            assert!(
                value["tokens"] == json!([5]) || value["tokens"] == json!([6]),
                "mandatory bias must survive an empty stage list: {value}"
            );
            categorical_selected_second |= value["tokens"] == json!([6]);
            let response=request(router.clone(),"/completion",json!({"prompt":[5],"max_tokens":1,"temperature":0,"samplers":["top_n_sigma"],"top_n_sigma":0.1,"logit_bias":bias,"seed":seed,"ignore_eos":true,"return_tokens":true})).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                json_body(response).await["tokens"],
                json!([5]),
                "sigma stage must mask the lower logit even without a temperature stage"
            );
        }
        assert!(
            categorical_selected_second,
            "an omitted temperature stage must leave the original categorical distribution"
        );
        for samplers in [json!(["unknown"]), json!(vec!["top_k"; 65]), json!(false)] {
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":"hello","max_tokens":1,"samplers":samplers}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn prompt_progress_is_opt_in_and_reports_real_cold_and_cached_prompt_work() {
        let (_package, state) = tiny_fim_state();
        let router = app(state);
        for path in [
            "/completion",
            "/v1/completions",
            "/v1/chat/completions",
            "/infill",
        ] {
            for (report, cold) in [(false, true), (true, true), (true, false)] {
                let mut body = json!({"max_tokens":1,"temperature":0,"ignore_eos":true,"stream":true,
                    "return_progress":report,"cache_prompt":!cold});
                match path {
                    "/v1/chat/completions" => {
                        body["messages"] = json!([{"role":"user","content":"hello"}])
                    }
                    "/infill" => {
                        body["input_prefix"] = json!("prefix");
                        body["input_suffix"] = json!("suffix");
                    }
                    _ => body["prompt"] = json!([2, 4, 3]),
                }
                let response = request(router.clone(), path, body).await;
                let response = assert_fim_ok(response).await;
                let status = response.status();
                let values =
                    sse_json_events(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap());
                assert_eq!(status, StatusCode::OK, "{path}: {values:?}");
                let updates = values
                    .iter()
                    .filter_map(|value| value.get("prompt_progress"))
                    .collect::<Vec<_>>();
                assert_eq!(
                    updates.len(),
                    if report { 2 } else { 0 },
                    "{path}: {values:?}"
                );
                let final_timing = values
                    .iter()
                    .filter_map(|value| value.get("timings"))
                    .next_back()
                    .expect("final decoder timing");
                if report {
                    let initial = updates[0];
                    let done = updates[1];
                    assert_eq!(initial["processed"], initial["cache"]);
                    assert_eq!(initial["time_ms"], 0);
                    assert_eq!(done["processed"], done["total"]);
                    assert_eq!(done["cache"], initial["cache"]);
                    assert_eq!(
                        done["total"].as_u64().unwrap(),
                        final_timing["cache_n"].as_u64().unwrap()
                            + final_timing["prompt_n"].as_u64().unwrap()
                    );
                    assert_eq!(done["cache"], final_timing["cache_n"]);
                    if cold {
                        assert_eq!(done["cache"], 0);
                    }
                    if !cold && path == "/completion" {
                        assert!(done["cache"].as_u64().unwrap() > 0);
                    }
                    let first_progress = values
                        .iter()
                        .position(|value| value.get("prompt_progress").is_some())
                        .unwrap();
                    let first_output = values
                        .iter()
                        .position(|value| {
                            value["tokens_predicted"]
                                .as_u64()
                                .is_some_and(|count| count > 0)
                                || value["content"]
                                    .as_str()
                                    .is_some_and(|text| !text.is_empty())
                                || value["choices"][0]["delta"]["content"]
                                    .as_str()
                                    .is_some_and(|text| !text.is_empty())
                                || value["choices"][0]["text"]
                                    .as_str()
                                    .is_some_and(|text| !text.is_empty())
                        })
                        .unwrap();
                    assert!(first_progress < first_output, "{values:?}");
                }
                assert_eq!(final_timing["predicted_n"], 1);
            }
        }
    }

    #[tokio::test]
    async fn decoder_timings_reach_native_and_chat_buffered_and_streamed_responses() {
        let router = app(tiny_state());
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            for streaming in [false, true] {
                for per_token in [false, true] {
                    let mut body = json!({"max_tokens":2,"temperature":0,"ignore_eos":true,
                        "stream":streaming,"timings_per_token":per_token});
                    if path != "/v1/chat/completions" {
                        body["prompt"] = json!([2, 4, 3]);
                    } else {
                        body["messages"] = json!([{"role":"user","content":"hello"}]);
                    }
                    let response = request(router.clone(), path, body).await;
                    let status = response.status();
                    let values = if streaming {
                        sse_json_events(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                    } else {
                        vec![json_body(response).await]
                    };
                    assert_eq!(status, StatusCode::OK, "{path}: {values:?}");
                    let measured = values
                        .iter()
                        .filter_map(|value| value.get("timings"))
                        .collect::<Vec<_>>();
                    let expected = if streaming && per_token {
                        if path == "/v1/chat/completions" {
                            // This plain-text fixture has no private channel. A
                            // real visible delta receives its sample; invisible
                            // selected tokens do not manufacture empty events.
                            assert!(values.iter().all(|value| {
                                value["choices"][0]["delta"]["reasoning_content"].is_null()
                            }));
                            let visible = values
                                .iter()
                                .filter(|value| {
                                    value["choices"][0]["delta"]["content"]
                                        .as_str()
                                        .is_some_and(|text| !text.is_empty())
                                })
                                .count();
                            assert!(
                                values
                                    .iter()
                                    .filter(|value| value.get("timings").is_some()
                                        && value["choices"][0]["finish_reason"].is_null())
                                    .all(|value| value["choices"][0]["delta"]["content"]
                                        .as_str()
                                        .is_some_and(|text| !text.is_empty())),
                                "no timing-only chat frame: {values:?}"
                            );
                            visible + 1
                        } else {
                            3
                        }
                    } else {
                        1
                    };
                    assert_eq!(measured.len(), expected, "{path}: {values:?}");
                    let final_sample = *measured.last().unwrap();
                    assert_eq!(final_sample["predicted_n"], 2);
                    assert!(final_sample["prompt_ms"].as_f64().unwrap() > 0.0);
                    assert!(final_sample["predicted_ms"].as_f64().unwrap() > 0.0);
                    let mut previous = 0.0;
                    for sample in &measured {
                        assert!(sample["predicted_ms"].as_f64().unwrap() >= previous);
                        previous = sample["predicted_ms"].as_f64().unwrap();
                        assert_eq!(sample["prompt_ms"], final_sample["prompt_ms"]);
                        for field in [
                            "prompt_per_token_ms",
                            "prompt_per_second",
                            "predicted_per_token_ms",
                            "predicted_per_second",
                        ] {
                            assert!(sample[field].as_f64().unwrap().is_finite(), "{sample}");
                        }
                    }
                    if streaming && per_token {
                        assert_eq!(measured[0]["predicted_n"], 1);
                        assert_eq!(measured[0]["predicted_per_second"], 0.0);
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn native_generation_reports_retained_cache_in_buffered_and_streamed_results() {
        let router = app(tiny_state());
        for streaming in [false, true] {
            for cache_prompt in [false, true] {
                let response = request(
                    router.clone(),
                    "/completion",
                    json!({
                        "prompt":[2,4,3], "n_predict":2, "temperature":0,
                        "stream":streaming, "cache_prompt":cache_prompt
                    }),
                )
                .await;
                assert_eq!(response.status(), StatusCode::OK);
                let value = if streaming {
                    sse_json_events(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                        .into_iter()
                        .find(|value| value["stop"] == true)
                        .expect("final SSE result")
                } else {
                    json_body(response).await
                };
                let slots = router
                    .clone()
                    .oneshot(
                        Request::builder()
                            .uri("/slots")
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(slots.status(), StatusCode::OK);
                let slots = json_body(slots).await;
                assert_eq!(
                    value["tokens_cached"], slots[0]["n_past"],
                    "{value}; {slots}"
                );
                assert!(value["tokens_cached"].as_u64().unwrap() >= 3, "{value}");
                assert_eq!(slots[0]["is_processing"], false);
                assert_eq!(value["tokens_predicted"], 2);
            }
        }
    }

    #[tokio::test]
    async fn native_prompt_only_progress_and_timings_follow_cold_cached_and_extended_work() {
        use onnx_genai_engine::EngineDecodeBackend;
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
            let state = AppState::load_with_config(
                &model_dir,
                Some("tiny-llm".into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    engine_config: EngineConfig {
                        decode_backend: backend,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap();
            let router = app(state);
            for (stream, report, cold, tokens) in [
                (false, true, true, vec![2, 4, 3]),
                (true, false, true, vec![2, 4, 3]),
                (true, true, true, vec![2, 4, 3]),
                (true, true, false, vec![2, 4, 3]),
                (true, true, false, vec![2, 4, 3, 5]),
            ] {
                let response = request(
                    router.clone(),
                    "/completion",
                    json!({
                        "prompt":tokens,"n_predict":0,"stream":stream,"return_progress":report,
                        "cache_prompt":!cold,"return_tokens":true
                    }),
                )
                .await;
                assert_eq!(response.status(), StatusCode::OK);
                let values = if stream {
                    sse_json_events(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                } else {
                    vec![json_body(response).await]
                };
                let terminal = values.last().unwrap();
                assert_eq!(terminal["stop"], true, "{values:?}");
                assert_eq!(terminal["content"], "");
                assert_eq!(terminal["tokens"], json!([]));
                let cache = if cold {
                    0
                } else if tokens.len() == 4 || backend == EngineDecodeBackend::Native {
                    3
                } else {
                    2
                };
                let timing = &terminal["timings"];
                assert_eq!(timing["cache_n"], cache);
                assert_eq!(timing["prompt_n"], tokens.len() - cache);
                assert_eq!(timing["predicted_n"], 0);
                for name in [
                    "predicted_ms",
                    "predicted_per_token_ms",
                    "predicted_per_second",
                ] {
                    assert_eq!(timing[name].as_f64(), Some(0.0));
                }
                let updates = values
                    .iter()
                    .filter_map(|value| value.get("prompt_progress"))
                    .collect::<Vec<_>>();
                assert_eq!(
                    updates.len(),
                    if stream && report { 2 } else { 0 },
                    "{values:?}"
                );
                if stream && report {
                    assert_eq!(values.len(), 3);
                    assert_eq!(updates[0]["processed"], cache);
                    assert_eq!(updates[1]["processed"], tokens.len());
                    for update in updates {
                        assert_eq!(update["cache"], cache);
                        assert_eq!(update["total"], tokens.len());
                    }
                }
                if cache == tokens.len() {
                    assert_eq!(timing["prompt_ms"].as_f64(), Some(0.0));
                } else {
                    assert!(timing["prompt_ms"].as_f64().unwrap() > 0.0);
                }
            }
        }
    }

    #[tokio::test]
    async fn native_prompt_only_rejects_unavailable_execution_before_sse_admission() {
        let scratch = tempfile::tempdir().unwrap();
        let package = workflow_session_package(&scratch);
        let router = app(AppState::load_with_config(
            &package,
            Some("workflow".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for stream in [false, true] {
            let response = request(
                router.clone(),
                "/completion",
                json!({
                    "prompt":[2,4,3],"n_predict":0,"stream":stream,"return_progress":true
                }),
            )
            .await;
            let status = response.status();
            assert!(
                !response
                    .headers()
                    .get("content-type")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .contains("event-stream")
            );
            let error = json_body(response).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("runtime-owned decode executor"),
                "{error}"
            );
        }
    }

    #[tokio::test]
    async fn native_prompt_only_prefill_returns_zero_output_and_real_cache_reuse() {
        let router = app(tiny_state());
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":[2,4,3],"n_predict":0,"return_tokens":true}),
        )
        .await;
        let status = response.status();
        let body = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["content"], "");
        assert_eq!(body["tokens"], json!([]));
        assert_eq!(body["tokens_predicted"], 0);
        assert_eq!(body["tokens_evaluated"], 3);
        assert_eq!(body["stop"], true);
        assert_eq!(
            body["tokens_cached"], 3,
            "cold evaluation still retains the evaluated prompt"
        );
        for streaming in [false, true] {
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":[2,4,3],"n_predict":0,"stream":streaming}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let value = if streaming {
                sse_json_events(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                    .remove(0)
            } else {
                json_body(response).await
            };
            assert_eq!(value["tokens_cached"], 3, "{value}");
            assert_eq!(value["tokens_predicted"], 0);
            assert_eq!(value["content"], "");
        }
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":[2,4,3,5],"n_predict":0}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let value = json_body(response).await;
        assert_eq!(value["tokens_cached"], 4, "{value}");
        assert_eq!(value["tokens_evaluated"], 4);
        let slots = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/slots")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(slots.status(), StatusCode::OK);
        let slots = json_body(slots).await;
        assert_eq!(slots[0]["n_past"], 4, "{slots}");
        assert_eq!(slots[0]["is_processing"], false, "{slots}");
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":[2,4,3,5],"n_predict":0,"cache_prompt":false}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["tokens_cached"], 4);
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":[2,4,3],"n_predict":2,"temperature":0,"return_tokens":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let generated = json_body(response).await;
        assert!(
            generated["tokens_cached"].as_u64().unwrap() > 0,
            "{generated}"
        );
        assert_eq!(generated["tokens_predicted"], 2);
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":[2,4,3],"n_predict":0,"cache_prompt":false}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["tokens_cached"], 3);
        for streaming in [false, true] {
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":["hello","world"],"max_tokens":0,"stream":streaming}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let values = if streaming {
                sse_json_events(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
            } else {
                json_body(response).await.as_array().unwrap().clone()
            };
            assert_eq!(values.len(), 2);
            for (index, value) in values.iter().enumerate() {
                assert_eq!(value["index"], index);
                assert_eq!(value["tokens_predicted"], 0);
                assert_eq!(value["content"], "");
                assert_eq!(value["stop"], true);
            }
        }
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":vec![2;16],"n_predict":0,"cache_prompt":false}),
        )
        .await;
        let status = response.status();
        let at_limit = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{at_limit}");
        assert_eq!(at_limit["tokens_evaluated"], 16);
        assert_eq!(at_limit["tokens_predicted"], 0);
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":"hello","n_predict":0,"max_completion_tokens":1,
                "temperature":0,"ignore_eos":true,"logit_bias":{"5":100}}),
        )
        .await;
        let status = response.status();
        let generated = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{generated}");
        assert_eq!(generated["tokens_predicted"], 1);
        for invalid in [
            json!({"prompt":[999999],"n_predict":0}),
            json!({"prompt":vec![2;17],"n_predict":0}),
        ] {
            let response = request(router.clone(), "/completion", invalid).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn native_completion_aliases_return_real_counts_tokens_and_stop_state() {
        let router = app(tiny_state());
        for path in ["/completion", "/completions"] {
            let response = request(
                router.clone(),
                path,
                json!({"prompt":"hello","n_predict":2,"temperature":0,"return_tokens":true}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = json_body(response).await;
            assert_eq!(body["stop"], true);
            assert_eq!(body["model"], "tiny-llm");
            assert!(body["content"].is_string());
            assert_eq!(
                body["tokens"].as_array().unwrap().len(),
                body["tokens_predicted"].as_u64().unwrap() as usize
            );
            assert!(body["tokens_evaluated"].as_u64().unwrap() > 0);
        }
    }
    #[tokio::test]
    async fn native_mixed_tokens_follow_first_segment_special_policy_and_generate() {
        let router = app(tiny_state());
        for (input, expected) in [
            (json!(["hello", 5]), json!([2, 4, 3, 5])),
            (json!([2, "hello", 5]), json!([2, 4, 5])),
            (json!([4, "world"]), json!([4, 5])),
        ] {
            let response = request(
                router.clone(),
                "/tokenize",
                json!({"content":input,"add_special":true}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(json_body(response).await["tokens"], expected);
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":input,"n_predict":2,"temperature":0,"return_tokens":true}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let actual = json_body(response).await;
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":expected,"n_predict":2,"temperature":0,"return_tokens":true}),
            )
            .await;
            let explicit = json_body(response).await;
            assert_eq!(actual["tokens"], explicit["tokens"]);
            assert_eq!(actual["content"], explicit["content"]);
            assert_eq!(
                actual["tokens_evaluated"],
                expected.as_array().unwrap().len()
            );
        }
        for invalid in [
            json!([4, -1]),
            json!([4, 1.5]),
            json!([4, true]),
            json!([4, 4294967296u64]),
        ] {
            for path in ["/tokenize", "/completion"] {
                let body = if path == "/tokenize" {
                    json!({"content":invalid})
                } else {
                    json!({"prompt":invalid,"n_predict":1})
                };
                let response = request(router.clone(), path, body).await;
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                assert!(
                    json_body(response).await["error"]["message"]
                        .as_str()
                        .unwrap()
                        .contains("input[1]")
                );
            }
        }
    }
    #[tokio::test]
    async fn native_prompt_batches_preserve_indices_for_buffered_and_streamed_results() {
        let router = app(tiny_state());
        let prompts = json!(["hello", [2, "world", 3], [4, 5], {"prompt_string":"hello", "multimodal_data":[]}]);
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":prompts,"n_predict":2,"temperature":0,"return_tokens":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let buffered = json_body(response).await;
        assert_eq!(buffered.as_array().unwrap().len(), 4);
        let response = request(router.clone(), "/completion",
            json!({"prompt":prompts,"n_predict":2,"temperature":0,"return_tokens":true,"stream":true})).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let events = sse_json_events(&bytes);
        for index in 0..4 {
            assert_eq!(buffered[index]["index"], index);
            let rows: Vec<_> = events.iter().filter(|row| row["index"] == index).collect();
            let final_row = rows.last().unwrap();
            assert_eq!(final_row["stop"], true);
            assert_eq!(
                final_row["tokens_evaluated"],
                buffered[index]["tokens_evaluated"]
            );
            let text = rows
                .iter()
                .map(|row| row["content"].as_str().unwrap())
                .collect::<String>();
            assert_eq!(text, buffered[index]["content"].as_str().unwrap());
        }
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":["hello"],"n_predict":1}),
        )
        .await;
        assert!(json_body(response).await.is_object());
        for invalid in [
            json!([]),
            json!(["hello", [999999]]),
            json!({"prompt_string":"hello","multimodal_data":["AAAA"]}),
            json!({"prompt_string":"hello","typo":true}),
        ] {
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":invalid,"n_predict":1,"stream":true}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
        let mut state = tiny_state();
        state.config.max_completion_prompts = std::num::NonZeroUsize::new(1).unwrap();
        let response = request(
            app(state),
            "/completion",
            json!({"prompt":["hello","world"],"n_predict":1}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("--max-completion-prompts")
        );
    }
    #[tokio::test]
    async fn native_stream_ends_with_stop_and_supports_exact_prompt_token_ids() {
        let router = app(tiny_state());
        let tokens = fixture_tokenizer().encode("hello").unwrap();
        let response = request(
            router,
            "/completion",
            json!({"prompt":tokens,"n_predict":2,"stream":true,"return_tokens":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let events = sse_json_events(&bytes);
        assert_eq!(events.last().unwrap()["stop"], true);
        assert!(events.iter().any(|event| event["stop"] == false));
        assert!(!std::str::from_utf8(&bytes).unwrap().contains("[DONE]"));
    }
    #[tokio::test]
    async fn native_stop_text_is_omitted_from_buffered_and_streamed_content() {
        let router = app(tiny_state());
        for (stop, count) in [("tok22", 1), ("tok22 tok22", 2)] {
            for stream in [false, true] {
                let response=request(router.clone(),"/completion",json!({
                "prompt":"hello","n_predict":4,"temperature":0,"logit_bias":{"22":100},"stop":[stop],"stream":stream
            })).await;
                assert_eq!(response.status(), StatusCode::OK);
                if stream {
                    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                    let events = sse_json_events(&bytes);
                    assert_eq!(events.last().unwrap()["stop_type"], "word");
                    assert_eq!(events.last().unwrap()["tokens_predicted"], count);
                    assert!(events.iter().all(|event| event["content"] == ""));
                } else {
                    let body = json_body(response).await;
                    assert_eq!(body["stop_type"], "word");
                    assert_eq!(body["content"], "");
                    assert_eq!(body["tokens_predicted"], count);
                }
            }
        }
    }
    #[tokio::test]
    async fn canonical_stream_text_matches_buffered_chat_and_completion_decoding() {
        let router = app(tiny_state());
        for path in ["/v1/chat/completions", "/v1/completions"] {
            let mut body = json!({"model":"tiny-llm","temperature":0,"max_tokens":2});
            if path.contains("chat") {
                body["messages"] = json!([{"role":"user","content":"hello"}]);
            } else {
                body["prompt"] = json!("hello");
            }
            let response = request(router.clone(), path, body.clone()).await;
            assert_eq!(response.status(), StatusCode::OK);
            let buffered = json_body(response).await;
            let expected = if path.contains("chat") {
                buffered["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
            } else {
                buffered["choices"][0]["text"].as_str().unwrap()
            };
            assert!(
                expected.contains(' '),
                "fixture must exercise decoder-inserted spacing: {path}: {expected:?}"
            );
            body["stream"] = json!(true);
            let response = request(router.clone(), path, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            let events = sse_json_events(&bytes);
            let text = events
                .iter()
                .filter_map(|event| {
                    if path.contains("chat") {
                        event["choices"][0]["delta"]["content"].as_str()
                    } else {
                        event["choices"][0]["text"].as_str()
                    }
                })
                .collect::<String>();
            assert_eq!(text, expected, "{path}");
        }
    }
    #[tokio::test]
    async fn legacy_completion_batches_preserve_indices_token_inputs_and_total_usage() {
        let router = app(tiny_state());
        let prompts = json!(["hello",[2,"world",3],[4,5],{"prompt_string":"hello"}]);
        for probabilities in [false, true] {
            let mut body =
                json!({"prompt":prompts,"max_tokens":2,"temperature":0,"logit_bias":{"5":100}});
            if probabilities {
                body["logprobs"] = json!(2);
            }
            let response = request(router.clone(), "/v1/completions", body.clone()).await;
            let status = response.status();
            let buffered = json_body(response).await;
            assert_eq!(status, StatusCode::OK, "{buffered}");
            assert_eq!(buffered["choices"].as_array().unwrap().len(), 4);
            for index in 0..4 {
                assert!(
                    buffered["workflow_outputs"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|row| row["prompt_index"] == index && row["publication"].is_object())
                );
            }
            assert_eq!(
                buffered["usage"],
                json!({"prompt_tokens":11,"completion_tokens":8,"total_tokens":19})
            );
            for (index, choice) in buffered["choices"].as_array().unwrap().iter().enumerate() {
                assert_eq!(choice["index"], index);
                assert_eq!(choice["text"], "world world");
            }
            body["stream"] = json!(true);
            body["stream_options"] = json!({"include_usage":true});
            let response = request(router.clone(), "/v1/completions", body).await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            let events = sse_json_events(&bytes);
            assert_eq!(events.last().unwrap()["usage"], buffered["usage"]);
            for index in 0..4 {
                assert!(
                    events
                        .iter()
                        .any(|row| row["prompt_index"] == index && row["publication"].is_object())
                );
            }
            let chunks: Vec<_> = events
                .iter()
                .filter(|row| row["object"] == "text_completion")
                .collect();
            let id = chunks[0]["id"].clone();
            assert!(id.is_string());
            assert!(chunks.iter().all(|row| row["id"] == id));
            for index in 0..4 {
                let rows: Vec<_> = events
                    .iter()
                    .filter(|row| row["choices"][0]["index"] == index)
                    .collect();
                assert_eq!(
                    rows.iter()
                        .filter(|row| row["choices"][0]["finish_reason"].is_string())
                        .count(),
                    1
                );
                let text = rows
                    .iter()
                    .filter_map(|row| row["choices"][0]["text"].as_str())
                    .collect::<String>();
                assert_eq!(text, "world world");
            }
            assert_eq!(
                std::str::from_utf8(&bytes)
                    .unwrap()
                    .matches("data: [DONE]")
                    .count(),
                1
            );
        }
        for prompt in [json!([2, "hello", 3]), json!([2, 4, 3])] {
            let response = request(
                router.clone(),
                "/v1/completions",
                json!({"prompt":prompt,"max_tokens":1,"temperature":0}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = json_body(response).await;
            assert_eq!(body["choices"].as_array().unwrap().len(), 1);
            assert_eq!(body["usage"]["prompt_tokens"], 3);
        }
    }
    #[tokio::test]
    async fn legacy_completion_batch_failures_are_rejected_before_stream_headers() {
        let mut state = tiny_state();
        state.config.max_completion_prompts = std::num::NonZeroUsize::new(2).unwrap();
        let router = app(state);
        for prompt in [
            json!([]),
            json!(["hello", "world", "the"]),
            json!(["hello", [999999]]),
            json!(["hello",{"prompt_string":false}]),
        ] {
            let response = request(
                router.clone(),
                "/v1/completions",
                json!({"prompt":prompt,"max_tokens":1,"stream":true}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                json_body(response).await["error"]["type"],
                "invalid_request_error"
            );
        }
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("X-Session-Id", "batch-conversation")
                    .body(Body::from(
                        json!({"prompt":["hello","world"],"max_tokens":1}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("single prompt")
        );
    }
    #[tokio::test]
    async fn legacy_completion_uses_common_sampling_defaults_biases_and_stream_usage() {
        let router = app(tiny_state());
        let body = json!({"prompt":"hello","temperature":0,"max_tokens":2,
            "seed":7,"top_k":8,"typ_p":0.9,"repeat_penalty":1.1,
            "repeat_last_n":-1,"logit_bias":{"5":100},"echo":false});
        let response = request(router.clone(), "/v1/completions", body.clone()).await;
        let status = response.status();
        let buffered = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{buffered}");
        assert_eq!(buffered["model"], "tiny-llm");
        assert_eq!(buffered["choices"][0]["text"], "world world");
        assert_eq!(buffered["usage"]["completion_tokens"], 2);
        let mut streamed = body;
        streamed["stream"] = json!(true);
        streamed["stream_options"] = json!({"include_usage":true});
        let response = request(router.clone(), "/v1/completions", streamed).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let events = sse_json_events(&bytes);
        let usage = events.last().unwrap();
        assert_eq!(usage["model"], "tiny-llm");
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"], buffered["usage"]);
        assert_eq!(
            events
                .iter()
                .filter_map(|row| row["choices"][0]["text"].as_str())
                .collect::<String>(),
            "world world"
        );
        assert!(
            std::str::from_utf8(&bytes)
                .unwrap()
                .ends_with("data: [DONE]\n\n")
        );
        // -1 leaves only the server/context cap, rather than failing usize parsing.
        let response=request(router.clone(),"/v1/completions",json!({
            "prompt":"hello","temperature":0,"max_tokens":-1,"logit_bias":{"5":100},"stop":["world"]
        })).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["choices"][0]["text"], "");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["usage"]["completion_tokens"], 1);
        let response=request(router,"/v1/completions",json!({
            "prompt":"hello","temperature":0,"max_tokens":2,"logit_bias":{"5":100},"stop":["world"],"stream":true
        })).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        assert_eq!(
            sse_json_events(&bytes)
                .iter()
                .filter_map(|row| row["choices"][0]["text"].as_str())
                .collect::<String>(),
            ""
        );
    }
    #[tokio::test]
    async fn legacy_completion_rejects_dropped_controls_and_invalid_common_sampling() {
        let router = app(tiny_state());
        for (control, field) in [
            (json!({"samplers":["unknown"]}), "samplers"),
            (json!({"misspelled_control":true}), "misspelled_control"),
            (json!({"logit_bias":{"999999":100}}), "token"),
            (json!({"seed":-2}), "seed"),
            (json!({"seed":true}), "seed"),
            (json!({"temperature":"warm"}), "temperature"),
            (json!({"echo":true}), "echo"),
            (
                json!({"chat_template_kwargs":{"x":true}}),
                "chat_template_kwargs",
            ),
            (json!({"logprobs":true}), "logprobs"),
        ] {
            let mut body = json!({"prompt":"hello","max_tokens":1});
            body.as_object_mut()
                .unwrap()
                .extend(control.as_object().unwrap().clone());
            let response = request(router.clone(), "/v1/completions", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{field}");
            let body = json_body(response).await;
            assert_eq!(body["error"]["type"], "invalid_request_error");
            assert!(
                body["error"]["message"].as_str().unwrap().contains(field),
                "{body}"
            );
        }
    }
    #[tokio::test]
    async fn completion_routes_apply_llama_prediction_budget_and_report_its_field() {
        let router = app(tiny_state());
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            let mut body = json!({
                "n_predict": 1.0, "max_tokens": 2.0, "temperature": 0,
                "ignore_eos": true, "logit_bias": {"5": 100}
            });
            if path == "/v1/chat/completions" {
                body["messages"] = json!([{"role":"user","content":"hello"}]);
            } else {
                body["prompt"] = json!("hello");
            }
            let response = request(router.clone(), path, body.clone()).await;
            let status = response.status();
            let result = json_body(response).await;
            assert_eq!(status, StatusCode::OK, "{path}: {result}");
            if path == "/completion" {
                assert_eq!(result["tokens_predicted"], 1, "{result}");
            } else {
                assert_eq!(result["usage"]["completion_tokens"], 1, "{result}");
                assert_eq!(result["choices"][0]["finish_reason"], "length", "{result}");
                let mut streamed = body.clone();
                streamed["n_predict"] = json!(1.9);
                streamed["stream"] = json!(true);
                streamed["stream_options"] = json!({"include_usage":true});
                let response = request(router.clone(), path, streamed).await;
                assert_eq!(response.status(), StatusCode::OK, "{path}");
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                let events = sse_json_events(&bytes);
                assert_eq!(events.last().unwrap()["usage"]["completion_tokens"], 1);
                assert!(bytes.ends_with(b"data: [DONE]\n\n"), "{path}");
            }

            for (value, reason) in [
                (json!(100_000), "server cap"),
                (json!(2_147_483_648.0), "2147483647"),
                (json!(-2.0), "2147483647"),
                (json!("1"), "must be numeric"),
            ] {
                body["n_predict"] = value;
                let response = request(router.clone(), path, body.clone()).await;
                assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
                let error = json_body(response).await;
                assert_eq!(error["error"]["type"], "invalid_request_error");
                let message = error["error"]["message"].as_str().unwrap();
                assert!(
                    message.contains("n_predict") && message.contains(reason),
                    "{path}: {error}"
                );
            }

            body["max_completion_tokens"] = json!(1);
            let response = request(router.clone(), path, body).await;
            let status = response.status();
            let result = json_body(response).await;
            assert_eq!(status, StatusCode::OK, "{path}: {result}");
            if path == "/completion" {
                assert_eq!(result["tokens_predicted"], 1, "{result}");
            } else {
                assert_eq!(result["usage"]["completion_tokens"], 1, "{result}");
            }
        }
        let response = request(
            router,
            "/v1/chat/completions",
            json!({"messages":[{"role":true,"content":"hello"}],"n_predict":1}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error = json_body(response).await;
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("messages[0].role"),
            "{error}"
        );
    }
    #[tokio::test]
    async fn native_prediction_budget_zero_overrides_max_tokens_for_prefill() {
        let router = app(tiny_state());
        let response = request(
            router,
            "/completion",
            json!({"prompt":"hello","n_predict":0,"max_tokens":2}),
        )
        .await;
        let status = response.status();
        let body = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["tokens_predicted"], 0, "{body}");
        assert!(body["tokens_evaluated"].as_u64().unwrap() > 0, "{body}");
    }
    #[tokio::test]
    async fn non_generation_chat_routes_reject_duplicate_typed_json_fields() {
        let router = app(tiny_state());
        for path in [
            "/apply-template",
            "/chat/completions/input_tokens",
            "/v1/chat/completions/input_tokens",
        ] {
            for (body, field) in [
                (
                    r#"{"messages":[{"role":"user","content":"first"}],"messages":[{"role":"user","content":"second"}]}"#,
                    "messages",
                ),
                (
                    r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":1,"max_tokens":2}"#,
                    "max_tokens",
                ),
            ] {
                let response = router
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri(path)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let error = json_body(response).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {error}");
                assert_eq!(error["error"]["type"], "invalid_request_error");
                assert!(
                    error["error"]["message"]
                        .as_str()
                        .unwrap()
                        .contains(&format!("duplicate field `{field}`")),
                    "{path}: {error}"
                );
            }
        }
    }
    #[tokio::test]
    async fn native_errors_and_token_count_are_actionable() {
        let router = app(tiny_state());
        for (body, field) in [
            (json!({"prompt":[999999],"n_predict":1}), "token id"),
            (
                json!({"prompt":"hello","n_predict":-2,"max_tokens":1}),
                "n_predict",
            ),
        ] {
            let response = request(router.clone(), "/completion", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(field)
            );
        }
        let response = request(
            router.clone(),
            "/infill",
            json!({"input_prefix":"hello","input_suffix":"world","n_predict":1}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("FIM")
        );
        let response = request(
            router,
            "/v1/chat/completions/input_tokens",
            json!({"messages":[{"role":"user","content":"hello"}]}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(json_body(response).await["input_tokens"].as_u64().unwrap() > 0);
    }
    #[tokio::test]
    async fn logit_bias_controls_real_greedy_generation_and_validates_vocabulary() {
        let router = app(tiny_state());
        let target = fixture_tokenizer()
            .inner()
            .encode("world", false)
            .unwrap()
            .get_ids()[0];
        let response = request(router.clone(), "/completion", json!({"prompt":"hello","n_predict":1,"temperature":0,"return_tokens":true,"logit_bias":{(target.to_string()):1000}})).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["tokens"], json!([target]));
        let response = request(router.clone(), "/completion", json!({"prompt":"hello","n_predict":1,"temperature":0,"return_tokens":true,"logit_bias":[["world",1000]]})).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["tokens"], json!([target]));
        for biases in [
            json!({"999999":2}),
            json!([[target, 2], [target, false]]),
            json!([[target, true]]),
        ] {
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":"hello","n_predict":1,"logit_bias":biases}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("logit_bias")
            );
        }
    }

    #[tokio::test]
    async fn speech_pcm_formats_preserve_declared_rate_channels_and_sample_values() {
        let router = app(speech_state());
        let mut wav = Vec::new();
        for (path, format, mime, width) in [
            ("/tts", "wav", "audio/wav", 0),
            (
                "/tts",
                "pcm16",
                "audio/pcm;rate=24000;channels=2;encoding=signed-int;bits=16",
                2,
            ),
            (
                "/v1/audio/speech",
                "pcm",
                "audio/pcm;rate=24000;channels=2;encoding=signed-int;bits=16",
                2,
            ),
            (
                "/audio/speech",
                "pcm",
                "audio/pcm;rate=24000;channels=2;encoding=signed-int;bits=16",
                2,
            ),
            (
                "/tts",
                "pcm",
                "audio/pcm;rate=24000;channels=2;encoding=float;bits=32",
                4,
            ),
        ] {
            let response = request(
                router.clone(),
                path,
                json!({"model":"speech-wav","input":"hello world","response_format":format}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK, "{path} {format}");
            assert_eq!(response.headers()[header::CONTENT_TYPE], mime);
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            match width {
                0 => wav = bytes.to_vec(),
                2 => assert_eq!(bytes.as_ref(), &wav[44..], "{path} {format}"),
                4 => {
                    assert_eq!(bytes.len(), (wav.len() - 44) * 2);
                    for (float, pcm) in bytes.chunks_exact(4).zip(wav[44..].chunks_exact(2)) {
                        let float = f32::from_le_bytes(float.try_into().unwrap());
                        assert!(float.is_finite());
                        assert_eq!(
                            (float.clamp(-1.0, 1.0) * 32767.0).round() as i16,
                            i16::from_le_bytes(pcm.try_into().unwrap())
                        );
                    }
                }
                _ => unreachable!(),
            }
        }
        for (path, body) in [
            ("/tts", json!({"input":"hi","response_format":"mp3"})),
            (
                "/v1/audio/speech",
                json!({"model":"speech-wav","input":"hi","response_format":"pcm16"}),
            ),
            (
                "/tts",
                json!({"input":"hi","response_format":"pcm","stream":true}),
            ),
        ] {
            let response = request(router.clone(), path, body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(json_body(response).await["error"]["message"].is_string());
        }
    }

    #[tokio::test]
    async fn native_tts_executes_declared_speech_and_rejects_ignored_controls() {
        let router = app(speech_state());
        for field in ["input", "prompt"] {
            let mut body = json!({"raw_prompt":false,"speed":1,"seed":-1});
            body[field] = json!("hello world");
            let response = request(router.clone(), "/tts", body).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/wav");
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            assert_eq!(&bytes[..4], b"RIFF");
            assert_eq!(&bytes[8..12], b"WAVE");
            assert!(bytes.len() > 44);
        }
        let response = request(
            router.clone(),
            "/tts",
            json!({"input":"hello world","raw_prompt":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/wav");
        for body in [
            json!({"input":"hi","prompt":"hi"}),
            json!({"input":"hi","raw_prompt":true,"instructions":"conflict"}),
            json!({"input":"hi","voice":"unconfigured"}),
            json!({"input":"hi","speed":2}),
        ] {
            let response = request(router.clone(), "/tts", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(json_body(response).await["error"]["message"].is_string());
        }
        let response = request(
            router,
            "/v1/audio/speech",
            json!({"model":"speech-wav","input":"hi","voice":"unconfigured"}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("voice")
        );
    }

    #[tokio::test]
    async fn client_request_failures_have_protocol_invalid_request_types() {
        let router = app(tiny_state());
        for (path, body) in [
            ("/v1/chat/completions", json!({"messages":[]})),
            (
                "/v1/completions",
                json!({"model":"tiny-llm","prompt":"hi","max_tokens":0}),
            ),
            ("/v1/embeddings", json!({"model":"tiny-llm","input":[]})),
        ] {
            let response = request(router.clone(), path, body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                json_body(response).await["error"]["type"],
                "invalid_request_error"
            );
        }
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from("{"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = json_body(response).await;
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"].as_str().unwrap().contains("JSON"));
    }

    #[tokio::test]
    async fn messages_errors_include_anthropic_envelopes_for_handlers_and_extractors() {
        let router = app(tiny_state());
        for (path, body, status, kind) in [
            (
                "/v1/messages",
                json!({"messages":[],"max_tokens":1}),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            ),
            (
                "/v1/messages",
                json!({"model":"absent","messages":[{"role":"user","content":"hi"}],"max_tokens":1}),
                StatusCode::NOT_FOUND,
                "not_found_error",
            ),
            (
                "/v1/messages/count_tokens",
                json!({}),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            ),
        ] {
            let response = request(router.clone(), path, body).await;
            assert_eq!(response.status(), status);
            let body = json_body(response).await;
            assert_eq!(body["type"], "error");
            assert_eq!(body["error"]["type"], kind);
            assert!(body["error"]["message"].is_string());
        }
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from("{"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = json_body(response).await;
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn not_found_errors_use_native_protocol_classifications() {
        let router = app(tiny_state());
        let response = request(
            router.clone(),
            "/v1/chat/completions",
            json!({"model":"absent","messages":[{"role":"user","content":"hi"}]}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let body = json_body(response).await;
        assert_eq!(body["error"]["type"], "not_found_error");
        assert_eq!(body["error"]["code"], 404);
        let response = request(router, "/not-served", json!({})).await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let body = json_body(response).await;
        assert_eq!(body["error"]["type"], "not_found_error");
        assert_eq!(body["error"]["code"], 404);
    }

    #[tokio::test]
    async fn native_token_pieces_preserve_incomplete_utf8_bytes_over_http() {
        let scratch = tempfile::tempdir().unwrap();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        copy_tree(&fixtures.join("tiny-llm"), scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let mut vocab = tokenizer["model"]["vocab"].as_object().unwrap().clone();
        vocab.remove("hello");
        vocab.remove("world");
        vocab.insert("<0xC3>".into(), json!(4));
        vocab.insert("<0xA9>".into(), json!(5));
        tokenizer["model"] = json!({"type":"BPE","unk_token":"<unk>","byte_fallback":true,"vocab":vocab,"merges":[]});
        tokenizer["decoder"] = json!({"type":"ByteFallback"});
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("byte-pieces".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let response = request(
            router.clone(),
            "/tokenize",
            json!({"content":"é","with_pieces":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(
            body["tokens"],
            json!([{"id":4,"piece":[195]},{"id":5,"piece":[169]}])
        );
        let response = request(router.clone(), "/detokenize", json!({"tokens":[4,5]})).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["content"], "é");
        let response = request(
            router.clone(),
            "/completion",
            json!({
                "prompt":[2,4,3],"n_predict":2,"temperature":0,"logit_bias":{"4":100}
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let expected = json_body(response).await;
        assert!(!expected["content"].as_str().unwrap().is_empty());
        let response = request(
            router,
            "/completion",
            json!({
                "prompt":[2,4,3],"n_predict":2,"temperature":0,"logit_bias":{"4":100},"stream":true
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let events = sse_json_events(&bytes);
        assert_eq!(events.last().unwrap()["stop"], true);
        let text = events
            .iter()
            .map(|event| event["content"].as_str().unwrap())
            .collect::<String>();
        assert_eq!(text, expected["content"].as_str().unwrap());
    }

    #[tokio::test]
    async fn native_tokenization_can_treat_special_tokens_as_plain_text() {
        let scratch = tempfile::tempdir().unwrap();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        copy_tree(&fixtures.join("tiny-llm"), scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        tokenizer["added_tokens"] = json!([{"id":31,"content":"tok31","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
        std::fs::write(path, serde_json::to_string(&tokenizer).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("special-policy".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for (parse, add, expected) in [
            (true, false, json!([4, 31, 5])),
            (false, false, json!([1])),
            (true, true, json!([2, 4, 31, 5, 3])),
            (false, true, json!([2, 1, 3])),
            (true, false, json!([4, 31, 5])),
        ] {
            let response = request(
                router.clone(),
                "/tokenize",
                json!({"content":"hellotok31world","parse_special":parse,"add_special":add}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(json_body(response).await["tokens"], expected);
        }
    }

    #[tokio::test]
    async fn media_input_token_counts_match_real_multimodal_inference() {
        let scratch = tempfile::tempdir().unwrap();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        let package = scratch.path().join("vlm");
        copy_tree(&fixtures.join("onnx_genai_workflows/vlm"), &package);
        install_workflow_text_tokenizer(&fixtures, &package);
        let tokenizer_path = package.join("tokenizer.json");
        let mut tokenizer: Value =
            serde_json::from_str(&std::fs::read_to_string(&tokenizer_path).unwrap()).unwrap();
        tokenizer["added_tokens"] = json!([{"id":31,"content":"tok31","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
        std::fs::write(&tokenizer_path, serde_json::to_string(&tokenizer).unwrap()).unwrap();
        let metadata_path = package.join("inference_metadata.yaml");
        let mut metadata: Value =
            serde_yaml::from_str(&std::fs::read_to_string(&metadata_path).unwrap()).unwrap();
        metadata["package"]["tokenizer"]["special_tokens"]["image_token_id"] = json!(31);
        std::fs::write(&metadata_path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
        let state = AppState::load_with_config(
            &package,
            Some("vlm-counter".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap();
        let router = app(state);
        let image = png_data_uri(1, 1);
        let messages = json!([{"role":"user","content":[{"type":"text","text":"describe"},{"type":"image_url","image_url":{"url":image}}]}]);
        let template = request(
            router.clone(),
            "/apply-template",
            json!({"messages":messages}),
        )
        .await;
        assert_eq!(template.status(), StatusCode::OK);
        assert!(
            json_body(template).await["prompt"]
                .as_str()
                .unwrap()
                .contains("tok31")
        );
        let response = request(
            router.clone(),
            "/v1/chat/completions",
            json!({"messages":messages,"max_tokens":1,"temperature":0}),
        )
        .await;
        let status = response.status();
        let generation = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{generation}");
        let expected = generation["usage"]["prompt_tokens"].as_u64().unwrap();
        assert!(
            expected >= 4,
            "expanded image must contribute its declared patch count"
        );
        for (path, body) in [
            (
                "/v1/chat/completions/input_tokens",
                json!({"messages":messages}),
            ),
            (
                "/v1/responses/input_tokens",
                json!({"input":[{"role":"user","content":[{"type":"input_text","text":"describe"},{"type":"input_image","image_url":image}]}]}),
            ),
            (
                "/v1/messages/count_tokens",
                json!({"messages":[{"role":"user","content":[{"type":"text","text":"describe"},{"type":"image","source":{"type":"url","url":image}}]}]}),
            ),
        ] {
            let response = request(router.clone(), path, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = json_body(response).await;
            assert_eq!(body["input_tokens"], expected);
            if path.contains("messages") {
                assert!(body.get("object").is_none());
            } else {
                assert_eq!(body["object"], "response.input_tokens");
            }
        }
    }

    fn multimodal_ranking_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/reranking_multimodal")
    }
    fn ranking_image(name: &str) -> String {
        use base64::Engine as _;
        base64::engine::general_purpose::STANDARD
            .encode(std::fs::read(multimodal_ranking_root().join(name)).unwrap())
    }
    #[tokio::test]
    async fn reranking_multimodal_aliases_execute_real_ordered_images() {
        let router = app(AppState::load_with_config(
            &multimodal_ranking_root(),
            Some("vision-ranker".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let props = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/props")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(props.status(), StatusCode::OK);
        let props = json_body(props).await;
        assert_eq!(
            props["nxrt_capabilities"]["reranking_image_limits"],
            json!({"query":1,"document":2})
        );
        assert_eq!(
            props["modalities"]["vision"], false,
            "reranking application inputs do not grant chat image ownership"
        );
        let white = ranking_image("white.png");
        let black = format!("data:image/png;base64,{}", ranking_image("black.png"));
        for path in ["/rerank", "/reranking", "/v1/rerank", "/v1/reranking"] {
            let response = request(
                router.clone(),
                path,
                json!({
                    "query":{"text":"hello","image":white},
                    "documents":[
                        {"text":["hel","lo"],"image":[white,black]},
                        {"text":"hello","image":[black,white]},
                        {"text":"hello","image":[white,white]}
                    ]
                }),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = json_body(response).await;
            assert_eq!(
                body["results"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|row| row["index"].as_u64().unwrap())
                    .collect::<Vec<_>>(),
                vec![2, 1, 0]
            );
            for (row, distance) in body["results"]
                .as_array()
                .unwrap()
                .iter()
                .zip([0.0_f64, 1.0, 2.0])
            {
                assert!(
                    (row["relevance_score"].as_f64().unwrap() - 1.0 / (1.0 + distance.exp())).abs()
                        < 1e-5,
                    "{body}"
                );
            }
            assert_eq!(body["usage"]["prompt_tokens"], 15);
        }
        let response = request(
            router.clone(),
            "/rerank",
            json!({
                "query":{"image":white}, "texts":[{"image":[white,white]}], "return_text":true
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body[0]["text"], "");
        assert!((body[0]["score"].as_f64().unwrap() - 0.5).abs() < 1e-6);
    }
    #[tokio::test]
    async fn reranking_multimodal_admits_counts_before_fetch_and_enforces_media_budget() {
        let root = multimodal_ranking_root();
        let white = ranking_image("white.png");
        let black = ranking_image("black.png");
        let limit = std::fs::read(root.join("white.png")).unwrap().len();
        let state = AppState::load_with_config(
            &root,
            Some("limited-vision-ranker".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_rerank_media_bytes: std::num::NonZeroUsize::new(limit).unwrap(),
                ..Default::default()
            },
        )
        .unwrap();
        let router = app(state);
        // Shared sources occupy one allocation even across query and multiple pairs.
        let response=request(router.clone(),"/rerank",json!({"query":{"image":white},"documents":[{"image":[white,white]},{"image":[white,white]}]})).await;
        assert_eq!(response.status(), StatusCode::OK);
        for (body, expected) in [
            (
                json!({"query":{"image":white},"documents":[{"image":[white,black]}]}),
                "--max-rerank-media-bytes",
            ),
            (
                json!({"query":{"image":white},"documents":[{"image":["http://127.0.0.1:9/unreachable",white,white]}]}),
                "declares 2",
            ),
            (
                json!({"query":"hello","documents":[{"image":[white,white]}]}),
                "query.image",
            ),
            (
                json!({"query":{"image":"AAAA"},"documents":[{"image":[white,white]}]}),
                "not a supported encoded image",
            ),
            (
                json!({"query":{"image":[1]},"documents":[{"image":[white,white]}]}),
                "query.image[0]",
            ),
            (
                json!({"query":{"image":white,"video":"clip"},"documents":[{"image":[white,white]}]}),
                "video/fps/max_frames",
            ),
        ] {
            let response = request(router.clone(), "/rerank", body).await;
            assert!(response.status().is_client_error());
            let body = json_body(response).await;
            assert!(
                body["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(expected),
                "{body}"
            );
        }
    }
    #[tokio::test]
    async fn reranking_multimodal_fetches_reused_http_images_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        let bytes = std::fs::read(multimodal_ranking_root().join("white.png")).unwrap();
        let upstream = axum::Router::new().route(
            "/image.png",
            axum::routing::get(move || {
                let bytes = bytes.clone();
                let count = Arc::clone(&count);
                async move {
                    count.fetch_add(1, Ordering::Relaxed);
                    ([(axum::http::header::CONTENT_TYPE, "image/png")], bytes)
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, upstream).await.unwrap();
        });
        let url = format!("http://{address}/image.png");
        let router = app(AppState::load_with_config(
            &multimodal_ranking_root(),
            Some("http-vision-ranker".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let response = request(
            router,
            "/rerank",
            json!({"query":{"image":url},"documents":[{"image":[url,url]},{"image":[url,url]}]}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        task.abort();
    }

    #[tokio::test]
    async fn reranking_multimodal_validates_pixel_payload_before_submission() {
        use base64::Engine as _;
        let bytes = std::fs::read(multimodal_ranking_root().join("truncated_pixels.png")).unwrap();
        assert_eq!(
            image::ImageReader::new(Cursor::new(&bytes))
                .with_guessed_format()
                .unwrap()
                .into_dimensions()
                .unwrap(),
            (1, 1),
            "the fixture must pass header-only validation"
        );
        let truncated = base64::engine::general_purpose::STANDARD.encode(bytes);
        let white = ranking_image("white.png");
        let router = app(AppState::load_with_config(
            &multimodal_ranking_root(),
            Some("truncated-media".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let response = request(
            router,
            "/rerank",
            json!({"query":{"image":truncated},"documents":[{"image":[white,white]}]}),
        )
        .await;
        let status = response.status();
        let body = json_body(response).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("query.image[0]"),
            "{body}"
        );
    }

    fn ranking_state() -> AppState {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/reranking");
        AppState::load_with_config(
            &root,
            Some("pair-ranker".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap()
    }
    #[tokio::test]
    async fn reranking_aliases_execute_real_pairs_and_return_native_jina_and_tei_shapes() {
        let router = app(ranking_state());
        for path in ["/reranking", "/rerank", "/v1/rerank", "/v1/reranking"] {
            let response = request(
                router.clone(),
                path,
                json!({"query":"hello","documents":["world","hello","the"],"top_n":2}),
            )
            .await;
            let status = response.status();
            let body = json_body(response).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert_eq!(body["model"], "pair-ranker");
            assert_eq!(body["object"], "list");
            assert_eq!(body["results"][0]["index"], 1);
            assert_eq!(body["results"][1]["index"], 0);
            assert_eq!(body["results"].as_array().unwrap().len(), 2);
            assert_eq!(body["usage"]["prompt_tokens"], 15);
            assert!((body["results"][0]["relevance_score"].as_f64().unwrap() - 0.5).abs() < 1e-6);
        }
        let response=request(router.clone(),"/v1/rerank",json!({"query":{"text":["wor","ld"]},"texts":[{"text":["hel","lo"]},"world"],"return_text":true})).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert!(body.is_array());
        assert_eq!(body[0]["index"], 1);
        assert_eq!(body[0]["text"], "world");
        assert!(body[0].get("relevance_score").is_none());
        let response = request(
            router.clone(),
            "/rerank",
            json!({"query":"hello","documents":["world","hello"],"top_n":0}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["results"], json!([]));
        assert_eq!(body["usage"]["prompt_tokens"], 10);
        let response = request(
            router.clone(),
            "/rerank",
            json!({"query":"hello","documents":["hello"],"texts":["world"],"return_text":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert!(body.is_array());
        assert_eq!(body[0]["text"], "hello");
        let response = router
            .oneshot(
                Request::builder()
                    .uri("/props")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            json_body(response).await["nxrt_capabilities"]["reranking"],
            true
        );
    }
    #[tokio::test]
    async fn reranking_rejects_unsupported_models_media_and_resource_overruns() {
        let router = app(ranking_state());
        for body in [
            json!({"query":"hello","documents":[]}),
            json!({"query":{"image":"data:image/png;base64,AAAA"},"documents":["hello"]}),
            json!({"query":"hello","documents":["hello"],"top_n":-1}),
            json!({"query":"hello","documents":[{"text":[1]}]}),
        ] {
            let response = request(router.clone(), "/rerank", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                json_body(response).await["error"]["type"],
                "invalid_request_error"
            );
        }
        let response = request(
            app(tiny_state()),
            "/rerank",
            json!({"query":"hello","documents":["hello"]}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("reranking profile")
        );
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/reranking");
        let state = AppState::load_with_config(
            &root,
            Some("pair-ranker".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_rerank_input_tokens: std::num::NonZeroUsize::new(4).unwrap(),
                max_rerank_documents: std::num::NonZeroUsize::new(1).unwrap(),
                ..Default::default()
            },
        )
        .unwrap();
        for documents in [json!(["hello"]), json!(["hello", "world"])] {
            let response = request(
                app(state.clone()),
                "/rerank",
                json!({"query":"hello","documents":documents}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let body = json_body(response).await;
            assert!(
                body["error"]["message"].as_str().unwrap().contains("limit")
                    || body["error"]["message"].as_str().unwrap().contains("items")
            );
        }
    }

    #[tokio::test]
    async fn alternate_protocols_use_real_generation_and_usage() {
        let router = app(tiny_state());
        for (path, body, protocol) in [
            (
                "/v1/responses",
                json!({"input":"hello","max_output_tokens":2,"temperature":0}),
                "response",
            ),
            (
                "/v1/messages",
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":2,"temperature":0}),
                "message",
            ),
        ] {
            let response = request(router.clone(), path, body.clone()).await;
            assert_eq!(response.status(), StatusCode::OK);
            let result = json_body(response).await;
            assert!(result["usage"]["input_tokens"].as_u64().unwrap() > 0);
            assert!(result["usage"]["output_tokens"].as_u64().unwrap() > 0);
            assert_eq!(
                result[if protocol == "response" {
                    "object"
                } else {
                    "type"
                }],
                protocol
            );
            let mut streaming = body;
            streaming["stream"] = json!(true);
            let response = request(router.clone(), path, streaming).await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            let events = sse_json_events(&bytes);
            assert!(
                !events.iter().any(|event| event["type"] == "error"),
                "{events:?}"
            );
            assert!(
                events.iter().any(|event| event["type"]
                    == if protocol == "response" {
                        "response.completed"
                    } else {
                        "message_stop"
                    })
                    || events
                        .iter()
                        .any(|event| event["type"] == "response.incomplete")
            );
        }
        for (path, body) in [
            ("/v1/responses/input_tokens", json!({"input":"hello"})),
            (
                "/v1/messages/count_tokens",
                json!({"messages":[{"role":"user","content":"hello"}]}),
            ),
        ] {
            let response = request(router.clone(), path, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert!(json_body(response).await["input_tokens"].as_u64().unwrap() > 0);
        }
    }
    #[tokio::test]
    async fn conversation_replay_http_contract_is_byte_exact_and_non_enumerable() {
        let router = app(tiny_state());
        let response = router.clone().oneshot(Request::builder().method("POST").uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE,"application/json").header("x-conversation-id","known::tiny-llm")
            .body(Body::from(json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":2,"stream":true,"return_progress":true,"timings_per_token":true}).to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let original = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let events = sse_json_events(&original);
        assert_eq!(
            events
                .iter()
                .filter(|event| event.get("prompt_progress").is_some())
                .count(),
            2
        );
        assert!(events.iter().any(|event| event.get("timings").is_some()));
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/stream?conv_id=known::tiny-llm&from=0")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            to_bytes(response.into_body(), usize::MAX).await.unwrap(),
            original
        );
        let response = request(
            router.clone(),
            "/v1/streams/lookup",
            json!({"conversation_ids":["unknown"]}),
        )
        .await;
        assert_eq!(json_body(response).await, json!([]));
        let response = request(
            router.clone(),
            "/v1/streams/lookup",
            json!({"conversation_ids":["known"]}),
        )
        .await;
        let body = json_body(response).await;
        assert_eq!(body[0]["conversation_id"], "known::tiny-llm");
        assert_eq!(body[0]["is_done"], true);
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/v1/stream?conv_id=known::tiny-llm")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
        let response = router
            .oneshot(
                Request::builder()
                    .uri("/v1/stream?conv_id=known::tiny-llm")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }
}

async fn assert_declared_output_projection(
    prefix: &str,
    generated: &str,
    cases: &[(Option<&str>, &str, &str)],
) {
    let scratch = tempfile::tempdir().unwrap();
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    for entry in std::fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
        }
    }
    let path = scratch.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    let old = vocab
        .iter()
        .find(|(_, id)| id.as_u64() == Some(22))
        .unwrap()
        .0
        .clone();
    vocab.remove(&old);
    vocab.insert(generated.into(), json!(22));
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    std::fs::write(
        scratch.path().join("tokenizer_config.json"),
        json!({
            "chat_template":(["{% for m in messages %}{{ m.content }}{% endfor %}<assistant>", prefix].concat()),
            "response_template":{"start_anchor":"<assistant>","fields":{
                "content":{"content":"text"},
                "reasoning_content":{"open":"<think>","close":"</think>","content":"text"}
            }}
        })
        .to_string(),
    )
    .unwrap();
    let router = app(AppState::load_with_config(
        scratch.path(),
        Some("declared-output".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .unwrap());
    for &(stop, expected_content, expected_reasoning) in cases {
        for stream in [false, true] {
            for logprobs in [false, true] {
                let mut body = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1,"temperature":0,
                "logit_bias":{"22":1000},"stream":stream,"logprobs":logprobs});
                if let Some(stop) = stop {
                    body["stop"] = json!(stop);
                }
                let response = router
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
                assert_eq!(response.status(), StatusCode::OK);
                let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                if stream {
                    let text = std::str::from_utf8(&bytes).unwrap();
                    let mut content = String::new();
                    let mut reasoning = String::new();
                    for line in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
                        if line == "[DONE]" {
                            continue;
                        }
                        let chunk: Value = serde_json::from_str(line).unwrap();
                        assert!(chunk.get("error").is_none(), "{chunk}");
                        content.push_str(
                            chunk["choices"][0]["delta"]["content"]
                                .as_str()
                                .unwrap_or(""),
                        );
                        reasoning.push_str(
                            chunk["choices"][0]["delta"]["reasoning_content"]
                                .as_str()
                                .unwrap_or(""),
                        );
                    }
                    assert_eq!(content, expected_content, "{text}");
                    assert_eq!(reasoning, expected_reasoning, "{text}");
                } else {
                    let value: Value = serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(
                        value["choices"][0]["message"]["content"], expected_content,
                        "{value}"
                    );
                    assert_eq!(
                        value["choices"][0]["message"]["reasoning_content"]
                            .as_str()
                            .unwrap_or(""),
                        expected_reasoning,
                        "{value}"
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn declared_response_template_projects_real_generation_for_buffered_and_streamed_chat() {
    assert_declared_output_projection(
        "",
        "<think>秘密</think>答案",
        &[
            (None, "答案", "秘密"),
            (Some("密"), "", "秘"),
            (Some("案"), "答", "秘密"),
        ],
    )
    .await;
}

#[tokio::test]
async fn ordinary_template_prefill_is_emitted_for_buffered_streamed_and_logprob_chat() {
    assert_declared_output_projection(
        "<think>预填",
        "秘密</think>答案",
        &[
            (None, "答案", "预填秘密"),
            (Some("密"), "", "预填秘"),
            (Some("案"), "答", "预填秘密"),
        ],
    )
    .await;
    assert_declared_output_projection(
        "预填",
        "答案",
        &[
            (None, "预填答案", ""),
            (Some("案"), "预填答", ""),
            (Some("答"), "预填", ""),
        ],
    )
    .await;
}

#[cfg(feature = "native-backend")]
mod native_slots_http {
    use super::*;
    async fn call(
        router: axum::Router,
        method: &str,
        path: &str,
        body: Value,
    ) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }
    fn state(path: Option<PathBuf>) -> AppState {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        AppState::load_with_config(
            &fixture,
            Some("native".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                slot_save_path: path,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap()
    }
    #[tokio::test]
    async fn empty_slot_round_trip_uses_real_state_files() {
        let dir = tempfile::tempdir().unwrap();
        let router = app(state(Some(dir.path().into())));
        let (status, slots) = call(router.clone(), "GET", "/slots", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{slots}");
        assert_eq!(slots[0]["id"], 0);
        assert_eq!(slots[0]["is_processing"], false);
        let (_, props) = call(router.clone(), "GET", "/props", Value::Null).await;
        assert_eq!(props["endpoint_slots"], true);
        let (status, saved) = call(
            router.clone(),
            "POST",
            "/slots/0?action=save",
            json!({"filename":"cache.bin"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{saved}");
        assert_eq!(saved["n_saved"], 0);
        assert!(saved["n_written"].as_u64().unwrap() > 88);
        assert!(dir.path().join("cache.bin").exists());
        let (status, restored) = call(
            router.clone(),
            "POST",
            "/slots/0?action=restore",
            json!({"filename":"cache.bin"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{restored}");
        assert_eq!(saved["n_written"], restored["n_read"]);
        let (status, erased) = call(router, "POST", "/slots/0?action=erase", json!({})).await;
        assert_eq!(status, StatusCode::OK, "{erased}");
        assert_eq!(erased["n_erased"], 0);
    }
    #[tokio::test]
    async fn rejects_invalid_actions_paths_and_missing_or_corrupt_files() {
        let dir = tempfile::tempdir().unwrap();
        let router = app(state(Some(dir.path().into())));
        for (path, body, expected) in [
            ("/slots/0?action=other", json!({}), StatusCode::BAD_REQUEST),
            (
                "/slots/9?action=save",
                json!({"filename":"cache"}),
                StatusCode::BAD_REQUEST,
            ),
            (
                "/slots/0?action=save",
                json!({"filename":"../escape"}),
                StatusCode::BAD_REQUEST,
            ),
            ("/slots/0?action=save", json!({}), StatusCode::BAD_REQUEST),
            (
                "/slots/0?action=restore",
                json!({"filename":"missing"}),
                StatusCode::NOT_FOUND,
            ),
        ] {
            let (status, body) = call(router.clone(), "POST", path, body).await;
            assert_eq!(status, expected, "{path}: {body}");
        }
        std::fs::write(dir.path().join("corrupt"), b"broken").unwrap();
        let (status, body) = call(
            router.clone(),
            "POST",
            "/slots/0?action=restore",
            json!({"filename":"corrupt"}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        let (_, slots) = call(router, "GET", "/slots", Value::Null).await;
        assert_eq!(slots[0]["n_past"], 0);
    }
    #[tokio::test]
    async fn actions_require_operator_storage_configuration() {
        let (status, body) =
            call(app(state(None)), "POST", "/slots/0?action=erase", json!({})).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("--slot-save-path")
        );
    }
    #[tokio::test]
    async fn busy_slot_is_visible_and_save_waits_for_owner() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(Some(dir.path().into()));
        let driver = state
            .registry
            .lookup_loaded("")
            .unwrap()
            .unwrap()
            .engine
            .clone();
        let router = app(state);
        let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release, release_rx) = std::sync::mpsc::sync_channel(1);
        driver
            .workers
            .primary_sender()
            .unwrap()
            .send(DriverCommand::Block {
                entered,
                release: release_rx,
            })
            .await
            .unwrap();
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let (status, slots) = call(router.clone(), "GET", "/slots", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(slots[0]["is_processing"], true);
        let (status, _) = call(
            router.clone(),
            "GET",
            "/slots?fail_on_no_slot=1",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let task = tokio::spawn(call(
            router.clone(),
            "POST",
            "/slots/0?action=save",
            json!({"filename":"queued"}),
        ));
        tokio::task::yield_now().await;
        assert!(!task.is_finished());
        release.send(()).unwrap();
        let (status, body) = timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(dir.path().join("queued").exists());
        let (_, slots) = call(router, "GET", "/slots", Value::Null).await;
        assert_eq!(slots[0]["is_processing"], false);
    }
    #[tokio::test]
    async fn generated_cache_round_trips_and_resumes() {
        let dir = tempfile::tempdir().unwrap();
        let router = app(state(Some(dir.path().into())));
        let request =
            json!({"prompt":[0],"n_predict":3,"temperature":0,"ignore_eos":true,"id_slot":0});
        let (status, generated) =
            call(router.clone(), "POST", "/completion", request.clone()).await;
        assert_eq!(status, StatusCode::OK, "{generated}");
        let (_, before) = call(router.clone(), "GET", "/slots", Value::Null).await;
        assert!(before[0]["n_past"].as_u64().unwrap() > 0);
        let (status, saved) = call(
            router.clone(),
            "POST",
            "/slots/0?action=save",
            json!({"filename":"generated"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{saved}");
        assert!(saved["n_saved"].as_u64().unwrap() > 1);
        let (status, erased) =
            call(router.clone(), "POST", "/slots/0?action=erase", json!({})).await;
        assert_eq!(status, StatusCode::OK, "{erased}");
        assert_eq!(erased["n_erased"], before[0]["n_past"]);
        let (status, restored) = call(
            router.clone(),
            "POST",
            "/slots/0?action=restore",
            json!({"filename":"generated"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{restored}");
        assert_eq!(restored["n_restored"], saved["n_saved"]);
        let (_, after) = call(router.clone(), "GET", "/slots", Value::Null).await;
        assert_eq!(after[0]["n_past"], before[0]["n_past"]);
        let (status, resumed) = call(router, "POST", "/completion", request).await;
        assert_eq!(status, StatusCode::OK, "{resumed}");
        assert_eq!(generated["content"], resumed["content"]);
    }
    #[tokio::test]
    async fn explicit_slot_selection_requires_an_actual_lane() {
        let router = app(state(None));
        for id in [json!(1), json!(-2), json!("0")] {
            let (status, body) = call(
                router.clone(),
                "POST",
                "/completion",
                json!({"prompt":[0],"n_predict":1,"id_slot":id}),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        }
        let reference = app(AppState::load_with_config(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
            None,
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Ort,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        let (_, props) = call(reference.clone(), "GET", "/props", Value::Null).await;
        assert_eq!(props["total_slots"], 1);
        assert_eq!(props["endpoint_slots"], false);
        let (status, _) = call(reference.clone(), "GET", "/slots", Value::Null).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        let (status, body) = call(
            reference.clone(),
            "POST",
            "/completion",
            json!({"prompt":[0],"n_predict":1,"temperature":0,"ignore_eos":true,"return_tokens":true,"id_slot":0}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["tokens"].as_array().unwrap().len(), 1, "{body}");
        let (status, body) = call(
            reference,
            "POST",
            "/completion",
            json!({"prompt":[0],"n_predict":1,"id_slot":1}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("id_slot=1"),
            "{body}"
        );
    }
}

#[cfg(feature = "native-backend")]
mod lora_http {
    #[tokio::test]
    async fn automatic_composite_adapter_profile_preserves_defaults_and_refuses_unproved_owners() {
        let root = tempfile::tempdir().unwrap();
        fixture::build(
            root.path(),
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )
        .unwrap();
        let config = |parallel| ServerConfig {
            parallel,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        };
        let state = AppState::load_with_config(
            root.path(),
            Some("adapted".into()),
            config(ParallelWorkerCount::Auto),
        )
        .unwrap();
        let handle = state.registry.lookup_loaded("adapted").unwrap().unwrap();
        assert_eq!(handle.engine.parallel_policy.resolved, 1);
        assert!(!handle.engine.parallel_policy.reason.is_empty());
        assert_eq!(handle.engine.worker_statuses().len(), 1);
        let router = app(state);
        let (status, result) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":1.0}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        let (status, red) = call(router.clone(), "POST", "/completion", generation()).await;
        assert_eq!(status, StatusCode::OK, "{red}");
        assert_eq!(red["tokens"], json!([4, 4]));
        let mut blue = generation();
        blue["lora"] = json!([{"id":0,"scale":1.0}]);
        let (status, blue) = call(router.clone(), "POST", "/completion", blue).await;
        assert_eq!(status, StatusCode::OK, "{blue}");
        assert_eq!(blue["tokens"], json!([5, 5]));
        let (status, red) = call(router, "POST", "/completion", generation()).await;
        assert_eq!(status, StatusCode::OK, "{red}");
        assert_eq!(red["tokens"], json!([4, 4]));
        handle.engine.shutdown();
        drop(handle);
        let error = match AppState::load_with_config(
            root.path(),
            Some("adapted".into()),
            config(ParallelWorkerCount::new(2).unwrap()),
        ) {
            Ok(_) => panic!(
                "a composite workflow without independent owner capability must not pretend to create two Native workers"
            ),
            Err(error) => format!("{error:#}"),
        };
        assert!(
            error.contains("--parallel 2")
                && error.contains("--parallel 1")
                && error.contains("capability"),
            "{error}"
        );
    }
    use super::*;
    mod fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_lora_decoder.rs"
        ));
    }
    fn state(root: &std::path::Path, disabled: bool) -> AppState {
        fixture::build(
            root,
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )
        .unwrap();
        AppState::load_with_config(
            root,
            Some("adapted".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                lora_init_without_apply: disabled,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap()
    }
    async fn call(
        router: axum::Router,
        method: &str,
        path: &str,
        body: Value,
    ) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }
    fn generation() -> Value {
        json!({"prompt":[2,4],"n_predict":2,"temperature":0,"ignore_eos":true,"return_tokens":true})
    }
    fn embedding_state(root: &std::path::Path) -> AppState {
        fixture::embedding(
            root,
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )
        .unwrap();
        AppState::load_with_config(
            root,
            Some("adapted".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                lora_init_without_apply: true,
                ..Default::default()
            },
        )
        .unwrap()
    }
    #[tokio::test]
    async fn embedding_failures_preserve_the_actual_workflow_cause() {
        let root = tempfile::tempdir().unwrap();
        let state = embedding_state(root.path());
        std::fs::remove_file(root.path().join("adapters/red/adapter.json")).unwrap();
        let (status, error) = call(
            app(state),
            "POST",
            "/v1/embeddings",
            json!({"model":"adapted","input":[2,4],"lora":[{"id":1,"scale":1}]}),
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
        let message = error["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("embedding workflow execution failed"),
            "{message}"
        );
        assert!(
            message.contains("failed to resolve adapter artifact")
                && message.contains("adapter.json"),
            "{message}"
        );
    }
    #[tokio::test]
    async fn admitted_embedding_batch_keeps_defaults_while_global_settings_change() {
        let root = tempfile::tempdir().unwrap();
        let state = embedding_state(root.path());
        let driver = state
            .registry
            .lookup_loaded("")
            .unwrap()
            .unwrap()
            .engine
            .clone();
        let router = app(state);
        let (status, result) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":0.5}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release, release_rx) = std::sync::mpsc::sync_channel(1);
        driver
            .workers
            .primary_sender()
            .unwrap()
            .send(DriverCommand::Block {
                entered,
                release: release_rx,
            })
            .await
            .unwrap();
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let initial = driver.generation_capacity.available_permits();
        let task = tokio::spawn(call(
            router.clone(),
            "POST",
            "/v1/embeddings",
            json!({"model":"adapted","input":[[2,4],[2,4]]}),
        ));
        timeout(Duration::from_secs(5), async {
            while driver.generation_capacity.available_permits() == initial {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let (status, result) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":0,"scale":0.5}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        release.send(()).unwrap();
        let (status, result) = timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{result}");
        fn strongest(value: &Value) -> usize {
            value
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.as_f64().unwrap().total_cmp(&b.as_f64().unwrap()))
                .unwrap()
                .0
        }
        for row in result["data"].as_array().unwrap() {
            assert_eq!(strongest(&row["embedding"]), 4, "{row}");
        }
        let (status, next) = call(
            router.clone(),
            "POST",
            "/v1/embeddings",
            json!({"model":"adapted","input":[2,4]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{next}");
        assert_eq!(strongest(&next["data"][0]["embedding"]), 5);
        let (_, props) = call(router, "GET", "/props", Value::Null).await;
        assert_eq!(props["nxrt_capabilities"]["lora_embeddings"], true);
    }
    #[tokio::test]
    async fn generation_adapters_cannot_silently_bypass_the_embedding_workflow() {
        let root = tempfile::tempdir().unwrap();
        let router = app(state(root.path(), true));
        for (path, body) in [
            (
                "/v1/embeddings",
                json!({"model":"adapted","input":[2,4],"lora":[{"id":1,"scale":1}]}),
            ),
            (
                "/embedding",
                json!({"content":[2,4],"lora":[{"id":1,"scale":1}]}),
            ),
        ] {
            let (status, error) = call(router.clone(), "POST", path, body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("embedding v1"),
                "{error}"
            );
        }
        let (_, props) = call(router, "GET", "/props", Value::Null).await;
        assert_eq!(props["nxrt_capabilities"]["lora_embeddings"], false);
    }
    #[tokio::test]
    async fn embeddings_snapshot_defaults_and_execute_request_overrides() {
        let root = tempfile::tempdir().unwrap();
        fixture::embedding(
            root.path(),
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )
        .unwrap();
        let router = app(AppState::load_with_config(
            root.path(),
            Some("adapted".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                lora_init_without_apply: true,
                ..Default::default()
            },
        )
        .unwrap());
        let req = json!({"model":"adapted","input":[2,4]});
        let (status, base) = call(router.clone(), "POST", "/v1/embeddings", req.clone()).await;
        assert_eq!(status, StatusCode::OK, "{base}");
        let (status, body) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":0.5}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, red) = call(router.clone(), "POST", "/v1/embeddings", req.clone()).await;
        assert_eq!(status, StatusCode::OK, "{red}");
        let a = red["data"][0]["embedding"].as_array().unwrap();
        let b = base["data"][0]["embedding"].as_array().unwrap();
        assert!((a[4].as_f64().unwrap() - b[4].as_f64().unwrap() - 5000.0).abs() < 0.01);
        let mut override_req = req.clone();
        override_req["lora"] = json!([]);
        let (status, overridden) =
            call(router.clone(), "POST", "/v1/embeddings", override_req).await;
        assert_eq!(status, StatusCode::OK, "{overridden}");
        assert_eq!(overridden, base);
        let (status, native) = call(
            router.clone(),
            "POST",
            "/embedding",
            json!({"content":[2,4],"embd_normalize":-1,"lora":[{"id":0,"scale":0.5}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{native}");
        assert!(
            (native[0]["embedding"][0][5].as_f64().unwrap() - b[5].as_f64().unwrap() - 5000.0)
                .abs()
                < 0.01,
            "{native}"
        );
        let mut invalid = req;
        invalid["lora"] = json!([{"id":99,"scale":1}]);
        assert_eq!(
            call(router.clone(), "POST", "/v1/embeddings", invalid)
                .await
                .0,
            StatusCode::BAD_REQUEST
        );
        let (_, again) = call(
            router,
            "POST",
            "/v1/embeddings",
            json!({"model":"adapted","input":[[2,4],[2,4]]}),
        )
        .await;
        assert_eq!(again["data"][0]["embedding"], red["data"][0]["embedding"]);
        assert_eq!(again["data"][0]["embedding"], again["data"][1]["embedding"]);
    }
    #[tokio::test]
    async fn global_defaults_and_request_override_execute_selected_adapters() {
        let root = tempfile::tempdir().unwrap();
        let router = app(state(root.path(), false));
        let (status, catalog) = call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{catalog}");
        assert_eq!(catalog[0]["id"], 0);
        assert_eq!(catalog[1]["id"], 1);
        assert_eq!(catalog[0]["scale"], 1.0);
        assert_eq!(catalog[1]["scale"], 1.0);
        assert_eq!(catalog[1]["path"], "adapters/red/adapter.json");
        let (status, result) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":1.0}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        let (status, red) = call(router.clone(), "POST", "/completion", generation()).await;
        assert_eq!(status, StatusCode::OK, "{red}");
        assert_eq!(red["tokens"], json!([4, 4]));
        let mut blue = generation();
        blue["lora"] = json!([{"id":0,"scale":1.0}]);
        let (status, blue) = call(router.clone(), "POST", "/completion", blue).await;
        assert_eq!(status, StatusCode::OK, "{blue}");
        assert_eq!(blue["tokens"], json!([5, 5]));
        let (_, catalog) = call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
        assert_eq!(catalog[0]["scale"], 0.0);
        assert_eq!(catalog[1]["scale"], 1.0);
        let (_, again) = call(router, "POST", "/completion", generation()).await;
        assert_eq!(again["tokens"], json!([4, 4]));
    }
    #[tokio::test]
    async fn empty_selection_disables_all_and_invalid_updates_are_atomic() {
        let root = tempfile::tempdir().unwrap();
        let router = app(state(root.path(), true));
        let (_, baseline) = call(router.clone(), "POST", "/completion", generation()).await;
        for request in [
            json!([{"id":99,"scale":1}]),
            json!([{"id":"0","scale":1}]),
            json!([{"id":-1,"scale":1}]),
            json!([{"id":0,"scale":1e99}]),
        ] {
            let (status, body) = call(router.clone(), "POST", "/lora-adapters", request).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        }
        let (_, catalog) = call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
        assert_eq!(catalog[0]["scale"], 0.0);
        assert_eq!(catalog[1]["scale"], 0.0);
        let (status, body) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":1},{"id":1,"scale":0},{"id":0,"scale":null}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, body) =
            call(router.clone(), "POST", "/lora-adapters", json!([{"id":1}])).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, body) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":17.0,"path":"/not-opened/display-only.json"}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let mut request = generation();
        request["lora"] = json!([]);
        let (status, disabled) = call(router.clone(), "POST", "/completion", request).await;
        assert_eq!(status, StatusCode::OK, "{disabled}");
        assert_eq!(disabled["tokens"], baseline["tokens"]);
        let (_, enabled) = call(router, "POST", "/completion", generation()).await;
        assert_eq!(enabled["tokens"], json!([4, 4]));
    }
    #[tokio::test]
    async fn chat_and_openai_completion_use_the_same_adapter_selection() {
        let root = tempfile::tempdir().unwrap();
        let router = app(state(root.path(), true));
        let (status, result) = call(
            router.clone(),
            "POST",
            "/v1/completions",
            json!({"prompt":"hello","max_tokens":2,"temperature":0,"lora":[{"id":0,"scale":1}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert!(
            result["choices"][0]["text"]
                .as_str()
                .unwrap()
                .contains("world"),
            "{result}"
        );
        let (status,result)=call(router.clone(),"POST","/v1/chat/completions",json!({"messages":[{"role":"user","content":"world"}],"max_tokens":2,"temperature":0,"lora":[{"id":1,"scale":1}]})).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert!(
            result["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .contains("hello"),
            "{result}"
        );
        let (status,result)=call(router.clone(),"POST","/v1/responses",json!({"input":"world","max_output_tokens":2,"temperature":0,"lora":[{"id":1,"scale":1}]})).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert!(
            result["output"][0]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("hello"),
            "{result}"
        );
        let (status,result)=call(router,"POST","/v1/messages",json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":2,"temperature":0,"lora":[{"id":0,"scale":1}]})).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert!(
            result["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("world"),
            "{result}"
        );
    }
    #[tokio::test]
    async fn absent_adapter_service_is_an_empty_catalog_and_rejects_nonempty_requests() {
        let router = app(tiny_state());
        assert_eq!(
            call(router.clone(), "GET", "/lora-adapters", Value::Null).await,
            (StatusCode::OK, json!([]))
        );
        assert_eq!(
            call(router.clone(), "POST", "/lora-adapters", json!([])).await,
            (StatusCode::OK, json!({"success":true}))
        );
        for path in ["/lora-adapters", "/completion"] {
            let body = if path == "/lora-adapters" {
                json!([{"id":0,"scale":1}])
            } else {
                let mut value = generation();
                value["lora"] = json!([{"id":0,"scale":1}]);
                value
            };
            let (status, error) = call(router.clone(), "POST", path, body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("adapter")
            );
        }
    }
    #[tokio::test]
    async fn admitted_generation_keeps_its_defaults_when_global_scale_changes() {
        let root = tempfile::tempdir().unwrap();
        let state = state(root.path(), true);
        let driver = state
            .registry
            .lookup_loaded("")
            .unwrap()
            .unwrap()
            .engine
            .clone();
        let router = app(state);
        call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":1}]),
        )
        .await;
        let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release, release_rx) = std::sync::mpsc::sync_channel(1);
        driver
            .workers
            .primary_sender()
            .unwrap()
            .send(DriverCommand::Block {
                entered,
                release: release_rx,
            })
            .await
            .unwrap();
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let initial = driver.generation_capacity.available_permits();
        let task = tokio::spawn(call(router.clone(), "POST", "/completion", generation()));
        timeout(Duration::from_secs(5), async {
            while driver.generation_capacity.available_permits() == initial {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let (status, result) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":0,"scale":1}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        release.send(()).unwrap();
        let (status, result) = timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["tokens"], json!([4, 4]));
        let (status, result) = call(router, "POST", "/completion", generation()).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["tokens"], json!([5, 5]));
    }
    #[tokio::test]
    async fn catalogs_and_defaults_are_bound_to_the_selected_model() {
        let root = tempfile::tempdir().unwrap();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for name in ["a", "b"] {
            fixture::build(&root.path().join(name), &fixtures).unwrap();
        }
        let state = AppState::load_from_specs(
            ["a", "b"]
                .into_iter()
                .map(|name| ModelSpec {
                    preset: None,
                    package_variant: None,
                    id: name.into(),
                    path: root.path().join(name).into(),
                    eager: name == "a",
                    warmup: false,
                })
                .collect(),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                lora_init_without_apply: true,
                ..Default::default()
            },
        )
        .unwrap();
        let router = app(state);
        let (status, _) = call(
            router.clone(),
            "GET",
            "/lora-adapters?model=b&autoload=false",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, result) = call(
            router.clone(),
            "POST",
            "/lora-adapters?model=a",
            json!([{"id":1,"scale":1}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        let (status, catalog) =
            call(router.clone(), "GET", "/lora-adapters?model=b", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{catalog}");
        assert_eq!(catalog[0]["scale"], 0.0);
        assert_eq!(catalog[1]["scale"], 0.0);
        let (_, a) = call(
            router,
            "GET",
            "/lora-adapters?model=a&autoload=false",
            Value::Null,
        )
        .await;
        assert_eq!(a[1]["scale"], 1.0);
    }

    #[tokio::test]
    async fn replayed_chat_session_switches_composition_without_reusing_old_tensors() {
        let root = tempfile::tempdir().unwrap();
        let router = app(state(root.path(), true));
        let (status, session) = call(router.clone(), "POST", "/v1/sessions", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{session}");
        for (id, word) in [(1, "hello"), (0, "world")] {
            let body = json!({"messages":[{"role":"user","content":"quick"}],"max_tokens":2,"temperature":0,"lora":[{"id":id,"scale":1}]});
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .header("X-Session-Id", session["id"].as_str().unwrap())
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let body: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                    .unwrap();
            assert_eq!(status, StatusCode::OK, "{body}");
            assert!(
                body["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .contains(word),
                "{body}"
            );
        }
    }
    #[tokio::test]
    async fn failed_model_owner_cannot_accept_default_updates() {
        let root = tempfile::tempdir().unwrap();
        let state = state(root.path(), true);
        let driver = state
            .registry
            .lookup_loaded("")
            .unwrap()
            .unwrap()
            .engine
            .clone();
        driver
            .workers
            .primary_sender()
            .unwrap()
            .send(DriverCommand::Panic)
            .await
            .unwrap();
        timeout(Duration::from_secs(5), async {
            while driver.workers.primary_sender().is_ok() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let (status, error) = call(
            app(state),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":1}]),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("reload the model")
        );
    }
}

mod systemone_decisions {
    use super::*;
    async fn call(
        router: axum::Router,
        method: &str,
        path: &str,
        body: Value,
    ) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        (response.status(), json_body(response).await)
    }
    fn fixture() -> AppState {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision");
        AppState::load_with_config(
            &root,
            Some("decision-fixture".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap()
    }
    fn policy_fixture() -> (tempfile::TempDir, AppState) {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision");
        let dir = tempfile::tempdir().unwrap();
        for file in ["tokenizer.json", "model.onnx.textproto"] {
            std::fs::copy(root.join(file), dir.path().join(file)).unwrap();
        }
        let mut metadata: serde_yaml::Value = serde_yaml::from_str(
            &std::fs::read_to_string(root.join("inference_metadata.yaml")).unwrap(),
        )
        .unwrap();
        metadata["schema_version"] = serde_yaml::Value::String("v1.11".into());
        metadata["profiles"]["decision_head"]["decision"]["input_policy"] = serde_yaml::to_value(json!({
            "state":"payload",
            "instructions":{"kind":"optional","default":"the","payload":"text"},
            "default_type":"choice", "max_questions":1,
            "choice":{"kind":"dynamic","minimum":2,"order":"request","descriptions":"payload","nonempty_keys":true},
            "score":{"minimum":2,"maximum":2,"descriptions":"payload","legend":"canonical_json_text"},
            "noul":{"order":"true_first","criteria":{"kind":"permissive","no_yes_aliases":true}}
        })).unwrap();
        std::fs::write(
            dir.path().join("inference_metadata.yaml"),
            serde_yaml::to_string(&metadata).unwrap(),
        )
        .unwrap();
        let state = AppState::load_with_config(
            dir.path(),
            Some("policy-fixture".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap();
        (dir, state)
    }
    #[tokio::test]
    async fn systemone_authored_policy_controls_defaults_order_and_boolean_mapping() {
        let (_dir, state) = policy_fixture();
        let router = app(state);
        let (status, result) = call(
            router.clone(),
            "POST",
            "/v1/systemone",
            json!({
                "state":"hello", "ignored":true,
                "questions":{"x":{"criteria":{"z":"hello","a":"world"},"ignored":true}}
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["answers"]["x"]["choice"], "z");
        assert_eq!(result["usage"], json!({"input_tokens":6,"output_tokens":0}));
        let (status, result) = call(router.clone(), "POST", "/v1/systemone", json!({
            "state":"hello", "questions":{"x":{"type":"noul","criteria":{"yes":"hello","no":"world"}}}
        })).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert!(
            result["answers"]["x"]["noul"].as_f64().unwrap() > 0.7,
            "{result}"
        );
        for body in [
            json!({"state":null,"questions":{"x":{"criteria":{"a":"hello","b":"world"}}}}),
            json!({"state":"hello","questions":{"x":{"instructions":null,"criteria":{"a":"hello","b":"world"}}}}),
            json!({"state":"hello","questions":{"x":{"type":"score","criteria":["a","b","c"]}}}),
            json!({"state":"hello","questions":{"a":{"criteria":{"a":"hello","b":"world"}},"b":{"criteria":{"a":"hello","b":"world"}}}}),
        ] {
            let (status, error) = call(router.clone(), "POST", "/v1/systemone", body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(error["error"]["message"].as_str().unwrap().len() > 20);
        }
        let (status, result) = call(router, "POST", "/v1/systemone", json!({
            "state":"hello", "questions":{"x":{"type":"score","criteria":["hello",{"z":2,"a":1}]}}
        })).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(
            result["answers"]["x"]["legend"],
            json!({"0":"hello","1":"{\"a\":1,\"z\":2}"})
        );
    }
    fn request(state: &str) -> Value {
        json!({"state":state,"questions":{
            "select":{"type":"choice","instructions":"the","criteria":{"a":"hello","b":"world"}},
            "level":{"type":"score","instructions":"the","criteria":["hello","world"]},
            "yes":{"type":"noul","instructions":"the","criteria":{"false":"hello","true":"world"}}
        }})
    }
    #[tokio::test]
    async fn systemone_evaluates_choice_score_and_noul_without_generated_tokens() {
        let router = app(fixture());
        for (state, best) in [("hello", "a"), ("world", "b")] {
            let (status, result) =
                call(router.clone(), "POST", "/v1/systemone", request(state)).await;
            assert_eq!(status, StatusCode::OK, "{result}");
            assert_eq!(result["model"], "decision-fixture");
            assert_eq!(result["answers"]["select"]["choice"], best);
            let p = result["answers"]["select"]["probabilities"]["b"]
                .as_f64()
                .unwrap();
            assert!((result["answers"]["level"]["score"].as_f64().unwrap() - p).abs() < 1e-6);
            assert!((result["answers"]["yes"]["noul"].as_f64().unwrap() - p).abs() < 1e-6);
            assert_eq!(
                result["answers"]["level"]["legend"],
                json!({"0":"hello","1":"world"})
            );
            assert_eq!(
                result["usage"],
                json!({"input_tokens":18,"output_tokens":0})
            );
        }
        let (_, props) = call(router, "GET", "/props", Value::Null).await;
        assert_eq!(props["nxrt_capabilities"]["decision"], true);
        assert_eq!(props["nxrt_capabilities"]["server_tools"], false);
    }
    #[tokio::test]
    async fn systemone_refuses_unsupported_models_media_and_malformed_questions() {
        let (status, result) =
            call(app(tiny_state()), "POST", "/v1/systemone", request("hello")).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{result}");
        assert_eq!(result["error"]["type"], "not_supported_error");
        let router = app(fixture());
        for value in [
            json!({"state":"hello","questions":{}}),
            json!({"questions":{"x":{"type":"noul","instructions":"the"}}}),
            json!({"state":"hello","questions":{"x":{"type":"noul"}}}),
            json!({"state":"hello","questions":{"x":{"type":"choice","instructions":"the","criteria":[]}}}),
            json!({"state":"hello","questions":{"x":{"type":"score","instructions":"the","criteria":["one"]}}}),
            json!({"state":"hello","questions":{"x":{"type":"noul","instructions":"the","criteria":{"unread":true}}}}),
            json!({"state":"hello","questions":{"x":{"type":"noul","instructions":{"type":"input_audio","data":"abc"}}}}),
            json!({"state":"hello","questions":{"x":{"type":"invalid","instructions":"the"}}}),
            json!({"state":"hello","questions":{"x":{"type":"choice","instructions":"the","criteria":{"a":"hello"}}}}),
            json!({"state":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}],"questions":{"x":{"type":"noul","instructions":"the"}}}),
        ] {
            let (status, result) = call(router.clone(), "POST", "/v1/systemone", value).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
            assert!(
                result["error"]["message"].as_str().unwrap().len() > 30,
                "{result}"
            );
        }
        let mut media = request("hello");
        media["images"] = json!(["data:image/png;base64,AA=="]);
        let (status, result) = call(router, "POST", "/v1/systemone", media).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
    }
    #[tokio::test]
    async fn systemone_checks_all_preparation_and_capacity_before_execution() {
        let mut state = fixture();
        state.config.max_decision_questions = std::num::NonZeroUsize::new(1).unwrap();
        let (status, _) = call(app(state), "POST", "/v1/systemone", request("hello")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let mut state = fixture();
        state.config.max_decision_options = std::num::NonZeroUsize::new(1).unwrap();
        let (status, _) = call(app(state), "POST", "/v1/systemone", request("hello")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let mut state = fixture();
        state.config.max_decision_input_tokens = std::num::NonZeroUsize::new(2).unwrap();
        let (status, result) = call(app(state), "POST", "/v1/systemone", request("hello")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
        assert!(
            result["error"]["message"]
                .as_str()
                .unwrap()
                .contains("budget")
        );
        for (bytes, operations) in [(3, 1_000_000), (4 * 1024 * 1024, 1)] {
            let mut state = fixture();
            state.config.max_decision_prompt_bytes = std::num::NonZeroUsize::new(bytes).unwrap();
            state.config.max_decision_template_operations =
                std::num::NonZeroU64::new(operations).unwrap();
            let (status, result) =
                call(app(state), "POST", "/v1/systemone", request("hello")).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
            assert!(
                result["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("max_output_bytes"),
                "{result}"
            );
        }
        let router = app(fixture());
        let mut invalid = request("hello");
        invalid["questions"]["select"]["criteria"] = json!({"a":"hello"});
        let (status, _) = call(router.clone(), "POST", "/v1/systemone", invalid).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = call(router, "POST", "/v1/systemone", request("world")).await;
        assert_eq!(status, StatusCode::OK);
    }
}

mod systemone_images {
    use super::*;
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision_images")
    }
    fn uri(name: &str) -> String {
        format!(
            "data:image/png;base64,{}",
            STANDARD.encode(std::fs::read(root().join(name)).unwrap())
        )
    }
    fn router(limit: usize) -> axum::Router {
        let config = ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            max_decision_media_bytes: std::num::NonZeroUsize::new(limit).unwrap(),
            ..Default::default()
        };
        app(AppState::load_with_config(&root(), Some("vision-decisions".into()), config).unwrap())
    }
    async fn post(router: axum::Router, body: Value) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        (response.status(), json_body(response).await)
    }
    fn body() -> Value {
        json!({"state":"hello", "questions":{"route":{"criteria":{"a":"first","b":"second"}}}})
    }
    #[tokio::test]
    async fn systemone_images_files_and_chat_forms_keep_native_input_order() {
        let router = router(1024 * 1024);
        let white = uri("white.png");
        let black = uri("black.png");
        for wrapped in [false, true] {
            for image_url in [json!(white), json!({"url":white})] {
                let messages = json!([{"role":"user","content":[{"type":"text","text":"hello"}]}]);
                let state = if wrapped {
                    json!({"messages":messages,"extra":"preserved"})
                } else {
                    messages
                };
                let mut direct = body();
                direct["state"] = state.clone();
                direct["files"] = json!([white, black, white]);
                let (status, expected) = post(router.clone(), direct).await;
                assert_eq!(status, StatusCode::OK, "{expected}");
                let mut mixed = body();
                mixed["state"] = state;
                mixed["files"] = json!([white]);
                mixed["images"] = json!([black]);
                let messages = if wrapped {
                    &mut mixed["state"]["messages"]
                } else {
                    &mut mixed["state"]
                };
                messages[0]["content"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"type":"image_url","image_url":image_url}));
                let (status, actual) = post(router.clone(), mixed.clone()).await;
                assert_eq!(status, StatusCode::OK, "{actual}");
                assert_eq!(
                    actual, expected,
                    "media extraction must preserve textual state and file order"
                );
                mixed["images"] = json!([white]);
                let messages = if wrapped {
                    &mut mixed["state"]["messages"]
                } else {
                    &mut mixed["state"]
                };
                messages[0]["content"][1]["image_url"] = json!(black);
                let (status, swapped) = post(router.clone(), mixed).await;
                assert_eq!(status, StatusCode::OK, "{swapped}");
                assert_ne!(
                    actual["answers"]["route"]["probabilities"],
                    swapped["answers"]["route"]["probabilities"]
                );
                assert_eq!(actual["usage"]["output_tokens"], 0);
            }
        }
    }
    #[tokio::test]
    async fn systemone_images_share_budget_and_reject_media_before_inference() {
        let bytes = std::fs::read(root().join("white.png")).unwrap().len();
        let router = router(bytes);
        let white = uri("white.png");
        let black = uri("black.png");
        let mut request = body();
        request["images"] = json!([white, white, white]);
        let (status, result) = post(router.clone(), request.clone()).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "duplicate image references share one encoded allocation: {result}"
        );
        let baseline_usage = result["usage"]["input_tokens"].as_u64().unwrap();
        let mut multiple = request.clone();
        multiple["questions"]["again"] = multiple["questions"]["route"].clone();
        let (status, shared) = post(router.clone(), multiple).await;
        assert_eq!(status, StatusCode::OK, "{shared}");
        assert_eq!(shared["answers"].as_object().unwrap().len(), 2);
        assert_eq!(shared["usage"]["input_tokens"], 2 * baseline_usage);
        request["images"] = json!([white, black, white]);
        let (status, result) = post(router.clone(), request).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{result}");
        assert!(
            result["error"]["message"]
                .as_str()
                .unwrap()
                .contains("--max-decision-media-bytes")
        );
        for images in [
            json!([white, white]),
            json!([white, white, white, white]),
            json!(["http://127.0.0.1:1/no-fetch", white, white]),
            json!(["data:image/png;base64,AA==", white, white]),
        ] {
            let mut request = body();
            request["images"] = images;
            let (status, result) = post(router.clone(), request).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
            assert!(
                result["error"]["message"].as_str().unwrap().len() > 30,
                "{result}"
            );
        }
        // A rejected request must not consume request-local media quota or poison the model.
        let mut request = body();
        request["files"] = json!([white, white, white]);
        let (status, result) = post(router, request).await;
        assert_eq!(status, StatusCode::OK, "{result}");
    }
    #[tokio::test]
    async fn systemone_image_expansion_limit_is_an_actionable_client_error() {
        let tokenizer =
            onnx_genai_model_io::Tokenizer::from_file(root().join("tokenizer.json")).unwrap();
        let count = tokenizer
            .inner()
            .encode("\"hello\" the", true)
            .unwrap()
            .get_attention_mask()
            .iter()
            .filter(|x| **x != 0)
            .count();
        let config = ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            max_decision_input_tokens: std::num::NonZeroUsize::new(count).unwrap(),
            ..Default::default()
        };
        let router =
            app(
                AppState::load_with_config(&root(), Some("vision-decisions".into()), config)
                    .unwrap(),
            );
        let mut request = body();
        let white = uri("white.png");
        request["files"] = json!([white, white, white]);
        let (status, result) = post(router, request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
        assert!(
            result["error"]["message"]
                .as_str()
                .unwrap()
                .contains("including media, exceeding"),
            "{result}"
        );
    }
}

mod systemone_audio {
    use super::*;
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision_audio")
    }
    fn audio(samples: usize, tone: bool) -> String {
        let values = (0..samples)
            .map(|i| {
                if tone {
                    (i as f32 * 0.19).sin() * 0.5
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        STANDARD.encode(onnx_genai_preprocess::audio::encode_wav_pcm16(&values, 16000, 1).unwrap())
    }
    fn image() -> String {
        format!(
            "data:image/png;base64,{}",
            STANDARD.encode(std::fs::read(root().join("white.png")).unwrap())
        )
    }
    fn router(limit: usize) -> axum::Router {
        app(AppState::load_with_config(
            &root(),
            Some("audio-decisions".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_decision_media_bytes: std::num::NonZeroUsize::new(limit).unwrap(),
                ..Default::default()
            },
        )
        .unwrap())
    }
    fn body() -> Value {
        json!({"state":"hello","files":[image(),format!("data:audio/wav;base64,{}",audio(1600,false))],"questions":{"route":{"instructions":{"type":"input_audio","input_audio":{"data":audio(3200,false)}},"criteria":{"a":"first","b":"second"}}}})
    }
    async fn post(router: axum::Router, body: Value) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        (response.status(), json_body(response).await)
    }
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn systemone_audio_files_alias_executes_native_media_and_preserves_budget() {
        let native_server = |limit| {
            app(AppState::load_with_config(
                &root(),
                Some("audio-decisions".into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    max_decision_media_bytes: std::num::NonZeroUsize::new(limit).unwrap(),
                    engine_config: onnx_genai_engine::EngineConfig {
                        decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                        native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap())
        };
        let canonical = body();
        let media = canonical["files"].as_array().unwrap().clone();
        let server = native_server(1024 * 1024);
        let (status, expected) = post(server.clone(), canonical.clone()).await;
        assert_eq!(status, StatusCode::OK, "{expected}");
        for (files, images, audio) in [
            (vec![], vec![], media.clone()),
            (vec![media[0].clone()], vec![], vec![media[1].clone()]),
            (vec![], vec![media[0].clone()], vec![media[1].clone()]),
        ] {
            let mut request = canonical.clone();
            request["files"] = json!(files);
            request["images"] = json!(images);
            request["audio"] = json!(audio);
            let (status, actual) = post(server.clone(), request).await;
            assert_eq!(status, StatusCode::OK, "{actual}");
            assert_eq!(actual, expected);
        }
        let mut request = canonical;
        request.as_object_mut().unwrap().remove("files");
        request["audio"] = json!(media);
        let (status, error) = post(native_server(1), request.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        request["audio"] = json!(["https://example.invalid/audio.wav"]);
        let (status, error) = post(server, request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("audio[0]"),
            "{error}"
        );
    }
    #[tokio::test]
    async fn systemone_mp3_state_and_spoken_questions_execute_native_audio_preprocessing() {
        let mp3 = include_bytes!("../../../tests/fixtures/audio/stereo-tone.mp3");
        let decoded = onnx_genai_preprocess::audio::decode_audio(
            mp3,
            onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
        )
        .unwrap();
        let wav = onnx_genai_preprocess::audio::encode_wav_pcm16(
            &decoded.samples,
            decoded.sample_rate,
            1,
        )
        .unwrap();
        let router = router(1024 * 1024);
        let mut results = Vec::new();
        for (mime, bytes) in [
            ("audio/mpeg", mp3.as_slice()),
            ("audio/wav", wav.as_slice()),
        ] {
            let mut request = body();
            request["files"][1] = json!(format!("data:{mime};base64,{}", STANDARD.encode(bytes)));
            request["questions"]["route"]["instructions"]["input_audio"]["data"] =
                json!(STANDARD.encode(bytes));
            let (status, result) = post(router.clone(), request).await;
            assert_eq!(status, StatusCode::OK, "{result}");
            results.push(result);
        }
        assert_eq!(results[0]["usage"], results[1]["usage"]);
        for key in ["a", "b"] {
            let a = results[0]["answers"]["route"]["probabilities"][key]
                .as_f64()
                .unwrap();
            let b = results[1]["answers"]["route"]["probabilities"][key]
                .as_f64()
                .unwrap();
            assert!((a - b).abs() < 0.001, "{key}: {a} vs {b}");
        }
    }
    #[tokio::test]
    async fn systemone_codec_matrix_preserves_state_and_spoken_question_results() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/audio/codec-matrix");
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(fixtures.join("manifest.json")).unwrap())
                .unwrap();
        let router = router(1024 * 1024);
        for case in manifest["cases"].as_array().unwrap() {
            let file = case["file"].as_str().unwrap();
            let bytes = std::fs::read(fixtures.join(file)).unwrap();
            let decoded = onnx_genai_preprocess::audio::decode_audio(
                &bytes,
                onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
            )
            .unwrap();
            let reference = onnx_genai_preprocess::audio::encode_wav_f32(
                &decoded.samples,
                decoded.sample_rate,
                1,
            )
            .unwrap();
            let mut results = Vec::new();
            for bytes in [&bytes, &reference] {
                let mut request = body();
                request["files"][1] = json!(format!(
                    "data:audio/{};base64,{}",
                    case["codec"].as_str().unwrap(),
                    STANDARD.encode(bytes)
                ));
                request["questions"]["route"]["instructions"]["input_audio"]["data"] =
                    json!(STANDARD.encode(bytes));
                let (status, result) = post(router.clone(), request).await;
                assert_eq!(status, StatusCode::OK, "{file}: {result}");
                results.push(result);
            }
            assert_eq!(results[0], results[1], "{file}");
        }
    }
    #[tokio::test]
    async fn systemone_audio_spoken_questions_are_independent_and_usage_is_actual() {
        let router = router(1024 * 1024);
        let request = body();
        let (status, one) = post(router.clone(), request.clone()).await;
        assert_eq!(status, StatusCode::OK, "{one}");
        let mut multiple = request;
        multiple["questions"]["other"] = multiple["questions"]["route"].clone();
        multiple["questions"]["other"]["instructions"]["input_audio"] =
            json!({"url":format!("data:audio/wav;base64,{}",audio(3200,true))});
        let (status, two) = post(router.clone(), multiple).await;
        assert_eq!(status, StatusCode::OK, "{two}");
        assert_eq!(two["answers"]["route"], one["answers"]["route"]);
        assert_ne!(
            two["answers"]["other"]["probabilities"],
            one["answers"]["route"]["probabilities"]
        );
        assert_eq!(
            two["usage"]["input_tokens"].as_u64().unwrap(),
            2 * one["usage"]["input_tokens"].as_u64().unwrap()
        );
        assert_eq!(two["usage"]["output_tokens"], 0);
        let mut longer = body();
        longer["questions"]["route"]["instructions"]["input_audio"]["data"] =
            json!(audio(4800, false));
        let (status, result) = post(router.clone(), longer).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(
            result["usage"]["input_tokens"].as_u64().unwrap(),
            one["usage"]["input_tokens"].as_u64().unwrap() + 10
        );
        let response = router
            .oneshot(
                Request::builder()
                    .uri("/props")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let props = json_body(response).await;
        assert_eq!(
            props["nxrt_capabilities"]["decision_media_order"],
            json!(["image", "audio"])
        );
        assert_eq!(
            props["nxrt_capabilities"]["decision_spoken_instructions"],
            true
        );
    }
    #[tokio::test]
    async fn systemone_audio_chat_parts_preserve_state_and_media_order() {
        let router = router(1024 * 1024);
        for wrapped in [false, true] {
            let messages = json!([{"role":"user","content":[{"type":"text","text":"hello"}]}]);
            let state = if wrapped {
                json!({"messages":messages,"extra":17})
            } else {
                messages
            };
            let mut direct = body();
            direct["state"] = state.clone();
            let (status, expected) = post(router.clone(), direct).await;
            assert_eq!(status, StatusCode::OK, "{expected}");
            let mut embedded = body();
            embedded["state"] = state;
            embedded["files"] = json!([]);
            let content = if wrapped {
                &mut embedded["state"]["messages"][0]["content"]
            } else {
                &mut embedded["state"][0]["content"]
            };
            content.as_array_mut().unwrap().extend([
                json!({"type":"image_url","image_url":{"url":image()}}),
                json!({"type":"input_audio","input_audio":{"data":audio(1600,false)}}),
            ]);
            let (status, result) = post(router.clone(), embedded).await;
            assert_eq!(status, StatusCode::OK, "{result}");
            assert_eq!(result, expected);
        }
    }
    #[tokio::test]
    async fn systemone_audio_rejects_invalid_media_and_shares_request_budget() {
        let router = router(1024 * 1024);
        for (mutation, diagnostic) in [
            (0, "order"),
            (1, "questions.route"),
            (2, "questions.route"),
            (3, "questions.route"),
            (4, "supported encoded audio"),
            (5, "omits required"),
        ] {
            let mut request = body();
            match mutation {
                0 => request["files"].as_array_mut().unwrap().swap(0, 1),
                1 => request["questions"]["route"]["instructions"] = json!("text"),
                2 => {
                    request["questions"]["route"]["instructions"]["input_audio"] =
                        json!({"url":"http://127.0.0.1:1/no-fetch"})
                }
                3 => {
                    request["questions"]["route"]["instructions"]["input_audio"] =
                        json!({"data":null,"url":audio(3200,false)})
                }
                4 => {
                    request["questions"]["route"]["instructions"]["input_audio"] =
                        json!({"data":"AA=="})
                }
                5 => request["files"] = json!([image()]),
                _ => unreachable!(),
            }
            let (status, result) = post(router.clone(), request).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "case {mutation}: {result}");
            assert!(
                result["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(diagnostic),
                "case {mutation}: {result}"
            );
        }
        // Identical references share encoded allocations across state and questions.
        let image_bytes = std::fs::read(root().join("white.png")).unwrap().len();
        let wav_bytes = STANDARD.decode(audio(1600, false)).unwrap().len();
        let limited = self::router(image_bytes + wav_bytes);
        let mut request = body();
        request["questions"]["route"]["instructions"]["input_audio"]["data"] =
            json!(audio(1600, false));
        // Use the same representation as state so cache identity is exact.
        request["questions"]["route"]["instructions"]["input_audio"]["data"] =
            request["files"][1].clone();
        let (status, result) = post(limited.clone(), request.clone()).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        request["questions"]["route"]["instructions"]["input_audio"]["data"] =
            json!(audio(1600, true));
        let (status, result) = post(limited, request).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{result}");
        assert!(
            result["error"]["message"]
                .as_str()
                .unwrap()
                .contains("--max-decision-media-bytes"),
            "{result}"
        );
    }
}

mod ctc_transcription {
    use super::*;
    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_ctc")
    }
    fn wav(negate: bool) -> Vec<u8> {
        let samples = [-0.5, -0.5, 0.125, -0.5, 0.0, 0.5, 0.5, 0.125, 0.5]
            .map(|v| if negate { -v } else { v });
        onnx_genai_preprocess::audio::encode_wav_pcm16(&samples, 8000, 1).unwrap()
    }
    fn router(config: ServerConfig) -> axum::Router {
        app(AppState::load_with_config(&root(), Some("ctc".into()), config).unwrap())
    }
    async fn send(
        router: axum::Router,
        path: &str,
        bytes: &[u8],
        fields: &[(&str, &str)],
    ) -> (StatusCode, String) {
        let boundary = "nxrt-ctc-test";
        let mut body = Vec::new();
        for (field, value) in fields {
            body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"\r\n\r\n{value}\r\n").as_bytes());
        }
        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
        body.extend_from_slice(bytes);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header(
                        header::CONTENT_TYPE,
                        format!("multipart/form-data; boundary={boundary}"),
                    )
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8(body.to_vec()).unwrap())
    }
    async fn post(
        router: axum::Router,
        path: &str,
        bytes: &[u8],
        format: &str,
        extra: Option<(&str, &str)>,
    ) -> (StatusCode, String) {
        let mut fields = vec![("model", "ctc"), ("response_format", format)];
        if let Some(extra) = extra {
            fields.push(extra);
        }
        send(router, path, bytes, &fields).await
    }
    fn transcript_events(body: &str) -> Vec<Value> {
        let values = body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .collect::<Vec<_>>();
        assert_eq!(values.last(), Some(&"[DONE]"), "{body}");
        values[..values.len() - 1]
            .iter()
            .map(|value| serde_json::from_str(value).unwrap())
            .collect()
    }
    #[tokio::test]
    async fn authored_generative_transcription_conditions_native_inference_and_projects_sse() {
        let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_projected");
        let router = app(AppState::load_with_config(
            &model,
            Some("speech".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let bytes = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 256], 8000, 1).unwrap();
        for (extra, expected, tokens) in [
            (None, "world", 2),
            (Some(("language", "en")), "world", 2),
            (Some(("language", "zh")), "hello", 3),
            (Some(("prompt", "tok31")), "hello", 3),
        ] {
            let mut fields = vec![("model", "speech")];
            if let Some(extra) = extra {
                fields.push(extra);
            }
            let (status, body) =
                send(router.clone(), "/v1/audio/transcriptions", &bytes, &fields).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let expected_json: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(expected_json["text"], expected);
            assert_eq!(expected_json["usage"]["input_tokens"], tokens);
            assert_eq!(expected_json["usage"]["output_tokens"], 3);
            fields.push(("stream", "true"));
            let (status, body) =
                send(router.clone(), "/v1/audio/transcriptions", &bytes, &fields).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let events = transcript_events(&body);
            assert_eq!(events.last().unwrap(), &expected_json);
            let deltas = events
                .iter()
                .filter_map(|event| event["delta"].as_str())
                .collect::<String>();
            assert_eq!(deltas, expected);
            assert!(!body.contains("tok16") && !body.contains("tok17"), "{body}");
        }
        let (status, body) = send(
            router,
            "/v1/audio/transcriptions",
            &bytes,
            &[
                ("model", "speech"),
                ("language", "unknown"),
                ("stream", "true"),
            ],
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body.contains("language") && !body.contains("data:"),
            "{body}"
        );
    }
    #[tokio::test]
    async fn generative_transcription_requires_declared_prompting_and_respects_prompt_budgets() {
        let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_projected");
        let bytes = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 256], 8000, 1).unwrap();
        let scratch = tempfile::tempdir().unwrap();
        for name in [
            "inference_metadata.yaml",
            "tokenizer.json",
            "model.onnx.textproto",
        ] {
            std::fs::copy(source.join(name), scratch.path().join(name)).unwrap();
        }
        let absent = app(AppState::load_with_config(
            scratch.path(),
            Some("speech".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let (status, body) = send(
            absent,
            "/v1/audio/transcriptions",
            &bytes,
            &[("model", "speech")],
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
        assert!(body.contains("transcription_config.json"), "{body}");
        for config in [
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_transcription_input_tokens: std::num::NonZeroUsize::new(1).unwrap(),
                ..Default::default()
            },
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_transcription_prompt_bytes: std::num::NonZeroUsize::new(2).unwrap(),
                ..Default::default()
            },
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_transcription_template_operations: std::num::NonZeroU64::new(1).unwrap(),
                ..Default::default()
            },
        ] {
            let router =
                app(AppState::load_with_config(&source, Some("speech".into()), config).unwrap());
            let (status, body) = send(
                router,
                "/v1/audio/transcriptions",
                &bytes,
                &[("model", "speech"), ("stream", "true")],
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(!body.contains("data:"), "{body}");
        }
    }
    #[tokio::test]
    async fn audio_chat_uses_normal_chat_templates_and_declared_single_turn_conditioning() {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_projected");
        let scratch = tempfile::tempdir().unwrap();
        for name in [
            "inference_metadata.yaml",
            "tokenizer.json",
            "model.onnx.textproto",
        ] {
            std::fs::copy(source.join(name), scratch.path().join(name)).unwrap();
        }
        let mut config: Value =
            serde_json::from_slice(&std::fs::read(source.join("tokenizer_config.json")).unwrap())
                .unwrap();
        config["chat_template"] = json!("tok31 dog");
        std::fs::write(
            scratch.path().join("tokenizer_config.json"),
            config.to_string(),
        )
        .unwrap();
        let audio = STANDARD
            .encode(onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 256], 8000, 1).unwrap());
        for (directory, normal) in [(scratch.path(), true), (source.as_path(), false)] {
            let router = app(AppState::load_with_config(
                directory,
                Some("speech".into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    ..Default::default()
                },
            )
            .unwrap());
            let mut messages = vec![
                json!({"role":"user","content":[{"type":"text","text":"tok31"},{"type":"input_audio","input_audio":{"format":"wav","data":audio}}]}),
            ];
            if normal {
                messages.insert(
                    0,
                    json!({"role":"system","content":"keep this role history"}),
                );
            }
            let request =
                json!({"model":"speech","messages":messages,"max_tokens":3,"temperature":0.0});
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(request.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let result = json_body(response).await;
            assert_eq!(status, StatusCode::OK, "{result}");
            assert_eq!(result["choices"][0]["message"]["content"], "hello");
            let props = json_body(
                router
                    .oneshot(
                        Request::builder()
                            .uri("/props")
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap(),
            )
            .await;
            assert_eq!(
                props["nxrt_capabilities"]["generative_transcription"],
                !normal
            );
        }
    }
    #[tokio::test]
    async fn authored_feature_transcription_matches_encoded_native_workflow() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows");
        let encoded = app(AppState::load_with_config(
            &fixtures.join("transcription_tokens"),
            Some("speech".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let features = app(AppState::load_with_config(
            &fixtures.join("transcription_features"),
            Some("speech".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for (amplitude, expected_text) in [(0.0, "world"), (0.5, "hello")] {
            let values = (0..512)
                .map(|i| amplitude * (i as f32 * 0.23).sin())
                .collect::<Vec<_>>();
            let bytes = onnx_genai_preprocess::audio::encode_wav_f32(&values, 16000, 1).unwrap();
            let mut results = Vec::new();
            for router in [&encoded, &features] {
                let (status, body) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &bytes,
                    &[("model", "speech")],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{body}");
                let result: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(result["text"], expected_text);
                let (status, body) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &bytes,
                    &[("model", "speech"), ("stream", "true")],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{body}");
                assert_eq!(transcript_events(&body).last().unwrap(), &result);
                results.push(result);
            }
            assert_eq!(results[0], results[1]);
        }
    }
    #[tokio::test]
    async fn generative_waveform_transcription_executes_without_a_mel_output_contract() {
        let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_tokens");
        let package = tempfile::tempdir().unwrap();
        let mut metadata: Value =
            serde_json::from_slice(&std::fs::read(source.join("inference_metadata.yaml")).unwrap())
                .unwrap();
        metadata["preprocessing"]["audio"]["transforms"]
            .as_array_mut()
            .unwrap()
            .pop();
        metadata["preprocessing"]["audio"]["outputs"][0]["source"] = json!("padded");
        metadata["preprocessing"]["audio"]["outputs"][0]["content"] = json!("waveform");
        fn shape(value: &mut Value) {
            match value {
                Value::Object(map) => {
                    for (key, value) in map {
                        if key == "shape" && *value == json!([1, 7, 4]) {
                            *value = json!([1, 256]);
                        } else {
                            shape(value);
                        }
                    }
                }
                Value::Array(items) => {
                    for value in items {
                        shape(value);
                    }
                }
                _ => {}
            }
        }
        shape(&mut metadata);
        std::fs::write(
            package.path().join("inference_metadata.yaml"),
            serde_json::to_vec(&metadata).unwrap(),
        )
        .unwrap();
        std::fs::copy(
            source.join("tokenizer.json"),
            package.path().join("tokenizer.json"),
        )
        .unwrap();
        std::fs::copy(
            source.join("transcription_config.json"),
            package.path().join("transcription_config.json"),
        )
        .unwrap();
        let head = std::fs::read_to_string(source.join("model.onnx.textproto"))
            .unwrap()
            .replace(
                "dim { dim_value: 7 } dim { dim_value: 4 }",
                "dim { dim_value: 256 }",
            )
            .replace("float_data: -9", "float_data: 0.1");
        std::fs::write(package.path().join("model.onnx.textproto"), head).unwrap();
        let router = app(AppState::load_with_config(
            package.path(),
            Some("wave-speech".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for (sample, expected) in [(0.0, "world"), (0.5, "hello")] {
            let recording =
                onnx_genai_preprocess::audio::encode_wav_pcm16(&[sample; 256], 8000, 1).unwrap();
            let (status, body) = send(
                router.clone(),
                "/v1/audio/transcriptions",
                &recording,
                &[("model", "wave-speech")],
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let value: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(value["text"], expected);
        }
    }
    #[tokio::test]
    async fn codec_matrix_executes_native_transcription_and_streaming() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/audio/codec-matrix");
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(fixtures.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest["cases"].as_array().unwrap().len(), 17);
        for (name, directory) in [
            ("ctc", "transcription_ctc"),
            ("speech", "transcription_tokens"),
        ] {
            let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/onnx_genai_workflows")
                .join(directory);
            let router = app(AppState::load_with_config(
                &model,
                Some(name.into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    ..Default::default()
                },
            )
            .unwrap());
            let mut unsupported =
                onnx_genai_preprocess::audio::encode_wav_pcm16(&[0.5; 8], 8000, 1).unwrap();
            unsupported[20..22].copy_from_slice(&0xffff_u16.to_le_bytes());
            let (status, error) = send(
                router.clone(),
                "/v1/audio/transcriptions",
                &unsupported,
                &[("model", name)],
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(error.contains("codec"), "{error}");
            for opus in ["celt-1.ogg", "hybrid-2.ogg", "celt-1.webm", "hybrid-2.webm"] {
                let bytes = std::fs::read(fixtures.join(format!("../opus/{opus}"))).unwrap();
                let (status, body) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &bytes,
                    &[("model", name)],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{name}/{opus}: {body}");
                let body: Value = serde_json::from_str(&body).unwrap();
                assert!(body["text"].is_string(), "{name}/{opus}: {body}");
                let fixture_name = opus.rsplit_once('.').unwrap().0;
                let channels = if fixture_name.ends_with("-1") { 1 } else { 2 };
                let reference =
                    std::fs::read(fixtures.join(format!("../opus/{fixture_name}.reference.f32")))
                        .unwrap()
                        .chunks_exact(4)
                        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                        .collect::<Vec<_>>();
                let mono = reference
                    .chunks_exact(channels)
                    .map(|frame| {
                        (frame.iter().map(|sample| f64::from(*sample)).sum::<f64>()
                            / channels as f64) as f32
                    })
                    .collect::<Vec<_>>();
                let wav = onnx_genai_preprocess::audio::encode_wav_f32(&mono, 48000, 1).unwrap();
                let (status, expected) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &wav,
                    &[("model", name)],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "reference/{opus}: {expected}");
                let expected: Value = serde_json::from_str(&expected).unwrap();
                assert_eq!(
                    body, expected,
                    "{name}/{opus}: independent PCM transcription"
                );
                let (status, events) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &bytes,
                    &[("model", name), ("stream", "true")],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{name}/{opus}: {events}");
                assert_eq!(
                    transcript_events(&events).last().unwrap(),
                    &expected,
                    "{name}/{opus}: streamed independent PCM transcription"
                );
            }
            for case in manifest["cases"].as_array().unwrap() {
                let file = case["file"].as_str().unwrap();
                let bytes = std::fs::read(fixtures.join(file)).unwrap();
                let decoded = onnx_genai_preprocess::audio::decode_audio(
                    &bytes,
                    onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
                )
                .unwrap();
                if name == "speech" {
                    use base64::{Engine as _, engine::general_purpose::STANDARD};
                    let request = json!({"model":name,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":STANDARD.encode(&bytes),"format":file}}]}],"max_tokens":2,"temperature":0.0});
                    let response = router
                        .clone()
                        .oneshot(
                            Request::builder()
                                .method("POST")
                                .uri("/v1/chat/completions")
                                .header(header::CONTENT_TYPE, "application/json")
                                .body(Body::from(request.to_string()))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    let status = response.status();
                    let result = json_body(response).await;
                    assert_eq!(status, StatusCode::OK, "chat/{file}: {result}");
                    assert!(
                        result["choices"][0]["message"]["content"].is_string(),
                        "{result}"
                    );
                }
                let reference = onnx_genai_preprocess::audio::encode_wav_f32(
                    &decoded.samples,
                    decoded.sample_rate,
                    1,
                )
                .unwrap();
                let (status, body) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &reference,
                    &[("model", name)],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{name}/{file}: {body}");
                let expected: Value = serde_json::from_str(&body).unwrap();
                let (status, body) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &bytes,
                    &[("model", name)],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{name}/{file}: {body}");
                assert_eq!(
                    serde_json::from_str::<Value>(&body).unwrap(),
                    expected,
                    "{name}/{file}"
                );
                let (status, body) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &bytes,
                    &[("model", name), ("stream", "true")],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{name}/{file}: {body}");
                assert_eq!(
                    transcript_events(&body).last().unwrap(),
                    &expected,
                    "{name}/{file}"
                );
            }
        }
    }
    #[tokio::test]
    async fn mp3_transcription_executes_both_native_speech_paths_and_recovers_after_bad_audio() {
        let mp3 = include_bytes!("../../../tests/fixtures/audio/stereo-tone.mp3");
        let decoded = onnx_genai_preprocess::audio::decode_audio(
            mp3,
            onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
        )
        .unwrap();
        let equivalent = onnx_genai_preprocess::audio::encode_wav_pcm16(
            &decoded.samples,
            decoded.sample_rate,
            1,
        )
        .unwrap();
        for (name, directory) in [
            ("ctc", "transcription_ctc"),
            ("speech", "transcription_tokens"),
        ] {
            let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/onnx_genai_workflows")
                .join(directory);
            let router = app(AppState::load_with_config(
                &model,
                Some(name.into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    ..Default::default()
                },
            )
            .unwrap());
            let (status, error) = send(
                router.clone(),
                "/audio/transcriptions",
                b"ID3bad",
                &[("model", name)],
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(error.contains("audio"), "{error}");
            let (status, wav) = send(
                router.clone(),
                "/audio/transcriptions",
                &equivalent,
                &[("model", name)],
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{wav}");
            let expected: Value = serde_json::from_str(&wav).unwrap();
            assert!(!expected["text"].as_str().unwrap().is_empty(), "{expected}");
            for path in ["/audio/transcriptions", "/v1/audio/transcriptions"] {
                // Deliberately retains the helper's .wav filename: bytes own format detection.
                let (status, body) = send(router.clone(), path, mp3, &[("model", name)]).await;
                assert_eq!(status, StatusCode::OK, "{body}");
                let actual: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(actual, expected);
            }
            let (status, body) = send(
                router.clone(),
                "/v1/audio/transcriptions",
                mp3,
                &[("model", name), ("stream", "true")],
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert_eq!(transcript_events(&body).last().unwrap(), &expected);
            if name == "speech" {
                use base64::{Engine as _, engine::general_purpose::STANDARD};
                let body = json!({"model":name,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":STANDARD.encode(mp3),"format":"mp3"}}]}],"max_tokens":2,"temperature":0.0});
                let response = router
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
                let status = response.status();
                let result = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{result}");
                assert_eq!(result["choices"][0]["message"]["content"], "hello");
            }
        }
    }
    #[tokio::test]
    async fn ctc_http_transcription_is_native_audio_dependent_and_supports_both_aliases() {
        let router = router(Default::default());
        for path in ["/v1/audio/transcriptions", "/audio/transcriptions"] {
            for (negate, expected) in [(false, "bb aa"), (true, "aa bb")] {
                let (status, body) = post(router.clone(), path, &wav(negate), "json", None).await;
                assert_eq!(status, StatusCode::OK, "{body}");
                let value: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(value["type"], "transcript.text.done");
                assert_eq!(value["text"], expected);
                assert_eq!(
                    value["usage"],
                    json!({"type":"tokens","input_tokens":9,"output_tokens":5,"total_tokens":14,"input_tokens_details":{"cached_tokens":0,"audio_frames":9}})
                );
                let (status, text) = post(router.clone(), path, &wav(negate), "text", None).await;
                assert_eq!(status, StatusCode::OK, "{text}");
                assert_eq!(text, expected);
            }
        }
        let response = router
            .oneshot(
                Request::builder()
                    .uri("/props")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let props = json_body(response).await;
        assert_eq!(props["nxrt_capabilities"]["frame_transcription"], true);
    }
    #[tokio::test]
    async fn ctc_http_rejects_bad_audio_conditioning_and_resource_limits_without_poisoning_model() {
        let router = router(Default::default());
        for (bytes, format, extra, diagnostic) in [
            (vec![0, 1, 2], "json", None, "audio"),
            (wav(false), "verbose_json", None, "response_format"),
            (wav(false), "json", Some(("language", "en")), "conditioning"),
            (
                wav(false),
                "json",
                Some(("prompt", "names")),
                "conditioning",
            ),
        ] {
            let (status, body) = post(
                router.clone(),
                "/v1/audio/transcriptions",
                &bytes,
                format,
                extra,
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(body.contains(diagnostic), "{body}");
        }
        let (status, body) = post(
            router,
            "/v1/audio/transcriptions",
            &wav(false),
            "json",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        for config in [
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_transcription_frames: std::num::NonZeroUsize::new(8).unwrap(),
                ..Default::default()
            },
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_transcription_text_bytes: std::num::NonZeroUsize::new(1).unwrap(),
                ..Default::default()
            },
        ] {
            let (status, body) = post(
                self::router(config),
                "/v1/audio/transcriptions",
                &wav(false),
                "json",
                None,
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(body.contains("shorten the audio"), "{body}");
        }
    }
    #[tokio::test]
    async fn ctc_transcription_streams_typed_events_and_honors_per_request_output_limits() {
        let router = router(Default::default());
        for path in ["/v1/audio/transcriptions", "/audio/transcriptions"] {
            for budget in [1, 8] {
                let maximum = budget.to_string();
                let (status, body) = send(
                    router.clone(),
                    path,
                    &wav(false),
                    &[
                        ("model", "ctc"),
                        ("stream", "true"),
                        ("max_tokens", &maximum),
                    ],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{body}");
                let events = transcript_events(&body);
                assert!(events.len() > 1, "{body}");
                let final_event = events.last().unwrap();
                assert_eq!(final_event["type"], "transcript.text.done");
                let text = events[..events.len() - 1]
                    .iter()
                    .map(|event| {
                        assert_eq!(event["type"], "transcript.text.delta");
                        event["delta"].as_str().unwrap()
                    })
                    .collect::<String>();
                assert_eq!(final_event["text"], text);
                assert_eq!(text, if budget == 1 { "b" } else { "bb aa" });
                assert_eq!(final_event["usage"]["input_tokens"], 9);
                let count = final_event["usage"]["output_tokens"].as_u64().unwrap();
                assert!(count > 0 && count <= budget);
            }
        }
        let (status, body) = post(
            self::router(ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_output_tokens: 1,
                ..Default::default()
            }),
            "/v1/audio/transcriptions",
            &wav(false),
            "json",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let value: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["text"], "b");
        assert_eq!(value["usage"]["output_tokens"], 1);
        for (field, value) in [
            ("max_tokens", "0"),
            ("max_tokens", "oops"),
            ("max_tokens", "99999"),
            ("stream", "oops"),
        ] {
            let (status, body) = post(
                router.clone(),
                "/v1/audio/transcriptions",
                &wav(false),
                "json",
                Some((field, value)),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(body.contains(field), "{body}");
        }
        let (status, body) = post(
            router,
            "/v1/audio/transcriptions",
            &wav(false),
            "text",
            Some(("stream", "true")),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    }
    #[tokio::test]
    async fn generative_transcription_uses_typed_buffered_and_live_stream_responses() {
        let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_tokens");
        let router = app(AppState::load_with_config(
            &model,
            Some("speech".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let (status, buffered) = send(
            router.clone(),
            "/v1/audio/transcriptions",
            &wav(false),
            &[("model", "speech"), ("max_tokens", "2")],
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{buffered}");
        let buffered: Value = serde_json::from_str(&buffered).unwrap();
        assert_eq!(buffered["type"], "transcript.text.done");
        assert!(buffered["usage"]["input_tokens"].as_u64().unwrap() > 0);
        assert!(buffered["usage"]["output_tokens"].as_u64().unwrap() <= 2);
        assert_eq!(buffered["text"], "hello");
        let silence = onnx_genai_preprocess::audio::encode_wav_pcm16(&[0.0; 9], 8000, 1).unwrap();
        let (status, silent) = send(
            router.clone(),
            "/v1/audio/transcriptions",
            &silence,
            &[("model", "speech"), ("max_tokens", "2")],
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{silent}");
        let silent: Value = serde_json::from_str(&silent).unwrap();
        assert_eq!(silent["text"], "world");
        let (status, rejected) = send(
            router.clone(),
            "/v1/audio/transcriptions",
            &wav(false),
            &[("model", "speech"), ("prompt", "names")],
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{rejected}");
        assert!(rejected.contains("prompt conditioning"), "{rejected}");
        let (status, stream) = send(
            router,
            "/audio/transcriptions",
            &wav(false),
            &[("model", "speech"), ("max_tokens", "2"), ("stream", "true")],
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{stream}");
        let events = transcript_events(&stream);
        let final_event = events.last().unwrap();
        assert_eq!(final_event["type"], "transcript.text.done");
        assert_eq!(final_event["text"], buffered["text"]);
        let text = events[..events.len() - 1]
            .iter()
            .map(|event| {
                assert_eq!(event["type"], "transcript.text.delta");
                event["delta"].as_str().unwrap()
            })
            .collect::<String>();
        assert_eq!(final_event["text"], text);
    }
}

/// Uses the existing worker gate only to establish actual admission order.
/// Both HTTP requests and all provider work execute the production route.
#[cfg(feature = "metrics")]
mod metrics_batch_contract {
    use super::*;
    #[tokio::test]
    async fn actual_reference_co_batch_reports_real_forwards_and_active_slots() {
        let root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm-batched");
        let config = ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
                ..Default::default()
            },
            max_batch: Some(2),
            ..Default::default()
        };
        let metrics = Arc::clone(&config.execution_metrics);
        let state =
            AppState::load_with_config(&root, Some("metrics-fixture".into()), config).unwrap();
        let driver = state
            .registry
            .lookup_loaded("")
            .unwrap()
            .unwrap()
            .engine
            .clone();
        assert!(
            driver.batching().supported,
            "the real model must have a batchable ABI"
        );
        assert_eq!(driver.batching().effective_max_batch, 2);
        let router = app(state);
        let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release, release_rx) = std::sync::mpsc::sync_channel(1);
        let sender = driver.workers.primary_sender().unwrap();
        sender
            .send(DriverCommand::Block {
                entered,
                release: release_rx,
            })
            .await
            .unwrap();
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let empty_queue_capacity = sender.capacity();
        assert!(empty_queue_capacity >= 2);
        let body = json!({"model":"metrics-fixture","prompt":[4],"max_tokens":4,"temperature":0,"ignore_eos":true});
        let submit = |router: axum::Router, body: Value| {
            tokio::spawn(async move {
                let response = router
                    .oneshot(
                        Request::post("/v1/completions")
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                assert_eq!(
                    status,
                    StatusCode::OK,
                    "HTTP {status}: {}",
                    String::from_utf8_lossy(&bytes)
                );
                serde_json::from_slice::<Value>(&bytes).unwrap()
            })
        };
        let a = submit(router.clone(), body.clone());
        let b = submit(router.clone(), body);
        timeout(Duration::from_secs(5), async {
            while metrics.snapshot().deferred != 2 || sender.capacity() + 2 != empty_queue_capacity
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("both real HTTP requests must reach the blocked worker before release");
        // Queue inspection is over. Retaining this cloned sender while the
        // final HTTP request consumes the router would prevent channel EOF
        // when registry teardown joins the worker. On an earlier panic, Rust
        // also drops this sender and the release sender before the router
        // (both were declared afterward), so the gate cannot trap shutdown.
        drop(sender);
        let queued = metrics.snapshot();
        assert_eq!(
            queued.processing, 0,
            "queued requests are not active scheduler rows"
        );
        assert_eq!(queued.ordinary_forwards, 0);
        assert_eq!(queued.busy_slots, 0);
        // The worker now has both commands available before beginning its
        // admission pass; no model speed, sleep, or output length races it.
        release.send(()).unwrap();
        let (a, b) = tokio::join!(a, b);
        let (a, b) = (a.unwrap(), b.unwrap());
        assert_eq!(a["usage"]["completion_tokens"], 4);
        assert_eq!(b["usage"]["completion_tokens"], 4);
        timeout(Duration::from_secs(5), async {
            while metrics.snapshot().processing != 0 || metrics.snapshot().deferred != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let observed = metrics.snapshot();
        assert_eq!(observed.predicted_tokens, 8);
        assert_eq!(observed.prompt_tokens, 2);
        // Two one-token prompts followed by four predictions require four
        // shared physical forwards. Serial execution would require eight.
        // Distinguish actual co-computation from merely two admitted owners.
        assert_eq!(
            observed.ordinary_forwards, 4,
            "actual physical batch forward count"
        );
        assert_eq!(
            observed.busy_slots, 8,
            "two real active rows per physical forward"
        );
        assert_eq!(observed.incomplete_observations, 0);
        assert_eq!(observed.unclassified_forwards, 0);
        let response = router
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let text = String::from_utf8(
            to_bytes(response.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        let values: BTreeMap<_, _> = text
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
            .map(|line| {
                let (k, v) = line.rsplit_once(' ').unwrap();
                (k, v.parse::<f64>().unwrap())
            })
            .collect();
        assert_eq!(values["onnx_genai_llama_metrics_complete"], 1.0);
        assert_eq!(values["llamacpp:n_decode_total"], 4.0);
        assert_eq!(values["llamacpp:n_busy_slots_per_decode"], 2.0);
        assert_eq!(values["llamacpp:tokens_predicted_total"], 8.0);
    }
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn automatic_parallel_policy_preserves_audio_and_admits_four_native_cpu_owners() {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    // This is the actual public default, rather than a serial test helper.
    let speech = AppState::load(
        &fixtures.join("onnx_genai_workflows/speech_wav"),
        Some("speech-auto".into()),
    )
    .unwrap();
    let handle = speech
        .registry
        .lookup_loaded("speech-auto")
        .unwrap()
        .unwrap();
    assert_eq!(
        handle.engine.parallel_policy.requested,
        ParallelWorkerCount::Auto
    );
    assert_eq!(handle.engine.parallel_policy.resolved, 1);
    assert!(handle.engine.parallel_policy.reason.contains("capability"));
    let response=app(speech.clone()).oneshot(Request::post("/v1/audio/speech").header(header::CONTENT_TYPE,"application/json").body(Body::from(json!({"model":"speech-auto","input":"hello world","instructions":"the quick brown fox","response_format":"wav","stream":false}).to_string())).unwrap()).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/wav");
    let wav = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    assert!(wav.len() > 44);
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    let rejected = AppState::load_with_config(
        &fixtures.join("onnx_genai_workflows/speech_wav"),
        Some("speech-fixed".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            ..Default::default()
        },
    );
    let error = match rejected {
        Ok(_) => panic!("explicit Fixed2 must refuse an unproven composite owner plan"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("--parallel 1") && error.contains("capability"),
        "{error}"
    );
    let native = AppState::load_with_config(
        &fixtures.join("tiny-native-scalar-gqa"),
        Some("native-auto".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::Auto,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let handle = native
        .registry
        .lookup_loaded("native-auto")
        .unwrap()
        .unwrap();
    assert_eq!(handle.engine.parallel_policy.resolved, 4);
    assert_eq!(handle.engine.native_slots.len(), 4);
    assert!(handle.engine.native_slots.iter().all(Option::is_some));
    let response=app(native.clone()).oneshot(Request::post("/completion").header(header::CONTENT_TYPE,"application/json").body(Body::from(json!({"prompt":[0],"n_predict":1,"temperature":0,"ignore_eos":true,"id_slot":3,"return_tokens":true}).to_string())).unwrap()).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let value = json_body(response).await;
    assert_eq!(value["id_slot"], 3);
    assert_eq!(value["tokens_predicted"], 1);
    assert_eq!(value["tokens"].as_array().unwrap().len(), 1);
    let props = app(native)
        .oneshot(Request::get("/props").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let props = json_body(props).await;
    assert_eq!(
        props["nxrt_capabilities"]["parallel_policy"]["requested"],
        "auto"
    );
    assert_eq!(props["nxrt_capabilities"]["parallel_policy"]["resolved"], 4);
    handle.engine.shutdown();
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_parallel_session_slot_conflict_and_failed_selection_roll_back_only_the_owner() {
    #[allow(dead_code)]
    mod decoder {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_ngram_decoder.rs"
        ));
    }
    let root = tempfile::tempdir().unwrap();
    decoder::build_cycle(
        root.path(),
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        ["tok22", "tok23", "tok24"],
    )
    .unwrap();
    // This test's temporary package explicitly declares a lossless decoder;
    // the shared cycle fixture alone deliberately makes no raw-grammar claim.
    let tokenizer_path = root.path().join("tokenizer.json");
    let mut tokenizer: Value =
        serde_json::from_slice(&std::fs::read(&tokenizer_path).unwrap()).unwrap();
    tokenizer["decoder"] = json!({"type":"ByteFallback"});
    std::fs::write(tokenizer_path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let state = AppState::load_with_config(
        root.path(),
        Some("cycle".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let router = app(state.clone());
    let handle = state.registry.lookup_loaded("cycle").unwrap().unwrap();
    async fn turn(
        router: axum::Router,
        session: &str,
        slot: usize,
        extra: Value,
    ) -> (StatusCode, Value) {
        let mut body = json!({"model":"cycle","prompt":[22,23,24,22,23,24],"max_tokens":2,"temperature":0,"ignore_eos":true,"id_slot":slot});
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        let response = router
            .oneshot(
                Request::post("/v1/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("x-session-id", session)
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        (status, json_body(response).await)
    }
    for (session, slot) in [("owner-zero", 0), ("owner-one", 1)] {
        let (status, value) = turn(router.clone(), session, slot, json!({})).await;
        assert_eq!(status, StatusCode::OK, "{value}");
    }
    let zero = binding_of(&state, "owner-zero");
    let one = binding_of(&state, "owner-one");
    assert_eq!(zero.placement().worker.index(), 0);
    assert_eq!(one.placement().worker.index(), 1);
    let count0 = handle
        .engine
        .session_token_count(zero.placement())
        .await
        .unwrap();
    let count1 = handle
        .engine
        .session_token_count(one.placement())
        .await
        .unwrap();
    let past0 = handle
        .engine
        .slot_status(zero.placement().worker)
        .unwrap()
        .n_past;
    let past1 = handle
        .engine
        .slot_status(one.placement().worker)
        .unwrap()
        .n_past;
    let (status, error) = turn(router.clone(), "owner-zero", 1, json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("conflicts with session owner slot"),
        "{error}"
    );
    assert_eq!(
        handle
            .engine
            .session_token_count(zero.placement())
            .await
            .unwrap(),
        count0
    );
    assert_eq!(
        handle
            .engine
            .session_token_count(one.placement())
            .await
            .unwrap(),
        count1
    );
    // The valid grammar compiles, then the actual provider prefills before the
    // sampler discovers every grammar-permitted token is banned. Token 23
    // stays globally available, outside this grammar, so validation cannot
    // reject this as an all-vocabulary ban before actual execution. This exercises the
    // real Native turn transaction rather than an HTTP schema rejection.
    let bans = (0..handle.tokenizer.inner().get_vocab_size(true))
        .filter(|id| *id != 23)
        .map(|id| (id.to_string(), Value::Bool(false)))
        .collect::<serde_json::Map<_, _>>();
    let (status, error) = turn(
        router.clone(),
        "owner-zero",
        0,
        json!({"grammar":"root ::= \"tok22\"","logit_bias":bans,"ignore_eos":false}),
    )
    .await;
    assert!(
        !status.is_success(),
        "the real all-banned sampler must fail: {error}"
    );
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("finite selectable token")),
        "{error}"
    );
    assert_eq!(
        handle
            .engine
            .session_token_count(zero.placement())
            .await
            .unwrap(),
        count0
    );
    assert_eq!(
        handle
            .engine
            .slot_status(zero.placement().worker)
            .unwrap()
            .n_past,
        past0,
        "failed owner must restore physical KV as well as history"
    );
    assert_eq!(
        handle
            .engine
            .session_token_count(one.placement())
            .await
            .unwrap(),
        count1
    );
    assert_eq!(
        handle
            .engine
            .slot_status(one.placement().worker)
            .unwrap()
            .n_past,
        past1,
        "the other owner must remain untouched"
    );
    let lease = state
        .sessions
        .acquire(zero.clone(), "owner-zero")
        .expect("error and conflict paths must release the session lease");
    drop(lease);
    let (status, zero_result) = turn(router.clone(), "owner-zero", 0, json!({})).await;
    assert_eq!(status, StatusCode::OK, "{zero_result}");
    let (status, one_result) = turn(router, "owner-one", 1, json!({})).await;
    assert_eq!(status, StatusCode::OK, "{one_result}");
    assert_eq!(
        zero_result["choices"][0]["text"],
        one_result["choices"][0]["text"]
    );
    handle.engine.shutdown();
    assert!(
        handle
            .engine
            .worker_statuses()
            .iter()
            .all(|worker| worker.worker.health == crate::worker::WorkerHealth::Stopped),
        "shutdown must stop both actual owners"
    );
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_parallel_slot_actions_mutate_only_the_selected_owner_and_report_its_id() {
    let directory = tempfile::tempdir().unwrap();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-scalar-gqa");
    let state = AppState::load_with_config(
        &path,
        Some("native-slots".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            slot_save_path: Some(directory.path().into()),
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let handle = state
        .registry
        .lookup_loaded("native-slots")
        .unwrap()
        .unwrap();
    let router = app(state);
    async fn post(router: axum::Router, path: &str, body: Value) -> Value {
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
        let value = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{path}: {value}");
        value
    }
    for slot in 0..2 {
        let value = post(
            router.clone(),
            "/completion",
            json!({"prompt":[slot],"n_predict":1,"temperature":0,"ignore_eos":true,"id_slot":slot}),
        )
        .await;
        assert_eq!(value["id_slot"], slot);
    }
    let before0 = handle
        .engine
        .slot_status(crate::worker::WorkerId::new(0))
        .unwrap()
        .n_past;
    let before1 = handle
        .engine
        .slot_status(crate::worker::WorkerId::new(1))
        .unwrap()
        .n_past;
    assert!(before0 > 0 && before1 > 0);
    let saved = post(
        router.clone(),
        "/slots/1?action=save",
        json!({"filename":"owner-one.bin"}),
    )
    .await;
    assert_eq!(saved["id_slot"], 1);
    assert_eq!(
        before1, 1,
        "one prompt token is materialized while the sampled continuation remains pending"
    );
    assert_eq!(
        saved["n_saved"], 1,
        "pinned upstream slot save reports materialized prompt tokens, excluding the pending sample"
    );
    assert_eq!(
        handle
            .engine
            .slot_status(crate::worker::WorkerId::new(1))
            .unwrap()
            .n_past,
        1,
        "save preserves the physical cursor and pending sampled token separately"
    );
    let erased = post(router.clone(), "/slots/1?action=erase", json!({})).await;
    assert_eq!(erased["id_slot"], 1);
    assert_eq!(
        erased["n_erased"], 1,
        "erase reports the actual materialized prefix, not the logical saved history"
    );
    assert_eq!(
        handle
            .engine
            .slot_status(crate::worker::WorkerId::new(1))
            .unwrap()
            .n_past,
        0
    );
    assert_eq!(
        handle
            .engine
            .slot_status(crate::worker::WorkerId::new(0))
            .unwrap()
            .n_past,
        before0
    );
    let restored = post(
        router,
        "/slots/1?action=restore",
        json!({"filename":"owner-one.bin"}),
    )
    .await;
    assert_eq!(restored["id_slot"], 1);
    assert_eq!(restored["n_restored"], saved["n_saved"]);
    assert_eq!(
        erased["n_erased"], saved["n_saved"],
        "pinned upstream save/restore/erase use one prompt-token tracker"
    );
    assert_eq!(
        handle
            .engine
            .slot_status(crate::worker::WorkerId::new(1))
            .unwrap()
            .n_past,
        1,
        "restore preserves the saved physical cursor rather than executing the pending token"
    );
    assert_eq!(
        handle
            .engine
            .slot_status(crate::worker::WorkerId::new(0))
            .unwrap()
            .n_past,
        before0
    );
    handle.engine.shutdown();
    assert!(
        handle
            .engine
            .worker_statuses()
            .iter()
            .all(|worker| worker.worker.health == crate::worker::WorkerHealth::Stopped)
    );
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_same_name_reload_local_id_collisions_cannot_resolve_close_or_evict_new_sessions() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-scalar-gqa");
    let state = AppState::load_with_config(
        &path,
        Some("epochs".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            max_sessions: 4,
            enable_admin_endpoints: true,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let router = app(state.clone());
    async fn turn(router: axum::Router, client: &str, slot: usize) -> (StatusCode, Value) {
        let response=router.oneshot(Request::post("/v1/completions").header(header::CONTENT_TYPE,"application/json").header("x-session-id",client).body(Body::from(json!({"model":"epochs","prompt":[0],"max_tokens":1,"temperature":0,"ignore_eos":true,"id_slot":slot}).to_string())).unwrap()).await.unwrap();
        let status = response.status();
        (status, json_body(response).await)
    }
    for (client, slot) in [("old-zero", 0), ("old-one", 1)] {
        let (status, value) = turn(router.clone(), client, slot).await;
        assert_eq!(status, StatusCode::OK, "{value}");
    }
    let old = state.registry.lookup_loaded("epochs").unwrap().unwrap();
    let old_zero = binding_of(&state, "old-zero");
    let old_one = binding_of(&state, "old-one");
    let unloaded = router
        .clone()
        .oneshot(
            Request::delete("/v1/admin/models/epochs")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unloaded.status(), StatusCode::NO_CONTENT);
    assert!(
        old.engine
            .worker_statuses()
            .iter()
            .all(|status| status.worker.health == crate::worker::WorkerHealth::Healthy),
        "unload preserves an already held in-flight model handle"
    );
    for (client, slot) in [("new-beta", 1), ("new-gamma", 0)] {
        let (status, value) = turn(router.clone(), client, slot).await;
        assert_eq!(status, StatusCode::OK, "{value}");
    }
    let current = state.registry.lookup_loaded("epochs").unwrap().unwrap();
    let beta = binding_of(&state, "new-beta");
    let gamma = binding_of(&state, "new-gamma");
    for (before, after) in [(&old_zero, &gamma), (&old_one, &beta)] {
        assert_eq!(before.placement().worker, after.placement().worker);
        assert_eq!(
            before.placement().engine_session_id,
            after.placement().engine_session_id,
            "this regression must reproduce actual local-id reuse"
        );
        assert_ne!(before.placement().instance(), after.placement().instance());
        assert_ne!(
            before, after,
            "lease/binding authority must include the model incarnation"
        );
    }
    let beta_tokens = current
        .engine
        .session_token_count(beta.placement())
        .await
        .unwrap();
    let gamma_tokens = current
        .engine
        .session_token_count(gamma.placement())
        .await
        .unwrap();
    let (status, error) = turn(router.clone(), "old-zero", 0).await;
    assert_eq!(status, StatusCode::CONFLICT, "{error}");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("retired model instance"),
        "{error}"
    );
    assert!(
        current
            .engine
            .session_token_count(old_zero.placement())
            .await
            .is_err(),
        "raw placement reads must also reject retired provenance"
    );
    let foreign = state
        .sessions
        .acquire(old_zero.clone(), "old-zero")
        .unwrap();
    let request =
        onnx_genai_engine::GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![
            0,
        ]));
    assert!(
        current
            .engine
            .generate_on(
                Some(foreign),
                request.clone(),
                onnx_genai_engine::ToolCallPolicy::Disabled,
                None,
                crate::driver::GenerationDelivery::Buffered,
                None,
            )
            .await
            .is_err(),
        "deep dispatch cannot trust a model-name-only guard"
    );
    let retained = state
        .sessions
        .acquire(old_zero.clone(), "old-zero")
        .unwrap();
    let mut request = request;
    request.options.max_new_tokens = 1;
    request.options.stop_on_eos = false;
    let generation = old
        .engine
        .generate_on(
            Some(retained),
            request,
            onnx_genai_engine::ToolCallPolicy::Disabled,
            None,
            crate::driver::GenerationDelivery::Buffered,
            None,
        )
        .await
        .unwrap();
    assert_eq!(
        collect_generation_result(generation.events)
            .await
            .unwrap()
            .token_ids
            .len(),
        1,
        "the retained old handle must still execute its own authorized session"
    );
    let old_busy = state.sessions.acquire(old_one.clone(), "old-one").unwrap();
    let (status, value) = turn(router.clone(), "new-beta", 1).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "different incarnations' identical local ids must not share leases: {value}"
    );
    let beta_after_replay = current
        .engine
        .session_token_count(beta.placement())
        .await
        .unwrap();
    assert_eq!(
        beta_after_replay, beta_tokens,
        "replaying the same full prompt replaces the continuation rather than appending another prompt/token pair"
    );
    drop(old_busy);
    let gamma_busy = state.sessions.acquire(gamma.clone(), "new-gamma").unwrap();
    let deleted = router
        .clone()
        .oneshot(
            Request::delete("/v1/sessions/old-zero")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        current
            .engine
            .session_token_count(gamma.placement())
            .await
            .unwrap(),
        gamma_tokens,
        "closing a retired same-numbered session cannot close the current engine's session"
    );
    drop(gamma_busy);
    let beta_busy = state.sessions.acquire(beta.clone(), "new-beta").unwrap();
    for client in ["new-delta", "new-epsilon"] {
        for current_client in ["new-beta", "new-gamma"] {
            state.sessions.get(current_client).unwrap();
        }
        let (status, value) = turn(router.clone(), client, 0).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "retired LRU cleanup must not close a current same-numbered session: {value}"
        );
    }
    assert!(
        state.sessions.get("old-one").unwrap().is_none(),
        "the actual retired row must have been selected for eviction"
    );
    assert_eq!(
        current
            .engine
            .session_token_count(beta.placement())
            .await
            .unwrap(),
        beta_after_replay,
        "retired-row LRU cleanup must preserve the current session's actual replayed state"
    );
    drop(beta_busy);
    let (status, value) = turn(router, "new-beta", 1).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "the current session must remain executable after retired delete/eviction: {value}"
    );
    old.engine.shutdown();
    current.engine.shutdown();
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_shutdown_withdraws_the_entire_pool_before_draining_and_joining_real_turns() {
    #[allow(dead_code)]
    mod decoder {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_ngram_decoder.rs"
        ));
    }
    let package = tempfile::tempdir().unwrap();
    decoder::build_cycle(
        package.path(),
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        ["tok22", "tok23", "tok24"],
    )
    .unwrap();
    #[derive(Default)]
    struct Gate {
        seen: std::collections::HashSet<std::thread::ThreadId>,
        release: bool,
        expired: bool,
    }
    let gate = Arc::new((
        std::sync::Mutex::new(Gate::default()),
        std::sync::Condvar::new(),
    ));
    let callback = gate.clone();
    let mut engine_config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    engine_config.set_native_stream_test_gate(Some(
        onnx_genai_engine::test_support::NativeStreamTestGate::new(move |count, _| {
            assert!(count > 0);
            let (lock, wake) = &*callback;
            let mut state = lock.lock().unwrap();
            if !state.seen.insert(std::thread::current().id()) {
                return;
            }
            wake.notify_all();
            let (mut state, timed) = wake
                .wait_timeout_while(state, Duration::from_secs(20), |state| !state.release)
                .unwrap();
            state.expired |= timed.timed_out() && !state.release;
        }),
    ));
    let state = AppState::load_with_config(
        package.path(),
        Some("drain".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            enable_admin_endpoints: true,
            engine_config,
            ..Default::default()
        },
    )
    .unwrap();
    let router = app(state.clone());
    let handle = state.registry.lookup_loaded("drain").unwrap().unwrap();
    let accounting = handle.engine.memory_accounting.as_ref().unwrap().clone();
    struct Release(Arc<(std::sync::Mutex<Gate>, std::sync::Condvar)>);
    impl Drop for Release {
        fn drop(&mut self) {
            let mut state = self.0.0.lock().unwrap();
            state.release = true;
            self.0.1.notify_all();
        }
    }
    let _release = Release(gate.clone());
    let request = |slot| {
        Request::post("/completion").header(header::CONTENT_TYPE,"application/json").body(Body::from(json!({"prompt":[22,23,24],"n_predict":4,"temperature":0,"return_tokens":true,"stream":true,"id_slot":slot}).to_string())).unwrap()
    };
    let zero = router.clone().oneshot(request(0)).await.unwrap();
    let one = router.clone().oneshot(request(1)).await.unwrap();
    assert_eq!(zero.status(), StatusCode::OK);
    assert_eq!(one.status(), StatusCode::OK);
    let waiting = gate.clone();
    tokio::task::spawn_blocking(move || {
        let (lock, wake) = &*waiting;
        let state = lock.lock().unwrap();
        let (state, timed) = wake
            .wait_timeout_while(state, Duration::from_secs(10), |state| {
                state.seen.len() != 2
            })
            .unwrap();
        assert!(
            !timed.timed_out() && state.seen.len() == 2,
            "two actual Native turns must execute before shutdown"
        );
    })
    .await
    .unwrap();
    let stopping = handle.engine.clone();
    let join = tokio::task::spawn_blocking(move || stopping.shutdown());
    let stopped_admission = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if handle
                .engine
                .worker_statuses()
                .iter()
                .all(|status| status.worker.health == crate::worker::WorkerHealth::Stopping)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    if stopped_admission.is_err() {
        let mut state = gate.0.lock().unwrap();
        state.release = true;
        gate.1.notify_all();
        panic!("every owner must withdraw admission before joining the blocked first owner");
    }
    assert!(
        !join.is_finished(),
        "shutdown cannot report complete while real turns are still held"
    );
    assert!(
        handle
            .engine
            .worker_statuses()
            .iter()
            .all(|status| status.worker.active_turns == 1)
    );
    for slot in 0..2 {
        assert!(
            handle
                .engine
                .workers
                .reserve_turn(crate::worker::WorkerId::new(slot))
                .is_err()
        );
        assert!(
            handle
                .engine
                .workers
                .sender_for(crate::worker::WorkerId::new(slot))
                .is_err()
        );
    }
    {
        let mut state = gate.0.lock().unwrap();
        state.release = true;
        gate.1.notify_all();
    }
    for (slot, response) in [(0, zero), (1, one)] {
        let wire = String::from_utf8(
            tokio::time::timeout(
                Duration::from_secs(10),
                to_bytes(response.into_body(), 1024 * 1024),
            )
            .await
            .unwrap()
            .unwrap()
            .to_vec(),
        )
        .unwrap();
        let values = wire
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str::<Value>(data).unwrap())
            .collect::<Vec<_>>();
        assert!(
            values.iter().all(|value| value["error"].is_null()),
            "{wire}"
        );
        let terminal = values.iter().find(|value| value["stop"] == true).unwrap();
        assert_eq!(terminal["id_slot"], slot);
        assert_eq!(terminal["tokens_predicted"], 4);
    }
    tokio::time::timeout(Duration::from_secs(10), join)
        .await
        .unwrap()
        .unwrap();
    assert!(
        handle
            .engine
            .worker_statuses()
            .iter()
            .all(
                |status| status.worker.health == crate::worker::WorkerHealth::Stopped
                    && status.worker.active_turns == 0
            )
    );
    assert!(!gate.0.lock().unwrap().expired);
    assert_eq!(
        accounting.host_snapshot().used,
        handle
            .engine
            .parallel_policy
            .backing
            .as_ref()
            .unwrap()
            .retained_payload_bytes,
        "only actual still-owned pool metadata remains after Engine destruction"
    );
    drop(handle);
    let response = router
        .oneshot(
            Request::delete("/v1/admin/models/drain")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        accounting.host_snapshot().used,
        0,
        "unload must release the last actual pool backing owner"
    );
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_parallel_mtp_owners_execute_real_heads_and_match_an_independent_plain_oracle() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
    let expected = {
        let mut plain = Engine::from_dir(
            &path,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                auto_enable_mtp: false,
                speculative_mode: onnx_genai_engine::SpeculativeMode::None,
                ..Default::default()
            },
        )
        .unwrap();
        let mut request = onnx_genai_engine::GenerateRequest::new(
            onnx_genai_engine::GeneratePrompt::TokenIds(vec![0, 1]),
        );
        request.options.max_new_tokens = 5;
        request.options.temperature = 0.;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        plain.generate(request).unwrap().token_ids
    };
    assert_eq!(expected.len(), 5);
    let state = AppState::load_with_config(
        &path,
        Some("mtp-owners".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            engine_config: explicit_native_mtp_worker_config(&path),
            ..Default::default()
        },
    )
    .unwrap();
    let router = app(state.clone());
    let handle = state.registry.lookup_loaded("mtp-owners").unwrap().unwrap();
    assert_eq!(handle.engine.native_slots.len(), 2);
    let request = |slot| {
        Request::post("/completion").header(header::CONTENT_TYPE,"application/json").body(Body::from(json!({"prompt":[0,1],"n_predict":5,"temperature":0,"ignore_eos":true,"return_tokens":true,"id_slot":slot}).to_string())).unwrap()
    };
    let (zero, one) = tokio::join!(
        router.clone().oneshot(request(0)),
        router.oneshot(request(1))
    );
    for (slot, response) in [(0, zero.unwrap()), (1, one.unwrap())] {
        let status = response.status();
        let value = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["id_slot"], slot);
        assert_eq!(value["tokens"], json!(&expected));
        assert!(
            value["timings"]["draft_n"]
                .as_u64()
                .is_some_and(|count| count > 0),
            "the actual MTP head must execute on each independently loaded Native owner, not silently ordinary-decode: {value}"
        );
    }
    handle.engine.shutdown();
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn model_props_total_slots_reports_real_owner_pool_and_native_slot_capability() {
    async fn check(state: AppState, expected: usize, native: bool) {
        let handle = state.registry.lookup_loaded("props-pool").unwrap().unwrap();
        assert_eq!(handle.engine.workers.len(), expected);
        assert_eq!(handle.engine.parallel_policy.resolved, expected);
        let router = app(state);
        let response = router
            .clone()
            .oneshot(
                Request::get("/props?model=props-pool")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let props = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{props}");
        assert_eq!(props["total_slots"], json!(expected));
        assert_eq!(
            props["nxrt_capabilities"]["parallel_policy"]["resolved"],
            json!(expected)
        );
        assert_eq!(props["endpoint_slots"], native);
        let response = router
            .oneshot(
                Request::get("/slots?model=props-pool")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let slots = json_body(response).await;
        if native {
            assert_eq!(status, StatusCode::OK, "{slots}");
            let rows = slots.as_array().unwrap();
            assert_eq!(rows.len(), expected);
            assert_eq!(
                rows.iter()
                    .map(|row| row["id"].as_u64().unwrap())
                    .collect::<Vec<_>>(),
                (0..expected as u64).collect::<Vec<_>>()
            );
        } else {
            assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{slots}");
            assert_eq!(slots["error"]["type"], "not_supported_error");
            assert!(
                slots["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("no admitted serial Native slot"),
                "{slots}"
            );
        }
        handle.engine.shutdown();
    }
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    for (parallel, expected) in [
        (ParallelWorkerCount::Auto, 4),
        (ParallelWorkerCount::new(2).unwrap(), 2),
        (ParallelWorkerCount::ONE, 1),
    ] {
        let state = AppState::load_with_config(
            &fixtures.join("tiny-native-scalar-gqa"),
            Some("props-pool".into()),
            ServerConfig {
                parallel,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        check(state, expected, true).await;
    }
    let state = AppState::load_with_config(
        &fixtures.join("onnx_genai_workflows/speech_wav"),
        Some("props-pool".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::Auto,
            ..Default::default()
        },
    )
    .unwrap();
    check(state, 1, false).await;
    let state = AppState::load_with_config(
        &fixtures.join("tiny-llm"),
        Some("props-pool".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Ort,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    check(state, 2, false).await;
}

#[cfg(feature = "native-backend")]
mod tokenizer_source;

#[cfg(feature = "native-backend")]
pub(crate) mod prepared_gguf;

#[cfg(feature = "native-backend")]
#[path = "tests_bare_gguf_lora_http.rs"]
mod bare_gguf_lora_http;
