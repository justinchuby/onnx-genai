//! Actual Native decoder audio causality through the public chat route.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ServerConfig, app};
use serde_json::{Value, json};
use tower::ServiceExt;

#[tokio::test]
async fn native_audio_slot_file_survives_server_reload_and_changed_waveform() {
    fn router(root: &std::path::Path, storage: &std::path::Path) -> axum::Router {
        app(AppState::load_with_config(
            root,
            Some("audio-native".into()),
            ServerConfig {
                parallel: onnx_genai_server::ParallelWorkerCount::ONE,
                slot_save_path: Some(storage.into()),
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
    async fn call(router: axum::Router, method: &str, path: &str, body: Value) -> Value {
        let response = router
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(status, StatusCode::OK, "{path}: {value}");
        value
    }
    fn audio_request(signal: bool) -> Value {
        let samples = (0..512)
            .map(|i| {
                if signal {
                    0.5 * (i as f32 * 0.23).sin()
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let wav = onnx_genai_preprocess::audio::encode_wav_f32(&samples, 16000, 1).unwrap();
        json!({"model":"audio-native","id_slot":0,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(wav)}}]}],"max_tokens":1,"temperature":0.0})
    }
    fn assert_token(value: &Value, expected: &str) {
        let message = &value["choices"][0]["message"];
        let text = format!(
            "{}{}",
            message["reasoning_content"].as_str().unwrap_or(""),
            message["content"].as_str().unwrap_or("")
        );
        assert_eq!(text.trim(), expected, "{value}");
        assert_eq!(value["usage"]["completion_tokens"], 1);
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    let storage = tempfile::tempdir().unwrap();
    let first = router(&root, storage.path());
    assert_token(
        &call(
            first.clone(),
            "POST",
            "/v1/chat/completions",
            audio_request(false),
        )
        .await,
        "world",
    );
    let saved = call(
        first.clone(),
        "POST",
        "/slots/0?action=save",
        json!({"filename":"conditioned.bin"}),
    )
    .await;
    assert!(saved["n_saved"].as_u64().unwrap() > 0, "{saved}");
    let file = std::fs::read(storage.path().join("conditioned.bin")).unwrap();
    assert_eq!(&file[..8], b"NXRTST02");
    let manifest_len =
        usize::try_from(u64::from_le_bytes(file[40..48].try_into().unwrap())).unwrap();
    let manifest: Value = serde_json::from_slice(&file[56..56 + manifest_len]).unwrap();
    assert!(manifest["conditioning_identity"].is_array(), "{manifest}");
    drop(first);

    let restarted = router(&root, storage.path());
    for signal in [false, true] {
        let restored = call(
            restarted.clone(),
            "POST",
            "/slots/0?action=restore",
            json!({"filename":"conditioned.bin"}),
        )
        .await;
        assert_eq!(restored["n_read"], saved["n_written"]);
        let slots = call(restarted.clone(), "GET", "/slots", Value::Null).await;
        assert_eq!(slots[0]["n_past"], saved["n_saved"]);
        let response = call(
            restarted.clone(),
            "POST",
            "/v1/chat/completions",
            audio_request(signal),
        )
        .await;
        assert_token(&response, if signal { "hello" } else { "world" });
    }
}

#[tokio::test]
async fn native_audio_chat_waveform_changes_logits_and_cached_retry() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    let router = app(AppState::load_with_config(
        &root,
        Some("audio-native".into()),
        ServerConfig {
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());
    // Identical text and alternating actual waveforms expose stale prompt/KV reuse.
    for (signal, expected) in [(false, "world"), (true, "hello"), (false, "world")] {
        let samples: Vec<f32> = (0..512)
            .map(|i| {
                if signal {
                    0.5 * (i as f32 * 0.23).sin()
                } else {
                    0.0
                }
            })
            .collect();
        let wav = onnx_genai_preprocess::audio::encode_wav_f32(&samples, 16000, 1).unwrap();
        let body = json!({"model":"audio-native","id_slot":0, "messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(wav)}}]}], "max_tokens":1, "temperature":0.0});
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(status, StatusCode::OK, "{value}");
        let message = &value["choices"][0]["message"];
        // The protocol may currently begin inside reasoning; either channel must
        // carry the actual waveform-selected token, never a hardcoded fixture result.
        let text = format!(
            "{}{}",
            message["reasoning_content"].as_str().unwrap_or(""),
            message["content"].as_str().unwrap_or("")
        );
        assert_eq!(text.trim(), expected, "signal={signal}: {value}");
        assert_eq!(value["usage"]["completion_tokens"], 1, "{value}");
    }
}
#[tokio::test]
async fn native_audio_chat_operator_reasoning_defaults_and_request_overrides() {
    use onnx_genai_server::{ReasoningBudgetTokens, ReasoningDefaults};
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    let audio = STANDARD
        .encode(onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap());
    for normal_chat in [false, true] {
        let scratch = tempfile::tempdir().unwrap();
        for item in std::fs::read_dir(&source).unwrap() {
            let item = item.unwrap();
            if item.file_type().unwrap().is_file() {
                std::fs::copy(item.path(), scratch.path().join(item.file_name())).unwrap();
            }
        }
        if normal_chat {
            let path = scratch.path().join("tokenizer_config.json");
            let mut config: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            config["chat_template"] = json!("hello tok22");
            std::fs::write(path, config.to_string()).unwrap();
        }
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("audio-native".into()),
            ServerConfig {
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                reasoning_defaults: ReasoningDefaults {
                    budget: ReasoningBudgetTokens::new(1).unwrap(),
                    message: "tok24".into(),
                },
                ..Default::default()
            },
        )
        .unwrap());
        for (overrides, budget, message) in [
            (json!({}), 1usize, "tok24"),
            (json!({"reasoning_budget_tokens":-1}), 1, "tok24"),
            (json!({"thinking_budget_tokens":-1}), 1, "tok24"),
            (json!({"reasoning_budget_tokens":0}), 0, "tok24"),
            (json!({"reasoning_budget_tokens":2}), 2, "tok24"),
            (json!({"reasoning_budget_message":""}), 1, ""),
            (json!({"reasoning_budget_message":"tok25"}), 1, "tok25"),
            (
                json!({"reasoning_budget_tokens":0,"thinking_budget_tokens":2}),
                0,
                "tok24",
            ),
        ] {
            let count = budget + usize::from(!message.is_empty()) + 2;
            let mut body = json!({"model":"audio-native","id_slot":0,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav","data":audio}}]}],"temperature":0.0,"max_tokens":count,"logit_bias":{"4":1000.0}});
            for (name, value) in overrides.as_object().unwrap() {
                body[name] = value.clone();
            }
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(
                status,
                StatusCode::OK,
                "normal_chat={normal_chat}, overrides={overrides}: {value}"
            );
            let mut reasoning = vec!["hello"; budget];
            if !message.is_empty() {
                reasoning.push(message);
            }
            assert_eq!(
                value["choices"][0]["message"]["reasoning_content"]
                    .as_str()
                    .unwrap_or("")
                    .trim(),
                reasoning.join(" "),
                "normal_chat={normal_chat}, overrides={overrides}: {value}"
            );
            assert_eq!(
                value["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .trim(),
                "hello",
                "normal_chat={normal_chat}, overrides={overrides}: {value}"
            );
            assert_eq!(
                value["usage"]["completion_tokens"], count,
                "normal_chat={normal_chat}, overrides={overrides}: {value}"
            );
        }
    }
}

#[tokio::test]
async fn native_audio_chat_reasoning_stream_commits_one_terminal_and_exact_usage() {
    use onnx_genai_server::{ReasoningBudgetTokens, ReasoningDefaults};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    let router = app(AppState::load_with_config(
        &root,
        Some("audio-native".into()),
        ServerConfig {
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            reasoning_defaults: ReasoningDefaults {
                budget: ReasoningBudgetTokens::new(1).unwrap(),
                message: "tok24".into(),
            },
            ..Default::default()
        },
    )
    .unwrap());
    let audio = STANDARD
        .encode(onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap());
    let body = json!({"model":"audio-native","id_slot":0,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav","data":audio}}]}],"temperature":0.0,"max_tokens":4,"logit_bias":{"4":1000.0},"stream":true,"stream_options":{"include_usage":true}});
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    let wire = String::from_utf8(bytes.to_vec()).unwrap();
    assert_eq!(status, StatusCode::OK, "{wire}");
    let data = wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect::<Vec<_>>();
    assert_eq!(
        data.iter().filter(|&&line| line == "[DONE]").count(),
        1,
        "{wire}"
    );
    let values = data
        .iter()
        .filter(|&&line| line != "[DONE]")
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert!(
        values.iter().all(|value| value.get("error").is_none()),
        "{wire}"
    );
    assert_eq!(
        values
            .iter()
            .filter(|value| value["choices"][0]["finish_reason"].is_string())
            .count(),
        1,
        "{wire}"
    );
    let reasoning = values
        .iter()
        .filter_map(|value| value["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect::<String>();
    let content = values
        .iter()
        .filter_map(|value| value["choices"][0]["delta"]["content"].as_str())
        .collect::<String>();
    assert_eq!(reasoning.trim(), "hello tok24", "{wire}");
    assert_eq!(content.trim(), "hello", "{wire}");
    let usage = values
        .iter()
        .filter(|value| value["usage"].is_object())
        .collect::<Vec<_>>();
    assert_eq!(usage.len(), 1, "{wire}");
    assert_eq!(usage[0]["usage"]["completion_tokens"], 4, "{wire}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_audio_stream_disconnect_releases_conditioning_before_changed_waveform_retry() {
    use futures_util::StreamExt;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;
    #[derive(Default)]
    struct Gate {
        entered: Option<onnx_genai_engine::NativeStreamTestCancellation>,
        released: bool,
        expired: bool,
    }
    let gate = Arc::new((Mutex::new(Gate::default()), Condvar::new()));
    let callback = Arc::clone(&gate);
    let mut engine_config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    engine_config.native_stream_test_gate = Some(onnx_genai_engine::NativeStreamTestGate::new(
        move |count, cancellation| {
            assert!(
                count > 0,
                "gate must follow an actual committed Native batch"
            );
            let (lock, wake) = &*callback;
            let mut state = lock.lock().unwrap();
            if state.entered.is_some() {
                return;
            }
            state.entered = Some(cancellation);
            wake.notify_all();
            let (mut state, timeout) = wake
                .wait_timeout_while(state, Duration::from_secs(15), |state| !state.released)
                .unwrap();
            state.expired = timeout.timed_out() && !state.released;
        },
    ));
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    let router = app(AppState::load_with_config(
        &root,
        Some("audio-native".into()),
        ServerConfig {
            engine_config,
            ..Default::default()
        },
    )
    .unwrap());
    let request = |signal: bool, stream: bool| {
        let samples: Vec<f32> = (0..512)
            .map(|i| {
                if signal {
                    0.5 * (i as f32 * 0.23).sin()
                } else {
                    0.0
                }
            })
            .collect();
        let audio = STANDARD
            .encode(onnx_genai_preprocess::audio::encode_wav_f32(&samples, 16000, 1).unwrap());
        let body = json!({"model":"audio-native","id_slot":0,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav","data":audio}}]}],"max_tokens":if stream {8} else {1},"temperature":0.0,"stream":stream});
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    };
    let response = router.clone().oneshot(request(false, true)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut stream = response.into_body().into_data_stream();
    let mut wire = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            wire.extend_from_slice(
                &stream
                    .next()
                    .await
                    .expect("stream ended before actual audio token")
                    .unwrap(),
            );
            assert!(wire.len() < 1024 * 1024);
            if String::from_utf8_lossy(&wire)
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .any(|value| {
                    value["choices"][0]["delta"]["reasoning_content"]
                        .as_str()
                        .is_some_and(|text| text.contains("world"))
                })
            {
                break;
            }
        }
    })
    .await
    .unwrap();
    let waiting = Arc::clone(&gate);
    let cancellation = tokio::task::spawn_blocking(move || {
        let (lock, wake) = &*waiting;
        let state = lock.lock().unwrap();
        let (state, timeout) = wake
            .wait_timeout_while(state, Duration::from_secs(10), |state| {
                state.entered.is_none()
            })
            .unwrap();
        assert!(
            !timeout.timed_out(),
            "actual Native batch gate was not reached"
        );
        state.entered.as_ref().unwrap().clone()
    })
    .await
    .unwrap();
    drop(stream);
    tokio::time::timeout(Duration::from_secs(10), async {
        while !cancellation.observe().unwrap() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    {
        let mut state = gate.0.lock().unwrap();
        state.released = true;
        gate.1.notify_all();
    }
    let response = router.oneshot(request(true, false)).await.unwrap();
    let status = response.status();
    let value: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(
        value["choices"][0]["message"]["reasoning_content"]
            .as_str()
            .unwrap_or("")
            .trim(),
        "hello",
        "{value}"
    );
    assert_eq!(value["usage"]["completion_tokens"], 1, "{value}");
    assert!(
        !gate.0.lock().unwrap().expired,
        "gate timeout is not cancellation evidence"
    );
}

#[tokio::test]
async fn native_audio_http_executes_after_explicit_ort_load_failure_in_fresh_process() {
    const CHILD: &str = "NXRT_AUDIO_NO_ORT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let executable = std::env::current_exe().unwrap();
        let missing = tempfile::tempdir()
            .unwrap()
            .path()
            .join("absent-onnxruntime-library");
        let output = tokio::task::spawn_blocking(move || {
            struct ChildOwner(std::process::Child);
            impl Drop for ChildOwner {
                fn drop(&mut self) { let _ = self.0.kill(); let _ = self.0.wait(); }
            }
            let logs = tempfile::tempdir().unwrap();
            let stdout = logs.path().join("stdout");
            let stderr = logs.path().join("stderr");
            let mut command = std::process::Command::new(executable);
            command
                .args([
                    "--exact",
                    "native_audio_http_executes_after_explicit_ort_load_failure_in_fresh_process",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .env("ONNX_GENAI_ORT_LIB", missing)
                .env_remove("ONNX_GENAI_ORT_LIB_DIR")
                .env_remove("NXRT_ORT_LIB_DIR")
                .stdout(std::fs::File::create(&stdout).unwrap())
                .stderr(std::fs::File::create(&stderr).unwrap());
            let mut child = ChildOwner(command.spawn().unwrap());
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            let status = loop {
                if let Some(status) = child.0.try_wait().unwrap() { break status; }
                assert!(std::time::Instant::now() < deadline, "fresh Native audio child exceeded its deadline; child owner will kill and reap it");
                std::thread::sleep(std::time::Duration::from_millis(10));
            };
            std::process::Output { status, stdout: std::fs::read(stdout).unwrap(), stderr: std::fs::read(stderr).unwrap() }
        })
        .await
        .unwrap();
        assert!(
            output.status.success(),
            "fresh-process proof failed: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(
            stdout.contains("test result: ok. 1 passed; 0 failed; 0 ignored"),
            "child selected no positive test: {stdout}"
        );
        assert!(
            stdout.contains("explicit ORT refusal and Native buffered/SSE audio verified"),
            "child did not reach real verification: {stdout}"
        );
        return;
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    let error = onnx_genai_engine::Engine::from_dir(
        &root,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            ..Default::default()
        },
    )
    .err()
    .expect("explicit ORT must fail in this fresh invalid-library process");
    let diagnostic = format!("{error:#}");
    assert!(
        diagnostic.contains("ONNX_GENAI_ORT_LIB")
            && diagnostic.contains("absent-onnxruntime-library"),
        "the explicit reference must reach the actual unavailable loader: {diagnostic}"
    );
    let router = app(AppState::load_with_config(
        &root,
        Some("audio-native".into()),
        ServerConfig {
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());
    let audio = STANDARD
        .encode(onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap());
    for stream in [false, true] {
        let body = json!({"model":"audio-native","id_slot":0,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav","data":audio}}]}],"temperature":0.0,"max_tokens":1,"stream":stream});
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let wire = String::from_utf8(bytes.to_vec()).unwrap();
        assert_eq!(status, StatusCode::OK, "{wire}");
        let text = if stream {
            assert_eq!(
                wire.lines().filter(|line| *line == "data: [DONE]").count(),
                1,
                "{wire}"
            );
            wire.lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|line| *line != "[DONE]")
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .map(|value| {
                    format!(
                        "{}{}",
                        value["choices"][0]["delta"]["reasoning_content"]
                            .as_str()
                            .unwrap_or(""),
                        value["choices"][0]["delta"]["content"]
                            .as_str()
                            .unwrap_or("")
                    )
                })
                .collect::<String>()
        } else {
            let value: Value = serde_json::from_str(&wire).unwrap();
            assert_eq!(value["usage"]["completion_tokens"], 1, "{wire}");
            format!(
                "{}{}",
                value["choices"][0]["message"]["reasoning_content"]
                    .as_str()
                    .unwrap_or(""),
                value["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("")
            )
        };
        assert_eq!(text.trim(), "world", "{wire}");
    }
    println!("explicit ORT refusal and Native buffered/SSE audio verified");
}
#[tokio::test]
async fn native_audio_normal_template_reasoning_stream_commits_one_terminal_and_exact_usage() {
    use onnx_genai_server::{ReasoningBudgetTokens, ReasoningDefaults};
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    let scratch = tempfile::tempdir().unwrap();
    for item in std::fs::read_dir(&source).unwrap() {
        let item = item.unwrap();
        if item.file_type().unwrap().is_file() {
            std::fs::copy(item.path(), scratch.path().join(item.file_name())).unwrap();
        }
    }
    let tokenizer_config = scratch.path().join("tokenizer_config.json");
    let mut config: Value =
        serde_json::from_slice(&std::fs::read(&tokenizer_config).unwrap()).unwrap();
    config["chat_template"] = json!("hello tok22");
    std::fs::write(tokenizer_config, config.to_string()).unwrap();
    let root = scratch.path().to_path_buf();
    let router = app(AppState::load_with_config(
        &root,
        Some("audio-native".into()),
        ServerConfig {
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            reasoning_defaults: ReasoningDefaults {
                budget: ReasoningBudgetTokens::new(1).unwrap(),
                message: "tok24".into(),
            },
            ..Default::default()
        },
    )
    .unwrap());
    let audio = STANDARD
        .encode(onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap());
    let body = json!({"model":"audio-native","id_slot":0,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav","data":audio}}]}],"temperature":0.0,"max_tokens":4,"logit_bias":{"4":1000.0},"stream":true,"stream_options":{"include_usage":true}});
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    let wire = String::from_utf8(bytes.to_vec()).unwrap();
    assert_eq!(status, StatusCode::OK, "{wire}");
    let data = wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect::<Vec<_>>();
    assert_eq!(
        data.iter().filter(|&&line| line == "[DONE]").count(),
        1,
        "{wire}"
    );
    let values = data
        .iter()
        .filter(|&&line| line != "[DONE]")
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert!(
        values.iter().all(|value| value.get("error").is_none()),
        "{wire}"
    );
    assert_eq!(
        values
            .iter()
            .filter(|value| value["choices"][0]["finish_reason"].is_string())
            .count(),
        1,
        "{wire}"
    );
    let reasoning = values
        .iter()
        .filter_map(|value| value["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect::<String>();
    let content = values
        .iter()
        .filter_map(|value| value["choices"][0]["delta"]["content"].as_str())
        .collect::<String>();
    assert_eq!(reasoning.trim(), "hello tok24", "{wire}");
    assert_eq!(content.trim(), "hello", "{wire}");
    let usage = values
        .iter()
        .filter(|value| value["usage"].is_object())
        .collect::<Vec<_>>();
    assert_eq!(usage.len(), 1, "{wire}");
    assert_eq!(usage[0]["usage"]["completion_tokens"], 4, "{wire}");
}
