//! b12855 Messages timings from real Native CPU and explicit ORT execution.
#![cfg(feature = "native-backend")]

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use std::path::Path;
use tower::ServiceExt;

fn copy_tree(source: &Path, destination: &Path) {
    std::fs::create_dir_all(destination).unwrap();
    for entry in std::fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        let target = destination.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn fixture(backend: EngineDecodeBackend) -> (tempfile::TempDir, axum::Router) {
    let root = tempfile::tempdir().unwrap();
    copy_tree(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
        root.path(),
    );
    // Keep the real transformer and KV work. An authored final head makes three
    // visible non-EOS predictions deterministic without mocking any measurement.
    let path = root.path().join("model.onnx.textproto");
    let graph = std::fs::read_to_string(&path).unwrap();
    assert_eq!(graph.matches("output: \"logits\"").count(), 1);
    let mut graph = graph.replace("output: \"logits\"", "output: \"original_logits\"");
    let tokenizer: Value =
        serde_json::from_slice(&std::fs::read(root.path().join("tokenizer.json")).unwrap())
            .unwrap();
    let vocab = tokenizer["model"]["vocab"].as_object().unwrap();
    let width = vocab.len();
    let world = vocab["world"].as_u64().unwrap() as usize;
    let bias = (0..width)
        .map(|id| format!("float_data: {}", if id == world { 100 } else { -100 }))
        .collect::<Vec<_>>()
        .join(" ");
    let nodes = format!(
        r#"
  initializer {{ name: "timing_zero" data_type: 1 float_data: 0 }}
  initializer {{ name: "timing_bias" data_type: 1 dims: {width} {bias} }}
  node {{ input: "original_logits" input: "timing_zero" output: "timing_zeros" op_type: "Mul" }}
  node {{ input: "timing_zeros" input: "timing_bias" output: "logits" op_type: "Add" }}
"#
    );
    graph.insert_str(graph.find("  initializer {").unwrap(), &nodes);
    std::fs::write(path, graph).unwrap();
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        json!({"chat_template":"{{ messages[-1].content }}"}).to_string(),
    )
    .unwrap();
    let state = AppState::load_with_config(
        root.path(),
        Some("actual-timings".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            max_batch: Some(1),
            max_output_tokens: 8,
            engine_config: EngineConfig {
                decode_backend: backend,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    (root, app(state))
}

async fn request(router: &axum::Router, stream: bool, per_token: bool) -> axum::response::Response {
    let body = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":3,"temperature":0,"stream":stream,"timings_per_token":per_token});
    router
        .clone()
        .oneshot(
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
}

fn assert_actual_timings(timings: &Value, input_tokens: u64, output_tokens: u64) {
    assert!(timings.is_object(), "{timings}");
    assert_eq!(
        timings["prompt_n"].as_u64().unwrap() + timings["cache_n"].as_u64().unwrap(),
        input_tokens
    );
    assert_eq!(timings["predicted_n"], output_tokens);
    assert_eq!(output_tokens, 3);
    for field in [
        "prompt_ms",
        "prompt_per_token_ms",
        "prompt_per_second",
        "predicted_ms",
        "predicted_per_token_ms",
        "predicted_per_second",
    ] {
        let number = timings[field].as_f64().unwrap();
        assert!(number.is_finite() && number >= 0.0, "{field}: {timings}");
    }
    if timings["prompt_n"].as_u64().unwrap() > 0 {
        assert!(timings["prompt_ms"].as_f64().unwrap() > 0.0, "{timings}");
    }
    assert!(timings["predicted_ms"].as_f64().unwrap() > 0.0, "{timings}");
    assert!(!timings.as_object().unwrap().contains_key("draft_n"));
    assert!(
        !timings
            .as_object()
            .unwrap()
            .contains_key("draft_n_accepted")
    );
}

#[tokio::test]
async fn anthropic_buffered_copies_actual_native_and_reference_generation_timings() {
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        let (_fixture, router) = fixture(backend);
        let response = request(&router, false, false).await;
        assert_eq!(response.status(), StatusCode::OK, "{backend:?}");
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let result: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            result["content"][0]["text"], "world world world",
            "{backend:?}: {result}"
        );
        assert_eq!(result["stop_reason"], "max_tokens");
        assert_actual_timings(
            &result["timings"],
            result["usage"]["input_tokens"].as_u64().unwrap(),
            result["usage"]["output_tokens"].as_u64().unwrap(),
        );
    }
}

#[tokio::test]
async fn anthropic_sse_actual_timings_are_on_final_delta_not_message_stop_or_partial_blocks() {
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        let (_fixture, router) = fixture(backend);
        for per_token in [false, true] {
            let response = request(&router, true, per_token).await;
            assert_eq!(response.status(), StatusCode::OK, "{backend:?}");
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            let wire = std::str::from_utf8(&bytes).unwrap();
            let events = wire
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .map(|data| serde_json::from_str::<Value>(data).unwrap())
                .collect::<Vec<_>>();
            assert!(
                events.iter().all(|event| event["type"] != "error"),
                "{backend:?}: {wire}"
            );
            assert_eq!(events.last(), Some(&json!({"type":"message_stop"})));
            let starts = events
                .iter()
                .filter(|event| event["type"] == "message_start")
                .collect::<Vec<_>>();
            let finals = events
                .iter()
                .filter(|event| event["type"] == "message_delta")
                .collect::<Vec<_>>();
            assert_eq!(starts.len(), 1);
            assert_eq!(finals.len(), 1);
            assert_eq!(finals[0]["delta"]["stop_reason"], "max_tokens");
            assert_actual_timings(
                &finals[0]["timings"],
                starts[0]["message"]["usage"]["input_tokens"]
                    .as_u64()
                    .unwrap(),
                finals[0]["usage"]["output_tokens"].as_u64().unwrap(),
            );
            assert!(
                events
                    .iter()
                    .filter(|event| event["type"] != "message_delta")
                    .all(|event| event.get("timings").is_none()),
                "{wire}"
            );
            let text = events
                .iter()
                .filter_map(|event| event["delta"]["text"].as_str())
                .collect::<String>();
            assert_eq!(text, "world world world", "{backend:?}: {wire}");
        }
    }
}

#[tokio::test]
async fn responses_sse_copies_real_native_and_reference_timings_at_event_data_only() {
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        let (_fixture, router) = fixture(backend);
        for stream in [false, true] {
            for per_token in [false, true] {
                let body = json!({"input":"hello","max_output_tokens":3,"temperature":0,"stream":stream,"timings_per_token":per_token});
                let response = router
                    .clone()
                    .oneshot(
                        Request::post("/v1/responses")
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK, "{backend:?}");
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                if !stream {
                    let result: Value = serde_json::from_slice(&bytes).unwrap();
                    assert!(result.get("timings").is_none());
                    assert_eq!(
                        result["output"][0]["content"][0]["text"],
                        "world world world"
                    );
                    continue;
                }
                let wire = std::str::from_utf8(&bytes).unwrap();
                let events = wire
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .map(|line| serde_json::from_str::<Value>(line).unwrap())
                    .collect::<Vec<_>>();
                assert!(
                    events.iter().all(|event| event["type"] != "error"),
                    "{wire}"
                );
                let final_event = events.last().unwrap();
                assert_eq!(
                    final_event["type"], "response.incomplete",
                    "the actual finite budget, not an invented completed status"
                );
                assert!(final_event["response"].get("timings").is_none());
                assert_actual_timings(
                    &final_event["timings"],
                    final_event["response"]["usage"]["input_tokens"]
                        .as_u64()
                        .unwrap(),
                    final_event["response"]["usage"]["output_tokens"]
                        .as_u64()
                        .unwrap(),
                );
                let partial = events
                    .iter()
                    .filter(|event| {
                        event.get("timings").is_some() && event["type"] != "response.incomplete"
                    })
                    .collect::<Vec<_>>();
                if per_token {
                    assert_eq!(
                        partial.len(),
                        3,
                        "the three authored visible ASCII tokens each publish their actual sample: {wire}"
                    );
                    assert!(
                        partial
                            .iter()
                            .all(|event| event["type"] == "response.output_text.delta"
                                && event["delta"].as_str().is_some_and(|text| !text.is_empty()))
                    );
                    assert_eq!(
                        partial
                            .iter()
                            .map(|event| event["timings"]["predicted_n"].as_u64().unwrap())
                            .collect::<Vec<_>>(),
                        vec![1, 2, 3],
                        "{wire}"
                    );
                    let mut previous = 0;
                    for event in partial {
                        let count = event["timings"]["predicted_n"].as_u64().unwrap();
                        assert!(count >= previous && count > 0 && count <= 3, "{wire}");
                        previous = count;
                    }
                } else {
                    assert!(partial.is_empty(), "{wire}");
                }
                let text = events
                    .iter()
                    .filter(|event| event["type"] == "response.output_text.delta")
                    .map(|event| event["delta"].as_str().unwrap())
                    .collect::<String>();
                assert_eq!(text, "world world world", "{backend:?}: {wire}");
            }
        }
    }
}
