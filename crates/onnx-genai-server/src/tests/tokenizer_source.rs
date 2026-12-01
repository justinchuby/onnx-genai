use crate::{AppState, ParallelWorkerCount, ServerConfig, app};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use serde_json::{Value, json};
use std::path::Path;
use tower::ServiceExt;
mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_tokenizer_source_package.rs"
    ));
}
fn config() -> ServerConfig {
    ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        engine_config: EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
        ..Default::default()
    }
}
async fn post(router: axum::Router, path: &str, request: Value) -> Value {
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(request.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    serde_json::from_slice(&bytes).unwrap()
}
#[tokio::test]
async fn embedded_source_tokenization_and_completion_match_standalone_after_source_removal() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let reference = fixture::package(&source, false).unwrap();
    let embedded = fixture::package(&source, true).unwrap();
    let expected =
        app(
            AppState::load_with_config(reference.path(), Some("source-model".into()), config())
                .unwrap(),
        );
    let actual =
        app(
            AppState::load_with_config(embedded.path(), Some("source-model".into()), config())
                .unwrap(),
        );
    std::fs::remove_file(embedded.path().join("assets/vocabulary.container")).unwrap();
    assert!(!embedded.path().join("tokenizer.json").exists());
    let tokens = post(
        actual.clone(),
        "/tokenize",
        json!({"content":"hello world","add_special":false}),
    )
    .await;
    assert_eq!(tokens["tokens"], json!([4, 5]));
    let request = json!({"prompt":"hello world","n_predict":3,"temperature":0,"ignore_eos":true,"return_tokens":true});
    let reference = post(expected, "/completion", request.clone()).await;
    let actual = post(actual, "/completion", request).await;
    assert_eq!(actual["tokens_predicted"], 3);
    for field in ["tokens", "content", "tokens_predicted", "tokens_evaluated"] {
        assert_eq!(actual[field], reference[field], "field {field}");
    }
}
