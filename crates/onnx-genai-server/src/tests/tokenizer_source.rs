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

#[tokio::test]
async fn native_detokenize_preserves_raw_spaces_and_joins_bytes_before_utf8_projection() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let package = fixture::package(&source, false).unwrap();
    let path = package.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let mut vocab = tokenizer["model"]["vocab"].as_object().unwrap().clone();
    vocab.retain(|_, value| ![4, 5, 6, 7].contains(&value.as_u64().unwrap()));
    for (spelling, id) in [("<0xC3>", 4), ("<0xA9>", 5), ("<0x20>", 6), ("<0x2E>", 7)] {
        vocab.insert(spelling.into(), json!(id));
    }
    tokenizer["model"] =
        json!({"type":"BPE","unk_token":"<unk>","byte_fallback":true,"vocab":vocab,"merges":[]});
    tokenizer["decoder"] = json!({"type":"Sequence","decoders":[
        {"type":"ByteFallback"},
        {"type":"Strip","content":" ","start":1,"stop":0},
        {"type":"Replace","pattern":{"String":" ."},"content":"."}
    ]});
    std::fs::write(&path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let canonical = onnx_genai_model_io::Tokenizer::from_file(&path).unwrap();
    assert_eq!(
        canonical
            .decode_with_special_tokens(&[6, 4, 5, 6, 7])
            .unwrap(),
        "é."
    );
    let router =
        app(
            AppState::load_with_config(package.path(), Some("raw-pieces".into()), config())
                .unwrap(),
        );
    std::fs::remove_file(&path).unwrap();
    for (tokens, expected) in [
        (vec![6, 4, 5, 6, 7], " é ."),
        (vec![2, 6, 4, 5, 6, 7, 3], "<bos> é .<eos>"),
        (vec![4, 5], "é"),
        (vec![4], "�"),
        (vec![6], " "),
        (vec![7], "."),
        (vec![], ""),
    ] {
        let response = post(router.clone(), "/detokenize", json!({"tokens":tokens})).await;
        assert_eq!(response["content"], expected, "raw IDs {tokens:?}");
    }
    assert_eq!(post(router, "/detokenize", json!({})).await["content"], "");
}

#[tokio::test]
async fn native_tokenize_missing_content_returns_empty_without_inserting_special_tokens() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let package = fixture::package(&source, false).unwrap();
    let router =
        app(
            AppState::load_with_config(package.path(), Some("empty-content".into()), config())
                .unwrap(),
        );
    for request in [
        json!({}),
        json!({"add_special": true}),
        json!({"with_pieces": true, "add_special": true}),
        json!({"parse_special": false, "with_pieces": true}),
        json!({"content": [], "add_special": true}),
    ] {
        assert_eq!(
            post(router.clone(), "/tokenize", request.clone()).await,
            json!({"tokens": []}),
            "request {request}"
        );
    }
    // Explicit null remains malformed content rather than becoming an omitted field.
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/tokenize")
                .header("content-type", "application/json")
                .body(Body::from(json!({"content": null}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let error: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("input must be text or an array"),
        "{error}"
    );
}
