//! One real Native model owner serves root generation and named decisions.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use tower::ServiceExt;
fn router() -> axum::Router {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/shared_generation_decision");
    app(AppState::load_with_config(
        &root,
        Some("shared-entry".into()),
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
    .unwrap())
}
async fn post(router: axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}
#[tokio::test]
async fn actual_native_http_interleaves_generation_and_named_systemone_without_client_selector() {
    let router = router();
    let generation = json!({"model":"shared-entry","prompt":[2,4,6,4,5],"n_predict":1,"temperature":0.0,"stream":false});
    let (status, first) = post(router.clone(), "/completion", generation.clone()).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_eq!(first["content"], "hello");
    for (state, best) in [("hello", "a"), ("world", "b")] {
        let (status,result)=post(router.clone(),"/v1/systemone",json!({"model":"shared-entry","state":state,"questions":{"select":{"type":"choice","instructions":"the","criteria":{"a":"hello","b":"world"}}}})).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["answers"]["select"]["choice"], best);
        let probabilities = result["answers"]["select"]["probabilities"]
            .as_object()
            .unwrap();
        assert!(probabilities[best].as_f64().unwrap() > 0.5);
    }
    // Invalid input is a real client refusal, not execution of the root token program.
    let (status, error) = post(
        router.clone(),
        "/v1/systemone",
        json!({"state":"hello","questions":{"select":{"type":"choice","criteria":{}}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    let (status, retry) = post(router, "/completion", generation).await;
    assert_eq!(status, StatusCode::OK, "{retry}");
    assert_eq!(retry["content"], first["content"]);
}
