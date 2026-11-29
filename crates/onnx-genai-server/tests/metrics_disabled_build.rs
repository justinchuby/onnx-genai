//! The absent build capability is an explicit refusal, not a missing route.
#![cfg(not(feature = "metrics"))]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use onnx_genai_server::{AppState, ServerConfig, app};
use tower::ServiceExt;
#[tokio::test]
async fn metrics_without_build_feature_returns_actionable_501() {
    let cache = tempfile::tempdir().unwrap();
    let router = app(AppState::load_from_specs(
        Vec::new(),
        ServerConfig {
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            model_cache_dir: Some(cache.path().to_path_buf()),
            ..Default::default()
        },
    )
    .unwrap());
    let response = router
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    let text = String::from_utf8(
        to_bytes(response.into_body(), 65536)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(text.contains("metrics feature"));
}
