//! Real Native GGUF decoder + original mmproj, standard image_url chat parts.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use base64::Engine as _;
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_engine::{ResourceLimit, ResourceLimits};
use onnx_genai_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use tower::ServiceExt;
// Shared source writer includes scalar helpers unused by this media test.
#[allow(dead_code)]
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
}
async fn post_path(router: axum::Router, uri: &str, body: Value) -> (StatusCode, String) {
    let response = router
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
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}
async fn post(router: axum::Router, body: Value) -> (StatusCode, String) {
    post_path(router, "/v1/chat/completions", body).await
}
fn body(png: &[u8], stream: bool) -> Value {
    let image = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png)
    );
    json!({"model":"paired","messages":[{"role":"user","content":[{"type":"text","text":"a "},{"type":"image_url","image_url":{"url":image}},{"type":"text","text":" b"}]}],"max_tokens":3,"temperature":0,"ignore_eos":true,"logprobs":true,"top_logprobs":7,"stream":stream,"stream_options":{"include_usage":true}})
}
#[tokio::test]
async fn native_paired_image_http_uses_real_chunks_without_vocab_marker_and_streams_once() {
    for workers in [1, 2] {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("decoder");
        let mmproj = root.path().join("vision");
        let source = oracle::Fixture::new(4, vec![4, 4]).bare_container();
        std::fs::write(&path, &source).unwrap();
        let original =
            include_bytes!("../../onnx-genai-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf");
        std::fs::write(&mmproj, original).unwrap();
        let router = app(AppState::load_with_config(
            &path,
            Some("paired".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::new(workers).unwrap(),
                engine_config: EngineConfig {
                    mmproj: Some(onnx_genai_engine::GgufSourceSelection::Discover(
                        mmproj.clone(),
                    )),
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    limits: ResourceLimits {
                        disk_spill_limit: Some(ResourceLimit::Bytes(0)),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        let wide =
            include_bytes!("../../onnx-genai-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
        let tall =
            include_bytes!("../../onnx-genai-preprocess/tests/fixtures/clip_pillow/tall_odd.png");
        let (status, preview) =
            post_path(router.clone(), "/apply-template", body(wide, false)).await;
        assert_eq!(status, StatusCode::OK, "{preview}");
        let preview: Value = serde_json::from_str(&preview).unwrap();
        assert_eq!(preview["text_tokens"], 2);
        assert_eq!(preview["prompt_positions"], 6);
        assert_eq!(preview["media_spans"][0]["token_boundary"], 1);
        assert_eq!(preview["media_spans"][0]["feature_positions"], 4);
        let prompt = preview["prompt"].as_str().unwrap();
        assert!(prompt.contains("<__media__>"));
        assert!(!prompt.contains("NXRT_MEDIA_"));
        let offset = preview["media_spans"][0]["byte_offset"].as_u64().unwrap() as usize;
        assert!(prompt[offset..].starts_with("<__media__>"));
        let (status, wire) = post(router.clone(), body(wide, false)).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let first: Value = serde_json::from_str(&wire).unwrap();
        assert_eq!(first["usage"]["prompt_tokens"], 6);
        assert_eq!(first["usage"]["completion_tokens"], 3);
        let (status, wire) = post(router.clone(), body(tall, false)).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let second: Value = serde_json::from_str(&wire).unwrap();
        assert_ne!(
            first["choices"][0]["logprobs"]["content"][0]["top_logprobs"],
            second["choices"][0]["logprobs"]["content"][0]["top_logprobs"],
            "different encoded images must change actual Native probabilities"
        );
        let (status, wire) = post(router.clone(), body(wide, true)).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        assert_eq!(wire.matches("data: [DONE]").count(), 1);
        let events = wire
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|s| *s != "[DONE]")
            .map(|s| serde_json::from_str::<Value>(s).unwrap())
            .collect::<Vec<_>>();
        assert!(events.iter().all(|e| e.get("error").is_none()));
        assert!(
            events
                .iter()
                .any(|e| e["usage"]["prompt_tokens"] == 6 && e["usage"]["completion_tokens"] == 3)
        );
        let (status,wire)=post(router.clone(),json!({"model":"paired","messages":[{"role":"user","content":"a b"}],"max_tokens":3,"temperature":0,"ignore_eos":true})).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "text-only must not execute a fake image: {wire}"
        );
        let (status, wire) = post(router.clone(), body(b"invalid png", false)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
        let (status, wire) = post(router, body(wide, false)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "healthy retry after invalid encoded image: {wire}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), source);
        assert_eq!(std::fs::read(&mmproj).unwrap(), original);
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 2);
    }
}
