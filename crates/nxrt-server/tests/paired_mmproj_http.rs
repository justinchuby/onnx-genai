//! Real Native GGUF decoder + original mmproj, standard image_url chat parts.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use base64::Engine as _;
use nxrt_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use nxrt_engine::{ResourceLimit, ResourceLimits};
use nxrt_model_io::gguf_source::GgufSourceSelection;
use nxrt_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use tower::ServiceExt;
// Shared source writer includes scalar helpers unused by this media test.
#[allow(dead_code)]
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_windowed_image.rs"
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

const WINDOWED_PNG: &[u8] =
    include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/downsample.png");

fn windowed_body(image: &[u8], stream: bool) -> Value {
    let mut request = body(image, stream);
    request["messages"][0]["content"][0]["text"] = json!("a b ");
    request["messages"][0]["content"][2]["text"] = json!(" e");
    request
}

fn windowed_image_app(peak_kv_bytes: usize) -> (tempfile::TempDir, axum::Router) {
    use std::num::NonZeroUsize;

    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("decoder.gguf");
    let mmproj = root.path().join("mmproj.gguf");
    let mut fixture = oracle::Fixture::with_vocab(24, vec![12, 12], 8);
    fixture.rotary_split_half = true;
    std::fs::write(&path, fixture.qwen2vl_container(Some(&[2, 1, 3, 0]))).unwrap();
    std::fs::write(&mmproj, oracle::windowed_combined_projector(fixture.hidden)).unwrap();
    let router = app(AppState::load_with_config(
        &path,
        Some("paired".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(1).unwrap(),
            engine_config: EngineConfig {
                mmproj: Some(GgufSourceSelection::Discover(mmproj)),
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                context_limit: NonZeroUsize::new(32),
                gguf_import: nxrt_engine::GgufImportPolicy {
                    windowed_image_max_peak_kv_bytes: NonZeroUsize::new(peak_kv_bytes),
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());
    (root, router)
}

#[tokio::test]
async fn native_windowed_image_http_counts_positions_and_commits_buffered_and_sse() {
    let (_root, router) = windowed_image_app(65536);
    let png = WINDOWED_PNG;
    let (status, wire) = post_path(
        router.clone(),
        "/v1/chat/completions/input_tokens",
        windowed_body(png, false),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let count: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(count["input_tokens"], 11);

    let (status, wire) = post(router.clone(), windowed_body(png, false)).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let buffered: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(buffered["usage"]["prompt_tokens"], 11);
    assert_eq!(buffered["usage"]["completion_tokens"], 3);

    let (status, wire) = post(router.clone(), windowed_body(&png[..png.len() / 2], true)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
    assert!(wire.contains("decode admitted image"), "{wire}");

    let mut literal = windowed_body(png, false);
    literal["messages"][0]["content"][0]["text"] = json!("abc<image>d");
    literal["messages"][0]["content"][1]["image_url"]["url"] = json!("unsupported://not-an-image");
    let (status, wire) = post(router.clone(), literal).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
    assert!(wire.contains("reserved image tokens"), "{wire}");

    let mut multiple = windowed_body(png, false);
    let parts = multiple["messages"][0]["content"].as_array_mut().unwrap();
    parts.push(parts[1].clone());
    let (status, wire) = post(router.clone(), multiple).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
    assert!(wire.contains("one still image"), "{wire}");

    let mut lexical_over_context = windowed_body(png, false);
    lexical_over_context["max_tokens"] = json!(27);
    lexical_over_context["messages"][0]["content"][1]["image_url"]["url"] =
        json!("unsupported://not-an-image");
    let (status, wire) = post(router.clone(), lexical_over_context).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
    assert!(wire.contains("at least 6 prompt positions"), "{wire}");

    let mut over_context = windowed_body(png, false);
    over_context["max_tokens"] = json!(22);
    let (status, wire) = post(router.clone(), over_context).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
    assert!(wire.contains("11 prompt positions"), "{wire}");

    let (status, wire) = post(router, windowed_body(png, true)).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    assert_eq!(wire.matches("data: [DONE]").count(), 1);
    let events = wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str::<Value>(data).unwrap())
        .collect::<Vec<_>>();
    assert!(events.iter().all(|event| event.get("error").is_none()));
    assert!(
        events
            .iter()
            .any(|event| event["usage"] == buffered["usage"])
    );
    assert_eq!(
        events
            .iter()
            .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
            .collect::<String>(),
        buffered["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
    );
}

#[tokio::test]
async fn native_windowed_chat_retires_stateless_image_kv_and_reports_a_real_cap() {
    let (_root, router) = windowed_image_app(11 * 192);
    let request = |image, max_tokens| {
        let mut request = windowed_body(image, false);
        request["max_tokens"] = json!(max_tokens);
        request
    };
    let check_success = |status, wire: String| {
        assert_eq!(status, StatusCode::OK, "{wire}");
        let value: Value = serde_json::from_str(&wire).unwrap();
        assert_eq!(value["usage"]["prompt_tokens"], 11);
        assert_eq!(value["usage"]["completion_tokens"], 1);
    };
    for _ in 0..2 {
        let (status, wire) = post(router.clone(), request(WINDOWED_PNG, 1)).await;
        check_success(status, wire);
    }

    let (status, wire) = post(router.clone(), request(WINDOWED_PNG, 2)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
    assert!(
        wire.contains("4416 bytes") && wire.contains("2112-byte Host KV limit"),
        "{wire}"
    );
    assert!(wire.contains("shorten the prompt or output"), "{wire}");

    let truncated = &WINDOWED_PNG[..WINDOWED_PNG.len() / 2];
    let (status, wire) = post(router.clone(), request(truncated, 1)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
    assert!(wire.contains("decode admitted image"), "{wire}");

    let (status, wire) = post(router, request(WINDOWED_PNG, 1)).await;
    check_success(status, wire);
}

#[tokio::test]
async fn native_windowed_images_are_not_admitted_by_responses_or_messages() {
    let (_root, router) = windowed_image_app(65536);
    let url = "unsupported://not-an-image";
    let responses = json!({"model":"paired","stream":true,"input":[{"role":"user","content":[{"type":"input_image","image_url":url}]}]});
    let messages = json!({"model":"paired","max_tokens":1,"stream":true,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":url}}]}]});
    for (route, request) in [
        ("/v1/responses", responses.clone()),
        ("/v1/responses/input_tokens", responses),
        ("/v1/messages", messages.clone()),
        ("/v1/messages/count_tokens", messages),
    ] {
        let (status, wire) = post_path(router.clone(), route, request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{route}: {wire}");
        assert!(
            wire.contains("only by /v1/chat/completions"),
            "{route}: {wire}"
        );
    }
}

#[tokio::test]
async fn native_windowed_chat_admits_one_choice_before_fetching_image() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    let (_root, router) = windowed_image_app(65536);
    let gets = Arc::new(AtomicUsize::new(0));
    let images = axum::Router::new()
        .route(
            "/image.png",
            axum::routing::get(
                |axum::extract::State(gets): axum::extract::State<Arc<AtomicUsize>>| async move {
                    gets.fetch_add(1, Ordering::Relaxed);
                    ([(header::CONTENT_TYPE, "image/png")], WINDOWED_PNG)
                },
            ),
        )
        .with_state(Arc::clone(&gets));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/image.png", listener.local_addr().unwrap());
    let (shutdown, stopped) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        axum::serve(listener, images)
            .with_graceful_shutdown(async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let request = |stream| {
        let mut request = windowed_body(WINDOWED_PNG, stream);
        request["messages"][0]["content"][1]["image_url"]["url"] = json!(url);
        request
    };
    for (field, stream) in [
        ("n", false),
        ("n", true),
        ("n_cmpl", false),
        ("n_cmpl", true),
    ] {
        let mut multiple = request(stream);
        multiple[field] = json!(2);
        let (status, wire) = post(router.clone(), multiple).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{field}, stream={stream}: {wire}"
        );
        assert!(wire.contains("set n or n_cmpl to 1"), "{wire}");
        assert_eq!(gets.load(Ordering::Relaxed), 0, "{field}, stream={stream}");
    }
    for (index, stream) in [false, true].into_iter().enumerate() {
        let mut single = request(stream);
        single["n"] = json!(1);
        let (status, wire) = post(router.clone(), single).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        if stream {
            assert_eq!(wire.matches("data: [DONE]").count(), 1, "{wire}");
        }
        assert_eq!(
            gets.load(Ordering::Relaxed),
            index + 1,
            "one GET per successful request"
        );
    }
    shutdown.send(()).unwrap();
    server.await.unwrap();
}

#[tokio::test]
async fn native_paired_image_http_uses_real_chunks_without_vocab_marker_and_streams_once() {
    for workers in [1, 2] {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("decoder");
        let mmproj = root.path().join("vision");
        let source = oracle::Fixture::new(4, vec![4, 4]).bare_container();
        std::fs::write(&path, &source).unwrap();
        let original = include_bytes!("../../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf");
        std::fs::write(&mmproj, original).unwrap();
        let router = app(AppState::load_with_config(
            &path,
            Some("paired".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::new(workers).unwrap(),
                engine_config: EngineConfig {
                    mmproj: Some(GgufSourceSelection::Discover(mmproj.clone())),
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
        let wide = include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
        let tall = include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/tall_odd.png");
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
        assert!(!prompt.contains("<__media_nxrt_"));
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
