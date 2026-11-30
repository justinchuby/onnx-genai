//! Ordered variable-image batches through actual Native HTTP, with one worker.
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

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows")
}
fn fixture_token(id: usize) -> String {
    let tokenizer: Value = serde_json::from_slice(
        &std::fs::read(fixtures().join("image_batch_decoder/tokenizer.json")).unwrap(),
    )
    .unwrap();
    let id = u64::try_from(id).unwrap();
    let words = tokenizer["model"]["vocab"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, value)| value.as_u64() == Some(id))
        .map(|(word, _)| word.clone())
        .collect::<Vec<_>>();
    assert_eq!(words.len(), 1, "fixture must uniquely spell token id {id}");
    words.into_iter().next().unwrap()
}

fn router() -> axum::Router {
    app(AppState::load_with_config(
        &fixtures().join("image_batch_decoder"),
        Some("ordered-images".into()),
        ServerConfig {
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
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
fn request(images: &[&[u8]], audio: &[u8], count: usize, stream: bool) -> Value {
    let mut content=images.iter().map(|image| json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}",STANDARD.encode(image))}})).collect::<Vec<_>>();
    content.push(
        json!({"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(audio)}}),
    );
    json!({"model":"ordered-images","id_slot":0,"messages":[{"role":"user","content":content}],"max_tokens":count,"temperature":0.0,"stream":stream,"stream_options":{"include_usage":true}})
}
async fn post(router: axum::Router, request: Value) -> (StatusCode, Vec<u8>) {
    post_to(router, "/v1/chat/completions", request).await
}
async fn post_to(router: axum::Router, path: &str, request: Value) -> (StatusCode, Vec<u8>) {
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
    (
        response.status(),
        to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap()
            .to_vec(),
    )
}
fn output(body: &[u8], count: usize, stream: bool) -> String {
    if !stream {
        let v: Value = serde_json::from_slice(body).unwrap();
        assert_eq!(v["usage"]["completion_tokens"], count, "{v}");
        let m = &v["choices"][0]["message"];
        return format!(
            "{}{}",
            m["reasoning_content"].as_str().unwrap_or(""),
            m["content"].as_str().unwrap_or("")
        )
        .trim()
        .into();
    }
    let wire = std::str::from_utf8(body).unwrap();
    assert_eq!(
        wire.lines().filter(|line| *line == "data: [DONE]").count(),
        1,
        "{wire}"
    );
    let mut result = String::new();
    let mut terminals = 0;
    let mut usage = 0;
    for data in wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
    {
        let v: Value = serde_json::from_str(data).unwrap();
        assert!(v.get("error").is_none(), "{wire}");
        if !v["usage"].is_null() {
            assert_eq!(v["usage"]["completion_tokens"], count, "{wire}");
            usage += 1;
        }
        for choice in v["choices"].as_array().into_iter().flatten() {
            result.push_str(choice["delta"]["reasoning_content"].as_str().unwrap_or(""));
            result.push_str(choice["delta"]["content"].as_str().unwrap_or(""));
            terminals += usize::from(!choice["finish_reason"].is_null());
        }
    }
    assert_eq!((terminals, usage), (1, 1), "{wire}");
    result.trim().into()
}
#[tokio::test]
async fn native_ordered_images_change_logits_for_each_file_and_order_buffered_and_sse() {
    let router = router();
    let black = std::fs::read(fixtures().join("decision_images/black.png")).unwrap();
    let white = std::fs::read(fixtures().join("decision_images/white.png")).unwrap();
    let silence = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap();
    let signal = (0..512)
        .map(|i| 0.5 * (i as f32 * 0.23).sin())
        .collect::<Vec<_>>();
    let signal = onnx_genai_preprocess::audio::encode_wav_f32(&signal, 16000, 1).unwrap();
    for stream in [false, true] {
        for n in [1, 2, 3] {
            for bits in 0..(1usize << n) {
                let images = (0..n)
                    .map(|i| {
                        if bits & (1 << i) == 0 {
                            black.as_slice()
                        } else {
                            white.as_slice()
                        }
                    })
                    .collect::<Vec<_>>();
                for (audio, offset) in [(&silence, 0), (&signal, 8)] {
                    let count = if n < 3 { 3 } else { 1 };
                    let expected = fixture_token(4 + bits + offset);
                    let (status, body) =
                        post(router.clone(), request(&images, audio, count, stream)).await;
                    assert_eq!(
                        status,
                        StatusCode::OK,
                        "n={n}, bits={bits}, stream={stream}: {}",
                        String::from_utf8_lossy(&body)
                    );
                    assert_eq!(
                        output(&body, count, stream),
                        vec![expected; count].join(" "),
                        "n={n}, bits={bits}, stream={stream}"
                    );
                }
            }
        }
    }
}
#[tokio::test]
async fn native_bad_second_image_refuses_before_sse_then_same_worker_retries() {
    let router = router();
    let black = std::fs::read(fixtures().join("decision_images/black.png")).unwrap();
    let white = std::fs::read(fixtures().join("decision_images/white.png")).unwrap();
    let silence = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap();
    let (status, body) = post(
        router.clone(),
        request(&[&black, b"invalid second image"], &silence, 3, true),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "{}",
        String::from_utf8_lossy(&body)
    );
    assert!(serde_json::from_slice::<Value>(&body).unwrap()["error"].is_object());
    assert!(!String::from_utf8_lossy(&body).contains("data: "));
    let (status, body) = post(router, request(&[&black, &white], &silence, 3, false)).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(output(&body, 3, false), vec![fixture_token(6); 3].join(" "));
}

#[tokio::test]
async fn native_ordered_image_count_aliases_match_real_expanded_inference_usage() {
    let router = router();
    let black = std::fs::read(fixtures().join("decision_images/black.png")).unwrap();
    let white = std::fs::read(fixtures().join("decision_images/white.png")).unwrap();
    let silence = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap();
    for images in [
        vec![black.as_slice()],
        vec![black.as_slice(), white.as_slice()],
        vec![white.as_slice(), black.as_slice(), white.as_slice()],
    ] {
        let request = request(&images, &silence, 1, false);
        let mut results = Vec::new();
        for path in [
            "/v1/chat/completions/input_tokens",
            "/chat/completions/input_tokens",
            "/v1/chat/completions",
        ] {
            let (status, body) = post_to(router.clone(), path, request.clone()).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&body)
            );
            results.push(serde_json::from_slice::<Value>(&body).unwrap());
        }
        let actual = &results[2]["usage"]["prompt_tokens"];
        assert_eq!(actual, 4 * images.len() + 2, "{results:?}");
        for result in &results[..2] {
            assert_eq!(&result["input_tokens"], actual, "{results:?}");
        }
    }
}

#[tokio::test]
async fn too_many_images_refuse_before_any_fetch_and_allow_valid_same_worker_retry() {
    let router = router();
    let black = std::fs::read(fixtures().join("decision_images/black.png")).unwrap();
    let silence = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap();
    let mut bad = request(&[&black], &silence, 1, true);
    // An invalid remote URL proves image-count admission happens before any
    // network fetch or codec handling; this request must not issue 1025 fetches.
    bad["messages"][0]["content"] = json!(
        (0..1025)
            .map(|_| json!({"type":"image_url","image_url":{"url":"invalid-before-fetch"}}))
            .collect::<Vec<_>>()
    );
    for path in [
        "/v1/chat/completions",
        "/v1/chat/completions/input_tokens",
        "/chat/completions/input_tokens",
    ] {
        let (status, body) = post_to(router.clone(), path, bad.clone()).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{path}: {}",
            String::from_utf8_lossy(&body)
        );
        let error: Value = serde_json::from_slice(&body).unwrap();
        let message = error["error"]["message"].as_str().unwrap();
        assert!(message.contains("1024"), "{path}: {error}");
        assert!(!String::from_utf8_lossy(&body).contains("data: "));
    }
    let (status, body) = post(router, request(&[&black], &silence, 1, false)).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(output(&body, 1, false), "hello");
}
