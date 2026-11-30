//! Native multipart ASR role/layout and language regression, no model-name dispatch.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use std::{
    num::NonZeroUsize,
    path::{Path, PathBuf},
};
use tower::ServiceExt;
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/transcription_role_layout")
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
fn router(path: &Path, config: ServerConfig) -> axum::Router {
    app(AppState::load_with_config(path, Some("plain-model".into()), config).unwrap())
}
fn wav(amplitude: f32) -> Vec<u8> {
    let samples = (0..256)
        .map(|i| amplitude * (i as f32 * 0.23).sin())
        .collect::<Vec<_>>();
    onnx_genai_preprocess::audio::encode_wav_f32(&samples, 8000, 1).unwrap()
}
async fn send(router: axum::Router, bytes: &[u8], fields: &[(&str, &str)]) -> (StatusCode, String) {
    let boundary = "asr-role-fixture";
    let mut body = Vec::new();
    for (field, value) in [("model", "plain-model"), ("max_tokens", "3")]
        .iter()
        .chain(fields)
    {
        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"\r\n\r\n{value}\r\n").as_bytes());
    }
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}
fn parsed_success(body: &str, text: &str, prompt_tokens: usize) -> Value {
    let result: Value = serde_json::from_str(body).unwrap();
    assert_eq!(result["text"], text, "{result}");
    assert_eq!(result["usage"]["input_tokens"], prompt_tokens, "{result}");
    assert_eq!(result["usage"]["output_tokens"], 3, "{result}");
    assert_eq!(
        result["usage"]["total_tokens"],
        prompt_tokens + 3,
        "{result}"
    );
    result
}
fn parsed_sse(body: &str, expected: &Value) {
    let frames = body
        .lines()
        .filter_map(|s| s.strip_prefix("data: "))
        .collect::<Vec<_>>();
    assert_eq!(
        frames.iter().filter(|s| **s == "[DONE]").count(),
        1,
        "{body}"
    );
    assert_eq!(frames.last(), Some(&"[DONE]"), "{body}");
    let events = frames[..frames.len() - 1]
        .iter()
        .map(|s| serde_json::from_str::<Value>(s).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(events.last(), Some(expected), "{body}");
    assert_eq!(
        events.iter().filter(|e| !e["usage"].is_null()).count(),
        1,
        "{body}"
    );
    assert!(events.iter().all(|e| e.get("error").is_none()), "{body}");
    let deltas = events
        .iter()
        .filter_map(|e| e["delta"].as_str())
        .collect::<String>();
    assert_eq!(deltas, expected["text"].as_str().unwrap(), "{body}");
    for marker in [
        "tok16", "tok17", "tok18", "tok19", "tok20", "tok21", "tok22", "tok31",
    ] {
        assert!(!body.contains(marker), "{body}");
    }
}
fn package(change: impl FnOnce(&mut Value)) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for name in [
        "inference_metadata.yaml",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.onnx.textproto",
    ] {
        std::fs::copy(root().join(name), dir.path().join(name)).unwrap();
    }
    let mut declaration: Value =
        serde_json::from_slice(&std::fs::read(root().join("transcription_config.json")).unwrap())
            .unwrap();
    change(&mut declaration);
    std::fs::write(
        dir.path().join("transcription_config.json"),
        serde_json::to_vec_pretty(&declaration).unwrap(),
    )
    .unwrap();
    dir
}
#[tokio::test]
async fn native_asr_multipart_optional_system_context_is_audio_only_and_language_is_not_appended() {
    let router = router(&root(), config());
    for (amplitude, context, tokens, text) in [
        (0.0, None, 3, "world"),
        (0.0, Some(""), 3, "world"),
        (0.0, Some("tok31"), 6, "hello"),
        (0.0, Some("tok30"), 6, "world"),
        (0.0, Some("tok31 tok30"), 7, "hello"),
        (0.5, None, 3, "hello"),
        (0.5, Some(""), 3, "hello"),
        (0.5, Some("tok31"), 6, "world"),
        (0.5, Some("tok30"), 6, "hello"),
        (0.5, Some("tok31 tok30"), 7, "world"),
    ] {
        let bytes = wav(amplitude);
        for language in [None, Some("ja"), Some("en"), Some("not-a-token")] {
            let mut fields = Vec::new();
            if let Some(context) = context {
                fields.push(("prompt", context));
            }
            if let Some(language) = language {
                fields.push(("language", language));
            }
            let (status, body) = send(router.clone(), &bytes, &fields).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let expected = parsed_success(&body, text, tokens);
            fields.push(("stream", "true"));
            let (status, body) = send(router.clone(), &bytes, &fields).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            parsed_sse(&body, &expected);
        }
    }
}
#[tokio::test]
async fn native_asr_authored_same_token_context_in_user_changes_inference_not_just_rendered_text() {
    let bytes = wav(0.0);
    let good = router(&root(), config());
    let (status, body) = send(good, &bytes, &[("prompt", "tok31"), ("language", "ja")]).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    parsed_success(&body, "hello", 6);
    // Keep exactly the same six IDs, moving31 across the declared role boundary.
    // A commutative prompt-mean head would emit the same result; this head must not.
    for template in [
        "tok18 tok19 tok20 {{ prompt }} tok21 tok22",
        "tok18 tok19 tok20 tok21 {{ prompt }} tok22",
    ] {
        let package = package(|d| d["prompt_template"] = json!(template));
        let bad = router(package.path(), config());
        let (status, body) = send(
            bad.clone(),
            &bytes,
            &[("prompt", "tok31"), ("language", "ja")],
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let expected = parsed_success(&body, "jumps", 6);
        let (status, body) = send(
            bad,
            &bytes,
            &[("prompt", "tok31"), ("language", "ja"), ("stream", "true")],
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        parsed_sse(&body, &expected);
    }
}
#[tokio::test]
async fn native_asr_role_layout_prompt_limits_and_declared_conditioning_fail_before_sse_and_retry()
{
    let bytes = wav(0.0);
    for config in [
        ServerConfig {
            max_transcription_input_tokens: NonZeroUsize::new(5).unwrap(),
            ..config()
        },
        ServerConfig {
            max_transcription_prompt_bytes: NonZeroUsize::new(23).unwrap(),
            ..config()
        },
    ] {
        let router = router(&root(), config);
        let (status, body) = send(
            router.clone(),
            &bytes,
            &[("prompt", "tok31"), ("language", "ja"), ("stream", "true")],
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body.contains("transcription") && !body.contains("data:"),
            "{body}"
        );
        let (status, body) = send(router, &bytes, &[("language", "ja")]).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        parsed_success(&body, "world", 3);
    }
    for (field, value, conditioning) in [
        (
            "languages",
            json!({"kind":"unsupported"}),
            ("language", "ja"),
        ),
        ("prompt_conditioning", json!(false), ("prompt", "tok31")),
    ] {
        let package = package(|d| d[field] = value);
        let router = router(package.path(), config());
        let (status, body) =
            send(router.clone(), &bytes, &[conditioning, ("stream", "true")]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body.contains("conditioning") && !body.contains("data:"),
            "{body}"
        );
        let (status, body) = send(router, &bytes, &[]).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        parsed_success(&body, "world", 3);
    }
}
