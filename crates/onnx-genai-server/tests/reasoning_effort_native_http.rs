//! Effort request/default precedence through real Native buffered/SSE consumers.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use onnx_genai_engine::{
    EngineConfig, EngineDecodeBackend, NativeDecodeDevice, ResourceLimit, ResourceLimits,
};
use onnx_genai_server::{AppState, ServerConfig, app};
use serde_json::{Value, json};
use tower::ServiceExt;
// Canonical shared source fixture contains unrelated scalar helpers.
#[allow(dead_code)]
mod source {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
    impl Fixture {
        pub fn effort_source(&self) -> Vec<u8> {
            let mut facts = self.bare_facts(128);
            let template = "{% if reasoning_effort == 'off' %}a b{% elif reasoning_effort == 'xhigh' %}a c b{% elif reasoning_effort is none %}a{% elif reasoning_effort in ['low', 'high'] %}c b{% else %}{{ raise_exception('this declared template supports off/low/high/xhigh; use its actual supported effort') }}{% endif %}";
            facts
                .iter_mut()
                .find(|fact| fact.0 == "tokenizer.chat_template")
                .unwrap()
                .2 = wire::string(template);
            wire::container(&facts, &self.wire)
        }
    }
}
fn router(path: &std::path::Path, default: Option<&str>) -> axum::Router {
    app(AppState::load_with_config(
        path,
        Some("effort".into()),
        ServerConfig {
            default_reasoning_effort: default
                .map(|value| serde_json::from_value(json!(value)).unwrap()),
            engine_config: EngineConfig {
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
    .unwrap())
}
async fn post(router: axum::Router, path: &str, body: Value) -> (StatusCode, String) {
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
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}
fn chat(effort: Option<Value>, stream: bool) -> Value {
    let mut body = json!({"model":"effort","messages":[{"role":"user","content":"a"}],"temperature":0,"max_tokens":1,"ignore_eos":true,"stream":stream,"stream_options":{"include_usage":true}});
    if let Some(effort) = effort {
        body["reasoning_effort"] = effort;
    }
    body
}
#[tokio::test]
async fn off_and_xhigh_native_chat_buffered_sse_use_exact_template_and_explicit_default_precedence()
{
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.gguf");
    let bytes = source::Fixture::new(4, vec![4, 4]).effort_source();
    std::fs::write(&path, &bytes).unwrap();
    let router = router(&path, Some("xhigh"));
    for (effort, expected, prompt) in [
        (Some(json!("off")), 2, "a b"),
        (Some(json!("xhigh")), 3, "a c b"),
        (None, 3, "a c b"),
        (Some(Value::Null), 3, "a c b"),
    ] {
        let (status, wire) = post(
            router.clone(),
            "/apply-template",
            chat(effort.clone(), false),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        assert_eq!(
            serde_json::from_str::<Value>(&wire).unwrap()["prompt"],
            prompt
        );
        for stream in [false, true] {
            let (status, wire) = post(
                router.clone(),
                "/v1/chat/completions",
                chat(effort.clone(), stream),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{wire}");
            if stream {
                assert_eq!(wire.matches("data: [DONE]").count(), 1);
                let events = wire
                    .lines()
                    .filter_map(|l| l.strip_prefix("data: "))
                    .filter(|s| *s != "[DONE]")
                    .map(|s| serde_json::from_str::<Value>(s).unwrap())
                    .collect::<Vec<_>>();
                assert!(events.iter().all(|event| event.get("error").is_none()));
                assert!(
                    events
                        .iter()
                        .any(|event| event["usage"]["prompt_tokens"] == expected
                            && event["usage"]["completion_tokens"] == 1),
                    "{wire}"
                );
            } else {
                let response: Value = serde_json::from_str(&wire).unwrap();
                assert_eq!(response["usage"]["prompt_tokens"], expected);
                assert_eq!(response["usage"]["completion_tokens"], 1);
            }
        }
    }
    for effort in ["none", "maximum", "medium"] {
        let (status, wire) = post(
            router.clone(),
            "/apply-template",
            chat(Some(json!(effort)), false),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "unsupported value must not be silently converted: {wire}"
        );
        if effort == "medium" {
            assert!(
                wire.contains("this declared template supports off/low/high/xhigh"),
                "{wire}"
            );
        }
    }
    let (status, wire) = post(
        router.clone(),
        "/v1/chat/completions",
        chat(Some(json!("off")), false),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "healthy retry: {wire}");
    let no_default = self::router(&path, None);
    let (status, wire) = post(no_default, "/apply-template", chat(None, false)).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    assert_eq!(
        serde_json::from_str::<Value>(&wire).unwrap()["prompt"],
        "a",
        "omitted None must not be treated as explicit off"
    );
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        1,
        "only original GGUF; no ONNX/disk spill"
    );
}
#[tokio::test]
async fn responses_effort_shared_native_consumer_preserves_off_xhigh_without_budget_remapping() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.gguf");
    std::fs::write(&path, source::Fixture::new(4, vec![4, 4]).effort_source()).unwrap();
    let router = router(&path, Some("xhigh"));
    for (effort, expected) in [("off", 2), ("xhigh", 3)] {
        let (status,wire)=post(router.clone(),"/v1/responses",json!({"model":"effort","input":"a","reasoning":{"effort":effort},"max_output_tokens":1,"temperature":0})).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let response: Value = serde_json::from_str(&wire).unwrap();
        assert_eq!(response["usage"]["input_tokens"], expected);
        assert_eq!(response["usage"]["output_tokens"], 1);
        let (status, wire) = post(
            router.clone(),
            "/v1/completions",
            json!({"model":"effort","prompt":"a","reasoning_effort":effort,"max_tokens":1}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "raw completion still has no template consumer: {wire}"
        );
    }
}
