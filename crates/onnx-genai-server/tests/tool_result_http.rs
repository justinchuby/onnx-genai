//! Real Native media handling for external harness tool-result content.
#![cfg(feature = "native-backend")]
#[path = "support/tool_fixture.rs"]
mod tool_fixture;
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use base64::Engine as _;
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ServerConfig, app};
use serde_json::{Value, json};
use std::path::Path;
use tower::ServiceExt;

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}
fn fixture(vision: bool) -> (tempfile::TempDir, axum::Router) {
    let root = tempfile::tempdir().unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    copy_tree(
        &fixtures.join(if vision {
            "onnx_genai_workflows/vlm"
        } else {
            "tiny-llm"
        }),
        root.path(),
    );
    std::fs::copy(
        fixtures.join("tiny-llm/tokenizer.json"),
        root.path().join("tokenizer.json"),
    )
    .unwrap();
    if vision {
        let path = root.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        tokenizer["added_tokens"] = json!([{"id":31,"content":"tok31","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    }
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: Value = serde_yaml::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    if vision {
        metadata["package"]["tokenizer"]["special_tokens"]["image_token_id"] = json!(31);
    }
    // Tool history is admitted only under an explicit package protocol. This
    // fixture supplies that contract; production must never infer one.
    metadata["package"]["tokenizer"]["special_tokens"]["eos_token_id"] = json!([3]);
    metadata["schema_version"] = serde_json::json!("v1");
    metadata["package"]["tool_protocol"] = json!({"identity":"tagged-json","version":"v1"});
    tool_fixture::complete_tokenizer(root.path(), &mut metadata);
    std::fs::write(path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
    // Assert source IDs before rendering, without inflating the tiny prompt.
    let template = "{% if messages[-1].role != 'tool' or messages[-1].tool_call_id != 'call_known' %}{{ raise_exception('tool result lost its original call ID') }}{% endif %}{% if messages[-2].tool_calls[0].id != 'call_known' %}{{ raise_exception('assistant call identity changed') }}{% endif %}{{ messages[-1].content }}";
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        json!({"chat_template":template}).to_string(),
    )
    .unwrap();
    let state = AppState::load_with_config(
        root.path(),
        Some("tool-result-native".into()),
        ServerConfig {
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    (root, app(state))
}
fn png() -> String {
    let image = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
        1,
        1,
        image::Rgb([64, 128, 255]),
    ));
    let mut bytes = std::io::Cursor::new(Vec::new());
    image.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes.into_inner())
    )
}
fn history() -> Value {
    json!([
        {"role":"user","content":"hello"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"call_known","type":"function","function":{"name":"read","arguments":"{}"}}]}
    ])
}
fn body(path: &str, image: Option<&str>, stream: bool) -> Value {
    let mut messages = history().as_array().unwrap().clone();
    match path {
        "/v1/responses" => {
            let mut content = vec![json!({"type":"input_text","text":"world"})];
            if let Some(url) = image {
                content.push(json!({"type":"input_image","image_url":url}));
            }
            json!({"input":[messages[0],{"type":"function_call","call_id":"call_known","name":"read","arguments":"{}"},{"type":"function_call_output","call_id":"call_known","output":content}],"max_output_tokens":1,"temperature":0,"stream":stream})
        }
        "/v1/messages" => {
            let mut content = vec![json!({"type":"text","text":"world"})];
            if let Some(url) = image {
                content.push(json!({"type":"image","source":{"type":"url","url":url}}));
            }
            json!({"messages":[messages[0],{"role":"assistant","content":[{"type":"tool_use","id":"call_known","name":"read","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_known","content":content}]}],"max_tokens":1,"temperature":0,"stream":stream})
        }
        _ => {
            let mut content = vec![json!({"type":"text","text":"world"})];
            if let Some(url) = image {
                content.push(json!({"type":"image_url","image_url":{"url":url}}));
            }
            messages.push(json!({"role":"tool","tool_call_id":"call_known","content":content}));
            json!({"messages":messages,"max_tokens":1,"temperature":0,"stream":stream})
        }
    }
}
async fn request(router: &axum::Router, path: &str, body: Value) -> (StatusCode, String, String) {
    let response = router
        .clone()
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let content_type = response
        .headers()
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let text = String::from_utf8(
        to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    (status, content_type, text)
}
fn events(wire: &str) -> Vec<Value> {
    wire.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}
fn buffered_text(path: &str, value: &Value) -> String {
    if path == "/v1/responses" {
        value["output"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "message")
            .flat_map(|item| item["content"].as_array().unwrap())
            .filter_map(|part| part["text"].as_str())
            .collect()
    } else {
        value["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect()
    }
}
fn check_stream(path: &str, wire: &str, buffered: &Value) {
    let records = events(wire);
    assert!(!records.is_empty());
    assert!(
        !records.iter().any(|record| record["type"] == "error"),
        "{wire}"
    );
    let mut text = String::new();
    if path == "/v1/responses" {
        let terminal = if buffered["status"] == "incomplete" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        let final_records: Vec<_> = records
            .iter()
            .filter(|record| record["type"] == terminal)
            .collect();
        assert_eq!(final_records.len(), 1, "{wire}");
        assert_eq!(final_records[0]["response"]["usage"], buffered["usage"]);
        assert_eq!(
            buffered_text(path, &final_records[0]["response"]),
            buffered_text(path, buffered)
        );
        for record in &records {
            if record["type"] == "response.output_text.delta" {
                text.push_str(record["delta"].as_str().unwrap());
            }
        }
    } else {
        assert_eq!(
            records
                .iter()
                .filter(|record| record["type"] == "message_stop")
                .count(),
            1,
            "{wire}"
        );
        let final_records: Vec<_> = records
            .iter()
            .filter(|record| record["type"] == "message_delta")
            .collect();
        assert_eq!(final_records.len(), 1, "{wire}");
        assert_eq!(final_records[0]["usage"], buffered["usage"]);
        assert_eq!(
            final_records[0]["delta"]["stop_reason"],
            buffered["stop_reason"]
        );
        for record in &records {
            if record["type"] == "content_block_delta" && record["delta"]["type"] == "text_delta" {
                text.push_str(record["delta"]["text"].as_str().unwrap());
            }
        }
    }
    assert_eq!(text, buffered_text(path, buffered));
}
#[tokio::test]
async fn native_tool_result_images_match_chat_media_usage_and_survive_buffered_sse() {
    let (_root, router) = fixture(true);
    let image = png();
    let (status, _, text) = request(
        &router,
        "/v1/chat/completions",
        body("/v1/chat/completions", Some(&image), false),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let baseline: Value = serde_json::from_str(&text).unwrap();
    let prompt = baseline["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt >= 4);
    for path in ["/v1/responses", "/v1/messages"] {
        let (status, _, text) = request(&router, path, body(path, Some(&image), false)).await;
        assert_eq!(status, StatusCode::OK, "{path}: {text}");
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["usage"]["input_tokens"], prompt, "{path}: {value}");
        assert_eq!(
            value["usage"]["output_tokens"],
            baseline["usage"]["completion_tokens"]
        );
        assert_eq!(
            buffered_text(path, &value),
            baseline["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or_default()
        );
        let (status, kind, text) = request(&router, path, body(path, Some(&image), true)).await;
        assert_eq!(status, StatusCode::OK, "{path}: {text}");
        assert!(kind.starts_with("text/event-stream"));
        assert!(!text.contains("event: error"), "{path}: {text}");
        check_stream(path, &text, &value);
        // Invalid image bytes must enter the media path, not silently disappear.
        let (status, _, text) = request(
            &router,
            path,
            body(path, Some("data:image/png;base64,YQ=="), true),
        )
        .await;
        assert!(
            status.is_client_error() || status.is_server_error(),
            "{path}: {text}"
        );
        let (status, _, text) = request(&router, path, body(path, Some(&image), false)).await;
        assert_eq!(status, StatusCode::OK, "retry {path}: {text}");
    }
}
#[tokio::test]
async fn native_text_only_tool_result_images_refuse_before_sse_and_text_retry_keeps_identity() {
    let (_root, router) = fixture(false);
    let image = png();
    for path in ["/v1/responses", "/v1/messages"] {
        let (status, kind, text) = request(&router, path, body(path, Some(&image), true)).await;
        assert!(
            status.is_client_error() || status.is_server_error(),
            "{path}: {text}"
        );
        assert!(kind.starts_with("application/json"), "{kind}: {text}");
        assert!(text.to_lowercase().contains("image"), "{text}");
        for stream in [false, true] {
            let (status, kind, text) = request(&router, path, body(path, None, stream)).await;
            assert_eq!(status, StatusCode::OK, "{path}: {text}");
            if stream {
                assert!(kind.starts_with("text/event-stream"));
                assert!(!text.contains("event: error"), "{text}");
            }
        }
    }
}
