//! Native template rendering of deferred definitions and harness-owned references.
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
    fixture_with_template(vision, true)
}
fn fixture_with_template(vision: bool, use_template: bool) -> (tempfile::TempDir, axum::Router) {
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
    let template = r#"{% if messages[-1].role != 'tool' or messages[-1].tool_call_id != 'call_known' or messages[-2].tool_calls[0].id != 'call_known' %}{{ raise_exception('tool history identity changed') }}{% endif %}{% if tools | length != 2 or tools[0].function.name != 'read' or tools[0].function.defer_loading | default(false) or tools[1].function.name != 'lookup' or not tools[1].function.defer_loading %}{{ raise_exception('deferred definition or flag precedence changed') }}{% endif %}{% set content = messages[-1].content %}{% if content is string %}{{ content }}{% else %}{% if content[0].type != 'text' or content[0].text != 'world' or content[1].type != 'tool_reference' or content[1].name != tools[1].function.name or content[-1].type != 'text' or content[-1].text != '' %}{{ raise_exception('typed reference order or definition association changed') }}{% endif %}{% for part in content %}{% if part.type == 'text' or part.type == 'media_marker' %}{{ part.text }}{% endif %}{% endfor %}{% endif %}"#;
    if use_template {
        std::fs::write(
            root.path().join("tokenizer_config.json"),
            json!({"chat_template":template}).to_string(),
        )
        .unwrap();
    } else {
        for file in ["tokenizer_config.json", "chat_template.jinja"] {
            let path = root.path().join(file);
            if path.exists() {
                std::fs::remove_file(path).unwrap();
            }
        }
    }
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

fn deferred_body(path: &str, references: bool, image: Option<&str>, stream: bool) -> Value {
    let mut value = body(path, image, stream);
    if path == "/v1/messages" {
        value["tools"] = json!([
            {"name":"read","input_schema":{"type":"object"},"defer_loading":false},
            {"name":"lookup","input_schema":{"type":"object"},"defer_loading":true}
        ]);
        if references {
            let parts = value["messages"][2]["content"][0]["content"]
                .as_array_mut()
                .unwrap();
            parts.insert(1, json!({"type":"tool_reference","tool_name":"lookup"}));
            parts.push(json!({"type":"text","text":""}));
            value["tool_choice"] = json!({"type":"none"});
        }
    } else if path == "/v1/responses" {
        assert!(
            !references,
            "Responses tool outputs accept input_text/input_image only"
        );
        value["tools"] = json!([
            {"type":"function","name":"read","parameters":{"type":"object"},"defer_loading":false},
            {"type":"function","name":"lookup","parameters":{"type":"object"},"defer_loading":true}
        ]);
    } else {
        value["tools"] = json!([
            {"type":"function","defer_loading":true,"function":{"name":"read","parameters":{"type":"object"},"defer_loading":false}},
            {"type":"function","defer_loading":true,"function":{"name":"lookup","parameters":{"type":"object"}}}
        ]);
        if references {
            let parts = value["messages"][2]["content"].as_array_mut().unwrap();
            parts.insert(1, json!({"type":"tool_reference","name":"lookup"}));
            parts.push(json!({"type":"text","text":""}));
            value["tool_choice"] = json!("none");
        }
    }
    if path == "/v1/chat/completions" && stream {
        value["stream_options"] = json!({"include_usage":true});
    }
    value
}
#[tokio::test]
async fn native_deferred_definitions_and_typed_references_preserve_media_ids_usage_and_streams() {
    for vision in [false, true] {
        let (_root, router) = fixture(vision);
        let image = vision.then(png);
        let image = image.as_deref();
        let path = "/v1/chat/completions";
        let (status, _, wire) =
            request(&router, path, deferred_body(path, false, image, false)).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let baseline: Value = serde_json::from_str(&wire).unwrap();
        for path in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
            let references = path != "/v1/responses";
            let (status, _, wire) =
                request(&router, path, deferred_body(path, references, image, false)).await;
            assert_eq!(status, StatusCode::OK, "{path}: {wire}");
            let value: Value = serde_json::from_str(&wire).unwrap();
            if path == "/v1/chat/completions" {
                assert_eq!(value["usage"], baseline["usage"]);
                assert_eq!(
                    value["choices"][0]["message"]["content"],
                    baseline["choices"][0]["message"]["content"]
                );
            } else {
                assert_eq!(
                    value["usage"]["input_tokens"],
                    baseline["usage"]["prompt_tokens"]
                );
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
            }
            let (status, kind, wire) =
                request(&router, path, deferred_body(path, references, image, true)).await;
            assert_eq!(status, StatusCode::OK, "{path}: {wire}");
            assert!(kind.starts_with("text/event-stream"), "{kind}: {wire}");
            assert!(!wire.contains("event: error"), "{wire}");
            if path == "/v1/chat/completions" {
                assert_eq!(
                    wire.lines().filter(|line| *line == "data: [DONE]").count(),
                    1,
                    "{wire}"
                );
                let records: Vec<Value> = wire
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|data| *data != "[DONE]")
                    .map(|data| serde_json::from_str(data).unwrap())
                    .collect();
                let streamed: String = records
                    .iter()
                    .filter_map(|record| record["choices"][0]["delta"]["content"].as_str())
                    .collect();
                let usages: Vec<_> = records
                    .iter()
                    .filter_map(|record| record.get("usage").filter(|usage| !usage.is_null()))
                    .collect();
                assert_eq!(usages, vec![&value["usage"]], "{wire}");
                assert_eq!(
                    streamed,
                    value["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap_or_default()
                );
            } else {
                check_stream(path, &wire, &value);
            }
        }
    }
}
#[tokio::test]
async fn native_invalid_deferred_flags_and_unknown_references_refuse_before_sse_then_retry() {
    let (_root, router) = fixture(false);
    for path in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
        let references = path != "/v1/responses";
        for invalid in [json!(null), json!(1), json!("true"), json!([]), json!({})] {
            let mut value = deferred_body(path, references, None, true);
            if path == "/v1/chat/completions" {
                value["tools"][1]["function"]["defer_loading"] = invalid;
            } else {
                value["tools"][1]["defer_loading"] = invalid;
            }
            let (status, kind, wire) = request(&router, path, value).await;
            assert!(status.is_client_error(), "{path}: {status}: {wire}");
            assert!(kind.starts_with("application/json"), "{kind}: {wire}");
            assert!(wire.contains("defer_loading"), "{wire}");
        }
        if references {
            for name in ["undeclared".to_string(), String::new(), "é".repeat(129)] {
                let mut value = deferred_body(path, true, None, true);
                if path == "/v1/messages" {
                    value["messages"][2]["content"][0]["content"][1]["tool_name"] = json!(name);
                } else {
                    value["messages"][2]["content"][1]["name"] = json!(name);
                }
                let (status, kind, wire) = request(&router, path, value).await;
                assert!(status.is_client_error(), "{path}: {wire}");
                assert!(kind.starts_with("application/json"), "{kind}: {wire}");
                assert!(
                    wire.contains("tool_reference.name") && wire.contains("request.tools"),
                    "{wire}"
                );
            }
        }
        let (status, _, wire) =
            request(&router, path, deferred_body(path, references, None, false)).await;
        assert_eq!(status, StatusCode::OK, "retry {path}: {wire}");
    }
}

#[tokio::test]
async fn native_tool_references_refuse_plain_prompts_and_partial_assistant_prefixes_without_poisoning_retry()
 {
    let path = "/v1/chat/completions";
    let (_root, router) = fixture_with_template(false, false);
    let (status, kind, wire) = request(&router, path, deferred_body(path, true, None, true)).await;
    assert!(status.is_client_error(), "{status}: {wire}");
    assert!(kind.starts_with("application/json"), "{kind}: {wire}");
    assert!(
        wire.contains("tool_reference") && wire.contains("template"),
        "{wire}"
    );
    let (status, _, wire) = request(
        &router,
        path,
        json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1,"temperature":0}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "plain retry: {wire}");

    let (_root, router) = fixture(false);
    let mut value = deferred_body(path, true, None, true);
    value["messages"].as_array_mut().unwrap().push(json!({"role":"assistant","content":[{"type":"text","text":"prefix"},{"type":"tool_reference","name":"lookup"}]}));
    value["continue_final_message"] = json!(true);
    let (status, kind, wire) = request(&router, path, value).await;
    assert!(status.is_client_error(), "{status}: {wire}");
    assert!(kind.starts_with("application/json"), "{kind}: {wire}");
    assert!(
        wire.contains("continue_final_message") && wire.contains("tool_reference"),
        "{wire}"
    );
    let (status, _, wire) = request(&router, path, deferred_body(path, true, None, false)).await;
    assert_eq!(status, StatusCode::OK, "typed retry: {wire}");
}
