//! Real Native acceptance of the alternate protocol event lifecycles.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use base64::Engine as _;
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ServerConfig, app};
use serde_json::{Value, json};
use std::time::Duration;
use tokio_stream::StreamExt;
use tower::ServiceExt;

#[derive(Clone, Copy, Debug)]
enum Protocol {
    Responses,
    Anthropic,
}
impl Protocol {
    fn path(self) -> &'static str {
        match self {
            Self::Responses => "/v1/responses",
            Self::Anthropic => "/v1/messages",
        }
    }
    fn body(self, tools: bool, required: bool) -> Value {
        let mut body = match self {
            Self::Responses => json!({"input":"hello","max_output_tokens":5,"temperature":0}),
            Self::Anthropic => {
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":5,"temperature":0})
            }
        };
        if tools {
            body["tools"] = match self {
                Self::Responses => {
                    json!([{"type":"function","name":"weather","parameters":{"type":"object"}},{"type":"function","name":"time","parameters":{"type":"object"}}])
                }
                Self::Anthropic => {
                    json!([{"name":"weather","input_schema":{"type":"object"}},{"name":"time","input_schema":{"type":"object"}}])
                }
            };
            body["tool_choice"] = match self {
                Self::Responses => json!(if required { "required" } else { "auto" }),
                Self::Anthropic => json!({"type":if required {"any"} else {"auto"}}),
            };
        }
        body
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Execution {
    Complete,
    Continue,
    FailAfterFirstToken,
    CombinedChannels,
}

fn textproto_blocks(kind: &str) -> regex::Regex {
    regex::Regex::new(&format!(r"(?ms)^  {kind} \{{\r?\n.*?^  \}}")).unwrap()
}

#[test]
fn textproto_block_matching_accepts_lf_and_crlf() {
    for newline in ["\n", "\r\n"] {
        for kind in ["node", "initializer", "value_info"] {
            let source = format!("graph {{{newline}  {kind} {{{newline}  }}{newline}}}{newline}");
            assert_eq!(
                textproto_blocks(kind).find_iter(&source).count(),
                1,
                "{kind} block with {newline:?} line endings"
            );
        }
    }
}

fn fixture(reasoning: bool) -> (tempfile::TempDir, axum::Router) {
    fixture_execution(reasoning, Execution::Complete)
}

fn fixture_execution(reasoning: bool, execution: Execution) -> (tempfile::TempDir, axum::Router) {
    let root = tempfile::tempdir().unwrap();
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-tool-call");
    for entry in std::fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), root.path().join(entry.file_name())).unwrap();
        }
    }
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    if reasoning {
        tokenizer["decoder"] =
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"}]});
    }
    if !reasoning {
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for id in [5, 15] {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(id))
                .unwrap()
                .0
                .clone();
            let canonical = old
                .replace("<tool_call>", "<tool_call>\n")
                .replace("</tool_call>", "\n</tool_call>");
            assert_eq!(vocab.remove(&old), Some(json!(id)));
            assert!(vocab.insert(canonical, json!(id)).is_none());
        }
    }
    if reasoning {
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for (id, text) in [
            (5, "consider"),
            (15, "[/reason]"),
            (7, "answer"),
            (28, "[reason]"),
        ] {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(id))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            let text = if execution == Execution::CombinedChannels && id == 5 {
                "consider[/reason]answer"
            } else {
                text
            };
            assert!(vocab.insert(text.into(), json!(id)).is_none());
        }
    }
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let config = if reasoning {
        json!({"chat_template":"{{ messages[-1].content }} <|assistant|> [reason]","response_template":{"start_anchor":"<|assistant|>","fields":{"reasoning_content":{"open":"[reason]","close":"[/reason]","content":"text"},"content":{"close":"<tool-eos>","content":"text"}}}})
    } else {
        json!({"chat_template":"{{ tools[0].function.name }} {{ messages[-1].content }} <|assistant|>"})
    };
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        config.to_string(),
    )
    .unwrap();
    // Independent analytical token transition oracle; the existing transformer,
    // KV updates and Native session still execute. No generated result is mocked.
    let path = root.path().join("model.onnx.textproto");
    let source = std::fs::read_to_string(&path).unwrap();
    assert_eq!(source.matches("output: \"logits\"").count(), 1);
    let source = source.replace("output: \"logits\"", "output: \"unused_original_logits\"");
    let mut values = String::new();
    for row in 0..32 {
        let target = if execution == Execution::Continue {
            5
        } else if execution == Execution::CombinedChannels {
            if row == 28 { 5 } else { 26 }
        } else if reasoning {
            match row {
                28 => 5,
                5 => 15,
                15 => 7,
                _ => 26,
            }
        } else {
            match row {
                4 => 5,
                5 => 15,
                _ => 26,
            }
        };
        for col in 0..32 {
            values.push_str(if col == target {
                " float_data: 14"
            } else if col == 26 {
                // The declared terminal is the unique fallback when a forced
                // tool grammar masks the second authored call. Other specials
                // can decode to no text, so a flat tie would test token-index
                // ordering rather than the analytical transition oracle.
                " float_data: 0"
            } else {
                " float_data: -14"
            });
        }
    }
    let head = format!(
        "  initializer {{name:\"alternate_transition\" dims:32 dims:32 data_type:1 {values}}}\n  node {{input:\"alternate_transition\" input:\"input_ids\" output:\"logits\" name:\"alternate_transition_head\" op_type:\"Gather\"}}\n"
    );
    let anchor = "  name: \"main_graph\"";
    assert_eq!(source.matches(anchor).count(), 1);
    let mut source = source.replacen(anchor, &format!("{head}{anchor}"), 1);
    if execution == Execution::Continue {
        // This is a bounded test-fixture expansion, derived from its declared
        // position lookup. Production model dimensions remain untouched.
        let node = textproto_blocks("node");
        let gather = node
            .find_iter(&source)
            .map(|m| m.as_str())
            .find(|n| n.contains("input: \"position_ids\"") && n.contains("op_type: \"Gather\""))
            .expect("fixture must declare a Gather node that consumes position_ids");
        let input = regex::Regex::new(r#"input: "([^"]+)""#).unwrap();
        let table = input.captures(gather).unwrap()[1].to_string();
        let blocks = textproto_blocks("initializer");
        let dims = regex::Regex::new(r"dims: (\d+)").unwrap();
        let raw = regex::Regex::new(r#"raw_data: "(.*)""#).unwrap();
        let mut context = None;
        source = blocks
            .replace_all(&source, |captures: &regex::Captures<'_>| {
                let block = &captures[0];
                if !block.contains(&format!("name: \"{table}\"")) {
                    return block.to_owned();
                }
                let rows = dims.captures(block).unwrap()[1].parse::<usize>().unwrap();
                let expanded = rows.checked_mul(2048).unwrap();
                assert!(expanded <= 65536);
                context = Some(expanded);
                let raw_capture = raw.captures(block).unwrap();
                let bytes = raw_capture.get(1).unwrap().as_str();
                assert!(bytes.len() * 2048 <= 16 * 1024 * 1024);
                let block = dims
                    .replacen(block, 1, format!("dims: {expanded}"))
                    .into_owned();
                raw.replace(
                    &block,
                    regex::NoExpand(&format!("raw_data: \"{}\"", bytes.repeat(2048))),
                )
                .into_owned()
            })
            .into_owned();
        let context = context.expect("fixture must declare its position initializer");
        let infos = textproto_blocks("value_info");
        let dim = regex::Regex::new(r"dim_value: \d+").unwrap();
        source = infos
            .replace_all(&source, |captures: &regex::Captures<'_>| {
                let block = &captures[0];
                if block.contains(&format!("name: \"{table}\"")) {
                    dim.replacen(block, 1, format!("dim_value: {context}"))
                        .into_owned()
                } else {
                    block.to_owned()
                }
            })
            .into_owned();
        let path = root.path().join("inference_metadata.yaml");
        let metadata = std::fs::read_to_string(&path).unwrap();
        let maximum = regex::Regex::new(r"max_sequence_length: \d+").unwrap();
        assert_eq!(maximum.find_iter(&metadata).count(), 1);
        let metadata = maximum.replace(&metadata, format!("max_sequence_length: {context}"));
        let mut metadata: serde_yaml::Value = serde_yaml::from_str(&metadata).unwrap();
        let capacity =
            &mut metadata["pipeline"]["workflow"]["inputs"]["package.sequence_capacity"]["default"];
        assert_eq!(
            capacity.as_u64(),
            Some((context / 2048) as u64),
            "fixture workflow capacity must match its original position table"
        );
        *capacity = serde_yaml::to_value(context).unwrap();
        std::fs::write(path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
    } else if execution == Execution::FailAfterFirstToken {
        // A real dynamic Gather bounds error: prefill does not contain the
        // generated 'consider' token (5); the subsequent decode does. This
        // exercises the Native session and driver error path, not an injected
        // transport error or fabricated stream.
        source = source.replace("output:\"logits\"", "output:\"alternate_guard_input\"");
        let guard = r#"  initializer {name:"alternate_error_token" data_type:7 int64_data:5}
  initializer {name:"alternate_error_zero" dims:1 data_type:1 float_data:0}
  initializer {name:"alternate_error_axis" dims:1 data_type:7 int64_data:-1}
  node {input:"input_ids" input:"alternate_error_token" output:"alternate_error_is_token" op_type:"Equal"}
  node {input:"alternate_error_is_token" output:"alternate_error_index" op_type:"Cast" attribute {name:"to" type:INT i:7}}
  node {input:"alternate_error_zero" input:"alternate_error_index" output:"alternate_error_value" name:"alternate_error_guard" op_type:"Gather"}
  node {input:"alternate_error_value" input:"alternate_error_axis" output:"alternate_error_broadcast" op_type:"Unsqueeze"}
  node {input:"alternate_guard_input" input:"alternate_error_broadcast" output:"logits" op_type:"Add"}
"#;
        source = source.replacen(anchor, &format!("{guard}{anchor}"), 1);
    }
    std::fs::write(path, source).unwrap();
    let state = AppState::load_with_config(
        root.path(),
        Some("alternate-native".into()),
        ServerConfig {
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            max_output_tokens: 32768,
            ..Default::default()
        },
    )
    .unwrap();
    (root, app(state))
}
async fn request(
    router: axum::Router,
    protocol: Protocol,
    body: Value,
) -> (StatusCode, String, String) {
    let response = router
        .oneshot(
            Request::post(protocol.path())
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (
        status,
        content_type,
        String::from_utf8(bytes.to_vec()).unwrap(),
    )
}
fn events_with_errors(wire: &str) -> Vec<Value> {
    let mut result = Vec::new();
    for frame in wire.split("\n\n") {
        let Some(data) = frame.lines().find_map(|line| line.strip_prefix("data: ")) else {
            continue;
        };
        let value: Value = serde_json::from_str(data).unwrap();
        let name = frame
            .lines()
            .find_map(|line| line.strip_prefix("event: "))
            .unwrap();
        assert_eq!(value["type"], name, "{frame}");
        result.push(value);
    }
    assert!(!result.is_empty(), "{wire}");
    result
}
fn events(wire: &str) -> Vec<Value> {
    let events = events_with_errors(wire);
    assert!(
        events.iter().all(|event| event["type"] != "error"),
        "{wire}"
    );
    events
}
fn kinds(events: &[Value]) -> Vec<&str> {
    events
        .iter()
        .map(|event| event["type"].as_str().unwrap())
        .collect()
}
fn check_usage(usage: &Value, expected: &Value) {
    assert_eq!(usage, expected);
    let input = usage["input_tokens"].as_u64().unwrap();
    let output = usage["output_tokens"].as_u64().unwrap();
    assert!(input > 0);
    assert!(output > 0);
    if let Some(total) = usage.get("total_tokens") {
        assert_eq!(total.as_u64(), input.checked_add(output));
    }
}
fn nonempty_id(value: &Value) -> &str {
    let id = value.as_str().expect("protocol ID must be a string");
    assert!(!id.is_empty(), "protocol ID must not be empty");
    id
}
/// Equality alone would accept two missing/null IDs. Bind each actual item to
/// its published output index, including interrupted and failed partial streams.
fn check_stream_identity(protocol: Protocol, events: &[Value]) {
    match protocol {
        Protocol::Responses => {
            assert_eq!(events[0]["type"], "response.created");
            assert_eq!(events[1]["type"], "response.in_progress");
            let response_id = nonempty_id(&events[0]["response"]["id"]);
            let mut items = std::collections::BTreeMap::<u64, &str>::new();
            for (sequence, event) in events.iter().enumerate() {
                assert_eq!(event["sequence_number"], sequence);
                if let Some(response) = event.get("response") {
                    assert_eq!(nonempty_id(&response["id"]), response_id);
                    if matches!(
                        event["type"].as_str(),
                        Some("response.completed" | "response.incomplete")
                    ) {
                        let output = response["output"].as_array().unwrap();
                        assert_eq!(output.len(), items.len());
                        for (index, item) in output.iter().enumerate() {
                            assert_eq!(
                                items.get(&(index as u64)).copied(),
                                Some(nonempty_id(&item["id"]))
                            );
                        }
                    }
                }
                if let Some(index) = event.get("output_index") {
                    let index = index.as_u64().unwrap();
                    let id = if let Some(item) = event.get("item") {
                        nonempty_id(&item["id"])
                    } else {
                        nonempty_id(&event["item_id"])
                    };
                    if event["type"] == "response.output_item.added" {
                        assert!(
                            !items.values().any(|previous| *previous == id),
                            "different output items reused ID {id}"
                        );
                        assert!(
                            items.insert(index, id).is_none(),
                            "output index {index} was added twice"
                        );
                    } else {
                        assert_eq!(items.get(&index).copied(), Some(id));
                    }
                }
            }
            assert_eq!(
                events
                    .iter()
                    .filter(|event| event["type"] == "response.created")
                    .count(),
                1
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|event| event["type"] == "response.in_progress")
                    .count(),
                1
            );
        }
        Protocol::Anthropic => {
            assert_eq!(events[0]["type"], "message_start");
            let message = &events[0]["message"];
            nonempty_id(&message["id"]);
            assert_eq!(message["type"], "message");
            assert_eq!(message["role"], "assistant");
            assert!(message["usage"]["input_tokens"].as_u64().unwrap() > 0);
            assert_eq!(message["usage"]["output_tokens"], 0);
            assert_eq!(
                events
                    .iter()
                    .filter(|event| event["type"] == "message_start")
                    .count(),
                1
            );
        }
    }
}
fn assert_actual_transport_timings(timings: &Value, usage: &Value) {
    assert!(timings.is_object(), "{timings}");
    assert_eq!(timings["predicted_n"], usage["output_tokens"]);
    assert_eq!(
        timings["prompt_n"].as_u64().unwrap() + timings["cache_n"].as_u64().unwrap(),
        usage["input_tokens"].as_u64().unwrap()
    );
    assert!(timings["prompt_ms"].as_f64().unwrap() >= 0.0);
    assert!(timings["predicted_ms"].as_f64().unwrap() > 0.0);
}

async fn tool_lifecycle(protocol: Protocol) {
    let (_root, router) = fixture(false);
    for required in [false, true] {
        // Required constrains one canonical call. Auto permits both authored
        // calls; do not confuse a valid single required call with parallel auto.
        let call_count = if required { 1 } else { 2 };
        // Independently observe actual selected IDs, including structural
        // endings and skipped specials that the final tool text cannot reveal.
        let oracle = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":5,"temperature":0,"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}},{"type":"function","function":{"name":"time","parameters":{"type":"object"}}}],"tool_choice":if required {"required"}else{"auto"},"logprobs":true,"top_logprobs":0});
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(oracle.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let selected: Value = serde_json::from_slice(&bytes).unwrap();
        let ids = selected["workflow_outputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|output| {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(output["payload"]["bytes"].as_str().unwrap())
                    .unwrap();
                i64::from_le_bytes(
                    bytes
                        .try_into()
                        .expect("one actual selected int64 per forward"),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            if required {
                vec![5, 26]
            } else {
                vec![5, 15, 26]
            },
            "{selected}"
        );
        assert_eq!(selected["usage"]["completion_tokens"], call_count + 1);
        let body = protocol.body(true, required);
        let (status, _, wire) = request(router.clone(), protocol, body.clone()).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{protocol:?} required={required}: {wire}"
        );
        let buffered: Value = serde_json::from_str(&wire).unwrap();
        // The transition head selects each complete call once, then EOS.
        // Required masks the second call; auto selects both before EOS.
        assert_eq!(
            buffered["usage"]["output_tokens"],
            call_count + 1,
            "{protocol:?} required={required}: {wire}"
        );
        if matches!(protocol, Protocol::Anthropic) {
            assert_actual_transport_timings(&buffered["timings"], &buffered["usage"]);
        } else {
            assert!(buffered.get("timings").is_none());
        }
        let mut body = body;
        body["stream"] = json!(true);
        body["timings_per_token"] = json!(true);
        let (status, content_type, wire) = request(router.clone(), protocol, body).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        assert!(content_type.starts_with("text/event-stream"));
        let events = events(&wire);
        check_stream_identity(protocol, &events);
        let terminal = events
            .iter()
            .find(|event| match protocol {
                Protocol::Responses => event["type"] == "response.completed",
                Protocol::Anthropic => event["type"] == "message_delta",
            })
            .unwrap();
        let usage = match protocol {
            Protocol::Responses => &terminal["response"]["usage"],
            Protocol::Anthropic => &terminal["usage"],
        };
        assert_actual_transport_timings(&terminal["timings"], usage);
        if matches!(protocol, Protocol::Responses) {
            assert!(terminal["response"].get("timings").is_none());
            let partial = events
                .iter()
                .filter(|event| {
                    event.get("timings").is_some() && event["type"] != "response.completed"
                })
                .collect::<Vec<_>>();
            assert_eq!(
                partial.len(),
                1,
                "one actual committed tool publication batch: {wire}"
            );
            assert_eq!(partial[0]["type"], "response.function_call_arguments.delta");
        } else {
            assert!(
                events
                    .iter()
                    .filter(|event| event["type"] != "message_delta")
                    .all(|event| event.get("timings").is_none())
            );
        }

        match protocol {
            Protocol::Responses => {
                assert_eq!(
                    kinds(&events),
                    if required {
                        vec![
                            "response.created",
                            "response.in_progress",
                            "response.output_item.added",
                            "response.function_call_arguments.delta",
                            "response.function_call_arguments.done",
                            "response.output_item.done",
                            "response.completed",
                        ]
                    } else {
                        vec![
                            "response.created",
                            "response.in_progress",
                            "response.output_item.added",
                            "response.function_call_arguments.delta",
                            "response.output_item.added",
                            "response.function_call_arguments.delta",
                            "response.function_call_arguments.done",
                            "response.output_item.done",
                            "response.function_call_arguments.done",
                            "response.output_item.done",
                            "response.completed",
                        ]
                    },
                    "{wire}"
                );
                for (index, event) in events.iter().enumerate() {
                    assert_eq!(event["sequence_number"], index);
                }
                let response = &events.last().unwrap()["response"];
                assert_eq!(response["id"], events[0]["response"]["id"]);
                assert_eq!(response["id"], events[1]["response"]["id"]);
                assert_eq!(response["output"], buffered["output"]);
                check_usage(&response["usage"], &buffered["usage"]);
                for (index, (id, name, args)) in [
                    ("call_weather", "weather", json!({"city":"Paris"})),
                    ("call_time", "time", json!({"timezone":"UTC"})),
                ]
                .into_iter()
                .take(call_count)
                .enumerate()
                {
                    let item = &response["output"][index];
                    assert_eq!(item["type"], "function_call");
                    assert_eq!(item["call_id"], id);
                    assert_eq!(item["name"], name);
                    assert_eq!(
                        serde_json::from_str::<Value>(item["arguments"].as_str().unwrap()).unwrap(),
                        args
                    );
                    let related: Vec<_> = events
                        .iter()
                        .filter(|event| event["output_index"].as_u64() == Some(index as u64))
                        .collect();
                    assert_eq!(related.len(), 4);
                    assert_eq!(related[0]["item"]["id"], item["id"]);
                    assert_eq!(related[1]["item_id"], item["id"]);
                    assert_eq!(related[2]["item_id"], item["id"]);
                    assert_eq!(related[1]["delta"], item["arguments"]);
                    assert_eq!(related[2]["arguments"], item["arguments"]);
                    assert_eq!(related[3]["item"], *item);
                }
            }
            Protocol::Anthropic => {
                assert_eq!(
                    kinds(&events),
                    if required {
                        vec![
                            "message_start",
                            "content_block_start",
                            "content_block_delta",
                            "content_block_stop",
                            "message_delta",
                            "message_stop",
                        ]
                    } else {
                        vec![
                            "message_start",
                            "content_block_start",
                            "content_block_delta",
                            "content_block_stop",
                            "content_block_start",
                            "content_block_delta",
                            "content_block_stop",
                            "message_delta",
                            "message_stop",
                        ]
                    },
                    "{wire}"
                );
                let terminal = 1 + call_count * 3;
                assert_eq!(events[terminal]["delta"]["stop_reason"], "tool_use");
                assert_eq!(buffered["stop_reason"], "tool_use");
                check_usage(&events[terminal]["usage"], &buffered["usage"]);
                assert_eq!(
                    events[0]["message"]["usage"]["input_tokens"],
                    buffered["usage"]["input_tokens"]
                );
                for (index, (id, name, args)) in [
                    ("call_weather", "weather", json!({"city":"Paris"})),
                    ("call_time", "time", json!({"timezone":"UTC"})),
                ]
                .into_iter()
                .take(call_count)
                .enumerate()
                {
                    let offset = 1 + index * 3;
                    for event in &events[offset..offset + 3] {
                        assert_eq!(event["index"], index);
                    }
                    let item = &events[offset]["content_block"];
                    assert_eq!(item["type"], "tool_use");
                    assert_eq!(item["id"], id);
                    assert_eq!(item["name"], name);
                    assert_eq!(events[offset + 1]["delta"]["type"], "input_json_delta");
                    assert_eq!(
                        serde_json::from_str::<Value>(
                            events[offset + 1]["delta"]["partial_json"]
                                .as_str()
                                .unwrap()
                        )
                        .unwrap(),
                        args
                    );
                    assert_eq!(buffered["content"][index]["input"], args);
                }
            }
        }
    }
}
#[tokio::test]
async fn native_responses_required_and_auto_tools_preserve_typed_lifecycle() {
    tool_lifecycle(Protocol::Responses).await;
}
#[tokio::test]
async fn native_anthropic_required_and_auto_tools_preserve_typed_lifecycle() {
    tool_lifecycle(Protocol::Anthropic).await;
}

async fn reasoning_lifecycle(protocol: Protocol) {
    let (_root, router) = fixture(true);
    let body = protocol.body(false, false);
    let (status, _, wire) = request(router.clone(), protocol, body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let buffered: Value = serde_json::from_str(&wire).unwrap();
    // Independent transition oracle: consider, close-reason, answer, EOS.
    assert_eq!(buffered["usage"]["output_tokens"], 4);
    let mut body = body;
    body["stream"] = json!(true);
    let (status, _, wire) = request(router.clone(), protocol, body).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let events = events(&wire);
    check_stream_identity(protocol, &events);
    match protocol {
        Protocol::Responses => {
            assert_eq!(
                kinds(&events),
                [
                    "response.created",
                    "response.in_progress",
                    "response.output_item.added",
                    "response.reasoning_summary_part.added",
                    "response.reasoning_summary_text.delta",
                    "response.output_item.added",
                    "response.content_part.added",
                    "response.output_text.delta",
                    "response.reasoning_summary_text.done",
                    "response.reasoning_summary_part.done",
                    "response.output_item.done",
                    "response.output_text.done",
                    "response.content_part.done",
                    "response.output_item.done",
                    "response.completed"
                ],
                "{wire}"
            );
            for (index, event) in events.iter().enumerate() {
                assert_eq!(event["sequence_number"], index);
            }
            let response = &events[14]["response"];
            assert_eq!(response["id"], events[0]["response"]["id"]);
            assert_eq!(response["id"], events[1]["response"]["id"]);
            assert_eq!(response["output"][0]["type"], "reasoning");
            assert_eq!(response["output"][0]["summary"][0]["text"], "consider");
            assert_eq!(response["output"][1]["content"][0]["text"], "answer");
            // IDs differ between independent generations; semantic content and
            // all within-stream IDs/indices must agree with their final item.
            assert_eq!(
                response["output"][0]["summary"],
                buffered["output"][0]["summary"]
            );
            assert_eq!(
                response["output"][1]["content"],
                buffered["output"][1]["content"]
            );
            check_usage(&response["usage"], &buffered["usage"]);
            for (index, add, delta, done, item_done) in [(0, 2, 4, 8, 10), (1, 5, 7, 11, 13)] {
                let item = &response["output"][index];
                assert_eq!(events[add]["item"]["id"], item["id"]);
                for position in [delta, done] {
                    assert_eq!(events[position]["item_id"], item["id"]);
                    assert_eq!(events[position]["output_index"], index);
                }
                assert_eq!(events[item_done]["item"], *item);
                assert_eq!(events[item_done]["output_index"], index);
            }
            assert_eq!(events[4]["delta"], "consider");
            assert_eq!(events[7]["delta"], "answer");
        }
        Protocol::Anthropic => {
            assert_eq!(
                kinds(&events),
                [
                    "message_start",
                    "content_block_start",
                    "content_block_delta",
                    "content_block_stop",
                    "content_block_start",
                    "content_block_delta",
                    "content_block_stop",
                    "message_delta",
                    "message_stop"
                ],
                "{wire}"
            );
            assert_eq!(events[1]["content_block"]["type"], "thinking");
            assert_eq!(
                events[2]["delta"],
                json!({"type":"thinking_delta","thinking":"consider"})
            );
            assert_eq!(events[4]["content_block"]["type"], "text");
            assert_eq!(
                events[5]["delta"],
                json!({"type":"text_delta","text":"answer"})
            );
            for event in &events[1..4] {
                assert_eq!(event["index"], 0);
            }
            for event in &events[4..7] {
                assert_eq!(event["index"], 1);
            }
            assert_eq!(
                buffered["content"],
                json!([{"type":"thinking","thinking":"consider"},{"type":"text","text":"answer"}])
            );
            assert_eq!(events[7]["delta"]["stop_reason"], "end_turn");
            check_usage(&events[7]["usage"], &buffered["usage"]);
            assert_eq!(
                events[0]["message"]["usage"]["input_tokens"],
                buffered["usage"]["input_tokens"]
            );
        }
    }
    // A deterministic invalid choice must remain a JSON admission error even
    // with stream=true; no created/block/terminal event can be published.
    let mut invalid = protocol.body(true, true);
    invalid["stream"] = json!(true);
    invalid["tool_choice"] = match protocol {
        Protocol::Responses => json!({"type":"function","name":"missing"}),
        Protocol::Anthropic => json!({"type":"tool","name":"missing"}),
    };
    let (status, content_type, wire) = request(router.clone(), protocol, invalid).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
    assert!(
        content_type.starts_with("application/json"),
        "{content_type}: {wire}"
    );
    let error: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("missing"),
        "{error}"
    );
    let (status, _, wire) = request(router, protocol, protocol.body(false, false)).await;
    assert_eq!(status, StatusCode::OK, "valid same-model retry: {wire}");
    let retry: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(retry["usage"], buffered["usage"]);
}
#[tokio::test]
async fn native_responses_reasoning_text_identity_and_invalid_choice_retry() {
    reasoning_lifecycle(Protocol::Responses).await;
}
#[tokio::test]
async fn native_anthropic_reasoning_text_identity_and_invalid_choice_retry() {
    reasoning_lifecycle(Protocol::Anthropic).await;
}

async fn active_turns(router: &axum::Router) -> u64 {
    let response = router
        .clone()
        .oneshot(Request::get("/v1/status").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    let status: Value = serde_json::from_slice(&bytes).unwrap();
    let workers = status["workers"].as_array().unwrap();
    assert!(!workers.is_empty(), "{status}");
    workers
        .iter()
        .map(|worker| worker["active_turns"].as_u64().unwrap())
        .sum()
}
async fn wait_for_idle(router: &axum::Router) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while active_turns(router).await != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("cancelled or failed Native producer did not release its worker within 10 seconds");
}
fn generation_delta(protocol: Protocol, events: &[Value]) -> bool {
    events.iter().any(|event| match protocol {
        Protocol::Responses => {
            event["type"] == "response.reasoning_summary_text.delta"
                && event["delta"]
                    .as_str()
                    .is_some_and(|text| text.contains("consider"))
        }
        Protocol::Anthropic => {
            event["type"] == "content_block_delta"
                && event["delta"]["thinking"]
                    .as_str()
                    .is_some_and(|text| text.contains("consider"))
        }
    })
}
fn assert_no_success_terminal(events: &[Value]) {
    for event in events {
        assert!(
            !matches!(
                event["type"].as_str(),
                Some(
                    "response.completed" | "response.incomplete" | "message_delta" | "message_stop"
                )
            ),
            "unexpected success/usage terminal after cancellation or failure: {events:?}"
        );
    }
}
async fn cancellation_lifecycle(protocol: Protocol) {
    let (_root, router) = fixture_execution(true, Execution::Continue);
    let mut body = protocol.body(false, false);
    body["stream"] = json!(true);
    body["timings_per_token"] = json!(true);
    body[match protocol {
        Protocol::Responses => "max_output_tokens",
        Protocol::Anthropic => "max_tokens",
    }] = json!(16384);
    let conversation = "alternate-cancel::native";
    let response = router
        .clone()
        .oneshot(
            Request::post(protocol.path())
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-conversation-id", conversation)
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut stream = response.into_body().into_data_stream();
    let mut bytes = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let next = stream
                .next()
                .await
                .expect("Native stream ended before a generated reasoning delta")
                .unwrap();
            bytes.extend_from_slice(&next);
            assert!(
                bytes.len() <= 1024 * 1024,
                "Native prefix exceeded the bounded test observation window"
            );
            let wire = String::from_utf8_lossy(&bytes);
            // Replay chunks preserve complete source SSE frames. Only parse
            // complete frames while waiting for the first real generated token.
            if let Some(end) = wire.rfind("\n\n") {
                let complete = &wire[..end + 2];
                if complete.lines().any(|line| line.starts_with("data: "))
                    && generation_delta(protocol, &events(complete))
                {
                    break;
                }
            }
        }
    })
    .await
    .expect("Native protocol did not publish a generated delta within 10 seconds");
    assert_eq!(
        active_turns(&router).await,
        1,
        "cancellation must interrupt a live Native producer, not a completed response"
    );
    let response = router
        .clone()
        .oneshot(
            Request::delete(format!("/v1/stream?conv_id={conversation}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(next) = stream.next().await {
            bytes.extend_from_slice(&next.unwrap());
            assert!(
                bytes.len() <= 1024 * 1024,
                "cancelled stream exceeded the bounded test observation window"
            );
        }
    })
    .await
    .expect("cancelled replay reader did not terminate within 10 seconds");
    let wire = String::from_utf8(bytes).unwrap();
    let observed = events(&wire);
    check_stream_identity(protocol, &observed);
    assert!(generation_delta(protocol, &observed), "{wire}");
    if matches!(protocol, Protocol::Responses) {
        assert!(
            observed.iter().any(
                |event| event["type"] == "response.reasoning_summary_text.delta"
                    && event["timings"]["predicted_n"]
                        .as_u64()
                        .is_some_and(|tokens| tokens > 0)
            ),
            "first live delta must carry its actual sample without waiting for another token: {wire}"
        );
    }

    assert_no_success_terminal(&observed);
    wait_for_idle(&router).await;
    let response = router
        .clone()
        .oneshot(
            Request::get(format!("/v1/stream?conv_id={conversation}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    // A new transaction on the same worker still completes exactly once.
    let mut body = protocol.body(false, false);
    body["stream"] = json!(true);
    body[match protocol {
        Protocol::Responses => "max_output_tokens",
        Protocol::Anthropic => "max_tokens",
    }] = json!(1);
    let (status, _, wire) = request(router, protocol, body).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let retry = events(&wire);
    check_stream_identity(protocol, &retry);
    let terminals = retry
        .iter()
        .filter(|event| match protocol {
            Protocol::Responses => matches!(
                event["type"].as_str(),
                Some("response.completed" | "response.incomplete")
            ),
            Protocol::Anthropic => event["type"] == "message_stop",
        })
        .count();
    assert_eq!(terminals, 1, "{wire}");
    match protocol {
        Protocol::Responses => assert_eq!(
            retry.last().unwrap()["type"],
            "response.incomplete",
            "{wire}"
        ),
        Protocol::Anthropic => {
            assert_eq!(retry.last().unwrap()["type"], "message_stop", "{wire}");
            assert_eq!(
                retry
                    .iter()
                    .filter(|event| event["type"] == "message_delta")
                    .count(),
                1,
                "{wire}"
            );
        }
    }
}
#[tokio::test]
async fn native_responses_live_cancel_releases_worker_without_success_terminal() {
    cancellation_lifecycle(Protocol::Responses).await;
}
#[tokio::test]
async fn native_anthropic_live_cancel_releases_worker_without_success_terminal() {
    cancellation_lifecycle(Protocol::Anthropic).await;
}

async fn runtime_failure_lifecycle(protocol: Protocol) {
    let (_root, router) = fixture_execution(true, Execution::FailAfterFirstToken);
    let mut body = protocol.body(false, false);
    body["stream"] = json!(true);
    let (status, content_type, wire) = request(router.clone(), protocol, body).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "the request must reach Native streaming execution: {wire}"
    );
    assert!(content_type.starts_with("text/event-stream"));
    let observed = events_with_errors(&wire);
    check_stream_identity(protocol, &observed);
    assert!(
        generation_delta(protocol, &observed),
        "the failure must follow actual Native output: {wire}"
    );
    assert_eq!(
        observed
            .iter()
            .filter(|event| event["type"] == "error")
            .count(),
        1,
        "{wire}"
    );
    let error = observed.last().unwrap();
    assert_eq!(error["type"], "error", "{wire}");
    let message = error["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("Gather")
            || message.contains("alternate_error_guard")
            || message.contains("index"),
        "runtime failure must retain actionable Native graph context: {error}"
    );
    assert_no_success_terminal(&observed);
    match protocol {
        Protocol::Responses => {
            assert_eq!(error["error"]["code"], 500);
            for (index, event) in observed.iter().enumerate() {
                assert_eq!(event["sequence_number"], index, "{wire}");
            }
        }
        Protocol::Anthropic => assert_eq!(error["error"]["type"], "api_error"),
    }
    wait_for_idle(&router).await;
    // One-token retry does not execute the deliberately invalid second step.
    let mut body = protocol.body(false, false);
    body[match protocol {
        Protocol::Responses => "max_output_tokens",
        Protocol::Anthropic => "max_tokens",
    }] = json!(1);
    let (status, _, wire) = request(router, protocol, body).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "valid same-worker retry after runtime failure: {wire}"
    );
    let retry: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(retry["usage"]["output_tokens"], 1);
}
#[tokio::test]
async fn native_responses_runtime_failure_publishes_one_error_without_success_terminal() {
    runtime_failure_lifecycle(Protocol::Responses).await;
}
#[tokio::test]
async fn native_anthropic_runtime_failure_publishes_one_error_without_success_terminal() {
    runtime_failure_lifecycle(Protocol::Anthropic).await;
}

#[tokio::test]
async fn native_responses_one_selected_token_measures_only_the_last_reasoning_and_text_delta() {
    let (_root, router) = fixture_execution(true, Execution::CombinedChannels);
    let protocol = Protocol::Responses;
    let body = protocol.body(false, false);
    let (status, _, wire) = request(router.clone(), protocol, body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let buffered: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(
        buffered["usage"]["output_tokens"], 2,
        "one combined token then the authored EOS"
    );
    assert_eq!(buffered["output"][0]["summary"][0]["text"], "consider");
    assert_eq!(buffered["output"][1]["content"][0]["text"], "answer");
    assert!(buffered.get("timings").is_none());
    let mut body = body;
    body["stream"] = json!(true);
    body["timings_per_token"] = json!(true);
    let (status, _, wire) = request(router, protocol, body).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let events = events(&wire);
    let reasoning = events
        .iter()
        .position(|event| event["type"] == "response.reasoning_summary_text.delta")
        .unwrap();
    let content = events
        .iter()
        .position(|event| event["type"] == "response.output_text.delta")
        .unwrap();
    let completed = events
        .iter()
        .position(|event| event["type"] == "response.completed")
        .unwrap();
    assert!(reasoning < content && content < completed);
    assert_eq!(events[reasoning]["delta"], "consider");
    assert!(
        events[reasoning].get("timings").is_none(),
        "the same token's earlier channel must not duplicate its measurement: {wire}"
    );
    assert_eq!(events[content]["delta"], "answer");
    assert_eq!(events[content]["timings"]["predicted_n"], 1);
    assert!(events[completed]["response"].get("timings").is_none());
    assert_actual_transport_timings(
        &events[completed]["timings"],
        &events[completed]["response"]["usage"],
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event.get("timings").is_some())
            .count(),
        2,
        "one actual token publication and one terminal, no timing-only or EOS-only event: {wire}"
    );
}
