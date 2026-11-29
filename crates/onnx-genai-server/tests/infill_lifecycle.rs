#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ServerConfig, app};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};
use tokio_stream::StreamExt;
use tower::ServiceExt;
const TEMPLATE: &str =
    "{% for file in input_extra %}{{ file.filename }} {{ file.text }} {% endfor %}";
fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm")
}
fn copy_tree(source: &Path, destination: &Path) {
    std::fs::create_dir_all(destination).unwrap();
    for entry in std::fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        let target = destination.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target)
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}
fn expected_prompt(order: &str, reversed: bool) -> String {
    let files = if reversed {
        "beta world alpha hello "
    } else {
        "alpha hello beta world "
    };
    let frame = match order {
        "psm" => "<CTX_PRE>hello<CTX_SUF>world<CTX_MID>",
        "spm" => "<CTX_SUF>world<CTX_PRE>hello<CTX_MID>",
        _ => panic!("test order"),
    };
    format!("{files}{frame}")
}
// Locate the table through the actual position_ids Gather edge, rather than
// assuming an architecture-specific initializer name or embedding width.
fn expand_position_table(mut graph: String, old_capacity: usize, capacity: usize) -> String {
    let gather = graph
        .split("\n  node {")
        .skip(1)
        .map(|block| block.split("\n  }").next().unwrap())
        .find(|block| {
            block.contains("input: \"position_ids\"") && block.contains("op_type: \"Gather\"")
        })
        .expect("fixture must consume position_ids through a real Gather");
    let table = gather
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("input: \"")
                .and_then(|name| name.strip_suffix('"'))
        })
        .unwrap()
        .to_owned();
    let block = graph
        .split("\n  initializer {")
        .skip(1)
        .map(|block| block.split("\n  }").next().unwrap())
        .find(|block| block.contains(&format!("name: \"{table}\"")))
        .unwrap()
        .to_owned();
    let dims: Vec<usize> = block
        .lines()
        .filter_map(|line| {
            line.trim()
                .strip_prefix("dims: ")
                .map(|value| value.parse().unwrap())
        })
        .collect();
    assert_eq!(dims.len(), 2, "position Gather table must be a matrix");
    assert_eq!(
        dims[0], old_capacity,
        "physical position rows must match original metadata and workflow capacity"
    );
    assert!(capacity > old_capacity);
    assert!(
        block.contains("data_type: 1"),
        "fixture position table must be float32"
    );
    let raw_line = block
        .lines()
        .find(|line| line.trim().starts_with("raw_data: "))
        .unwrap();
    let raw = raw_line
        .trim()
        .strip_prefix("raw_data: \"")
        .unwrap()
        .strip_suffix('"')
        .unwrap();
    // Count protobuf C-escaped bytes without interpreting text as UTF-8 values.
    let bytes = raw.as_bytes();
    let mut index = 0;
    let mut count = 0;
    while index < bytes.len() {
        if bytes[index] == b'\\' {
            index += 1;
            assert!(index < bytes.len());
            if (b'0'..=b'7').contains(&bytes[index]) {
                let mut digits = 0;
                while index < bytes.len() && digits < 3 && (b'0'..=b'7').contains(&bytes[index]) {
                    index += 1;
                    digits += 1;
                }
            } else if bytes[index] == b'x' {
                index += 1;
                let start = index;
                while index < bytes.len() && index - start < 2 && bytes[index].is_ascii_hexdigit() {
                    index += 1;
                }
                assert!(index > start);
            } else {
                index += 1;
            }
        } else {
            assert!(bytes[index].is_ascii());
            index += 1;
        }
        count += 1;
    }
    assert_eq!(count, dims[0] * dims[1] * std::mem::size_of::<f32>());
    let padding = "\\000".repeat((capacity - old_capacity) * dims[1] * std::mem::size_of::<f32>());
    let expanded = block
        .replacen(
            &format!("dims: {}", dims[0]),
            &format!("dims: {capacity}"),
            1,
        )
        .replace(raw_line, &format!("    raw_data: \"{raw}{padding}\""));
    graph = graph.replacen(&block, &expanded, 1);
    let shape = graph
        .split("\n  value_info {")
        .skip(1)
        .map(|block| block.split("\n  }\n").next().unwrap())
        .find(|block| block.contains(&format!("name: \"{table}\"")))
        .unwrap()
        .to_owned();
    let shape_dims: Vec<usize> = shape
        .lines()
        .filter_map(|line| {
            line.trim()
                .strip_prefix("dim_value: ")
                .map(|value| value.parse().unwrap())
        })
        .collect();
    assert_eq!(
        shape_dims, dims,
        "position value_info must match original physical table"
    );
    graph.replacen(
        &shape,
        &shape.replacen(
            &format!("dim_value: {}", dims[0]),
            &format!("dim_value: {capacity}"),
            1,
        ),
        1,
    )
}
fn package(order: &str) -> tempfile::TempDir {
    let package = tempfile::tempdir().unwrap();
    copy_tree(&fixture_dir(), package.path());
    let path = package.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for (id, spelling, special) in [
        (16, "alpha", false),
        (17, "beta", false),
        (20, "<CTX_PRE>", true),
        (21, "<CTX_SUF>", true),
        (22, "<CTX_MID>", true),
    ] {
        tokenizer["model"]["vocab"]
            .as_object_mut()
            .unwrap()
            .remove(&format!("tok{id}"));
        tokenizer["model"]["vocab"][spelling] = json!(id);
        tokenizer["added_tokens"].as_array_mut().unwrap().push(json!({"id":id,"content":spelling,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":special}));
    }
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let path = package.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let old_capacity = metadata["model"]["max_sequence_length"].as_u64().unwrap() as usize;
    assert_eq!(
        metadata["pipeline"]["workflow"]["inputs"]["package.sequence_capacity"]["default"]
            .as_u64()
            .unwrap() as usize,
        old_capacity
    );
    let graph_path = package.path().join("model.onnx.textproto");
    let graph = std::fs::read_to_string(&graph_path).unwrap();
    std::fs::write(
        &graph_path,
        expand_position_table(graph, old_capacity, 2048),
    )
    .unwrap();
    metadata["model"]["max_sequence_length"] = serde_yaml::to_value(2048).unwrap();
    metadata["pipeline"]["workflow"]["inputs"]["package.sequence_capacity"]["default"] =
        serde_yaml::to_value(2048).unwrap();
    metadata["schema_version"] = serde_yaml::Value::String("1.18".into());
    metadata["pipeline"]["workflow"]["publication_mode"] =
        serde_yaml::Value::String("commit_only".into());
    metadata["pipeline"]["workflow"]["outputs"]["tokens"]["family"] =
        serde_yaml::to_value(json!({"kind":"materialized"})).unwrap();
    metadata["package"]["tokenizer"]["special_tokens"] =
        serde_yaml::to_value(json!({"bos_token_id":2,"pad_token_id":0,"eos_token_id":[3]}))
            .unwrap();
    metadata["package"]["infill"] = serde_yaml::to_value(json!({"prefix_token":"<CTX_PRE>","middle_token":"<CTX_MID>","suffix_token":"<CTX_SUF>","order":order,"extra_context_template":TEMPLATE})).unwrap();
    std::fs::write(path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
    // Author the oracle independently of FimConfig::format_prompt. The graph
    // observes every input position, so token counts alone cannot hide a
    // reordered file, omitted context, or incorrectly serialized SPM frame.
    let expected = expected_prompt(order, false);
    let tokenizer =
        onnx_genai_ort::Tokenizer::from_file(package.path().join("tokenizer.json")).unwrap();
    let ids = tokenizer.encode(&expected).unwrap();
    let path = package.path().join("model.onnx.textproto");
    let graph = std::fs::read_to_string(&path).unwrap();
    assert_eq!(graph.matches("output: \"logits\"").count(), 1);
    let mut graph = graph.replace("output: \"logits\"", "output: \"infill_base_logits\"");
    let padding = "int64_data: 0 ".repeat(ids.len());
    let mut nodes = format!(
        "  initializer {{ name: \"check_padding\" data_type: 7 dims: 1 dims: {} {padding} }}\n  node {{ input: \"input_ids\" input: \"check_padding\" output: \"checked_input\" op_type: \"Concat\" attribute {{ name: \"axis\" i: 1 type: INT }} }}\n",
        ids.len()
    );
    for (position, token) in ids.iter().enumerate() {
        nodes.push_str(&format!(r#"
  initializer {{ name: "pos{position}" data_type: 7 int64_data: {position} }}
  initializer {{ name: "want{position}" data_type: 7 int64_data: {token} }}
  node {{ input: "checked_input" input: "pos{position}" output: "got{position}" op_type: "Gather" attribute {{ name: "axis" i: 1 type: INT }} }}
  node {{ input: "got{position}" input: "want{position}" output: "equal{position}" op_type: "Equal" }}
"#));
        if position > 0 {
            let previous = if position == 1 {
                "equal0".into()
            } else {
                format!("match{}", position - 1)
            };
            nodes.push_str(&format!("  node {{ input: \"{previous}\" input: \"equal{position}\" output: \"match{position}\" op_type: \"And\" }}\n"));
        }
    }
    let last = ids.len() - 1;
    let good = (0..32)
        .map(|id| format!("float_data: {}", if id == 4 { 20 } else { -20 }))
        .collect::<Vec<_>>()
        .join(" ");
    let bad = (0..32)
        .map(|id| format!("float_data: {}", if id == 5 { 20 } else { -20 }))
        .collect::<Vec<_>>()
        .join(" ");
    nodes.push_str(&format!(r#"
  initializer {{ name: "check_axes" data_type: 7 dims: 2 int64_data: 1 int64_data: 2 }}
  initializer {{ name: "check_zero" data_type: 1 float_data: 0 }}
  initializer {{ name: "check_good" data_type: 1 dims: 1 dims: 1 dims: 32 {good} }}
  initializer {{ name: "check_bad" data_type: 1 dims: 1 dims: 1 dims: 32 {bad} }}
  node {{ input: "match{last}" input: "check_axes" output: "check_condition" op_type: "Unsqueeze" }}
  node {{ input: "check_condition" input: "check_good" input: "check_bad" output: "check_choice" op_type: "Where" }}
  node {{ input: "infill_base_logits" input: "check_zero" output: "check_base" op_type: "Mul" }}
  node {{ input: "check_base" input: "check_choice" output: "logits" op_type: "Add" }}
"#));
    graph.insert_str(graph.find("  initializer {").unwrap(), &nodes);
    std::fs::write(path, graph).unwrap();
    package
}
fn router(root: &Path) -> axum::Router {
    app(AppState::load_with_config(
        root,
        Some("infill-lifecycle".into()),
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
fn request(reversed: bool, stream: bool, n: usize) -> Value {
    let mut files = vec![
        json!({"filename":"alpha","text":"hello"}),
        json!({"filename":"beta","text":"world"}),
    ];
    if reversed {
        files.reverse();
    }
    json!({"input_prefix":"hello","input_suffix":"world","input_extra":files,"stream":stream,"n_predict":n,"return_tokens":true,"cache_prompt":false,"temperature":0})
}
async fn post(router: axum::Router, body: Value) -> axum::response::Response {
    router
        .oneshot(
            Request::post("/infill")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-conversation-id", "infill-live-cancel")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
}
fn events(wire: &str) -> Vec<Value> {
    wire.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}
async fn success(order: &str) {
    let package = package(order);
    let router = router(package.path());
    let tokenizer =
        onnx_genai_ort::Tokenizer::from_file(package.path().join("tokenizer.json")).unwrap();
    for reversed in [false, true] {
        let expected_ids = tokenizer.encode(&expected_prompt(order, reversed)).unwrap();
        let response = post(router.clone(), request(reversed, false, 1)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let buffered: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                .unwrap();
        // This is a real Native graph prediction, with a different prediction
        // when any checked prompt position is wrong, not a mocked HTTP body.
        assert_eq!(buffered["tokens"], json!([if reversed { 5 } else { 4 }]));
        assert_eq!(
            buffered["prompt"],
            tokenizer.decode_with_special_tokens(&expected_ids).unwrap()
        );
        let response = post(router.clone(), request(reversed, true, 1)).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            response.headers()[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with("text/event-stream")
        );
        let wire = String::from_utf8(
            to_bytes(response.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(!wire.contains("event: error"), "{wire}");
        let frames = events(&wire);
        assert_eq!(frames.len(), 2, "one token and one terminal: {wire}");
        assert_eq!(frames[0]["stop"], false);
        assert_eq!(frames[0]["tokens"], buffered["tokens"]);
        assert_eq!(frames[1]["stop"], true);
        assert_eq!(frames[1]["tokens"], json!([]));
        assert_eq!(frames[1]["tokens_predicted"], 1);
        assert_eq!(frames[1]["tokens_evaluated"], expected_ids.len());
        assert_eq!(frames[1]["prompt"], buffered["prompt"]);
        assert_eq!(frames[1]["stop_type"], "limit");
        let text = frames
            .iter()
            .map(|frame| frame["content"].as_str().unwrap())
            .collect::<String>();
        assert_eq!(text, buffered["content"].as_str().unwrap());
    }
}
#[tokio::test]
async fn native_infill_extra_context_success_sse_matches_buffered() {
    success("psm").await;
}
#[tokio::test]
async fn native_infill_spm_full_input_order_drives_real_prediction() {
    success("spm").await;
}
async fn active_turns(router: &axum::Router) -> u64 {
    let response = router
        .clone()
        .oneshot(Request::get("/v1/status").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let workers = value["workers"].as_array().unwrap();
    assert!(!workers.is_empty());
    workers
        .iter()
        .map(|worker| worker["active_turns"].as_u64().unwrap())
        .sum()
}
#[tokio::test]
async fn native_infill_cancel_after_generated_token_interrupts_live_producer() {
    let package = package("spm");
    let router = router(package.path());
    let response = post(router.clone(), request(false, true, 1024)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut stream = response.into_body().into_data_stream();
    let mut bytes = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let next = stream
                .next()
                .await
                .unwrap_or_else(|| {
                    panic!(
                        "Native infill ended before a real generated token; collected SSE: {}",
                        String::from_utf8_lossy(&bytes)
                    )
                })
                .unwrap();
            bytes.extend_from_slice(&next);
            assert!(bytes.len() <= 1024 * 1024);
            let wire = String::from_utf8_lossy(&bytes);
            if let Some(end) = wire.rfind("\n\n")
                && events(&wire[..end + 2]).iter().any(|frame| {
                    frame["stop"] == false
                        && frame["tokens"]
                            .as_array()
                            .is_some_and(|ids| !ids.is_empty())
                        && frame["content"]
                            .as_str()
                            .is_some_and(|text| !text.is_empty())
                })
            {
                break;
            }
        }
    })
    .await
    .expect("Native infill must publish a generated token within 10 seconds");
    assert_eq!(
        active_turns(&router).await,
        1,
        "a whole-turn callback/completed producer does not prove live cancellation"
    );
    let response = router
        .clone()
        .oneshot(
            Request::delete("/v1/stream?conv_id=infill-live-cancel")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(next) = stream.next().await {
            bytes.extend_from_slice(&next.unwrap());
            assert!(bytes.len() <= 1024 * 1024);
        }
    })
    .await
    .expect("cancelled Native infill stream did not terminate");
    let wire = String::from_utf8(bytes).unwrap();
    assert!(
        events(&wire).iter().all(|frame| frame["stop"] != true),
        "cancelled stream published success/usage: {wire}"
    );
    tokio::time::timeout(Duration::from_secs(10), async {
        while active_turns(&router).await != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("cancelled Native infill worker did not become idle");
    let response = router
        .clone()
        .oneshot(
            Request::get("/v1/stream?conv_id=infill-live-cancel")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let response = post(router, request(false, false, 1)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let retry: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    assert_eq!(retry["tokens"], json!([4]));
    assert_eq!(retry["stop"], true);
}
