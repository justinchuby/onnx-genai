//! Real Native and explicit ORT reference execution with contextual Regex
//! decoders. The pinned tokenizer is an independent terminal oracle; model
//! output is selected by actual graph/logit processing, never a mocked stream.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use onnx_genai_engine::execution_metrics::ExecutionMetrics;
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use std::{path::Path, sync::Arc, time::Duration};
use tokio_stream::StreamExt;
use tower::ServiceExt;
mod decoder {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_literal_decoder.rs"
    ));
}
fn package(pattern: &str, content: &str) -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    decoder::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        false,
    );
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["decoder"]["decoders"][2] =
        json!({"type":"Replace","pattern":{"Regex":pattern},"content":content});
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    root
}
fn fixture(
    backend: EngineDecodeBackend,
    pattern: &str,
    content: &str,
) -> (tempfile::TempDir, axum::Router) {
    let root = package(pattern, content);
    let router = router(root.path(), backend, Arc::default());
    (root, router)
}
fn router(
    root: &Path,
    backend: EngineDecodeBackend,
    execution_metrics: Arc<ExecutionMetrics>,
) -> axum::Router {
    router_with_budget(root, backend, execution_metrics, 4 * 1024 * 1024)
}
fn router_with_budget(
    root: &Path,
    backend: EngineDecodeBackend,
    execution_metrics: Arc<ExecutionMetrics>,
    replay_buffer_bytes: usize,
) -> axum::Router {
    app(AppState::load_with_config(
        root,
        Some("regex".into()),
        ServerConfig {
            execution_metrics,
            replay_buffer_bytes,
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: backend,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap())
}
async fn request(router: axum::Router, body: Value) -> (StatusCode, String) {
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}
fn response_text(wire: &str, stream: bool) -> (String, Vec<String>, Option<u64>) {
    if !stream {
        let value: Value = serde_json::from_str(wire).unwrap();
        let probabilities = value["choices"][0]["logprobs"]["content"]
            .as_array()
            .map(|entries| {
                entries
                    .iter()
                    .map(|entry| {
                        assert!(entry["logprob"].as_f64().unwrap().is_finite());
                        entry["token"].as_str().unwrap().to_owned()
                    })
                    .collect()
            })
            .unwrap_or_default();
        return (
            value["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .into(),
            probabilities,
            value["usage"]["completion_tokens"].as_u64(),
        );
    }
    assert!(wire.contains("data: [DONE]"), "{wire}");
    let mut text = String::new();
    let mut probabilities = Vec::new();
    let mut count = None;
    for data in wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
    {
        let value: Value = serde_json::from_str(data).unwrap();
        assert!(
            value.get("error").is_none(),
            "unexpected actual SSE failure: {data}"
        );
        if let Some(delta) = value["choices"][0]["delta"]["content"].as_str() {
            text.push_str(delta);
        }
        if let Some(entries) = value["choices"][0]["logprobs"]["content"].as_array() {
            for entry in entries {
                assert!(entry["logprob"].as_f64().unwrap().is_finite());
                probabilities.push(entry["token"].as_str().unwrap().to_owned());
            }
        }
        if let Some(tokens) = value["usage"]["completion_tokens"].as_u64() {
            count = Some(tokens);
        }
    }
    (text, probabilities, count)
}
fn base(tokens: usize, stream: bool) -> Value {
    json!({"model":"regex","messages":[{"role":"user","content":"hello"}],"max_tokens":tokens,"temperature":0,
        "ignore_eos":true,"logit_bias":{"22":1000},"stream":stream,"stream_options":{"include_usage":true}})
}
// All ids come from the authored fixture vocabulary. An unconstrained A/B
// request below proves the actual graph ranks23, rather than assuming a bias
// overrides an unknown provider score. Values remain inside [-100,100].
fn adversarial_bias(root: &Path) -> Value {
    let value: Value =
        serde_json::from_slice(&std::fs::read(root.join("tokenizer.json")).unwrap()).unwrap();
    let mut bias = serde_json::Map::new();
    for id in value["model"]["vocab"].as_object().unwrap().values() {
        bias.insert(id.as_u64().unwrap().to_string(), json!(-100));
    }
    assert!(bias.contains_key("22") && bias.contains_key("23"));
    bias.insert("22".into(), json!(50));
    bias.insert("23".into(), json!(100));
    Value::Object(bias)
}

async fn constrained_case(
    backend: EngineDecodeBackend,
    pattern: &str,
    content: &str,
    tokens: usize,
    schema: Value,
) {
    let (root, router) = fixture(backend, pattern, content);
    let canonical = upstream_tokenizers::Tokenizer::from_file(root.path().join("tokenizer.json"))
        .unwrap()
        .decode(&vec![22; tokens], true)
        .unwrap();
    let original =
        upstream_tokenizers::Tokenizer::from_file(root.path().join("tokenizer.json")).unwrap();
    let bad = original.decode(&vec![23; tokens], true).unwrap();
    assert_ne!(
        bad, canonical,
        "authored incorrect continuation must be distinguishable"
    );
    let bias = adversarial_bias(root.path());
    let mut control = base(tokens, false);
    control["logit_bias"] = bias.clone();
    let (status, wire) = request(router.clone(), control).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "unconstrained actual-provider control: {wire}"
    );
    assert_eq!(
        response_text(&wire, false).0,
        bad,
        "actual unmasked provider must choose the disallowed continuation: {wire}"
    );
    for stream in [false, true, false] {
        let mut body = base(tokens, stream);
        body["logit_bias"] = bias.clone();
        body["response_format"] =
            json!({"type":"json_schema","json_schema":{"name":"regex","schema":schema}});
        body["logprobs"] = json!(true);
        body["top_logprobs"] = json!(3);
        let (status, wire) = request(router.clone(), body).await;
        assert_eq!(status, StatusCode::OK, "backend={backend:?} {wire}");
        let (text, probabilities, count) = response_text(&wire, stream);
        assert_eq!(text, canonical, "backend={backend:?}");
        assert_eq!(count, Some(tokens as u64));
        assert_eq!(
            probabilities.len(),
            tokens,
            "one probability record per real selected token"
        );
        assert_eq!(
            probabilities.concat(),
            canonical,
            "selected fragments include the true terminal tail exactly once"
        );
    }
}
#[tokio::test]
async fn native_contextual_anchored_regex_json_buffered_sse_probability_and_retry_are_canonical() {
    constrained_case(
        EngineDecodeBackend::Native,
        r"\A(?:@source@)+\z",
        "7",
        2,
        json!({"const":7}),
    )
    .await;
}
#[tokio::test]
async fn explicit_ort_contextual_anchored_regex_json_buffered_sse_probability_and_retry_are_canonical()
 {
    constrained_case(
        EngineDecodeBackend::Ort,
        r"\A(?:@source@)+\z",
        "7",
        2,
        json!({"const":7}),
    )
    .await;
}
#[tokio::test]
async fn native_contextual_backreference_exact_continuation_masks_before_true_terminal() {
    constrained_case(
        EngineDecodeBackend::Native,
        r"(@source@)\1",
        "7",
        2,
        json!({"const":7}),
    )
    .await;
}
#[tokio::test]
async fn explicit_ort_contextual_backreference_exact_continuation_and_probability_are_canonical() {
    constrained_case(
        EngineDecodeBackend::Ort,
        r"(@source@)\1",
        "7",
        2,
        json!({"const":7}),
    )
    .await;
}
#[tokio::test]
async fn native_contextual_regex_capture_replacement_is_literal_content() {
    constrained_case(
        EngineDecodeBackend::Native,
        r"(@source@)",
        "\"$1\"",
        1,
        json!({"const":"$1"}),
    )
    .await;
}
#[tokio::test]
async fn native_contextual_lookahead_uses_real_future_tokens_in_buffered_and_sse() {
    let (root, router) = fixture(EngineDecodeBackend::Native, r"@source@(?=@source@)", "X");
    let canonical = upstream_tokenizers::Tokenizer::from_file(root.path().join("tokenizer.json"))
        .unwrap()
        .decode(&[22, 22], true)
        .unwrap();
    assert_eq!(canonical, "X@source@");
    for stream in [false, true] {
        let (status, wire) = request(router.clone(), base(2, stream)).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        assert_eq!(response_text(&wire, stream).0, canonical);
    }
}
#[tokio::test]
async fn native_contextual_regex_does_not_reinterpret_raw_gbnf_or_lark_as_replaced_content() {
    let (root, router) = fixture(EngineDecodeBackend::Native, r"(?:@source@)+", "7");
    let bias = adversarial_bias(root.path());
    let mut control = base(1, false);
    control["ignore_eos"] = json!(false);
    control["logit_bias"] = bias.clone();
    let original =
        upstream_tokenizers::Tokenizer::from_file(root.path().join("tokenizer.json")).unwrap();
    let bad = original.decode(&[23], true).unwrap();
    assert_ne!(bad, "7");
    let (status, wire) = request(router.clone(), control).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "raw grammar unmasked control: {wire}"
    );
    assert_eq!(
        response_text(&wire, false).0,
        bad,
        "actual raw unmasked continuation: {wire}"
    );
    for grammar in [
        "root ::= \"@source@\"",
        "%llguidance {\"no_forcing\":true}\nstart: \"@source@\"",
    ] {
        for stream in [false, true] {
            let mut body = base(1, stream);
            body["ignore_eos"] = json!(false);
            body["grammar"] = json!(grammar);
            body["logit_bias"] = bias.clone();
            let (status, wire) = request(router.clone(), body).await;
            assert_eq!(status, StatusCode::OK, "{wire}");
            let (text, _, count) = response_text(&wire, stream);
            assert_eq!(text, "7");
            assert_eq!(count, Some(1));
        }
    }
}
#[tokio::test]
async fn native_contextual_unicode_regex_obeys_whole_invalid_byte_run_and_actual_eof() {
    let root = tempfile::tempdir().unwrap();
    decoder::invalid_group(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        false,
    );
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["decoder"]["decoders"][2] =
        json!({"type":"Replace","pattern":{"Regex":"\\p{L}+"},"content":"X"});
    std::fs::write(&path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let canonical = upstream_tokenizers::Tokenizer::from_file(&path)
        .unwrap()
        .decode(&[22, 23, 24], true)
        .unwrap();
    assert_eq!(
        canonical, "���",
        "invalid ByteFallback run invalidates its earlier valid-looking pair"
    );
    let router = router(root.path(), EngineDecodeBackend::Native, Arc::default());
    for stream in [false, true] {
        let mut body = base(3, stream);
        body.as_object_mut().unwrap().remove("logit_bias");
        let (status, wire) = request(router.clone(), body).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let (text, _, count) = response_text(&wire, stream);
        assert_eq!(text, canonical);
        assert_eq!(count, Some(3));
    }
}

mod position_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/expand_position_table.rs"
    ));
}

fn long_package(tokens: usize) -> tempfile::TempDir {
    let root = package(r"a(?=b)", "7");
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    let old = vocab
        .iter()
        .find(|(_, id)| id.as_u64() == Some(22))
        .unwrap()
        .0
        .clone();
    vocab.remove(&old);
    let piece = format!("{}b", "a".repeat(63));
    assert!(vocab.insert(piece, json!(22)).is_none());
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let old_capacity =
        usize::try_from(metadata["model"]["max_sequence_length"].as_u64().unwrap()).unwrap();
    assert_eq!(
        metadata["pipeline"]["workflow"]["inputs"]["package.sequence_capacity"]["default"]
            .as_u64()
            .unwrap(),
        old_capacity as u64
    );
    let capacity = old_capacity.checked_add(tokens).unwrap();
    let graph = root.path().join("model.onnx.textproto");
    std::fs::write(
        &graph,
        position_fixture::expand_position_table(
            std::fs::read_to_string(&graph).unwrap(),
            old_capacity,
            capacity,
        ),
    )
    .unwrap();
    metadata["model"]["max_sequence_length"] = serde_yaml::to_value(capacity).unwrap();
    metadata["pipeline"]["workflow"]["inputs"]["package.sequence_capacity"]["default"] =
        serde_yaml::to_value(capacity).unwrap();
    // The canonical fixture already authors special id3 as EOS. The newer
    // committed generation_eos schema requires the same declaration in metadata.
    assert!(
        tokenizer["added_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .any(|token| token["id"] == 3
                && token["special"] == true
                && token["content"] == "<eos>")
    );
    if metadata["package"]["tokenizer"]["special_tokens"].is_null() {
        metadata["package"]["tokenizer"]["special_tokens"] =
            serde_yaml::Value::Mapping(Default::default());
    }
    metadata["package"]["tokenizer"]["special_tokens"]["eos_token_id"] =
        serde_yaml::to_value(vec![3u32]).unwrap();
    metadata["schema_version"] = serde_yaml::Value::String("1.18".into());
    metadata["pipeline"]["workflow"]["publication_mode"] =
        serde_yaml::Value::String("commit_only".into());
    metadata["pipeline"]["workflow"]["outputs"]["tokens"]["family"] =
        serde_yaml::to_value(json!({"kind":"materialized"})).unwrap();
    std::fs::write(path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
    root
}
async fn post_stream(
    router: axum::Router,
    body: Value,
    conversation: Option<&str>,
) -> axum::response::Response {
    let mut request =
        Request::post("/v1/chat/completions").header(header::CONTENT_TYPE, "application/json");
    if let Some(id) = conversation {
        request = request.header("x-conversation-id", id);
    }
    router
        .oneshot(request.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap()
}
fn first_content(bytes: &[u8]) -> Option<String> {
    let wire = String::from_utf8_lossy(bytes).replace("\r\n", "\n");
    let end = wire.rfind("\n\n")?;
    for data in wire[..end + 2]
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
    {
        if data == "[DONE]" {
            continue;
        }
        let value: Value = serde_json::from_str(data).unwrap();
        assert!(
            value.get("error").is_none(),
            "actual SSE error before live prefix: {value}"
        );
        if let Some(text) = value["choices"][0]["delta"]["content"]
            .as_str()
            .filter(|text| !text.is_empty())
        {
            return Some(text.to_owned());
        }
    }
    None
}
async fn wait_idle(metrics: &ExecutionMetrics) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while metrics.snapshot().processing != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("real provider did not release its execution request after stream completion/cancel");
}
async fn live_wire(
    router: axum::Router,
    metrics: &ExecutionMetrics,
    tokens: usize,
    expected: &str,
    cancel: bool,
) -> String {
    let before = metrics.snapshot().predicted_tokens;
    let response = post_stream(router, base(tokens, true), None).await;
    let status = response.status();
    if status != StatusCode::OK {
        let bytes = to_bytes(response.into_body(), 4 * 1024 * 1024)
            .await
            .unwrap();
        panic!(
            "actual live stream admission: {status}: {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    let mut stream = response.into_body().into_data_stream();
    let mut bytes = Vec::new();
    let first = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let next = stream
                .next()
                .await
                .unwrap_or_else(|| {
                    panic!(
                        "real stream ended before live text: {}",
                        String::from_utf8_lossy(&bytes)
                    )
                })
                .unwrap();
            bytes.extend_from_slice(&next);
            assert!(bytes.len() <= 4 * 1024 * 1024);
            if let Some(text) = first_content(&bytes) {
                break text;
            }
        }
    })
    .await
    .expect("actual Regex stream did not publish a stable prefix");
    assert!(
        expected.starts_with(&first),
        "published prefix is not independently canonical: {first:?}"
    );
    assert!(
        first.len() < expected.len(),
        "a whole response is not a live prefix"
    );
    let snapshot = metrics.snapshot();
    let selected = snapshot.predicted_tokens - before;
    assert!(
        selected > 0 && selected < tokens as u64,
        "actual provider already computed the full turn before prefix: {snapshot:?}"
    );
    assert_eq!(
        snapshot.processing, 1,
        "prefix must precede actual execution completion: {snapshot:?}"
    );
    assert!(snapshot.ordinary_forwards > 0);
    assert_eq!(snapshot.incomplete_observations, 0);
    assert_eq!(snapshot.unclassified_forwards, 0);
    if cancel {
        assert!(!String::from_utf8_lossy(&bytes).contains("data: [DONE]"));
        drop(stream);
        wait_idle(metrics).await;
        let final_state = metrics.snapshot();
        assert!(
            final_state.predicted_tokens - before < tokens as u64,
            "cancel did not interrupt actual provider work: {final_state:?}"
        );
        assert_eq!(final_state.incomplete_observations, 0);
        assert_eq!(final_state.unclassified_forwards, 0);
    } else {
        tokio::time::timeout(Duration::from_secs(30), async {
            while let Some(next) = stream.next().await {
                bytes.extend_from_slice(&next.unwrap());
                assert!(bytes.len() <= 4 * 1024 * 1024);
            }
        })
        .await
        .expect("actual long Regex stream did not complete");
        wait_idle(metrics).await;
        assert_eq!(metrics.snapshot().predicted_tokens - before, tokens as u64);
    }
    String::from_utf8(bytes).unwrap()
}
async fn long_lifecycle(backend: EngineDecodeBackend) {
    let tokens = 512;
    let root = long_package(tokens);
    let original =
        upstream_tokenizers::Tokenizer::from_file(root.path().join("tokenizer.json")).unwrap();
    let canonical = original.decode(&vec![22; tokens], true).unwrap();
    assert!(canonical.len() >= 16 * 1024);
    assert!(
        canonical.contains("7b"),
        "lookahead must actually replace source, not only pass through"
    );
    let metrics = Arc::new(ExecutionMetrics::default());
    let router = router(root.path(), backend, metrics.clone());
    // Native callbacks must publish while execution is still active. The
    // explicit ORT interpreted workflow declares whole-turn commit publication;
    // its reference proof checks the complete canonical result instead.
    let wire = if backend == EngineDecodeBackend::Native {
        live_wire(router.clone(), &metrics, tokens, &canonical, false).await
    } else {
        let before = metrics.snapshot().predicted_tokens;
        let (status, wire) = request(router.clone(), base(tokens, false)).await;
        assert_eq!(status, StatusCode::OK, "whole-turn reference: {wire}");
        assert_eq!(response_text(&wire, false).0, canonical);
        assert_eq!(response_text(&wire, false).2, Some(tokens as u64));
        wait_idle(&metrics).await;
        assert_eq!(metrics.snapshot().predicted_tokens - before, tokens as u64);
        let response = post_stream(router.clone(), base(tokens, true), None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 4 * 1024 * 1024)
            .await
            .unwrap();
        wait_idle(&metrics).await;
        assert_eq!(
            metrics.snapshot().predicted_tokens - before,
            2 * tokens as u64
        );
        String::from_utf8(bytes.to_vec()).unwrap()
    };
    let (text, _, count) = response_text(&wire, true);
    assert_eq!(text, canonical);
    assert_eq!(count, Some(tokens as u64));
    // Persistent replay has a separate draining reader. Do not use it to infer
    // raw producer backpressure or before-whole-turn execution.
    let before = metrics.snapshot().predicted_tokens;
    let response = post_stream(
        router.clone(),
        base(tokens, true),
        Some("regex-long-replay"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let replay_post = String::from_utf8(bytes.to_vec()).unwrap();
    assert_eq!(response_text(&replay_post, true).0, canonical);
    wait_idle(&metrics).await;
    assert_eq!(metrics.snapshot().predicted_tokens - before, tokens as u64);
    let before_replay = metrics.snapshot().predicted_tokens;
    let response = router
        .clone()
        .oneshot(
            Request::get("/v1/stream?conv_id=regex-long-replay&from=0")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let replay = String::from_utf8(bytes.to_vec()).unwrap();
    assert_eq!(response_text(&replay, true).0, canonical);
    assert_eq!(
        replay.as_bytes(),
        replay_post.as_bytes(),
        "persistent replay must be byte-exact"
    );
    assert_eq!(
        metrics.snapshot().predicted_tokens,
        before_replay,
        "GET replay must not execute another generation/POST"
    );
    if backend == EngineDecodeBackend::Native {
        let _cancelled = live_wire(router.clone(), &metrics, tokens, &canonical, true).await;
    }
    let before_retry = metrics.snapshot().predicted_tokens;
    let (status, wire) = request(router, base(2, false)).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "healthy retry after the declared publication lifecycle: {wire}"
    );
    assert_eq!(
        response_text(&wire, false).0,
        original.decode(&[22, 22], true).unwrap()
    );
    wait_idle(&metrics).await;
    assert_eq!(metrics.snapshot().predicted_tokens - before_retry, 2);
    if backend == EngineDecodeBackend::Ort {
        // This is the real response-byte policy passed to GenerateOptions, not
        // a shortened token request: the same 512-token canonical result does
        // not fit, whereas a two-token retry does. Whole-turn failures must not
        // publish a successful response or poison subsequent execution.
        let limited_metrics = Arc::new(ExecutionMetrics::default());
        let limited = router_with_budget(root.path(), backend, limited_metrics.clone(), 1024);
        let (status, error) = request(limited.clone(), base(tokens, false)).await;
        assert!(
            !status.is_success(),
            "oversized canonical output succeeded: {error}"
        );
        let error_json: Value = serde_json::from_str(&error).expect("budget refusal must be JSON");
        assert!(error_json.get("error").is_some(), "{error}");
        assert!(!error.contains("data: [DONE]"), "{error}");
        wait_idle(&limited_metrics).await;
        assert_eq!(limited_metrics.snapshot().incomplete_observations, 0);
        assert_eq!(limited_metrics.snapshot().unclassified_forwards, 0);
        let before = limited_metrics.snapshot().predicted_tokens;
        let (status, wire) = request(limited, base(2, false)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "healthy reference retry after budget refusal: {wire}"
        );
        assert_eq!(
            response_text(&wire, false).0,
            original.decode(&[22, 22], true).unwrap()
        );
        wait_idle(&limited_metrics).await;
        assert_eq!(limited_metrics.snapshot().predicted_tokens - before, 2);
    }
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_regex_long_live_prefix_replay_and_active_cancel_keep_actual_execution_authority() {
    long_lifecycle(EngineDecodeBackend::Native).await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicit_ort_regex_long_whole_turn_canonical_sse_replay_and_budget_retry() {
    long_lifecycle(EngineDecodeBackend::Ort).await;
}
