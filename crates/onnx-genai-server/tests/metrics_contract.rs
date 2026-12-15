//! Actual Native CPU / explicit ORT requests. Each server owns an isolated
//! observation authority; no process-static counter resets or mocked outputs.
#![cfg(all(feature = "metrics", feature = "native-backend"))]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use onnx_genai_engine::{
    EngineConfig, EngineDecodeBackend, NativeDecodeDevice, SpeculativeMode,
    execution_metrics::ExecutionMetrics,
};
use onnx_genai_server::{AppState, ModelSpec, ServerConfig, app};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio_stream::StreamExt;
use tower::ServiceExt;

mod cycle_decoder {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_ngram_decoder.rs"
    ));
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target)
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}
fn fixture(speculative: bool) -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    let name = if speculative {
        "tiny-llm"
    } else {
        "tiny-native-engine"
    };
    copy_tree(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(name),
        root.path(),
    );
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    metadata["schema_version"] = serde_yaml::to_value("1.18").unwrap();
    // Version1.18 generation_eos requires declared EOS metadata. The original
    // tiny fixture predates that requirement; token0 exists in its tokenizer,
    // while its real constant head predicts1. Preserve any authored EOS list.
    let eos = &mut metadata["package"]["tokenizer"]["special_tokens"]["eos_token_id"];
    if eos.is_null() {
        *eos = serde_yaml::to_value(vec![0_u32]).unwrap();
    }
    assert!(!eos.as_sequence().expect("canonical EOS list").is_empty());

    metadata["pipeline"]["workflow"]["publication_mode"] =
        serde_yaml::to_value("commit_only").unwrap();
    metadata["pipeline"]["workflow"]["outputs"]["tokens"]["family"] =
        serde_yaml::to_value(json!({"kind":"materialized"})).unwrap();
    if !speculative {
        // This fixture has no learned position Gather table: sequence capacity
        // is an authored runtime bound, while its real Constant head predicts1.
        let graph = std::fs::read_to_string(root.path().join("model.onnx.textproto")).unwrap();
        assert!(!graph.contains("input: \"position_ids\"\n    output:"));
        metadata["model"]["max_sequence_length"] = serde_yaml::to_value(16384).unwrap();
        metadata["pipeline"]["workflow"]["inputs"]["package.sequence_capacity"]["default"] =
            serde_yaml::to_value(16384).unwrap();
    } else {
        // Retain the real transformer/KV computation. An explicit ONNX output
        // head produces token5 at each position, giving lookup a known accepted
        // continuation instead of relying on a model identity or random output.
        let path = root.path().join("model.onnx.textproto");
        let graph = std::fs::read_to_string(&path).unwrap();
        assert_eq!(graph.matches("output: \"logits\"").count(), 1);
        let mut graph = graph.replace("output: \"logits\"", "output: \"metric_base_logits\"");
        let bias = (0..32)
            .map(|id| format!("float_data: {}", if id == 5 { 100 } else { -100 }))
            .collect::<Vec<_>>()
            .join(" ");
        let nodes = format!(
            r#"
  initializer {{ name: "metric_zero" data_type: 1 float_data: 0 }}
  initializer {{ name: "metric_bias" data_type: 1 dims: 32 {bias} }}
  node {{ input: "metric_base_logits" input: "metric_zero" output: "metric_zeros" op_type: "Mul" }}
  node {{ input: "metric_zeros" input: "metric_bias" output: "logits" op_type: "Add" }}
"#
        );
        graph.insert_str(graph.find("  initializer {").unwrap(), &nodes);
        std::fs::write(path, graph).unwrap();
    }
    std::fs::write(path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
    root
}
fn config(backend: EngineDecodeBackend) -> ServerConfig {
    ServerConfig {
        parallel: onnx_genai_server::ParallelWorkerCount::ONE,
        engine_config: EngineConfig {
            decode_backend: backend,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
        max_batch: Some(1),
        max_output_tokens: 8192,
        enable_admin_endpoints: true,
        ..Default::default()
    }
}
fn router(root: &Path, config: ServerConfig) -> (axum::Router, Arc<ExecutionMetrics>) {
    let metrics = Arc::clone(&config.execution_metrics);
    (
        app(AppState::load_with_config(root, Some("metrics-fixture".into()), config).unwrap()),
        metrics,
    )
}
async fn call(
    router: &axum::Router,
    method: &str,
    path: &str,
    body: Value,
    headers: &[(&str, &str)],
) -> axum::response::Response {
    let mut request = Request::builder()
        .method(method)
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json");
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    router
        .clone()
        .oneshot(
            request
                .body(if body.is_null() {
                    Body::empty()
                } else {
                    Body::from(body.to_string())
                })
                .unwrap(),
        )
        .await
        .unwrap()
}
async fn value(response: axum::response::Response) -> Value {
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    assert_eq!(
        status,
        StatusCode::OK,
        "HTTP {status}: {}",
        String::from_utf8_lossy(&bytes)
    );
    serde_json::from_slice(&bytes).unwrap_or_else(|error| {
        panic!(
            "HTTP {status} invalid JSON: {error}; body={}",
            String::from_utf8_lossy(&bytes)
        )
    })
}

fn completion(n: usize, stream: bool) -> Value {
    json!({"prompt":[0,0],"n_predict":n,"stream":stream,"temperature":0,"ignore_eos":true,"return_tokens":true,"cache_prompt":false})
}
fn samples(text: &str) -> BTreeMap<String, f64> {
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| {
            let (name, value) = line.rsplit_once(' ').unwrap();
            let value: f64 = value.parse().unwrap();
            assert!(value.is_finite() && value >= 0.0, "{line}");
            (name.into(), value)
        })
        .collect()
}
async fn scrape(router: &axum::Router) -> (String, String, BTreeMap<String, f64>) {
    let response = call(router, "GET", "/metrics", Value::Null, &[]).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        response.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/plain; version=0.0.4")
    );
    let start = response.headers()["process-start-time-unix"]
        .to_str()
        .unwrap()
        .to_owned();
    assert!(start.parse::<u64>().unwrap() > 0);
    let text = String::from_utf8(
        to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let values = samples(&text);
    (start, text, values)
}
fn metric(values: &BTreeMap<String, f64>, name: &str) -> f64 {
    *values
        .get(&format!("llamacpp:{name}"))
        .unwrap_or_else(|| panic!("missing {name}: {values:?}"))
}
fn assert_complete(values: &BTreeMap<String, f64>) {
    assert_eq!(values["onnx_genai_llama_metrics_complete"], 1.0);
}
async fn idle(metrics: &ExecutionMetrics) {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let s = metrics.snapshot();
            if s.processing == 0 && s.deferred == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("real worker did not release processing/queue ownership");
}

#[tokio::test]
async fn native_and_explicit_reference_expose_real_counter_types_and_first_token_window() {
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        let root = fixture(false);
        let (router, metrics) = router(root.path(), config(backend));
        let (start, text, before) = scrape(&router).await;
        assert_complete(&before);
        let types = text
            .lines()
            .filter_map(|line| line.strip_prefix("# TYPE llamacpp:"))
            .collect::<Vec<_>>();
        assert_eq!(types.len(), 15);
        assert_eq!(
            types
                .iter()
                .filter(|line| line.ends_with(" counter"))
                .count(),
            10
        );
        assert_eq!(
            types.iter().filter(|line| line.ends_with(" gauge")).count(),
            5
        );
        let result =
            value(call(&router, "POST", "/completion", completion(1, false), &[]).await).await;
        assert_eq!(result["tokens"], json!([1]));
        idle(&metrics).await;
        let (start2, _, after) = scrape(&router).await;
        assert_eq!(start, start2);
        assert_complete(&after);
        assert_eq!(
            metric(&after, "prompt_tokens_total") - metric(&before, "prompt_tokens_total"),
            2.0,
            "{backend:?}: actual input prompt tokens must not include a materialized generated tail"
        );
        assert_eq!(
            metric(&after, "tokens_predicted_total") - metric(&before, "tokens_predicted_total"),
            1.0
        );
        assert_eq!(metric(&after, "predicted_tokens_seconds"), 0.0);
        assert!(metric(&after, "prompt_seconds_total") > 0.0);
        // Native selects from one prompt forward. The reference executor also
        // physically materializes the already-selected token to commit its KV.
        // That extra forward is generation cost, never a third prompt token or
        // a second prediction; its zero-output rate numerator remains zero.
        let (forwards, maximum) = match backend {
            EngineDecodeBackend::Native => {
                assert_eq!(metric(&after, "tokens_predicted_seconds_total"), 0.0);
                (1.0, 2.0)
            }
            EngineDecodeBackend::Ort => {
                assert!(metric(&after, "tokens_predicted_seconds_total") > 0.0);
                (2.0, 3.0)
            }
            EngineDecodeBackend::Auto | _ => {
                panic!("this execution oracle requires an explicit Native or ORT backend")
            }
        };
        assert_eq!(metric(&after, "n_decode_total"), forwards);
        assert_eq!(metric(&after, "n_tokens_max"), maximum);
        assert_eq!(metrics.snapshot().busy_slots as f64, forwards);
        assert_eq!(metric(&after, "prompt_tokens_cached_total"), 0.0);
        assert_eq!(metric(&after, "requests_processing"), 0.0);
        assert_eq!(metric(&after, "requests_deferred"), 0.0);
        assert!(!after.keys().any(|name| {
            name.starts_with("llamacpp:spec_decode_num_accepted_tokens_per_pos_total")
        }));
        let (_, _, empty) = scrape(&router).await;
        assert_eq!(metric(&empty, "prompt_tokens_seconds"), 0.0);
        assert_eq!(metric(&empty, "predicted_tokens_seconds"), 0.0);
        for name in [
            "prompt_tokens_total",
            "tokens_predicted_total",
            "prompt_seconds_total",
            "tokens_predicted_seconds_total",
            "n_decode_total",
            "n_tokens_max",
        ] {
            assert_eq!(metric(&after, name), metric(&empty, name));
        }
        assert!(
            text.contains("onnx_genai_requests_total"),
            "existing metric namespace is retained"
        );
    }
}
#[tokio::test]
async fn prefill_only_counts_actual_work_without_inventing_predictions() {
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        let root = fixture(false);
        let (router, metrics) = router(root.path(), config(backend));
        let result =
            value(call(&router, "POST", "/completion", completion(0, false), &[]).await).await;
        assert_eq!(result["tokens_predicted"], 0);
        idle(&metrics).await;
        let (_, _, values) = scrape(&router).await;
        assert_complete(&values);
        assert_eq!(metric(&values, "prompt_tokens_total"), 2.0);
        assert_eq!(metric(&values, "tokens_predicted_total"), 0.0);
        assert!(metric(&values, "n_decode_total") > 0.0);
    }
}
#[tokio::test]
async fn runtime_metrics_gate_refuses_with_actionable_501() {
    let root = fixture(false);
    let mut disabled = config(EngineDecodeBackend::Native);
    disabled.endpoint_metrics = false;
    let (router, _) = router(root.path(), disabled);
    let response = call(&router, "GET", "/metrics", Value::Null, &[]).await;
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("--metrics")
    );
}
#[tokio::test]
async fn independent_servers_do_not_share_execution_authority_or_scrape_windows() {
    let a = fixture(false);
    let b = fixture(false);
    let (a, ma) = router(a.path(), config(EngineDecodeBackend::Native));
    let (b, mb) = router(b.path(), config(EngineDecodeBackend::Native));
    value(call(&a, "POST", "/completion", completion(2, false), &[]).await).await;
    idle(&ma).await;
    assert_eq!(mb.snapshot().ordinary_forwards, 0);
    let (_, _, a) = scrape(&a).await;
    let (_, _, b) = scrape(&b).await;
    assert_eq!(metric(&a, "tokens_predicted_total"), 2.0);
    assert_eq!(metric(&b, "tokens_predicted_total"), 0.0);
}
#[tokio::test]
async fn admission_refusal_performs_no_decode_and_keeps_valid_retry_usable() {
    let root = fixture(false);
    let (router, metrics) = router(root.path(), config(EngineDecodeBackend::Native));
    let mut invalid = completion(1, false);
    invalid["prompt"] = json!([u32::MAX]);
    let response = call(&router, "POST", "/completion", invalid, &[]).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(metrics.snapshot().ordinary_forwards, 0);
    let result = value(call(&router, "POST", "/completion", completion(2, false), &[]).await).await;
    assert_eq!(result["tokens"], json!([1, 1]));
    idle(&metrics).await;
    assert_eq!(metrics.snapshot().predicted_tokens, 2);
}
#[tokio::test]
async fn live_native_cancel_retains_real_compute_and_releases_request_ownership() {
    let root = fixture(false);
    let (router, metrics) = router(root.path(), config(EngineDecodeBackend::Native));
    let response = call(
        &router,
        "POST",
        "/completion",
        completion(8192, true),
        &[("x-conversation-id", "metrics-native-cancel")],
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut stream = response.into_body().into_data_stream();
    let mut bytes = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            bytes.extend_from_slice(
                &stream
                    .next()
                    .await
                    .expect("real Native stream ended before a token")
                    .unwrap(),
            );
            assert!(bytes.len() < 1024 * 1024);
            let wire = String::from_utf8_lossy(&bytes);
            if wire
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .any(|value| {
                    value["tokens"]
                        .as_array()
                        .is_some_and(|tokens| !tokens.is_empty())
                })
            {
                break;
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(
        metrics.snapshot().processing,
        1,
        "cancel must interrupt a live worker"
    );
    let (_, _, during) = scrape(&router).await;
    assert_complete(&during);
    assert_eq!(metric(&during, "requests_processing"), 1.0);
    assert!(metric(&during, "n_decode_total") > 0.0);
    let before = metrics.snapshot();
    let response = call(
        &router,
        "DELETE",
        "/v1/stream?conv_id=metrics-native-cancel",
        Value::Null,
        &[],
    )
    .await;
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(next) = stream.next().await {
            bytes.extend_from_slice(&next.unwrap());
            assert!(bytes.len() < 1024 * 1024);
        }
    })
    .await
    .unwrap();
    idle(&metrics).await;
    let wire = String::from_utf8(bytes).unwrap();
    assert!(
        !wire
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .any(|value| value["stop"] == true),
        "cancelled stream must not produce a success terminal"
    );
    let after = metrics.snapshot();
    assert!(after.ordinary_forwards >= before.ordinary_forwards);
    assert!(after.predicted_tokens >= before.predicted_tokens);
    assert_eq!(
        call(
            &router,
            "GET",
            "/v1/stream?conv_id=metrics-native-cancel",
            Value::Null,
            &[]
        )
        .await
        .status(),
        StatusCode::NOT_FOUND
    );
    let result = value(call(&router, "POST", "/completion", completion(1, false), &[]).await).await;
    assert_eq!(result["tokens"], json!([1]));
}
#[tokio::test]
async fn dropping_real_stream_after_compute_does_not_erase_execution_counters() {
    let root = fixture(false);
    let (router, metrics) = router(root.path(), config(EngineDecodeBackend::Native));
    let response = call(&router, "POST", "/completion", completion(8192, true), &[]).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut stream = response.into_body().into_data_stream();
    assert!(stream.next().await.unwrap().is_ok());
    let before = metrics.snapshot();
    assert!(before.ordinary_forwards > 0);
    drop(stream);
    idle(&metrics).await;
    assert!(metrics.snapshot().ordinary_forwards >= before.ordinary_forwards);
    assert!(metrics.snapshot().predicted_tokens >= before.predicted_tokens);
}
#[tokio::test]
async fn queue_gauge_tracks_actual_waiters_and_dropped_callers_release_on_worker_retirement() {
    let root = fixture(false);
    let (router, metrics) = router(root.path(), config(EngineDecodeBackend::Native));
    let first = call(&router, "POST", "/completion", completion(8192, true), &[]).await;
    assert_eq!(first.status(), StatusCode::OK);
    let second_router = router.clone();
    let second = tokio::spawn(async move {
        call(
            &second_router,
            "POST",
            "/completion",
            completion(1, false),
            &[],
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(10), async {
        while metrics.snapshot().deferred == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("second real request never reached the worker queue");
    let (_, _, values) = scrape(&router).await;
    assert_complete(&values);
    assert_eq!(metric(&values, "requests_processing"), 1.0);
    assert!(metric(&values, "requests_deferred") >= 1.0);
    second.abort();
    drop(first);
    idle(&metrics).await;
}
#[tokio::test]
async fn real_speculative_http_observations_reconcile_proposals_acceptance_and_positions() {
    for prefix_equivalent in [false, true] {
        for seeded in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let [a, b, c] = cycle_decoder::build_cycle(
                root.path(),
                &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
                ["tok22", "tok23", "tok24"],
            )
            .unwrap();
            let metadata_path = root.path().join("inference_metadata.yaml");
            let mut metadata: serde_yaml::Value =
                serde_yaml::from_slice(&std::fs::read(&metadata_path).unwrap()).unwrap();
            metadata["model"]["target_verification"] = serde_yaml::Value::String(
                if prefix_equivalent {
                    "prefix_equivalent"
                } else {
                    "sequential"
                }
                .into(),
            );
            std::fs::write(metadata_path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
            let mut speculative = config(EngineDecodeBackend::Native);
            speculative.engine_config.speculative_mode = if seeded {
                SpeculativeMode::NgramSimple(
                    onnx_genai_engine::NgramSimpleConfig::new(1, 2, 1).unwrap(),
                )
            } else {
                SpeculativeMode::PromptLookup {
                    ngram: 1,
                    max_tokens: 2,
                }
            };
            speculative.engine_config.num_speculative_tokens = if seeded { 3 } else { 2 };
            let (ordinary, ordinary_metrics) =
                router(root.path(), config(EngineDecodeBackend::Native));
            let (router, metrics) = router(root.path(), speculative);
            // One actual proposal quantum. Sequential verification keeps its last
            // selected token pending; only an explicitly prefix-equivalent target
            // can use the block's additional next-token row.
            let count = match (prefix_equivalent, seeded) {
                (false, false) => 2,
                (false, true) => 3,
                (true, false) => 3,
                (true, true) => 4,
            };
            let result = value(
                call(
                    &router,
                    "POST",
                    "/completion",
                    json!({"prompt":[a,b,c,a,b,c],"n_predict":count,
            "temperature":0,"ignore_eos":true,"return_tokens":true,"cache_prompt":false}),
                    &[],
                )
                .await,
            )
            .await;
            assert_eq!(
                result["tokens"],
                match (prefix_equivalent, seeded) {
                    (false, false) => json!([a, b]),
                    (false, true) | (true, false) => json!([a, b, c]),
                    (true, true) => json!([a, b, c, a]),
                }
            );
            let reference = value(call(&ordinary, "POST", "/completion", json!({"prompt":[a,b,c,a,b,c],"n_predict":count,"temperature":0,"ignore_eos":true,"return_tokens":true,"cache_prompt":false}), &[]).await).await;
            assert_eq!(
                result["tokens"], reference["tokens"],
                "declared verification must match an independent ordinary Native target"
            );
            idle(&ordinary_metrics).await;
            assert_eq!(ordinary_metrics.snapshot().draft_tokens, 0);
            assert_eq!(ordinary_metrics.snapshot().verification_steps, 0);
            idle(&metrics).await;
            let snapshot = metrics.snapshot();
            assert_eq!(
                snapshot.draft_tokens, 2,
                "guaranteed seed is physical input, not a draft"
            );
            assert_eq!(snapshot.accepted_tokens, 2);
            let provider_calls = if prefix_equivalent || !seeded { 1 } else { 2 };
            assert_eq!(snapshot.verification_steps, provider_calls);
            assert_eq!(snapshot.accepted_positions, vec![1, 1]);
            assert_eq!(
                snapshot.verification_input_tokens,
                if prefix_equivalent {
                    if seeded { 3 } else { 2 }
                } else if seeded {
                    2
                } else {
                    1
                },
                "count actual provider inputs, including a materialized seed and excluding the final pending token"
            );
            let (_, _, values) = scrape(&router).await;
            assert_complete(&values);
            assert_eq!(metric(&values, "spec_decode_num_draft_tokens_total"), 2.0);
            assert_eq!(
                metric(&values, "spec_decode_num_accepted_tokens_total"),
                2.0
            );
            assert_eq!(
                metric(&values, "spec_decode_num_drafts_total"),
                provider_calls as f64
            );
            let positions = values
                .iter()
                .filter(|(key, _)| {
                    key.starts_with("llamacpp:spec_decode_num_accepted_tokens_per_pos_total{")
                })
                .map(|(key, value)| (key.clone(), *value))
                .collect::<BTreeMap<_, _>>();
            assert_eq!(positions.len(), 2);
            assert_eq!(positions.values().sum::<f64>(), 2.0);
            assert!(!positions.keys().any(|key| key.contains("position=\"2\"")));
            assert_eq!(metric(&values, "tokens_predicted_total"), count as f64);
        }
    }
}
#[tokio::test]
async fn arbitrary_non_decoder_profile_reports_missing_coverage_instead_of_fake_aliases() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/decision");
    let (router, _) = router(&root, config(EngineDecodeBackend::Native));
    let result=value(call(&router,"POST","/v1/systemone",json!({"state":"hello","questions":{"select":{"type":"choice","instructions":"the","criteria":{"a":"hello","b":"world"}}}}),&[]).await).await;
    assert_eq!(result["answers"]["select"]["choice"], "a");
    let (_, _, values) = scrape(&router).await;
    assert_eq!(values["onnx_genai_llama_metrics_complete"], 0.0);
    assert!(
        !values.keys().any(|name| name.starts_with("llamacpp:")),
        "unknown profile forward semantics cannot be fabricated as zero"
    );
}
#[tokio::test]
async fn idle_persistent_session_is_not_a_processing_request() {
    let root = fixture(false);
    let (router, metrics) = router(root.path(), config(EngineDecodeBackend::Native));
    let created = value(call(&router, "POST", "/v1/sessions", Value::Null, &[]).await).await;
    assert!(created["id"].as_str().is_some());
    let (_, _, values) = scrape(&router).await;
    assert_complete(&values);
    assert_eq!(metric(&values, "requests_processing"), 0.0);
    assert_eq!(metrics.snapshot().processing, 0);
}
#[tokio::test]
async fn unload_reload_preserves_server_lifetime_totals_across_two_real_models() {
    let root = fixture(false);
    let c = config(EngineDecodeBackend::Native);
    let metrics = Arc::clone(&c.execution_metrics);
    let specs = ["a", "b"]
        .into_iter()
        .map(|id| ModelSpec {
            preset: None,
            id: id.into(),
            path: root.path().to_path_buf().into(),
            package_variant: None,
            eager: true,
            warmup: false,
            pinned: false,
        })
        .collect();
    let router = app(AppState::load_from_specs(specs, c).unwrap());
    for id in ["a", "b"] {
        let mut body = completion(2, false);
        body["model"] = json!(id);
        let result = value(call(&router, "POST", "/completion", body, &[]).await).await;
        assert_eq!(result["tokens"], json!([1, 1]));
    }
    idle(&metrics).await;
    let before = metrics.snapshot();
    assert_eq!(before.predicted_tokens, 4);
    assert_eq!(
        call(&router, "DELETE", "/v1/admin/models/a", Value::Null, &[])
            .await
            .status(),
        StatusCode::NO_CONTENT
    );
    let (_, _, values) = scrape(&router).await;
    assert_complete(&values);
    assert_eq!(metric(&values, "tokens_predicted_total"), 4.0);
    assert!(metric(&values, "n_tokens_max") >= 2.0);
    assert_eq!(
        call(&router, "POST", "/v1/admin/models/a/load", Value::Null, &[])
            .await
            .status(),
        StatusCode::OK
    );
    let mut body = completion(1, false);
    body["model"] = json!("a");
    value(call(&router, "POST", "/completion", body, &[]).await).await;
    idle(&metrics).await;
    assert_eq!(metrics.snapshot().predicted_tokens, 5);
}

#[tokio::test]
async fn actual_native_cache_reuse_counts_tokens_not_hit_requests() {
    let root = fixture(false);
    let (router, metrics) = router(root.path(), config(EngineDecodeBackend::Native));
    let created = value(call(&router, "POST", "/v1/sessions", Value::Null, &[]).await).await;
    let id = created["id"].as_str().unwrap();
    let body = json!({"prompt":[0,0,0],"max_tokens":2,"temperature":0,"ignore_eos":true,"cache_prompt":true});
    value(
        call(
            &router,
            "POST",
            "/v1/completions",
            body.clone(),
            &[("x-session-id", id)],
        )
        .await,
    )
    .await;
    idle(&metrics).await;
    let before = metrics.snapshot();
    value(
        call(
            &router,
            "POST",
            "/v1/completions",
            body,
            &[("x-session-id", id)],
        )
        .await,
    )
    .await;
    idle(&metrics).await;
    let after = metrics.snapshot();
    assert!(
        after.cached_tokens > before.cached_tokens,
        "a named-session reused prefix must be observed from the real cache decision"
    );
    assert!(after.prompt_tokens >= before.prompt_tokens);
    assert_eq!(after.predicted_tokens - before.predicted_tokens, 2);
    let (_, _, values) = scrape(&router).await;
    assert_complete(&values);
    assert_eq!(
        metric(&values, "prompt_tokens_cached_total"),
        after.cached_tokens as f64
    );
}
#[tokio::test]
async fn concurrent_http_scrapes_partition_one_actual_execution_window() {
    let root = fixture(false);
    let (router, metrics) = router(root.path(), config(EngineDecodeBackend::Native));
    value(call(&router, "POST", "/completion", completion(3, false), &[]).await).await;
    idle(&metrics).await;
    let (a, b) = tokio::join!(scrape(&router), scrape(&router));
    assert_complete(&a.2);
    assert_complete(&b.2);
    assert_eq!(metric(&a.2, "tokens_predicted_total"), 3.0);
    assert_eq!(metric(&b.2, "tokens_predicted_total"), 3.0);
    assert_eq!(
        [
            metric(&a.2, "prompt_tokens_seconds"),
            metric(&b.2, "prompt_tokens_seconds")
        ]
        .into_iter()
        .filter(|rate| *rate > 0.0)
        .count(),
        1
    );
}
#[tokio::test]
async fn real_post_forward_sampling_failure_retains_work_and_corrected_source_recovers() {
    let root = fixture(false);
    let path = root.path().join("model.onnx.textproto");
    let original = std::fs::read_to_string(&path).unwrap();
    let old = r#"raw_data: "\000\000\000\000\000\000\200?""#;
    assert_eq!(original.matches(old).count(), 1);
    let broken = original.replace(old, r#"raw_data: "\000\000\300\177\000\000\300\177""#);
    std::fs::write(&path, broken).unwrap();
    let c = config(EngineDecodeBackend::Native);
    let authority = Arc::clone(&c.execution_metrics);
    let (broken_router, _) = router(root.path(), c.clone());
    let mut body = completion(1, false);
    body["n_probs"] = json!(2);
    let response = call(&broken_router, "POST", "/completion", body, &[]).await;
    assert!(
        response.status().is_client_error() || response.status().is_server_error(),
        "NaN logits must not become a successful prediction"
    );
    let error = String::from_utf8(
        to_bytes(response.into_body(), 65536)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(error.contains("error"));
    idle(&authority).await;
    let before = authority.snapshot();
    assert!(
        before.ordinary_forwards > 0,
        "provider work happened before the probability/selection failure"
    );
    assert_eq!(before.predicted_tokens, 0);
    drop(broken_router);
    std::fs::write(path, original).unwrap();
    let (good_router, _) = router(root.path(), c);
    let result = value(
        call(
            &good_router,
            "POST",
            "/completion",
            completion(1, false),
            &[],
        )
        .await,
    )
    .await;
    assert_eq!(result["tokens"], json!([1]));
    idle(&authority).await;
    let after = authority.snapshot();
    assert!(after.ordinary_forwards > before.ordinary_forwards);
    assert_eq!(after.predicted_tokens, 1);
}

#[tokio::test]
async fn real_decoder_hidden_embeddings_count_prompt_work_without_predictions() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        let (router, metrics) = router(&root, config(backend));
        let result = value(
            call(
                &router,
                "POST",
                "/v1/embeddings",
                json!({"model":"metrics-fixture","input":[4,5]}),
                &[],
            )
            .await,
        )
        .await;
        assert!(
            !result["data"][0]["embedding"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert_eq!(result["usage"]["prompt_tokens"], 2);
        idle(&metrics).await;
        let (_, _, values) = scrape(&router).await;
        assert_complete(&values);
        assert_eq!(metric(&values, "prompt_tokens_total"), 2.0);
        assert_eq!(metric(&values, "tokens_predicted_total"), 0.0);
        assert!(metric(&values, "n_decode_total") > 0.0);
        assert!(metric(&values, "prompt_seconds_total") > 0.0);
    }
}
