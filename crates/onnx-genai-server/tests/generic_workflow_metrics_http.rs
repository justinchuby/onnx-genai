//! Real provider counters for declared interpreted decoder/selection chains.
#![cfg(all(
    feature = "native-backend",
    feature = "metrics",
    feature = "workflow-test-support"
))]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
type PhysicalTrace =
    Arc<Mutex<Vec<onnx_genai_engine::test_support::WorkflowProviderTestExecution>>>;
use tower::ServiceExt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FixtureVariant {
    Declared,
    UnknownHelper,
    UnprovenHistory,
    BadOutputWidth,
    ProviderRunFailure,
}
fn fixture(variant: FixtureVariant) -> tempfile::TempDir {
    fn copy(source: &std::path::Path, destination: &std::path::Path) {
        std::fs::create_dir_all(destination).unwrap();
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            let target = destination.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy(&entry.path(), &target)
            } else {
                std::fs::copy(entry.path(), target).unwrap();
            }
        }
    }
    let root = tempfile::tempdir().unwrap();
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/mixed_media_decoder");
    copy(&source, root.path());
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let image_id = metadata["package"]["tokenizer"]["special_tokens"]["image_token_id"]
        .as_u64()
        .unwrap();
    let tokenizer: Value =
        serde_json::from_slice(&std::fs::read(root.path().join("tokenizer.json")).unwrap())
            .unwrap();
    let image_token = tokenizer["model"]["vocab"]
        .as_object()
        .unwrap()
        .iter()
        .find_map(|(piece, id)| (id.as_u64() == Some(image_id)).then_some(piece))
        .unwrap();
    // A custom chat template must author the actual declared image marker;
    // serializing text content alone does not insert media placeholders.
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        json!({"chat_template":format!("{{{{ messages[-1].content }}}} {image_token}")})
            .to_string(),
    )
    .unwrap();
    if variant == FixtureVariant::UnknownHelper {
        metadata["pipeline"]["workflow"]["components"]["sequence_inputs"]
            .as_object_mut()
            .unwrap()
            .remove("contract");
    }
    if variant == FixtureVariant::UnprovenHistory {
        metadata["pipeline"]["workflow"]["components"]["kv_initializer"]["contract"]["parameters"]
            .as_object_mut()
            .unwrap()
            .remove("state_history");
    }
    let model_path = root.path().join("model.onnx.textproto");
    let mut model = std::fs::read_to_string(&model_path).unwrap();
    // The mixed fixture already uses its jointly conditioned Equal/Not KV
    // detector. Preserve it byte-for-byte for Native and explicit ORT.
    if matches!(
        variant,
        FixtureVariant::BadOutputWidth | FixtureVariant::ProviderRunFailure
    ) {
        assert_eq!(model.matches("output: \"logits\"").count(), 1);
        model = model.replace("output: \"logits\"", "output: \"metrics.full_logits\"");
        // Actual silence gives32 scores; signal gives31. Both providers really
        // finish, then the declared32-wide output validation rejects only signal.
        let head = r#"
  initializer {name:"metrics.reshape" dims:1 data_type:7 int64_data:1}
  initializer {name:"metrics.base_width" dims:1 data_type:7 int64_data:31}
  initializer {name:"metrics.starts" dims:1 data_type:7 int64_data:0}
  initializer {name:"metrics.axes" dims:1 data_type:7 int64_data:2}
  initializer {name:"metrics.steps" dims:1 data_type:7 int64_data:1}
  node {input:"audio.silent" output:"metrics.silent_i64" op_type:"Cast" attribute {name:"to" i:7 type:INT}}
  node {input:"metrics.silent_i64" input:"metrics.reshape" output:"metrics.silent_row" op_type:"Reshape"}
  node {input:"metrics.base_width" input:"metrics.silent_row" output:"metrics.width" op_type:"Add"}
"#;
        let tail = if variant == FixtureVariant::BadOutputWidth {
            r#"  node {input:"metrics.full_logits" input:"metrics.starts" input:"metrics.width" input:"metrics.axes" input:"metrics.steps" output:"logits" op_type:"Slice"}
"#
        } else {
            // Keep every output shape statically executable by both providers.
            // Silence gathers31 (valid); signal gathers32 (out of range).
            // A common shift preserves the actual target distribution/output.
            r#"  initializer {name:"metrics.index_limit" dims:1 data_type:7 int64_data:32}
  node {input:"metrics.index_limit" input:"metrics.silent_row" output:"metrics.index" op_type:"Sub"}
  node {input:"metrics.full_logits" input:"metrics.index" output:"metrics.checked_score" op_type:"Gather" attribute {name:"axis" i:2 type:INT}}
  node {input:"metrics.full_logits" input:"metrics.checked_score" output:"logits" op_type:"Add"}
"#
        };
        let anchor = "  name: \"main_graph\"";
        assert_eq!(model.matches(anchor).count(), 1);
        model = model.replacen(anchor, &format!("{head}{tail}{anchor}"), 1);
        let start = model.find("  output {\n    name: \"logits\"").unwrap();
        let end = start + model[start..].find("\n  }\n").unwrap() + 5;
        let declared = &model[start..end];
        assert_eq!(declared.matches("dim_value: 32").count(), 1);
        let dynamic = declared.replace("dim_value: 32", "dim_param: \"metrics_actual_vocabulary\"");
        model.replace_range(start..end, &dynamic);

        metadata["pipeline"]["workflow"]["components"]["decoder"]["ports"]["outputs"]["logits"]["shape"]
            [2] = json!(32);
    }
    std::fs::write(model_path, model).unwrap();
    std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
    root
}
fn router(
    root: &std::path::Path,
    backend: EngineDecodeBackend,
    gate: Option<onnx_genai_engine::test_support::WorkflowSelectionTestGate>,
) -> (
    axum::Router,
    Arc<onnx_genai_engine::execution_metrics::ExecutionMetrics>,
    PhysicalTrace,
) {
    static TRACE_INIT: std::sync::Once = std::sync::Once::new();
    TRACE_INIT.call_once(|| {
        let _ = tracing_subscriber::fmt()
            .with_env_filter("onnx_genai_engine::pipeline::execution_observation=debug,onnx_genai_engine::pipeline::workflow=debug")
            .with_ansi(false)
            .with_test_writer()
            .try_init();
    });
    let trace: PhysicalTrace = Default::default();
    let observed = Arc::clone(&trace);
    let metrics = Arc::new(onnx_genai_engine::execution_metrics::ExecutionMetrics::default());
    let state = AppState::load_with_config(
        root,
        Some("generic-metrics".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            execution_metrics: Arc::clone(&metrics),
            engine_config: EngineConfig {
                decode_backend: backend,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            }
            .with_workflow_selection_test_gate(gate)
            .with_workflow_provider_test_observer(Some(
                onnx_genai_engine::test_support::WorkflowProviderTestObserver::new(move |event| {
                    observed.lock().unwrap().push(event)
                }),
            )),
            ..Default::default()
        },
    )
    .unwrap();
    (app(state), metrics, trace)
}
fn audio(signal: bool) -> Vec<u8> {
    let data = (0..512)
        .map(|i| {
            if signal {
                0.5 * (i as f32 * 0.23).sin()
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    onnx_genai_preprocess::audio::encode_wav_f32(&data, 16000, 1).unwrap()
}
fn body(signal: bool, stream: bool) -> Value {
    let image = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision_images/black.png"),
    )
    .unwrap();
    json!({"messages":[{"role":"user","content":[{"type":"text","text":"hello"},{"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}",STANDARD.encode(image))}},{"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(audio(signal))}}]}],"max_tokens":3,"temperature":0,"stream":stream,"stream_options":{"include_usage":true}})
}
async fn request(router: axum::Router, signal: bool, stream: bool) -> (StatusCode, String) {
    let body = body(signal, stream);
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}
fn fixture_metadata() -> Value {
    serde_json::from_str(
        &std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../tests/fixtures/onnx_genai_workflows/mixed_media_decoder/inference_metadata.yaml",
        ))
        .unwrap(),
    )
    .unwrap()
}
fn prompt_positions() -> u64 {
    let metadata = fixture_metadata();
    let pixels = metadata["preprocessing"]["image"]["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|output| output["content"] == "pixels")
        .unwrap();
    let patches = pixels["contract"]["shape"][0].as_u64().unwrap();
    let positions = 1 + patches;
    assert_eq!(
        positions, 5,
        "this exact fixture has one hello token and four actual image patch positions"
    );
    positions
}
fn assert_physical_trace(trace: &PhysicalTrace, widths: &[u64], past: &[u64]) {
    let metadata = fixture_metadata();
    let decoder = &metadata["pipeline"]["workflow"]["components"]["decoder"];
    let sequence_port = decoder["ports"]["roles"]
        .as_object()
        .unwrap()
        .iter()
        .find(|(_, role)| **role == "token_ids")
        .unwrap()
        .0;
    let group =
        &metadata["pipeline"]["workflow"]["serving"]["state_service"]["groups"]["decoder_kv"];
    let axis = group["sequence_axis"].as_u64().unwrap() as usize;
    let events = trace.lock().unwrap();
    assert_eq!(events.len(), widths.len());
    assert_eq!(widths.len(), past.len());
    for ((event, width), past) in events.iter().zip(widths).zip(past) {
        assert_eq!(event.component, "decoder");
        assert_eq!(event.input_shapes[sequence_port][1], *width as i64);
        for alias in group["ports"]["decoder"].as_object().unwrap().values() {
            let port = alias["input"].as_str().unwrap();
            assert_eq!(
                event.input_shapes[port][axis], *past as i64,
                "actual provider input {port}"
            );
        }
    }
}

fn assert_text(wire: &str, stream: bool, word: &str) {
    let mut content = String::new();
    if stream {
        assert_eq!(
            wire.lines().filter(|line| *line == "data: [DONE]").count(),
            1
        );
        for line in wire
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|line| *line != "[DONE]")
        {
            let value: Value = serde_json::from_str(line).unwrap();
            assert!(value.get("error").is_none(), "{wire}");
            for choice in value["choices"].as_array().into_iter().flatten() {
                content.push_str(choice["delta"]["content"].as_str().unwrap_or(""));
            }
            if !value["usage"].is_null() {
                assert_eq!(value["usage"]["completion_tokens"], 3);
                assert_eq!(value["usage"]["prompt_tokens"], prompt_positions());
            }
        }
    } else {
        let value: Value = serde_json::from_str(wire).unwrap();
        content = value["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .into();
        assert_eq!(value["usage"]["completion_tokens"], 3);
        assert_eq!(value["usage"]["prompt_tokens"], prompt_positions());
    }
    assert_eq!(content.trim(), [word; 3].join(" "));
}

#[tokio::test]
async fn declared_native_and_ort_provider_phases_tokens_context_and_rate_match_real_http() {
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        let root = fixture(FixtureVariant::Declared);
        let (router, metrics, trace) = router(root.path(), backend, None);
        for stream in [false, true] {
            trace.lock().unwrap().clear();
            let before = metrics.snapshot();
            let (status, wire) = request(router.clone(), false, stream).await;
            assert_eq!(status, StatusCode::OK, "{backend:?}: {wire}");
            assert_text(&wire, stream, "world");
            let after = metrics.snapshot();
            assert_eq!(
                after.prompt_tokens - before.prompt_tokens,
                prompt_positions()
            );
            assert_eq!(after.predicted_tokens - before.predicted_tokens, 3);
            assert_eq!(after.ordinary_forwards - before.ordinary_forwards, 3);
            assert_eq!(after.busy_slots - before.busy_slots, 3);
            assert_eq!(after.maximum_context, prompt_positions() + 2);
            assert_eq!(after.cached_tokens, 0);
            assert!(after.prompt_ns > before.prompt_ns && after.predicted_ns > before.predicted_ns);
            assert_eq!(after.unclassified_forwards, 0);
            assert_eq!(after.incomplete_observations, 0);
            assert_eq!(
                after.window_generation_steps - before.window_generation_steps,
                2
            );
            assert_eq!((after.deferred, after.processing), (0, 0));
            assert_physical_trace(
                &trace,
                &[prompt_positions(), 1, 1],
                &[0, prompt_positions(), prompt_positions() + 1],
            );
        }
    }
}

#[tokio::test]
async fn unknown_actual_helper_keeps_outputs_and_decoder_work_but_refuses_complete_coverage() {
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        for variant in [
            FixtureVariant::UnknownHelper,
            FixtureVariant::UnprovenHistory,
        ] {
            let root = fixture(variant);
            let (router, metrics, trace) = router(root.path(), backend, None);
            let (status, wire) = request(router, false, false).await;
            assert_eq!(status, StatusCode::OK, "{backend:?}, {variant:?}: {wire}");
            assert_text(&wire, false, "world");
            let snapshot = metrics.snapshot();
            assert_eq!(snapshot.predicted_tokens, 3);
            if variant == FixtureVariant::UnknownHelper {
                assert_eq!(snapshot.ordinary_forwards, 3);
                assert_eq!(snapshot.prompt_tokens, prompt_positions());
                assert_physical_trace(
                    &trace,
                    &[prompt_positions(), 1, 1],
                    &[0, prompt_positions(), prompt_positions() + 1],
                );
                assert!(snapshot.unclassified_forwards > 0);
                assert_eq!(snapshot.incomplete_observations, 0);
            } else {
                // The exact same real graphs and materialized KV produce
                // world3, but a zero cache alone supplies no full-history proof.
                assert_eq!(snapshot.ordinary_forwards, 0);
                assert_eq!(snapshot.prompt_tokens, 0);
                assert_eq!(snapshot.maximum_context, 0);
                assert_eq!(snapshot.unclassified_forwards, 3);
                assert!(snapshot.incomplete_observations > 0);
                assert!(
                    trace.lock().unwrap().is_empty(),
                    "no known decoder receipt may be invented"
                );
            }
        }
    }
}

#[tokio::test]
async fn actual_provider_success_before_bad_output_keeps_work_and_rolls_back_for_same_owner_retry()
{
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        for variant in [
            FixtureVariant::BadOutputWidth,
            FixtureVariant::ProviderRunFailure,
        ] {
            let root = fixture(variant);
            let (router, metrics, trace) = router(root.path(), backend, None);
            let (status, wire) = request(router.clone(), true, true).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "SSE is admitted before actual provider execution ({backend:?}, {variant:?}): {wire}"
            );
            assert!(wire.contains("error"), "{wire}");
            if variant == FixtureVariant::BadOutputWidth {
                assert!(wire.contains("32") && wire.contains("31"), "{wire}");
            } else {
                assert!(
                    wire.contains("Gather")
                        && wire.contains("32")
                        && (wire.contains("out of range") || wire.contains("bounds")),
                    "must be the actual data-dependent provider execution error, not load/shape-inference refusal: {wire}"
                );
            }
            assert!(
                !wire.contains("\"content\":\"hello") && !wire.contains("\"content\":\"world"),
                "failed provisional output leaked: {wire}"
            );
            let failed = metrics.snapshot();
            assert_eq!(failed.predicted_tokens, 0);
            assert_eq!(failed.unclassified_forwards, 0);
            assert_eq!((failed.deferred, failed.processing), (0, 0));
            if variant == FixtureVariant::BadOutputWidth {
                assert_eq!(failed.ordinary_forwards, 1);
                assert_eq!(failed.prompt_tokens, prompt_positions());
                assert!(failed.prompt_ns > 0);
                assert_eq!(failed.incomplete_observations, 0);
                assert_physical_trace(&trace, &[prompt_positions()], &[0]);
            } else {
                assert_eq!(failed.ordinary_forwards, 0);
                assert_eq!(failed.prompt_tokens, 0);
                assert_eq!(failed.prompt_ns, 0);
                assert_eq!(
                    failed.incomplete_observations, 1,
                    "partial failed run is unknown, not a fictional completed forward"
                );
                assert!(
                    trace.lock().unwrap().is_empty(),
                    "only successful providers publish completed receipts"
                );
            }
            let (status, wire) = request(router, false, false).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "same router/physical owner healthy retry ({backend:?}, {variant:?}): {wire}"
            );
            assert_text(&wire, false, "world");
            let retried = metrics.snapshot();
            assert_eq!(retried.predicted_tokens, 3);
            assert_eq!(retried.maximum_context, prompt_positions() + 2);
            if variant == FixtureVariant::BadOutputWidth {
                assert_eq!(retried.ordinary_forwards, 4);
                assert_eq!(retried.prompt_tokens, 2 * prompt_positions());
                assert_eq!(retried.incomplete_observations, 0);
                assert_physical_trace(
                    &trace,
                    &[prompt_positions(), prompt_positions(), 1, 1],
                    &[0, 0, prompt_positions(), prompt_positions() + 1],
                );
            } else {
                assert_eq!(retried.ordinary_forwards, 3);
                assert_eq!(retried.prompt_tokens, prompt_positions());
                assert_eq!(
                    retried.incomplete_observations, 1,
                    "healthy retry cannot erase earlier unknown partial work"
                );
                assert_physical_trace(
                    &trace,
                    &[prompt_positions(), 1, 1],
                    &[0, prompt_positions(), prompt_positions() + 1],
                );
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_actual_provider_selection_gap_cancel_flushes_zero_output_rate_and_retries_cleanly() {
    use std::sync::{
        Condvar,
        atomic::{AtomicBool, Ordering},
    };
    use std::time::Duration;
    use tokio_stream::StreamExt;
    #[derive(Default)]
    struct State {
        entered: bool,
        cancelled: bool,
        release: bool,
        timed_out: bool,
    }
    type Gate = Arc<(Mutex<State>, Condvar)>;
    struct Release(Gate);
    impl Drop for Release {
        fn drop(&mut self) {
            let (lock, cv) = &*self.0;
            lock.lock().unwrap().release = true;
            cv.notify_all();
        }
    }
    async fn wait(shared: Gate, cancelled: bool) {
        tokio::time::timeout(
            Duration::from_secs(15),
            tokio::task::spawn_blocking(move || {
                let (lock, cv) = &*shared;
                let state = lock.lock().unwrap();
                let (state, result) = cv
                    .wait_timeout_while(state, Duration::from_secs(10), |state| {
                        if cancelled {
                            !state.cancelled
                        } else {
                            !state.entered
                        }
                    })
                    .unwrap();
                assert!(
                    !result.timed_out() && !state.timed_out,
                    "actual provider/generation cancellation must drive this observation"
                );
            }),
        )
        .await
        .unwrap()
        .unwrap();
    }
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        let root = fixture(FixtureVariant::Declared);
        let shared: Gate = Default::default();
        let held = Arc::clone(&shared);
        let once = AtomicBool::new(false);
        let gate =
            onnx_genai_engine::test_support::WorkflowSelectionTestGate::new(move |step, probe| {
                if step != 1 || once.swap(true, Ordering::AcqRel) {
                    return;
                }
                let probe = probe.expect("observe the real active driver's cancellation authority");
                let (lock, cv) = &*held;
                let mut state = lock.lock().unwrap();
                state.entered = true;
                cv.notify_all();
                let deadline = std::time::Instant::now() + Duration::from_secs(15);
                while !state.release {
                    if probe.observe().unwrap() {
                        state.cancelled = true;
                        cv.notify_all();
                        break;
                    }
                    if std::time::Instant::now() >= deadline {
                        state.timed_out = true;
                        cv.notify_all();
                        break;
                    }
                    state = cv.wait_timeout(state, Duration::from_millis(10)).unwrap().0;
                }
            });
        let _release = Release(Arc::clone(&shared));
        let (router, metrics, trace) = router(root.path(), backend, Some(gate));
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body(false, true).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut stream = response.into_body().into_data_stream();
        wait(Arc::clone(&shared), false).await;
        let mut prefix = String::new();
        for _ in 0..4 {
            match tokio::time::timeout(Duration::from_millis(20), stream.next()).await {
                Err(_) => break,
                Ok(Some(Ok(bytes))) => prefix.push_str(std::str::from_utf8(&bytes).unwrap()),
                other => {
                    panic!("stream ended/failed while its actual provider is gated: {other:?}")
                }
            }
        }
        assert!(
            !prefix.contains("world") && !prefix.contains("hello"),
            "provisional selected token leaked before commit: {prefix}"
        );
        let mid = metrics.scrape();
        assert_eq!(mid.ordinary_forwards, 2);
        assert_eq!(mid.prompt_tokens, prompt_positions());
        assert_eq!(mid.predicted_tokens, 1);
        assert!(mid.predicted_ns > 0);
        assert_eq!(
            (mid.window_generation_ns, mid.window_generation_steps),
            (0, 0)
        );
        assert_physical_trace(&trace, &[prompt_positions(), 1], &[0, prompt_positions()]);
        drop(stream);
        wait(Arc::clone(&shared), true).await;
        {
            let state = shared.0.lock().unwrap();
            assert!(
                !state.release && !state.timed_out,
                "only actual disconnect cancellation may release this forward"
            );
        }
        tokio::time::timeout(Duration::from_secs(5), async {
            while metrics.snapshot().processing != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        let aborted = metrics.scrape();
        assert_eq!(aborted.ordinary_forwards, 2);
        assert_eq!(aborted.predicted_tokens, 1);
        assert!(aborted.window_generation_ns > 0);
        assert_eq!(aborted.window_generation_steps, 0);
        assert_eq!(aborted.incomplete_observations, 0);
        assert_eq!(aborted.unclassified_forwards, 0);
        assert_eq!(aborted.deferred, 0);
        let (status, wire) = request(router, true, false).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "same-owner changed-waveform retry: {wire}"
        );
        assert_text(&wire, false, "hello");
        assert_physical_trace(
            &trace,
            &[prompt_positions(), 1, prompt_positions(), 1, 1],
            &[
                0,
                prompt_positions(),
                0,
                prompt_positions(),
                prompt_positions() + 1,
            ],
        );
        let retried = metrics.snapshot();
        assert_eq!(retried.ordinary_forwards, 5);
        assert_eq!(retried.prompt_tokens, 2 * prompt_positions());
        assert_eq!(retried.predicted_tokens, 4);
        assert_eq!(retried.maximum_context, prompt_positions() + 2);
    }
}
