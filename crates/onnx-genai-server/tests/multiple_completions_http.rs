//! Real Native CPU generations on a one-owner service, not duplicated responses.
#![cfg(feature = "native-backend")]
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use onnx_genai_server::{AppState, ServerConfig, app};
use serde_json::{Value, json};
use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
use tower::ServiceExt;
mod decoder {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_ngram_decoder.rs"
    ));
}
fn router() -> (
    tempfile::TempDir,
    Router,
    Arc<AtomicUsize>,
    Arc<onnx_genai_engine::execution_metrics::ExecutionMetrics>,
) {
    let root = tempfile::tempdir().unwrap();
    decoder::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
    )
    .unwrap();
    let commits = Arc::new(AtomicUsize::new(0));
    let metrics = Arc::new(onnx_genai_engine::execution_metrics::ExecutionMetrics::default());
    let seen = commits.clone();
    let mut engine_config = onnx_genai_engine::EngineConfig {
        decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
        native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    engine_config.set_native_stream_test_gate(Some(
        onnx_genai_engine::test_support::NativeStreamTestGate::new(move |count, _| {
            seen.fetch_add(count, Ordering::SeqCst);
        }),
    ));
    let state = AppState::load_with_config(
        root.path(),
        Some("samples".into()),
        ServerConfig {
            engine_config,
            execution_metrics: metrics.clone(),
            max_completion_prompts: std::num::NonZeroUsize::new(4).unwrap(),
            ..Default::default()
        },
    )
    .unwrap();
    (root, app(state), commits, metrics)
}
async fn request(
    router: &Router,
    path: &str,
    body: Value,
    header: Option<(&str, &str)>,
) -> (StatusCode, String) {
    let mut request = Request::post(path).header("content-type", "application/json");
    if let Some((key, value)) = header {
        request = request.header(key, value);
    }
    let response = router
        .clone()
        .oneshot(request.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        to_bytes(response.into_body(), 8 * 1024 * 1024),
    )
    .await
    .unwrap()
    .unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}
fn base() -> Value {
    json!({"prompt":[22,23,24],"max_tokens":4,"temperature":1,"cache_prompt":false,"top_k":2,"top_p":1,"min_p":0,"logit_bias":{"23":28},"seed":4294967295u64})
}
fn native_base() -> Value {
    let mut body = base();
    body["return_tokens"] = json!(true);
    body
}
fn events(wire: &str) -> Vec<Value> {
    wire.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_samples_are_independent_seeded_generations_on_one_owner() {
    let (_root, router, commits, metrics) = router();
    let baseline = metrics.snapshot();
    let (status, wire) = request(&router, "/completion", native_base(), None).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let one: Value = serde_json::from_str(&wire).unwrap();
    let mut child = native_base();
    child["seed"] = json!(0);
    let (status, wire) = request(&router, "/completion", child, None).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let two: Value = serde_json::from_str(&wire).unwrap();
    let before = metrics.snapshot();
    let independent_forwards = before.ordinary_forwards - baseline.ordinary_forwards;
    assert!(
        independent_forwards >= 2,
        "both independent baseline requests actually execute Native providers"
    );
    assert_eq!(before.predicted_tokens - baseline.predicted_tokens, 8);
    let mut multiple = native_base();
    multiple["n_cmpl"] = json!(2);
    let (status, wire) = request(&router, "/completion", multiple.clone(), None).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let values: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(values.as_array().unwrap().len(), 2);
    for (i, expected) in [one, two].iter().enumerate() {
        assert_eq!(values[i]["index"], i);
        assert_eq!(values[i]["tokens"], expected["tokens"]);
        assert_eq!(values[i]["tokens_predicted"], 4);
    }
    let after = metrics.snapshot();
    assert_eq!(
        after.ordinary_forwards - before.ordinary_forwards,
        independent_forwards,
        "n2 executes the same actual cold Native forwards as two independent n1 samples"
    );
    assert_eq!(after.predicted_tokens - before.predicted_tokens, 8);
    assert_eq!(
        commits.load(Ordering::SeqCst),
        0,
        "buffered path does not use the streaming-only test hook"
    );
    let (_, again) = request(&router, "/completion", multiple, None).await;
    let again: Value = serde_json::from_str(&again).unwrap();
    assert_eq!(again[0]["tokens"], values[0]["tokens"]);
    assert_eq!(again[1]["tokens"], values[1]["tokens"]);
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn openai_samples_prompt_major_usage_and_single_final_done() {
    let (_root, router, _, _) = router();
    let mut body = base();
    body["prompt"] = json!([[22, 23, 24], [22, 23]]);
    body["n"] = json!(2);
    let (status, wire) = request(&router, "/v1/completions", body.clone(), None).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let value: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(value["choices"].as_array().unwrap().len(), 4);
    assert_eq!(
        value["usage"],
        json!({"prompt_tokens":5,"completion_tokens":16,"total_tokens":21})
    );
    for i in 0..4 {
        assert_eq!(value["choices"][i]["index"], i);
    }
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage":true});
    let (status, wire) = request(&router, "/v1/completions", body, None).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    assert_eq!(wire.matches("data: [DONE]").count(), 1, "{wire}");
    let mut values = Vec::new();
    let mut publications = 0;
    for frame in wire.split("\n\n") {
        let kind = frame.lines().find_map(|line| line.strip_prefix("event: "));
        let data = frame
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .collect::<Vec<_>>()
            .join("\n");
        if data.is_empty() {
            continue;
        }
        if data == "[DONE]" {
            assert!(kind.is_none(), "{frame}");
            continue;
        }
        let event: Value = serde_json::from_str(&data).unwrap();
        assert!(event["error"].is_null(), "{frame}");
        match kind {
            Some("workflow_output") => {
                assert!(
                    event["prompt_index"]
                        .as_u64()
                        .is_some_and(|index| index < 4),
                    "{frame}"
                );
                assert!(!event["publication"].is_null(), "{frame}");
                assert!(
                    event.get("id").is_none() && event.get("created").is_none(),
                    "publication identity stays separate from completion identity: {frame}"
                );
                publications += 1;
            }
            None => {
                assert!(
                    event["choices"].is_array(),
                    "ordinary completion event must carry choices: {frame}"
                );
                values.push(event);
            }
            Some(other) => panic!("unexpected successful completion SSE event {other}: {frame}"),
        }
    }
    let buffered_publications = value["workflow_outputs"].as_array().unwrap();
    assert!(
        !buffered_publications.is_empty(),
        "fixture must exercise real workflow publications"
    );
    assert_eq!(
        publications,
        buffered_publications.len(),
        "stream preserves every actual named workflow publication"
    );
    let usage = values
        .iter()
        .filter_map(|value| value.get("usage"))
        .collect::<Vec<_>>();
    assert_eq!(usage.len(), 4, "stream keeps one actual usage per sample");
    for (i, prompt) in [3, 3, 2, 2].into_iter().enumerate() {
        assert_eq!(usage[i]["prompt_tokens"], prompt);
        assert_eq!(usage[i]["completion_tokens"], 4);
    }
    let mut finishes = vec![];
    let id = &values[0]["id"];
    let created = &values[0]["created"];
    assert!(id.is_string() && created.as_u64().is_some());
    for value in &values {
        assert_eq!(&value["id"], id);
        assert_eq!(&value["created"], created);
        for choice in value["choices"].as_array().unwrap() {
            if !choice["finish_reason"].is_null() {
                finishes.push(choice["index"].as_u64().unwrap());
            }
        }
    }
    assert_eq!(finishes, vec![0, 1, 2, 3]);
    assert!(wire.rfind("[DONE]").unwrap() > wire.rfind("completion_tokens").unwrap());
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_samples_use_real_single_choice_parsers_and_rejections_retry_healthily() {
    let (_root, router, commits, metrics) = router();
    let body = json!({"messages":[{"role":"user","content":"tok22 tok23 tok24"}],"n":2,"max_tokens":4,"temperature":0,"cache_prompt":false});
    let baseline_before = metrics.snapshot();
    let mut baseline_request = body.clone();
    baseline_request.as_object_mut().unwrap().remove("n");
    let (status, baseline_wire) =
        request(&router, "/v1/chat/completions", baseline_request, None).await;
    assert_eq!(status, StatusCode::OK, "{baseline_wire}");
    let baseline_value: Value = serde_json::from_str(&baseline_wire).unwrap();
    let buffered_before = metrics.snapshot();
    let greedy_single_forwards =
        buffered_before.ordinary_forwards - baseline_before.ordinary_forwards;
    assert!(greedy_single_forwards > 0);
    assert_eq!(
        buffered_before.predicted_tokens - baseline_before.predicted_tokens,
        4
    );
    let (status, wire) = request(&router, "/v1/chat/completions", body.clone(), None).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let value: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(value["choices"].as_array().unwrap().len(), 2);
    let buffered_after = metrics.snapshot();
    assert_eq!(
        buffered_after.predicted_tokens - buffered_before.predicted_tokens,
        8,
        "identical buffered greedy samples commit all tokens independently"
    );
    assert_eq!(
        buffered_after.ordinary_forwards - buffered_before.ordinary_forwards,
        greedy_single_forwards * 2,
        "two cold greedy samples execute twice the measured independent n1 Native forwards"
    );
    for choice in value["choices"].as_array().unwrap() {
        assert_eq!(choice["message"], baseline_value["choices"][0]["message"]);
    }
    for key in ["n", "n_cmpl"] {
        for invalid in [json!(0), json!(-1), json!(true), json!(1.5), json!(1000000)] {
            let mut bad = base();
            bad[key] = invalid;
            bad["stream"] = json!(true);
            let (status, wire) = request(&router, "/completion", bad, None).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
            assert!(!wire.contains("[DONE]"));
        }
    }
    let before = commits.load(Ordering::SeqCst);
    let mut too_many_outputs = base();
    too_many_outputs["n"] = json!(2);
    too_many_outputs["prompt"] = json!([[22], [23], [24]]);
    let (status, wire) = request(&router, "/completion", too_many_outputs, None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
    assert!(wire.contains("completion-output item limit"), "{wire}");
    assert_eq!(
        commits.load(Ordering::SeqCst),
        before,
        "expanded count refused before any generation"
    );
    let (status, wire) = request(
        &router,
        "/v1/chat/completions",
        body,
        Some(("x-session-id", "ambiguous")),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
    assert!(wire.contains("independent histories"));
    assert_eq!(commits.load(Ordering::SeqCst), before);
    let (status, wire) = request(&router, "/completion", base(), None).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tcp_disconnect_cancels_active_sample_and_never_starts_remaining_sample() {
    use std::sync::{Condvar, Mutex, atomic::AtomicBool};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    let root = tempfile::tempdir().unwrap();
    decoder::build_cycle(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        ["tok22", "tok23", "tok24"],
    )
    .unwrap();
    let gate = Arc::new((
        Mutex::new((
            None::<onnx_genai_engine::test_support::NativeStreamTestCancellation>,
            false,
        )),
        Condvar::new(),
    ));
    let first = Arc::new(AtomicBool::new(true));
    let commits = Arc::new(AtomicUsize::new(0));
    let metrics = Arc::new(onnx_genai_engine::execution_metrics::ExecutionMetrics::default());
    let callback_gate = gate.clone();
    let callback_first = first.clone();
    let callback_commits = commits.clone();
    let mut config = onnx_genai_engine::EngineConfig {
        decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
        native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    config.set_native_stream_test_gate(Some(
        onnx_genai_engine::test_support::NativeStreamTestGate::new(move |count, cancel| {
            callback_commits.fetch_add(count, Ordering::SeqCst);
            if callback_first.swap(false, Ordering::SeqCst) {
                let (lock, wake) = &*callback_gate;
                let mut state = lock.lock().unwrap();
                state.0 = Some(cancel);
                wake.notify_all();
                let (state, timeout) = wake
                    .wait_timeout_while(state, std::time::Duration::from_secs(15), |s| !s.1)
                    .unwrap();
                assert!(
                    !timeout.timed_out(),
                    "test must release actual owner after checking cancellation"
                );
                drop(state);
            }
        }),
    ));
    let state = AppState::load_with_config(
        root.path(),
        Some("samples".into()),
        ServerConfig {
            engine_config: config,
            execution_metrics: metrics.clone(),
            ..Default::default()
        },
    )
    .unwrap();
    let router = app(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let served = router.clone();
    let server = tokio::spawn(async move { axum::serve(listener, served).await.unwrap() });
    let mut body = native_base();
    body["stream"] = json!(true);
    body["n"] = json!(2);
    let body = body.to_string();
    let mut socket = tokio::net::TcpStream::connect(address).await.unwrap();
    socket.write_all(format!("POST /completion HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",body.len()).as_bytes()).await.unwrap();
    let mut reader = BufReader::new(socket);
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let mut line = String::new();
        loop {
            line.clear();
            assert_ne!(reader.read_line(&mut line).await.unwrap(), 0);
            if let Some(data) = line.trim().strip_prefix("data: ") {
                let value: Value = serde_json::from_str(data).unwrap();
                if value["tokens"]
                    .as_array()
                    .is_some_and(|tokens| !tokens.is_empty())
                {
                    break;
                }
            }
        }
    })
    .await
    .unwrap();
    drop(reader);
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            let cancelled = gate
                .0
                .lock()
                .unwrap()
                .0
                .as_ref()
                .is_some_and(|cancel| cancel.observe().unwrap());
            if cancelled {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    let committed_before_release = commits.load(Ordering::SeqCst);
    {
        let mut state = gate.0.lock().unwrap();
        state.1 = true;
        gate.1.notify_all();
    }
    // A healthy request waits for the real owner cleanup through normal admission.
    let healthy_before = metrics.snapshot();
    let (status, wire) = request(&router, "/completion", native_base(), None).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    assert_eq!(
        commits.load(Ordering::SeqCst),
        committed_before_release,
        "cancelled request must not schedule its second sample"
    );
    let healthy_after = metrics.snapshot();
    let healthy_forwards = healthy_after.ordinary_forwards - healthy_before.ordinary_forwards;
    assert!(healthy_forwards > 0);
    assert_eq!(
        healthy_after.predicted_tokens - healthy_before.predicted_tokens,
        4
    );
    let mut retry = native_base();
    retry["n"] = json!(2);
    let (status, wire) = request(&router, "/completion", retry, None).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let value: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(value.as_array().unwrap().len(), 2);
    let retry_after = metrics.snapshot();
    assert_eq!(
        retry_after.ordinary_forwards - healthy_after.ordinary_forwards,
        healthy_forwards * 2
    );
    assert_eq!(
        retry_after.predicted_tokens - healthy_after.predicted_tokens,
        8
    );
    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_projection_is_applied_after_private_branch_final_and_index() {
    let (_root, router, commits, _) = router();
    let mut body = native_base();
    body["n"] = json!(2);
    body["response_fields"] = json!(["content"]);
    let (status, wire) = request(&router, "/completion", body.clone(), None).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let value: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(value.as_array().unwrap().len(), 2);
    assert!(
        value
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v.as_object().unwrap().len() == 1 && v["content"].is_string())
    );
    let before = commits.load(Ordering::SeqCst);
    body["stream"] = json!(true);
    let (status, wire) = request(&router, "/completion", body, None).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let values = events(&wire);
    assert!(
        values
            .iter()
            .all(|v| v.as_object().unwrap().len() == 1 && v["content"].is_string()),
        "{wire}"
    );
    assert_eq!(commits.load(Ordering::SeqCst) - before, 8);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn later_branch_admission_failure_has_error_without_success_done_and_retry() {
    let (_root, router, commits, metrics) = router();
    let mut body = base();
    body["n"] = json!(2);
    body["stream"] = json!(true);
    // Valid wire token IDs but deliberately beyond the authored context window.
    // The later logical prompt fails its real existing output/context admission.
    body["prompt"] = json!([[22], vec![22; 1024]]);
    let before = commits.load(Ordering::SeqCst);
    let (status, wire) = request(&router, "/v1/completions", body, None).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "first real branches were admitted: {wire}"
    );
    assert!(
        !wire.contains("[DONE]"),
        "failed aggregate must not publish successful DONE: {wire}"
    );
    let values = events(&wire);
    assert!(values.iter().any(|v| !v["error"].is_null()), "{wire}");
    assert_eq!(
        commits.load(Ordering::SeqCst) - before,
        8,
        "only the first logical prompt's two samples execute"
    );
    let buffered_before = metrics.snapshot();
    let mut buffered = base();
    buffered["n"] = json!(2);
    buffered["prompt"] = json!([[22], vec![22; 1024]]);
    let (status, wire) = request(&router, "/v1/completions", buffered, None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
    assert!(
        !wire.contains("data:"),
        "buffered failure must stay an HTTP JSON error: {wire}"
    );
    let error: Value = serde_json::from_str(&wire).unwrap();
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|message| !message.is_empty()),
        "{wire}"
    );
    assert!(
        error.get("choices").is_none(),
        "failed buffered request must not expose partial success choices: {wire}"
    );
    let buffered_after = metrics.snapshot();
    assert_eq!(
        buffered_after.predicted_tokens - buffered_before.predicted_tokens,
        8,
        "only the valid logical prompt's two buffered samples execute before later admission fails"
    );
    assert!(buffered_after.ordinary_forwards > buffered_before.ordinary_forwards);
    assert_eq!(
        commits.load(Ordering::SeqCst) - before,
        8,
        "buffered work must not be counted by the streaming-only hook"
    );
    let (status, wire) = request(&router, "/completion", base(), None).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let healthy: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(healthy["stop"], true);
    assert_eq!(healthy["tokens_predicted"], 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tcp_disconnect_while_sample_queued_behind_another_owner_never_executes_either_sample() {
    use std::sync::{Condvar, Mutex, atomic::AtomicBool};
    use tokio::io::AsyncWriteExt;
    // The real first stream holds the only owner after one actual commit.
    let root = tempfile::tempdir().unwrap();
    decoder::build_cycle(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        ["tok22", "tok23", "tok24"],
    )
    .unwrap();
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    struct ReleaseOnDrop(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            *self.0.0.lock().unwrap() = true;
            self.0.1.notify_all();
        }
    }
    let release_on_exit = ReleaseOnDrop(release.clone());
    let entered = Arc::new(tokio::sync::Notify::new());
    let first = Arc::new(AtomicBool::new(true));
    let commits = Arc::new(AtomicUsize::new(0));
    let mut config = onnx_genai_engine::EngineConfig {
        decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
        native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    let (seen, once, started, waiting) = (
        commits.clone(),
        first.clone(),
        entered.clone(),
        release.clone(),
    );
    config.set_native_stream_test_gate(Some(
        onnx_genai_engine::test_support::NativeStreamTestGate::new(move |count, _| {
            seen.fetch_add(count, Ordering::SeqCst);
            if once.swap(false, Ordering::SeqCst) {
                started.notify_one();
                let (lock, wake) = &*waiting;
                let released = lock.lock().unwrap();
                let (released, timeout) = wake
                    .wait_timeout_while(released, std::time::Duration::from_secs(45), |value| {
                        !*value
                    })
                    .unwrap();
                drop(released);
                assert!(
                    !timeout.timed_out(),
                    "release occupying request only after queued-disconnect witness"
                );
            }
        }),
    ));
    let state = AppState::load_with_config(
        root.path(),
        Some("samples".into()),
        ServerConfig {
            engine_config: config,
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            max_queue_depth: 4,
            max_completion_prompts: std::num::NonZeroUsize::new(4).unwrap(),
            ..Default::default()
        },
    )
    .unwrap();
    // This observes actual Hyper/Axum request-future cancellation before admission;
    // it never cancels a driver, generates output or substitutes a queue event.
    struct PendingHttp<F> {
        inner: Option<std::pin::Pin<Box<F>>>,
        cancelled: Option<tokio::sync::oneshot::Sender<()>>,
    }
    impl<F> Drop for PendingHttp<F> {
        fn drop(&mut self) {
            // Destroy the queued handler and its event receiver before notifying
            // another runtime thread that releasing the occupied owner is safe.
            drop(self.inner.take());
            if let Some(signal) = self.cancelled.take() {
                let _ = signal.send(());
            }
        }
    }
    impl<F: std::future::Future> std::future::Future for PendingHttp<F> {
        type Output = F::Output;
        fn poll(
            self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Self::Output> {
            let this = self.get_mut();
            match this.inner.as_mut().unwrap().as_mut().poll(cx) {
                std::task::Poll::Ready(value) => {
                    drop(this.inner.take());
                    drop(this.cancelled.take()); // Normal completion is no cancellation witness.
                    std::task::Poll::Ready(value)
                }
                std::task::Poll::Pending => std::task::Poll::Pending,
            }
        }
    }
    let (cancelled, observed_cancel) = tokio::sync::oneshot::channel();
    let cancelled = Arc::new(Mutex::new(Some(cancelled)));
    let router = app(state).layer(axum::middleware::from_fn(
        move |request: Request<Body>, next: axum::middleware::Next| {
            let probe = request.headers().contains_key("x-nxrt-observe-queued-drop");
            PendingHttp {
                inner: Some(Box::pin(next.run(request))),
                cancelled: if probe {
                    cancelled.lock().unwrap().take()
                } else {
                    None
                },
            }
        },
    ));
    async fn turns(router: &Router) -> u64 {
        let response = router
            .clone()
            .oneshot(Request::get("/v1/status").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let status: Value = serde_json::from_slice(&bytes).unwrap();
        let workers = status["workers"].as_array().unwrap();
        assert_eq!(workers.len(), 1, "one actual physical owner: {status}");
        assert_eq!(workers[0]["model_id"], "samples");
        workers[0]["active_turns"].as_u64().unwrap()
    }
    let occupied_router = router.clone();
    let occupying = tokio::spawn(async move {
        let mut body = native_base();
        body["stream"] = json!(true);
        let response = occupied_router
            .oneshot(
                Request::post("/completion")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = tokio::time::timeout(
            std::time::Duration::from_secs(45),
            to_bytes(response.into_body(), 8 * 1024 * 1024),
        )
        .await
        .unwrap()
        .unwrap();
        (status, String::from_utf8(bytes.to_vec()).unwrap())
    });
    tokio::time::timeout(std::time::Duration::from_secs(10), entered.notified())
        .await
        .unwrap();
    assert_eq!(turns(&router).await, 1);
    assert_eq!(commits.load(Ordering::SeqCst), 1);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let served = router.clone();
    let server = tokio::spawn(async move { axum::serve(listener, served).await.unwrap() });
    let mut body = native_base();
    body["n"] = json!(2);
    body["stream"] = json!(true);
    let body = body.to_string();
    let mut queued = tokio::net::TcpStream::connect(address).await.unwrap();
    queued.write_all(format!("POST /completion HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nX-Nxrt-Observe-Queued-Drop: 1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",body.len()).as_bytes()).await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while turns(&router).await != 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        commits.load(Ordering::SeqCst),
        1,
        "second reservation is queued, not a second running owner"
    );
    drop(queued);
    tokio::time::timeout(std::time::Duration::from_secs(10), observed_cancel)
        .await
        .unwrap()
        .expect("actual queued HTTP future must drop before occupying owner is released");
    assert_eq!(commits.load(Ordering::SeqCst), 1);
    drop(release_on_exit);
    let (status, wire) = tokio::time::timeout(std::time::Duration::from_secs(10), occupying)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status, StatusCode::OK, "{wire}");
    let values = events(&wire);
    assert!(values.iter().all(|v| v["error"].is_null()), "{wire}");
    assert!(
        values.iter().any(|v| v["stop"] == true),
        "unrelated occupying request completes: {wire}"
    );
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while turns(&router).await != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        commits.load(Ordering::SeqCst),
        4,
        "disconnected queued first and unscheduled second sample execute zero tokens"
    );
    for (count, total) in [(1, 8), (2, 16)] {
        let mut body = native_base();
        body["n"] = json!(count);
        body["stream"] = json!(true);
        let (status, wire) = request(&router, "/completion", body, None).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let values = events(&wire);
        assert!(values.iter().all(|v| v["error"].is_null()), "{wire}");
        for index in 0..count {
            let branch = values
                .iter()
                .filter(|v| v["index"] == json!(index))
                .collect::<Vec<_>>();
            let tokens = branch
                .iter()
                .flat_map(|v| v["tokens"].as_array().unwrap())
                .count();
            assert_eq!(tokens, 4, "healthy retry choice {index}");
            assert_eq!(branch.iter().filter(|v| v["stop"] == true).count(), 1);
        }
        assert_eq!(
            commits.load(Ordering::SeqCst),
            total,
            "healthy n1/n2 retries really execute after cancelled queue cleanup"
        );
        assert_eq!(turns(&router).await, 0);
    }
    server.abort();
}
