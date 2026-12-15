//! Real Native cold construction and exact registry ownership, without fake progress.
use super::*;
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use serde_json::{Value, json};
use std::sync::{Condvar, Mutex, atomic::AtomicUsize};
use tokio_stream::StreamExt;
use tower::ServiceExt;

const ID: &str = "lifecycle-native";

struct ColdGate {
    released: Arc<(Mutex<bool>, Condvar)>,
    reached: Option<tokio::sync::oneshot::Receiver<()>>,
}
impl ColdGate {
    fn install(config: &mut ServerConfig, phase: onnx_genai_engine::ModelLoadPhase) -> Self {
        let released = Arc::new((Mutex::new(false), Condvar::new()));
        let callback = released.clone();
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let sender = Mutex::new(Some(sender));
        config.model_load_observer = Some(ModelLoadObserver(Arc::new(move |actual| {
            if actual != phase {
                return;
            }
            let Some(sender) = sender.lock().unwrap().take() else {
                return;
            };
            let _ = sender.send(());
            let (lock, wake) = &*callback;
            let (open, timeout) = wake
                .wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(30), |open| !*open)
                .unwrap();
            assert!(
                *open && !timeout.timed_out(),
                "held actual Native constructor was not released"
            );
        })));
        Self {
            released,
            reached: Some(receiver),
        }
    }
    async fn entered(&mut self) {
        tokio::time::timeout(Duration::from_secs(30), self.reached.take().unwrap())
            .await
            .unwrap()
            .unwrap();
    }
    fn release(&self) {
        let (lock, wake) = &*self.released;
        *lock.lock().unwrap() = true;
        wake.notify_all();
    }
}
impl Drop for ColdGate {
    fn drop(&mut self) {
        self.release();
    }
}

fn package() -> tempfile::TempDir {
    let source =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let root = tempfile::tempdir().unwrap();
    for name in [
        "model.onnx.textproto",
        "tokenizer.json",
        "inference_metadata.yaml",
    ] {
        std::fs::copy(source.join(name), root.path().join(name)).unwrap();
    }
    root
}
fn config() -> ServerConfig {
    crate::tests::prepared_gguf::config()
}
fn native_state(path: &std::path::Path, config: ServerConfig, warmup: bool) -> crate::AppState {
    crate::AppState::load_from_specs(
        vec![ModelSpec {
            id: ID.into(),
            path: path.to_path_buf().into(),
            eager: false,
            warmup,
            preset: None,
            package_variant: None,
            pinned: false,
        }],
        config,
    )
    .unwrap()
}
fn post(path: &str, value: Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(value.to_string()))
        .unwrap()
}
async fn json_response(response: axum::response::Response) -> (StatusCode, Value) {
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}
async fn wait_lifecycle(registry: &ModelRegistry, expected: ModelLifecycle) {
    tokio::time::timeout(Duration::from_secs(30), async {
        while registry.lifecycle(ID).unwrap() != expected {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}
async fn stop(registry: &ModelRegistry) {
    let handles = registry.begin_shutdown().unwrap();
    tokio::task::spawn_blocking(move || {
        for handle in handles {
            handle.shutdown();
        }
    })
    .await
    .unwrap();
    registry.finish_shutdown_loads().await.unwrap();
    registry.finish_shutdown_retired().await.unwrap();
}
async fn healthy_generation(state: &crate::AppState) {
    let before = state.config.execution_metrics.snapshot();
    let response = crate::app(state.clone())
        .oneshot(post(
            "/completion",
            json!({"model":ID,"prompt":[0],"n_predict":1,"temperature":0,"cache_prompt":false}),
        ))
        .await
        .unwrap();
    let (status, body) = json_response(response).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.get("error").is_none(), "{body}");
    assert!(
        state.config.execution_metrics.snapshot().ordinary_forwards > before.ordinary_forwards,
        "healthy request must execute its actual Native decoder"
    );
}
async fn assert_loading_wire(state: &crate::AppState) {
    assert_eq!(
        state.registry.lifecycle(ID).unwrap(),
        ModelLifecycle::Loading
    );
    let response = crate::app(state.clone())
        .oneshot(
            Request::builder()
                .uri("/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, body) = json_response(response).await;
    assert_eq!(status, StatusCode::OK);
    let row = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["id"] == ID)
        .unwrap();
    assert_eq!(row["status"]["value"], "loading");
    assert!(row["status"].get("progress").is_none());
    let response = crate::app(state.clone())
        .oneshot(
            Request::builder()
                .uri("/v1/admin/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (_, body) = json_response(response).await;
    assert_eq!(body["data"][0]["loaded"], false);
    let response = crate::app(state.clone())
        .oneshot(
            Request::builder()
                .uri("/models/sse")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut stream = response.into_body().into_data_stream();
    let frame = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let text = std::str::from_utf8(&frame).unwrap();
    let event: Value = serde_json::from_str(
        text.lines()
            .find_map(|line| line.strip_prefix("data: "))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(event["model"], ID);
    assert_eq!(event["event"], "model_status");
    assert_eq!(event["data"], json!({"status":"loading"}));
    drop(stream); // An observer owns no constructor cancellation capability.
    assert_eq!(
        state.registry.lifecycle(ID).unwrap(),
        ModelLifecycle::Loading
    );
}

#[tokio::test]
async fn loading_snapshot_native_constructor_failure_cleans_ticket_then_real_retry() {
    let root = package();
    let graph = root.path().join("model.onnx.textproto");
    let valid = std::fs::read_to_string(&graph).unwrap();
    assert!(valid.contains("op_type: \"Constant\""));
    std::fs::write(
        &graph,
        valid.replacen(
            "op_type: \"Constant\"",
            "op_type: \"LifecycleUnsupportedNativeOp\"",
            1,
        ),
    )
    .unwrap();
    let mut policy = config();
    let mut gate = ColdGate::install(&mut policy, onnx_genai_engine::ModelLoadPhase::LoadSession);
    let state = native_state(root.path(), policy, false);
    let app = crate::app(state.clone());
    let load = tokio::spawn(async move {
        app.oneshot(post("/models/load", json!({"model":ID})))
            .await
            .unwrap()
    });
    gate.entered().await;
    assert_loading_wire(&state).await;
    gate.release();
    let response = tokio::time::timeout(Duration::from_secs(30), load)
        .await
        .unwrap()
        .unwrap();
    let (status, body) = json_response(response).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert!(
        body.to_string().contains("LifecycleUnsupportedNativeOp"),
        "{body}"
    );
    assert!(body.to_string().contains(ID), "{body}");
    assert_eq!(
        state.registry.lifecycle(ID).unwrap(),
        ModelLifecycle::Unloaded
    );
    assert!(
        !state
            .registry
            .read()
            .unwrap()
            .available
            .loading
            .contains_key(ID)
    );
    std::fs::write(&graph, valid).unwrap();
    let (status, body) = json_response(
        crate::app(state.clone())
            .oneshot(post("/models/load", json!({"model":ID})))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        state.registry.lifecycle(ID).unwrap(),
        ModelLifecycle::Loaded
    );
    healthy_generation(&state).await;
    stop(&state.registry).await;
}

#[test]
fn loading_attempt_cleanup_matches_original_control_and_snapshot_is_observer_free() {
    let registry = ModelRegistry::new_for_test();
    registry.write().unwrap().available.insert(
        ID.into(),
        Registration::Configured(ModelSpec {
            id: ID.into(),
            path: PathBuf::from("not-opened-authority-test").into(),
            eager: false,
            warmup: false,
            preset: None,
            package_variant: None,
            pinned: false,
        }),
    );
    let old = onnx_genai_engine::ModelLoadControl::uncancelled();
    registry
        .write()
        .unwrap()
        .available
        .begin_load(ID, old.clone())
        .unwrap();
    let attempt = LoadAttemptGuard {
        inner: registry.inner.clone(),
        id: ID.into(),
        control: old.clone(),
        published: false,
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let replacement = onnx_genai_engine::ModelLoadControl::uncancelled().with_phase_observer(
        Arc::new(move |_| {
            observed.fetch_add(1, Ordering::SeqCst);
        }),
    );
    registry
        .write()
        .unwrap()
        .available
        .begin_load(ID, replacement.clone())
        .unwrap();
    drop(attempt);
    assert!(old.is_cancelled());
    assert!(!replacement.is_cancelled());
    assert_eq!(registry.lifecycle(ID).unwrap(), ModelLifecycle::Loading);
    assert_eq!(
        registry.statuses().unwrap()[0].lifecycle,
        ModelLifecycle::Loading
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "status observation must not invoke construction checkpoints"
    );
    assert_eq!(
        registry.unload(ID).unwrap(),
        UnloadOutcome::CancelledPreparing
    );
    assert_eq!(registry.lifecycle(ID).unwrap(), ModelLifecycle::Unloaded);
    assert!(replacement.is_cancelled());
    assert!(registry.contains_available(ID).unwrap());
    assert!(registry.unload(ID).is_err());
}

#[tokio::test]
async fn cancelled_queued_load_does_not_begin_a_constructor_then_native_retry_succeeds() {
    let root = package();
    let observed = Arc::new(AtomicUsize::new(0));
    let calls = observed.clone();
    let mut policy = config();
    policy.model_load_observer = Some(ModelLoadObserver(Arc::new(move |_| {
        calls.fetch_add(1, Ordering::SeqCst);
    })));
    let state = native_state(root.path(), policy, false);
    let guard = state.registry.load_guard(ID).await;
    let held = guard.lock().await;
    let app = crate::app(state.clone());
    let waiter = tokio::spawn(async move {
        app.oneshot(post("/models/load", json!({"model":ID})))
            .await
            .unwrap()
    });
    tokio::time::timeout(Duration::from_secs(5), async {
        while Arc::strong_count(&guard) < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    waiter.abort();
    assert!(waiter.await.unwrap_err().is_cancelled());
    drop(held);
    state.registry.finish_shutdown_loads().await.unwrap();
    assert_eq!(
        observed.load(Ordering::SeqCst),
        0,
        "a cancelled queued request must not reach source preparation or owner construction"
    );
    assert_eq!(
        state.registry.lifecycle(ID).unwrap(),
        ModelLifecycle::Unloaded
    );
    assert!(
        !state
            .registry
            .read()
            .unwrap()
            .available
            .loading
            .contains_key(ID)
    );
    state.registry.load(ID).await.unwrap();
    healthy_generation(&state).await;
    stop(&state.registry).await;
    // Abandoning a queued client also must not cancel a different real active owner.
    let mut policy = config();
    let mut gate = ColdGate::install(&mut policy, onnx_genai_engine::ModelLoadPhase::LoadSession);
    let active_state = native_state(root.path(), policy, false);
    let active_app = crate::app(active_state.clone());
    let active = tokio::spawn(async move {
        active_app
            .oneshot(post("/models/load", json!({"model":ID})))
            .await
            .unwrap()
    });
    gate.entered().await;
    let actual_guard = active_state.registry.load_guard(ID).await;
    let queued_app = crate::app(active_state.clone());
    let queued = tokio::spawn(async move {
        queued_app
            .oneshot(post("/models/load", json!({"model":ID})))
            .await
            .unwrap()
    });
    tokio::time::timeout(Duration::from_secs(5), async {
        while Arc::strong_count(&actual_guard) < 3 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    queued.abort();
    assert!(queued.await.unwrap_err().is_cancelled());
    assert_eq!(
        active_state.registry.lifecycle(ID).unwrap(),
        ModelLifecycle::Loading
    );
    assert!(
        !active_state.registry.read().unwrap().available.loading[ID].is_cancelled(),
        "queued waiter owns a different cancellation control"
    );
    gate.release();
    let (status, body) = json_response(
        tokio::time::timeout(Duration::from_secs(30), active)
            .await
            .unwrap()
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    active_state.registry.finish_shutdown_loads().await.unwrap();
    healthy_generation(&active_state).await;
    stop(&active_state.registry).await;
}

#[tokio::test]
async fn pending_unload_acknowledges_cancellation_and_sse_drop_does_not_own_load() {
    let root = package();
    let mut policy = config();
    let mut gate = ColdGate::install(&mut policy, onnx_genai_engine::ModelLoadPhase::LoadSession);
    let state = native_state(root.path(), policy, false);
    let app = crate::app(state.clone());
    let load = tokio::spawn(async move {
        app.oneshot(post("/models/load", json!({"model":ID})))
            .await
            .unwrap()
    });
    gate.entered().await;
    assert_loading_wire(&state).await;
    let response = crate::app(state.clone())
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/admin/models/{ID}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        state.registry.lifecycle(ID).unwrap(),
        ModelLifecycle::Unloaded
    );
    assert!(
        !load.is_finished(),
        "cancellation ack must not be confused with the held constructor's actual completion"
    );
    let response = crate::app(state.clone())
        .oneshot(post("/models/unload", json!({"model":ID})))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    gate.release();
    let (status, body) = json_response(
        tokio::time::timeout(Duration::from_secs(30), load)
            .await
            .unwrap()
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert!(body.to_string().contains("cancelled"), "{body}");
    state.registry.load(ID).await.unwrap();
    healthy_generation(&state).await;
    stop(&state.registry).await;
}

#[tokio::test]
async fn disconnected_load_waiter_preserves_actual_completion_and_allows_new_owner() {
    let root = package();
    let mut policy = config();
    let mut gate = ColdGate::install(&mut policy, onnx_genai_engine::ModelLoadPhase::LoadSession);
    let state = native_state(root.path(), policy, false);
    let app = crate::app(state.clone());
    let waiter = tokio::spawn(async move {
        app.oneshot(post("/models/load", json!({"model":ID})))
            .await
            .unwrap()
    });
    gate.entered().await;
    waiter.abort();
    assert!(waiter.await.unwrap_err().is_cancelled());
    assert_eq!(
        state.registry.lifecycle(ID).unwrap(),
        ModelLifecycle::Unloaded
    );
    assert!(
        state
            .registry
            .load_operations
            .lock()
            .unwrap()
            .iter()
            .any(|operation| !*operation.done.borrow()),
        "cancelled request must retain the real held-constructor completion witness"
    );
    gate.release();
    state.registry.finish_shutdown_loads().await.unwrap();
    assert!(
        !state
            .registry
            .read()
            .unwrap()
            .available
            .loading
            .contains_key(ID)
    );
    state.registry.load(ID).await.unwrap();
    healthy_generation(&state).await;
    stop(&state.registry).await;
}

#[tokio::test]
async fn load_response_after_unload_projects_current_authority_without_stale_events() {
    let root = package();
    let cache = tempfile::tempdir().unwrap();
    let mut policy = config();
    policy.model_cache_dir = Some(cache.path().to_path_buf());
    let state = native_state(root.path(), policy, false);
    for path in [
        "/models/load".to_owned(),
        format!("/v1/admin/models/{ID}/load"),
    ] {
        let mut events = state.model_manager.as_ref().unwrap().subscribe();
        let request = if path == "/models/load" {
            post(&path, json!({"model":ID}))
        } else {
            post(&path, json!({}))
        };
        let mut pending = Box::pin(crate::app(state.clone()).oneshot(request));
        std::future::poll_fn(|context| {
            assert!(std::future::Future::poll(pending.as_mut(), context).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
        // The supervisor may finish; deliberately do not poll the HTTP waiter yet.
        wait_lifecycle(&state.registry, ModelLifecycle::Loaded).await;
        let unloading = state.registry.clone();
        assert_eq!(
            tokio::task::spawn_blocking(move || unloading.unload(ID))
                .await
                .unwrap()
                .unwrap(),
            UnloadOutcome::RemovedReady
        );
        let (status, body) = json_response(pending.await.unwrap()).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        if path != "/models/load" {
            assert_eq!(
                body["loaded"], false,
                "the public bool must project the actual current registry state"
            );
        }
        assert_eq!(
            state.registry.lifecycle(ID).unwrap(),
            ModelLifecycle::Unloaded
        );
        assert!(
            matches!(
                events.try_recv(),
                Err(tokio::sync::broadcast::error::TryRecvError::Empty)
            ),
            "a late HTTP load acknowledgement must not broadcast stale loaded status"
        );
        state.registry.finish_shutdown_retired().await.unwrap();
    }
    stop(&state.registry).await;
}

#[tokio::test]
async fn warmup_error_after_native_publication_does_not_clear_ready_model() {
    let root = package();
    let mut policy = config();
    policy.engine_config.context_limit = std::num::NonZeroUsize::new(1);
    let state = native_state(root.path(), policy, true);
    let error = state.registry.load(ID).await.err().unwrap();
    assert!(format!("{error:#}").contains("warm"), "{error:#}");
    assert_eq!(
        state.registry.lifecycle(ID).unwrap(),
        ModelLifecycle::Loaded
    );
    assert!(
        !state
            .registry
            .read()
            .unwrap()
            .available
            .loading
            .contains_key(ID)
    );
    let model = state.registry.lookup_loaded(ID).unwrap().unwrap();
    assert_eq!(model.model_max_context, Some(1));
    assert!(!model.engine.worker_statuses().is_empty());
    drop(model);
    stop(&state.registry).await;
}

#[tokio::test]
async fn retiring_old_native_owner_cannot_publish_unloaded_over_replacement() {
    let root = package();
    let cache = tempfile::tempdir().unwrap();
    let mut policy = config();
    policy.model_cache_dir = Some(cache.path().to_path_buf());
    let released = Arc::new((Mutex::new(false), Condvar::new()));
    let callback = released.clone();
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let sender = Mutex::new(Some(sender));
    let release_on_unwind = ColdGate {
        released: released.clone(),
        reached: None,
    };
    policy.engine_config.set_native_stream_test_gate(Some(
        onnx_genai_engine::test_support::NativeStreamTestGate::new(move |_, _| {
            let Some(sender) = sender.lock().unwrap().take() else {
                return;
            };
            let _ = sender.send(());
            let (lock, wake) = &*callback;
            let (open, timeout) = wake
                .wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(30), |open| !*open)
                .unwrap();
            assert!(
                *open && !timeout.timed_out(),
                "held original Native stream was not released"
            );
        }),
    ));
    let state = native_state(root.path(), policy, false);
    let old = state.registry.load(ID).await.unwrap();
    let old_identity = Arc::downgrade(&old);
    let generation = old
        .engine
        .generate_on(
            None,
            GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![0]),
                options: GenerateOptions {
                    max_new_tokens: 4,
                    stop_on_eos: false,
                    ..Default::default()
                },
            },
            onnx_genai_engine::ToolCallPolicy::Disabled,
            None,
            crate::driver::GenerationDelivery::Streaming,
            None,
        )
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(30), receiver)
        .await
        .unwrap()
        .unwrap();
    drop(old); // The registry now owns the last ModelHandle, but its real worker is held.
    let mut events = state.model_manager.as_ref().unwrap().subscribe();
    let app = crate::app(state.clone());
    let unload = tokio::spawn(async move {
        app.oneshot(post("/models/unload", json!({"model":ID})))
            .await
            .unwrap()
    });
    wait_lifecycle(&state.registry, ModelLifecycle::Unloaded).await;
    let original_exit = state
        .registry
        .read()
        .unwrap()
        .retired
        .first()
        .unwrap()
        .clone();
    assert!(!original_exit.is_complete());
    assert!(
        !unload.is_finished(),
        "actual old worker teardown must still be owned"
    );
    let (status, body) = json_response(
        crate::app(state.clone())
            .oneshot(post("/models/load", json!({"model":ID})))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let new = state.registry.lookup_loaded(ID).unwrap().unwrap();
    assert_ne!(
        old_identity.as_ptr(),
        Arc::as_ptr(&new),
        "replacement must be a distinct real model owner"
    );
    assert_eq!(
        state.registry.lifecycle(ID).unwrap(),
        ModelLifecycle::Loaded
    );
    release_on_unwind.release();
    let (status, body) = json_response(
        tokio::time::timeout(Duration::from_secs(30), unload)
            .await
            .unwrap()
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        state.registry.lifecycle(ID).unwrap(),
        ModelLifecycle::Loaded
    );
    assert!(Arc::ptr_eq(
        &new,
        &state.registry.lookup_loaded(ID).unwrap().unwrap()
    ));
    assert!(
        matches!(
            events.try_recv(),
            Err(tokio::sync::broadcast::error::TryRecvError::Empty)
        ),
        "late old-owner retirement must not emit stale unloaded after replacement publication"
    );
    tokio::time::timeout(Duration::from_secs(30), original_exit.wait())
        .await
        .unwrap()
        .unwrap();
    drop(generation);
    drop(new);
    healthy_generation(&state).await;
    stop(&state.registry).await;
}
