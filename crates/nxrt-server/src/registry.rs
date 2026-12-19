#[cfg(all(test, feature = "native-backend"))]
use crate::{ServerConfig, models_config::ModelSpec};
pub(crate) use nxrt_serving::registry::*;
#[cfg(all(test, feature = "native-backend"))]
use std::{
    path::PathBuf,
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

#[cfg(all(test, feature = "native-backend"))]
mod tests {
    use super::*;
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn bare_gguf_unload_and_waiter_cancellation_cannot_publish_stale_candidates() {
        for disconnect in [false, true] {
            let source = tempfile::tempdir().unwrap();
            let path = source.path().join("model.gguf");
            std::fs::write(&path, crate::tests::prepared_gguf::source_bytes()).unwrap();
            let (reached_tx, reached_rx) = tokio::sync::oneshot::channel();
            let reached = Arc::new(std::sync::Mutex::new(Some(reached_tx)));
            let released = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
            let release = Arc::clone(&released);
            let mut policy = crate::tests::prepared_gguf::config();
            policy.model_load_observer = Some(ModelLoadObserver(Arc::new(move |phase| {
                if phase == nxrt_engine::ModelLoadPhase::ParseMetadata {
                    if let Some(sender) = reached.lock().unwrap().take() {
                        let _ = sender.send(());
                    }
                    let (lock, ready) = &*release;
                    let mut open = lock.lock().unwrap();
                    while !*open {
                        open = ready.wait(open).unwrap();
                    }
                }
            })));
            let state = crate::AppState::load_from_specs(
                vec![ModelSpec {
                    preset: None,
                    id: "bare".into(),
                    path: path.into(),
                    package_variant: None,
                    eager: false,
                    warmup: false,
                    pinned: false,
                }],
                policy,
            )
            .unwrap();
            let registry = state.registry.clone();
            let loading = registry.clone();
            let mut load = Some(tokio::spawn(async move { loading.load("bare").await }));
            tokio::time::timeout(Duration::from_secs(30), reached_rx)
                .await
                .unwrap()
                .unwrap();
            if disconnect {
                let load = load.take().unwrap();
                load.abort();
                assert!(matches!(load.await, Err(error) if error.is_cancelled()));
            } else {
                assert_eq!(
                    registry.unload("bare").unwrap(),
                    UnloadOutcome::CancelledPreparing
                );
            }
            let (lock, ready) = &*released;
            *lock.lock().unwrap() = true;
            ready.notify_all();
            if !disconnect {
                assert!(load.take().unwrap().await.unwrap().is_err());
            }
            let manager = nxrt_engine::MemoryAuthorityProvider::process_memory_manager(
                registry.authorities_for_test(),
            );
            tokio::time::timeout(Duration::from_secs(30), async {
                loop {
                    if manager.snapshot().unwrap().process_used == [0, 0, 0] {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            assert!(registry.lookup_loaded("bare").unwrap().is_none());
            let handle = registry.load("bare").await.unwrap();
            assert_eq!(handle.id, "bare");
            registry.unload("bare").unwrap();
            drop(handle);
        }
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod shutdown_load_tests {
    use super::*;
    #[tokio::test]
    async fn shutdown_cancels_real_native_load_and_its_same_model_waiter_without_publication() {
        for disconnected in [false, true] {
            check_shutdown_load(disconnected).await;
        }
    }
    async fn check_shutdown_load(disconnected: bool) {
        struct Release(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);
        impl Drop for Release {
            fn drop(&mut self) {
                let (lock, ready) = &*self.0;
                *lock.lock().unwrap() = true;
                ready.notify_all();
            }
        }
        let source = tempfile::tempdir().unwrap();
        let model = source.path().join("model.gguf");
        std::fs::write(&model, crate::tests::prepared_gguf::source_bytes()).unwrap();
        let released = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let _release_on_unwind = Release(released.clone());
        let gate = released.clone();
        let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = attempts.clone();
        let (reached, reached_rx) = tokio::sync::oneshot::channel();
        let reached = Arc::new(std::sync::Mutex::new(Some(reached)));
        let mut config = crate::tests::prepared_gguf::config();
        config.model_load_observer = Some(ModelLoadObserver(Arc::new(move |phase| {
            if phase == nxrt_engine::ModelLoadPhase::ParseMetadata {
                observed.fetch_add(1, Ordering::SeqCst);
                if let Some(sender) = reached.lock().unwrap().take() {
                    let _ = sender.send(());
                }
                let (lock, ready) = &*gate;
                let mut open = lock.lock().unwrap();
                while !*open {
                    open = ready.wait(open).unwrap();
                }
            }
        })));
        let state = crate::AppState::load_from_specs(
            vec![ModelSpec {
                preset: None,
                id: "stopping-load".into(),
                path: model.into(),
                package_variant: None,
                eager: false,
                warmup: false,
                pinned: false,
            }],
            config,
        )
        .unwrap();
        let first = state.registry.clone();
        let mut first = Some(tokio::spawn(
            async move { first.load("stopping-load").await },
        ));
        tokio::time::timeout(std::time::Duration::from_secs(30), reached_rx)
            .await
            .unwrap()
            .unwrap();
        if disconnected {
            let waiter = first.take().unwrap();
            waiter.abort();
            assert!(matches!(waiter.await, Err(error) if error.is_cancelled()));
        }
        let second = state.registry.clone();
        let second = tokio::spawn(async move { second.load("stopping-load").await });
        tokio::task::yield_now().await;
        let held = state.registry.begin_shutdown().unwrap();
        assert!(held.is_empty());
        let (lock, ready) = &*released;
        *lock.lock().unwrap() = true;
        ready.notify_all();
        if let Some(first) = first {
            assert!(
                tokio::time::timeout(std::time::Duration::from_secs(30), first)
                    .await
                    .unwrap()
                    .unwrap()
                    .is_err()
            );
        }
        state.registry.finish_shutdown_loads().await.unwrap();
        assert!(
            tokio::time::timeout(std::time::Duration::from_secs(30), second)
                .await
                .unwrap()
                .unwrap()
                .is_err()
        );
        assert_eq!(
            attempts.load(Ordering::SeqCst),
            1,
            "same-model waiter restarted a cancelled constructor"
        );
        assert!(
            state.registry.resolve("stopping-load").unwrap().is_none(),
            "cancelled candidate became routable"
        );
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod lifecycle_tests;

#[cfg(all(test, feature = "native-backend"))]
mod phase_d_multi_model_tests {
    use super::*;
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use tower::ServiceExt;

    async fn json_body(resp: axum::response::Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("read response body");
        serde_json::from_slice(&bytes).expect("parse json response")
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn admin_http_pin_unpin_and_reload_endpoints() {
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let model_dir_toml =
            serde_json::to_string(&model_dir.to_string_lossy().into_owned()).unwrap();
        let scratch = tempfile::tempdir().unwrap();
        let cfg_path = scratch.path().join("models.toml");
        std::fs::write(
            &cfg_path,
            format!(
                "[[models]]\nid = \"m1\"\npath = {model_dir_toml}\neager = true\npinned = false\n"
            ),
        )
        .unwrap();

        let specs = crate::models_config::ModelsConfig::from_file(&cfg_path)
            .unwrap()
            .models;
        let mut config = ServerConfig {
            enable_admin_endpoints: true,
            reload_source: Some(crate::models_config::ModelReloadSource::ConfigFile(
                cfg_path.clone(),
            )),
            ..Default::default()
        };
        config.engine_config.decode_backend = nxrt_engine::EngineDecodeBackend::Native;
        let state = crate::AppState::load_from_specs(specs, config).unwrap();
        let router = crate::app(state.clone());

        // 1. Pin m1 via POST /v1/admin/models/m1/pin
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/admin/models/m1/pin")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_body(resp).await;
        assert_eq!(body["pinned"], true);

        // 2. GET /v1/admin/models reports pinned=true and resident_bytes > 0
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/admin/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let list = json_body(resp).await;
        assert_eq!(list["data"][0]["id"], "m1");
        assert_eq!(list["data"][0]["pinned"], true);
        assert!(list["data"][0]["resident_bytes"].as_u64().unwrap() > 0);
        assert_eq!(list["data"][0]["active_requests"], 0);

        // 3. Unpin m1 via DELETE /v1/admin/models/m1/pin
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/v1/admin/models/m1/pin")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_body(resp).await;
        assert_eq!(body["pinned"], false);

        // 4. Edit models.toml on disk to add m2, then POST /v1/admin/reload
        std::fs::write(
            &cfg_path,
            format!(
                "[[models]]\nid = \"m1\"\npath = {model_dir_toml}\neager = true\n\n\
                 [[models]]\nid = \"m2\"\npath = {model_dir_toml}\neager = true\npinned = true\n"
            ),
        )
        .unwrap();
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/admin/reload")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let reload_json = json_body(resp).await;
        assert_eq!(reload_json["unchanged"], serde_json::json!(["m1"]));
        assert_eq!(reload_json["added"], serde_json::json!(["m2"]));
        assert_eq!(reload_json["loaded"], serde_json::json!(["m2"]));

        // Drop live router/state handles before tempdir cleanup (Windows lock portability).
        drop(router);
        drop(state);
    }
}
