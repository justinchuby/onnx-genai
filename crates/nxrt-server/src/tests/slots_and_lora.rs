use super::*;

#[cfg(feature = "native-backend")]
mod native_slots_http {
    use super::*;
    async fn call(
        router: axum::Router,
        method: &str,
        path: &str,
        body: Value,
    ) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }
    fn state(path: Option<PathBuf>) -> AppState {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        AppState::load_with_config(
            &fixture,
            Some("native".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                slot_save_path: path,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap()
    }
    #[tokio::test]
    async fn empty_slot_round_trip_uses_real_state_files() {
        let dir = tempfile::tempdir().unwrap();
        let router = app(state(Some(dir.path().into())));
        let (status, slots) = call(router.clone(), "GET", "/slots", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{slots}");
        assert_eq!(slots[0]["id"], 0);
        assert_eq!(slots[0]["is_processing"], false);
        let (_, props) = call(router.clone(), "GET", "/props", Value::Null).await;
        assert_eq!(props["endpoint_slots"], true);
        let (status, saved) = call(
            router.clone(),
            "POST",
            "/slots/0?action=save",
            json!({"filename":"cache.bin"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{saved}");
        assert_eq!(saved["n_saved"], 0);
        assert!(saved["n_written"].as_u64().unwrap() > 88);
        assert!(dir.path().join("cache.bin").exists());
        let (status, restored) = call(
            router.clone(),
            "POST",
            "/slots/0?action=restore",
            json!({"filename":"cache.bin"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{restored}");
        assert_eq!(saved["n_written"], restored["n_read"]);
        let (status, erased) = call(router, "POST", "/slots/0?action=erase", json!({})).await;
        assert_eq!(status, StatusCode::OK, "{erased}");
        assert_eq!(erased["n_erased"], 0);
    }
    #[tokio::test]
    async fn rejects_invalid_actions_paths_and_missing_or_corrupt_files() {
        let dir = tempfile::tempdir().unwrap();
        let router = app(state(Some(dir.path().into())));
        for (path, body, expected) in [
            ("/slots/0?action=other", json!({}), StatusCode::BAD_REQUEST),
            (
                "/slots/9?action=save",
                json!({"filename":"cache"}),
                StatusCode::BAD_REQUEST,
            ),
            (
                "/slots/0?action=save",
                json!({"filename":"../escape"}),
                StatusCode::BAD_REQUEST,
            ),
            ("/slots/0?action=save", json!({}), StatusCode::BAD_REQUEST),
            (
                "/slots/0?action=restore",
                json!({"filename":"missing"}),
                StatusCode::NOT_FOUND,
            ),
        ] {
            let (status, body) = call(router.clone(), "POST", path, body).await;
            assert_eq!(status, expected, "{path}: {body}");
        }
        std::fs::write(dir.path().join("corrupt"), b"broken").unwrap();
        let (status, body) = call(
            router.clone(),
            "POST",
            "/slots/0?action=restore",
            json!({"filename":"corrupt"}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        let (_, slots) = call(router, "GET", "/slots", Value::Null).await;
        assert_eq!(slots[0]["n_past"], 0);
    }
    #[tokio::test]
    async fn actions_require_operator_storage_configuration() {
        let (status, body) =
            call(app(state(None)), "POST", "/slots/0?action=erase", json!({})).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("--slot-save-path")
        );
    }
    #[tokio::test]
    async fn busy_slot_is_visible_and_save_waits_for_owner() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(Some(dir.path().into()));
        let driver = state
            .registry
            .lookup_loaded("")
            .unwrap()
            .unwrap()
            .engine
            .clone();
        let router = app(state);
        let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release, release_rx) = std::sync::mpsc::sync_channel(1);
        driver
            .test_workers()
            .primary_sender()
            .unwrap()
            .send(DriverCommand::Block {
                entered,
                release: release_rx,
            })
            .await
            .unwrap();
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let (status, slots) = call(router.clone(), "GET", "/slots", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(slots[0]["is_processing"], true);
        let (status, _) = call(
            router.clone(),
            "GET",
            "/slots?fail_on_no_slot=1",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let task = tokio::spawn(call(
            router.clone(),
            "POST",
            "/slots/0?action=save",
            json!({"filename":"queued"}),
        ));
        tokio::task::yield_now().await;
        assert!(!task.is_finished());
        release.send(()).unwrap();
        let (status, body) = timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(dir.path().join("queued").exists());
        let (_, slots) = call(router, "GET", "/slots", Value::Null).await;
        assert_eq!(slots[0]["is_processing"], false);
    }
    #[tokio::test]
    async fn generated_cache_round_trips_and_resumes() {
        let dir = tempfile::tempdir().unwrap();
        let router = app(state(Some(dir.path().into())));
        let request =
            json!({"prompt":[0],"n_predict":3,"temperature":0,"ignore_eos":true,"id_slot":0});
        let (status, generated) =
            call(router.clone(), "POST", "/completion", request.clone()).await;
        assert_eq!(status, StatusCode::OK, "{generated}");
        let (_, before) = call(router.clone(), "GET", "/slots", Value::Null).await;
        assert!(before[0]["n_past"].as_u64().unwrap() > 0);
        let (status, saved) = call(
            router.clone(),
            "POST",
            "/slots/0?action=save",
            json!({"filename":"generated"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{saved}");
        assert!(saved["n_saved"].as_u64().unwrap() > 1);
        let (status, erased) =
            call(router.clone(), "POST", "/slots/0?action=erase", json!({})).await;
        assert_eq!(status, StatusCode::OK, "{erased}");
        assert_eq!(erased["n_erased"], before[0]["n_past"]);
        let (status, restored) = call(
            router.clone(),
            "POST",
            "/slots/0?action=restore",
            json!({"filename":"generated"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{restored}");
        assert_eq!(restored["n_restored"], saved["n_saved"]);
        let (_, after) = call(router.clone(), "GET", "/slots", Value::Null).await;
        assert_eq!(after[0]["n_past"], before[0]["n_past"]);
        let (status, resumed) = call(router, "POST", "/completion", request).await;
        assert_eq!(status, StatusCode::OK, "{resumed}");
        assert_eq!(generated["content"], resumed["content"]);
    }
    #[tokio::test]
    async fn explicit_slot_selection_requires_an_actual_lane() {
        let router = app(state(None));
        for id in [json!(1), json!(-2), json!("0")] {
            let (status, body) = call(
                router.clone(),
                "POST",
                "/completion",
                json!({"prompt":[0],"n_predict":1,"id_slot":id}),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        }
        let reference = app(AppState::load_with_config(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
            None,
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Ort,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        let (_, props) = call(reference.clone(), "GET", "/props", Value::Null).await;
        assert_eq!(props["total_slots"], 1);
        assert_eq!(props["endpoint_slots"], false);
        let (status, _) = call(reference.clone(), "GET", "/slots", Value::Null).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        let (status, body) = call(
            reference.clone(),
            "POST",
            "/completion",
            json!({"prompt":[0],"n_predict":1,"temperature":0,"ignore_eos":true,"return_tokens":true,"id_slot":0}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["tokens"].as_array().unwrap().len(), 1, "{body}");
        let (status, body) = call(
            reference,
            "POST",
            "/completion",
            json!({"prompt":[0],"n_predict":1,"id_slot":1}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("id_slot=1"),
            "{body}"
        );
    }
}

#[cfg(feature = "native-backend")]
mod lora_http {
    #[tokio::test]
    async fn automatic_composite_adapter_profile_preserves_defaults_and_refuses_unproved_owners() {
        let root = tempfile::tempdir().unwrap();
        fixture::build(
            root.path(),
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )
        .unwrap();
        let config = |parallel| ServerConfig {
            parallel,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        };
        let state = AppState::load_with_config(
            root.path(),
            Some("adapted".into()),
            config(ParallelWorkerCount::Auto),
        )
        .unwrap();
        let handle = state.registry.lookup_loaded("adapted").unwrap().unwrap();
        assert_eq!(handle.engine.parallel_policy.resolved, 1);
        assert!(!handle.engine.parallel_policy.reason.is_empty());
        assert_eq!(handle.engine.worker_statuses().len(), 1);
        let router = app(state);
        let (status, result) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":1.0}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        let (status, red) = call(router.clone(), "POST", "/completion", generation()).await;
        assert_eq!(status, StatusCode::OK, "{red}");
        assert_eq!(red["tokens"], json!([4, 4]));
        let mut blue = generation();
        blue["lora"] = json!([{"id":0,"scale":1.0}]);
        let (status, blue) = call(router.clone(), "POST", "/completion", blue).await;
        assert_eq!(status, StatusCode::OK, "{blue}");
        assert_eq!(blue["tokens"], json!([5, 5]));
        let (status, red) = call(router, "POST", "/completion", generation()).await;
        assert_eq!(status, StatusCode::OK, "{red}");
        assert_eq!(red["tokens"], json!([4, 4]));
        handle.engine.shutdown();
        drop(handle);
        let error = match AppState::load_with_config(
            root.path(),
            Some("adapted".into()),
            config(ParallelWorkerCount::new(2).unwrap()),
        ) {
            Ok(_) => panic!(
                "a composite workflow without independent owner capability must not pretend to create two Native workers"
            ),
            Err(error) => format!("{error:#}"),
        };
        assert!(
            error.contains("--parallel 2")
                && error.contains("--parallel 1")
                && error.contains("capability"),
            "{error}"
        );
    }
    use super::*;
    mod fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_lora_decoder.rs"
        ));
    }
    fn state(root: &std::path::Path, disabled: bool) -> AppState {
        fixture::build(
            root,
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )
        .unwrap();
        AppState::load_with_config(
            root,
            Some("adapted".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                lora_init_without_apply: disabled,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap()
    }
    async fn call(
        router: axum::Router,
        method: &str,
        path: &str,
        body: Value,
    ) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }
    fn generation() -> Value {
        json!({"prompt":[2,4],"n_predict":2,"temperature":0,"ignore_eos":true,"return_tokens":true})
    }
    fn embedding_state(root: &std::path::Path) -> AppState {
        fixture::embedding(
            root,
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )
        .unwrap();
        AppState::load_with_config(
            root,
            Some("adapted".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                lora_init_without_apply: true,
                ..Default::default()
            },
        )
        .unwrap()
    }
    #[tokio::test]
    async fn embedding_failures_preserve_the_actual_workflow_cause() {
        let root = tempfile::tempdir().unwrap();
        let state = embedding_state(root.path());
        std::fs::remove_file(root.path().join("adapters/red/adapter.json")).unwrap();
        let (status, error) = call(
            app(state),
            "POST",
            "/v1/embeddings",
            json!({"model":"adapted","input":[2,4],"lora":[{"id":1,"scale":1}]}),
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
        let message = error["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("embedding workflow execution failed"),
            "{message}"
        );
        assert!(
            message.contains("failed to resolve adapter artifact")
                && message.contains("adapter.json"),
            "{message}"
        );
    }
    #[tokio::test]
    async fn admitted_embedding_batch_keeps_defaults_while_global_settings_change() {
        let root = tempfile::tempdir().unwrap();
        let state = embedding_state(root.path());
        let driver = state
            .registry
            .lookup_loaded("")
            .unwrap()
            .unwrap()
            .engine
            .clone();
        let router = app(state);
        let (status, result) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":0.5}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release, release_rx) = std::sync::mpsc::sync_channel(1);
        driver
            .test_workers()
            .primary_sender()
            .unwrap()
            .send(DriverCommand::Block {
                entered,
                release: release_rx,
            })
            .await
            .unwrap();
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let initial = driver.generation_capacity.available_permits();
        let task = tokio::spawn(call(
            router.clone(),
            "POST",
            "/v1/embeddings",
            json!({"model":"adapted","input":[[2,4],[2,4]]}),
        ));
        timeout(Duration::from_secs(5), async {
            while driver.generation_capacity.available_permits() == initial {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let (status, result) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":0,"scale":0.5}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        release.send(()).unwrap();
        let (status, result) = timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{result}");
        fn strongest(value: &Value) -> usize {
            value
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.as_f64().unwrap().total_cmp(&b.as_f64().unwrap()))
                .unwrap()
                .0
        }
        for row in result["data"].as_array().unwrap() {
            assert_eq!(strongest(&row["embedding"]), 4, "{row}");
        }
        let (status, next) = call(
            router.clone(),
            "POST",
            "/v1/embeddings",
            json!({"model":"adapted","input":[2,4]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{next}");
        assert_eq!(strongest(&next["data"][0]["embedding"]), 5);
        let (_, props) = call(router, "GET", "/props", Value::Null).await;
        assert_eq!(props["nxrt_capabilities"]["lora_embeddings"], true);
    }
    #[tokio::test]
    async fn generation_adapters_cannot_silently_bypass_the_embedding_workflow() {
        let root = tempfile::tempdir().unwrap();
        let router = app(state(root.path(), true));
        for (path, body) in [
            (
                "/v1/embeddings",
                json!({"model":"adapted","input":[2,4],"lora":[{"id":1,"scale":1}]}),
            ),
            (
                "/embedding",
                json!({"content":[2,4],"lora":[{"id":1,"scale":1}]}),
            ),
        ] {
            let (status, error) = call(router.clone(), "POST", path, body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("embedding v1"),
                "{error}"
            );
        }
        let (_, props) = call(router, "GET", "/props", Value::Null).await;
        assert_eq!(props["nxrt_capabilities"]["lora_embeddings"], false);
    }
    #[tokio::test]
    async fn embeddings_snapshot_defaults_and_execute_request_overrides() {
        let root = tempfile::tempdir().unwrap();
        fixture::embedding(
            root.path(),
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )
        .unwrap();
        let router = app(AppState::load_with_config(
            root.path(),
            Some("adapted".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                lora_init_without_apply: true,
                ..Default::default()
            },
        )
        .unwrap());
        let req = json!({"model":"adapted","input":[2,4]});
        let (status, base) = call(router.clone(), "POST", "/v1/embeddings", req.clone()).await;
        assert_eq!(status, StatusCode::OK, "{base}");
        let (status, body) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":0.5}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, red) = call(router.clone(), "POST", "/v1/embeddings", req.clone()).await;
        assert_eq!(status, StatusCode::OK, "{red}");
        let a = red["data"][0]["embedding"].as_array().unwrap();
        let b = base["data"][0]["embedding"].as_array().unwrap();
        assert!((a[4].as_f64().unwrap() - b[4].as_f64().unwrap() - 5000.0).abs() < 0.01);
        let mut override_req = req.clone();
        override_req["lora"] = json!([]);
        let (status, overridden) =
            call(router.clone(), "POST", "/v1/embeddings", override_req).await;
        assert_eq!(status, StatusCode::OK, "{overridden}");
        assert_eq!(overridden, base);
        let (status, native) = call(
            router.clone(),
            "POST",
            "/embedding",
            json!({"content":[2,4],"embd_normalize":-1,"lora":[{"id":0,"scale":0.5}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{native}");
        assert!(
            (native[0]["embedding"][0][5].as_f64().unwrap() - b[5].as_f64().unwrap() - 5000.0)
                .abs()
                < 0.01,
            "{native}"
        );
        let mut invalid = req;
        invalid["lora"] = json!([{"id":99,"scale":1}]);
        assert_eq!(
            call(router.clone(), "POST", "/v1/embeddings", invalid)
                .await
                .0,
            StatusCode::BAD_REQUEST
        );
        let (_, again) = call(
            router,
            "POST",
            "/v1/embeddings",
            json!({"model":"adapted","input":[[2,4],[2,4]]}),
        )
        .await;
        assert_eq!(again["data"][0]["embedding"], red["data"][0]["embedding"]);
        assert_eq!(again["data"][0]["embedding"], again["data"][1]["embedding"]);
    }
    #[tokio::test]
    async fn global_defaults_and_request_override_execute_selected_adapters() {
        let root = tempfile::tempdir().unwrap();
        let router = app(state(root.path(), false));
        let (status, catalog) = call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{catalog}");
        assert_eq!(catalog[0]["id"], 0);
        assert_eq!(catalog[1]["id"], 1);
        assert_eq!(catalog[0]["scale"], 1.0);
        assert_eq!(catalog[1]["scale"], 1.0);
        assert_eq!(catalog[1]["path"], "adapters/red/adapter.json");
        let (status, result) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":1.0}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        let (status, red) = call(router.clone(), "POST", "/completion", generation()).await;
        assert_eq!(status, StatusCode::OK, "{red}");
        assert_eq!(red["tokens"], json!([4, 4]));
        let mut blue = generation();
        blue["lora"] = json!([{"id":0,"scale":1.0}]);
        let (status, blue) = call(router.clone(), "POST", "/completion", blue).await;
        assert_eq!(status, StatusCode::OK, "{blue}");
        assert_eq!(blue["tokens"], json!([5, 5]));
        let (_, catalog) = call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
        assert_eq!(catalog[0]["scale"], 0.0);
        assert_eq!(catalog[1]["scale"], 1.0);
        let (_, again) = call(router, "POST", "/completion", generation()).await;
        assert_eq!(again["tokens"], json!([4, 4]));
    }
    #[tokio::test]
    async fn empty_selection_disables_all_and_invalid_updates_are_atomic() {
        let root = tempfile::tempdir().unwrap();
        let router = app(state(root.path(), true));
        let (_, baseline) = call(router.clone(), "POST", "/completion", generation()).await;
        for request in [
            json!([{"id":99,"scale":1}]),
            json!([{"id":"0","scale":1}]),
            json!([{"id":-1,"scale":1}]),
            json!([{"id":0,"scale":1e99}]),
        ] {
            let (status, body) = call(router.clone(), "POST", "/lora-adapters", request).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        }
        let (_, catalog) = call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
        assert_eq!(catalog[0]["scale"], 0.0);
        assert_eq!(catalog[1]["scale"], 0.0);
        let (status, body) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":1},{"id":1,"scale":0},{"id":0,"scale":null}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, body) =
            call(router.clone(), "POST", "/lora-adapters", json!([{"id":1}])).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, body) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":17.0,"path":"/not-opened/display-only.json"}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let mut request = generation();
        request["lora"] = json!([]);
        let (status, disabled) = call(router.clone(), "POST", "/completion", request).await;
        assert_eq!(status, StatusCode::OK, "{disabled}");
        assert_eq!(disabled["tokens"], baseline["tokens"]);
        let (_, enabled) = call(router, "POST", "/completion", generation()).await;
        assert_eq!(enabled["tokens"], json!([4, 4]));
    }
    #[tokio::test]
    async fn chat_and_openai_completion_use_the_same_adapter_selection() {
        let root = tempfile::tempdir().unwrap();
        let router = app(state(root.path(), true));
        let (status, result) = call(
            router.clone(),
            "POST",
            "/v1/completions",
            json!({"prompt":"hello","max_tokens":2,"temperature":0,"lora":[{"id":0,"scale":1}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert!(
            result["choices"][0]["text"]
                .as_str()
                .unwrap()
                .contains("world"),
            "{result}"
        );
        let (status,result)=call(router.clone(),"POST","/v1/chat/completions",json!({"messages":[{"role":"user","content":"world"}],"max_tokens":2,"temperature":0,"lora":[{"id":1,"scale":1}]})).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert!(
            result["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .contains("hello"),
            "{result}"
        );
        let (status,result)=call(router.clone(),"POST","/v1/responses",json!({"input":"world","max_output_tokens":2,"temperature":0,"lora":[{"id":1,"scale":1}]})).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert!(
            result["output"][0]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("hello"),
            "{result}"
        );
        let (status,result)=call(router,"POST","/v1/messages",json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":2,"temperature":0,"lora":[{"id":0,"scale":1}]})).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert!(
            result["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("world"),
            "{result}"
        );
    }
    #[tokio::test]
    async fn absent_adapter_service_is_an_empty_catalog_and_rejects_nonempty_requests() {
        let router = app(tiny_state());
        assert_eq!(
            call(router.clone(), "GET", "/lora-adapters", Value::Null).await,
            (StatusCode::OK, json!([]))
        );
        assert_eq!(
            call(router.clone(), "POST", "/lora-adapters", json!([])).await,
            (StatusCode::OK, json!({"success":true}))
        );
        for path in ["/lora-adapters", "/completion"] {
            let body = if path == "/lora-adapters" {
                json!([{"id":0,"scale":1}])
            } else {
                let mut value = generation();
                value["lora"] = json!([{"id":0,"scale":1}]);
                value
            };
            let (status, error) = call(router.clone(), "POST", path, body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("adapter")
            );
        }
    }
    #[tokio::test]
    async fn admitted_generation_keeps_its_defaults_when_global_scale_changes() {
        let root = tempfile::tempdir().unwrap();
        let state = state(root.path(), true);
        let driver = state
            .registry
            .lookup_loaded("")
            .unwrap()
            .unwrap()
            .engine
            .clone();
        let router = app(state);
        call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":1}]),
        )
        .await;
        let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release, release_rx) = std::sync::mpsc::sync_channel(1);
        driver
            .test_workers()
            .primary_sender()
            .unwrap()
            .send(DriverCommand::Block {
                entered,
                release: release_rx,
            })
            .await
            .unwrap();
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let initial = driver.generation_capacity.available_permits();
        let task = tokio::spawn(call(router.clone(), "POST", "/completion", generation()));
        timeout(Duration::from_secs(5), async {
            while driver.generation_capacity.available_permits() == initial {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let (status, result) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":0,"scale":1}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        release.send(()).unwrap();
        let (status, result) = timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["tokens"], json!([4, 4]));
        let (status, result) = call(router, "POST", "/completion", generation()).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["tokens"], json!([5, 5]));
    }
    #[tokio::test]
    async fn catalogs_and_defaults_are_bound_to_the_selected_model() {
        let root = tempfile::tempdir().unwrap();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for name in ["a", "b"] {
            fixture::build(&root.path().join(name), &fixtures).unwrap();
        }
        let state = AppState::load_from_specs(
            ["a", "b"]
                .into_iter()
                .map(|name| ModelSpec {
                    preset: None,
                    package_variant: None,
                    id: name.into(),
                    path: root.path().join(name).into(),
                    eager: name == "a",
                    warmup: false,
                    pinned: false,
                })
                .collect(),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                lora_init_without_apply: true,
                ..Default::default()
            },
        )
        .unwrap();
        let router = app(state);
        let (status, _) = call(
            router.clone(),
            "GET",
            "/lora-adapters?model=b&autoload=false",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, result) = call(
            router.clone(),
            "POST",
            "/lora-adapters?model=a",
            json!([{"id":1,"scale":1}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        let (status, catalog) =
            call(router.clone(), "GET", "/lora-adapters?model=b", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{catalog}");
        assert_eq!(catalog[0]["scale"], 0.0);
        assert_eq!(catalog[1]["scale"], 0.0);
        let (_, a) = call(
            router,
            "GET",
            "/lora-adapters?model=a&autoload=false",
            Value::Null,
        )
        .await;
        assert_eq!(a[1]["scale"], 1.0);
    }

    #[tokio::test]
    async fn replayed_chat_session_switches_composition_without_reusing_old_tensors() {
        let root = tempfile::tempdir().unwrap();
        let router = app(state(root.path(), true));
        let (status, session) = call(router.clone(), "POST", "/v1/sessions", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{session}");
        for (id, word) in [(1, "hello"), (0, "world")] {
            let body = json!({"messages":[{"role":"user","content":"quick"}],"max_tokens":2,"temperature":0,"lora":[{"id":id,"scale":1}]});
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .header("X-Session-Id", session["id"].as_str().unwrap())
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let body: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                    .unwrap();
            assert_eq!(status, StatusCode::OK, "{body}");
            assert!(
                body["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .contains(word),
                "{body}"
            );
        }
    }
    #[tokio::test]
    async fn failed_model_owner_cannot_accept_default_updates() {
        let root = tempfile::tempdir().unwrap();
        let state = state(root.path(), true);
        let driver = state
            .registry
            .lookup_loaded("")
            .unwrap()
            .unwrap()
            .engine
            .clone();
        driver
            .test_workers()
            .primary_sender()
            .unwrap()
            .send(DriverCommand::Panic)
            .await
            .unwrap();
        timeout(Duration::from_secs(5), async {
            while driver.test_workers().primary_sender().is_ok() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let (status, error) = call(
            app(state),
            "POST",
            "/lora-adapters",
            json!([{"id":1,"scale":1}]),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("reload the model")
        );
    }
}
