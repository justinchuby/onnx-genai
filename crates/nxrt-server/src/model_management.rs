#[cfg(test)]
use crate::model_hub::{HubClient, HubModel};
pub(crate) use nxrt_serving::model_management::*;
#[cfg(test)]
use serde_json::{Value, json};
#[cfg(test)]
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
#[cfg(test)]
mod tests {
    #[cfg(feature = "native-backend")]
    mod paired_hub_http_tests {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/model_management/paired_hub_http_tests.rs"
        ));
    }
    use super::*;
    #[cfg(feature = "native-backend")]
    use crate::model_hub::fixtures::variant_hub;
    use crate::model_hub::fixtures::{Transfer, hub};
    use axum::{
        Router,
        body::{Body, BodyDataStream},
        http::{Request, StatusCode},
    };
    use tokio_stream::StreamExt;
    use tower::ServiceExt;
    #[tokio::test]
    async fn shutdown_settles_real_transfer_backing_even_after_its_status_changes() {
        let root = tempfile::tempdir().unwrap();
        let (client, server) = hub(Transfer::Slow).await;
        let original = state(root.path(), client);
        let router = crate::app(original.clone());
        let mut feed = Feed::open(router.clone()).await;
        assert_eq!(
            call(router.clone(), "POST", "/models", request()).await.0,
            StatusCode::OK
        );
        feed.until(|event| {
            event["event"] == "download_progress"
                && event["data"]["progress"].as_object().is_some_and(|files| {
                    files.iter().any(|(url, file)| {
                        url.ends_with("/tokenizer.json")
                            && file["done"].as_u64().unwrap() > 0
                            && file["done"].as_u64().unwrap() < file["total"].as_u64().unwrap()
                    })
                })
        })
        .await;
        let manager = original.model_manager.clone().unwrap();
        let completion = manager
            .transfer_completions_for_test()
            .last()
            .unwrap()
            .clone();
        assert!(
            !*completion.borrow(),
            "the real transfer must still own its backing before stop"
        );
        let handles = original.registry.begin_shutdown().unwrap();
        assert!(handles.is_empty());
        manager.request_shutdown().unwrap();
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            manager.finish_shutdown(),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(
            *completion.borrow(),
            "shutdown returned before the original task's actual owner-drop witness"
        );
        assert!(manager.transfer_completions_for_test().is_empty());
        assert_eq!(
            call(router.clone(), "POST", "/models", request()).await.0,
            StatusCode::SERVICE_UNAVAILABLE
        );
        drop(feed);
        drop(router);
        drop(manager);
        drop(original);
        server.abort();
    }
    fn state(root: &std::path::Path, hub: HubClient) -> crate::AppState {
        state_with_model_limit(root, hub, 128)
    }
    fn state_with_model_limit(
        root: &std::path::Path,
        hub: HubClient,
        models: usize,
    ) -> crate::AppState {
        let defaults = crate::ServerConfig::default();
        state_with_cache_limits(
            root,
            hub,
            crate::model_cache::CacheLimits {
                bytes: defaults.model_cache_max_bytes.get(),
                files: defaults.model_cache_max_files.get(),
                models,
            },
        )
    }
    fn state_with_cache_limits(
        root: &std::path::Path,
        hub: HubClient,
        limits: crate::model_cache::CacheLimits,
    ) -> crate::AppState {
        let mut state = crate::AppState::load_from_specs(
            Vec::new(),
            crate::ServerConfig {
                model_cache_dir: Some(root.into()),
                enable_model_management_endpoints: true,
                model_cache_max_models: std::num::NonZeroUsize::new(limits.models).unwrap(),
                model_cache_max_bytes: std::num::NonZeroU64::new(limits.bytes).unwrap(),
                model_cache_max_files: std::num::NonZeroUsize::new(limits.files).unwrap(),
                model_downloads: std::num::NonZeroUsize::new(1).unwrap(),
                ..Default::default()
            },
        )
        .unwrap();
        let old = state.model_manager.take().unwrap();
        state.model_manager = Some(ModelManager::with_test_hub(
            old.cache_for_test(),
            state.registry.clone(),
            Vec::new(),
            1,
            hub,
        ));
        state
    }
    async fn reopen_with_cache_limits(
        root: &std::path::Path,
        hub: HubClient,
        limits: crate::model_cache::CacheLimits,
    ) -> crate::AppState {
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                match crate::AppState::load_from_specs(
                    Vec::new(),
                    crate::ServerConfig {
                        model_cache_dir: Some(root.into()),
                        enable_model_management_endpoints: true,
                        model_cache_max_bytes: std::num::NonZeroU64::new(limits.bytes).unwrap(),
                        model_cache_max_files: std::num::NonZeroUsize::new(limits.files).unwrap(),
                        model_cache_max_models: std::num::NonZeroUsize::new(limits.models).unwrap(),
                        ..Default::default()
                    },
                ) {
                    Ok(mut state) => {
                        let old = state.model_manager.take().unwrap();
                        state.model_manager = Some(ModelManager::with_test_hub(
                            old.cache_for_test(),
                            state.registry.clone(),
                            Vec::new(),
                            1,
                            hub.clone(),
                        ));
                        break state;
                    }
                    Err(error) => {
                        assert!(format!("{error:#}").contains("another server"), "{error:#}");
                        tokio::task::yield_now().await;
                    }
                }
            }
        })
        .await
        .expect("old HTTP owners release their cache lock before cleanup-only startup")
    }
    fn primary_snapshots(
        root: &std::path::Path,
    ) -> BTreeMap<std::path::PathBuf, (Vec<u8>, Option<u64>)> {
        let mut result = BTreeMap::new();
        for directory in std::fs::read_dir(root).unwrap() {
            let directory = directory.unwrap();
            if !directory
                .file_name()
                .to_string_lossy()
                .starts_with("package-")
            {
                continue;
            }
            for name in [
                "model-Q4_K_M-00001-of-00002.gguf",
                "model-Q4_K_M-00002-of-00002.gguf",
                "model-Q8_0.gguf",
            ] {
                let path = directory.path().join(name);
                if !path.exists() {
                    continue;
                }
                #[cfg(unix)]
                let inode = {
                    use std::os::unix::fs::MetadataExt;
                    Some(std::fs::metadata(&path).unwrap().ino())
                };
                #[cfg(not(unix))]
                let inode = None;
                result.insert(path.clone(), (std::fs::read(path).unwrap(), inode));
            }
        }
        result
    }
    async fn call(router: Router, method: &str, path: &str, body: Value) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 2 * 1024 * 1024)
            .await
            .unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }
    struct Feed {
        body: BodyDataStream,
        buffer: Vec<u8>,
    }
    impl Feed {
        async fn open(router: Router) -> Self {
            let response = router
                .oneshot(
                    Request::builder()
                        .uri("/models/sse")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            Self {
                body: response.into_body().into_data_stream(),
                buffer: Vec::new(),
            }
        }
        async fn until(&mut self, predicate: impl Fn(&Value) -> bool) -> Vec<Value> {
            let mut values = Vec::new();
            let result = tokio::time::timeout(std::time::Duration::from_secs(10), async {
                loop {
                    if let Some(index) = self.buffer.windows(2).position(|part| part == b"\n\n") {
                        let frame = self.buffer.drain(..index + 2).collect::<Vec<_>>();
                        let frame = std::str::from_utf8(&frame).unwrap();
                        if let Some(data) =
                            frame.lines().find_map(|line| line.strip_prefix("data: "))
                        {
                            let value: Value = serde_json::from_str(data).unwrap();
                            let done = predicate(&value);
                            values.push(value);
                            if done {
                                return std::mem::take(&mut values);
                            }
                        }
                    } else {
                        let chunk = self
                            .body
                            .next()
                            .await
                            .expect("SSE connection ended")
                            .unwrap();
                        self.buffer.extend_from_slice(&chunk);
                        assert!(
                            self.buffer.len() < 1024 * 1024,
                            "fixture SSE frame must remain bounded"
                        );
                    }
                }
            })
            .await;
            result.unwrap_or_else(|error| {
                panic!(
                    "expected management event before timeout: {error}; observed events: {values:?}"
                )
            })
        }
    }
    fn request() -> Value {
        json!({"model":"owner/package","sidecars":[]})
    }
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn http_package_variant_identity_covers_progress_load_inference_and_independent_deletion()
    {
        let root = tempfile::tempdir().unwrap();
        let (client, trace, server) =
            variant_hub("onnx_genai_workflows/decision", true, true, None).await;
        let router = crate::app(state(root.path(), client));
        let mut feed = Feed::open(router.clone()).await;
        for id in ["owner/package:small", "owner/package:other"] {
            let (status, value) = call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":id,"sidecars":[]}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{id}: {value}");
            let events = feed
                .until(|event| {
                    (event["event"] == "download_finished" || event["event"] == "download_failed")
                        && event["model"] == id
                })
                .await;
            assert_eq!(
                events.last().unwrap()["event"],
                "download_finished",
                "{id} actual transfer events: {events:?}"
            );
            let progress = events
                .iter()
                .filter(|event| event["event"] == "download_progress" && event["model"] == id)
                .collect::<Vec<_>>();
            assert!(!progress.is_empty(), "{events:?}");
            for event in progress {
                let files = event["data"]["progress"].as_object().unwrap();
                assert_eq!(files.len(), 6);
                assert!(
                    files.keys().all(|url| !url.contains("/large/")
                        && !url.contains(":small")
                        && !url.contains(":other")),
                    "{event}"
                );
                assert_eq!(
                    files
                        .values()
                        .map(|file| file["total"].as_u64().unwrap())
                        .sum::<u64>(),
                    event["data"]["total"].as_u64().unwrap()
                );
            }
        }
        let (_, models) = call(router.clone(), "GET", "/v1/models", Value::Null).await;
        assert_eq!(models["data"].as_array().unwrap().len(), 2);
        for (id, text, expected) in [
            ("owner/package:small", "hello", "a"),
            ("owner/package:other", "world", "b"),
        ] {
            let (status, value) =
                call(router.clone(), "POST", "/models/load", json!({"model":id})).await;
            assert_eq!(status, StatusCode::OK, "{id}: {value}");
            let encoded = id.replace('/', "%2F").replace(':', "%3A");
            let (status, props) = call(
                router.clone(),
                "GET",
                &format!("/props?model={encoded}"),
                Value::Null,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{props}");
            assert!(
                props["chat_template"]
                    .as_str()
                    .unwrap()
                    .contains("messages[0].content"),
                "{props}"
            );
            assert_eq!(
                props["nxrt_capabilities"]["managed_model_formats"],
                json!([
                    "nxrt_package",
                    "ort_model_package",
                    "gguf_artifact_set",
                    "llama_server_preset",
                    "repository_file_artifact_set"
                ])
            );
            let (status,answer) = call(router.clone(),"POST","/v1/systemone",json!({"model":id,"state":text,"questions":{
                "select":{"type":"choice","instructions":"the","criteria":{"a":"hello","b":"world"}}
            }})).await;
            assert_eq!(status, StatusCode::OK, "{answer}");
            assert_eq!(answer["model"], id);
            assert_eq!(answer["answers"]["select"]["choice"], expected);
            let (status, value) = call(
                router.clone(),
                "DELETE",
                &format!("/models?model={encoded}"),
                Value::Null,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{value}");
            feed.until(|event| event["event"] == "model_remove" && event["model"] == id)
                .await;
            let (_, models) = call(router.clone(), "GET", "/models", Value::Null).await;
            if id.ends_with(":small") {
                assert_eq!(models["data"].as_array().unwrap().len(), 1);
                assert_eq!(models["data"][0]["id"], "owner/package:other");
                assert_eq!(models["data"][0]["in_cache"], true);
            } else {
                assert!(models["data"].as_array().unwrap().is_empty());
            }
        }
        assert!(
            trace
                .lock()
                .unwrap()
                .iter()
                .all(|path| !path.contains("/large/"))
        );
        assert_eq!(
            std::fs::read_dir(root.path()).unwrap().count(),
            1,
            "only the stable cache lock remains"
        );
        server.abort();
    }

    #[tokio::test]
    async fn http_download_stream_load_native_inference_and_delete_form_one_workflow() {
        let root = tempfile::tempdir().unwrap();
        let (client, server) = hub(Transfer::Valid).await;
        let state = state(root.path(), client);
        let router = crate::app(state);
        let (_, props) = call(router.clone(), "GET", "/props", Value::Null).await;
        assert_eq!(props["role"], "router");
        assert_eq!(props["nxrt_capabilities"]["model_management"], true);
        assert_eq!(
            props["nxrt_capabilities"]["managed_model_formats"],
            json!([
                "nxrt_package",
                "ort_model_package",
                "gguf_artifact_set",
                "llama_server_preset",
                "repository_file_artifact_set"
            ])
        );
        assert_eq!(props["nxrt_capabilities"]["server_tools"], false);
        let mut feed = Feed::open(router.clone()).await;
        let (status, ack) = call(router.clone(), "POST", "/models", request()).await;
        assert_eq!(status, StatusCode::OK, "{ack}");
        assert_eq!(ack, json!({"success":true}));
        let events = feed
            .until(|event| event["event"] == "download_finished")
            .await;
        let progress = events
            .iter()
            .filter(|event| event["event"] == "download_progress")
            .collect::<Vec<_>>();
        assert!(!progress.is_empty(), "{events:?}");
        for event in progress {
            let files = event["data"]["progress"].as_object().unwrap();
            assert_eq!(
                files.len(),
                3,
                "every event includes the complete file plan"
            );
            assert_eq!(
                files
                    .values()
                    .map(|file| file["total"].as_u64().unwrap())
                    .sum::<u64>(),
                event["data"]["total"].as_u64().unwrap(),
                "the frontend's per-file sum must equal the package total"
            );
            for (url, file) in files {
                assert!(url.contains(&format!("/resolve/{}/", "a".repeat(40))));
                assert!(file["done"].as_u64().unwrap() <= file["total"].as_u64().unwrap());
            }
        }
        let (status, models) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(models["data"][0]["in_cache"], true);
        assert_eq!(models["data"][0]["can_remove"], true);
        assert_eq!(models["data"][0]["source"], "cache");
        let (status, error) = call(
            router.clone(),
            "POST",
            "/models",
            json!({"model":"owner/package","revision":"another"}),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{error}");
        let (status, reply) = call(
            router.clone(),
            "POST",
            "/models/load",
            json!({"model":"owner/package"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let (status,answer)=call(router.clone(),"POST","/v1/systemone",json!({"model":"owner/package","state":"hello","questions":{"x":{"type":"noul","instructions":"the","criteria":{"false":"hello","true":"world"}}}})).await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        let probability = answer["answers"]["x"]["noul"].as_f64().unwrap();
        assert!(probability > 0.2 && probability < 0.3, "{answer}");
        assert_eq!(answer["usage"]["output_tokens"], 0);
        let (status, reply) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fpackage",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let (_, models) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert!(models["data"].as_array().unwrap().is_empty());
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
        feed.until(|event| event["event"] == "model_remove").await;
        server.abort();
    }
    #[tokio::test]
    async fn http_failed_download_retries_its_original_commit_without_resolving_the_branch_again() {
        let root = tempfile::tempdir().unwrap();
        let (client, server) = hub(Transfer::FailOnce).await;
        let router = crate::app(state(root.path(), client));
        let mut feed = Feed::open(router.clone()).await;
        assert_eq!(
            call(router.clone(), "POST", "/models", request()).await.0,
            StatusCode::OK
        );
        let events = feed
            .until(|event| event["event"] == "download_failed")
            .await;
        assert!(
            events.last().unwrap()["data"]["message"]
                .as_str()
                .unwrap()
                .contains("ended at")
        );
        let (_, models) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(models["data"][0]["status"]["value"], "incomplete");
        assert_eq!(models["data"][0]["in_cache"], false);
        let (status, error) = call(
            router.clone(),
            "POST",
            "/models/load",
            json!({"model":"owner/package"}),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
        let (status,error)=call(router.clone(),"POST","/v1/systemone",json!({"model":"owner/package","state":"hello","questions":{"x":{"type":"noul","instructions":"the"}}})).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
        let (status, error) = call(
            router.clone(),
            "POST",
            "/models",
            json!({"model":"owner/package","revision":"another"}),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{error}");
        assert_eq!(
            call(router.clone(), "POST", "/models", request()).await.0,
            StatusCode::OK
        );
        // The mock changes main to an unavailable commit on a second metadata request.
        feed.until(|event| event["event"] == "download_finished")
            .await;
        assert_eq!(
            call(
                router,
                "DELETE",
                "/models?model=owner%2Fpackage",
                Value::Null
            )
            .await
            .0,
            StatusCode::OK
        );
        server.abort();
    }
    #[tokio::test]
    async fn http_pause_restart_and_resume_preserve_incomplete_downloads() {
        let root = tempfile::tempdir().unwrap();
        let (client, server) = hub(Transfer::Slow).await;
        let original = state(root.path(), client);
        let router = crate::app(original.clone());
        let mut feed = Feed::open(router.clone()).await;
        assert_eq!(
            call(router.clone(), "POST", "/models", request()).await.0,
            StatusCode::OK
        );
        feed.until(|event| {
            event["event"] == "download_progress"
                && event["data"]["progress"].as_object().is_some_and(|files| {
                    files.iter().any(|(url, file)| {
                        url.ends_with("/tokenizer.json")
                            && file["done"].as_u64().unwrap() > 0
                            && file["done"].as_u64().unwrap() < file["total"].as_u64().unwrap()
                    })
                })
        })
        .await;
        let (status, error) = call(
            router.clone(),
            "POST",
            "/models",
            json!({"model":"owner/another","sidecars":[]}),
        )
        .await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{error}");
        let (status, reply) = call(
            router.clone(),
            "POST",
            "/models/unload",
            json!({"model":"owner/package"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let events = feed
            .until(|event| event["event"] == "download_failed")
            .await;
        assert_eq!(events.last().unwrap()["data"]["stopped"], true);
        drop(feed);
        drop(router);
        drop(original);
        server.abort();
        let (client, server) = hub(Transfer::Valid).await;
        let mut client = Some(client);
        // The old SSE owner releases its state asynchronously after the body closes.
        let recovered = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                match crate::AppState::load_from_specs(
                    Vec::new(),
                    crate::ServerConfig {
                        model_cache_dir: Some(root.path().into()),
                        enable_model_management_endpoints: true,
                        ..Default::default()
                    },
                ) {
                    Ok(mut recovered) => {
                        let old = recovered.model_manager.take().unwrap();
                        recovered.model_manager = Some(ModelManager::with_test_hub(
                            old.cache_for_test(),
                            recovered.registry.clone(),
                            Vec::new(),
                            2,
                            client.take().unwrap(),
                        ));
                        break recovered;
                    }
                    Err(error) => {
                        assert!(format!("{error:#}").contains("another server"), "{error:#}");
                        tokio::task::yield_now().await;
                    }
                }
            }
        })
        .await
        .expect("old state releases the process lock");
        let router = crate::app(recovered);
        let (_, models) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(models["data"][0]["status"]["value"], "incomplete");
        let mut feed = Feed::open(router.clone()).await;
        assert_eq!(
            call(router.clone(), "POST", "/models", request()).await.0,
            StatusCode::OK
        );
        feed.until(|event| event["event"] == "download_finished")
            .await;
        assert_eq!(
            call(
                router,
                "DELETE",
                "/models?model=owner%2Fpackage",
                Value::Null
            )
            .await
            .0,
            StatusCode::OK
        );
        server.abort();
    }
    #[tokio::test]
    async fn http_cache_opt_in_and_unsupported_sources_fail_before_work() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision");
        let router = crate::app(crate::AppState::load(&fixture, None).unwrap());
        assert_eq!(
            call(router, "POST", "/models", request()).await.0,
            StatusCode::FORBIDDEN
        );
        let root = tempfile::tempdir().unwrap();
        let (client, server) = hub(Transfer::Valid).await;
        let router = crate::app(state(root.path(), client));
        for body in [
            json!({"model":"../escape"}),
            json!({"model":"https://host/repo"}),
            json!({"model":"owner/package:Q4"}),
        ] {
            assert_eq!(
                call(router.clone(), "POST", "/models", body).await.0,
                StatusCode::BAD_REQUEST
            );
        }
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/package","sidecars":["mmproj"]})
            )
            .await
            .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(
                router,
                "DELETE",
                "/models?model=owner%2Fpackage&sidecar=mmproj",
                Value::Null
            )
            .await
            .0,
            StatusCode::CONFLICT
        );
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
        server.abort();
    }
    #[tokio::test]
    async fn http_cache_quota_rejects_before_creating_a_transfer() {
        let root = tempfile::tempdir().unwrap();
        let (hub, server) = hub(Transfer::Valid).await;
        let mut state = crate::AppState::load_from_specs(
            Vec::new(),
            crate::ServerConfig {
                model_cache_dir: Some(root.path().into()),
                enable_model_management_endpoints: true,
                model_cache_max_files: std::num::NonZeroUsize::new(3).unwrap(),
                ..Default::default()
            },
        )
        .unwrap();
        let old = state.model_manager.take().unwrap();
        state.model_manager = Some(ModelManager::with_test_hub(
            old.cache_for_test(),
            state.registry.clone(),
            Vec::new(),
            1,
            hub,
        ));
        let router = crate::app(state);
        let (status, error) = call(router.clone(), "POST", "/models", request()).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("quota exhausted")
        );
        let (_, models) = call(router, "GET", "/models", Value::Null).await;
        assert!(models["data"].as_array().unwrap().is_empty());
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
        server.abort();
    }
    #[tokio::test]
    async fn configured_models_cannot_alias_or_be_deleted_as_managed_cache_files() {
        let root = tempfile::tempdir().unwrap();
        let config = crate::ServerConfig {
            model_cache_dir: Some(root.path().into()),
            ..Default::default()
        };
        let spec = crate::ModelSpec {
            preset: None,
            package_variant: None,
            id: "configured".into(),
            path: root.path().join("future").into(),
            eager: false,
            warmup: false,
            pinned: false,
        };
        let error = crate::AppState::load_from_specs(vec![spec], config.clone())
            .err()
            .expect("configured cache aliases must fail before loading");
        assert!(
            error.to_string().contains("inside the managed cache"),
            "{error:#}"
        );
        let external = tempfile::tempdir().unwrap();
        std::fs::write(external.path().join("operator-data"), "keep").unwrap();
        let state = crate::AppState::load_from_specs(
            vec![crate::ModelSpec {
                preset: None,
                package_variant: None,
                id: "configured".into(),
                path: external.path().into(),
                eager: false,
                warmup: false,
                pinned: false,
            }],
            config,
        )
        .unwrap();
        let router = crate::app(state);
        let (status, error) = call(router, "DELETE", "/models?model=configured", Value::Null).await;
        assert_eq!(status, StatusCode::CONFLICT, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("operator-configured")
        );
        assert_eq!(
            std::fs::read_to_string(external.path().join("operator-data")).unwrap(),
            "keep"
        );
    }
    #[tokio::test]
    async fn http_gguf_default_explicit_sidecars_augmentation_shared_delete_and_cache_only_load() {
        let root = tempfile::tempdir().unwrap();
        let (hub, trace, server) = crate::model_hub::gguf::fixture().await;
        let router = crate::app(state(root.path(), hub));
        let mut feed = Feed::open(router.clone()).await;
        for body in [
            json!({"model":"owner/gguf:Q4_K_M","sidecars":[]}),
            json!({"model":"owner/gguf:Q8_0"}),
        ] {
            let id = body["model"].as_str().unwrap().to_owned();
            let (status, value) = call(router.clone(), "POST", "/models", body).await;
            assert_eq!(status, StatusCode::OK, "{value}");
            let events = feed
                .until(|event| event["event"] == "download_finished" && event["model"] == id)
                .await;
            assert!(
                events
                    .iter()
                    .any(|event| event["event"] == "download_progress"),
                "{events:?}"
            );
        }
        let (_, value) = call(router.clone(), "GET", "/models", Value::Null).await;
        let models = value["data"].as_array().unwrap();
        let q4 = models
            .iter()
            .find(|m| m["id"] == "owner/gguf:Q4_K_M")
            .unwrap();
        let q8 = models
            .iter()
            .find(|m| m["id"] == "owner/gguf:Q8_0")
            .unwrap();
        assert_eq!(q4["sidecars"], json!([]));
        assert_eq!(q8["sidecars"], json!(["mmproj"]));
        assert_eq!(q4["executable"], false);
        assert_eq!(q4["in_cache"], true);
        assert!(q4.get("architecture").is_none());
        let (status, value) = call(
            router.clone(),
            "POST",
            "/models/load",
            json!({"model":"owner/gguf:Q4_K_M"}),
        )
        .await;
        // The transfer/ownership fixture deliberately stores GGUF-prefixed
        // non-model bytes. Real source-group framing now identifies their
        // malformed header before any provider load, not a missing executor.
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
        assert_eq!(value["error"]["type"], "invalid_request_error");
        let message = value["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("invalid cached GGUF header")
                && message.contains("unsupported GGUF version 1769107501")
                && message.contains("restore the complete original little-endian source group")
                && message.contains("use little-endian v2 or v3"),
            "{value}"
        );
        let before = trace.lock().unwrap().clone();
        let (status, value) = call(
            router.clone(),
            "POST",
            "/models",
            json!({"model":"owner/gguf:Q4_K_M","sidecars":["mmproj","mtp"]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{value}");
        feed.until(|event| {
            event["event"] == "download_finished" && event["model"] == "owner/gguf:Q4_K_M"
        })
        .await;
        let after = trace.lock().unwrap().clone();
        let added = &after[before.len()..];
        assert!(
            added.iter().any(|p| p.ends_with("mtp-Q4_K_M.gguf")),
            "{added:?}"
        );
        assert!(
            added
                .iter()
                .any(|p| p.ends_with(&format!("revision/{}", "a".repeat(40)))),
            "{added:?}"
        );
        assert!(
            !added.iter().any(
                |p| p.contains("/resolve/") && (p.contains("model-Q4") || p.contains("mmproj"))
            ),
            "base and shared projector must be copied without network: {added:?}"
        );
        let (status, value) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fgguf%3AQ4_K_M&sidecar=mmproj",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{value}");
        let (_, value) = call(router.clone(), "GET", "/models", Value::Null).await;
        for model in value["data"].as_array().unwrap() {
            assert!(
                !model["sidecars"]
                    .as_array()
                    .unwrap()
                    .contains(&json!("mmproj")),
                "{value}"
            );
        }
        let (status, value) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fgguf%3AQ4_K_M",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{value}");
        let (_, value) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(value["data"].as_array().unwrap().len(), 1);
        assert_eq!(value["data"][0]["id"], "owner/gguf:Q8_0");
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf","sidecars":["unknown"]})
            )
            .await
            .0,
            StatusCode::BAD_REQUEST
        );
        drop(feed);
        drop(router);
        server.abort();
    }
    #[tokio::test]
    async fn http_gguf_unrelated_transfer_allows_sidecar_delete_and_both_survive_restart_resume() {
        async fn reopen(root: &std::path::Path, hub: HubClient) -> crate::AppState {
            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                loop {
                    match crate::AppState::load_from_specs(
                        Vec::new(),
                        crate::ServerConfig {
                            model_cache_dir: Some(root.into()),
                            enable_model_management_endpoints: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(mut state) => {
                            let old = state.model_manager.take().unwrap();
                            state.model_manager = Some(ModelManager::with_test_hub(
                                old.cache_for_test(),
                                state.registry.clone(),
                                Vec::new(),
                                1,
                                hub.clone(),
                            ));
                            break state;
                        }
                        Err(error) => {
                            assert!(format!("{error:#}").contains("another server"), "{error:#}");
                            tokio::task::yield_now().await;
                        }
                    }
                }
            })
            .await
            .expect("closed HTTP/SSE owners release the old cache lock")
        }
        let root = tempfile::tempdir().unwrap();
        let (hub, trace, gate, server) =
            crate::model_hub::gguf::fixture_with_unrelated_transfer().await;
        let router = crate::app(state(root.path(), hub.clone()));
        let mut feed = Feed::open(router.clone()).await;
        let stable = json!({"model":"owner/gguf:Q4_K_M"});
        assert_eq!(
            call(router.clone(), "POST", "/models", stable).await.0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_finished").await;
        let other = json!({"model":"owner/other:Q8_0","sidecars":[]});
        assert_eq!(
            call(router.clone(), "POST", "/models", other.clone())
                .await
                .0,
            StatusCode::OK
        );
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                if trace.lock().unwrap().iter().any(|p| {
                    p.starts_with("/owner/other/resolve/") && p.ends_with("model-Q8_0.gguf")
                }) {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("unrelated actual HTTP payload request reaches its barrier");
        feed.until(|e| {
            e["event"] == "download_progress"
                && e["model"] == "owner/other:Q8_0"
                && e["data"]["done"].as_u64().is_some_and(|done| done > 0)
        })
        .await;
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(
            catalog["data"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["id"] == "owner/other:Q8_0")
                .unwrap()["status"]["value"],
            "downloading"
        );
        let (status, value) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fgguf%3AQ4_K_M&sidecar=mmproj",
            Value::Null,
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "unrelated immutable source must not block stable sidecar deletion: {value}"
        );
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models/unload",
                json!({"model":"owner/other:Q8_0"})
            )
            .await
            .0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_failed" && e["model"] == "owner/other:Q8_0")
            .await;
        drop(feed);
        drop(router);
        let router = crate::app(reopen(root.path(), hub.clone()).await);
        let mut feed = Feed::open(router.clone()).await;
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        let entries = catalog["data"].as_array().unwrap();
        assert_eq!(
            entries
                .iter()
                .find(|m| m["id"] == "owner/gguf:Q4_K_M")
                .unwrap()["sidecars"],
            json!([])
        );
        assert_eq!(
            entries
                .iter()
                .find(|m| m["id"] == "owner/other:Q8_0")
                .unwrap()["status"]["value"],
            "incomplete"
        );
        gate.add_permits(1);
        assert_eq!(
            call(router.clone(), "POST", "/models", other).await.0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_finished" && e["model"] == "owner/other:Q8_0")
            .await;
        assert!(
            trace
                .lock()
                .unwrap()
                .iter()
                .any(|p| p.starts_with("range:bytes=")),
            "persisted unrelated prefix must resume using actual HTTP Range"
        );
        drop(feed);
        drop(router);
        let router = crate::app(reopen(root.path(), hub).await);
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"].as_array().unwrap().len(), 2);
        for model in catalog["data"].as_array().unwrap() {
            assert_eq!(model["in_cache"], true);
            assert_eq!(model["sidecars"], json!([]));
            assert_eq!(model["executable"], false);
        }
        drop(router);
        server.abort();
    }
    #[tokio::test]
    async fn http_gguf_same_source_sidecar_transfer_conflicts_without_mutating_cached_selection() {
        let root = tempfile::tempdir().unwrap();
        let (hub, trace, gate, server) =
            crate::model_hub::gguf::fixture_with_related_transfer().await;
        gate.add_permits(1);
        let router = crate::app(state(root.path(), hub));
        let mut feed = Feed::open(router.clone()).await;
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf:Q4_K_M"})
            )
            .await
            .0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_finished").await;
        assert_eq!(gate.forget_permits(1), 1);
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf:Q8_0"})
            )
            .await
            .0,
            StatusCode::OK
        );
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                if trace
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|p| p.contains("/resolve/") && p.ends_with("model-Q8_0.gguf"))
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("related transfer reaches actual HTTP payload barrier");
        let (status, value) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fgguf%3AQ4_K_M&sidecar=mmproj",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{value}");
        assert!(
            value.to_string().contains("same repository/commit/file"),
            "{value}"
        );
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(
            catalog["data"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["id"] == "owner/gguf:Q4_K_M")
                .unwrap()["sidecars"],
            json!(["mmproj"])
        );
        gate.add_permits(1);
        feed.until(|e| e["event"] == "download_finished" && e["model"] == "owner/gguf:Q8_0")
            .await;
        assert_eq!(
            call(
                router.clone(),
                "DELETE",
                "/models?model=owner%2Fgguf%3AQ4_K_M&sidecar=mmproj",
                Value::Null
            )
            .await
            .0,
            StatusCode::OK
        );
        drop(feed);
        drop(router);
        server.abort();
    }
    #[tokio::test]
    async fn http_gguf_registration_owner_rejection_refunds_stage_and_same_process_retry_succeeds()
    {
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = crate::model_hub::gguf::fixture().await;
        let state = state_with_model_limit(root.path(), hub, 2);
        let registry = state.registry.clone();
        let router = crate::app(state);
        let mut feed = Feed::open(router.clone()).await;
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf:Q4_K_M"})
            )
            .await
            .0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_finished").await;
        let owner = registry.cached_packages().unwrap().pop().unwrap();
        let request = json!({"model":"owner/gguf:Q4_K_M","sidecars":["mtp"]});
        let (status, value) = call(router.clone(), "POST", "/models", request.clone()).await;
        assert_eq!(status, StatusCode::CONFLICT, "{value}");
        assert!(value.to_string().contains("quota refunded"), "{value}");
        assert!(
            !std::fs::read_dir(root.path()).unwrap().any(|e| e
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".nxrt-stage-")),
            "rejected registration must remove its unregistered durable stage"
        );
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"][0]["sidecars"], json!(["mmproj"]));
        drop(owner);
        let (status, value) = call(router.clone(), "POST", "/models", request).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "with model limit2, retry requires both the old stage name and quota to have been released: {value}"
        );
        feed.until(|e| e["event"] == "download_finished").await;
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf:Q8_0"})
            )
            .await
            .0,
            StatusCode::OK,
            "a second model proves completed augmentation released its old model credit"
        );
        feed.until(|e| e["event"] == "download_finished" && e["model"] == "owner/gguf:Q8_0")
            .await;
        drop(feed);
        drop(router);
        drop(registry);
        server.abort();
    }

    #[tokio::test]
    async fn http_gguf_draft_only_restart_load_refusal_and_last_sidecar_delete_remove_catalog_entry()
     {
        async fn reopen(root: &std::path::Path, hub: HubClient) -> crate::AppState {
            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                loop {
                    match crate::AppState::load_from_specs(
                        Vec::new(),
                        crate::ServerConfig {
                            model_cache_dir: Some(root.into()),
                            enable_model_management_endpoints: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(mut state) => {
                            let old = state.model_manager.take().unwrap();
                            state.model_manager = Some(ModelManager::with_test_hub(
                                old.cache_for_test(),
                                state.registry.clone(),
                                Vec::new(),
                                1,
                                hub.clone(),
                            ));
                            break state;
                        }
                        Err(error) => {
                            assert!(format!("{error:#}").contains("another server"), "{error:#}");
                            tokio::task::yield_now().await;
                        }
                    }
                }
            })
            .await
            .expect("old HTTP/SSE owners release the cache before restart")
        }
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = crate::model_hub::gguf::fixture().await;
        let router = crate::app(state(root.path(), hub.clone()));
        let mut feed = Feed::open(router.clone()).await;
        for (repo, sidecars) in [
            ("draft", json!(["mtp"])),
            ("drafts", json!(["mtp", "dflash"])),
        ] {
            let id = format!("owner/{repo}:Q8_0");
            let (status, value) = call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":id,"sidecars":sidecars}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "draft-only {id}: {value}");
            feed.until(|e| e["event"] == "download_finished" && e["model"] == id)
                .await;
        }
        drop(feed);
        drop(router);
        let state = reopen(root.path(), hub.clone()).await;
        for package in state.registry.cached_packages().unwrap() {
            assert!(package.artifacts().unwrap().primary.is_empty());
            assert!(!package.artifacts().unwrap().sidecars.is_empty());
        }
        let router = crate::app(state);
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"].as_array().unwrap().len(), 2);
        for model in catalog["data"].as_array().unwrap() {
            assert_eq!(model["executable"], false);
            assert!(model.get("architecture").is_none());
        }
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models/load",
                json!({"model":"owner/draft:Q8_0"})
            )
            .await
            .0,
            StatusCode::NOT_IMPLEMENTED
        );
        assert_eq!(
            call(
                router.clone(),
                "DELETE",
                "/models?model=owner%2Fdraft%3AQ8_0&sidecar=mtp",
                Value::Null
            )
            .await
            .0,
            StatusCode::OK
        );
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models/load",
                json!({"model":"owner/draft:Q8_0"})
            )
            .await
            .0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call(
                router.clone(),
                "DELETE",
                "/models?model=owner%2Fdrafts%3AQ8_0&sidecar=mtp",
                Value::Null
            )
            .await
            .0,
            StatusCode::OK
        );
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"].as_array().unwrap().len(), 1);
        assert_eq!(catalog["data"][0]["sidecars"], json!(["dflash"]));
        drop(router);
        let router = crate::app(reopen(root.path(), hub.clone()).await);
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"][0]["sidecars"], json!(["dflash"]));
        assert_eq!(
            call(
                router.clone(),
                "DELETE",
                "/models?model=owner%2Fdrafts%3AQ8_0&sidecar=dflash",
                Value::Null
            )
            .await
            .0,
            StatusCode::OK
        );
        drop(router);
        let router = crate::app(reopen(root.path(), hub).await);
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"], json!([]));
        assert!(!std::fs::read_dir(root.path()).unwrap().any(|e| {
            let name = e.unwrap().file_name();
            let name = name.to_string_lossy();
            name.starts_with("package-")
                || name.starts_with(".nxrt-stage-")
                || name.starts_with(".nxrt-trash-")
        }));
        drop(router);
        server.abort();
    }
    #[tokio::test]
    async fn http_gguf_cached_post_is_idempotent_under_one_model_quota_and_retained_owner() {
        let root = tempfile::tempdir().unwrap();
        let (hub, trace, server) = crate::model_hub::gguf::fixture().await;
        let state = state_with_model_limit(root.path(), hub, 1);
        let registry = state.registry.clone();
        let router = crate::app(state);
        let mut feed = Feed::open(router.clone()).await;
        let initial = json!({"model":"owner/gguf:Q4_K_M"});
        assert_eq!(
            call(router.clone(), "POST", "/models", initial.clone())
                .await
                .0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_finished").await;
        let owner = registry.cached_packages().unwrap().pop().unwrap();
        let before = trace.lock().unwrap().clone();
        for body in [
            initial.clone(),
            initial,
            json!({"model":"owner/gguf:Q4_K_M","sidecars":[]}),
            json!({"model":"owner/gguf:Q4_K_M","sidecars":["mmproj"]}),
        ] {
            let (status, value) = call(router.clone(), "POST", "/models", body).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "a satisfied request must not replace its retained owner or reserve a second model: {value}"
            );
        }
        let current = registry.cached_packages().unwrap().pop().unwrap();
        assert!(Arc::ptr_eq(&owner, &current));
        drop(current);
        assert_eq!(
            *trace.lock().unwrap(),
            before,
            "idempotent POST must not resolve metadata or re-fetch payload"
        );
        assert!(!std::fs::read_dir(root.path()).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".nxrt-stage-")
        }));
        let (status, value) = call(
            router.clone(),
            "POST",
            "/models",
            json!({"model":"owner/gguf:Q4_K_M","sidecars":["mtp"]}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "a real new sidecar still requires staging peak capacity: {value}"
        );
        assert!(
            !trace.lock().unwrap()[before.len()..]
                .iter()
                .any(|p| p.contains("/resolve/") && p.ends_with(".gguf"))
        );
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf:Q4_K_M","revision":"another"})
            )
            .await
            .0,
            StatusCode::CONFLICT
        );
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"][0]["sidecars"], json!(["mmproj"]));
        drop(owner);
        drop(feed);
        drop(router);
        drop(registry);
        server.abort();
    }

    #[tokio::test]
    async fn http_gguf_known_missing_optional_coverage_is_persisted_and_idempotent_after_restart() {
        let root = tempfile::tempdir().unwrap();
        let (hub, trace, server) = crate::model_hub::gguf::fixture().await;
        let router = crate::app(state_with_model_limit(root.path(), hub.clone(), 1));
        let mut feed = Feed::open(router.clone()).await;
        let body = json!({"model":"owner/noprojector:Q4_K_M","sidecars":["mmproj","eagle3"]});
        assert_eq!(
            call(router.clone(), "POST", "/models", body.clone())
                .await
                .0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_finished").await;
        drop(feed);
        drop(router);
        let state = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                match crate::AppState::load_from_specs(
                    Vec::new(),
                    crate::ServerConfig {
                        model_cache_dir: Some(root.path().into()),
                        enable_model_management_endpoints: true,
                        model_cache_max_models: std::num::NonZeroUsize::new(1).unwrap(),
                        ..Default::default()
                    },
                ) {
                    Ok(mut state) => {
                        let old = state.model_manager.take().unwrap();
                        state.model_manager = Some(ModelManager::with_test_hub(
                            old.cache_for_test(),
                            state.registry.clone(),
                            Vec::new(),
                            1,
                            hub.clone(),
                        ));
                        break state;
                    }
                    Err(error) => {
                        assert!(format!("{error:#}").contains("another server"), "{error:#}");
                        tokio::task::yield_now().await;
                    }
                }
            }
        })
        .await
        .expect("initial HTTP/SSE owners release their cache lock");
        let owner = state.registry.cached_packages().unwrap().pop().unwrap();
        let artifacts = owner.artifacts().unwrap();
        assert!(artifacts.sidecars.is_empty());
        assert_eq!(
            artifacts.resolved_sidecars,
            [
                crate::model_hub::SidecarKind::Mmproj,
                crate::model_hub::SidecarKind::Dflash,
                crate::model_hub::SidecarKind::Eagle3,
                crate::model_hub::SidecarKind::Dspark,
            ]
            .into_iter()
            .collect()
        );
        let router = crate::app(state);
        let before = trace.lock().unwrap().clone();
        for request in [
            body,
            json!({"model":"owner/noprojector:Q4_K_M"}),
            json!({"model":"owner/noprojector:Q4_K_M","sidecars":[]}),
            json!({"model":"owner/noprojector:Q4_K_M","sidecars":["eagle3"]}),
            json!({"model":"owner/noprojector:Q4_K_M","sidecars":["dspark"]}),
        ] {
            let (status, value) = call(router.clone(), "POST", "/models", request).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "known absence at this immutable commit is resolved coverage, not missing cache data: {value}"
            );
        }
        assert_eq!(
            *trace.lock().unwrap(),
            before,
            "persisted missing-kind proof must avoid a new Hub request"
        );
        let (status, value) = call(
            router.clone(),
            "POST",
            "/models",
            json!({"model":"owner/noprojector:Q4_K_M","sidecars":["mtp"]}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "a previously unresolved actual draft is not covered: {value}"
        );
        assert!(!std::fs::read_dir(root.path()).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".nxrt-stage-")
        }));
        drop(owner);
        drop(router);
        server.abort();
    }

    #[tokio::test]
    async fn model_management_routes_require_explicit_policy_opt_in() {
        let root = tempfile::tempdir().unwrap();
        let disabled = crate::AppState::load_from_specs(
            Vec::new(),
            crate::ServerConfig {
                model_cache_dir: Some(root.path().into()),
                enable_admin_endpoints: false,
                enable_model_management_endpoints: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(disabled.model_manager.is_some());
        let disabled_router = crate::app(disabled);
        for path in ["/models/load", "/models/unload"] {
            let response = disabled_router
                .clone()
                .oneshot(
                    axum::http::Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("content-type", "application/json")
                        .body(axum::body::Body::from(r#"{"model":"missing"}"#))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::NOT_FOUND,
                "{path} must not be registered when both enable_admin_endpoints and enable_model_management_endpoints are false"
            );
        }
        drop(disabled_router);

        let enabled = crate::AppState::load_from_specs(
            Vec::new(),
            crate::ServerConfig {
                model_cache_dir: Some(root.path().into()),
                enable_admin_endpoints: false,
                enable_model_management_endpoints: true,
                ..Default::default()
            },
        )
        .unwrap();
        let enabled_router = crate::app(enabled);
        let (status, body) = call(
            enabled_router,
            "POST",
            "/models/load",
            json!({"model": "missing"}),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("missing"),
            "explicitly enabled /models/load must reach the handler: {body}"
        );
    }
    #[tokio::test]
    async fn http_gguf_sidecar_cleanup_preserves_primary_inodes_at_one_model_and_near_byte_quota() {
        for models in [1, 2] {
            let root = tempfile::tempdir().unwrap();
            let (hub, trace, server) = crate::model_hub::gguf::fixture_for_cleanup_capacity().await;
            let plan = hub
                .plan(
                    HubModel::new("owner/gguf:Q4_K_M".into(), "main".into()).unwrap(),
                    crate::model_hub::HubLimits {
                        bytes: u64::MAX,
                        files: 100,
                    },
                )
                .await
                .unwrap();
            let limits = crate::model_cache::CacheLimits {
                bytes: plan.bytes() + plan.encode().unwrap().len() as u64 + 64,
                files: 100,
                models,
            };
            let router = crate::app(state_with_cache_limits(root.path(), hub, limits));
            let mut feed = Feed::open(router.clone()).await;
            assert_eq!(
                call(
                    router.clone(),
                    "POST",
                    "/models",
                    json!({"model":"owner/gguf:Q4_K_M"})
                )
                .await
                .0,
                StatusCode::OK
            );
            feed.until(|e| e["event"] == "download_finished").await;
            let before = primary_snapshots(root.path());
            assert_eq!(before.len(), 2);
            assert!(before.values().all(|(bytes, _)| bytes.len() == 1024 * 1024));
            let draft = json!({"model":"owner/draft:Q8_0","sidecars":["mtp"]});
            assert_eq!(
                call(router.clone(), "POST", "/models", draft.clone())
                    .await
                    .0,
                StatusCode::TOO_MANY_REQUESTS,
                "the live byte/model quota is full before cleanup"
            );
            let requests = trace.lock().unwrap().clone();
            let (status, value) = call(
                router.clone(),
                "DELETE",
                "/models?model=owner%2Fgguf%3AQ4_K_M&sidecar=mmproj",
                Value::Null,
            )
            .await;
            assert_eq!(
                status,
                StatusCode::OK,
                "cleanup must not reserve another model or duplicate the 2 MiB primary: {value}"
            );
            assert_eq!(
                primary_snapshots(root.path()),
                before,
                "primary bytes, paths and Unix inodes must be unchanged"
            );
            assert_eq!(
                *trace.lock().unwrap(),
                requests,
                "cleanup must not fetch retained data"
            );
            assert!(!std::fs::read_dir(root.path()).unwrap().any(|e| {
                e.unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".nxrt-stage-")
            }));
            let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
            assert_eq!(catalog["data"][0]["sidecars"], json!([]));
            let (status, value) = call(router.clone(), "POST", "/models", draft).await;
            if models == 1 {
                assert_eq!(
                    call(
                        router.clone(),
                        "POST",
                        "/models",
                        json!({"model":"owner/gguf:Q4_K_M","sidecars":["mtp"]})
                    )
                    .await
                    .0,
                    StatusCode::TOO_MANY_REQUESTS,
                    "real sidecar augmentation still requires its full temporary model credit"
                );
                assert_eq!(
                    status,
                    StatusCode::TOO_MANY_REQUESTS,
                    "new data still requires a second model slot: {value}"
                );
            } else {
                assert_eq!(
                    status,
                    StatusCode::OK,
                    "released sidecar byte credit must admit new data: {value}"
                );
                feed.until(|e| {
                    e["event"] == "download_finished" && e["model"] == "owner/draft:Q8_0"
                })
                .await;
            }
            assert_eq!(primary_snapshots(root.path()), before);
            drop(feed);
            drop(router);
            server.abort();
        }
    }
    #[tokio::test]
    async fn http_gguf_cleanup_after_tighter_model_file_and_byte_quotas_keeps_both_cached_quants() {
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = crate::model_hub::gguf::fixture().await;
        let router = crate::app(state(root.path(), hub.clone()));
        let mut feed = Feed::open(router.clone()).await;
        for id in ["owner/gguf:Q4_K_M", "owner/gguf:Q8_0"] {
            assert_eq!(
                call(router.clone(), "POST", "/models", json!({"model":id}))
                    .await
                    .0,
                StatusCode::OK
            );
            feed.until(|e| e["event"] == "download_finished" && e["model"] == id)
                .await;
        }
        let before = primary_snapshots(root.path());
        assert_eq!(before.len(), 3);
        drop(feed);
        drop(router);
        let tight = crate::model_cache::CacheLimits {
            bytes: 1,
            files: 1,
            models: 1,
        };
        let router = crate::app(reopen_with_cache_limits(root.path(), hub.clone(), tight).await);
        let (status, value) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fgguf%3AQ4_K_M&sidecar=mmproj",
            Value::Null,
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "owned cleanup participants must not be limited to the tightened model quota: {value}"
        );
        assert_eq!(primary_snapshots(root.path()), before);
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"].as_array().unwrap().len(), 2);
        assert!(
            catalog["data"]
                .as_array()
                .unwrap()
                .iter()
                .all(|m| m["sidecars"] == json!([]))
        );
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf:Q4_K_M","sidecars":[]})
            )
            .await
            .0,
            StatusCode::OK,
            "zero-growth cache hit remains available above admission quotas"
        );
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/draft:Q8_0","sidecars":["mtp"]})
            )
            .await
            .0,
            StatusCode::TOO_MANY_REQUESTS,
            "new payloads remain blocked until usage is within current quotas"
        );
        drop(router);
        let router = crate::app(reopen_with_cache_limits(root.path(), hub, tight).await);
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"].as_array().unwrap().len(), 2);
        assert!(
            catalog["data"]
                .as_array()
                .unwrap()
                .iter()
                .all(|m| m["sidecars"] == json!([]))
        );
        assert_eq!(primary_snapshots(root.path()), before);
        drop(router);
        server.abort();
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod package_workflow_tests {
    use crate::model_hub::{
        HubLimits, HubModel,
        fixtures::{package_hub, unpruned_control},
    };
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn selected_package_workflow_runs_through_the_real_systemone_route() {
        package_workflow(false).await;
    }
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn default_package_shared_workflow_runs_through_the_real_systemone_route() {
        package_workflow(true).await;
    }
    #[cfg(feature = "native-backend")]
    async fn package_workflow(default_selection: bool) {
        let id = if default_selection {
            "owner/package"
        } else {
            "owner/package:small"
        };
        use tower::ServiceExt;
        for shared in [false, true] {
            let (client, _, task) = package_hub(
                "onnx_genai_workflows/decision",
                true,
                shared,
                None,
                default_selection,
            )
            .await;
            let plan = client
                .plan(
                    HubModel::new(id.into(), "main".into()).unwrap(),
                    HubLimits {
                        bytes: 1024 * 1024,
                        files: 16,
                    },
                )
                .await
                .unwrap();
            let root = tempfile::tempdir().unwrap();
            let (cache, _, _) = crate::model_cache::ModelCache::open(
                root.path(),
                crate::model_cache::CacheLimits {
                    bytes: 4 * 1024 * 1024,
                    files: 32,
                    models: 2,
                },
            )
            .unwrap();
            let transfer = cache.begin_seeded(plan, &[]).unwrap();
            let (_control, mut pause) = tokio::sync::watch::channel(false);
            let completed = match transfer.run(&client, &mut pause, |_| {}).await {
                crate::model_cache::TransferOutcome::Complete(completed) => completed,
                crate::model_cache::TransferOutcome::Failed(failure) => panic!(
                    "selected composed package transfer failed: {:#}; inspect the fixture's portable file paths and retry",
                    failure.cause
                ),
                crate::model_cache::TransferOutcome::Paused(_) => panic!(
                    "selected composed package transfer paused unexpectedly; retain its live false pause sender until completion"
                ),
            };
            let published = completed.publish().unwrap();
            assert_eq!(
                published
                    .executable_spec()
                    .expect("executable package fixture")
                    .path
                    .join("large")
                    .exists(),
                default_selection
            );
            let control = if default_selection {
                Some(unpruned_control(&client).await)
            } else {
                None
            };
            for backend in [
                nxrt_engine::EngineDecodeBackend::Native,
                nxrt_engine::EngineDecodeBackend::Ort,
            ] {
                let paths = std::iter::once(
                    published
                        .executable_spec()
                        .expect("executable package fixture")
                        .path,
                )
                .chain(
                    control
                        .as_ref()
                        .map(|(_, _, transfer)| transfer.path().into()),
                );
                for path in paths {
                    let mut spec = published
                        .executable_spec()
                        .expect("executable package fixture");
                    spec.path = path;
                    spec.eager = true;
                    let mut config = crate::ServerConfig::default();
                    config.engine_config.decode_backend = backend;
                    config.engine_config.native_device = Some(nxrt_engine::NativeDecodeDevice::Cpu);
                    let state = crate::AppState::load_from_specs(vec![spec], config).unwrap();
                    let router = crate::app(state);
                    for (text, expected) in [("hello", "a"), ("world", "b")] {
                        let body = serde_json::json!({"model":id,"state":text,"questions":{
                            "select":{"type":"choice","instructions":"the","criteria":{"a":"hello","b":"world"}}
                        }});
                        let response = router
                            .clone()
                            .oneshot(
                                axum::http::Request::post("/v1/systemone")
                                    .header("content-type", "application/json")
                                    .body(axum::body::Body::from(body.to_string()))
                                    .unwrap(),
                            )
                            .await
                            .unwrap();
                        let status = response.status();
                        let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
                            .await
                            .unwrap();
                        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                        assert_eq!(status, axum::http::StatusCode::OK, "{backend:?}: {value}");
                        assert_eq!(value["model"], id);
                        assert_eq!(
                            value["answers"]["select"]["choice"], expected,
                            "{backend:?}: {value}"
                        );
                        assert_eq!(value["usage"]["output_tokens"], 0);
                    }
                }
            }
            task.abort();
        }
    }
}
