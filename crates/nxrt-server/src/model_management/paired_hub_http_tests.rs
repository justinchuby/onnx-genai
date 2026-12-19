// Real Hub HTTP → durable ModelCache → public load → Native image chat.
use super::*;
use axum::{extract::Request as HubRequest, response::IntoResponse, routing::get};
use base64::Engine as _;
use sha2::{Digest, Sha256};
// Shared canonical fixture also contains unrelated scalar/wire helpers.
#[allow(dead_code)]
mod paired_oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
}
fn image_request(model: &str, png: &[u8], stream: bool) -> Value {
    let image = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png)
    );
    json!({"model":model,"messages":[{"role":"user","content":[{"type":"text","text":"a "},{"type":"image_url","image_url":{"url":image}},{"type":"text","text":" b"}]}],"max_tokens":3,"temperature":0,"ignore_eos":true,"logprobs":true,"top_logprobs":7,"stream":stream,"stream_options":{"include_usage":true}})
}
async fn image_wire(router: Router, body: Value) -> (StatusCode, String) {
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
    let bytes = axum::body::to_bytes(response.into_body(), 2 * 1024 * 1024)
        .await
        .unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}
fn cache_files(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files.extend(cache_files(&path));
        } else {
            files.push(path);
        }
    }
    files
}
#[tokio::test]
async fn hub_download_cache_load_auto_mmproj_executes_native_image_chat_and_explicit_empty_stays_text()
 {
    let decoder = paired_oracle::Fixture::new(4, vec![4, 4]).bare_container();
    let projector = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf"
    ))
    .to_vec();
    // Tags select repository artifacts; actual stored tensors stay F32 and are
    // admitted by their real GGUF codes, not inferred from the filenames.
    let files = BTreeMap::from([
        ("model-Q8_0.gguf".to_owned(), decoder.clone()),
        ("model-Q4_K_M.gguf".to_owned(), decoder.clone()),
        ("mmproj-F16.gguf".to_owned(), projector.clone()),
    ]);
    let commit = "a".repeat(40);
    let info = json!({"sha":commit,"siblings":files.iter().map(|(name,bytes)|json!({"rfilename":name,"size":bytes.len(),"lfs":{"size":bytes.len(),"sha256":format!("{:x}",Sha256::digest(bytes))}})).collect::<Vec<_>>()});
    let trace = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen = trace.clone();
    let hub_router = Router::new().fallback_service(get(move |request: HubRequest| {
        let info = info.clone();
        let files = files.clone();
        let seen = seen.clone();
        async move {
            let path = request.uri().path().to_owned();
            seen.lock().unwrap().push(path.clone());
            if path == "/api/models/owner/paired/revision/main"
                || path == format!("/api/models/owner/paired/revision/{}", "a".repeat(40))
            {
                return axum::Json(info).into_response();
            }
            if let Some(bytes) = path
                .strip_prefix(&format!("/owner/paired/resolve/{}/", "a".repeat(40)))
                .and_then(|name| files.get(name))
            {
                return bytes.clone().into_response();
            }
            StatusCode::NOT_FOUND.into_response()
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hub = HubClient::for_test_endpoint(
        format!("http://{}/", listener.local_addr().unwrap())
            .parse()
            .unwrap(),
    );
    let server = tokio::spawn(async move { axum::serve(listener, hub_router).await.unwrap() });
    let root = tempfile::tempdir().unwrap();
    let mut state = crate::AppState::load_from_specs(
        Vec::new(),
        crate::ServerConfig {
            model_cache_dir: Some(root.path().into()),
            enable_model_management_endpoints: true,
            engine_config: nxrt_engine::EngineConfig {
                decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                limits: nxrt_engine::ResourceLimits {
                    disk_spill_limit: Some(nxrt_engine::ResourceLimit::Bytes(0)),
                    ..Default::default()
                },
                ..Default::default()
            },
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
    let mut feed = Feed::open(router.clone()).await;
    let paired = "owner/paired:Q8_0";
    let text = "owner/paired:Q4_K_M";
    for request in [json!({"model":paired}), json!({"model":text,"sidecars":[]})] {
        let id = request["model"].as_str().unwrap().to_owned();
        let (status, reply) = call(router.clone(), "POST", "/models", request).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        feed.until(|event| event["event"] == "download_finished" && event["model"] == id)
            .await;
    }
    let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
    let entries = catalog["data"].as_array().unwrap();
    assert_eq!(
        entries.iter().find(|m| m["id"] == paired).unwrap()["sidecars"],
        json!(["mmproj"])
    );
    assert_eq!(
        entries.iter().find(|m| m["id"] == text).unwrap()["sidecars"],
        json!([])
    );
    let transferred = trace.lock().unwrap().clone();
    // No local path/ModelSpec injection: both loads resolve the real downloaded
    // immutable cache manifest through the public route.
    for id in [paired, text] {
        let (status, reply) =
            call(router.clone(), "POST", "/models/load", json!({"model":id})).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
    }
    assert_eq!(
        *trace.lock().unwrap(),
        transferred,
        "cache-only load must not reopen or redownload the Hub sources"
    );
    let wide = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png"
    ));
    let tall = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-preprocess/tests/fixtures/clip_pillow/tall_odd.png"
    ));
    let mut answers = Vec::new();
    for image in [wide.as_slice(), tall.as_slice()] {
        let (status, wire) = image_wire(router.clone(), image_request(paired, image, false)).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let reply: Value = serde_json::from_str(&wire).unwrap();
        assert_eq!(reply["usage"]["prompt_tokens"], 6);
        assert_eq!(reply["usage"]["completion_tokens"], 3);
        answers.push(reply);
    }
    assert_ne!(
        answers[0]["choices"][0]["logprobs"]["content"][0]["top_logprobs"],
        answers[1]["choices"][0]["logprobs"]["content"][0]["top_logprobs"],
        "downloaded auto projector must change actual Native numeric results for different images"
    );
    let (status, wire) = image_wire(router.clone(), image_request(paired, wide, true)).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    assert_eq!(wire.matches("data: [DONE]").count(), 1);
    let events = wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|s| *s != "[DONE]")
        .map(|s| serde_json::from_str::<Value>(s).unwrap())
        .collect::<Vec<_>>();
    assert!(events.iter().all(|event| event.get("error").is_none()));
    assert!(
        events
            .iter()
            .any(|event| event["usage"]["prompt_tokens"] == 6
                && event["usage"]["completion_tokens"] == 3)
    );
    let streamed_first = events
        .iter()
        .find_map(|event| {
            event["choices"][0]["logprobs"]["content"]
                .as_array()
                .and_then(|rows| rows.first())
        })
        .expect("SSE must publish actual token probability rows");
    assert_eq!(
        streamed_first["top_logprobs"],
        answers[0]["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    );
    let (status, reply) = call(router.clone(), "POST", "/v1/chat/completions", json!({"model":text,"messages":[{"role":"user","content":"a b"}],"max_tokens":1,"temperature":0,"ignore_eos":true})).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["usage"]["prompt_tokens"], 2);
    let (status, wire) = image_wire(router.clone(), image_request(text, wide, false)).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "explicit empty sidecars must not silently execute another cached model's projector: {wire}"
    );
    let (status, wire) = image_wire(router.clone(), image_request(paired, wide, false)).await;
    assert_eq!(status, StatusCode::OK, "healthy paired retry: {wire}");
    drop(feed);
    drop(router);
    let cached = cache_files(root.path());
    assert!(
        cached
            .iter()
            .filter(|p| p.extension().is_none_or(|e| e != "lock"))
            .any(|p| std::fs::read(p).unwrap() == decoder)
    );
    assert!(
        cached
            .iter()
            .filter(|p| p.extension().is_none_or(|e| e != "lock"))
            .any(|p| std::fs::read(p).unwrap() == projector)
    );
    assert!(
        cached
            .iter()
            .all(|p| p.extension().is_none_or(|e| e != "onnx")),
        "no ONNX graph may be materialized: {cached:?}"
    );
    let requests = trace.lock().unwrap().clone();
    for name in ["model-Q8_0.gguf", "model-Q4_K_M.gguf", "mmproj-F16.gguf"] {
        assert!(
            requests
                .iter()
                .any(|p| p.ends_with(&format!("/resolve/{}/{name}", "a".repeat(40)))),
            "actual payload missing from Hub transfer trace: {requests:?}"
        );
    }
    server.abort();
}

// One canonical synthetic model, original split containers; not a checkpoint.
#[allow(dead_code)] // Shared fixture includes scalar-independent writer controls.
mod split_qwen4_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/qwen4exp_fixture.rs"
    ));
}
#[tokio::test]
async fn hub_split_metadata_zero_missing_member_retry_loads_native_qwen4_text_buffered_and_sse() {
    let fixture = split_qwen4_fixture::SyntheticQwen4Fixture::new();
    let shards = fixture.split_files();
    let names = [
        "model-Q8_0-00001-of-00003.gguf",
        "model-Q8_0-00002-of-00003.gguf",
        "model-Q8_0-00003-of-00003.gguf",
    ];
    for (i, bytes) in shards.iter().enumerate() {
        let index = nxrt_loader::gguf_index(bytes, bytes.len() as u64).unwrap();
        if i == 0 {
            assert!(
                index.tensors.is_empty(),
                "first member must really be metadata-only"
            );
            assert!(index.metadata.contains_key("tokenizer.ggml.tokens"));
            assert!(index.metadata.contains_key("tokenizer.chat_template"));
        } else {
            assert!(!index.tensors.is_empty());
            assert!(!index.metadata.contains_key("tokenizer.ggml.tokens"));
            assert!(!index.metadata.contains_key("tokenizer.chat_template"));
        }
    }
    let mut files = names
        .iter()
        .zip(&shards)
        .map(|(name, bytes)| ((*name).to_owned(), bytes.clone()))
        .collect::<BTreeMap<_, _>>();
    let primary_bytes = shards.iter().map(|bytes| bytes.len() as u64).sum::<u64>();
    // These unrequested role names must never become primary shards. Their
    // contents are real GGUF containers, but no MTP/projector execution is claimed.
    files.insert("mtp-Q8_0.gguf".into(), fixture.single_file());
    files.insert(
        "mmproj-F16.gguf".into(),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf"
        ))
        .to_vec(),
    );
    let commit = "b".repeat(40);
    let info = json!({"sha":commit,"siblings":files.iter().map(|(name,bytes)|json!({
        "rfilename":name,"size":bytes.len(),"lfs":{"size":bytes.len(),"sha256":format!("{:x}",Sha256::digest(bytes))}
    })).collect::<Vec<_>>()});
    let trace = Arc::new(Mutex::new(Vec::<String>::new()));
    let missing = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let seen = trace.clone();
    let missing_member = missing.clone();
    let hub_router = Router::new().fallback_service(get(move |request: HubRequest| {
        let info = info.clone();
        let files = files.clone();
        let seen = seen.clone();
        let missing = missing_member.clone();
        async move {
            let path = request.uri().path().to_owned();
            seen.lock().unwrap().push(path.clone());
            if path == "/api/models/owner/hybrid/revision/main"
                || path == format!("/api/models/owner/hybrid/revision/{}", "b".repeat(40))
            {
                return axum::Json(info).into_response();
            }
            if path.ends_with("/model-Q8_0-00003-of-00003.gguf")
                && missing.load(std::sync::atomic::Ordering::SeqCst)
            {
                return StatusCode::NOT_FOUND.into_response();
            }
            if let Some(bytes) = path
                .strip_prefix(&format!("/owner/hybrid/resolve/{}/", "b".repeat(40)))
                .and_then(|name| files.get(name))
            {
                return bytes.clone().into_response();
            }
            StatusCode::NOT_FOUND.into_response()
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hub = HubClient::for_test_endpoint(
        format!("http://{}/", listener.local_addr().unwrap())
            .parse()
            .unwrap(),
    );
    let server = tokio::spawn(async move { axum::serve(listener, hub_router).await.unwrap() });
    let root = tempfile::tempdir().unwrap();
    let mut state = crate::AppState::load_from_specs(
        Vec::new(),
        crate::ServerConfig {
            model_cache_dir: Some(root.path().into()),
            enable_model_management_endpoints: true,
            engine_config: nxrt_engine::EngineConfig {
                decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                limits: nxrt_engine::ResourceLimits {
                    disk_spill_limit: Some(nxrt_engine::ResourceLimit::Bytes(0)),
                    ..Default::default()
                },
                ..Default::default()
            },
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
    let registry = state.registry.clone();
    let router = crate::app(state);
    let mut feed = Feed::open(router.clone()).await;
    let id = "owner/hybrid:Q8_0";
    let download = json!({"model":id,"sidecars":[]});
    let (status, reply) = call(router.clone(), "POST", "/models", download.clone()).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let terminal = feed
        .until(|e| {
            e["model"] == id
                && matches!(
                    e["event"].as_str(),
                    Some("download_finished" | "download_failed")
                )
        })
        .await;
    let failed = terminal.last().unwrap();
    assert_eq!(failed["event"], "download_failed", "{terminal:?}");
    assert!(
        failed.to_string().contains("404"),
        "real missing member cause: {failed}"
    );
    let (status, reply) = call(router.clone(), "POST", "/models/load", json!({"model":id})).await;
    assert!(
        !status.is_success(),
        "an incomplete source group must not load: {reply}"
    );
    missing.store(false, std::sync::atomic::Ordering::SeqCst);
    let (status, reply) = call(router.clone(), "POST", "/models", download).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "same-source healthy download retry: {reply}"
    );
    let terminal = feed
        .until(|e| {
            e["model"] == id
                && matches!(
                    e["event"].as_str(),
                    Some("download_finished" | "download_failed")
                )
        })
        .await;
    assert_eq!(
        terminal.last().unwrap()["event"],
        "download_finished",
        "{terminal:?}"
    );
    let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
    let entry = catalog["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["id"] == id)
        .unwrap();
    assert_eq!(entry["sidecars"], json!([]));
    let transferred = trace.lock().unwrap().clone();
    for name in names {
        assert!(
            transferred
                .iter()
                .any(|p| p.ends_with(&format!("/resolve/{}/{name}", "b".repeat(40)))),
            "missing original transfer {name}: {transferred:?}"
        );
    }
    assert!(
        !transferred.iter().any(|p| p.contains("/resolve/")
            && (p.ends_with("/mtp-Q8_0.gguf") || p.ends_with("/mmproj-F16.gguf"))),
        "unrequested companion cannot enter primary role: {transferred:?}"
    );
    let (status, reply) = call(router.clone(), "POST", "/models/load", json!({"model":id})).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "complete source group must execute canonical load: {reply}"
    );
    assert_eq!(
        registry
            .lookup_loaded(id)
            .unwrap()
            .unwrap()
            .resident_bytes(),
        primary_bytes,
        "loaded byte accounting uses all declared primary members"
    );
    assert_eq!(
        *trace.lock().unwrap(),
        transferred,
        "load uses exact downloaded cache members, no Hub reopen"
    );
    let body = json!({"model":id,"messages":[{"role":"user","content":"abc"}],
        "max_tokens":3,"temperature":0,"ignore_eos":true,"logprobs":true,"top_logprobs":7});
    let (status, buffered) =
        call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{buffered}");
    assert_eq!(
        buffered["usage"]["prompt_tokens"], 3,
        "tokenizer/template exist only in metadata shard zero"
    );
    assert_eq!(buffered["usage"]["completion_tokens"], 3);
    let expected = buffered["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap();
    assert_eq!(
        expected.len(),
        3,
        "actual Native prefill and two cached steps"
    );
    for score in expected {
        assert!(score["logprob"].as_f64().is_some_and(f64::is_finite));
        assert_eq!(score["top_logprobs"].as_array().unwrap().len(), 7);
    }
    let mut streaming = body;
    streaming["stream"] = json!(true);
    streaming["stream_options"] = json!({"include_usage":true});
    let (status, wire) = image_wire(router.clone(), streaming).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    assert_eq!(wire.matches("data: [DONE]").count(), 1);
    let events = wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert!(
        events.iter().all(|e| e.get("error").is_none()),
        "{events:?}"
    );
    let actual = events
        .iter()
        .filter_map(|e| e["choices"][0]["logprobs"]["content"].as_array())
        .flatten()
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(
        &actual, expected,
        "buffered and SSE expose the same actual Native distributions"
    );
    assert!(
        events
            .iter()
            .any(|e| e["usage"]["prompt_tokens"] == 3 && e["usage"]["completion_tokens"] == 3)
    );
    drop(feed);
    drop(router);
    drop(registry);
    let cached = cache_files(root.path());
    for bytes in &shards {
        assert!(
            cached
                .iter()
                .filter(|p| p.extension().is_none_or(|e| e != "lock"))
                .any(|path| std::fs::read(path).unwrap() == *bytes),
            "each original source member must persist exactly"
        );
    }
    assert!(
        cached
            .iter()
            .all(|p| p.extension().is_none_or(|e| e != "onnx")),
        "no fake/exported ONNX artifacts: {cached:?}"
    );
    assert_eq!(*trace.lock().unwrap(), transferred);
    server.abort();
}
