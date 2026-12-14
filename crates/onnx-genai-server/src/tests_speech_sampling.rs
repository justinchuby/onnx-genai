use super::*;

fn sampled_speech_router(fixture: &str) -> axum::Router {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows")
        .join(fixture);
    let config = ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        engine_config: EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
        ..Default::default()
    };
    app(AppState::load_with_config(&path, Some("sampled".into()), config).unwrap())
}
async fn sampled_json(router: axum::Router, path: &str, body: Value) -> axum::response::Response {
    router
        .oneshot(
            Request::post(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
}
async fn sampled_wav(response: axum::response::Response) -> Vec<u8> {
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/wav");
    to_bytes(response.into_body(), 4096).await.unwrap().to_vec()
}
// Independent RIFF chunk walk, not the production WAV encoder/decoder.
fn sole_sample(wav: &[u8]) -> i16 {
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    let mut p = 12;
    while p + 8 <= wav.len() {
        let n = u32::from_le_bytes(wav[p + 4..p + 8].try_into().unwrap()) as usize;
        if &wav[p..p + 4] == b"data" {
            assert_eq!(n, 2);
            return i16::from_le_bytes(wav[p + 8..p + 10].try_into().unwrap());
        }
        p += 8 + n + (n & 1);
    }
    panic!("expected one actual PCM16 frame")
}

#[tokio::test]
async fn speech_sampling_native_policy_changes_actual_codec_wav_and_wire_aliases() {
    let router = sampled_speech_router("speech_sampled");
    for path in ["/tts", "/v1/audio/speech"] {
        let base = json!({"model":"sampled","input":"seen","temperature":0,"repeat_penalty":1});
        let zero = sampled_wav(sampled_json(router.clone(), path, base.clone()).await).await;
        assert_eq!(
            sole_sample(&zero),
            0,
            "seen token0 has logits2 vs token1 1.5"
        );
        let mut penalized = base.clone();
        penalized["repeat_penalty"] = json!(2);
        let half = sampled_wav(sampled_json(router.clone(), path, penalized.clone()).await).await;
        assert_eq!(
            sole_sample(&half),
            16384,
            "penalty2 changes seen logit2 to1, so Gather token1 yields PCM0.5"
        );
        assert_ne!(half, zero);
        for body in [
            json!({"model":"sampled","input":"seen","temperature":0,"repeat_penalty":null,"repetition_penalty":2}),
            json!({"model":"sampled","input":"seen","temperature":0,"repeat_penalty":2,"repetition_penalty":"shadowed-invalid"}),
        ] {
            assert_eq!(
                sampled_wav(sampled_json(router.clone(), path, body).await).await,
                half
            );
        }
        let form = "--sample\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nsampled\r\n--sample\r\nContent-Disposition: form-data; name=\"input\"\r\n\r\nseen\r\n--sample\r\nContent-Disposition: form-data; name=\"temperature\"\r\n\r\n0\r\n--sample\r\nContent-Disposition: form-data; name=\"repeat_penalty\"\r\n\r\n2\r\n--sample\r\nContent-Disposition: form-data; name=\"repetition_penalty\"\r\n\r\nshadowed-invalid\r\n--sample--\r\n";
        let response = router
            .clone()
            .oneshot(
                Request::post(path)
                    .header(header::CONTENT_TYPE, "multipart/form-data; boundary=sample")
                    .body(Body::from(form))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(sampled_wav(response).await, half);
        for (field, value) in [
            ("temperature", json!(-1)),
            ("top_p", json!(1.1)),
            ("top_k", json!(-1)),
            ("seed", json!(-2)),
            ("repeat_penalty", json!(0)),
        ] {
            let mut bad = base.clone();
            bad[field] = value;
            let response = sampled_json(router.clone(), path, bad).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(field)
            );
        }
        assert_eq!(
            sampled_wav(sampled_json(router.clone(), path, penalized).await).await,
            half
        );
    }
}

#[tokio::test]
async fn speech_sampling_seed_replays_topk_and_graph_owned_refuses_without_poisoning_retry() {
    let router = sampled_speech_router("speech_sampled");
    let seeded = json!({"model":"sampled","input":"seen","temperature":1,"top_k":2,"top_p":1,"seed":18446744073709551615_u64});
    let a = sampled_wav(sampled_json(router.clone(), "/tts", seeded.clone()).await).await;
    let b = sampled_wav(sampled_json(router.clone(), "/tts", seeded).await).await;
    assert_eq!(a, b);
    assert!(matches!(sole_sample(&a), 0 | 16384));
    let greedy = json!({"model":"sampled","input":"seen","temperature":1,"top_k":1,"seed":123});
    assert_eq!(
        sole_sample(&sampled_wav(sampled_json(router, "/tts", greedy).await).await),
        0
    );
    let graph = sampled_speech_router("speech_wav");
    let response = sampled_json(
        graph.clone(),
        "/tts",
        json!({"model":"sampled","input":"hello","temperature":0}),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(
        json_body(response).await["error"]["message"]
            .as_str()
            .unwrap()
            .contains("token-policy")
    );
    assert!(
        !sampled_wav(sampled_json(graph, "/tts", json!({"model":"sampled","input":"hello"})).await)
            .await
            .is_empty()
    );
}

#[tokio::test]
async fn speech_sampling_filters_and_seed_select_actual_codec_tokens() {
    let router = sampled_speech_router("speech_sampled");
    let base = json!({"model":"sampled","input":"seen","temperature":1,"top_k":2,"top_p":1,"repeat_penalty":1});
    let mut zero_seed = None;
    let mut half_seed = None;
    for seed in 0..64_u64 {
        let mut body = base.clone();
        body["seed"] = json!(seed);
        let sample =
            sole_sample(&sampled_wav(sampled_json(router.clone(), "/tts", body).await).await);
        match sample {
            0 => zero_seed.get_or_insert(seed),
            16384 => half_seed.get_or_insert(seed),
            value => panic!("declared codec maps only token0/1 to PCM0/0.5; got {value}"),
        };
        if zero_seed.is_some() && half_seed.is_some() {
            break;
        }
    }
    let zero_seed = zero_seed.expect("categorical selection must reach token0");
    let half_seed =
        half_seed.expect("seed must affect actual categorical selection, not force greedy output");
    for _ in 0..4 {
        for (seed, expected) in [(zero_seed, 0), (half_seed, 16384)] {
            let mut body = base.clone();
            body["seed"] = json!(seed);
            assert_eq!(
                sole_sample(&sampled_wav(sampled_json(router.clone(), "/tts", body).await).await),
                expected
            );
        }
    }
    for (field, value) in [
        ("temperature", json!(0)),
        ("top_k", json!(1)),
        ("top_p", json!(0.5)),
    ] {
        let mut body = base.clone();
        body["seed"] = json!(half_seed);
        body[field] = value;
        // Logits2 vs1.5: zero temperature/top-k1 select token0; its softmax
        // mass exceeds0.5, so top-p0.5 independently leaves that same token.
        assert_eq!(
            sole_sample(&sampled_wav(sampled_json(router.clone(), "/tts", body).await).await),
            0,
            "{field} must change token choice before the real codec"
        );
    }
}

mod incremental_pcm_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_streaming_pcm.rs"
    ));
}

fn incremental_pcm_router(
    late_nonfinite: bool,
    empty_first: bool,
    gate: Option<onnx_genai_engine::test_support::NativeStreamTestGate>,
) -> (tempfile::TempDir, axum::Router, AppState) {
    let root = tempfile::tempdir().unwrap();
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    incremental_pcm_fixture::build(
        root.path(),
        &fixtures,
        incremental_pcm_fixture::Options {
            nonfinite_second: late_nonfinite,
            empty_first,
        },
    );
    let metadata_path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata_path).unwrap()).unwrap();
    let workflow = &mut metadata["pipeline"]["workflow"];
    workflow["manifest"]["adapter_abis"]["onnx-genai.text-assembly"] =
        serde_yaml::to_value("1").unwrap();
    workflow["components"]["speech_text_assembly"] = serde_yaml::to_value(json!({
        "implementation":{"kind":"adapter","abi":"onnx-genai.text-assembly","version":"1","artifact":"speech_processor.json"},
        "contract":{"id":"onnx-genai.text-assembly","version":"1"}
    })).unwrap();
    std::fs::write(&metadata_path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
    std::fs::write(
        root.path().join("speech_processor.json"),
        json!({
            "max_input_tokens":8,"max_output_units":2,"state_advance_units":0,
            "segments":[{"field":"input"}]
        })
        .to_string(),
    )
    .unwrap();
    let config = ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        engine_config: EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            ..Default::default()
        }
        .with_native_stream_test_gate(gate),
        ..Default::default()
    };
    let state = AppState::load_with_config(root.path(), Some("pcm".into()), config).unwrap();
    (root, app(state.clone()), state)
}
fn incremental_request(stream: bool, format: &str) -> Value {
    json!({"model":"pcm","input":"hello","stream":stream,"response_format":format,
        "max_output_units":2,"temperature":0})
}
fn scalar_pcm16(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| {
            (value.clamp(-1.0, 1.0).mul_add(32767.0, 0.0).round() as i16).to_le_bytes()
        })
        .collect()
}

#[tokio::test]
async fn speech_native_committed_pcm_first_batch_precedes_second_quantum_and_raw_formats_match() {
    use futures_util::StreamExt;
    use std::sync::{Arc, Condvar, Mutex};
    struct Release(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for Release {
        fn drop(&mut self) {
            let (lock, cv) = &*self.0;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
    }
    let held = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Release(held.clone());
    let (first_tx, first_rx) = tokio::sync::oneshot::channel();
    let signal = Arc::new(Mutex::new(Some(first_tx)));
    let gate = onnx_genai_engine::test_support::NativeStreamTestGate::new(move |_, _| {
        if let Some(signal) = signal.lock().unwrap().take() {
            let _ = signal.send(());
            let (lock, cv) = &*held;
            let guard = lock.lock().unwrap();
            let (guard, timeout) = cv
                .wait_timeout_while(guard, std::time::Duration::from_secs(15), |released| {
                    !*released
                })
                .unwrap();
            assert!(
                !timeout.timed_out() || *guard,
                "test failed to release the first committed PCM batch"
            );
        }
    });
    let (_root, router, state) = incremental_pcm_router(false, false, Some(gate));
    let handle = state.registry.lookup_loaded("pcm").unwrap().unwrap();
    let prompt_ids = handle.tokenizer.encode("hello").unwrap();
    assert!(
        prompt_ids.len() > 1,
        "buffered/stream PCM parity must exercise a multi-token prefill followed by the one-token carried sequence; got {} prompt tokens",
        prompt_ids.len()
    );
    let response = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        sampled_json(router.clone(), "/tts", incremental_request(true, "pcm")),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        response.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .contains("audio/")
    );
    first_rx.await.unwrap();
    let mut body = response.into_body().into_data_stream();
    let first = tokio::time::timeout(std::time::Duration::from_secs(5), body.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let expected = incremental_pcm_fixture::expected_f32(1, 2);
    let expected_f32: Vec<_> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(&first[..], &expected_f32[..24]);
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(30), body.next())
            .await
            .is_err(),
        "no second quantum while actual worker is held"
    );
    drop(release);
    let mut actual = first.to_vec();
    while let Some(bytes) = body.next().await {
        actual.extend_from_slice(&bytes.unwrap());
    }
    assert_eq!(actual, expected_f32);
    for (path, format, expected_bytes) in [
        ("/tts", "pcm", expected_f32.clone()),
        ("/tts", "pcm16", scalar_pcm16(&expected)),
        ("/v1/audio/speech", "pcm", scalar_pcm16(&expected)),
    ] {
        for stream in [false, true] {
            let response =
                sampled_json(router.clone(), path, incremental_request(stream, format)).await;
            let status = response.status();
            let body = to_bytes(response.into_body(), 4096).await.unwrap_or_else(|error| {
                panic!("speech response body failed: path={path} format={format} stream={stream}: {error:#}")
            });
            assert_eq!(
                status,
                StatusCode::OK,
                "speech response failed: path={path} format={format} stream={stream} body={}",
                String::from_utf8_lossy(&body)
            );
            assert_eq!(
                body.as_ref(),
                expected_bytes.as_slice(),
                "speech PCM parity: path={path} format={format} stream={stream}"
            );
        }
    }
    let refused = sampled_json(router.clone(), "/tts", incremental_request(true, "wav")).await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    let retry = sampled_json(router.clone(), "/tts", incremental_request(true, "pcm")).await;
    assert_eq!(retry.status(), StatusCode::OK);
    assert_eq!(
        to_bytes(retry.into_body(), 4096).await.unwrap().as_ref(),
        expected_f32.as_slice()
    );
    let (guided_root, _unused_router, _unused_state) = incremental_pcm_router(false, false, None);
    let processor_path = guided_root.path().join("speech_processor.json");
    let mut processor: Value =
        serde_json::from_slice(&std::fs::read(&processor_path).unwrap()).unwrap();
    processor["guidance_rows"] =
        json!({"unconditional_token_id":0,"replace_from":0,"preserve_trailing":0});
    std::fs::write(processor_path, processor.to_string()).unwrap();
    let metrics = Arc::new(onnx_genai_engine::execution_metrics::ExecutionMetrics::default());
    let guided = app(AppState::load_with_config(
        guided_root.path(),
        Some("pcm".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            execution_metrics: metrics.clone(),
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());
    let before = metrics.snapshot();
    let refused = sampled_json(guided, "/tts", incremental_request(true, "pcm")).await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    let error = json_body(refused).await;
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("exactly one guidance row, got 2"),
        "{error}"
    );
    let after = metrics.snapshot();
    assert_eq!(
        after.ordinary_forwards, before.ordinary_forwards,
        "multi-row guidance refuses before queue/physical forward"
    );
    let retry = sampled_json(router, "/tts", incremental_request(true, "pcm")).await;
    assert_eq!(retry.status(), StatusCode::OK);
    assert_eq!(
        to_bytes(retry.into_body(), 4096).await.unwrap().as_ref(),
        expected_f32.as_slice()
    );
}

#[tokio::test]
async fn speech_native_committed_pcm_late_nonfinite_is_body_error_and_retry_releases_owner() {
    use futures_util::StreamExt;
    let (_root, router, _state) = incremental_pcm_router(true, false, None);
    let response = sampled_json(router.clone(), "/tts", incremental_request(true, "pcm")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    let first = body.next().await.unwrap().unwrap();
    let expected: Vec<_> = incremental_pcm_fixture::expected_f32(1, 1)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(first.as_ref(), expected.as_slice());
    assert!(
        body.next().await.unwrap().is_err(),
        "late invalid waveform must fail raw body, not emit JSON or silently truncate"
    );
    drop(body);
    let mut healthy = incremental_request(true, "pcm");
    healthy["max_output_units"] = json!(1);
    let response = sampled_json(router, "/tts", healthy).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        to_bytes(response.into_body(), 4096).await.unwrap().as_ref(),
        expected.as_slice()
    );
}

#[tokio::test]
async fn speech_native_committed_pcm_tcp_disconnect_cancels_queued_and_inflight_then_retries() {
    use std::sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    struct Release(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for Release {
        fn drop(&mut self) {
            let (lock, cv) = &*self.0;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
    }
    let commits = Arc::new(AtomicUsize::new(0));
    let observed = commits.clone();
    let held = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Release(held.clone());
    let gate = onnx_genai_engine::test_support::NativeStreamTestGate::new(move |_, _| {
        if observed.fetch_add(1, Ordering::SeqCst) == 0 {
            let (lock, cv) = &*held;
            let (guard, timeout) = cv
                .wait_timeout_while(
                    lock.lock().unwrap(),
                    std::time::Duration::from_secs(15),
                    |released| !*released,
                )
                .unwrap();
            assert!(
                !timeout.timed_out() || *guard,
                "test must release held actual PCM worker"
            );
        }
    });
    let (_root, router, _state) = incremental_pcm_router(false, false, Some(gate));
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt};
    struct DropObserved<F> {
        inner: Option<std::pin::Pin<Box<F>>>,
        cancelled: Option<tokio::sync::oneshot::Sender<()>>,
    }
    impl<F> Drop for DropObserved<F> {
        fn drop(&mut self) {
            drop(self.inner.take());
            if let Some(signal) = self.cancelled.take() {
                let _ = signal.send(());
            }
        }
    }
    impl<F: std::future::Future> std::future::Future for DropObserved<F> {
        type Output = F::Output;
        fn poll(
            self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Self::Output> {
            let this = self.get_mut();
            match this.inner.as_mut().unwrap().as_mut().poll(cx) {
                std::task::Poll::Ready(value) => {
                    drop(this.inner.take());
                    drop(this.cancelled.take());
                    std::task::Poll::Ready(value)
                }
                std::task::Poll::Pending => std::task::Poll::Pending,
            }
        }
    }
    impl<S: futures_util::Stream> futures_util::Stream for DropObserved<S> {
        type Item = S::Item;
        fn poll_next(
            self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            let this = self.get_mut();
            match this.inner.as_mut().unwrap().as_mut().poll_next(cx) {
                std::task::Poll::Ready(None) => {
                    drop(this.inner.take());
                    drop(this.cancelled.take());
                    std::task::Poll::Ready(None)
                }
                item => item,
            }
        }
    }
    let (body_dropped, observed_body_drop) = tokio::sync::oneshot::channel();
    let body_dropped = Arc::new(Mutex::new(Some(body_dropped)));
    let (cancelled, observed_cancel) = tokio::sync::oneshot::channel();
    let cancelled = Arc::new(Mutex::new(Some(cancelled)));
    let served = router.clone().layer(axum::middleware::from_fn(
        move |request: Request<Body>, next: axum::middleware::Next| {
            let queued = request.headers().contains_key("x-pcm-queued-drop");
            let active = request.headers().contains_key("x-pcm-active-drop");
            let future = DropObserved {
                inner: Some(Box::pin(next.run(request))),
                cancelled: if queued {
                    cancelled.lock().unwrap().take()
                } else {
                    None
                },
            };
            let body_signal = if active {
                body_dropped.lock().unwrap().take()
            } else {
                None
            };
            async move {
                let response = future.await;
                if let Some(signal) = body_signal {
                    let (parts, body) = response.into_parts();
                    axum::response::Response::from_parts(
                        parts,
                        Body::from_stream(DropObserved {
                            inner: Some(Box::pin(body.into_data_stream())),
                            cancelled: Some(signal),
                        }),
                    )
                } else {
                    response
                }
            }
        },
    ));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    struct Server(tokio::task::JoinHandle<()>);
    impl Drop for Server {
        fn drop(&mut self) {
            self.0.abort();
        }
    }
    let _server = Server(tokio::spawn(async move {
        axum::serve(listener, served).await.unwrap();
    }));
    async fn tcp_request(address: std::net::SocketAddr, queued: bool) -> tokio::net::TcpStream {
        let mut socket = tokio::net::TcpStream::connect(address).await.unwrap();
        let body = incremental_request(true, "pcm").to_string();
        let probe = if queued {
            "x-pcm-queued-drop: 1\r\n"
        } else {
            "x-pcm-active-drop: 1\r\n"
        };
        let request = format!(
            "POST /tts HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{probe}\r\n{body}",
            body.len()
        );
        socket.write_all(request.as_bytes()).await.unwrap();
        socket
    }
    let mut active = tokio::io::BufReader::new(tcp_request(address, false).await);
    let mut header = String::new();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let mut line = String::new();
            assert!(active.read_line(&mut line).await.unwrap() > 0);
            header.push_str(&line);
            if line == "\r\n" {
                break;
            }
        }
    })
    .await
    .unwrap();
    assert!(header.starts_with("HTTP/1.1 200"), "{header}");
    assert!(
        header
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked"),
        "{header}"
    );
    let mut chunk_size = String::new();
    active.read_line(&mut chunk_size).await.unwrap();
    let chunk_size = usize::from_str_radix(chunk_size.trim(), 16).unwrap();
    assert_eq!(chunk_size, 24);
    let mut first = vec![0; chunk_size + 2];
    active.read_exact(&mut first).await.unwrap();
    let expected_first: Vec<_> = incremental_pcm_fixture::expected_f32(1, 1)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(&first[..chunk_size], expected_first.as_slice());
    assert_eq!(&first[chunk_size..], b"\r\n");
    async fn active_turns(router: &axum::Router) -> u64 {
        let response = router
            .clone()
            .oneshot(Request::get("/v1/status").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let status: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                .unwrap();
        let workers = status["workers"].as_array().unwrap();
        assert_eq!(workers.len(), 1, "one actual Native owner: {status}");
        workers[0]["active_turns"].as_u64().unwrap()
    }
    let queued = tcp_request(address, true).await;
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while active_turns(&router).await != 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    drop(queued); // Actual TCP full close destroys Hyper's pending handler.
    tokio::time::timeout(Duration::from_secs(5), observed_cancel)
        .await
        .unwrap()
        .unwrap();
    let mut active = active.into_inner();
    active.shutdown().await.unwrap();
    drop(active);
    // The observer destroys the actual body stream before signalling; it does
    // not call driver cancellation or fabricate a Native commit.
    tokio::time::timeout(Duration::from_secs(5), observed_body_drop)
        .await
        .unwrap()
        .unwrap();
    drop(release);
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while active_turns(&router).await != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        commits.load(Ordering::SeqCst),
        1,
        "neither cancelled owner may start another physical quantum"
    );
    let response = sampled_json(router.clone(), "/tts", incremental_request(true, "pcm")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let expected: Vec<_> = incremental_pcm_fixture::expected_f32(1, 2)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        to_bytes(response.into_body(), 4096).await.unwrap().as_ref(),
        expected.as_slice()
    );
    assert_eq!(
        commits.load(Ordering::SeqCst),
        3,
        "healthy retry performs two new actual PCM quanta"
    );
}

#[tokio::test]
async fn speech_native_committed_pcm_empty_first_waits_for_audio_or_typed_preheader_failure() {
    use std::sync::{Arc, Condvar, Mutex};
    struct Release(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for Release {
        fn drop(&mut self) {
            let (lock, cv) = &*self.0;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
    }
    for nonfinite_second in [false, true] {
        let held = Arc::new((Mutex::new(false), Condvar::new()));
        let release = Release(held.clone());
        let (signal, observed) = tokio::sync::oneshot::channel();
        let signal = Arc::new(Mutex::new(Some(signal)));
        let gate = onnx_genai_engine::test_support::NativeStreamTestGate::new(move |_, _| {
            if let Some(signal) = signal.lock().unwrap().take() {
                let _ = signal.send(());
                let (lock, cv) = &*held;
                let (guard, timeout) = cv
                    .wait_timeout_while(
                        lock.lock().unwrap(),
                        std::time::Duration::from_secs(15),
                        |released| !*released,
                    )
                    .unwrap();
                assert!(
                    !timeout.timed_out() || *guard,
                    "test must release empty first quantum"
                );
            }
        });
        let (_root, router, _state) = incremental_pcm_router(nonfinite_second, true, Some(gate));
        let request_router = router.clone();
        let mut request = tokio::spawn(async move {
            sampled_json(request_router, "/tts", incremental_request(true, "pcm")).await
        });
        observed.await.unwrap();
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(30), &mut request)
                .await
                .is_err(),
            "an actual empty committed append must not publish HTTP200 headers"
        );
        drop(release);
        let response = tokio::time::timeout(std::time::Duration::from_secs(5), request)
            .await
            .unwrap()
            .unwrap();
        if nonfinite_second {
            assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
            let error = json_body(response).await;
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("finite"),
                "{error}"
            );
        } else {
            assert_eq!(response.status(), StatusCode::OK);
            let expected = incremental_pcm_fixture::expected_f32(1, 2);
            let expected: Vec<_> = expected[6..].iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(
                to_bytes(response.into_body(), 4096).await.unwrap().as_ref(),
                expected.as_slice()
            );
        }
        // A single empty append followed by successful completion is valid
        // empty PCM, not a missing-frame error or a premature success marker.
        let mut empty = incremental_request(true, "pcm");
        empty["max_output_units"] = json!(1);
        let response = sampled_json(router, "/tts", empty).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            to_bytes(response.into_body(), 4096)
                .await
                .unwrap()
                .is_empty()
        );
    }
}

#[tokio::test]
async fn speech_native_committed_pcm_shutdown_drains_admitted_and_refuses_queued_without_forward() {
    use std::sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    struct Release(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for Release {
        fn drop(&mut self) {
            let (lock, cv) = &*self.0;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
    }
    let held = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Release(held.clone());
    let commits = Arc::new(AtomicUsize::new(0));
    let observed = commits.clone();
    let gate = onnx_genai_engine::test_support::NativeStreamTestGate::new(move |_, _| {
        if observed.fetch_add(1, Ordering::SeqCst) == 0 {
            let (lock, cv) = &*held;
            let (guard, timed) = cv
                .wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(15), |released| {
                    !*released
                })
                .unwrap();
            assert!(
                !timed.timed_out() || *guard,
                "must release admitted PCM turn"
            );
        }
    });
    let (_root, router, state) = incremental_pcm_router(false, false, Some(gate));
    let handle = state.registry.lookup_loaded("pcm").unwrap().unwrap();
    let admitted = sampled_json(router.clone(), "/tts", incremental_request(true, "pcm")).await;
    assert_eq!(admitted.status(), StatusCode::OK);
    let queued_router = router.clone();
    let queued = tokio::spawn(async move {
        sampled_json(queued_router, "/tts", incremental_request(true, "pcm")).await
    });
    tokio::time::timeout(Duration::from_secs(5), async {
        while handle.engine.worker_statuses()[0].worker.active_turns != 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let stopping = handle.engine.clone();
    let join = tokio::task::spawn_blocking(move || stopping.shutdown());
    tokio::time::timeout(Duration::from_secs(5), async {
        while handle.engine.worker_statuses()[0].worker.health
            != crate::worker::WorkerHealth::Stopping
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(
        !join.is_finished(),
        "worker cannot join while its admitted PCM turn is held"
    );
    assert!(
        handle.engine.workers.reserve_stateless_turn().is_err(),
        "shutdown must withdraw new admission"
    );
    drop(release);
    let expected: Vec<_> = incremental_pcm_fixture::expected_f32(1, 2)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        to_bytes(admitted.into_body(), 4096).await.unwrap().as_ref(),
        expected.as_slice(),
        "already-admitted PCM drains despite shutdown"
    );
    let refused = tokio::time::timeout(Duration::from_secs(5), queued)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        json_body(refused).await["error"]["message"]
            .as_str()
            .unwrap()
            .contains("stopping")
    );
    tokio::time::timeout(Duration::from_secs(5), join)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        commits.load(Ordering::SeqCst),
        2,
        "queued PCM never forwards; active PCM drains both quanta"
    );
    assert_eq!(handle.engine.worker_statuses()[0].worker.active_turns, 0);
}

#[tokio::test]
async fn speech_native_buffered_graph_owned_guidance_keeps_both_rows_and_retries_after_stream_refusal()
 {
    let root = tempfile::tempdir().unwrap();
    let original = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/speech_wav");
    copy_tree(&original, root.path());
    std::fs::write(
        root.path().join("speech_processor.json"),
        json!({
            "max_input_tokens":8,"max_output_units":2,"state_advance_units":0,
            "segments":[{"field":"input"}],
            "guidance_rows":{"unconditional_token_id":7,"replace_from":0,"preserve_trailing":0}
        })
        .to_string(),
    )
    .unwrap();
    // Real Native graph consumes every conditional and unconditional token.
    // The result is one request's stereo waveform, not two response samples.
    let graph = r#"ir_version:11
opset_import { domain:"" version:18 }
graph {
 name:"authored_guidance_rows_to_waveform"
 initializer { name:"axes" data_type:7 dims:2 int64_data:0 int64_data:1 }
 initializer { name:"coefficients" data_type:1 dims:1 dims:2 dims:4 float_data:0.03125 float_data:-0.015625 float_data:0.0078125 float_data:-0.00390625 float_data:-0.0078125 float_data:0.00390625 float_data:0.015625 float_data:-0.03125 }
 node { input:"prompt_tokens" output:"tokens_f32" op_type:"Cast" attribute { name:"to" type:INT i:1 } }
 node { input:"tokens_f32" input:"axes" output:"both_rows_sum" op_type:"ReduceSum" attribute { name:"keepdims" type:INT i:0 } }
 node { input:"both_rows_sum" input:"coefficients" output:"audio" op_type:"Mul" }
 input { name:"prompt_tokens" type { tensor_type { elem_type:7 shape { dim { dim_param:"guidance" } dim { dim_param:"sequence" } } } } }
 output { name:"audio" type { tensor_type { elem_type:1 shape { dim { dim_value:1 } dim { dim_value:2 } dim { dim_value:4 } } } } }
}
"#;
    std::fs::write(root.path().join("vocoder/model.onnx.textproto"), graph).unwrap();
    let metadata_path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata_path).unwrap()).unwrap();
    metadata["schema_version"] = serde_yaml::to_value("v1.7").unwrap();
    metadata["pipeline"]["workflow"]["publication_mode"] =
        serde_yaml::to_value("commit_only").unwrap();
    metadata["pipeline"]["workflow"]["inputs"]["request.prompt_tokens"]["contract"]["batch_layout"] =
        serde_yaml::to_value(json!({"kind":"request_expanded","axis":0,"factor":2})).unwrap();
    let audio = &mut metadata["pipeline"]["workflow"]["outputs"]["audio"];
    audio["family"] = serde_yaml::to_value(json!({"kind":"materialized"})).unwrap();
    audio["contract"]["shape"] = serde_yaml::to_value([1, 2, 4]).unwrap();
    audio["media"]["source_sample_rate_hz"] = serde_yaml::to_value(24000).unwrap();
    std::fs::write(metadata_path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
    let state = AppState::load_with_config(
        root.path(),
        Some("guided".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let handle = state.registry.lookup_loaded("guided").unwrap().unwrap();
    let ids = handle.tokenizer.encode("hello").unwrap();
    assert!(!ids.is_empty());
    let conditional_sum = ids.iter().map(|&v| v as f32).sum::<f32>();
    let both_rows_sum = conditional_sum + 7.0 * ids.len() as f32;
    let pcm = |sum: f32| {
        let left = [1.0_f32 / 32.0, -1.0 / 64.0, 1.0 / 128.0, -1.0 / 256.0];
        let right = [-1.0_f32 / 128.0, 1.0 / 256.0, 1.0 / 64.0, -1.0 / 32.0];
        (0..4)
            .flat_map(|i| {
                [left[i], right[i]]
                    .into_iter()
                    .flat_map(move |coefficient| {
                        (((coefficient * sum).clamp(-1., 1.) * 32767.).round() as i16).to_le_bytes()
                    })
            })
            .collect::<Vec<_>>()
    };
    // Independent RIFF data walk, never the production encoder as expected.
    fn wav_pcm(wav: &[u8]) -> &[u8] {
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let mut p = 12;
        while p + 8 <= wav.len() {
            let n = u32::from_le_bytes(wav[p + 4..p + 8].try_into().unwrap()) as usize;
            assert!(p + 8 + n <= wav.len());
            if &wav[p..p + 4] == b"data" {
                return &wav[p + 8..p + 8 + n];
            }
            p += 8 + n + (n & 1);
        }
        panic!("expected actual PCM data chunk");
    }
    let expected = pcm(both_rows_sum);
    let dropped_row = pcm(conditional_sum);
    assert_ne!(
        expected, dropped_row,
        "fixture must distinguish dropping the actual second guidance row"
    );
    let router = app(state);
    let request =
        json!({"model":"guided","input":"hello","max_output_units":2,"response_format":"wav"});
    let response = sampled_json(router.clone(), "/tts", request.clone()).await;
    assert_eq!(response.status(), StatusCode::OK);
    let wav = to_bytes(response.into_body(), 4096).await.unwrap();
    assert_eq!(wav_pcm(&wav), expected.as_slice());
    assert_ne!(wav_pcm(&wav), dropped_row.as_slice());
    let mut stream = request.clone();
    stream["stream"] = json!(true);
    stream["response_format"] = json!("pcm");
    let refused = sampled_json(router.clone(), "/tts", stream).await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    assert!(
        json_body(refused).await["error"]["message"]
            .as_str()
            .unwrap()
            .contains("buffered-only")
    );
    let retry = sampled_json(router, "/tts", request).await;
    assert_eq!(retry.status(), StatusCode::OK);
    assert_eq!(
        wav_pcm(&to_bytes(retry.into_body(), 4096).await.unwrap()),
        expected.as_slice()
    );
}

#[tokio::test]
async fn speech_native_interpreted_owner_refuses_pcm_stream_before_queue_while_busy_and_retries_buffered()
 {
    use std::sync::{Arc, Condvar, Mutex};
    struct Release(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for Release {
        fn drop(&mut self) {
            let (lock, cv) = &*self.0;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
    }
    let root = tempfile::tempdir().unwrap();
    let original = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/speech_sampled");
    copy_tree(&original, root.path());
    let metadata_path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&metadata_path).unwrap()).unwrap();
    let audio = &mut metadata["pipeline"]["workflow"]["outputs"]["audio"];
    audio["contract"]["shape"] = json!([1, 1, "Any"]);
    audio["media"]["container"] = json!("raw");
    audio["media"]["encoding"] = json!("pcm_f32_le");
    audio["media"]["delivery"] = json!("streaming");
    for step in metadata["pipeline"]["workflow"]["steps"]
        .as_array_mut()
        .unwrap()
    {
        if step["kind"] == "emit" && step["output"] == "audio" {
            step["mode"] = json!("append");
            step["axis"] = json!(2);
        }
    }
    std::fs::write(metadata_path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
    let held = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Release(held.clone());
    let (actual_provider, observed_provider) = tokio::sync::oneshot::channel();
    let actual_provider = Arc::new(Mutex::new(Some(actual_provider)));
    let gate = onnx_genai_engine::test_support::WorkflowSelectionTestGate::new(move |_, _| {
        if let Some(signal) = actual_provider.lock().unwrap().take() {
            let _ = signal.send(());
            let (lock, cv) = &*held;
            let (guard, timed) = cv
                .wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(15), |released| {
                    !*released
                })
                .unwrap();
            assert!(
                !timed.timed_out() || *guard,
                "test must release real interpreted Native provider"
            );
        }
    });
    let state = AppState::load_with_config(
        root.path(),
        Some("interpreted".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            }
            .with_workflow_selection_test_gate(Some(gate)),
            ..Default::default()
        },
    )
    .unwrap();
    let handle = state
        .registry
        .lookup_loaded("interpreted")
        .unwrap()
        .unwrap();
    assert!(
        !handle.engine.has_native_decode_session,
        "real Native component workflow has no physical decoder owner"
    );
    let router = app(state);
    let occupying_router = router.clone();
    let occupying = tokio::spawn(async move {
        sampled_json(
            occupying_router,
            "/completion",
            json!({"model":"interpreted","prompt":"seen","n_predict":1,"temperature":0}),
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), observed_provider)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(handle.engine.worker_statuses()[0].worker.active_turns, 1);
    let refused=tokio::time::timeout(Duration::from_secs(2),sampled_json(router.clone(),"/tts",json!({
        "model":"interpreted","input":"seen","stream":true,"response_format":"pcm","temperature":0
    }))).await.expect("missing physical owner must refuse without waiting behind the occupied real Native worker");
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    let error = json_body(refused).await;
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no actual Native decoder owner"),
        "{error}"
    );
    assert_eq!(
        handle.engine.worker_statuses()[0].worker.active_turns,
        1,
        "rejected PCM request must not reserve a queued turn"
    );
    drop(release);
    let occupied = tokio::time::timeout(Duration::from_secs(5), occupying)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(occupied.status(), StatusCode::OK);
    let _ = json_body(occupied).await;
    let retry = sampled_json(
        router,
        "/tts",
        json!({"model":"interpreted","input":"seen","response_format":"pcm","temperature":0}),
    )
    .await;
    assert_eq!(retry.status(), StatusCode::OK);
    assert_eq!(
        to_bytes(retry.into_body(), 4096).await.unwrap().as_ref(),
        0.0_f32.to_le_bytes().as_slice(),
        "buffered same-owner Native codec remains healthy"
    );
}
