//! Native ngram strategies selected by actual flags, props and existing HTTP wire.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use clap::Parser;
use onnx_genai_server::{AppState, ServerConfig, app};
use serde_json::{Value, json};
use std::{path::Path, time::Duration};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tower::ServiceExt;
mod decoder {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_ngram_decoder.rs"
    ));
}
#[derive(Parser)]
struct Flags {
    #[command(flatten)]
    engine: onnx_genai_server::runtime_args::EngineArgs,
}
fn strategy_arguments(strategy: &str) -> Vec<String> {
    let mut arguments = [
        "test",
        "--backend",
        "native",
        "--device",
        "cpu",
        "--spec-type",
        strategy,
    ]
    .into_iter()
    .map(str::to_owned)
    .collect::<Vec<_>>();
    if strategy == "ngram-mod" {
        arguments.extend([
            "--spec-ngram-mod-n-match".into(),
            "1".into(),
            "--spec-ngram-mod-n-min".into(),
            "0".into(),
            "--spec-ngram-mod-n-max".into(),
            "2".into(),
        ]);
    } else if strategy != "none" {
        assert!(["ngram-simple", "ngram-map-k", "ngram-map-k4v"].contains(&strategy));
        arguments.extend([
            format!("--spec-{strategy}-size-n"),
            "1".into(),
            format!("--spec-{strategy}-size-m"),
            "2".into(),
            format!("--spec-{strategy}-min-hits"),
            if strategy == "ngram-simple" { "7" } else { "1" }.into(),
        ]);
    }
    arguments
}
fn router(root: &Path, strategy: &str) -> axum::Router {
    let arguments = strategy_arguments(strategy);
    router_with_arguments(root, arguments.iter().map(String::as_str).collect())
}
fn router_with_arguments(root: &Path, arguments: Vec<&str>) -> axum::Router {
    let flags = Flags::try_parse_from(arguments).unwrap();
    router_with_config(root, flags.engine.to_config().unwrap())
}
fn router_with_config(root: &Path, engine_config: onnx_genai_engine::EngineConfig) -> axum::Router {
    app(AppState::load_with_config(
        root,
        Some("ngram".into()),
        ServerConfig {
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            engine_config,
            ..Default::default()
        },
    )
    .unwrap())
}
fn frames(wire: &str, stream: bool, native: bool) -> Vec<Value> {
    if stream {
        assert_eq!(
            wire.matches("data: [DONE]").count(),
            usize::from(!native),
            "{wire}"
        );
        wire.lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|line| *line != "[DONE]")
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    } else {
        vec![serde_json::from_str(wire).unwrap()]
    }
}
#[tokio::test]
async fn actual_ngram_flags_select_native_speculative_buffered_and_sse_without_wire_extension() {
    let root = tempfile::tempdir().unwrap();
    decoder::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
    )
    .unwrap();
    for stream in [false, true] {
        for strategy in [
            "none",
            "ngram-simple",
            "ngram-map-k",
            "ngram-map-k4v",
            "ngram-mod",
        ] {
            let router = router(root.path(), strategy);
            let response = router
                .clone()
                .oneshot(
                    Request::get("/props?model=ngram")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let properties: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                    .unwrap();
            assert_eq!(
                properties["default_generation_settings"]["params"]["speculative.types"],
                strategy
            );
            assert_eq!(
                properties["nxrt_capabilities"]["speculation"]["type"],
                strategy
            );
            if strategy.starts_with("ngram-map-") {
                let details = &properties["nxrt_capabilities"]["speculation"];
                assert_eq!(details["size_n"], 1);
                assert_eq!(details["size_m"], 2);
                assert_eq!(details["min_hits"], 1);
                assert_eq!(details["effective_u16_min_hits"], 1);
                assert_eq!(details["uses_min_hits"], strategy == "ngram-map-k4v");
            }
            if strategy == "ngram-mod" {
                assert_modulo_properties(&properties);
            }
            for native in [false, true] {
                let body = if native {
                    json!({"prompt":[22,22,22,22,22,22],"n_predict":6,"temperature":0,"stream":stream,"return_tokens":true,"timings_per_token":true})
                } else {
                    json!({"model":"ngram","messages":[{"role":"user","content":"tok22 tok22 tok22 tok22 tok22 tok22"}],"max_tokens":6,"temperature":0,"stream":stream,"timings_per_token":true})
                };
                let response = router
                    .clone()
                    .oneshot(
                        Request::post(if native {
                            "/completion"
                        } else {
                            "/v1/chat/completions"
                        })
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let wire = String::from_utf8(
                    to_bytes(response.into_body(), 1024 * 1024)
                        .await
                        .unwrap()
                        .to_vec(),
                )
                .unwrap();
                assert_eq!(status, StatusCode::OK, "{wire}");
                let values = frames(&wire, stream, native);
                if native {
                    let final_frame = values.iter().find(|value| value["stop"] == true).unwrap();
                    assert_eq!(
                        final_frame["generation_settings"]["speculative.types"],
                        strategy
                    );
                }
                let text = values
                    .iter()
                    .filter_map(|value| {
                        if native {
                            value["content"].as_str()
                        } else {
                            value["choices"][0][if stream { "delta" } else { "message" }]["content"]
                                .as_str()
                        }
                    })
                    .collect::<String>();
                assert_eq!(text, "tok22 tok22 tok22 tok22 tok22 tok22", "{wire}");
                let drafted = values
                    .iter()
                    .filter_map(|value| value["timings"]["draft_n_accepted"].as_u64())
                    .max();
                if strategy != "none" {
                    assert!(
                        drafted.is_some_and(|count| count > 1),
                        "actual native verify/accept must run, not buffered callback emulation: {wire}"
                    );
                } else {
                    assert!(
                        drafted.is_none(),
                        "ordinary streams must not claim speculative work: {wire}"
                    );
                }
            }
        }
    }
    // Real non-neutral processing must stay on the ordinary path even at
    // temperature zero. A blanket argmax shortcut would emit tok22 instead.
    for stream in [false, true] {
        for strategy in [
            "none",
            "ngram-simple",
            "ngram-map-k",
            "ngram-map-k4v",
            "ngram-mod",
        ] {
            let response=router(root.path(),strategy).oneshot(Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE,"application/json")
                .body(Body::from(json!({"model":"ngram","messages":[{"role":"user","content":"tok22 tok22 tok22 tok22 tok22 tok22"}],"max_tokens":3,"temperature":0,"stream":stream,"timings_per_token":true,"logit_bias":{"23":100.0}}).to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let wire = String::from_utf8(
                to_bytes(response.into_body(), 1024 * 1024)
                    .await
                    .unwrap()
                    .to_vec(),
            )
            .unwrap();
            let values = frames(&wire, stream, false);
            let text = values
                .iter()
                .filter_map(|value| {
                    value["choices"][0][if stream { "delta" } else { "message" }]["content"]
                        .as_str()
                })
                .collect::<String>();
            assert_eq!(
                text, "tok23 tok23 tok23",
                "the actual bias stage must run for every selected token: {wire}"
            );
            assert!(
                values
                    .iter()
                    .all(|value| value["timings"]["draft_n"].is_null()
                        && value["timings"]["draft_n_accepted"].is_null()),
                "incompatible bias must not use raw speculative rows: {wire}"
            );
        }
    }
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_ngram_map_parallel_owners_preserve_distinct_token_histories_and_props() {
    let root = tempfile::tempdir().unwrap();
    let cycle = decoder::build_cycle(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        ["tok22", "tok23", "tok24"],
    )
    .unwrap();
    for strategy in ["ngram-map-k", "ngram-map-k4v", "ngram-mod"] {
        let config = Flags::try_parse_from(strategy_arguments(strategy))
            .unwrap()
            .engine
            .to_config()
            .unwrap();
        let router = app(AppState::load_with_config(
            root.path(),
            Some("ngram".into()),
            ServerConfig {
                parallel: onnx_genai_server::ParallelWorkerCount::new(2).unwrap(),
                engine_config: config,
                ..Default::default()
            },
        )
        .unwrap());
        let response = router
            .clone()
            .oneshot(
                Request::get("/props?model=ngram")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let props: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                .unwrap();
        assert_eq!(props["total_slots"], 2);
        assert_eq!(
            props["default_generation_settings"]["params"]["speculative.types"],
            strategy
        );
        if strategy == "ngram-mod" {
            assert_modulo_properties(&props);
        }
        let make_request = |slot: usize| {
            let prompt = cycle
                .iter()
                .copied()
                .cycle()
                .skip(slot)
                .take(6)
                .collect::<Vec<_>>();
            Request::post("/completion").header(header::CONTENT_TYPE,"application/json")
                .body(Body::from(json!({"prompt":prompt,"n_predict":4,"temperature":0,"return_tokens":true,"id_slot":slot}).to_string())).unwrap()
        };
        let (first, second) = tokio::join!(
            router.clone().oneshot(make_request(0)),
            router.clone().oneshot(make_request(1))
        );
        for (slot, response) in [first.unwrap(), second.unwrap()].into_iter().enumerate() {
            assert_eq!(response.status(), StatusCode::OK);
            let value: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                    .unwrap();
            let expected = cycle
                .iter()
                .copied()
                .cycle()
                .skip(slot)
                .take(4)
                .collect::<Vec<_>>();
            assert_eq!(value["tokens"], json!(expected), "{strategy}: {value}");
            assert_eq!(value["id_slot"], slot);
            assert_eq!(value["tokens_predicted"], 4);
            assert!(value["timings"]["draft_n"].as_u64().unwrap() > 0, "{value}");
            assert!(
                value["timings"]["draft_n_accepted"].as_u64().unwrap() > 0,
                "{value}"
            );
        }
    }
}

async fn connect(
    address: std::net::SocketAddr,
    path: &str,
    body: Option<Value>,
) -> BufReader<tokio::net::TcpStream> {
    let mut socket = tokio::net::TcpStream::connect(address).await.unwrap();
    let request = match body {
        Some(body) => {
            let body = body.to_string();
            format!(
                "POST {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
        }
        None => format!("GET {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\r\n"),
    };
    socket.write_all(request.as_bytes()).await.unwrap();
    BufReader::new(socket)
}
async fn slot(address: std::net::SocketAddr) -> Value {
    let mut socket = connect(address, "/slots", None).await;
    let mut wire = String::new();
    tokio::time::timeout(Duration::from_secs(10), socket.read_to_string(&mut wire))
        .await
        .unwrap()
        .unwrap();
    assert!(wire.starts_with("HTTP/1.1 200"), "{wire}");
    let body = wire.split_once("\r\n\r\n").unwrap().1;
    let begin = body.find('[').unwrap();
    let end = body.rfind(']').unwrap();
    serde_json::from_str::<Value>(&body[begin..=end]).unwrap()[0].clone()
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_ngram_tcp_sse_publishes_before_completion_and_disconnect_preserves_usable_cache() {
    assert_tcp_stream_disconnect("ngram-simple").await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_ngram_map_tcp_disconnect_preserves_real_committed_prefix_and_retry() {
    for strategy in ["ngram-map-k", "ngram-map-k4v", "ngram-mod"] {
        assert_tcp_stream_disconnect(strategy).await;
    }
}
async fn assert_tcp_stream_disconnect(strategy: &str) {
    let root = tempfile::tempdir().unwrap();
    let pieces = ["tok22", "tok23", "tok24", "tok25"];
    let cycle = decoder::build_cycle(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        pieces,
    )
    .unwrap();
    assert_eq!(cycle, [22, 23, 24, 25]);
    let prompt = pieces.repeat(3).join(" ");
    // Three periods keep a nonzero earlier key inside the pinned map search
    // window; the two-period case may correctly publish an ordinary first token.
    let prompt_len = cycle.len() * 3;
    let output_budget = 8;
    decoder::extend_context(root.path(), prompt_len + output_budget).unwrap();
    struct GateState {
        published: Option<(
            usize,
            onnx_genai_engine::test_support::NativeStreamTestCancellation,
        )>,
        release: bool,
        expired: bool,
    }
    let gate = std::sync::Arc::new((
        std::sync::Mutex::new(GateState {
            published: None,
            release: false,
            expired: false,
        }),
        std::sync::Condvar::new(),
    ));
    let callback = gate.clone();
    let mut arguments = strategy_arguments(strategy);
    let width_argument = if strategy == "ngram-mod" {
        "--spec-ngram-mod-n-max".to_owned()
    } else {
        format!("--spec-{strategy}-size-m")
    };
    let width = arguments
        .iter()
        .position(|value| value == &width_argument)
        .unwrap()
        + 1;
    arguments[width] = "3".to_owned();
    let mut config = Flags::try_parse_from(arguments)
        .unwrap()
        .engine
        .to_config()
        .unwrap();
    config.set_native_stream_test_gate(Some(
        onnx_genai_engine::test_support::NativeStreamTestGate::new(move |count, cancellation| {
            if count == 0 {
                return;
            }
            let (lock, wake) = &*callback;
            let mut state = lock.lock().unwrap();
            if state.published.is_some() {
                return;
            }
            state.published = Some((count, cancellation));
            wake.notify_all();
            let (mut state, timeout) = wake
                .wait_timeout_while(state, Duration::from_secs(10), |state| !state.release)
                .unwrap();
            state.expired = timeout.timed_out() && !state.release;
        }),
    ));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = app(AppState::load_with_config(
        root.path(),
        Some("ngram".into()),
        ServerConfig {
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            max_queue_depth: 1,
            engine_config: config,
            ..Default::default()
        },
    )
    .unwrap());
    let server = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    let mut source = connect(address, "/v1/chat/completions", Some(json!({"model":"ngram","messages":[{"role":"user","content":prompt}],"max_tokens":output_budget,"temperature":0,"stream":true,"timings_per_token":true}))).await;
    let waiting = gate.clone();
    let (batch_size, cancellation) = tokio::task::spawn_blocking(move || {
        let (lock, wake) = &*waiting;
        let state = lock.lock().unwrap();
        let (state, timeout) = wake
            .wait_timeout_while(state, Duration::from_secs(10), |state| {
                state.published.is_none()
            })
            .unwrap();
        assert!(
            !timeout.timed_out(),
            "the real Native batch was never admitted to the server queue"
        );
        state.published.clone().unwrap()
    })
    .await
    .unwrap();
    assert_eq!(
        batch_size, 4,
        "{strategy}: the synchronizing gate must observe a genuine multi-token committed batch"
    );
    let first = tokio::time::timeout(Duration::from_secs(10), async {
        let mut line = String::new();
        loop {
            line.clear();
            assert_ne!(
                source.read_line(&mut line).await.unwrap(),
                0,
                "stream closed before an actual token"
            );
            if let Some(data) = line.trim().strip_prefix("data: ") {
                assert_ne!(
                    data, "[DONE]",
                    "a fully buffered response cannot prove early streaming"
                );
                let value: Value = serde_json::from_str(data).unwrap();
                if value["choices"][0]["delta"]["content"]
                    .as_str()
                    .is_some_and(|text| !text.is_empty())
                {
                    break value;
                }
            }
        }
    })
    .await
    .unwrap();
    assert!(
        first["choices"][0]["delta"]["content"]
            .as_str()
            .unwrap()
            .contains("tok22")
    );
    assert!(
        slot(address).await["is_processing"].as_bool().unwrap(),
        "the first actual token must arrive before response execution finishes"
    );
    assert!(
        !gate.0.lock().unwrap().expired,
        "is_processing must be observed while the producer is held at the actual post-publish gate"
    );
    // The first real producer owns the sole generation permit. Another actual
    // request must fail promptly without consuming or cancelling its prefix.
    let mut refused = connect(
        address,
        "/completion",
        Some(json!({"prompt":cycle.repeat(2),"n_predict":4,"temperature":0})),
    )
    .await;
    let mut refusal = String::new();
    tokio::time::timeout(Duration::from_secs(5), refused.read_to_string(&mut refusal))
        .await
        .unwrap()
        .unwrap();
    assert!(refusal.starts_with("HTTP/1.1 429"), "{strategy}: {refusal}");
    assert!(
        refusal
            .lines()
            .any(|line| line.split_once(':').is_some_and(|(name, value)| name
                .eq_ignore_ascii_case("retry-after")
                && value.trim() == "1")),
        "{refusal}"
    );
    assert!(refusal.contains("\"error\""), "{refusal}");
    assert!(!gate.0.lock().unwrap().release);
    source.get_ref().set_zero_linger().unwrap();
    drop(source);
    // Observe transport-driven cancellation while the Native producer remains
    // gated; this probe cannot manufacture a cancel request.
    tokio::time::timeout(Duration::from_secs(10), async {
        while !cancellation.observe().unwrap() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    {
        let mut state = gate.0.lock().unwrap();
        assert!(!state.expired);
        state.release = true;
        gate.1.notify_all();
    }
    let snapshot = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let value = slot(address).await;
            if value["is_processing"] == false {
                break value;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let retained = snapshot["n_past"].as_u64().unwrap();
    assert_eq!(
        retained,
        (prompt_len + batch_size - 1) as u64,
        "only the complete first batch, including its pending bonus token, may become durable; no later quantum ran: {snapshot}"
    );
    let mut retry = connect(address, "/completion", Some(json!({"prompt":vec![cycle[0]; cycle.len() * 2],"n_predict":1,"temperature":0,"return_tokens":true}))).await;
    let mut wire = String::new();
    tokio::time::timeout(Duration::from_secs(10), retry.read_to_string(&mut wire))
        .await
        .unwrap()
        .unwrap();
    assert!(
        wire.starts_with("HTTP/1.1 200"),
        "cache must remain dispatchable: {wire}"
    );
    assert!(wire.contains("tok22"), "{wire}");
    let mut resumed = connect(
        address,
        "/completion",
        Some(json!({"prompt":cycle.repeat(2),"n_predict":4,"temperature":0,"return_tokens":true})),
    )
    .await;
    let mut retry_wire = String::new();
    tokio::time::timeout(
        Duration::from_secs(10),
        resumed.read_to_string(&mut retry_wire),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(
        retry_wire.starts_with("HTTP/1.1 200"),
        "{strategy}: {retry_wire}"
    );
    let body = retry_wire.split_once("\r\n\r\n").unwrap().1;
    let value: Value =
        serde_json::from_str(&body[body.find('{').unwrap()..=body.rfind('}').unwrap()]).unwrap();
    assert_eq!(value["tokens"], json!([22, 23, 24, 25]));
    assert!(
        value["timings"]["draft_n_accepted"].as_u64().unwrap() > 0,
        "healthy retry must execute the configured verifier: {value}"
    );
    server.abort();
    let _ = server.await;
}

#[tokio::test]
async fn metadata_mtp_http_inherits_for_buffered_and_streaming_while_explicit_none_disables_real_verification()
 {
    let root = tempfile::tempdir().unwrap();
    decoder::copy_tree(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full"),
        root.path(),
    )
    .unwrap();
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    metadata["speculative"]["distribution_preserving"] = serde_yaml::Value::Bool(true);
    std::fs::write(path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
    let mut expected_text = None;
    for explicit_none in [true, false] {
        for stream in [false, true] {
            let mut arguments = vec!["test", "--backend", "native", "--device", "cpu"];
            if explicit_none {
                arguments.extend(["--spec-type", "none"]);
            }
            let router = router_with_arguments(root.path(), arguments);
            let body = json!({"prompt":[0,1],"n_predict":3,"temperature":0,"ignore_eos":true,"stream":stream,"return_tokens":true,"timings_per_token":true});
            let response = router
                .oneshot(
                    Request::post("/completion")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let wire = String::from_utf8(
                to_bytes(response.into_body(), 1024 * 1024)
                    .await
                    .unwrap()
                    .to_vec(),
            )
            .unwrap();
            assert_eq!(status, StatusCode::OK, "{wire}");
            let values = frames(&wire, stream, true);
            let final_value = values.iter().find(|value| value["stop"] == true).unwrap();
            assert_eq!(final_value["tokens_predicted"], 3, "{wire}");
            let draft = values
                .iter()
                .filter_map(|value| value["timings"]["draft_n"].as_u64())
                .max();
            assert_eq!(
                final_value["generation_settings"]["speculative.types"],
                if explicit_none { "none" } else { "draft-mtp" },
                "resolved JSON must distinguish explicit disable from inherited metadata: {wire}"
            );
            if !explicit_none {
                assert!(
                    draft.is_some_and(|count| count > 0),
                    "inherited metadata must execute the automatically loaded MTP head in buffered and streaming routes: {wire}"
                );
            } else {
                assert!(
                    draft.is_none(),
                    "explicit --spec-type none must disable actual MTP verification in buffered and streaming routes: {wire}"
                );
            }
            let text = values
                .iter()
                .filter_map(|value| value["content"].as_str())
                .collect::<String>();
            if let Some(expected) = &expected_text {
                assert_eq!(&text, expected, "{wire}");
            } else {
                expected_text = Some(text);
            }
            if stream {
                let tokens = values
                    .iter()
                    .filter_map(|value| value["tokens"].as_array())
                    .filter(|tokens| !tokens.is_empty())
                    .collect::<Vec<_>>();
                assert_eq!(
                    tokens.len(),
                    3,
                    "ordinary M=1 streams must retain every token event: {wire}"
                );
                assert!(tokens.iter().all(|tokens| tokens.len() == 1), "{wire}");
            }
        }
    }
}

fn assert_modulo_properties(properties: &Value) {
    let details = &properties["nxrt_capabilities"]["speculation"];
    assert_eq!(details["type"], "ngram-mod");
    assert_eq!(details["n_match"], 1);
    assert_eq!(details["n_min"], 0);
    assert_eq!(details["n_max"], 2);
    assert_eq!(details["table_entries"], 4_194_304);
    assert_eq!(details["table_payload_bytes"], 16_777_216);
    assert_eq!(details["cache_scope"], "native-logical-session");
    assert_eq!(
        details["verification_requirements"],
        json!({"greedy":true,"per_position_logits":true,
            "logit_transforms":false,"constraints":false,"logprobs":false})
    );
}
