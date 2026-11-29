//! Native ngram-simple selected by real server flags, with unextended HTTP wire.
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
fn router(root: &Path, enabled: bool) -> axum::Router {
    let mut arguments = vec!["test", "--backend", "native", "--device", "cpu"];
    if enabled {
        arguments.extend([
            "--spec-type",
            "ngram-simple",
            "--spec-ngram-simple-size-n",
            "1",
            "--spec-ngram-simple-size-m",
            "2",
            "--spec-ngram-simple-min-hits",
            "7",
        ]);
    }
    router_with_arguments(root, arguments)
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
        for enabled in [false, true] {
            let router = router(root.path(), enabled);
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
                if enabled {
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
        for enabled in [false, true] {
            let response=router(root.path(),enabled).oneshot(Request::post("/v1/chat/completions")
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
    let root = tempfile::tempdir().unwrap();
    decoder::build_cycle(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
    )
    .unwrap();
    struct GateState {
        published: Option<(usize, onnx_genai_engine::NativeStreamTestCancellation)>,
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
    let mut config = Flags::try_parse_from([
        "test",
        "--backend",
        "native",
        "--device",
        "cpu",
        "--spec-type",
        "ngram-simple",
        "--spec-ngram-simple-size-n",
        "1",
        "--spec-ngram-simple-size-m",
        "2",
    ])
    .unwrap()
    .engine
    .to_config()
    .unwrap();
    config.native_stream_test_gate = Some(onnx_genai_engine::NativeStreamTestGate::new(
        move |count, cancellation| {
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
        },
    ));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = router_with_config(root.path(), config);
    let server = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    let mut source = connect(address, "/v1/chat/completions", Some(json!({"model":"ngram","messages":[{"role":"user","content":"tok22 tok23 tok24 tok22 tok23 tok24"}],"max_tokens":8,"temperature":0,"stream":true,"timings_per_token":true}))).await;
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
        "the synchronizing gate must observe a genuine multi-token committed batch"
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
        (6 + batch_size - 1) as u64,
        "only the complete first batch, including its pending bonus token, may become durable; no later quantum ran: {snapshot}"
    );
    let mut retry = connect(address, "/completion", Some(json!({"prompt":[22,22,22,22,22,22],"n_predict":1,"temperature":0,"return_tokens":true}))).await;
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
    server.abort();
    let _ = server.await;
}

#[tokio::test]
async fn default_metadata_mtp_http_stream_stays_plain_and_explicit_none_disables_real_verification()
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
            if !explicit_none && !stream {
                assert!(
                    draft.is_some_and(|count| count > 0),
                    "positive control must actually execute the automatically loaded MTP head: {wire}"
                );
            } else {
                assert!(
                    draft.is_none(),
                    "explicit none/default ordinary streaming must not run MTP verification: {wire}"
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
