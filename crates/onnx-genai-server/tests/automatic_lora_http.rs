//! Real socket acceptance of discovered ordinary Native adapter targets.
#![cfg(feature = "native-backend")]
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};
mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_automatic_lora_decoder.rs"
    ));
}
mod packed_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_packed_lora_decoder.rs"
    ));
}
mod source_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_automatic_lora_sources.rs"
    ));
}
// Axum's connection task drops its close notification before destroying the
// connection future. A graceful-listener join can therefore precede Router
// destruction on another runtime thread. Track service and request-future
// owners, and destroy each inner value before releasing its notification owner.
struct HttpOwnerDrain(Option<tokio::sync::oneshot::Sender<()>>);
impl Drop for HttpOwnerDrain {
    fn drop(&mut self) {
        if let Some(done) = self.0.take() {
            let _ = done.send(());
        }
    }
}
#[derive(Clone)]
struct DrainedRouter {
    inner: Option<axum::Router>,
    owner: std::sync::Arc<HttpOwnerDrain>,
}
impl Drop for DrainedRouter {
    fn drop(&mut self) {
        drop(self.inner.take());
    }
}
struct DrainedFuture<F> {
    inner: Option<std::pin::Pin<Box<F>>>,
    _owner: std::sync::Arc<HttpOwnerDrain>,
}
impl<F> Drop for DrainedFuture<F> {
    fn drop(&mut self) {
        drop(self.inner.take());
    }
}
impl<F: std::future::Future> std::future::Future for DrainedFuture<F> {
    type Output = F::Output;
    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        self.get_mut().inner.as_mut().unwrap().as_mut().poll(cx)
    }
}
impl tower::Service<axum::http::Request<axum::body::Body>> for DrainedRouter {
    type Response = axum::response::Response;
    type Error = std::convert::Infallible;
    type Future = DrainedFuture<
        <axum::Router as tower::Service<axum::http::Request<axum::body::Body>>>::Future,
    >;
    fn poll_ready(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        <axum::Router as tower::Service<axum::http::Request<axum::body::Body>>>::poll_ready(
            self.inner.as_mut().unwrap(),
            cx,
        )
    }
    fn call(&mut self, request: axum::http::Request<axum::body::Body>) -> Self::Future {
        DrainedFuture {
            inner: Some(Box::pin(self.inner.as_mut().unwrap().call(request))),
            _owner: std::sync::Arc::clone(&self.owner),
        }
    }
}
struct Running {
    address: std::net::SocketAddr,
    client: reqwest::Client,
    server: tokio::task::JoinHandle<()>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    owners_drained: tokio::sync::oneshot::Receiver<()>,
}
impl Drop for Running {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        self.server.abort();
    }
}
impl Running {
    async fn start(root: &Path, parallel: usize) -> Self {
        let state = AppState::load_with_config(
            root,
            Some("automatic-lora".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::new(parallel).unwrap(),
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        Self::serve(state).await
    }
    async fn serve(state: AppState) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (shutdown, stopped) = tokio::sync::oneshot::channel();
        let (owners_done, owners_drained) = tokio::sync::oneshot::channel();
        let service = DrainedRouter {
            inner: Some(app(state)),
            owner: std::sync::Arc::new(HttpOwnerDrain(Some(owners_done))),
        };
        let server = tokio::spawn(async move {
            let make_service =
                axum::ServiceExt::<axum::http::Request<axum::body::Body>>::into_make_service(
                    service,
                );
            axum::serve(listener, make_service)
                .with_graceful_shutdown(async {
                    let _ = stopped.await;
                })
                .await
                .unwrap();
        });
        Self {
            address,
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(15))
                .build()
                .unwrap(),
            server,
            shutdown: Some(shutdown),
            owners_drained,
        }
    }
    async fn stop(mut self) {
        // Close the client's idle keep-alive connections before waiting for
        // server teardown; their services also own the slot storage capability.
        drop(std::mem::replace(&mut self.client, reqwest::Client::new()));
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        tokio::time::timeout(Duration::from_secs(15), &mut self.server)
            .await
            .expect("HTTP listener must complete graceful shutdown before draining its owners")
            .expect("HTTP server task failed while releasing slot storage");
        tokio::time::timeout(Duration::from_secs(15), &mut self.owners_drained)
            .await
            .expect(
                "actual Router and request-future owners must drain before restarting slot storage",
            )
            .expect("HTTP owner-drain sender disappeared without confirming destruction");
    }
    async fn call(&self, method: reqwest::Method, path: &str, body: Value) -> (u16, Value) {
        let response = self
            .client
            .request(method, format!("http://{}{path}", self.address))
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap();
        let status = response.status().as_u16();
        let bytes = response.bytes().await.unwrap();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or_else(|error| {
                panic!("HTTP {status} {error}: {}", String::from_utf8_lossy(&bytes))
            }),
        )
    }
}
fn request(slot: usize, selection: Option<Value>) -> Value {
    let mut value = json!({"model":"automatic-lora","prompt":[2,4],"n_predict":2,"temperature":0.0,"ignore_eos":true,"return_tokens":true,"cache_prompt":true,"id_slot":slot});
    if let Some(selection) = selection {
        value["lora"] = selection;
    }
    value
}
fn source() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm")
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_automatic_lora_http_real_source_selection_defaults_empty_and_two_owners() {
    let root = tempfile::tempdir().unwrap();
    let tokens = fixture::build(root.path(), &source()).unwrap();
    let server = Running::start(root.path(), 2).await;
    let (status, catalog) = server
        .call(reqwest::Method::GET, "/lora-adapters", Value::Null)
        .await;
    assert_eq!(status, 200, "{catalog}");
    assert_eq!(catalog.as_array().unwrap().len(), 2);
    assert!(
        catalog[0]["path"]
            .as_str()
            .unwrap()
            .ends_with("adapters/red/adapter_model.safetensors")
    );
    assert!(
        catalog[1]["path"]
            .as_str()
            .unwrap()
            .ends_with("adapters/blue/adapter_model.safetensors")
    );
    let (status, value) = server
        .call(
            reqwest::Method::POST,
            "/lora-adapters",
            json!([{"id":0,"scale":1.0},{"id":1,"scale":0.0}]),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    // Fixed IDs route the same source facts onto distinct real Native owners.
    for slot in [0, 1] {
        let (status, value) = server
            .call(reqwest::Method::POST, "/completion", request(slot, None))
            .await;
        assert_eq!(status, 200, "{value}");
        assert_eq!(value["id_slot"], slot);
        assert_eq!(
            value["tokens"],
            json!([tokens.positive, tokens.positive]),
            "{value}"
        );
    }
    let (status, value) = server
        .call(
            reqwest::Method::POST,
            "/lora-adapters",
            json!([{"id":0,"scale":-1.0}]),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    for slot in [1, 0] {
        let (status, value) = server
            .call(reqwest::Method::POST, "/completion", request(slot, None))
            .await;
        assert_eq!(status, 200, "{value}");
        assert_eq!(
            value["tokens"],
            json!([tokens.negative, tokens.negative]),
            "{value}"
        );
    }
    let (status, empty) = server
        .call(
            reqwest::Method::POST,
            "/completion",
            request(0, Some(json!([]))),
        )
        .await;
    assert_eq!(status, 200, "{empty}");
    let fresh = Running::start(root.path(), 1).await;
    let (status, oracle) = fresh
        .call(
            reqwest::Method::POST,
            "/completion",
            request(0, Some(json!([]))),
        )
        .await;
    assert_eq!(status, 200, "{oracle}");
    assert_eq!(
        empty["tokens"], oracle["tokens"],
        "disabled adapters must restore fresh base semantics"
    );
    let (status, value) = server
        .call(
            reqwest::Method::POST,
            "/completion",
            request(0, Some(json!([{"id":0,"scale":0.5}]))),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    assert_eq!(value["tokens"], json!([tokens.positive, tokens.positive]));
    let (status, error) = server
        .call(
            reqwest::Method::POST,
            "/completion",
            request(1, Some(json!([{"id":99,"scale":1}]))),
        )
        .await;
    assert_eq!(status, 400, "{error}");
    let (status, retry) = server
        .call(reqwest::Method::POST, "/completion", request(1, None))
        .await;
    assert_eq!(status, 200, "{retry}");
    assert_eq!(retry["tokens"], json!([tokens.negative, tokens.negative]));
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_automatic_lora_http_committed_stream_has_one_terminal_and_selected_ids() {
    let root = tempfile::tempdir().unwrap();
    let tokens = fixture::build(root.path(), &source()).unwrap();
    let server = Running::start(root.path(), 1).await;
    let mut body = request(0, Some(json!([{"id":0,"scale":-0.5}])));
    body["stream"] = json!(true);
    let response = server
        .client
        .post(format!("http://{}/completion", server.address))
        .header("content-type", "application/json")
        .body(body.to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let wire = response.text().await.unwrap();
    let values = wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        values.iter().filter(|value| value["stop"] == true).count(),
        1,
        "{wire}"
    );
    assert!(
        values.iter().all(|value| value["error"].is_null()),
        "{wire}"
    );
    let ids = values
        .iter()
        .filter(|value| value["stop"] != true)
        .flat_map(|value| value["tokens"].as_array().unwrap())
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(
        ids,
        json!([tokens.negative, tokens.negative])
            .as_array()
            .unwrap()
            .clone(),
        "{wire}"
    );
    let terminal = values.iter().find(|value| value["stop"] == true).unwrap();
    assert_eq!(terminal["tokens_predicted"], 2, "{wire}");
}

#[test]
fn native_automatic_lora_rejects_explicit_ort_before_base_output() {
    let root = tempfile::tempdir().unwrap();
    fixture::build(root.path(), &source()).unwrap();
    let error = onnx_genai_engine::Engine::from_dir(
        root.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            ..Default::default()
        },
    )
    .err()
    .expect("ORT must not emit base output for an unresolved Native LoRA service");
    assert!(
        format!("{error:#}").contains("required semantic extension"),
        "{error:#}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_automatic_lora_uses_a_later_declared_supported_dtype_source_on_both_owners() {
    for (dtype, wire, bf16) in [("float16", "F16", false), ("bfloat16", "BF16", true)] {
        let root = tempfile::tempdir().unwrap();
        let tokens = fixture::build(root.path(), &source()).unwrap();
        let path = root.path().join("adapters/red/adapter_model.safetensors");
        let bytes = std::fs::read(&path).unwrap();
        let header_len =
            usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).unwrap();
        let mut header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
        let mut payload = Vec::new();
        for info in header.as_object_mut().unwrap().values_mut() {
            assert_eq!(info["dtype"], "F32");
            let start = usize::try_from(info["data_offsets"][0].as_u64().unwrap()).unwrap();
            let end = usize::try_from(info["data_offsets"][1].as_u64().unwrap()).unwrap();
            let begin = payload.len();
            for value in bytes[8 + header_len + start..8 + header_len + end].chunks_exact(4) {
                let value = f32::from_le_bytes(value.try_into().unwrap());
                let bits = if bf16 {
                    half::bf16::from_f32(value).to_bits()
                } else {
                    half::f16::from_f32(value).to_bits()
                };
                payload.extend_from_slice(&bits.to_le_bytes());
            }
            info["dtype"] = json!(wire);
            info["data_offsets"] = json!([begin, payload.len()]);
        }
        let mut encoded = serde_json::to_vec(&header).unwrap();
        while !encoded.len().is_multiple_of(8) {
            encoded.push(b' ');
        }
        let mut saved = (encoded.len() as u64).to_le_bytes().to_vec();
        saved.extend_from_slice(&encoded);
        saved.extend_from_slice(&payload);
        std::fs::write(path, saved).unwrap();
        // This explicitly declared representation has no half-precision JSON capability.
        // A malformed file makes accidental selection/inspection observable.
        std::fs::write(
            root.path().join("adapters/red/unsupported.json"),
            b"not JSON",
        )
        .unwrap();
        let metadata = root.path().join("inference_metadata.yaml");
        let mut doc: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&metadata).unwrap()).unwrap();
        doc["adapters"]["artifacts"]["red"]["dtype"] = serde_yaml::to_value(dtype).unwrap();
        doc["adapters"]["artifacts"]["red"]["weights"]
        .as_sequence_mut()
        .unwrap()
        .insert(0, serde_yaml::to_value(json!({"location":"adapters/red/unsupported.json","loader_capability":"onnx-genai.adapters.json@1","format":"json","scale_encoding":"alpha_over_rank"})).unwrap());
        std::fs::write(metadata, serde_yaml::to_string(&doc).unwrap()).unwrap();
        let server = Running::start(root.path(), 2).await;
        let (status, catalog) = server
            .call(reqwest::Method::GET, "/lora-adapters", Value::Null)
            .await;
        assert_eq!(status, 200, "{catalog}");
        assert!(
            catalog[0]["path"]
                .as_str()
                .unwrap()
                .ends_with("adapters/red/adapter_model.safetensors"),
            "{catalog}"
        );
        for slot in [0, 1] {
            let (status, result) = server
                .call(
                    reqwest::Method::POST,
                    "/completion",
                    request(slot, Some(json!([{"id":0,"scale":1.0}]))),
                )
                .await;
            assert_eq!(status, 200, "{result}");
            assert_eq!(
                result["tokens"],
                json!([tokens.positive, tokens.positive]),
                "{result}"
            );
        }
    }
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_automatic_lora_audio_frames_compose_on_two_owners_and_match_fresh_oracles() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    let root = tempfile::tempdir().unwrap();
    fixture::build(root.path(), &source).unwrap();
    let server = Running::start(root.path(), 2).await;
    fn request(slot: u64, signal: bool, scale: f64) -> Value {
        let samples = (0..512)
            .map(|i| {
                if signal {
                    0.5 * (i as f32 * 0.23).sin()
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let wav = onnx_genai_preprocess::audio::encode_wav_f32(&samples, 16000, 1).unwrap();
        json!({"model":"automatic-lora","id_slot":slot,"cache_prompt":true,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(wav)}}]}],"lora":[{"id":0,"scale":scale}],"max_tokens":1,"temperature":0.0})
    }
    fn text(value: &Value) -> String {
        let message = &value["choices"][0]["message"];
        format!(
            "{}{}",
            message["reasoning_content"].as_str().unwrap_or(""),
            message["content"].as_str().unwrap_or("")
        )
        .trim()
        .to_owned()
    }
    // The maintained source fixture declares silence=>world, signal=>hello and
    // an observable tok21 on stale opposite-waveform KV. A small nonzero LoRA
    // must preserve that causal audio result while installing private ports.
    for (slot, signal, scale, expected) in [
        (0, false, 0.1, "world"),
        (1, true, 0.1, "hello"),
        (0, true, 0.1, "hello"),
        (1, false, 0.1, "world"),
        (0, false, 1.0, "hello"),
        (1, true, -1.0, "world"),
        (0, true, 0.1, "hello"),
        (1, false, 0.1, "world"),
    ] {
        let body = request(slot, signal, scale);
        let (status, actual) = server
            .call(reqwest::Method::POST, "/v1/chat/completions", body.clone())
            .await;
        assert_eq!(status, 200, "{actual}");
        assert_eq!(text(&actual), expected, "{actual}");
        assert_eq!(actual["usage"]["completion_tokens"], 1);
        let fresh = Running::start(root.path(), 1).await;
        let mut fresh_body = body;
        fresh_body["id_slot"] = json!(0);
        let (status, oracle) = fresh
            .call(reqwest::Method::POST, "/v1/chat/completions", fresh_body)
            .await;
        assert_eq!(status, 200, "{oracle}");
        assert_eq!(
            text(&actual),
            text(&oracle),
            "cached actual={actual}, fresh={oracle}"
        );
    }
    let mut invalid = request(0, true, 0.1);
    invalid["lora"] = json!([{"id":999,"scale":1.0}]);
    let (status, error) = server
        .call(reqwest::Method::POST, "/v1/chat/completions", invalid)
        .await;
    assert_eq!(status, 400, "{error}");
    let (status, retry) = server
        .call(
            reqwest::Method::POST,
            "/v1/chat/completions",
            request(0, false, 0.1),
        )
        .await;
    assert_eq!(status, 200, "{retry}");
    assert_eq!(text(&retry), "world", "{retry}");
}

mod cancel_wire {
    use super::*;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    pub(super) async fn connect(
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
    pub(super) async fn read_all(mut socket: BufReader<tokio::net::TcpStream>) -> String {
        let mut wire = String::new();
        tokio::time::timeout(Duration::from_secs(15), socket.read_to_string(&mut wire))
            .await
            .unwrap()
            .unwrap();
        wire
    }
    pub(super) async fn first_frame(socket: &mut BufReader<tokio::net::TcpStream>) -> Value {
        tokio::time::timeout(Duration::from_secs(10), async {
            let mut line = String::new();
            loop {
                line.clear();
                assert_ne!(
                    socket.read_line(&mut line).await.unwrap(),
                    0,
                    "stream ended before a real token"
                );
                if let Some(data) = line.trim().strip_prefix("data: ") {
                    let value: Value = serde_json::from_str(data).unwrap();
                    if value["tokens"]
                        .as_array()
                        .is_some_and(|tokens| !tokens.is_empty())
                    {
                        return value;
                    }
                }
            }
        })
        .await
        .unwrap()
    }
    pub(super) async fn slots(address: std::net::SocketAddr) -> Value {
        let wire = read_all(connect(address, "/slots", None).await).await;
        assert!(wire.starts_with("HTTP/1.1 200"), "{wire}");
        let body = wire.split_once("\r\n\r\n").unwrap().1;
        serde_json::from_str(&body[body.find('[').unwrap()..=body.rfind(']').unwrap()]).unwrap()
    }
}

#[derive(Default)]
struct AdapterCancellationGate {
    entered: std::collections::BTreeMap<
        usize,
        onnx_genai_engine::test_support::NativeStreamTestCancellation,
    >,
    released: [bool; 2],
    expired: bool,
}
struct ReleaseAdapterGate(
    std::sync::Arc<(
        std::sync::Mutex<AdapterCancellationGate>,
        std::sync::Condvar,
    )>,
);
impl Drop for ReleaseAdapterGate {
    fn drop(&mut self) {
        let mut gate = self.0.0.lock().unwrap_or_else(|error| error.into_inner());
        gate.released = [true; 2];
        self.0.1.notify_all();
    }
}
async fn gated_owner_server(root: &Path) -> (Running, ReleaseAdapterGate) {
    use std::sync::{Arc, Condvar, Mutex};
    let gate = Arc::new((
        Mutex::new(AdapterCancellationGate::default()),
        Condvar::new(),
    ));
    let release = ReleaseAdapterGate(Arc::clone(&gate));
    let callback = Arc::clone(&gate);
    let mut engine = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    engine.set_native_stream_test_gate(Some(
        onnx_genai_engine::test_support::NativeStreamTestGate::new(move |count, cancellation| {
            assert!(
                count > 0,
                "gate must follow an actual committed Native token"
            );
            let thread = std::thread::current();
            let owner: usize = thread
                .name()
                .unwrap()
                .rsplit('-')
                .next()
                .unwrap()
                .parse()
                .unwrap();
            assert!(owner < 2);
            let mut state = callback.0.lock().unwrap();
            if state.entered.contains_key(&owner) {
                return;
            }
            state.entered.insert(owner, cancellation);
            callback.1.notify_all();
            let (mut state, timeout) = callback
                .1
                .wait_timeout_while(state, Duration::from_secs(15), |state| {
                    !state.released[owner]
                })
                .unwrap();
            state.expired |= timeout.timed_out() && !state.released[owner];
        }),
    ));
    let state = AppState::load_with_config(
        root,
        Some("automatic-lora".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            engine_config: engine,
            ..Default::default()
        },
    )
    .unwrap();
    let server = Running::serve(state).await;
    (server, release)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_automatic_lora_cancel_releases_one_owner_keeps_inflight_defaults_and_retries() {
    use std::sync::Arc;
    let root = tempfile::tempdir().unwrap();
    let tokens = fixture::build(root.path(), &source()).unwrap();
    let (server, release_on_unwind) = gated_owner_server(root.path()).await;
    let gate = Arc::clone(&release_on_unwind.0);
    let address = server.address;
    let (status, value) = server
        .call(
            reqwest::Method::POST,
            "/lora-adapters",
            json!([{"id":0,"scale":1.0}]),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    let stream_request = |slot| {
        let mut body = request(slot, None);
        body["stream"] = json!(true);
        body["n_predict"] = json!(8);
        body
    };
    let mut zero = cancel_wire::connect(address, "/completion", Some(stream_request(0))).await;
    let mut one = cancel_wire::connect(address, "/completion", Some(stream_request(1))).await;
    let waiting = Arc::clone(&gate);
    let cancellation = tokio::task::spawn_blocking(move || {
        let state = waiting.0.lock().unwrap();
        let (state, timeout) = waiting
            .1
            .wait_timeout_while(state, Duration::from_secs(10), |state| {
                state.entered.len() != 2
            })
            .unwrap();
        assert!(
            !timeout.timed_out(),
            "both real Native owners must enter the committed-token gate"
        );
        state.entered[&0].clone()
    })
    .await
    .unwrap();
    for (slot, socket) in [(0, &mut zero), (1, &mut one)] {
        let frame = cancel_wire::first_frame(socket).await;
        assert_eq!(frame["id_slot"], slot, "{frame}");
        assert_eq!(frame["tokens"], json!([tokens.positive]), "{frame}");
    }
    // A live request retains its admitted factors; this affects later requests.
    let (status, value) = server
        .call(
            reqwest::Method::POST,
            "/lora-adapters",
            json!([{"id":0,"scale":-1.0}]),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    drop(zero);
    tokio::time::timeout(Duration::from_secs(10), async {
        while !cancellation.observe().unwrap() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    {
        let mut state = gate.0.lock().unwrap();
        state.released[0] = true;
        gate.1.notify_all();
    }
    assert_eq!(
        cancel_wire::slots(address).await[1]["is_processing"],
        true,
        "cancelling one owner must not release the other"
    );
    let (status, retry) = server
        .call(reqwest::Method::POST, "/completion", request(0, None))
        .await;
    assert_eq!(status, 200, "{retry}");
    assert_eq!(
        retry["tokens"],
        json!([tokens.negative, tokens.negative]),
        "{retry}"
    );
    assert_eq!(retry["tokens_predicted"], 2, "{retry}");
    {
        let mut state = gate.0.lock().unwrap();
        state.released[1] = true;
        gate.1.notify_all();
    }
    let wire = cancel_wire::read_all(one).await;
    let frames: Vec<Value> = wire
        .lines()
        .filter_map(|line| line.trim().strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect();
    assert_eq!(
        frames.iter().filter(|value| value["stop"] == true).count(),
        1,
        "{wire}"
    );
    let remaining: Vec<Value> = frames
        .iter()
        .filter(|value| value["stop"] != true)
        .flat_map(|value| value["tokens"].as_array().unwrap().iter().cloned())
        .collect();
    assert_eq!(
        remaining,
        vec![json!(tokens.positive); 7],
        "in-flight factors changed after a default update: {wire}"
    );
    let fresh = Running::start(root.path(), 1).await;
    let (status, oracle) = fresh
        .call(
            reqwest::Method::POST,
            "/completion",
            request(0, Some(json!([{"id":0,"scale":-1.0}]))),
        )
        .await;
    assert_eq!(status, 200, "{oracle}");
    assert_eq!(retry["tokens"], oracle["tokens"]);
    for slot in [0, 1] {
        let (status, empty) = server
            .call(
                reqwest::Method::POST,
                "/completion",
                request(slot, Some(json!([]))),
            )
            .await;
        assert_eq!(status, 200, "{empty}");
        let (status, oracle) = fresh
            .call(
                reqwest::Method::POST,
                "/completion",
                request(0, Some(json!([]))),
            )
            .await;
        assert_eq!(status, 200, "{oracle}");
        assert_eq!(empty["tokens"], oracle["tokens"]);
    }
    assert!(
        !gate.0.lock().unwrap().expired,
        "gate timeout is not cancellation evidence"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_automatic_lora_gguf_only_saved_factors_execute_on_both_owners_and_restart() {
    for packed_a in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let tokens = if packed_a {
            source_fixture::build_with_block_aligned_factor_input(root.path(), &source()).unwrap()
        } else {
            fixture::build(root.path(), &source()).unwrap()
        };
        source_fixture::convert_to_gguf(root.path(), packed_a).unwrap();
        for _restart in 0..2 {
            let server = Running::start(root.path(), 2).await;
            let (status, catalog) = server
                .call(reqwest::Method::GET, "/lora-adapters", Value::Null)
                .await;
            assert_eq!(status, 200, "{catalog}");
            assert_eq!(catalog.as_array().unwrap().len(), 2);
            for (index, alias) in [(0, "red"), (1, "blue")] {
                assert!(
                    catalog[index]["path"]
                        .as_str()
                        .unwrap()
                        .ends_with(&format!("adapters/{alias}/adapter.gguf")),
                    "{catalog}"
                );
            }
            for (id, scale, expected) in [
                (0, 1.0, tokens.positive),
                (0, -1.0, tokens.negative),
                (1, 1.0, tokens.negative),
                (1, -1.0, tokens.positive),
            ] {
                for slot in [0, 1] {
                    let (status, value) = server
                        .call(
                            reqwest::Method::POST,
                            "/completion",
                            request(slot, Some(json!([{"id":id,"scale":scale}]))),
                        )
                        .await;
                    assert_eq!(status, 200, "{value}");
                    assert_eq!(value["id_slot"], slot);
                    assert_eq!(value["tokens"], json!([expected, expected]), "{value}");
                }
            }
            // Compare inactive output to an independently loaded inactive owner.
            let fresh = Running::start(root.path(), 1).await;
            let (status, oracle) = fresh
                .call(
                    reqwest::Method::POST,
                    "/completion",
                    request(0, Some(json!([]))),
                )
                .await;
            assert_eq!(status, 200, "{oracle}");
            for slot in [0, 1] {
                let (status, value) = server
                    .call(
                        reqwest::Method::POST,
                        "/completion",
                        request(slot, Some(json!([]))),
                    )
                    .await;
                assert_eq!(status, 200, "{value}");
                assert_eq!(value["tokens"], oracle["tokens"]);
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_automatic_lora_slot_file_restores_conditioning_across_source_owner_reload() {
    async fn start(root: &Path, storage: &Path) -> Running {
        let state = AppState::load_with_config(
            root,
            Some("automatic-lora".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::new(2).unwrap(),
                slot_save_path: Some(storage.into()),
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        Running::serve(state).await
    }
    let root = tempfile::tempdir().unwrap();
    let storage = tempfile::tempdir().unwrap();
    let tokens = fixture::build(root.path(), &source()).unwrap();
    let positive = json!([{"id":0,"scale":1.0}]);
    let negative = json!([{"id":0,"scale":-1.0}]);
    let server = start(root.path(), storage.path()).await;
    let (status, first) = server
        .call(
            reqwest::Method::POST,
            "/completion",
            request(0, Some(positive.clone())),
        )
        .await;
    assert_eq!(status, 200, "{first}");
    assert_eq!(first["tokens"], json!([tokens.positive, tokens.positive]));
    let (status, saved) = server
        .call(
            reqwest::Method::POST,
            "/slots/0?action=save",
            json!({"filename":"lora.bin"}),
        )
        .await;
    assert_eq!(status, 200, "{saved}");
    assert!(saved["n_saved"].as_u64().unwrap() > 0, "{saved}");
    let bytes = std::fs::read(storage.path().join("lora.bin")).unwrap();
    assert_eq!(&bytes[..8], b"NXRTNC01");
    let length = usize::try_from(u64::from_le_bytes(bytes[40..48].try_into().unwrap())).unwrap();
    let manifest: Value = serde_json::from_slice(&bytes[56..56 + length]).unwrap();
    assert_eq!(
        manifest["tokens"],
        json!([2, 4, tokens.positive, tokens.positive])
    );
    assert_eq!(manifest["proposer"]["kind"], "none", "{manifest}");
    assert_eq!(
        manifest["target"]["conditioning_identity"]
            .as_array()
            .unwrap()
            .len(),
        32,
        "the complete target frame must retain actual LoRA conditioning: {manifest}"
    );
    let logical = manifest["tokens"].as_array().unwrap().len();
    let materialized = usize::try_from(manifest["target"]["len"].as_u64().unwrap()).unwrap();
    assert!(
        materialized <= logical && logical - materialized <= 1,
        "the saved target and pending-token boundary must be complete: {manifest}"
    );
    server.stop().await;
    let server = start(root.path(), storage.path()).await;
    let fresh = Running::start(root.path(), 1).await;
    for slot in [0, 1] {
        for selection in [positive.clone(), negative.clone(), json!([])] {
            let (status, restored) = server
                .call(
                    reqwest::Method::POST,
                    &format!("/slots/{slot}?action=restore"),
                    json!({"filename":"lora.bin"}),
                )
                .await;
            assert_eq!(status, 200, "{restored}");
            assert_eq!(restored["n_read"], saved["n_written"]);
            let (status, value) = server
                .call(
                    reqwest::Method::POST,
                    "/completion",
                    request(slot, Some(selection.clone())),
                )
                .await;
            assert_eq!(status, 200, "{value}");
            let (status, oracle) = fresh
                .call(
                    reqwest::Method::POST,
                    "/completion",
                    request(0, Some(selection)),
                )
                .await;
            assert_eq!(status, 200, "{oracle}");
            assert_eq!(value["tokens"], oracle["tokens"], "{value}");
            assert_eq!(value["tokens_predicted"], 2, "{value}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_automatic_lora_audio_cancel_preserves_inflight_frames_and_retries_changed_conditioning()
 {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use std::sync::Arc;
    let root = tempfile::tempdir().unwrap();
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    fixture::build(root.path(), &source).unwrap();
    let (server, release_on_unwind) = gated_owner_server(root.path()).await;
    let gate = Arc::clone(&release_on_unwind.0);
    let address = server.address;
    fn audio_request(slot: usize, signal: bool, selection: Option<Value>) -> Value {
        let samples = (0..512)
            .map(|i| {
                if signal {
                    0.5 * (i as f32 * 0.23).sin()
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let wav = onnx_genai_preprocess::audio::encode_wav_f32(&samples, 16000, 1).unwrap();
        let mut body = json!({"model":"automatic-lora", "id_slot":slot,
            "cache_prompt":true, "max_tokens":1, "temperature":0.0,
            "messages":[{"role":"user","content":[{"type":"input_audio",
            "input_audio":{"format":"wav","data":STANDARD.encode(wav)}}]}]});
        if let Some(selection) = selection {
            body["lora"] = selection;
        }
        body
    }
    fn text(value: &Value) -> String {
        let message = &value["choices"][0]["message"];
        format!(
            "{}{}",
            message["reasoning_content"].as_str().unwrap_or(""),
            message["content"].as_str().unwrap_or("")
        )
        .trim()
        .to_owned()
    }
    let (status, value) = server
        .call(
            reqwest::Method::POST,
            "/lora-adapters",
            json!([{"id":0,"scale":1.0}]),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    let stream_request = |slot| {
        let mut body = audio_request(slot, true, None);
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage":true});
        body["max_tokens"] = json!(8);
        body["ignore_eos"] = json!(true);
        body
    };
    let mut zero =
        cancel_wire::connect(address, "/v1/chat/completions", Some(stream_request(0))).await;
    let mut one =
        cancel_wire::connect(address, "/v1/chat/completions", Some(stream_request(1))).await;
    let waiting = Arc::clone(&gate);
    let cancellation = tokio::task::spawn_blocking(move || {
        let state = waiting.0.lock().unwrap();
        let (state, timeout) = waiting
            .1
            .wait_timeout_while(state, Duration::from_secs(10), |state| {
                state.entered.len() != 2
            })
            .unwrap();
        assert!(
            !timeout.timed_out(),
            "both real Native owners must enter the committed-token gate"
        );
        state.entered[&0].clone()
    })
    .await
    .unwrap();
    for socket in [&mut zero, &mut one] {
        let frame = first_chat_token_frame(socket).await;
        let delta = &frame["choices"][0]["delta"];
        let text = format!(
            "{}{}",
            delta["reasoning_content"].as_str().unwrap_or(""),
            delta["content"].as_str().unwrap_or("")
        );
        assert_eq!(text.trim(), "hello", "{frame}");
    }
    // A live request retains its admitted factors; this affects later requests.
    let (status, value) = server
        .call(
            reqwest::Method::POST,
            "/lora-adapters",
            json!([{"id":0,"scale":-1.0}]),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    drop(zero);
    tokio::time::timeout(Duration::from_secs(10), async {
        while !cancellation.observe().unwrap() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    {
        let mut state = gate.0.lock().unwrap();
        state.released[0] = true;
        gate.1.notify_all();
    }
    assert_eq!(
        cancel_wire::slots(address).await[1]["is_processing"],
        true,
        "cancelling one owner must not release the other"
    );
    let (status, retry) = server
        .call(
            reqwest::Method::POST,
            "/v1/chat/completions",
            audio_request(0, false, None),
        )
        .await;
    assert_eq!(status, 200, "{retry}");
    assert_eq!(text(&retry), "world", "{retry}");
    assert_eq!(retry["usage"]["completion_tokens"], 1, "{retry}");
    {
        let mut state = gate.0.lock().unwrap();
        state.released[1] = true;
        gate.1.notify_all();
    }
    let wire = cancel_wire::read_all(one).await;
    let data: Vec<&str> = wire
        .lines()
        .filter_map(|line| line.trim().strip_prefix("data: "))
        .collect();
    assert_eq!(
        data.iter().filter(|value| **value == "[DONE]").count(),
        1,
        "{wire}"
    );
    let frames: Vec<Value> = data
        .iter()
        .filter(|value| **value != "[DONE]")
        .map(|data| serde_json::from_str(data).unwrap())
        .collect();
    assert_eq!(
        frames
            .iter()
            .filter(|value| value["choices"][0]["finish_reason"].is_string())
            .count(),
        1,
        "{wire}"
    );
    let usage = frames
        .iter()
        .filter_map(|value| value.get("usage"))
        .filter(|usage| !usage.is_null())
        .collect::<Vec<_>>();
    assert_eq!(usage.len(), 1, "{wire}");
    assert_eq!(usage[0]["completion_tokens"], 8, "{wire}");
    let remaining = frames
        .iter()
        .map(|value| {
            let delta = &value["choices"][0]["delta"];
            format!(
                "{}{}",
                delta["reasoning_content"].as_str().unwrap_or(""),
                delta["content"].as_str().unwrap_or("")
            )
        })
        .collect::<String>();
    assert_eq!(
        remaining.split_whitespace().collect::<Vec<_>>(),
        vec!["hello"; 7],
        "in-flight audio/private factor owners changed: {wire}"
    );
    let fresh = Running::start(root.path(), 1).await;
    let (status, oracle) = fresh
        .call(
            reqwest::Method::POST,
            "/v1/chat/completions",
            audio_request(0, false, Some(json!([{"id":0,"scale":-1.0}]))),
        )
        .await;
    assert_eq!(status, 200, "{oracle}");
    assert_eq!(text(&retry), text(&oracle));
    for slot in [0, 1] {
        let (status, empty) = server
            .call(
                reqwest::Method::POST,
                "/v1/chat/completions",
                audio_request(slot, true, Some(json!([]))),
            )
            .await;
        assert_eq!(status, 200, "{empty}");
        let (status, oracle) = fresh
            .call(
                reqwest::Method::POST,
                "/v1/chat/completions",
                audio_request(0, true, Some(json!([]))),
            )
            .await;
        assert_eq!(status, 200, "{oracle}");
        assert_eq!(text(&empty), "hello", "{empty}");
        assert_eq!(text(&empty), text(&oracle));
    }
    assert!(
        !gate.0.lock().unwrap().expired,
        "gate timeout is not cancellation evidence"
    );
}

async fn first_chat_token_frame(socket: &mut tokio::io::BufReader<tokio::net::TcpStream>) -> Value {
    use tokio::io::AsyncBufReadExt;
    tokio::time::timeout(Duration::from_secs(10), async {
        let mut line = String::new();
        loop {
            line.clear();
            assert_ne!(
                socket.read_line(&mut line).await.unwrap(),
                0,
                "chat stream ended before a real content/reasoning delta"
            );
            if let Some(data) = line.trim().strip_prefix("data: ") {
                assert_ne!(data, "[DONE]", "chat ended before a token delta");
                let value: Value = serde_json::from_str(data).unwrap();
                let delta = &value["choices"][0]["delta"];
                if ["content", "reasoning_content"]
                    .iter()
                    .any(|key| delta[*key].as_str().is_some_and(|text| !text.is_empty()))
                {
                    return value;
                }
            }
        }
    })
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_automatic_lora_rejects_ambiguous_peft_lazy_load_before_publication_and_retries() {
    fn duplicate_plain_pair(path: &Path) -> Vec<u8> {
        let original = std::fs::read(path).unwrap();
        let header_len = u64::from_le_bytes(original[..8].try_into().unwrap()) as usize;
        let mut header: Value = serde_json::from_slice(&original[8..8 + header_len]).unwrap();
        let mut payload = original[8 + header_len..].to_vec();
        for suffix in ["A", "B"] {
            let key = format!("base_model.model.literal.projection.lora_{suffix}.weight");
            let mut descriptor = header[&key].clone();
            let offsets = descriptor["data_offsets"].as_array().unwrap();
            let begin = offsets[0].as_u64().unwrap() as usize;
            let end = offsets[1].as_u64().unwrap() as usize;
            let bytes = payload[begin..end].to_vec();
            let start = payload.len();
            payload.extend_from_slice(&bytes);
            descriptor["data_offsets"] = json!([start, payload.len()]);
            header[format!("literal.projection.lora_{suffix}.weight")] = descriptor;
        }
        let mut encoded = serde_json::to_vec(&header).unwrap();
        while !encoded.len().is_multiple_of(8) {
            encoded.push(b' ');
        }
        let mut ambiguous = (encoded.len() as u64).to_le_bytes().to_vec();
        ambiguous.extend_from_slice(&encoded);
        ambiguous.extend_from_slice(&payload);
        std::fs::write(path, ambiguous).unwrap();
        original
    }
    let control = tempfile::tempdir().unwrap();
    let invalid = tempfile::tempdir().unwrap();
    let expected = fixture::build(control.path(), &source()).unwrap();
    fixture::build(invalid.path(), &source()).unwrap();
    let weights = invalid
        .path()
        .join("adapters/red/adapter_model.safetensors");
    let original = duplicate_plain_pair(&weights);
    let state = AppState::load_from_specs(
        vec![
            onnx_genai_server::ModelSpec {
                preset: None,
                package_variant: None,
                id: "automatic-lora".into(),
                path: control.path().into(),
                eager: true,
                warmup: false,
                pinned: false,
            },
            onnx_genai_server::ModelSpec {
                preset: None,
                package_variant: None,
                id: "collision".into(),
                path: invalid.path().into(),
                eager: false,
                warmup: false,
                pinned: false,
            },
        ],
        ServerConfig {
            enable_admin_endpoints: true,
            parallel: ParallelWorkerCount::new(2).unwrap(),
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let server = Running::serve(state).await;
    async fn assert_loaded(server: &Running, expected: &str) {
        let (status, catalogue) = server
            .call(reqwest::Method::GET, "/models", Value::Null)
            .await;
        assert_eq!(status, 200, "{catalogue}");
        let model = catalogue["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == "collision")
            .unwrap();
        assert_eq!(model["status"]["value"], expected, "{catalogue}");
        if expected == "unloaded" {
            assert!(
                model["architecture"].is_null(),
                "failed load must not advertise a published engine: {catalogue}"
            );
        }
    }
    assert_loaded(&server, "unloaded").await;
    let (status, refused) = server
        .call(
            reqwest::Method::POST,
            "/models/load",
            json!({"model":"collision"}),
        )
        .await;
    assert_eq!(status, 500, "{refused}");
    let message = refused["error"]["message"].as_str().unwrap();
    for text in [
        "ambiguous saved prefixes",
        "base_model.model.literal.projection",
        "literal.projection.weight",
        "one canonical saved pair",
    ] {
        assert!(message.contains(text), "{refused}");
    }
    assert_loaded(&server, "unloaded").await;
    let (status, unaffected) = server
        .call(
            reqwest::Method::POST,
            "/completion",
            request(0, Some(json!([{"id":0,"scale":1.0}]))),
        )
        .await;
    assert_eq!(status, 200, "{unaffected}");
    assert_eq!(
        unaffected["tokens"],
        json!([expected.positive, expected.positive])
    );
    std::fs::write(&weights, original).unwrap();
    let (status, loaded) = server
        .call(
            reqwest::Method::POST,
            "/models/load",
            json!({"model":"collision"}),
        )
        .await;
    assert_eq!(status, 200, "{loaded}");
    assert_eq!(loaded["success"], true);
    assert_loaded(&server, "loaded").await;
    for (slot, scale, token) in [(0, 1.0, expected.positive), (1, -1.0, expected.negative)] {
        let mut body = request(slot, Some(json!([{"id":0,"scale":scale}])));
        body["model"] = json!("collision");
        let (status, actual) = server
            .call(reqwest::Method::POST, "/completion", body)
            .await;
        assert_eq!(status, 200, "{actual}");
        assert_eq!(actual["tokens"], json!([token, token]));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_automatic_lora_ngram_maps_verify_conditioning_changes_on_two_owners_and_streams() {
    use onnx_genai_engine::{
        NgramDraftWidth, NgramKeyWidth, NgramMapConfig, NgramMapKind, NgramMapMinHits,
        SpeculativeMode,
    };
    async fn completion(
        server: &Running,
        body: &Value,
        stream: bool,
    ) -> (Vec<Value>, Value, Option<u64>, Option<u64>) {
        let response = server
            .client
            .post(format!("http://{}/completion", server.address))
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap();
        let status = response.status();
        let wire = response.text().await.unwrap();
        assert_eq!(status.as_u16(), 200, "{wire}");
        let values = if stream {
            wire.lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|line| *line != "[DONE]")
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .collect::<Vec<_>>()
        } else {
            vec![serde_json::from_str::<Value>(&wire).unwrap()]
        };
        assert!(
            values.iter().all(|value| value["error"].is_null()),
            "{wire}"
        );
        assert_eq!(
            values.iter().filter(|value| value["stop"] == true).count(),
            1,
            "one actual completion terminal: {wire}"
        );
        let ids = values
            .iter()
            .filter(|value| !stream || value["stop"] != true)
            .flat_map(|value| value["tokens"].as_array().unwrap())
            .cloned()
            .collect();
        let drafted = values
            .iter()
            .filter_map(|value| value["timings"]["draft_n"].as_u64())
            .max();
        let accepted = values
            .iter()
            .filter_map(|value| value["timings"]["draft_n_accepted"].as_u64())
            .max();
        (ids, values.last().unwrap().clone(), drafted, accepted)
    }
    let root = tempfile::tempdir().unwrap();
    let tokens = fixture::build(root.path(), &source()).unwrap();
    let oracle = Running::start(root.path(), 2).await;
    let mut baseline_request = request(0, Some(json!([])));
    baseline_request["n_predict"] = json!(1);
    let (status, baseline) = oracle
        .call(reqwest::Method::POST, "/completion", baseline_request)
        .await;
    assert_eq!(status, 200, "{baseline}");
    let base = u32::try_from(baseline["tokens"][0].as_u64().unwrap()).unwrap();
    // Seed keys for every actual result without guessing the inactive ID.
    // Put four positive tokens last: the pinned map scans only full n+m+1
    // windows, so this supplies a positive two-token proposal immediately.
    // The same ten-token prefix survives every selection change; six outputs
    // fit exactly within this fixture's declared sixteen-token context.
    let prompt = [
        tokens.negative,
        tokens.negative,
        tokens.negative,
        base,
        base,
        base,
        tokens.positive,
        tokens.positive,
        tokens.positive,
        tokens.positive,
    ];

    for kind in [NgramMapKind::Key, NgramMapKind::KeyFourValues] {
        for stream in [false, true] {
            let mapped = Running::serve(
                AppState::load_with_config(
                    root.path(),
                    Some("automatic-lora".into()),
                    ServerConfig {
                        parallel: ParallelWorkerCount::new(2).unwrap(),
                        engine_config: EngineConfig {
                            decode_backend: EngineDecodeBackend::Native,
                            native_device: Some(NativeDecodeDevice::Cpu),
                            speculative_mode: SpeculativeMode::NgramMap(NgramMapConfig::new(
                                kind,
                                NgramKeyWidth::new(1).unwrap(),
                                NgramDraftWidth::new(2).unwrap(),
                                NgramMapMinHits::new(1).unwrap(),
                            )),
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )
                .unwrap(),
            )
            .await;
            for slot in [0, 1] {
                for (round, (selection, expected)) in [
                    (json!([{"id":0,"scale":1.0}]), Some(tokens.positive)),
                    (json!([{"id":0,"scale":-1.0}]), Some(tokens.negative)),
                    (json!([]), None),
                    (json!([{"id":0,"scale":1.0}]), Some(tokens.positive)),
                ]
                .into_iter()
                .enumerate()
                {
                    let mut body = request(slot, Some(selection));
                    body["prompt"] = json!(prompt);
                    body["n_predict"] = json!(6);
                    body["stream"] = json!(stream);
                    body["timings_per_token"] = json!(true);
                    let (ids, final_frame, drafted, accepted) =
                        completion(&mapped, &body, stream).await;
                    body["stream"] = json!(false);
                    let (fresh_ids, _, _, _) = completion(&oracle, &body, false).await;
                    assert_eq!(ids, fresh_ids, "{kind:?} owner {slot}: {final_frame}");
                    assert_eq!(ids.len(), 6);
                    if let Some(expected) = expected {
                        assert_eq!(ids, vec![json!(expected); 6], "{final_frame}");
                    }
                    assert_eq!(final_frame["id_slot"], slot);
                    assert_eq!(
                        final_frame["generation_settings"]["speculative.types"],
                        kind.as_str()
                    );
                    if round < 2 {
                        assert!(
                            drafted.is_some_and(|n| n > 0),
                            "repeating active LoRA results must run real verification: {final_frame}"
                        );
                    } else if expected.is_none() {
                        // The original decoder is autoregressive, not a constant
                        // source. On each cold owner its six fresh base results
                        // have no key in the seed or in preceding output. A map
                        // must not invent proposals/work for that negative control.
                        let base_ids = ids
                            .iter()
                            .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
                            .collect::<Vec<_>>();
                        assert!(
                            base_ids.iter().all(|id| !prompt.contains(id)),
                            "{fresh_ids:?}"
                        );
                        assert_eq!(
                            base_ids
                                .iter()
                                .copied()
                                .collect::<std::collections::BTreeSet<_>>()
                                .len(),
                            base_ids.len(),
                            "cold base negative control must have no previously observed output key"
                        );
                        assert!(drafted.is_none(), "{final_frame}");
                        assert!(accepted.is_none(), "{final_frame}");
                    }
                    if round == 0 {
                        assert!(
                            accepted.is_some_and(|n| n > 0),
                            "the positive repeated prefix must accept real proposals: {final_frame}"
                        );
                    }
                }
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_packed_lora_http_catalog_defaults_strength_empty_two_owners_and_retry() {
    for bits in [2, 4, 8] {
        let root = tempfile::tempdir().unwrap();
        let tokens = packed_fixture::build(root.path(), &source(), bits).unwrap();
        let original = std::fs::read(root.path().join("model.onnx")).unwrap();
        let server = Running::start(root.path(), 2).await;
        let (status, catalog) = server
            .call(reqwest::Method::GET, "/lora-adapters", Value::Null)
            .await;
        assert_eq!(status, 200, "{catalog}");
        assert_eq!(catalog.as_array().unwrap().len(), 2);
        assert!(
            catalog[0]["path"]
                .as_str()
                .unwrap()
                .ends_with("adapters/red/adapter_model.safetensors")
        );
        assert!(
            catalog[1]["path"]
                .as_str()
                .unwrap()
                .ends_with("adapters/blue/adapter_model.safetensors")
        );
        let (status, value) = server
            .call(
                reqwest::Method::POST,
                "/lora-adapters",
                json!([{"id":0,"scale":1.0}]),
            )
            .await;
        assert_eq!(status, 200, "{value}");
        for slot in [0, 1] {
            let (status, value) = server
                .call(reqwest::Method::POST, "/completion", request(slot, None))
                .await;
            assert_eq!(status, 200, "bits={bits}: {value}");
            assert_eq!(value["id_slot"], slot);
            assert_eq!(
                value["tokens"],
                json!([tokens.positive, tokens.positive]),
                "{value}"
            );
        }
        for (slot, scale, expected) in [
            (0, -1., tokens.negative),
            (1, 0.5, tokens.positive),
            (0, -0.5, tokens.negative),
        ] {
            let (status, value) = server
                .call(
                    reqwest::Method::POST,
                    "/completion",
                    request(slot, Some(json!([{"id":0,"scale":scale}]))),
                )
                .await;
            assert_eq!(status, 200, "{value}");
            assert_eq!(
                value["tokens"],
                json!([expected, expected]),
                "bits={bits} slot={slot} scale={scale}: {value}"
            );
        }
        let fresh = Running::start(root.path(), 1).await;
        let (status, oracle) = fresh
            .call(
                reqwest::Method::POST,
                "/completion",
                request(0, Some(json!([]))),
            )
            .await;
        assert_eq!(status, 200, "{oracle}");
        for slot in [0, 1] {
            let (status, value) = server
                .call(
                    reqwest::Method::POST,
                    "/completion",
                    request(slot, Some(json!([]))),
                )
                .await;
            assert_eq!(status, 200, "{value}");
            assert_eq!(
                value["tokens"], oracle["tokens"],
                "base reset must match independently loaded packed owner"
            );
        }
        let (status, error) = server
            .call(
                reqwest::Method::POST,
                "/completion",
                request(1, Some(json!([{"id":999,"scale":1.0}]))),
            )
            .await;
        assert_eq!(status, 400, "{error}");
        let (status, retry) = server
            .call(reqwest::Method::POST, "/completion", request(1, None))
            .await;
        assert_eq!(status, 200, "{retry}");
        assert_eq!(
            retry["tokens"],
            json!([tokens.positive, tokens.positive]),
            "request-local selections do not overwrite defaults"
        );
        assert_eq!(
            std::fs::read(root.path().join("model.onnx")).unwrap(),
            original
        );
        fresh.stop().await;
        server.stop().await;
    }
}

#[cfg(feature = "metrics")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_automatic_lora_contextual_regex_json_masks_and_restores_same_owner() {
    let root = tempfile::tempdir().unwrap();
    let tokens = fixture::build(root.path(), &source()).unwrap();
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    let invalid = vocab["tok22"].as_u64().unwrap() as u32;
    assert_ne!(invalid, tokens.positive);
    assert_ne!(invalid, tokens.negative);
    for (id, spelling) in [
        (tokens.positive, "@positive@"),
        (tokens.negative, "@negative@"),
    ] {
        let old = vocab
            .iter()
            .find(|(_, v)| v.as_u64() == Some(u64::from(id)))
            .unwrap()
            .0
            .clone();
        vocab.remove(&old);
        assert!(vocab.insert(spelling.into(), json!(id)).is_none());
    }
    let mut bias = serde_json::Map::new();
    for id in vocab.values() {
        bias.insert(id.as_u64().unwrap().to_string(), json!(-100));
    }
    bias.insert(tokens.positive.to_string(), json!(0));
    bias.insert(tokens.negative.to_string(), json!(10));
    bias.insert(invalid.to_string(), json!(100));
    tokenizer["decoder"] = json!({"type":"Sequence","decoders":[
        {"type":"ByteFallback"},{"type":"Fuse"},
        {"type":"Replace","pattern":{"Regex":"^@positive@$"},"content":"7"},
        {"type":"Replace","pattern":{"Regex":"^@negative@$"},"content":"8"}
    ]});
    std::fs::write(&path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let oracle = upstream_tokenizers::Tokenizer::from_file(&path).unwrap();
    let seven = oracle.decode(&[tokens.positive], true).unwrap();
    let eight = oracle.decode(&[tokens.negative], true).unwrap();
    let wrong = oracle.decode(&[invalid], true).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&seven).unwrap(), json!(7));
    assert_eq!(serde_json::from_str::<Value>(&eight).unwrap(), json!(8));
    assert_ne!(seven, eight);
    assert!(serde_json::from_str::<Value>(&wrong).is_err());
    let metrics =
        std::sync::Arc::new(onnx_genai_engine::execution_metrics::ExecutionMetrics::default());
    let state = AppState::load_with_config(
        root.path(),
        Some("automatic-lora".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            execution_metrics: std::sync::Arc::clone(&metrics),
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let server = Running::serve(state).await;
    let mut body = request(0, Some(json!([])));
    body["n_predict"] = json!(1);
    body["logit_bias"] = Value::Object(bias);
    // Prove actual model ranking with and without real low-rank factors;
    // don't infer that a bias wins merely from its numeric value.
    for selection in [json!([]), json!([{"id":0,"scale":1.0}])] {
        body["lora"] = selection;
        let (status, result) = server
            .call(reqwest::Method::POST, "/completion", body.clone())
            .await;
        assert_eq!(status, 200, "{result}");
        assert_eq!(result["tokens"], json!([invalid]), "{result}");
        assert_eq!(result["content"], wrong, "{result}");
    }
    body["json_schema"] = json!({"enum":[7,8]});
    // Both IDs are schema-valid, so the observed 8 -> 7 change still requires
    // the actual Native low-rank factor effect; grammar alone cannot fake it.
    for stream in [false, true, false] {
        for (selection, id, canonical) in [
            (json!([]), tokens.negative, eight.as_str()),
            (
                json!([{"id":0,"scale":1.0}]),
                tokens.positive,
                seven.as_str(),
            ),
            (json!([]), tokens.negative, eight.as_str()),
        ] {
            body["lora"] = selection;
            body["stream"] = json!(stream);
            let response = server
                .client
                .post(format!("http://{}/completion", server.address))
                .header("content-type", "application/json")
                .body(body.to_string())
                .send()
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), 200);
            if stream {
                assert!(
                    response.headers()["content-type"]
                        .to_str()
                        .unwrap()
                        .contains("text/event-stream")
                );
                let wire = response.text().await.unwrap();
                let values = wire
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|data| *data != "[DONE]")
                    .map(|data| serde_json::from_str::<Value>(data).unwrap())
                    .collect::<Vec<_>>();
                assert!(values.iter().all(|v| v["error"].is_null()), "{wire}");
                assert_eq!(
                    values.iter().filter(|v| v["stop"] == true).count(),
                    1,
                    "{wire}"
                );
                let ids = values
                    .iter()
                    .filter(|v| v["stop"] != true)
                    .flat_map(|v| v["tokens"].as_array().unwrap())
                    .cloned()
                    .collect::<Vec<_>>();
                assert_eq!(ids, json!([id]).as_array().unwrap().clone(), "{wire}");
                // Native EOF publication may place held canonical text in
                // the terminal content tail; it is part of the real SSE text.
                let text = values
                    .iter()
                    .map(|v| v["content"].as_str().unwrap())
                    .collect::<String>();
                assert_eq!(text, canonical, "{wire}");
                assert_eq!(
                    serde_json::from_str::<Value>(&text).unwrap(),
                    serde_json::from_str::<Value>(canonical).unwrap()
                );
                assert_eq!(
                    values.iter().find(|v| v["stop"] == true).unwrap()["tokens_predicted"],
                    1,
                    "{wire}"
                );
            } else {
                let result: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
                assert_eq!(result["tokens"], json!([id]), "{result}");
                assert_eq!(result["content"], canonical, "{result}");
                assert_eq!(result["tokens_predicted"], 1, "{result}");
            }
        }
    }
    // Invalid schema is still a pre-SSE refusal on this very same Native owner.
    let mut rejected = body.clone();
    rejected["stream"] = json!(true);
    rejected["json_schema"] = json!({"type":"not-a-json-schema-type"});
    let response = server
        .client
        .post(format!("http://{}/completion", server.address))
        .header("content-type", "application/json")
        .body(rejected.to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 400);
    assert!(
        !response.headers()["content-type"]
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let error: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert!(error["error"].is_object(), "{error}");
    // A valid but impossible const9 must reach a real provider forward and
    // then fail canonical masking. The actual execution counters distinguish
    // this from a preflight refusal; no inferred forward count is accepted.
    let mut impossible = body.clone();
    impossible["lora"] = json!([{"id":0,"scale":1.0}]);
    impossible["json_schema"] = json!({"const":9});
    impossible["stream"] = json!(false);
    impossible["cache_prompt"] = json!(false);
    let before = metrics.snapshot();
    let response = server
        .client
        .post(format!("http://{}/completion", server.address))
        .header("content-type", "application/json")
        .body(impossible.to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 500);
    assert!(
        !response.headers()["content-type"]
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let error: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no finite selectable token"),
        "{error}"
    );
    assert!(error.get("content").is_none(), "{error}");
    tokio::time::timeout(Duration::from_secs(5), async {
        while metrics.snapshot().processing != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("failed turn must release the real worker observation");
    let after = metrics.snapshot();
    assert!(
        after.ordinary_forwards > before.ordinary_forwards,
        "const9 must fail after actual provider work, not preflight: {before:?} -> {after:?}"
    );
    assert_eq!(after.predicted_tokens, before.predicted_tokens);
    assert_eq!(after.unclassified_forwards, before.unclassified_forwards);
    assert_eq!(
        after.incomplete_observations,
        before.incomplete_observations
    );
    let rejected_mask_evidence = json!({
        "error": error,
        "ordinary_forwards_before": before.ordinary_forwards,
        "ordinary_forwards_after": after.ordinary_forwards,
        "predicted_before": before.predicted_tokens,
        "predicted_after": after.predicted_tokens,
        "unclassified_before": before.unclassified_forwards,
        "unclassified_after": after.unclassified_forwards,
        "incomplete_before": before.incomplete_observations,
        "incomplete_after": after.incomplete_observations,
        "processing_after": after.processing
    });
    let mut healthy_retry_evidence = Vec::new();
    // Bad adapter admission must not leave a partially installed private frame.
    body["stream"] = json!(false);
    body["lora"] = json!([{"id":99,"scale":1.0}]);
    let (status, error) = server
        .call(reqwest::Method::POST, "/completion", body.clone())
        .await;
    assert_eq!(status, 400, "{error}");
    for (selection, id, canonical) in [
        (json!([]), tokens.negative, eight.as_str()),
        (
            json!([{"id":0,"scale":1.0}]),
            tokens.positive,
            seven.as_str(),
        ),
        (json!([]), tokens.negative, eight.as_str()),
    ] {
        body["lora"] = selection;
        let (status, result) = server
            .call(reqwest::Method::POST, "/completion", body.clone())
            .await;
        assert_eq!(status, 200, "{result}");
        assert_eq!(result["tokens"], json!([id]), "{result}");
        assert_eq!(result["content"], canonical, "{result}");
        assert_eq!(result["tokens_predicted"], 1, "{result}");
        let fresh = Running::start(root.path(), 1).await;
        let (fresh_status, fresh_result) = fresh
            .call(reqwest::Method::POST, "/completion", body.clone())
            .await;
        assert_eq!(fresh_status, 200, "{fresh_result}");
        assert_eq!(result["tokens"], fresh_result["tokens"]);
        assert_eq!(result["content"], fresh_result["content"]);
        healthy_retry_evidence.push(json!({
            "selection": body["lora"],
            "actual_ids": result["tokens"],
            "actual_content": result["content"],
            "fresh_ids": fresh_result["tokens"],
            "fresh_content": fresh_result["content"]
        }));
        fresh.stop().await;
    }
    eprintln!(
        "lora_regex_parameter_evidence={}",
        json!({
            "canonical_positive": seven,
            "canonical_negative": eight,
            "post_forward_rejection": rejected_mask_evidence,
            "healthy_retries": healthy_retry_evidence
        })
    );
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_startup_lora_external_file_signed_defaults_deferred_apply_reset_and_two_owners() {
    for without_apply in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let external = tempfile::tempdir().unwrap();
        let tokens = fixture::build(root.path(), &source()).unwrap();
        source_fixture::convert_to_gguf(root.path(), false).unwrap();
        let path = external.path().join("operator,registered.gguf");
        std::fs::copy(root.path().join("adapters/red/adapter.gguf"), &path).unwrap();
        if without_apply {
            let metadata_path = root.path().join("inference_metadata.yaml");
            let mut metadata: serde_yaml::Value =
                serde_yaml::from_str(&std::fs::read_to_string(&metadata_path).unwrap()).unwrap();
            metadata["adapters"]["selection"]["max_adapters"] = serde_yaml::to_value(1).unwrap();
            std::fs::write(metadata_path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
        }
        let mut startup_lora = vec![onnx_genai_engine::StartupLoraAdapter {
            path: path.clone(),
            scale: -0.5,
        }];
        if without_apply {
            startup_lora.push(onnx_genai_engine::StartupLoraAdapter {
                path: path.clone(),
                scale: 0.5,
            });
        }
        let base_weights = std::fs::read(root.path().join("model.onnx")).unwrap();
        let state = AppState::load_with_config(
            root.path(),
            Some("automatic-lora".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::new(2).unwrap(),
                lora_init_without_apply: without_apply,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    startup_lora,
                    // Deliberately only set ServerConfig's flag: validation must
                    // propagate it before the Engine checks max_active=1.
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let server = Running::serve(state).await;
        let (status, catalog) = server
            .call(reqwest::Method::GET, "/lora-adapters", Value::Null)
            .await;
        assert_eq!(status, 200, "{catalog}");
        assert_eq!(
            catalog.as_array().unwrap().len(),
            if without_apply { 4 } else { 3 }
        );
        let startup = catalog
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["path"].as_str() == path.canonicalize().unwrap().to_str())
            .unwrap();
        let startup_id = startup["id"].as_u64().unwrap();
        assert_eq!(startup_id, 2);
        assert_eq!(
            startup["path"],
            path.canonicalize().unwrap().to_str().unwrap()
        );
        assert_eq!(startup["scale"], if without_apply { 0.0 } else { -0.5 });
        let (status, base) = server
            .call(
                reqwest::Method::POST,
                "/completion",
                request(0, Some(json!([]))),
            )
            .await;
        assert_eq!(status, 200, "{base}");
        for slot in [0, 1] {
            let (status, result) = server
                .call(reqwest::Method::POST, "/completion", request(slot, None))
                .await;
            assert_eq!(status, 200, "{result}");
            assert_eq!(
                result["tokens"],
                if without_apply {
                    base["tokens"].clone()
                } else {
                    json!([tokens.negative, tokens.negative])
                }
            );
        }
        for (scales, expected) in [
            (
                json!([{"id":startup_id,"scale":1.0}]),
                json!([tokens.positive, tokens.positive]),
            ),
            (json!([]), base["tokens"].clone()),
        ] {
            let (status, result) = server
                .call(reqwest::Method::POST, "/lora-adapters", scales)
                .await;
            assert_eq!(status, 200, "{result}");
            for slot in [0, 1] {
                let (status, result) = server
                    .call(reqwest::Method::POST, "/completion", request(slot, None))
                    .await;
                assert_eq!(status, 200, "{result}");
                assert_eq!(result["tokens"], expected);
            }
        }
        let (status, invalid) = server
            .call(
                reqwest::Method::POST,
                "/lora-adapters",
                json!([{"id":99,"scale":1}]),
            )
            .await;
        assert_eq!(status, 400, "{invalid}");
        let (_, catalog) = server
            .call(reqwest::Method::GET, "/lora-adapters", Value::Null)
            .await;
        assert!(
            catalog
                .as_array()
                .unwrap()
                .iter()
                .all(|entry| entry["scale"] == 0.0)
        );
        assert_eq!(
            std::fs::read(root.path().join("model.onnx")).unwrap(),
            base_weights
        );
        server.stop().await;
    }
}

/// Extend only this authored tiny fixture's learned positions. All original
/// rows are retained; added rows are explicit zero test data, not loader guesses.
fn extend_multiple_sample_fixture_context(root: &Path, capacity: usize) {
    use onnx_runtime_loader::proto::onnx;
    use prost::Message;
    let path = root.join("model.onnx");
    let mut model = onnx::ModelProto::decode(std::fs::read(&path).unwrap().as_slice()).unwrap();
    let graph = model.graph.as_mut().unwrap();
    let position = graph
        .initializer
        .iter_mut()
        .find(|t| t.name == "transformer.wpe.weight")
        .unwrap();
    assert_eq!(position.data_type, 1);
    assert_eq!(position.dims.len(), 2);
    let old = usize::try_from(position.dims[0]).unwrap();
    let width = usize::try_from(position.dims[1]).unwrap();
    assert!(capacity >= old);
    let elements = capacity.checked_mul(width).unwrap();
    if position.raw_data.is_empty() {
        assert_eq!(position.float_data.len(), old * width);
        position.float_data.resize(elements, 0.0);
    } else {
        assert!(position.float_data.is_empty());
        assert_eq!(
            position.raw_data.len(),
            old * width * std::mem::size_of::<f32>()
        );
        position
            .raw_data
            .resize(elements.checked_mul(std::mem::size_of::<f32>()).unwrap(), 0);
    }
    position.dims[0] = i64::try_from(capacity).unwrap();
    let info = graph
        .value_info
        .iter_mut()
        .find(|v| v.name == "transformer.wpe.weight")
        .unwrap();
    let Some(onnx::type_proto::Value::TensorType(tensor)) =
        info.r#type.as_mut().unwrap().value.as_mut()
    else {
        panic!("authored position table is a tensor")
    };
    tensor.shape.as_mut().unwrap().dim[0].value = Some(
        onnx::tensor_shape_proto::dimension::Value::DimValue(i64::try_from(capacity).unwrap()),
    );
    std::fs::write(path, model.encode_to_vec()).unwrap();
    let path = root.join("inference_metadata.yaml");
    let mut doc: serde_yaml::Value =
        serde_yaml::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(
        doc["model"]["max_sequence_length"].as_u64(),
        Some(old as u64)
    );
    doc["model"]["max_sequence_length"] = serde_yaml::to_value(capacity).unwrap();
    doc["pipeline"]["workflow"]["inputs"]["package.sequence_capacity"]["default"] =
        serde_yaml::to_value(capacity).unwrap();
    std::fs::write(path, serde_yaml::to_string(&doc).unwrap()).unwrap();
    let path = root.join("manifest.json");
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    manifest["max_position_embeddings"] = json!(capacity);
    std::fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_multiple_samples_snapshot_defaults_before_backpressured_stream_mutation() {
    use axum::{
        body::{Body, to_bytes},
        http::Request,
    };
    use std::sync::{Arc, Condvar, Mutex};
    use tokio_stream::StreamExt;
    use tower::ServiceExt;
    let root = tempfile::tempdir().unwrap();
    let tokens = fixture::build(root.path(), &source()).unwrap();
    extend_multiple_sample_fixture_context(root.path(), 256);
    let progress = Arc::new((Mutex::new(0usize), Condvar::new()));
    let observed = progress.clone();
    let state = AppState::load_with_config(
        root.path(),
        Some("automatic-lora".into()),
        ServerConfig {
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            }
            .with_native_stream_test_gate(Some(
                onnx_genai_engine::test_support::NativeStreamTestGate::new(move |count, _| {
                    let mut total = observed.0.lock().unwrap();
                    *total += count;
                    observed.1.notify_all();
                }),
            )),
            ..Default::default()
        },
    )
    .unwrap();
    let router = app(state);
    async fn defaults(router: &axum::Router, scale: f32) {
        let response = router
            .clone()
            .oneshot(
                Request::post("/lora-adapters")
                    .header("content-type", "application/json")
                    .body(Body::from(json!([{"id":0,"scale":scale}]).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let _ = to_bytes(response.into_body(), 65536).await.unwrap();
    }
    defaults(&router, 1.0).await;
    let mut input = request(0, None);
    input["n_predict"] = json!(128);
    input["stream"] = json!(true);
    input["n"] = json!(2);
    let response = router
        .clone()
        .oneshot(
            Request::post("/completion")
                .header("content-type", "application/json")
                .body(Body::from(input.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    // Do not drain the aggregate body: its 16-event channel plus the existing
    // bounded branch/driver queues backpressure the real first generation.
    let waiting = progress.clone();
    tokio::task::spawn_blocking(move || {
        let count = waiting.0.lock().unwrap();
        let (count, timeout) = waiting
            .1
            .wait_timeout_while(count, Duration::from_secs(10), |count| *count < 32)
            .unwrap();
        assert!(
            !timeout.timed_out(),
            "actual Native forwards must fill the bounded prefix before mutation"
        );
        assert!(
            *count < 128,
            "test failed to keep the first sample live behind backpressure"
        );
    })
    .await
    .unwrap();
    let mut body = response.into_body().into_data_stream();
    let first = tokio::time::timeout(Duration::from_secs(10), body.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let mut bytes = first.to_vec();
    let first_text = std::str::from_utf8(&bytes).unwrap();
    let first_value: Value = first_text
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap())
        .unwrap();
    assert_eq!(first_value["index"], 0);
    assert_eq!(first_value["tokens"], json!([tokens.positive]));
    defaults(&router, -1.0).await;
    assert!(
        *progress.0.lock().unwrap() < 128,
        "defaults mutation must precede the first sample's completion"
    );
    tokio::time::timeout(Duration::from_secs(30), async {
        while let Some(chunk) = body.next().await {
            bytes.extend_from_slice(&chunk.unwrap());
        }
    })
    .await
    .unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    let mut generated = [Vec::new(), Vec::new()];
    let mut finals = [0, 0];
    for data in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
        let value: Value = serde_json::from_str(data).unwrap();
        assert!(value["error"].is_null(), "{value}");
        if value.get("publication").is_some() {
            assert!(
                value["prompt_index"]
                    .as_u64()
                    .is_some_and(|index| index < 2)
            );
            continue;
        }
        let index = usize::try_from(value["index"].as_u64().unwrap()).unwrap();
        assert!(index < 2);
        generated[index].extend(
            value["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap()),
        );
        if value["stop"] == true {
            finals[index] += 1;
            assert_eq!(value["tokens_predicted"], 128);
        }
    }
    for index in 0..2 {
        assert_eq!(generated[index], vec![u64::from(tokens.positive); 128]);
        assert_eq!(finals[index], 1);
    }
    assert_eq!(
        *progress.0.lock().unwrap(),
        256,
        "both samples must execute all actual Native token commits"
    );
    let response = router
        .clone()
        .oneshot(
            Request::post("/completion")
                .header("content-type", "application/json")
                .body(Body::from(request(0, None).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let value: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap();
    assert_eq!(
        value["tokens"],
        json!([tokens.negative, tokens.negative]),
        "new independent n1 request must observe changed defaults as sensitivity control"
    );
}
