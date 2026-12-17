//! Actual Native CPU owner overlap and physical slot wire routing.
#![cfg(feature = "native-backend")]
use onnx_genai_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, Condvar, Mutex},
    time::Duration,
};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
mod decoder {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_ngram_decoder.rs"
    ));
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
async fn read_all(mut socket: BufReader<tokio::net::TcpStream>) -> String {
    let mut wire = String::new();
    tokio::time::timeout(Duration::from_secs(15), socket.read_to_string(&mut wire))
        .await
        .unwrap()
        .unwrap();
    wire
}
async fn first_frame(socket: &mut BufReader<tokio::net::TcpStream>) -> Value {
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
async fn slots(address: std::net::SocketAddr) -> Value {
    let wire = read_all(connect(address, "/slots", None).await).await;
    assert!(wire.starts_with("HTTP/1.1 200"), "{wire}");
    let body = wire.split_once("\r\n\r\n").unwrap().1;
    serde_json::from_str(&body[body.find('[').unwrap()..=body.rfind(']').unwrap()]).unwrap()
}
#[derive(Default)]
struct Gate {
    entered: BTreeMap<
        usize,
        (
            std::thread::ThreadId,
            onnx_genai_engine::test_support::NativeStreamTestCancellation,
        ),
    >,
    released: [bool; 2],
    expired: bool,
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_cpu_two_owners_overlap_and_disconnect_isolates_other_slot() {
    run_owner_overlap(false).await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_cpu_quantized_two_owners_overlap_and_disconnect_isolates_other_slot() {
    run_owner_overlap(true).await;
}
async fn run_owner_overlap(quantized: bool) {
    let root = tempfile::tempdir().unwrap();
    decoder::build_cycle(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        ["tok22", "tok23", "tok24"],
    )
    .unwrap();
    if quantized {
        use_exact_quantized_cycle_head(root.path());
    }
    let gate = Arc::new((Mutex::new(Gate::default()), Condvar::new()));
    let callback = gate.clone();
    let mut engine_config = onnx_genai_engine::EngineConfig {
        decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
        native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    engine_config.set_native_stream_test_gate(Some(
        onnx_genai_engine::test_support::NativeStreamTestGate::new(move |count, cancellation| {
            assert!(
                count > 0,
                "the gate is after an actual committed Native forward"
            );
            let thread = std::thread::current();
            let worker: usize = thread
                .name()
                .unwrap()
                .rsplit('-')
                .next()
                .unwrap()
                .parse()
                .unwrap();
            assert!(worker < 2);
            let (lock, wake) = &*callback;
            let mut state = lock.lock().unwrap();
            if state.entered.contains_key(&worker) {
                return;
            }
            state.entered.insert(worker, (thread.id(), cancellation));
            wake.notify_all();
            let (mut state, timeout) = wake
                .wait_timeout_while(state, Duration::from_secs(15), |state| {
                    !state.released[worker]
                })
                .unwrap();
            state.expired |= timeout.timed_out() && !state.released[worker];
        }),
    ));
    let state = AppState::load_with_config(
        root.path(),
        Some("parallel".into()),
        ServerConfig {
            engine_config,
            endpoint_metrics: cfg!(feature = "metrics"),
            parallel: ParallelWorkerCount::new(2).unwrap(),
            ..Default::default()
        },
    )
    .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app(state)).await.unwrap() });
    let request = |slot, stream| json!({"prompt":[22,23,24,22,23,24],"n_predict":4,"temperature":0,"return_tokens":true,"stream":stream,"id_slot":slot});
    let mut zero = connect(address, "/completion", Some(request(0, true))).await;
    let mut one = connect(address, "/completion", Some(request(1, true))).await;
    let waiting = gate.clone();
    let cancellation = tokio::task::spawn_blocking(move || {
        let (lock, wake) = &*waiting;
        let state = lock.lock().unwrap();
        let (state, timeout) = wake
            .wait_timeout_while(state, Duration::from_secs(10), |state| {
                state.entered.len() != 2
            })
            .unwrap();
        assert!(
            !timeout.timed_out(),
            "two actual Native executions did not overlap"
        );
        assert_ne!(
            state.entered[&0].0, state.entered[&1].0,
            "engines must run on distinct owners"
        );
        state.entered[&0].1.clone()
    })
    .await
    .unwrap();
    let first0 = first_frame(&mut zero).await;
    let first1 = first_frame(&mut one).await;
    assert_eq!(first0["id_slot"], 0);
    assert_eq!(first1["id_slot"], 1);
    assert_eq!(first0["tokens"], json!([22]));
    assert_eq!(first1["tokens"], json!([22]));
    let status = slots(address).await;
    assert_eq!(status.as_array().unwrap().len(), 2);
    assert!(
        status
            .as_array()
            .unwrap()
            .iter()
            .all(|slot| slot["is_processing"] == true),
        "both real owners must be executing: {status}"
    );
    #[cfg(feature = "metrics")]
    {
        let metrics = read_all(connect(address, "/metrics", None).await).await;
        assert!(metrics.starts_with("HTTP/1.1 200"), "{metrics}");
        for line in [
            "llamacpp:requests_processing 2",
            "llamacpp:prompt_tokens_total 12",
            "llamacpp:tokens_predicted_total 2",
            "llamacpp:n_decode_total 2",
            "llamacpp:n_busy_slots_per_decode 1",
        ] {
            assert!(
                metrics.lines().any(|actual| actual.trim() == line),
                "one server collector must observe both independent one-lane Native owners: missing {line}: {metrics}"
            );
        }
    }
    drop(zero);
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if cancellation.observe().unwrap() {
                break;
            }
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
        slots(address).await[1]["is_processing"],
        true,
        "cancelling slot0 cannot release slot1"
    );
    {
        let mut state = gate.0.lock().unwrap();
        state.released[1] = true;
        gate.1.notify_all();
    }
    let wire = read_all(one).await;
    let values = wire
        .lines()
        .filter_map(|line| line.trim().strip_prefix("data: "))
        .map(|data| serde_json::from_str::<Value>(data).unwrap())
        .collect::<Vec<_>>();
    let terminal = values
        .iter()
        .find(|value| value["stop"] == true)
        .expect("uncancelled slot must complete");
    assert_eq!(terminal["id_slot"], 1);
    assert_eq!(terminal["tokens_predicted"], 4);
    assert!(
        values.iter().all(|value| value["error"].is_null()),
        "{wire}"
    );
    let retry = read_all(connect(address, "/completion", Some(request(0, false))).await).await;
    assert!(retry.starts_with("HTTP/1.1 200"), "{retry}");
    let begin = retry.find('{').unwrap();
    let value: Value = serde_json::from_str(retry[begin..].trim()).unwrap();
    assert_eq!(value["id_slot"], 0);
    assert_eq!(value["tokens"], json!([22, 23, 24, 22]));
    assert!(!gate.0.lock().unwrap().expired);
    server.abort();
    let _ = server.await;
}

fn use_exact_quantized_cycle_head(root: &Path) {
    use onnx_runtime_loader::proto::onnx;
    use prost::Message;
    let source = onnx_runtime_loader::read_model_binary(
        root.join("model.onnx.textproto"),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut model = onnx::ModelProto::decode(source.as_slice()).unwrap();
    let graph = model.graph.as_mut().unwrap();
    let old = graph
        .initializer
        .iter()
        .find(|tensor| tensor.name == "ngram_transition")
        .unwrap();
    assert_eq!(old.dims.len(), 2);
    let k = usize::try_from(old.dims[0]).unwrap();
    let n = usize::try_from(old.dims[1]).unwrap();
    assert_eq!(old.float_data.len(), k.checked_mul(n).unwrap());
    let block = 16_usize;
    let blocks = k.div_ceil(block);
    let mut packed = vec![0x88_u8; n * blocks * (block / 2)];
    for output in 0..n {
        for input in 0..k {
            let value = old.float_data[input * n + output];
            let q = if value == 14. {
                15_u8
            } else {
                assert_eq!(value, -14.);
                1
            };
            assert_eq!(
                (f32::from(q) - 8.) * 2.,
                value,
                "the quantized head must preserve every original logit coefficient exactly"
            );
            let offset = (output * blocks + input / block) * (block / 2) + (input % block) / 2;
            let shift = (input % 2) * 4;
            packed[offset] = (packed[offset] & !(15 << shift)) | (q << shift);
        }
    }
    graph
        .initializer
        .retain(|tensor| tensor.name != "ngram_transition");
    graph.initializer.extend([
        onnx::TensorProto {
            name: "cycle_quantized".into(),
            dims: vec![n as i64, blocks as i64, (block / 2) as i64],
            data_type: onnx::tensor_proto::DataType::Uint8 as i32,
            raw_data: packed,
            ..Default::default()
        },
        onnx::TensorProto {
            name: "cycle_scales".into(),
            dims: vec![n as i64, blocks as i64],
            data_type: onnx::tensor_proto::DataType::Float as i32,
            float_data: vec![2.; n * blocks],
            ..Default::default()
        },
        onnx::TensorProto {
            name: "cycle_points".into(),
            dims: vec![n as i64, blocks.div_ceil(2) as i64],
            data_type: onnx::tensor_proto::DataType::Uint8 as i32,
            raw_data: vec![0x88; n * blocks.div_ceil(2)],
            ..Default::default()
        },
    ]);
    let matches = graph
        .node
        .iter()
        .enumerate()
        .filter(|(_, node)| node.input.iter().any(|input| input == "ngram_transition"))
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    assert_eq!(matches.len(), 1);
    let index = matches[0];
    let mut node = graph.node.remove(index);
    assert_eq!(node.op_type, "Gather");
    assert_eq!(node.input.len(), 2);
    assert_eq!(node.input[0], "ngram_transition");
    // A one-hot projection is exactly the authored transition-table Gather,
    // but forces a real quantized arithmetic head for every input token.
    let tokens = node.input[1].clone();
    graph.initializer.extend([
        onnx::TensorProto {
            name: "cycle_depth".into(),
            data_type: onnx::tensor_proto::DataType::Int64 as i32,
            int64_data: vec![k as i64],
            ..Default::default()
        },
        onnx::TensorProto {
            name: "cycle_values".into(),
            dims: vec![2],
            data_type: onnx::tensor_proto::DataType::Float as i32,
            float_data: vec![0., 1.],
            ..Default::default()
        },
    ]);
    graph.node.insert(
        index,
        onnx::NodeProto {
            name: "cycle_one_hot".into(),
            op_type: "OneHot".into(),
            input: vec![tokens, "cycle_depth".into(), "cycle_values".into()],
            output: vec!["cycle_activations".into()],
            ..Default::default()
        },
    );
    node.op_type = "MatMulNBits".into();
    node.domain = "com.microsoft".into();
    node.input = vec![
        "cycle_activations".into(),
        "cycle_quantized".into(),
        "cycle_scales".into(),
        "cycle_points".into(),
    ];
    node.attribute = [
        ("K", k as i64),
        ("N", n as i64),
        ("bits", 4),
        ("block_size", block as i64),
    ]
    .into_iter()
    .map(|(name, i)| onnx::AttributeProto {
        name: name.into(),
        i: Some(i),
        r#type: onnx::attribute_proto::AttributeType::Int as i32,
        ..Default::default()
    })
    .collect();
    graph.node.insert(index + 1, node);
    if !model
        .opset_import
        .iter()
        .any(|entry| entry.domain == "com.microsoft")
    {
        model.opset_import.push(onnx::OperatorSetIdProto {
            domain: "com.microsoft".into(),
            version: 1,
        });
    }
    std::fs::write(root.join("model.onnx"), model.encode_to_vec()).unwrap();
    let metadata_path = root.join("inference_metadata.yaml");
    let metadata = std::fs::read_to_string(&metadata_path).unwrap();
    let replaced = metadata.replace("artifact: model.onnx.textproto", "artifact: model.onnx");
    assert_ne!(replaced, metadata);
    std::fs::write(metadata_path, replaced).unwrap();
    std::fs::remove_file(root.join("model.onnx.textproto")).unwrap();
}
