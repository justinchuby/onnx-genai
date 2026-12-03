//! Actual native probability wire output preserves sparse original IDs.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use tower::ServiceExt;

fn package(no_zero: bool) -> (tempfile::TempDir, Vec<f32>, u32) {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/hosted_token_policy");
    let root = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(&source).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), root.path().join(entry.file_name())).unwrap();
    }
    let mut raw = vec![-20f32; 64];
    raw[40] = 5.;
    raw[63] = 9.;
    let vocab = if no_zero {
        raw[2] = 1.;
        json!({"[UNK]":2,"forty":40,"input":200})
    } else {
        raw[0] = 1.;
        raw[1] = -1.;
        raw[2] = -2.;
        raw[4] = 2.;
        raw[12] = 0.;
        json!({"[UNK]":0,"one":1,"two":2,"":4,"input":12,"forty":40})
    };
    let tokenizer = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":{"type":"Fuse"},"model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"}});
    std::fs::write(
        root.path().join("tokenizer.json"),
        serde_json::to_vec(&tokenizer).unwrap(),
    )
    .unwrap();
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    fn widen(value: &mut Value) {
        match value {
            Value::Array(values) => {
                for value in values {
                    widen(value);
                }
            }
            Value::Object(map) => {
                for value in map.values_mut() {
                    widen(value);
                }
            }
            value if *value == json!(32) => *value = json!(64),
            _ => {}
        }
    }
    widen(&mut metadata);
    metadata["package"]["tokenizer"]["vocab_size"] = json!(if no_zero { 201 } else { 41 });
    metadata["package"]["tokenizer"]["special_tokens"] =
        json!({"bos_token_id":2,"eos_token_id":[2]});
    let contract = metadata["pipeline"]["workflow"]["inputs"]["request.media"]["contract"].clone();
    metadata["pipeline"]["workflow"]["inputs"]["request.media"] = json!({"contract":contract,"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":raw});
    std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
    let path = root.path().join("negate.onnx.textproto");
    let graph = std::fs::read_to_string(&path).unwrap();
    assert!(graph.contains("dim_value: 32"));
    std::fs::write(path, graph.replace("dim_value: 32", "dim_value: 64")).unwrap();
    (root, raw, if no_zero { 200 } else { 12 })
}
async fn request(router: &axum::Router, path: &str, body: Value) -> (StatusCode, Vec<u8>) {
    let response = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        router.clone().oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        ),
    )
    .await
    .unwrap()
    .unwrap();
    let status = response.status();
    let bytes = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        to_bytes(response.into_body(), 1 << 20),
    )
    .await
    .unwrap()
    .unwrap();
    (status, bytes.to_vec())
}
async fn exercise(stream: bool) {
    for no_zero in [false, true] {
        let (root, raw, input_id) = package(no_zero);
        let router = app(AppState::load_with_config(
            root.path(),
            Some("sparse-native".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        let (status, bytes) = request(
            &router,
            "/tokenize",
            json!({"content":"input","add_special":false,"parse_special":false}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["tokens"],
            json!([input_id])
        );
        let (status, bytes) = request(&router, "/detokenize", json!({"tokens":[input_id]})).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["content"],
            "input"
        );
        for path in ["/completion", "/completions"] {
            for post in [false, true] {
                for empty in [false, true] {
                    if no_zero && empty {
                        continue;
                    }
                    let selected = if empty { 4 } else { 40 };
                    let text = if empty { "" } else { "forty" };
                    let mut body = json!({"prompt":[input_id],"n_predict":1,"temperature":0,"n_probs":64,"post_sampling_probs":post,"stream":stream,"return_tokens":true});
                    if empty {
                        body["logit_bias"] = json!({"4":100.0});
                    }
                    let (status, bytes) = request(&router, path, body).await;
                    assert_eq!(
                        status,
                        StatusCode::OK,
                        "no_zero={no_zero} post={post} stream={stream}: {}",
                        String::from_utf8_lossy(&bytes)
                    );
                    let values = if stream {
                        String::from_utf8(bytes.clone())
                            .unwrap()
                            .lines()
                            .filter_map(|line| line.strip_prefix("data: "))
                            .filter(|data| *data != "[DONE]")
                            .map(|data| serde_json::from_str::<Value>(data).unwrap())
                            .collect::<Vec<_>>()
                    } else {
                        vec![serde_json::from_slice::<Value>(&bytes).unwrap()]
                    };
                    assert!(!values.is_empty());
                    assert!(
                        values.iter().all(|value| value.get("error").is_none()),
                        "{values:?}"
                    );
                    assert_eq!(
                        values
                            .iter()
                            .filter_map(|value| value["content"].as_str())
                            .collect::<String>(),
                        text,
                        "{values:?}"
                    );
                    let tokens = values
                        .iter()
                        .filter_map(|value| value["tokens"].as_array())
                        .flatten()
                        .filter_map(Value::as_u64)
                        .collect::<Vec<_>>();
                    assert_eq!(tokens, vec![selected as u64], "{values:?}");
                    let reports = values
                        .iter()
                        .filter_map(|value| value["completion_probabilities"].as_array())
                        .flatten()
                        .collect::<Vec<_>>();
                    assert!(
                        !reports.is_empty(),
                        "empty pieces still publish actual probability events: {values:?}"
                    );
                    for report in reports {
                        assert_eq!(report["id"], selected);
                        assert_eq!(report["token"], text);
                        assert_eq!(report["bytes"], json!(text.as_bytes()));
                        let score = report[if post { "prob" } else { "logprob" }]
                            .as_f64()
                            .unwrap();
                        if post {
                            assert_eq!(score, 1.0);
                        } else {
                            let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                            let logsum = max
                                + raw
                                    .iter()
                                    .map(|value| ((*value as f64) - max).exp())
                                    .sum::<f64>()
                                    .ln();
                            let expected = raw[selected as usize] as f64 - logsum;
                            assert!(
                                (score - expected).abs() < 1e-4,
                                "raw physical hole63 mass must remain: {score} vs {expected}"
                            );
                        }
                        let top = report[if post { "top_probs" } else { "top_logprobs" }]
                            .as_array()
                            .unwrap();
                        assert_eq!(
                            top.len(),
                            if post {
                                1
                            } else if no_zero {
                                2
                            } else {
                                6
                            }
                        );
                        let mut ids = Vec::new();
                        for alternative in top {
                            let id = alternative["id"].as_u64().unwrap() as u32;
                            assert!(
                                if no_zero {
                                    [2, 40].contains(&id)
                                } else {
                                    [0, 1, 2, 4, 12, 40].contains(&id)
                                },
                                "fabricated hole/input-only ID: {alternative}"
                            );
                            assert!(!ids.contains(&id));
                            ids.push(id);
                            if id == 40 {
                                assert_eq!(alternative["token"], "forty");
                                assert_eq!(alternative["bytes"], json!(b"forty"));
                            }
                            if id == 4 {
                                assert_eq!(alternative["token"], "");
                                assert_eq!(alternative["bytes"], json!([]));
                            }
                        }
                        assert!(ids.contains(&selected));
                        assert!(!ids.contains(&63));
                        assert!(!ids.contains(&200));
                        if !post && !no_zero {
                            assert!(ids.contains(&4));
                        }
                    }
                }
            }
        }
    }
}
#[tokio::test]
async fn native_completion_sparse_probabilities_buffered_preserve_ids_empty_pieces_and_model_mass()
{
    exercise(false).await;
}
#[tokio::test]
async fn native_completion_sparse_probabilities_sse_preserve_ids_empty_pieces_and_model_mass() {
    exercise(true).await;
}
