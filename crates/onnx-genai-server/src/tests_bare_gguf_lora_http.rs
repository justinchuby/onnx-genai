use super::*;
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
}
mod wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/build_gguf_lora.rs"
    ));
}
fn factors() -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let a = (0..24)
        .map(|n| ((n * 7 % 17) as f32 - 8.) * 0.13)
        .collect::<Vec<_>>();
    let b = (0..24)
        .map(|n| ((n * 11 % 19) as f32 - 9.) * 0.11)
        .collect::<Vec<_>>();
    let facts = vec![
        ("general.type".into(), 8, wire::string("adapter")),
        ("adapter.type".into(), 8, wire::string("lora")),
        ("adapter.lora.alpha".into(), 6, 2f32.to_le_bytes().to_vec()),
    ];
    let tensors = vec![
        (
            "blk.0.attn_q.weight.lora_a".into(),
            0,
            vec![2, 12],
            a.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (
            "blk.0.attn_q.weight.lora_b".into(),
            0,
            vec![12, 2],
            b.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    ];
    (wire::container(&facts, &tensors), a, b)
}
fn scalar(scale: f32, a: &[f32], b: &[f32]) -> oracle::Fixture {
    let mut f = oracle::Fixture::new(12, vec![2, 4, 6]);
    let q = f.weights.get_mut("blk.0.attn_q.weight").unwrap();
    for o in 0..12 {
        for i in 0..12 {
            q[o * 12 + i] += scale * (0..2).map(|r| b[o * 2 + r] * a[r * 12 + i]).sum::<f32>();
        }
    }
    f
}
async fn call(router: axum::Router, method: &str, path: &str, body: Value) -> (StatusCode, Value) {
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
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}
fn request() -> Value {
    json!({"prompt":[1,3,2],"n_predict":2,"temperature":0,"ignore_eos":true,
        "return_tokens":true,"n_probs":7,"post_sampling_probs":false,"cache_prompt":false})
}
fn assert_scores(body: &Value, scale: f32, a: &[f32], b: &[f32]) -> Vec<f64> {
    let f = scalar(scale, a, b);
    let tokens = body["tokens"].as_array().unwrap();
    let probabilities = body["completion_probabilities"].as_array().unwrap();
    assert_eq!(tokens.len(), 2, "{body}");
    assert_eq!(probabilities.len(), 2, "{body}");
    let mut ids = vec![1usize, 3, 2];
    let mut observed = vec![0.; 14];
    for step in 0..2 {
        let reference = f.reference(&ids, 1., 1);
        let row = &reference["logits"][(ids.len() - 1) * 7..ids.len() * 7];
        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let normalizer = f64::from(maximum)
            + row
                .iter()
                .map(|x| f64::from(*x - maximum).exp())
                .sum::<f64>()
                .ln();
        let best = (0..7).max_by(|&x, &y| row[x].total_cmp(&row[y])).unwrap();
        assert_eq!(tokens[step].as_u64(), Some(best as u64), "{body}");
        let top = probabilities[step]["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 7, "full vocabulary probabilities, {body}");
        let mut seen = [false; 7];
        for value in top {
            let id = value["id"].as_u64().unwrap() as usize;
            assert!(id < 7 && !seen[id], "{body}");
            seen[id] = true;
            let actual = value["logprob"].as_f64().unwrap();
            let expected = f64::from(row[id]) - normalizer;
            assert!(
                actual.is_finite() && (actual - expected).abs() < 0.0001 * (1. + expected.abs()),
                "step={step} id={id} actual={actual} expected={expected}"
            );
            observed[step * 7 + id] = actual;
        }
        assert!(seen.into_iter().all(|v| v));
        ids.push(best);
    }
    observed
}
#[tokio::test]
async fn original_f32_gguf_startup_external_lora_is_visible_and_executes_http_defaults() {
    let root = tempfile::tempdir().unwrap();
    let external = tempfile::tempdir().unwrap();
    let base = root.path().join("original.gguf");
    let adapter = external.path().join("factor.gguf");
    let source = oracle::Fixture::new(12, vec![2, 4, 6]).bare_container();
    let (factor_bytes, a, b) = factors();
    std::fs::write(&base, &source).unwrap();
    std::fs::write(&adapter, &factor_bytes).unwrap();
    let state = AppState::load_with_config(
        &base,
        Some("bare-lora".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                startup_lora: vec![onnx_genai_engine::StartupLoraAdapter {
                    path: adapter.clone(),
                    scale: 1.,
                }],
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let handle = state.registry.lookup_loaded("bare-lora").unwrap().unwrap();
    assert!(
        handle
            .prepared_model
            .as_ref()
            .unwrap()
            .inference_metadata()
            .unwrap()
            .adapters
            .is_none(),
        "external factors must not become portable package metadata"
    );
    let router = app(state);
    let (status, catalogue) = call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{catalogue}");
    assert_eq!(catalogue.as_array().unwrap().len(), 1);
    assert_eq!(catalogue[0]["id"], 0);
    assert_eq!(catalogue[0]["scale"], 1.);
    assert_eq!(
        std::path::Path::new(catalogue[0]["path"].as_str().unwrap()),
        adapter.canonicalize().unwrap().as_path(),
        "HTTP catalogue must expose the real admitted external factor source"
    );
    let (status, enabled) = call(router.clone(), "POST", "/completion", request()).await;
    assert_eq!(status, StatusCode::OK, "{enabled}");
    let enabled_scores = assert_scores(&enabled, 1., &a, &b);
    let (status, body) = call(router.clone(), "POST", "/lora-adapters", json!([])).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, off) = call(router.clone(), "POST", "/completion", request()).await;
    assert_eq!(status, StatusCode::OK, "{off}");
    let off_scores = assert_scores(&off, 0., &a, &b);
    assert!(
        enabled_scores
            .iter()
            .zip(&off_scores)
            .any(|(x, y)| (x - y).abs() > 0.0001 * (1. + y.abs())),
        "nondegenerate real factor effect"
    );
    let mut override_request = request();
    override_request["lora"] = json!([{"id":0,"scale":1.}]);
    let (status, overridden) = call(router.clone(), "POST", "/completion", override_request).await;
    assert_eq!(status, StatusCode::OK, "{overridden}");
    assert_scores(&overridden, 1., &a, &b);
    let (_, catalogue) = call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
    assert_eq!(
        catalogue[0]["scale"], 0.,
        "per-request override cannot mutate defaults"
    );
    let (status, error) = call(
        router.clone(),
        "POST",
        "/lora-adapters",
        json!([{"id":99,"scale":1.}]),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    let (status, retry) = call(router.clone(), "POST", "/completion", request()).await;
    assert_eq!(status, StatusCode::OK, "{retry}");
    assert_scores(&retry, 0., &a, &b);
    let (status, body) = call(
        router.clone(),
        "POST",
        "/lora-adapters",
        json!([{"id":0,"scale":1.}]),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, retry) = call(router.clone(), "POST", "/completion", request()).await;
    assert_eq!(status, StatusCode::OK, "{retry}");
    assert_scores(&retry, 1., &a, &b);
    let stopping = handle.engine.clone();
    tokio::task::spawn_blocking(move || stopping.shutdown())
        .await
        .unwrap();
    drop(router);
    assert_eq!(std::fs::read(base).unwrap(), source);
    assert_eq!(std::fs::read(adapter).unwrap(), factor_bytes);
}
