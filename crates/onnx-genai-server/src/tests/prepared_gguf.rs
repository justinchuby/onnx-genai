//! Actual bare-file Native CPU owner-thread and HTTP acceptance.
use super::*;
use onnx_genai_engine::{ResourceLimit, ResourceLimits};
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
    impl Fixture {
        pub fn bare_container_overriding_fact(
            &self,
            key: &str,
            kind: u32,
            value: Vec<u8>,
        ) -> Vec<u8> {
            let mut facts = self.bare_facts(128);
            let row = facts.iter_mut().find(|row| row.0 == key).unwrap();
            *row = (key.into(), kind, value);
            wire::container(&facts, &self.wire)
        }
    }
}
pub(crate) fn config() -> ServerConfig {
    ServerConfig {
        enable_admin_endpoints: true,
        parallel: ParallelWorkerCount::ONE,
        engine_config: EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            limits: ResourceLimits {
                vram_limit: ResourceLimit::Bytes(128 * 1024 * 1024),
                host_ram_limit: ResourceLimit::Bytes(256 * 1024 * 1024),
                disk_spill_limit: None,
                os_memory_reserve: None,
            },
            ..Default::default()
        },
        ..Default::default()
    }
}
pub(crate) fn source_bytes() -> Vec<u8> {
    oracle::Fixture::new(12, vec![2, 4, 6]).bare_container()
}
async fn post(router: axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    (status, json_body(response).await)
}
#[tokio::test]
async fn bare_gguf_lazy_model_load_tokenize_complete_and_stream_use_real_native_weights() {
    let mut fixture = oracle::Fixture::with_vocab(12, vec![2, 4, 6], 13);
    fixture
        .weights
        .get_mut("output.weight")
        .unwrap()
        .truncate(7 * fixture.hidden);
    let values = &fixture.weights["output.weight"];
    let output = fixture
        .wire
        .iter_mut()
        .find(|row| row.0 == "output.weight")
        .unwrap();
    output.2[0] = 7;
    output.3 = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let tokenizer = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":6,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5,"[EOS]":6,"only":12},"unk_token":"[UNK]"}}).to_string();
    let mut encoded = (tokenizer.len() as u64).to_le_bytes().to_vec();
    encoded.extend(tokenizer.as_bytes());
    let original = fixture.bare_container_overriding_fact("tokenizer.huggingface.json", 8, encoded);
    let source = tempfile::tempdir().unwrap();

    let path = source.path().join("arbitrary-name");
    std::fs::write(&path, &original).unwrap();
    let state = AppState::load_from_specs(
        vec![ModelSpec {
            preset: None,
            id: "bare".into(),
            path: path.clone().into(),
            package_variant: None,
            eager: false,
            warmup: false,
            pinned: false,
        }],
        config(),
    )
    .unwrap();
    let router = app(state);
    let (status, body) = post(router.clone(), "/models/load", json!({"model":"bare"})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = post(
        router.clone(),
        "/tokenize",
        json!({"model":"bare","content":"only c b","add_special":false}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["tokens"], json!([12, 3, 2]));
    let expected = fixture.reference(&[12, 3, 2], 1.0, 1);
    let row = &expected["logits"][2 * 7..];
    let selected = row
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let request = json!({"model":"bare","prompt":[12,3,2],"n_predict":1,"temperature":0,"ignore_eos":true,"return_tokens":true,"n_probs":7});
    let (status, body) = post(router.clone(), "/completion", request.clone()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["tokens"], json!([selected]));
    let probabilities = &body["completion_probabilities"][0];
    assert_eq!(probabilities["id"], selected);
    let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = row
        .iter()
        .map(|v| f64::from(*v - maximum).exp())
        .sum::<f64>()
        .ln()
        + f64::from(maximum);
    let expected_logprob = f64::from(row[selected]) - log_sum;
    assert!(
        (probabilities["logprob"].as_f64().unwrap() - expected_logprob).abs() < 0.0002,
        "{body}"
    );
    let spellings = ["[UNK]", "a", "b", "c", "d", "e", "[EOS]"];
    let top = probabilities["top_logprobs"].as_array().unwrap();
    assert_eq!(top.len(), 7, "{body}");
    let mut ids = Vec::new();
    for item in top {
        let id = item["id"].as_u64().unwrap() as usize;
        ids.push(id);
        assert_eq!(item["bytes"], json!(spellings[id].as_bytes()), "{body}");
    }
    ids.sort_unstable();
    assert_eq!(ids, (0..7).collect::<Vec<_>>());
    let mut streaming = request;
    streaming["stream"] = json!(true);
    let response = router
        .clone()
        .oneshot(
            Request::post("/completion")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(streaming.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.contains("data:"), "{text}");
    assert!(text.contains("\"stop\":true"), "{text}");
    let mut streamed_probabilities = 0;
    for line in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
        if line == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(line).unwrap();
        if let Some(rows) = chunk["completion_probabilities"].as_array() {
            for row in rows {
                for item in row["top_logprobs"].as_array().unwrap() {
                    let id = item["id"].as_u64().unwrap() as usize;
                    assert!(id < 7, "{text}");
                    assert_eq!(item["bytes"], json!(spellings[id].as_bytes()), "{text}");
                }
                streamed_probabilities += 1;
            }
        }
    }
    assert!(streamed_probabilities > 0, "{text}");
    let (status,body)=post(router,"/v1/chat/completions",json!({"model":"bare","messages":[{"role":"user","content":"only c b"}],"max_tokens":1,"temperature":0,"ignore_eos":true})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(std::fs::read(&path).unwrap(), original);
    assert_eq!(
        std::fs::read_dir(source.path()).unwrap().count(),
        1,
        "no graph/tokenizer/weight copies installed beside the read-only source"
    );
}

#[tokio::test]
async fn bare_gguf_http_real_host_refusal_leaves_no_model_and_corrected_authority_retries() {
    let source = tempfile::tempdir().unwrap();

    let path = source.path().join("model.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let spec = ModelSpec {
        preset: None,
        id: "bare".into(),
        path: path.clone().into(),
        package_variant: None,
        eager: false,
        warmup: false,
        pinned: false,
    };
    let mut policy = config();
    policy.engine_config.limits.host_ram_limit = ResourceLimit::Bytes(1);
    let state = AppState::load_from_specs(vec![spec.clone()], policy).unwrap();
    let router = app(state.clone());
    let (status, body) = post(router, "/models/load", json!({"model":"bare"})).await;
    assert!(!status.is_success(), "{body}");
    assert!(
        body.to_string().contains("Host") || body.to_string().contains("host"),
        "{body}"
    );
    assert!(state.registry.lookup_loaded("bare").unwrap().is_none());
    let state = AppState::load_from_specs(vec![spec], config()).unwrap();
    let (status, body) = post(app(state), "/models/load", json!({"model":"bare"})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn bare_gguf_native_worker_factory_retains_prepared_source_after_path_replacement() {
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let source = tempfile::tempdir().unwrap();

    let path = source.path().join("model.gguf");
    std::fs::write(&path, fixture.bare_container()).unwrap();
    let mut policy = config();
    policy.parallel = ParallelWorkerCount::new(2).unwrap();
    let state = AppState::load_with_config(&path, Some("bare-workers".into()), policy).unwrap();
    let router = app(state);
    let replacement = source.path().join("replacement");
    std::fs::write(&replacement, b"a different unregistered pathname payload").unwrap();
    std::fs::rename(replacement, &path).unwrap();
    let expected = fixture.reference(&[1, 3, 2], 1.0, 1);
    let row = &expected["logits"][2 * fixture.vocab..];
    let token = row
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let request = |slot| json!({"prompt":[1,3,2],"n_predict":1,"temperature":0,"ignore_eos":true,"return_tokens":true,"id_slot":slot});
    let (first, second) = tokio::join!(
        post(router.clone(), "/completion", request(0)),
        post(router, "/completion", request(1))
    );
    for (status, value) in [first, second] {
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["tokens"], json!([token]));
    }
}

#[tokio::test]
async fn bare_gguf_typed_context_rejects_oversized_preset_and_keeps_healthy_owner() {
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("model.gguf");
    std::fs::write(&path, source_bytes()).unwrap();
    let make_spec = |id: &str, context| ModelSpec {
        preset: Some(crate::ModelPresetRuntime {
            context: Some(context),
            ..Default::default()
        }),
        id: id.into(),
        path: path.clone().into(),
        package_variant: None,
        eager: false,
        warmup: false,
        pinned: false,
    };
    let state = AppState::load_from_specs(
        vec![make_spec("oversized", 129), make_spec("healthy", 64)],
        config(),
    )
    .unwrap();
    let router = app(state.clone());
    let (status, body) = post(router.clone(), "/models/load", json!({"model":"oversized"})).await;
    assert!(!status.is_success(), "{body}");
    assert!(
        body.to_string().contains("exceeds") && body.to_string().contains("128"),
        "{body}"
    );
    assert!(state.registry.lookup_loaded("oversized").unwrap().is_none());
    let (status, body) = post(router.clone(), "/models/load", json!({"model":"healthy"})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let owner = state.registry.lookup_loaded("healthy").unwrap().unwrap();
    assert_eq!(
        owner.model_max_context,
        Some(64),
        "valid preset narrows the declared model bound"
    );
    for _ in 0..2 {
        let (status, body) = post(
            router.clone(),
            "/completion",
            json!({
                "model":"healthy", "prompt":[1,3,2], "n_predict":1,
                "temperature":0, "ignore_eos":true, "return_tokens":true
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["tokens"].as_array().unwrap().len(), 1);
        assert!(Arc::ptr_eq(
            &owner,
            &state.registry.lookup_loaded("healthy").unwrap().unwrap()
        ));
    }
}
