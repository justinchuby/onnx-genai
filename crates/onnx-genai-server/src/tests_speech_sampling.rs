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
        let sample = sole_sample(&sampled_wav(sampled_json(router.clone(), "/tts", body).await).await);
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
    let half_seed = half_seed.expect("seed must affect actual categorical selection, not force greedy output");
    for _ in 0..4 {
        for (seed, expected) in [(zero_seed, 0), (half_seed, 16384)] {
            let mut body = base.clone();
            body["seed"] = json!(seed);
            assert_eq!(sole_sample(&sampled_wav(sampled_json(router.clone(), "/tts", body).await).await), expected);
        }
    }
    for (field, value) in [("temperature", json!(0)), ("top_k", json!(1)), ("top_p", json!(0.5))] {
        let mut body = base.clone();
        body["seed"] = json!(half_seed);
        body[field] = value;
        // Logits2 vs1.5: zero temperature/top-k1 select token0; its softmax
        // mass exceeds0.5, so top-p0.5 independently leaves that same token.
        assert_eq!(sole_sample(&sampled_wav(sampled_json(router.clone(), "/tts", body).await).await), 0, "{field} must change token choice before the real codec");
    }
}
