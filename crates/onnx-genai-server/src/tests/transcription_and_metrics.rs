use super::*;

mod ctc_transcription {
    use super::*;
    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_ctc")
    }
    fn wav(negate: bool) -> Vec<u8> {
        let samples = [-0.5, -0.5, 0.125, -0.5, 0.0, 0.5, 0.5, 0.125, 0.5]
            .map(|v| if negate { -v } else { v });
        onnx_genai_preprocess::audio::encode_wav_pcm16(&samples, 8000, 1).unwrap()
    }
    fn router(config: ServerConfig) -> axum::Router {
        app(AppState::load_with_config(&root(), Some("ctc".into()), config).unwrap())
    }
    async fn send(
        router: axum::Router,
        path: &str,
        bytes: &[u8],
        fields: &[(&str, &str)],
    ) -> (StatusCode, String) {
        let boundary = "nxrt-ctc-test";
        let mut body = Vec::new();
        for (field, value) in fields {
            body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"\r\n\r\n{value}\r\n").as_bytes());
        }
        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
        body.extend_from_slice(bytes);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header(
                        header::CONTENT_TYPE,
                        format!("multipart/form-data; boundary={boundary}"),
                    )
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8(body.to_vec()).unwrap())
    }
    async fn post(
        router: axum::Router,
        path: &str,
        bytes: &[u8],
        format: &str,
        extra: Option<(&str, &str)>,
    ) -> (StatusCode, String) {
        let mut fields = vec![("model", "ctc"), ("response_format", format)];
        if let Some(extra) = extra {
            fields.push(extra);
        }
        send(router, path, bytes, &fields).await
    }
    fn transcript_events(body: &str) -> Vec<Value> {
        let values = body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .collect::<Vec<_>>();
        assert_eq!(values.last(), Some(&"[DONE]"), "{body}");
        values[..values.len() - 1]
            .iter()
            .map(|value| serde_json::from_str(value).unwrap())
            .collect()
    }
    #[tokio::test]
    async fn authored_generative_transcription_conditions_native_inference_and_projects_sse() {
        let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_projected");
        let router = app(AppState::load_with_config(
            &model,
            Some("speech".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let bytes = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 256], 8000, 1).unwrap();
        for (extra, expected, tokens) in [
            (None, "world", 2),
            (Some(("language", "en")), "world", 2),
            (Some(("language", "zh")), "hello", 3),
            (Some(("prompt", "tok31")), "hello", 3),
        ] {
            let mut fields = vec![("model", "speech")];
            if let Some(extra) = extra {
                fields.push(extra);
            }
            let (status, body) =
                send(router.clone(), "/v1/audio/transcriptions", &bytes, &fields).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let expected_json: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(expected_json["text"], expected);
            assert_eq!(expected_json["usage"]["input_tokens"], tokens);
            assert_eq!(expected_json["usage"]["output_tokens"], 3);
            fields.push(("stream", "true"));
            let (status, body) =
                send(router.clone(), "/v1/audio/transcriptions", &bytes, &fields).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let events = transcript_events(&body);
            assert_eq!(events.last().unwrap(), &expected_json);
            let deltas = events
                .iter()
                .filter_map(|event| event["delta"].as_str())
                .collect::<String>();
            assert_eq!(deltas, expected);
            assert!(!body.contains("tok16") && !body.contains("tok17"), "{body}");
        }
        let (status, body) = send(
            router,
            "/v1/audio/transcriptions",
            &bytes,
            &[
                ("model", "speech"),
                ("language", "unknown"),
                ("stream", "true"),
            ],
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body.contains("language") && !body.contains("data:"),
            "{body}"
        );
    }
    #[tokio::test]
    async fn generative_transcription_requires_declared_prompting_and_respects_prompt_budgets() {
        let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_projected");
        let bytes = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 256], 8000, 1).unwrap();
        let scratch = tempfile::tempdir().unwrap();
        for name in [
            "inference_metadata.yaml",
            "tokenizer.json",
            "model.onnx.textproto",
        ] {
            std::fs::copy(source.join(name), scratch.path().join(name)).unwrap();
        }
        let absent = app(AppState::load_with_config(
            scratch.path(),
            Some("speech".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let (status, body) = send(
            absent,
            "/v1/audio/transcriptions",
            &bytes,
            &[("model", "speech")],
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
        assert!(body.contains("transcription_config.json"), "{body}");
        for config in [
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_transcription_input_tokens: std::num::NonZeroUsize::new(1).unwrap(),
                ..Default::default()
            },
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_transcription_prompt_bytes: std::num::NonZeroUsize::new(2).unwrap(),
                ..Default::default()
            },
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_transcription_template_operations: std::num::NonZeroU64::new(1).unwrap(),
                ..Default::default()
            },
        ] {
            let router =
                app(AppState::load_with_config(&source, Some("speech".into()), config).unwrap());
            let (status, body) = send(
                router,
                "/v1/audio/transcriptions",
                &bytes,
                &[("model", "speech"), ("stream", "true")],
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(!body.contains("data:"), "{body}");
        }
    }
    #[tokio::test]
    async fn audio_chat_uses_normal_chat_templates_and_declared_single_turn_conditioning() {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_projected");
        let scratch = tempfile::tempdir().unwrap();
        for name in [
            "inference_metadata.yaml",
            "tokenizer.json",
            "model.onnx.textproto",
        ] {
            std::fs::copy(source.join(name), scratch.path().join(name)).unwrap();
        }
        let mut config: Value =
            serde_json::from_slice(&std::fs::read(source.join("tokenizer_config.json")).unwrap())
                .unwrap();
        config["chat_template"] = json!("tok31 dog");
        std::fs::write(
            scratch.path().join("tokenizer_config.json"),
            config.to_string(),
        )
        .unwrap();
        let audio = STANDARD
            .encode(onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 256], 8000, 1).unwrap());
        for (directory, normal) in [(scratch.path(), true), (source.as_path(), false)] {
            let router = app(AppState::load_with_config(
                directory,
                Some("speech".into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    ..Default::default()
                },
            )
            .unwrap());
            let mut messages = vec![
                json!({"role":"user","content":[{"type":"text","text":"tok31"},{"type":"input_audio","input_audio":{"format":"wav","data":audio}}]}),
            ];
            if normal {
                messages.insert(
                    0,
                    json!({"role":"system","content":"keep this role history"}),
                );
            }
            let request =
                json!({"model":"speech","messages":messages,"max_tokens":3,"temperature":0.0});
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(request.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let result = json_body(response).await;
            assert_eq!(status, StatusCode::OK, "{result}");
            assert_eq!(result["choices"][0]["message"]["content"], "hello");
            let props = json_body(
                router
                    .oneshot(
                        Request::builder()
                            .uri("/props")
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap(),
            )
            .await;
            assert_eq!(
                props["nxrt_capabilities"]["generative_transcription"],
                !normal
            );
        }
    }
    #[tokio::test]
    async fn authored_feature_transcription_matches_encoded_native_workflow() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows");
        let encoded = app(AppState::load_with_config(
            &fixtures.join("transcription_tokens"),
            Some("speech".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let features = app(AppState::load_with_config(
            &fixtures.join("transcription_features"),
            Some("speech".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for (amplitude, expected_text) in [(0.0, "world"), (0.5, "hello")] {
            let values = (0..512)
                .map(|i| amplitude * (i as f32 * 0.23).sin())
                .collect::<Vec<_>>();
            let bytes = onnx_genai_preprocess::audio::encode_wav_f32(&values, 16000, 1).unwrap();
            let mut results = Vec::new();
            for router in [&encoded, &features] {
                let (status, body) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &bytes,
                    &[("model", "speech")],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{body}");
                let result: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(result["text"], expected_text);
                let (status, body) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &bytes,
                    &[("model", "speech"), ("stream", "true")],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{body}");
                assert_eq!(transcript_events(&body).last().unwrap(), &result);
                results.push(result);
            }
            assert_eq!(results[0], results[1]);
        }
    }
    #[tokio::test]
    async fn generative_waveform_transcription_executes_without_a_mel_output_contract() {
        let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_tokens");
        let package = tempfile::tempdir().unwrap();
        let mut metadata: Value =
            serde_json::from_slice(&std::fs::read(source.join("inference_metadata.yaml")).unwrap())
                .unwrap();
        metadata["preprocessing"]["audio"]["transforms"]
            .as_array_mut()
            .unwrap()
            .pop();
        metadata["preprocessing"]["audio"]["outputs"][0]["source"] = json!("padded");
        metadata["preprocessing"]["audio"]["outputs"][0]["content"] = json!("waveform");
        fn shape(value: &mut Value) {
            match value {
                Value::Object(map) => {
                    for (key, value) in map {
                        if key == "shape" && *value == json!([1, 7, 4]) {
                            *value = json!([1, 256]);
                        } else {
                            shape(value);
                        }
                    }
                }
                Value::Array(items) => {
                    for value in items {
                        shape(value);
                    }
                }
                _ => {}
            }
        }
        shape(&mut metadata);
        std::fs::write(
            package.path().join("inference_metadata.yaml"),
            serde_json::to_vec(&metadata).unwrap(),
        )
        .unwrap();
        std::fs::copy(
            source.join("tokenizer.json"),
            package.path().join("tokenizer.json"),
        )
        .unwrap();
        std::fs::copy(
            source.join("transcription_config.json"),
            package.path().join("transcription_config.json"),
        )
        .unwrap();
        let head = std::fs::read_to_string(source.join("model.onnx.textproto"))
            .unwrap()
            .replace(
                "dim { dim_value: 7 } dim { dim_value: 4 }",
                "dim { dim_value: 256 }",
            )
            .replace("float_data: -9", "float_data: 0.1");
        std::fs::write(package.path().join("model.onnx.textproto"), head).unwrap();
        let router = app(AppState::load_with_config(
            package.path(),
            Some("wave-speech".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for (sample, expected) in [(0.0, "world"), (0.5, "hello")] {
            let recording =
                onnx_genai_preprocess::audio::encode_wav_pcm16(&[sample; 256], 8000, 1).unwrap();
            let (status, body) = send(
                router.clone(),
                "/v1/audio/transcriptions",
                &recording,
                &[("model", "wave-speech")],
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let value: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(value["text"], expected);
        }
    }
    #[tokio::test]
    async fn codec_matrix_executes_native_transcription_and_streaming() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/audio/codec-matrix");
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(fixtures.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest["cases"].as_array().unwrap().len(), 17);
        for (name, directory) in [
            ("ctc", "transcription_ctc"),
            ("speech", "transcription_tokens"),
        ] {
            let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/onnx_genai_workflows")
                .join(directory);
            let router = app(AppState::load_with_config(
                &model,
                Some(name.into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    ..Default::default()
                },
            )
            .unwrap());
            let mut unsupported =
                onnx_genai_preprocess::audio::encode_wav_pcm16(&[0.5; 8], 8000, 1).unwrap();
            unsupported[20..22].copy_from_slice(&0xffff_u16.to_le_bytes());
            let (status, error) = send(
                router.clone(),
                "/v1/audio/transcriptions",
                &unsupported,
                &[("model", name)],
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(error.contains("codec"), "{error}");
            for opus in ["celt-1.ogg", "hybrid-2.ogg", "celt-1.webm", "hybrid-2.webm"] {
                let bytes = std::fs::read(fixtures.join(format!("../opus/{opus}"))).unwrap();
                let (status, body) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &bytes,
                    &[("model", name)],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{name}/{opus}: {body}");
                let body: Value = serde_json::from_str(&body).unwrap();
                assert!(body["text"].is_string(), "{name}/{opus}: {body}");
                let fixture_name = opus.rsplit_once('.').unwrap().0;
                let channels = if fixture_name.ends_with("-1") { 1 } else { 2 };
                let reference =
                    std::fs::read(fixtures.join(format!("../opus/{fixture_name}.reference.f32")))
                        .unwrap()
                        .chunks_exact(4)
                        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                        .collect::<Vec<_>>();
                let mono = reference
                    .chunks_exact(channels)
                    .map(|frame| {
                        (frame.iter().map(|sample| f64::from(*sample)).sum::<f64>()
                            / channels as f64) as f32
                    })
                    .collect::<Vec<_>>();
                let wav = onnx_genai_preprocess::audio::encode_wav_f32(&mono, 48000, 1).unwrap();
                let (status, expected) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &wav,
                    &[("model", name)],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "reference/{opus}: {expected}");
                let expected: Value = serde_json::from_str(&expected).unwrap();
                assert_eq!(
                    body, expected,
                    "{name}/{opus}: independent PCM transcription"
                );
                let (status, events) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &bytes,
                    &[("model", name), ("stream", "true")],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{name}/{opus}: {events}");
                assert_eq!(
                    transcript_events(&events).last().unwrap(),
                    &expected,
                    "{name}/{opus}: streamed independent PCM transcription"
                );
            }
            for case in manifest["cases"].as_array().unwrap() {
                let file = case["file"].as_str().unwrap();
                let bytes = std::fs::read(fixtures.join(file)).unwrap();
                let decoded = onnx_genai_preprocess::audio::decode_audio(
                    &bytes,
                    onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
                )
                .unwrap();
                if name == "speech" {
                    use base64::{Engine as _, engine::general_purpose::STANDARD};
                    let request = json!({"model":name,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":STANDARD.encode(&bytes),"format":file}}]}],"max_tokens":2,"temperature":0.0});
                    let response = router
                        .clone()
                        .oneshot(
                            Request::builder()
                                .method("POST")
                                .uri("/v1/chat/completions")
                                .header(header::CONTENT_TYPE, "application/json")
                                .body(Body::from(request.to_string()))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    let status = response.status();
                    let result = json_body(response).await;
                    assert_eq!(status, StatusCode::OK, "chat/{file}: {result}");
                    assert!(
                        result["choices"][0]["message"]["content"].is_string(),
                        "{result}"
                    );
                }
                let reference = onnx_genai_preprocess::audio::encode_wav_f32(
                    &decoded.samples,
                    decoded.sample_rate,
                    1,
                )
                .unwrap();
                let (status, body) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &reference,
                    &[("model", name)],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{name}/{file}: {body}");
                let expected: Value = serde_json::from_str(&body).unwrap();
                let (status, body) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &bytes,
                    &[("model", name)],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{name}/{file}: {body}");
                assert_eq!(
                    serde_json::from_str::<Value>(&body).unwrap(),
                    expected,
                    "{name}/{file}"
                );
                let (status, body) = send(
                    router.clone(),
                    "/v1/audio/transcriptions",
                    &bytes,
                    &[("model", name), ("stream", "true")],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{name}/{file}: {body}");
                assert_eq!(
                    transcript_events(&body).last().unwrap(),
                    &expected,
                    "{name}/{file}"
                );
            }
        }
    }
    #[tokio::test]
    async fn mp3_transcription_executes_both_native_speech_paths_and_recovers_after_bad_audio() {
        let mp3 = include_bytes!("../../../../tests/fixtures/audio/stereo-tone.mp3");
        let decoded = onnx_genai_preprocess::audio::decode_audio(
            mp3,
            onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
        )
        .unwrap();
        let equivalent = onnx_genai_preprocess::audio::encode_wav_pcm16(
            &decoded.samples,
            decoded.sample_rate,
            1,
        )
        .unwrap();
        for (name, directory) in [
            ("ctc", "transcription_ctc"),
            ("speech", "transcription_tokens"),
        ] {
            let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/onnx_genai_workflows")
                .join(directory);
            let router = app(AppState::load_with_config(
                &model,
                Some(name.into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    ..Default::default()
                },
            )
            .unwrap());
            let (status, error) = send(
                router.clone(),
                "/audio/transcriptions",
                b"ID3bad",
                &[("model", name)],
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(error.contains("audio"), "{error}");
            let (status, wav) = send(
                router.clone(),
                "/audio/transcriptions",
                &equivalent,
                &[("model", name)],
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{wav}");
            let expected: Value = serde_json::from_str(&wav).unwrap();
            assert!(!expected["text"].as_str().unwrap().is_empty(), "{expected}");
            for path in ["/audio/transcriptions", "/v1/audio/transcriptions"] {
                // Deliberately retains the helper's .wav filename: bytes own format detection.
                let (status, body) = send(router.clone(), path, mp3, &[("model", name)]).await;
                assert_eq!(status, StatusCode::OK, "{body}");
                let actual: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(actual, expected);
            }
            let (status, body) = send(
                router.clone(),
                "/v1/audio/transcriptions",
                mp3,
                &[("model", name), ("stream", "true")],
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert_eq!(transcript_events(&body).last().unwrap(), &expected);
            if name == "speech" {
                use base64::{Engine as _, engine::general_purpose::STANDARD};
                let body = json!({"model":name,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":STANDARD.encode(mp3),"format":"mp3"}}]}],"max_tokens":2,"temperature":0.0});
                let response = router
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/chat/completions")
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let result = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{result}");
                assert_eq!(result["choices"][0]["message"]["content"], "hello");
            }
        }
    }
    #[tokio::test]
    async fn ctc_http_transcription_is_native_audio_dependent_and_supports_both_aliases() {
        let router = router(Default::default());
        for path in ["/v1/audio/transcriptions", "/audio/transcriptions"] {
            for (negate, expected) in [(false, "bb aa"), (true, "aa bb")] {
                let (status, body) = post(router.clone(), path, &wav(negate), "json", None).await;
                assert_eq!(status, StatusCode::OK, "{body}");
                let value: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(value["type"], "transcript.text.done");
                assert_eq!(value["text"], expected);
                assert_eq!(
                    value["usage"],
                    json!({"type":"tokens","input_tokens":9,"output_tokens":5,"total_tokens":14,"input_tokens_details":{"cached_tokens":0,"audio_frames":9}})
                );
                let (status, text) = post(router.clone(), path, &wav(negate), "text", None).await;
                assert_eq!(status, StatusCode::OK, "{text}");
                assert_eq!(text, expected);
            }
        }
        let response = router
            .oneshot(
                Request::builder()
                    .uri("/props")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let props = json_body(response).await;
        assert_eq!(props["nxrt_capabilities"]["frame_transcription"], true);
    }
    #[tokio::test]
    async fn ctc_http_rejects_bad_audio_conditioning_and_resource_limits_without_poisoning_model() {
        let router = router(Default::default());
        for (bytes, format, extra, diagnostic) in [
            (vec![0, 1, 2], "json", None, "audio"),
            (wav(false), "verbose_json", None, "response_format"),
            (wav(false), "json", Some(("language", "en")), "conditioning"),
            (
                wav(false),
                "json",
                Some(("prompt", "names")),
                "conditioning",
            ),
        ] {
            let (status, body) = post(
                router.clone(),
                "/v1/audio/transcriptions",
                &bytes,
                format,
                extra,
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(body.contains(diagnostic), "{body}");
        }
        let (status, body) = post(
            router,
            "/v1/audio/transcriptions",
            &wav(false),
            "json",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        for config in [
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_transcription_frames: std::num::NonZeroUsize::new(8).unwrap(),
                ..Default::default()
            },
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_transcription_text_bytes: std::num::NonZeroUsize::new(1).unwrap(),
                ..Default::default()
            },
        ] {
            let (status, body) = post(
                self::router(config),
                "/v1/audio/transcriptions",
                &wav(false),
                "json",
                None,
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(body.contains("shorten the audio"), "{body}");
        }
    }
    #[tokio::test]
    async fn ctc_transcription_streams_typed_events_and_honors_per_request_output_limits() {
        let router = router(Default::default());
        for path in ["/v1/audio/transcriptions", "/audio/transcriptions"] {
            for budget in [1, 8] {
                let maximum = budget.to_string();
                let (status, body) = send(
                    router.clone(),
                    path,
                    &wav(false),
                    &[
                        ("model", "ctc"),
                        ("stream", "true"),
                        ("max_tokens", &maximum),
                    ],
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{body}");
                let events = transcript_events(&body);
                assert!(events.len() > 1, "{body}");
                let final_event = events.last().unwrap();
                assert_eq!(final_event["type"], "transcript.text.done");
                let text = events[..events.len() - 1]
                    .iter()
                    .map(|event| {
                        assert_eq!(event["type"], "transcript.text.delta");
                        event["delta"].as_str().unwrap()
                    })
                    .collect::<String>();
                assert_eq!(final_event["text"], text);
                assert_eq!(text, if budget == 1 { "b" } else { "bb aa" });
                assert_eq!(final_event["usage"]["input_tokens"], 9);
                let count = final_event["usage"]["output_tokens"].as_u64().unwrap();
                assert!(count > 0 && count <= budget);
            }
        }
        let (status, body) = post(
            self::router(ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_output_tokens: 1,
                ..Default::default()
            }),
            "/v1/audio/transcriptions",
            &wav(false),
            "json",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let value: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["text"], "b");
        assert_eq!(value["usage"]["output_tokens"], 1);
        for (field, value) in [
            ("max_tokens", "0"),
            ("max_tokens", "oops"),
            ("max_tokens", "99999"),
            ("stream", "oops"),
        ] {
            let (status, body) = post(
                router.clone(),
                "/v1/audio/transcriptions",
                &wav(false),
                "json",
                Some((field, value)),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(body.contains(field), "{body}");
        }
        let (status, body) = post(
            router,
            "/v1/audio/transcriptions",
            &wav(false),
            "text",
            Some(("stream", "true")),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    }
    #[tokio::test]
    async fn generative_transcription_uses_typed_buffered_and_live_stream_responses() {
        let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_tokens");
        let router = app(AppState::load_with_config(
            &model,
            Some("speech".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let (status, buffered) = send(
            router.clone(),
            "/v1/audio/transcriptions",
            &wav(false),
            &[("model", "speech"), ("max_tokens", "2")],
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{buffered}");
        let buffered: Value = serde_json::from_str(&buffered).unwrap();
        assert_eq!(buffered["type"], "transcript.text.done");
        assert!(buffered["usage"]["input_tokens"].as_u64().unwrap() > 0);
        assert!(buffered["usage"]["output_tokens"].as_u64().unwrap() <= 2);
        assert_eq!(buffered["text"], "hello");
        let silence = onnx_genai_preprocess::audio::encode_wav_pcm16(&[0.0; 9], 8000, 1).unwrap();
        let (status, silent) = send(
            router.clone(),
            "/v1/audio/transcriptions",
            &silence,
            &[("model", "speech"), ("max_tokens", "2")],
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{silent}");
        let silent: Value = serde_json::from_str(&silent).unwrap();
        assert_eq!(silent["text"], "world");
        let (status, rejected) = send(
            router.clone(),
            "/v1/audio/transcriptions",
            &wav(false),
            &[("model", "speech"), ("prompt", "names")],
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{rejected}");
        assert!(rejected.contains("prompt conditioning"), "{rejected}");
        let (status, stream) = send(
            router,
            "/audio/transcriptions",
            &wav(false),
            &[("model", "speech"), ("max_tokens", "2"), ("stream", "true")],
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{stream}");
        let events = transcript_events(&stream);
        let final_event = events.last().unwrap();
        assert_eq!(final_event["type"], "transcript.text.done");
        assert_eq!(final_event["text"], buffered["text"]);
        let text = events[..events.len() - 1]
            .iter()
            .map(|event| {
                assert_eq!(event["type"], "transcript.text.delta");
                event["delta"].as_str().unwrap()
            })
            .collect::<String>();
        assert_eq!(final_event["text"], text);
    }
}

/// Uses the existing worker gate only to establish actual admission order.
/// Both HTTP requests and all provider work execute the production route.
#[cfg(feature = "metrics")]
mod metrics_batch_contract {
    use super::*;
    #[tokio::test]
    async fn actual_reference_co_batch_reports_real_forwards_and_active_slots() {
        let root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm-batched");
        let config = ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
                ..Default::default()
            },
            max_batch: Some(2),
            ..Default::default()
        };
        let metrics = Arc::clone(&config.execution_metrics);
        let state =
            AppState::load_with_config(&root, Some("metrics-fixture".into()), config).unwrap();
        let driver = state
            .registry
            .lookup_loaded("")
            .unwrap()
            .unwrap()
            .engine
            .clone();
        assert!(
            driver.batching().supported,
            "the real model must have a batchable ABI"
        );
        assert_eq!(driver.batching().effective_max_batch, 2);
        let router = app(state);
        let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release, release_rx) = std::sync::mpsc::sync_channel(1);
        let sender = driver.workers.primary_sender().unwrap();
        sender
            .send(DriverCommand::Block {
                entered,
                release: release_rx,
            })
            .await
            .unwrap();
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let empty_queue_capacity = sender.capacity();
        assert!(empty_queue_capacity >= 2);
        let body = json!({"model":"metrics-fixture","prompt":[4],"max_tokens":4,"temperature":0,"ignore_eos":true});
        let submit = |router: axum::Router, body: Value| {
            tokio::spawn(async move {
                let response = router
                    .oneshot(
                        Request::post("/v1/completions")
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                assert_eq!(
                    status,
                    StatusCode::OK,
                    "HTTP {status}: {}",
                    String::from_utf8_lossy(&bytes)
                );
                serde_json::from_slice::<Value>(&bytes).unwrap()
            })
        };
        let a = submit(router.clone(), body.clone());
        let b = submit(router.clone(), body);
        timeout(Duration::from_secs(5), async {
            while metrics.snapshot().deferred != 2 || sender.capacity() + 2 != empty_queue_capacity
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("both real HTTP requests must reach the blocked worker before release");
        // Queue inspection is over. Retaining this cloned sender while the
        // final HTTP request consumes the router would prevent channel EOF
        // when registry teardown joins the worker. On an earlier panic, Rust
        // also drops this sender and the release sender before the router
        // (both were declared afterward), so the gate cannot trap shutdown.
        drop(sender);
        let queued = metrics.snapshot();
        assert_eq!(
            queued.processing, 0,
            "queued requests are not active scheduler rows"
        );
        assert_eq!(queued.ordinary_forwards, 0);
        assert_eq!(queued.busy_slots, 0);
        // The worker now has both commands available before beginning its
        // admission pass; no model speed, sleep, or output length races it.
        release.send(()).unwrap();
        let (a, b) = tokio::join!(a, b);
        let (a, b) = (a.unwrap(), b.unwrap());
        assert_eq!(a["usage"]["completion_tokens"], 4);
        assert_eq!(b["usage"]["completion_tokens"], 4);
        timeout(Duration::from_secs(5), async {
            while metrics.snapshot().processing != 0 || metrics.snapshot().deferred != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let observed = metrics.snapshot();
        assert_eq!(observed.predicted_tokens, 8);
        assert_eq!(observed.prompt_tokens, 2);
        // Two one-token prompts followed by four predictions require four
        // shared physical forwards. Serial execution would require eight.
        // Distinguish actual co-computation from merely two admitted owners.
        assert_eq!(
            observed.ordinary_forwards, 4,
            "actual physical batch forward count"
        );
        assert_eq!(
            observed.busy_slots, 8,
            "two real active rows per physical forward"
        );
        assert_eq!(observed.incomplete_observations, 0);
        assert_eq!(observed.unclassified_forwards, 0);
        let response = router
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let text = String::from_utf8(
            to_bytes(response.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        let values: BTreeMap<_, _> = text
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
            .map(|line| {
                let (k, v) = line.rsplit_once(' ').unwrap();
                (k, v.parse::<f64>().unwrap())
            })
            .collect();
        assert_eq!(values["onnx_genai_llama_metrics_complete"], 1.0);
        assert_eq!(values["llamacpp:n_decode_total"], 4.0);
        assert_eq!(values["llamacpp:n_busy_slots_per_decode"], 2.0);
        assert_eq!(values["llamacpp:tokens_predicted_total"], 8.0);
    }
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn automatic_parallel_policy_preserves_audio_and_admits_four_native_cpu_owners() {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    // This is the actual public default, rather than a serial test helper.
    let speech = AppState::load(
        &fixtures.join("onnx_genai_workflows/speech_wav"),
        Some("speech-auto".into()),
    )
    .unwrap();
    let handle = speech
        .registry
        .lookup_loaded("speech-auto")
        .unwrap()
        .unwrap();
    assert_eq!(
        handle.engine.parallel_policy.requested,
        ParallelWorkerCount::Auto
    );
    assert_eq!(handle.engine.parallel_policy.resolved, 1);
    assert!(handle.engine.parallel_policy.reason.contains("capability"));
    let response=app(speech.clone()).oneshot(Request::post("/v1/audio/speech").header(header::CONTENT_TYPE,"application/json").body(Body::from(json!({"model":"speech-auto","input":"hello world","instructions":"the quick brown fox","response_format":"wav","stream":false}).to_string())).unwrap()).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/wav");
    let wav = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    assert!(wav.len() > 44);
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    let rejected = AppState::load_with_config(
        &fixtures.join("onnx_genai_workflows/speech_wav"),
        Some("speech-fixed".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            ..Default::default()
        },
    );
    let error = match rejected {
        Ok(_) => panic!("explicit Fixed2 must refuse an unproven composite owner plan"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("--parallel 1") && error.contains("capability"),
        "{error}"
    );
    #[cfg(feature = "native-backend")]
    {
        let native = AppState::load_with_config(
            &fixtures.join("tiny-native-scalar-gqa"),
            Some("native-auto".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::Auto,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let handle = native
            .registry
            .lookup_loaded("native-auto")
            .unwrap()
            .unwrap();
        assert_eq!(handle.engine.parallel_policy.resolved, 4);
        assert_eq!(handle.engine.native_slots.len(), 4);
        assert!(handle.engine.native_slots.iter().all(Option::is_some));
        let response=app(native.clone()).oneshot(Request::post("/completion").header(header::CONTENT_TYPE,"application/json").body(Body::from(json!({"prompt":[0],"n_predict":1,"temperature":0,"ignore_eos":true,"id_slot":3,"return_tokens":true}).to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let value = json_body(response).await;
        assert_eq!(value["id_slot"], 3);
        assert_eq!(value["tokens_predicted"], 1);
        assert_eq!(value["tokens"].as_array().unwrap().len(), 1);
        let props = app(native)
            .oneshot(Request::get("/props").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let props = json_body(props).await;
        assert_eq!(
            props["nxrt_capabilities"]["parallel_policy"]["requested"],
            "auto"
        );
        assert_eq!(props["nxrt_capabilities"]["parallel_policy"]["resolved"], 4);
    }
    handle.engine.shutdown();
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_parallel_session_slot_conflict_and_failed_selection_roll_back_only_the_owner() {
    #[allow(dead_code)]
    mod decoder {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_ngram_decoder.rs"
        ));
    }
    let root = tempfile::tempdir().unwrap();
    decoder::build_cycle(
        root.path(),
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        ["tok22", "tok23", "tok24"],
    )
    .unwrap();
    // This test's temporary package explicitly declares a lossless decoder;
    // the shared cycle fixture alone deliberately makes no raw-grammar claim.
    let tokenizer_path = root.path().join("tokenizer.json");
    let mut tokenizer: Value =
        serde_json::from_slice(&std::fs::read(&tokenizer_path).unwrap()).unwrap();
    tokenizer["decoder"] = json!({"type":"ByteFallback"});
    std::fs::write(tokenizer_path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let state = AppState::load_with_config(
        root.path(),
        Some("cycle".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let router = app(state.clone());
    let handle = state.registry.lookup_loaded("cycle").unwrap().unwrap();
    async fn turn(
        router: axum::Router,
        session: &str,
        slot: usize,
        extra: Value,
    ) -> (StatusCode, Value) {
        let mut body = json!({"model":"cycle","prompt":[22,23,24,22,23,24],"max_tokens":2,"temperature":0,"ignore_eos":true,"id_slot":slot});
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        let response = router
            .oneshot(
                Request::post("/v1/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("x-session-id", session)
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        (status, json_body(response).await)
    }
    for (session, slot) in [("owner-zero", 0), ("owner-one", 1)] {
        let (status, value) = turn(router.clone(), session, slot, json!({})).await;
        assert_eq!(status, StatusCode::OK, "{value}");
    }
    let zero = binding_of(&state, "owner-zero");
    let one = binding_of(&state, "owner-one");
    assert_eq!(zero.placement().worker.index(), 0);
    assert_eq!(one.placement().worker.index(), 1);
    let count0 = handle
        .engine
        .session_token_count(zero.placement())
        .await
        .unwrap();
    let count1 = handle
        .engine
        .session_token_count(one.placement())
        .await
        .unwrap();
    let past0 = handle
        .engine
        .slot_status(zero.placement().worker)
        .unwrap()
        .n_past;
    let past1 = handle
        .engine
        .slot_status(one.placement().worker)
        .unwrap()
        .n_past;
    let (status, error) = turn(router.clone(), "owner-zero", 1, json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("conflicts with session owner slot"),
        "{error}"
    );
    assert_eq!(
        handle
            .engine
            .session_token_count(zero.placement())
            .await
            .unwrap(),
        count0
    );
    assert_eq!(
        handle
            .engine
            .session_token_count(one.placement())
            .await
            .unwrap(),
        count1
    );
    // The valid grammar compiles, then the actual provider prefills before the
    // sampler discovers every grammar-permitted token is banned. Token 23
    // stays globally available, outside this grammar, so validation cannot
    // reject this as an all-vocabulary ban before actual execution. This exercises the
    // real Native turn transaction rather than an HTTP schema rejection.
    let bans = (0..handle.tokenizer.inner().get_vocab_size(true))
        .filter(|id| *id != 23)
        .map(|id| (id.to_string(), Value::Bool(false)))
        .collect::<serde_json::Map<_, _>>();
    let (status, error) = turn(
        router.clone(),
        "owner-zero",
        0,
        json!({"grammar":"root ::= \"tok22\"","logit_bias":bans,"ignore_eos":false}),
    )
    .await;
    assert!(
        !status.is_success(),
        "the real all-banned sampler must fail: {error}"
    );
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("finite selectable token")),
        "{error}"
    );
    assert_eq!(
        handle
            .engine
            .session_token_count(zero.placement())
            .await
            .unwrap(),
        count0
    );
    assert_eq!(
        handle
            .engine
            .slot_status(zero.placement().worker)
            .unwrap()
            .n_past,
        past0,
        "failed owner must restore physical KV as well as history"
    );
    assert_eq!(
        handle
            .engine
            .session_token_count(one.placement())
            .await
            .unwrap(),
        count1
    );
    assert_eq!(
        handle
            .engine
            .slot_status(one.placement().worker)
            .unwrap()
            .n_past,
        past1,
        "the other owner must remain untouched"
    );
    let lease = state
        .sessions
        .acquire(zero.clone(), "owner-zero")
        .expect("error and conflict paths must release the session lease");
    drop(lease);
    let (status, zero_result) = turn(router.clone(), "owner-zero", 0, json!({})).await;
    assert_eq!(status, StatusCode::OK, "{zero_result}");
    let (status, one_result) = turn(router, "owner-one", 1, json!({})).await;
    assert_eq!(status, StatusCode::OK, "{one_result}");
    assert_eq!(
        zero_result["choices"][0]["text"],
        one_result["choices"][0]["text"]
    );
    handle.engine.shutdown();
    assert!(
        handle
            .engine
            .worker_statuses()
            .iter()
            .all(|worker| worker.worker.health == crate::worker::WorkerHealth::Stopped),
        "shutdown must stop both actual owners"
    );
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_parallel_slot_actions_mutate_only_the_selected_owner_and_report_its_id() {
    let directory = tempfile::tempdir().unwrap();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-scalar-gqa");
    let state = AppState::load_with_config(
        &path,
        Some("native-slots".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            slot_save_path: Some(directory.path().into()),
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let handle = state
        .registry
        .lookup_loaded("native-slots")
        .unwrap()
        .unwrap();
    let router = app(state);
    async fn post(router: axum::Router, path: &str, body: Value) -> Value {
        let response = router
            .oneshot(
                Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let value = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{path}: {value}");
        value
    }
    for slot in 0..2 {
        let value = post(
            router.clone(),
            "/completion",
            json!({"prompt":[slot],"n_predict":1,"temperature":0,"ignore_eos":true,"id_slot":slot}),
        )
        .await;
        assert_eq!(value["id_slot"], slot);
    }
    let before0 = handle
        .engine
        .slot_status(crate::worker::WorkerId::new(0))
        .unwrap()
        .n_past;
    let before1 = handle
        .engine
        .slot_status(crate::worker::WorkerId::new(1))
        .unwrap()
        .n_past;
    assert!(before0 > 0 && before1 > 0);
    let saved = post(
        router.clone(),
        "/slots/1?action=save",
        json!({"filename":"owner-one.bin"}),
    )
    .await;
    assert_eq!(saved["id_slot"], 1);
    assert_eq!(
        before1, 1,
        "one prompt token is materialized while the sampled continuation remains pending"
    );
    assert_eq!(
        saved["n_saved"], 1,
        "pinned upstream slot save reports materialized prompt tokens, excluding the pending sample"
    );
    assert_eq!(
        handle
            .engine
            .slot_status(crate::worker::WorkerId::new(1))
            .unwrap()
            .n_past,
        1,
        "save preserves the physical cursor and pending sampled token separately"
    );
    let erased = post(router.clone(), "/slots/1?action=erase", json!({})).await;
    assert_eq!(erased["id_slot"], 1);
    assert_eq!(
        erased["n_erased"], 1,
        "erase reports the actual materialized prefix, not the logical saved history"
    );
    assert_eq!(
        handle
            .engine
            .slot_status(crate::worker::WorkerId::new(1))
            .unwrap()
            .n_past,
        0
    );
    assert_eq!(
        handle
            .engine
            .slot_status(crate::worker::WorkerId::new(0))
            .unwrap()
            .n_past,
        before0
    );
    let restored = post(
        router,
        "/slots/1?action=restore",
        json!({"filename":"owner-one.bin"}),
    )
    .await;
    assert_eq!(restored["id_slot"], 1);
    assert_eq!(restored["n_restored"], saved["n_saved"]);
    assert_eq!(
        erased["n_erased"], saved["n_saved"],
        "pinned upstream save/restore/erase use one prompt-token tracker"
    );
    assert_eq!(
        handle
            .engine
            .slot_status(crate::worker::WorkerId::new(1))
            .unwrap()
            .n_past,
        1,
        "restore preserves the saved physical cursor rather than executing the pending token"
    );
    assert_eq!(
        handle
            .engine
            .slot_status(crate::worker::WorkerId::new(0))
            .unwrap()
            .n_past,
        before0
    );
    handle.engine.shutdown();
    assert!(
        handle
            .engine
            .worker_statuses()
            .iter()
            .all(|worker| worker.worker.health == crate::worker::WorkerHealth::Stopped)
    );
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_same_name_reload_local_id_collisions_cannot_resolve_close_or_evict_new_sessions() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-scalar-gqa");
    let state = AppState::load_with_config(
        &path,
        Some("epochs".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            max_sessions: 4,
            enable_admin_endpoints: true,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let router = app(state.clone());
    async fn turn(router: axum::Router, client: &str, slot: usize) -> (StatusCode, Value) {
        let response=router.oneshot(Request::post("/v1/completions").header(header::CONTENT_TYPE,"application/json").header("x-session-id",client).body(Body::from(json!({"model":"epochs","prompt":[0],"max_tokens":1,"temperature":0,"ignore_eos":true,"id_slot":slot}).to_string())).unwrap()).await.unwrap();
        let status = response.status();
        (status, json_body(response).await)
    }
    for (client, slot) in [("old-zero", 0), ("old-one", 1)] {
        let (status, value) = turn(router.clone(), client, slot).await;
        assert_eq!(status, StatusCode::OK, "{value}");
    }
    let old = state.registry.lookup_loaded("epochs").unwrap().unwrap();
    let old_zero = binding_of(&state, "old-zero");
    let old_one = binding_of(&state, "old-one");
    let unloaded = router
        .clone()
        .oneshot(
            Request::delete("/v1/admin/models/epochs")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unloaded.status(), StatusCode::NO_CONTENT);
    assert!(
        old.engine
            .worker_statuses()
            .iter()
            .all(|status| status.worker.health == crate::worker::WorkerHealth::Healthy),
        "unload preserves an already held in-flight model handle"
    );
    for (client, slot) in [("new-beta", 1), ("new-gamma", 0)] {
        let (status, value) = turn(router.clone(), client, slot).await;
        assert_eq!(status, StatusCode::OK, "{value}");
    }
    let current = state.registry.lookup_loaded("epochs").unwrap().unwrap();
    let beta = binding_of(&state, "new-beta");
    let gamma = binding_of(&state, "new-gamma");
    for (before, after) in [(&old_zero, &gamma), (&old_one, &beta)] {
        assert_eq!(before.placement().worker, after.placement().worker);
        assert_eq!(
            before.placement().engine_session_id,
            after.placement().engine_session_id,
            "this regression must reproduce actual local-id reuse"
        );
        assert_ne!(before.placement().instance(), after.placement().instance());
        assert_ne!(
            before, after,
            "lease/binding authority must include the model incarnation"
        );
    }
    let beta_tokens = current
        .engine
        .session_token_count(beta.placement())
        .await
        .unwrap();
    let gamma_tokens = current
        .engine
        .session_token_count(gamma.placement())
        .await
        .unwrap();
    let (status, error) = turn(router.clone(), "old-zero", 0).await;
    assert_eq!(status, StatusCode::CONFLICT, "{error}");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("retired model instance"),
        "{error}"
    );
    assert!(
        current
            .engine
            .session_token_count(old_zero.placement())
            .await
            .is_err(),
        "raw placement reads must also reject retired provenance"
    );
    let foreign = state
        .sessions
        .acquire(old_zero.clone(), "old-zero")
        .unwrap();
    let request =
        onnx_genai_engine::GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![
            0,
        ]));
    assert!(
        current
            .engine
            .generate_on(
                Some(foreign),
                request.clone(),
                onnx_genai_engine::ToolCallPolicy::Disabled,
                None,
                crate::driver::GenerationDelivery::Buffered,
                None,
            )
            .await
            .is_err(),
        "deep dispatch cannot trust a model-name-only guard"
    );
    let retained = state
        .sessions
        .acquire(old_zero.clone(), "old-zero")
        .unwrap();
    let mut request = request;
    request.options.max_new_tokens = 1;
    request.options.stop_on_eos = false;
    let generation = old
        .engine
        .generate_on(
            Some(retained),
            request,
            onnx_genai_engine::ToolCallPolicy::Disabled,
            None,
            crate::driver::GenerationDelivery::Buffered,
            None,
        )
        .await
        .unwrap();
    assert_eq!(
        collect_generation_result(generation.events)
            .await
            .unwrap()
            .token_ids
            .len(),
        1,
        "the retained old handle must still execute its own authorized session"
    );
    let old_busy = state.sessions.acquire(old_one.clone(), "old-one").unwrap();
    let (status, value) = turn(router.clone(), "new-beta", 1).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "different incarnations' identical local ids must not share leases: {value}"
    );
    let beta_after_replay = current
        .engine
        .session_token_count(beta.placement())
        .await
        .unwrap();
    assert_eq!(
        beta_after_replay, beta_tokens,
        "replaying the same full prompt replaces the continuation rather than appending another prompt/token pair"
    );
    drop(old_busy);
    let gamma_busy = state.sessions.acquire(gamma.clone(), "new-gamma").unwrap();
    let deleted = router
        .clone()
        .oneshot(
            Request::delete("/v1/sessions/old-zero")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        current
            .engine
            .session_token_count(gamma.placement())
            .await
            .unwrap(),
        gamma_tokens,
        "closing a retired same-numbered session cannot close the current engine's session"
    );
    drop(gamma_busy);
    let beta_busy = state.sessions.acquire(beta.clone(), "new-beta").unwrap();
    for client in ["new-delta", "new-epsilon"] {
        for current_client in ["new-beta", "new-gamma"] {
            state.sessions.get(current_client).unwrap();
        }
        let (status, value) = turn(router.clone(), client, 0).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "retired LRU cleanup must not close a current same-numbered session: {value}"
        );
    }
    assert!(
        state.sessions.get("old-one").unwrap().is_none(),
        "the actual retired row must have been selected for eviction"
    );
    assert_eq!(
        current
            .engine
            .session_token_count(beta.placement())
            .await
            .unwrap(),
        beta_after_replay,
        "retired-row LRU cleanup must preserve the current session's actual replayed state"
    );
    drop(beta_busy);
    let (status, value) = turn(router, "new-beta", 1).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "the current session must remain executable after retired delete/eviction: {value}"
    );
    old.engine.shutdown();
    current.engine.shutdown();
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_shutdown_withdraws_the_entire_pool_before_draining_and_joining_real_turns() {
    #[allow(dead_code)]
    mod decoder {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_ngram_decoder.rs"
        ));
    }
    let package = tempfile::tempdir().unwrap();
    decoder::build_cycle(
        package.path(),
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        ["tok22", "tok23", "tok24"],
    )
    .unwrap();
    #[derive(Default)]
    struct Gate {
        seen: std::collections::HashSet<std::thread::ThreadId>,
        release: bool,
        expired: bool,
    }
    let gate = Arc::new((
        std::sync::Mutex::new(Gate::default()),
        std::sync::Condvar::new(),
    ));
    let callback = gate.clone();
    let mut engine_config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    engine_config.set_native_stream_test_gate(Some(
        onnx_genai_engine::test_support::NativeStreamTestGate::new(move |count, _| {
            assert!(count > 0);
            let (lock, wake) = &*callback;
            let mut state = lock.lock().unwrap();
            if !state.seen.insert(std::thread::current().id()) {
                return;
            }
            wake.notify_all();
            let (mut state, timed) = wake
                .wait_timeout_while(state, Duration::from_secs(20), |state| !state.release)
                .unwrap();
            state.expired |= timed.timed_out() && !state.release;
        }),
    ));
    let state = AppState::load_with_config(
        package.path(),
        Some("drain".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            enable_admin_endpoints: true,
            engine_config,
            ..Default::default()
        },
    )
    .unwrap();
    let router = app(state.clone());
    let handle = state.registry.lookup_loaded("drain").unwrap().unwrap();
    let accounting = handle.engine.memory_accounting.as_ref().unwrap().clone();
    struct Release(Arc<(std::sync::Mutex<Gate>, std::sync::Condvar)>);
    impl Drop for Release {
        fn drop(&mut self) {
            let mut state = self.0.0.lock().unwrap();
            state.release = true;
            self.0.1.notify_all();
        }
    }
    let _release = Release(gate.clone());
    let request = |slot| {
        Request::post("/completion").header(header::CONTENT_TYPE,"application/json").body(Body::from(json!({"prompt":[22,23,24],"n_predict":4,"temperature":0,"return_tokens":true,"stream":true,"id_slot":slot}).to_string())).unwrap()
    };
    let zero = router.clone().oneshot(request(0)).await.unwrap();
    let one = router.clone().oneshot(request(1)).await.unwrap();
    assert_eq!(zero.status(), StatusCode::OK);
    assert_eq!(one.status(), StatusCode::OK);
    let waiting = gate.clone();
    tokio::task::spawn_blocking(move || {
        let (lock, wake) = &*waiting;
        let state = lock.lock().unwrap();
        let (state, timed) = wake
            .wait_timeout_while(state, Duration::from_secs(10), |state| {
                state.seen.len() != 2
            })
            .unwrap();
        assert!(
            !timed.timed_out() && state.seen.len() == 2,
            "two actual Native turns must execute before shutdown"
        );
    })
    .await
    .unwrap();
    let stopping = handle.engine.clone();
    let join = tokio::task::spawn_blocking(move || stopping.shutdown());
    let stopped_admission = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if handle
                .engine
                .worker_statuses()
                .iter()
                .all(|status| status.worker.health == crate::worker::WorkerHealth::Stopping)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    if stopped_admission.is_err() {
        let mut state = gate.0.lock().unwrap();
        state.release = true;
        gate.1.notify_all();
        panic!("every owner must withdraw admission before joining the blocked first owner");
    }
    assert!(
        !join.is_finished(),
        "shutdown cannot report complete while real turns are still held"
    );
    assert!(
        handle
            .engine
            .worker_statuses()
            .iter()
            .all(|status| status.worker.active_turns == 1)
    );
    for slot in 0..2 {
        assert!(
            handle
                .engine
                .workers
                .reserve_turn(crate::worker::WorkerId::new(slot))
                .is_err()
        );
        assert!(
            handle
                .engine
                .workers
                .sender_for(crate::worker::WorkerId::new(slot))
                .is_err()
        );
    }
    {
        let mut state = gate.0.lock().unwrap();
        state.release = true;
        gate.1.notify_all();
    }
    for (slot, response) in [(0, zero), (1, one)] {
        let wire = String::from_utf8(
            tokio::time::timeout(
                Duration::from_secs(10),
                to_bytes(response.into_body(), 1024 * 1024),
            )
            .await
            .unwrap()
            .unwrap()
            .to_vec(),
        )
        .unwrap();
        let values = wire
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str::<Value>(data).unwrap())
            .collect::<Vec<_>>();
        assert!(
            values.iter().all(|value| value["error"].is_null()),
            "{wire}"
        );
        let terminal = values.iter().find(|value| value["stop"] == true).unwrap();
        assert_eq!(terminal["id_slot"], slot);
        assert_eq!(terminal["tokens_predicted"], 4);
    }
    tokio::time::timeout(Duration::from_secs(10), join)
        .await
        .unwrap()
        .unwrap();
    assert!(
        handle
            .engine
            .worker_statuses()
            .iter()
            .all(
                |status| status.worker.health == crate::worker::WorkerHealth::Stopped
                    && status.worker.active_turns == 0
            )
    );
    assert!(!gate.0.lock().unwrap().expired);
    assert_eq!(
        accounting.host_snapshot().used,
        handle
            .engine
            .parallel_policy
            .backing
            .as_ref()
            .unwrap()
            .retained_payload_bytes,
        "only actual still-owned pool metadata remains after Engine destruction"
    );
    drop(handle);
    let response = router
        .oneshot(
            Request::delete("/v1/admin/models/drain")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        accounting.host_snapshot().used,
        0,
        "unload must release the last actual pool backing owner"
    );
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_parallel_mtp_owners_execute_real_heads_and_match_an_independent_plain_oracle() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
    let expected = {
        let mut plain = Engine::from_dir(
            &path,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                auto_enable_mtp: false,
                speculative_mode: onnx_genai_engine::SpeculativeMode::None,
                ..Default::default()
            },
        )
        .unwrap();
        let mut request = onnx_genai_engine::GenerateRequest::new(
            onnx_genai_engine::GeneratePrompt::TokenIds(vec![0, 1]),
        );
        request.options.max_new_tokens = 5;
        request.options.temperature = 0.;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        plain.generate(request).unwrap().token_ids
    };
    assert_eq!(expected.len(), 5);
    let state = AppState::load_with_config(
        &path,
        Some("mtp-owners".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            engine_config: explicit_native_mtp_worker_config(&path),
            ..Default::default()
        },
    )
    .unwrap();
    let router = app(state.clone());
    let handle = state.registry.lookup_loaded("mtp-owners").unwrap().unwrap();
    assert_eq!(handle.engine.native_slots.len(), 2);
    let request = |slot| {
        Request::post("/completion").header(header::CONTENT_TYPE,"application/json").body(Body::from(json!({"prompt":[0,1],"n_predict":5,"temperature":0,"ignore_eos":true,"return_tokens":true,"id_slot":slot}).to_string())).unwrap()
    };
    let (zero, one) = tokio::join!(
        router.clone().oneshot(request(0)),
        router.oneshot(request(1))
    );
    for (slot, response) in [(0, zero.unwrap()), (1, one.unwrap())] {
        let status = response.status();
        let value = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["id_slot"], slot);
        assert_eq!(value["tokens"], json!(&expected));
        assert!(
            value["timings"]["draft_n"]
                .as_u64()
                .is_some_and(|count| count > 0),
            "the actual MTP head must execute on each independently loaded Native owner, not silently ordinary-decode: {value}"
        );
    }
    handle.engine.shutdown();
}

#[cfg(feature = "native-backend")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn model_props_total_slots_reports_real_owner_pool_and_native_slot_capability() {
    async fn check(state: AppState, expected: usize, native: bool) {
        let handle = state.registry.lookup_loaded("props-pool").unwrap().unwrap();
        assert_eq!(handle.engine.workers.len(), expected);
        assert_eq!(handle.engine.parallel_policy.resolved, expected);
        let router = app(state);
        let response = router
            .clone()
            .oneshot(
                Request::get("/props?model=props-pool")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let props = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{props}");
        assert_eq!(props["total_slots"], json!(expected));
        assert_eq!(
            props["nxrt_capabilities"]["parallel_policy"]["resolved"],
            json!(expected)
        );
        assert_eq!(props["endpoint_slots"], native);
        let response = router
            .oneshot(
                Request::get("/slots?model=props-pool")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let slots = json_body(response).await;
        if native {
            assert_eq!(status, StatusCode::OK, "{slots}");
            let rows = slots.as_array().unwrap();
            assert_eq!(rows.len(), expected);
            assert_eq!(
                rows.iter()
                    .map(|row| row["id"].as_u64().unwrap())
                    .collect::<Vec<_>>(),
                (0..expected as u64).collect::<Vec<_>>()
            );
        } else {
            assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{slots}");
            assert_eq!(slots["error"]["type"], "not_supported_error");
            assert!(
                slots["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("no admitted serial Native slot"),
                "{slots}"
            );
        }
        handle.engine.shutdown();
    }
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    for (parallel, expected) in [
        (ParallelWorkerCount::Auto, 4),
        (ParallelWorkerCount::new(2).unwrap(), 2),
        (ParallelWorkerCount::ONE, 1),
    ] {
        let state = AppState::load_with_config(
            &fixtures.join("tiny-native-scalar-gqa"),
            Some("props-pool".into()),
            ServerConfig {
                parallel,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        check(state, expected, true).await;
    }
    let state = AppState::load_with_config(
        &fixtures.join("onnx_genai_workflows/speech_wav"),
        Some("props-pool".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::Auto,
            ..Default::default()
        },
    )
    .unwrap();
    check(state, 1, false).await;
    let state = AppState::load_with_config(
        &fixtures.join("tiny-llm"),
        Some("props-pool".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Ort,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    check(state, 2, false).await;
}
