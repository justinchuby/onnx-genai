use super::*;

async fn request(router: axum::Router, path: &str, body: Value) -> axum::response::Response {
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

fn native_speech_router() -> axum::Router {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/speech_wav");
    let config = ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        engine_config: EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
        ..Default::default()
    };
    app(
        AppState::load_with_config(&model_dir, Some("speech-wav".into()), config)
            .expect("load explicit Native CPU speech workflow"),
    )
}

fn text_form(fields: &[(&str, &str)]) -> String {
    let mut body = String::new();
    for (key, value) in fields {
        body += &format!(
            "--native-speech-form\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n"
        );
    }
    body + "--native-speech-form--\r\n"
}

async fn send_form(router: axum::Router, path: &str, body: String) -> axum::response::Response {
    router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
                .header(
                    header::CONTENT_TYPE,
                    "multipart/form-data; boundary=native-speech-form",
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn speech_multipart_matches_actual_native_json_audio_and_retries_after_rejected_fields() {
    let router = native_speech_router();
    for path in ["/tts", "/v1/audio/speech"] {
        let mut json_request = json!({"model":"speech-wav","input":"hello world","stream":false,"raw_prompt":false,"max_output_units":1});
        let mut fields = vec![
            ("model", "speech-wav"),
            ("input", "hello world"),
            ("stream", "false"),
            ("raw_prompt", "false"),
            ("max_output_units", "1"),
        ];
        if path == "/tts" {
            json_request["speed"] = json!(1);
            json_request["seed"] = json!(-1);
            fields.extend([("speed", "1.0"), ("seed", "-1")]);
        }
        let expected = request(router.clone(), path, json_request).await;
        assert_eq!(expected.status(), StatusCode::OK);
        assert_eq!(expected.headers()[header::CONTENT_TYPE], "audio/wav");
        let expected = to_bytes(expected.into_body(), 1024 * 1024).await.unwrap();
        assert_eq!(&expected[..4], b"RIFF");
        assert_eq!(&expected[8..12], b"WAVE");
        assert!(expected.len() > 44);
        let actual = send_form(router.clone(), path, text_form(&fields)).await;
        assert_eq!(actual.status(), StatusCode::OK);
        assert_eq!(actual.headers()[header::CONTENT_TYPE], "audio/wav");
        assert_eq!(
            to_bytes(actual.into_body(), 1024 * 1024).await.unwrap(),
            expected
        );
        let string_body = Value::Object(
            fields
                .iter()
                .map(|(key, value)| ((*key).to_owned(), Value::String((*value).to_owned())))
                .collect(),
        );
        let string_response = request(router.clone(), path, string_body).await;
        assert_eq!(string_response.status(), StatusCode::OK);
        assert_eq!(
            to_bytes(string_response.into_body(), 1024 * 1024)
                .await
                .unwrap(),
            expected
        );

        for (extra, diagnostic) in [
            (("stream", "truthy"), "stream"),
            (("max_output_units", "1suffix"), "max_output_units"),
            (("voice", "undeclared"), "voice"),
        ] {
            let mut bad = fields.clone();
            bad.retain(|(key, _)| *key != extra.0);
            bad.push(extra);
            let response = send_form(router.clone(), path, text_form(&bad)).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let error = json_body(response).await;
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(diagnostic),
                "{error}"
            );
        }
        let mut duplicate = fields.clone();
        duplicate.push(("input", "second prompt"));
        let response = send_form(router.clone(), path, text_form(&duplicate)).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("input")
        );
        for (field, value) in [("model", "speech-wav"), ("raw_prompt", "false")] {
            let mut duplicate = fields.clone();
            duplicate.push((field, value));
            let response = send_form(router.clone(), path, text_form(&duplicate)).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(field)
            );
        }
        if path == "/tts" {
            let mut duplicate = fields.clone();
            duplicate.push(("speed", "1.0"));
            let response = send_form(router.clone(), path, text_form(&duplicate)).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("speed")
            );
        }
        let uploaded = "--native-speech-form\r\nContent-Disposition: form-data; name=\"speaker_ref\"; filename=\"voice.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n--native-speech-form--\r\n";
        let response = send_form(router.clone(), path, uploaded.into()).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("speaker_ref")
        );

        // Unknown-length incoming body: prove the actual endpoint's limit
        // counts streamed bytes rather than trusting Content-Length alone.
        let limited = router
            .clone()
            .layer(axum::extract::DefaultBodyLimit::max(4096));
        let oversized = text_form(&[("model", "speech-wav"), ("input", &"x".repeat(8192))]);
        let chunks = oversized
            .as_bytes()
            .chunks(257)
            .map(|bytes| Ok::<_, std::io::Error>(axum::body::Bytes::copy_from_slice(bytes)))
            .collect::<Vec<_>>();
        let response = limited
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header(
                        header::CONTENT_TYPE,
                        "multipart/form-data; boundary=native-speech-form",
                    )
                    .body(Body::from_stream(futures_util::stream::iter(chunks)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let retry = send_form(limited, path, text_form(&fields)).await;
        assert_eq!(retry.status(), StatusCode::OK);
        assert_eq!(
            to_bytes(retry.into_body(), 1024 * 1024).await.unwrap(),
            expected
        );

        let retry = send_form(router.clone(), path, text_form(&fields)).await;
        assert_eq!(retry.status(), StatusCode::OK);
        assert_eq!(
            to_bytes(retry.into_body(), 1024 * 1024).await.unwrap(),
            expected
        );
    }
    for (path, body) in [
        (
            "/completion",
            json!({"model":"speech-wav","prompt":"hello","temperature":"1.0"}),
        ),
        (
            "/v1/chat/completions",
            json!({"model":"speech-wav","messages":[{"role":"user","content":"hello"}],"temperature":"1.0"}),
        ),
    ] {
        let response = request(router.clone(), path, body).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error = json_body(response).await;
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("temperature"),
            "{error}"
        );
    }
}
