//! Independent image and audio conditioning through real Native chat requests.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ServerConfig, app};
use serde_json::{Value, json};
use tower::ServiceExt;

async fn generate(router: axum::Router, bytes: &[u8], image: &[u8], stream: bool) -> String {
    let label = "mixed-media";
    let request = json!({"model":"mixed-media","id_slot":0,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}",STANDARD.encode(image))}},{"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(bytes)}}]}],"max_tokens":3,"temperature":0.0,"stream":stream,"stream_options":{"include_usage":true}});
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(request.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    assert_eq!(
        status,
        StatusCode::OK,
        "{label}, stream={stream}: {}",
        String::from_utf8_lossy(&body)
    );
    if !stream {
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["usage"]["completion_tokens"], 3, "{label}: {value}");
        let message = &value["choices"][0]["message"];
        return format!(
            "{}{}",
            message["reasoning_content"].as_str().unwrap_or(""),
            message["content"].as_str().unwrap_or("")
        )
        .trim()
        .into();
    }
    let wire = std::str::from_utf8(&body).unwrap();
    assert_eq!(
        wire.lines().filter(|line| *line == "data: [DONE]").count(),
        1,
        "{label}: {wire}"
    );
    let mut text = String::new();
    let mut usage = 0;
    let mut terminal = 0;
    for line in wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
    {
        let event: Value = serde_json::from_str(line).unwrap();
        assert!(event.get("error").is_none(), "{label}: {wire}");
        if !event["usage"].is_null() {
            assert_eq!(event["usage"]["completion_tokens"], 3, "{label}: {event}");
            usage += 1;
        }
        for choice in event["choices"].as_array().into_iter().flatten() {
            let delta = &choice["delta"];
            text.push_str(delta["reasoning_content"].as_str().unwrap_or(""));
            text.push_str(delta["content"].as_str().unwrap_or(""));
            terminal += usize::from(!choice["finish_reason"].is_null());
        }
    }
    assert_eq!(usage, 1, "{label}: {wire}");
    assert_eq!(terminal, 1, "{label}: {wire}");
    text.trim().into()
}

#[tokio::test]
async fn native_chat_independent_image_and_audio_change_buffered_and_sse_logits() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows");
    let router = app(AppState::load_with_config(
        &fixtures.join("mixed_media_decoder"),
        Some("mixed-media".into()),
        ServerConfig {
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());
    let black = std::fs::read(fixtures.join("decision_images/black.png")).unwrap();
    let white = std::fs::read(fixtures.join("decision_images/white.png")).unwrap();
    let silence = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap();
    let signal = (0..512)
        .map(|i| 0.5 * (i as f32 * 0.23).sin())
        .collect::<Vec<_>>();
    let signal = onnx_genai_preprocess::audio::encode_wav_f32(&signal, 16000, 1).unwrap();
    for stream in [false, true] {
        for (image, audio, expected) in [
            (&black, &silence, "world"),
            (&black, &signal, "hello"),
            (&white, &signal, "tok25"),
            (&white, &silence, "tok24"),
            (&black, &silence, "world"),
        ] {
            assert_eq!(
                generate(router.clone(), audio, image, stream).await,
                [expected; 3].join(" "),
                "same physical worker, independent media, stream={stream}"
            );
        }
    }
}
#[tokio::test]
async fn native_chat_bad_mixed_media_refuses_before_sse_and_allows_retry() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows");
    let router = app(AppState::load_with_config(
        &fixtures.join("mixed_media_decoder"),
        Some("mixed-media".into()),
        ServerConfig {
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());
    let props = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/props")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(props.status(), StatusCode::OK);
    let props: Value =
        serde_json::from_slice(&to_bytes(props.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    assert_eq!(props["modalities"]["vision"], true, "{props}");
    assert_eq!(props["modalities"]["audio"], true, "{props}");
    assert_eq!(props["total_slots"], 1, "{props}");
    assert_eq!(props["endpoint_slots"], false, "{props}");
    let cache = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/slots")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cache.status(), StatusCode::NOT_IMPLEMENTED);

    let image = std::fs::read(fixtures.join("decision_images/black.png")).unwrap();
    let wav = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap();
    let image_part = json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}",STANDARD.encode(&image))}});
    let audio_part =
        json!({"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(&wav)}});
    let invalid_image =
        json!({"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}});
    let invalid_audio = json!({"type":"input_audio","input_audio":{"format":"wav","data":"AA=="}});
    for parts in [
        vec![invalid_image, audio_part.clone()],
        vec![image_part.clone(), invalid_audio],
        vec![image_part.clone(), image_part.clone(), audio_part.clone()],
        vec![image_part, audio_part.clone(), audio_part],
    ] {
        let request = json!({"model":"mixed-media","id_slot":0,"messages":[{"role":"user","content":parts}],"max_tokens":1,"temperature":0.0,"stream":true});
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(request.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            response.headers()["content-type"]
                .to_str()
                .unwrap()
                .starts_with("application/json")
        );
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let error: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(
            error["error"]["message"].as_str().unwrap().len() > 30,
            "{error}"
        );
        assert_eq!(
            generate(router.clone(), &wav, &image, true).await,
            "world world world"
        );
    }
}

fn encoded_media_package(shared_endpoint: bool) -> tempfile::TempDir {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows");
    let source = fixtures.join("mixed_media_decoder");
    let package = tempfile::tempdir().unwrap();
    for name in [
        "model.onnx.textproto",
        "tokenizer.json",
        "tokenizer_config.json",
        "transcription_config.json",
        "policies/kv_initializer.onnx.textproto",
        "policies/sequence_inputs.onnx.textproto",
    ] {
        let destination = package.path().join(name);
        std::fs::create_dir_all(destination.parent().unwrap()).unwrap();
        std::fs::copy(source.join(name), destination).unwrap();
    }
    let mut metadata: Value =
        serde_json::from_slice(&std::fs::read(source.join("inference_metadata.yaml")).unwrap())
            .unwrap();
    let feature_contract = metadata["preprocessing"]["audio"]["outputs"][0]["contract"].clone();
    metadata["preprocessing"]["audio"]["outputs"][0]["name"] = json!("audio.decoded_features");
    let workflow = &mut metadata["pipeline"]["workflow"];
    let inputs = workflow["inputs"].as_object_mut().unwrap();
    let image = inputs.remove("request.image_bytes").unwrap();
    inputs.insert("request.z_picture".into(), image.clone());
    let audio = inputs.remove("request.audio_features").unwrap();
    let endpoint = if shared_endpoint {
        "request.z_picture"
    } else {
        "request.a_recording"
    };
    let encoded_contract = if shared_endpoint {
        image["contract"].clone()
    } else {
        json!({"dtype":"uint8","shape":["encoded_audio_bytes"]})
    };
    if !shared_endpoint {
        inputs.insert(
            endpoint.into(),
            json!({"contract":encoded_contract,"role":audio["role"],"source":audio["source"]}),
        );
    }
    workflow["manifest"]["adapter_abis"]["onnx-genai.audio-preprocess"] = json!("1");
    workflow["components"]["audio_preprocess"] = json!({
        "implementation":{"kind":"adapter","abi":"onnx-genai.audio-preprocess","version":"1"},
        "ports":{"inputs":{"encoded":encoded_contract},"outputs":{"features":feature_contract}}
    });
    let loop_ = &mut workflow["steps"][0];
    for step in loop_["setup"].as_array_mut().unwrap() {
        if step["component"] == "image_preprocess" {
            step["inputs"]["encoded"] = json!("request.z_picture");
        }
    }
    loop_["setup"].as_array_mut().unwrap().insert(0,json!({
        "kind":"invoke","component":"audio_preprocess","inputs":{"encoded":endpoint},"outputs":{"features":"audio.decoded_features"}
    }));
    let decoder = loop_["steps"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|step| step["component"] == "decoder")
        .unwrap();
    decoder["inputs"]["audio_features"] = json!("audio.decoded_features");
    std::fs::write(
        package.path().join("inference_metadata.yaml"),
        serde_json::to_vec_pretty(&metadata).unwrap(),
    )
    .unwrap();
    package
}

#[tokio::test]
async fn native_chat_encoded_media_follow_adapter_bindings_not_input_order() {
    let package = encoded_media_package(false);
    let router = app(AppState::load_with_config(
        package.path(),
        Some("mixed-media".into()),
        ServerConfig {
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows");
    let black = std::fs::read(fixtures.join("decision_images/black.png")).unwrap();
    let white = std::fs::read(fixtures.join("decision_images/white.png")).unwrap();
    let silence = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap();
    let signal = (0..512)
        .map(|i| 0.5 * (i as f32 * 0.23).sin())
        .collect::<Vec<_>>();
    let signal = onnx_genai_preprocess::audio::encode_wav_f32(&signal, 16000, 1).unwrap();
    for stream in [false, true] {
        for (image, audio, expected) in [
            (&black, &silence, "world"),
            (&black, &signal, "hello"),
            (&white, &signal, "tok25"),
            (&white, &silence, "tok24"),
            (&black, &silence, "world"),
        ] {
            assert_eq!(
                generate(router.clone(), audio, image, stream).await,
                [expected; 3].join(" "),
                "independent encoded ports, stream={stream}"
            );
        }
    }
}

#[tokio::test]
async fn native_chat_shared_encoded_media_endpoint_refuses_before_sse() {
    let package = encoded_media_package(true);
    let router = app(AppState::load_with_config(
        package.path(),
        Some("mixed-media".into()),
        ServerConfig {
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());
    // Valid data URLs are deliberately unnecessary: endpoint authority must be
    // rejected before either attachment is fetched or decoded.
    let request = json!({"model":"mixed-media","messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"http://127.0.0.1:1/not-fetched"}},
        {"type":"input_audio","input_audio":{"format":"wav","data":"AA=="}}
    ]}],"stream":true,"max_tokens":1});
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(request.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(
        response.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("application/json")
    );
    let error: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let message = error["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("same input 'request.z_picture'")
            && message.contains("distinct media ports"),
        "{error}"
    );
}

#[tokio::test]
async fn native_mixed_media_input_count_aliases_match_actual_expanded_prompt() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows");
    let encoded = encoded_media_package(false);
    let image = std::fs::read(fixtures.join("decision_images/black.png")).unwrap();
    let wav = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap();
    let body = json!({"model":"mixed-media","messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}",STANDARD.encode(image))}},
        {"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(wav)}}
    ]}],"max_tokens":1,"temperature":0.0});
    for directory in [
        fixtures.join("mixed_media_decoder"),
        encoded.path().to_path_buf(),
    ] {
        let router = app(AppState::load_with_config(
            &directory,
            Some("mixed-media".into()),
            ServerConfig {
                parallel: onnx_genai_server::ParallelWorkerCount::ONE,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        let mut results = Vec::new();
        for path in [
            "/v1/chat/completions/input_tokens",
            "/chat/completions/input_tokens",
            "/v1/chat/completions",
        ] {
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let result: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                    .unwrap();
            assert_eq!(status, StatusCode::OK, "{path}: {result}");
            results.push(result);
        }
        let actual = &results[2]["usage"]["prompt_tokens"];
        // The fixture authors hello + four actual image patches + tok22.
        assert_eq!(actual, 6, "{directory:?}: {results:?}");
        for count in &results[..2] {
            assert_eq!(&count["input_tokens"], actual, "{count}");
        }
        let mut invalid = body.clone();
        let parts = invalid["messages"][0]["content"].as_array_mut().unwrap();
        parts.push(parts[1].clone());
        for path in [
            "/v1/chat/completions/input_tokens",
            "/chat/completions/input_tokens",
        ] {
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("content-type", "application/json")
                        .body(Body::from(invalid.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let error: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                    .unwrap();
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("audio attachments"),
                "{error}"
            );
        }
    }
}
