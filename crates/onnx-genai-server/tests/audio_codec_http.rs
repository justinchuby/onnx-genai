//! Real encoded audio and independent PCM references through Native chat HTTP.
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

async fn generate(router: axum::Router, bytes: &[u8], label: &str, stream: bool) -> String {
    let request = json!({"model":"codec-audio","id_slot":0,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":label,"data":STANDARD.encode(bytes)}}]}],"max_tokens":1,"temperature":0.0,"stream":stream,"stream_options":{"include_usage":true}});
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
        assert_eq!(value["usage"]["completion_tokens"], 1, "{label}: {value}");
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
            assert_eq!(event["usage"]["completion_tokens"], 1, "{label}: {event}");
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
async fn native_chat_codec_matrix_matches_independent_pcm_and_changed_audio_in_buffered_and_sse() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let router = app(AppState::load_with_config(
        &fixtures.join("onnx_genai_workflows/audio_reasoning_decoder"),
        Some("codec-audio".into()),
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
    let directory = fixtures.join("audio/codec-matrix");
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).unwrap()).unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert_eq!(
        cases.len(),
        17,
        "maintain the complete authored codec inventory"
    );
    let silence = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap();
    for case in cases {
        let name = case["file"].as_str().unwrap();
        let encoded = std::fs::read(directory.join(name)).unwrap();
        let pcm_bytes = std::fs::read(directory.join(case["reference"].as_str().unwrap())).unwrap();
        assert_eq!(pcm_bytes.len() % 4, 0);
        let samples = pcm_bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>();
        let reference = onnx_genai_preprocess::audio::encode_wav_f32(
            &samples,
            u32::try_from(case["sample_rate"].as_u64().unwrap()).unwrap(),
            1,
        )
        .unwrap();
        let label = std::path::Path::new(name)
            .extension()
            .unwrap()
            .to_str()
            .unwrap();
        for stream in [false, true] {
            assert_eq!(
                generate(router.clone(), &silence, "wav", stream).await,
                "world",
                "{name}: preceding silence"
            );
            let expected = generate(router.clone(), &reference, "wav", stream).await;
            assert_eq!(
                expected, "hello",
                "{name}: independent PCM must change the actual model output"
            );
            assert_eq!(
                generate(router.clone(), &encoded, label, stream).await,
                expected,
                "{name}: encoded content vs independent PCM"
            );
            assert_eq!(
                generate(router.clone(), &silence, "wav", stream).await,
                "world",
                "{name}: changed audio must invalidate conditioned KV"
            );
        }
    }
}

#[tokio::test]
async fn native_chat_mp3_and_opus_containers_match_independent_pcm_in_buffered_and_sse() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let router = app(AppState::load_with_config(
        &fixtures.join("onnx_genai_workflows/audio_reasoning_decoder"),
        Some("codec-audio".into()),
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
    let mut cases = vec![(
        fixtures.join("audio/stereo-tone.mp3"),
        fixtures.join("audio/stereo-tone-reference.f32le"),
        16000_u32,
        1_u16,
    )];
    let directory = fixtures.join("audio/opus");
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).unwrap()).unwrap();
    let opus = manifest["cases"].as_array().unwrap();
    assert_eq!(
        opus.len(),
        8,
        "keep all authored Opus modes/channel mappings"
    );
    for case in opus {
        let name = case["name"].as_str().unwrap();
        let channels = u16::try_from(case["channels"].as_u64().unwrap()).unwrap();
        for extension in ["ogg", "webm", "mp4"] {
            cases.push((
                directory.join(format!("{name}.{extension}")),
                directory.join(format!("{name}.reference.f32")),
                48000,
                channels,
            ));
        }
    }
    assert_eq!(cases.len(), 25);
    let silence = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap();
    for (path, pcm, sample_rate, channels) in cases {
        let encoded = std::fs::read(&path).unwrap();
        let bytes = std::fs::read(pcm).unwrap();
        assert_eq!(bytes.len() % (usize::from(channels) * 4), 0);
        let samples = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>();
        let reference =
            onnx_genai_preprocess::audio::encode_wav_f32(&samples, sample_rate, channels).unwrap();
        let label = path.extension().unwrap().to_str().unwrap();
        for stream in [false, true] {
            assert_eq!(
                generate(router.clone(), &silence, "wav", stream).await,
                "world",
                "{path:?}: preceding silence"
            );
            let expected = generate(router.clone(), &reference, "wav", stream).await;
            assert_eq!(
                expected, "hello",
                "{path:?}: independent reference must change the actual model output"
            );
            assert_eq!(
                generate(router.clone(), &encoded, label, stream).await,
                expected,
                "{path:?}: original codec vs independent libopus/MP3 PCM"
            );
            assert_eq!(
                generate(router.clone(), &silence, "wav", stream).await,
                "world",
                "{path:?}: changed audio must invalidate conditioned KV"
            );
        }
    }
}

#[tokio::test]
async fn native_chat_malformed_audio_refuses_json_before_sse_and_preserves_retry() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let router = app(AppState::load_with_config(
        &fixtures.join("onnx_genai_workflows/audio_reasoning_decoder"),
        Some("codec-audio".into()),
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
    let silence = onnx_genai_preprocess::audio::encode_wav_f32(&[0.0; 512], 16000, 1).unwrap();
    let signal = onnx_genai_preprocess::audio::encode_wav_f32(
        &(0..512)
            .map(|i| 0.5 * (i as f32 * 0.23).sin())
            .collect::<Vec<_>>(),
        16000,
        1,
    )
    .unwrap();
    for stream in [false, true] {
        for (label, data, expected) in [
            (" ", STANDARD.encode(&silence), "input_audio.format"),
            ("wav", "%%%".into(), "input_audio.data"),
            ("wav", STANDARD.encode(b"RIFF"), "audio"),
            ("wav", String::new(), "audio"),
        ] {
            assert_eq!(
                generate(router.clone(), &silence, "wav", stream).await,
                "world"
            );
            let request = json!({"model":"codec-audio","id_slot":0,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":label,"data":data}}]}],"max_tokens":1,"temperature":0.0,"stream":stream});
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
            let status = response.status();
            let content_type = response
                .headers()
                .get("content-type")
                .unwrap()
                .to_str()
                .unwrap()
                .to_owned();
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{label}, stream={stream}: {}",
                String::from_utf8_lossy(&bytes)
            );
            assert!(
                content_type.starts_with("application/json"),
                "must reject before SSE headers: {content_type}"
            );
            let error: Value = serde_json::from_slice(&bytes).unwrap();
            let message = error["error"]["message"].as_str().unwrap();
            assert!(
                message.contains(expected),
                "expected actionable field/cause {expected}: {error}"
            );
            assert_eq!(
                generate(router.clone(), &signal, "wav", stream).await,
                "hello",
                "valid changed-audio retry after {message}"
            );
        }
    }
}
