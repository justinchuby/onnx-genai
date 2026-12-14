//! End-to-end Native HTTP tests for the generic world-model, video (+ audio),
//! image, action policy, NIM unified `/v1/infer`, and `/v1/chat/completions` routes.
#![cfg(feature = "native-backend")]

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use tower::ServiceExt;

fn build_omnimodal_fixture() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    let shared_src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/shared_generation_decision");
    std::fs::copy(
        shared_src.join("tokenizer.json"),
        dir.path().join("tokenizer.json"),
    )
    .unwrap();
    std::fs::copy(
        shared_src.join("generation_head.onnx.textproto"),
        dir.path().join("generation_head.onnx.textproto"),
    )
    .unwrap();

    // Shared prompt-feature backbone: works for any non-empty prompt length >= 1.
    std::fs::write(
        dir.path().join("backbone.onnx.textproto"),
        r#"ir_version: 11
opset_import { domain: "" version: 24 }
graph {
  name: "shared_world_backbone"
  node { input: "input_ids" output: "ids_f" op_type: "Cast" attribute { name: "to" i: 1 type: INT } }
  node { input: "ids_f" input: "axes_1" output: "mean_tok" op_type: "ReduceMean" attribute { name: "keepdims" i: 1 type: INT } }
  node { input: "mean_tok" input: "scale" output: "scaled" op_type: "Mul" }
  node { input: "scaled" input: "bias" output: "features" op_type: "Add" }
  input { name: "input_ids" type { tensor_type { elem_type: 7 shape { dim { dim_param: "batch" } dim { dim_param: "sequence" } } } } }
  output { name: "features" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 2 } } } } }
  initializer { name: "axes_1" data_type: 7 dims: 1 int64_data: 1 }
  initializer { name: "scale" data_type: 1 dims: 1 dims: 2 float_data: 0.05 float_data: -0.05 }
  initializer { name: "bias" data_type: 1 dims: 1 dims: 2 float_data: 0.25 float_data: -0.25 }
}
"#,
    )
    .unwrap();

    // Image head: features [1,2] -> [1,3,16,16] in [-1, 1] via Tanh(Expand)
    std::fs::write(
        dir.path().join("image_head.onnx.textproto"),
        r#"ir_version: 11
opset_import { domain: "" version: 24 }
graph {
  name: "image_head"
  node { input: "features" input: "slice_idx" output: "scalar" op_type: "Gather" attribute { name: "axis" i: 1 type: INT } }
  node { input: "scalar" output: "clamped" op_type: "Tanh" }
  node { input: "clamped" input: "img_shape" output: "image" op_type: "Expand" }
  input { name: "features" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 2 } } } } }
  output { name: "image" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 3 } dim { dim_value: 16 } dim { dim_value: 16 } } } } }
  initializer { name: "slice_idx" data_type: 7 dims: 1 int64_data: 0 }
  initializer { name: "img_shape" data_type: 7 dims: 4 int64_data: 1 int64_data: 3 int64_data: 16 int64_data: 16 }
}
"#,
    )
    .unwrap();

    // Video head: features [1,2] -> [1,3,3,16,16] in [-1, 1]
    std::fs::write(
        dir.path().join("video_head.onnx.textproto"),
        r#"ir_version: 11
opset_import { domain: "" version: 24 }
graph {
  name: "video_head"
  node { input: "features" input: "slice_idx" output: "scalar" op_type: "Gather" attribute { name: "axis" i: 1 type: INT } }
  node { input: "scalar" output: "clamped" op_type: "Tanh" }
  node { input: "clamped" input: "vid_shape" output: "video" op_type: "Expand" }
  input { name: "features" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 2 } } } } }
  output { name: "video" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 3 } dim { dim_value: 3 } dim { dim_value: 16 } dim { dim_value: 16 } } } } }
  initializer { name: "slice_idx" data_type: 7 dims: 1 int64_data: 0 }
  initializer { name: "vid_shape" data_type: 7 dims: 5 int64_data: 1 int64_data: 3 int64_data: 3 int64_data: 16 int64_data: 16 }
}
"#,
    )
    .unwrap();

    // Audio head: features [1,2] -> [1,2,4000] stereo 48kHz waveform in [-1, 1]
    std::fs::write(
        dir.path().join("audio_head.onnx.textproto"),
        r#"ir_version: 11
opset_import { domain: "" version: 24 }
graph {
  name: "audio_head"
  node { input: "features" input: "slice_idx" output: "scalar" op_type: "Gather" attribute { name: "axis" i: 1 type: INT } }
  node { input: "scalar" output: "clamped" op_type: "Tanh" }
  node { input: "clamped" input: "aud_shape" output: "audio" op_type: "Expand" }
  input { name: "features" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 2 } } } } }
  output { name: "audio" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 2 } dim { dim_value: 4000 } } } } }
  initializer { name: "slice_idx" data_type: 7 dims: 1 int64_data: 0 }
  initializer { name: "aud_shape" data_type: 7 dims: 3 int64_data: 1 int64_data: 2 int64_data: 4000 }
}
"#,
    )
    .unwrap();

    // Action head: (features [1,2], domain_id [1]) -> [1,4,9] predicted action chunk
    std::fs::write(
        dir.path().join("action_head.onnx.textproto"),
        r#"ir_version: 11
opset_import { domain: "" version: 24 }
graph {
  name: "action_head"
  node { input: "domain_id" output: "dom_f" op_type: "Cast" attribute { name: "to" i: 1 type: INT } }
  node { input: "dom_f" input: "dom_scale" output: "dom_scaled" op_type: "Mul" }
  node { input: "features" input: "slice_idx" output: "feat0" op_type: "Gather" attribute { name: "axis" i: 1 type: INT } }
  node { input: "feat0" input: "dom_scaled" output: "combined" op_type: "Add" }
  node { input: "combined" input: "act_shape" output: "actions" op_type: "Expand" }
  input { name: "features" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 2 } } } } }
  input { name: "domain_id" type { tensor_type { elem_type: 7 shape { dim { dim_value: 1 } } } } }
  output { name: "actions" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 4 } dim { dim_value: 9 } } } } }
  initializer { name: "slice_idx" data_type: 7 dims: 1 int64_data: 0 }
  initializer { name: "dom_scale" data_type: 1 dims: 1 float_data: 0.1 }
  initializer { name: "act_shape" data_type: 7 dims: 3 int64_data: 1 int64_data: 4 int64_data: 9 }
}
"#,
    )
    .unwrap();

    // v1.27 omnimodal workflow metadata: root = Reasoner, additional_workflows share backbone!
    std::fs::write(
        dir.path().join("inference_metadata.yaml"),
        r#"schema_version: v1.27
package:
  tokenizer:
    algorithm: word_level
    vocab_size: 32
    artifacts:
      - location: tokenizer.json
    special_tokens:
      bos_token_id: 2
      eos_token_id: [3]
pipeline:
  workflow:
    manifest: {}
    publication_mode: commit_only
    inputs:
      prompt.ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
        required: true
    outputs:
      generation.tokens:
        family: { kind: materialized }
        contract: { dtype: int64, shape: [1, 1], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tokens
        stage: pre_adapter
    components:
      backbone: { implementation: { kind: onnx, artifact: backbone.onnx.textproto } }
      generation_head: { implementation: { kind: onnx, artifact: generation_head.onnx.textproto } }
      image_head: { implementation: { kind: onnx, artifact: image_head.onnx.textproto } }
      video_head: { implementation: { kind: onnx, artifact: video_head.onnx.textproto } }
      audio_head: { implementation: { kind: onnx, artifact: audio_head.onnx.textproto } }
      action_head: { implementation: { kind: onnx, artifact: action_head.onnx.textproto } }
    steps:
      - kind: invoke
        component: backbone
        inputs: { input_ids: prompt.ids }
        outputs: { features: shared.features }
      - kind: invoke
        component: generation_head
        inputs: { features: shared.features }
        outputs: { tokens: out.tokens }
      - kind: emit
        value: out.tokens
        output: generation.tokens
        mode: replace
  additional_workflows:
    generate_image:
      manifest: {}
      publication_mode: commit_only
      inputs:
        prompt.ids:
          contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          role: { kind: runtime, version: "1.0", role: prompt_tokens }
          source: { kind: request }
          required: true
        request.seed:
          contract: { dtype: int64, shape: [1] }
          role: { kind: runtime, version: "1.0", role: seed }
          source: { kind: request }
          required: false
          default: 0
        request.steps:
          contract: { dtype: int64, shape: [1] }
          role: { kind: runtime, version: "1.0", role: max_iterations }
          source: { kind: request }
          required: false
          default: 1
      outputs:
        image:
          family: { kind: materialized }
          contract: { dtype: float32, shape: [1, 3, 16, 16], batch_layout: { kind: request_aligned, axis: 0 } }
          role: image
          value_range: negative_one_to_one
          stage: pre_adapter
      steps:
        - kind: invoke
          component: backbone
          inputs: { input_ids: prompt.ids }
          outputs: { features: shared.features }
        - kind: invoke
          component: image_head
          inputs: { features: shared.features }
          outputs: { image: out.image }
        - kind: emit
          value: out.image
          output: image
          mode: replace
    generate_video:
      manifest: {}
      publication_mode: commit_only
      inputs:
        prompt.ids:
          contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          role: { kind: runtime, version: "1.0", role: prompt_tokens }
          source: { kind: request }
          required: true
        request.num_frames:
          contract: { dtype: int64, shape: [1] }
          role: { kind: runtime, version: "1.0", role: num_frames }
          source: { kind: request }
          required: false
          default: 3
        request.fps:
          contract: { dtype: float32, shape: [1] }
          role: { kind: runtime, version: "1.0", role: fps }
          source: { kind: request }
          required: false
          default: 24.0
        request.media:
          contract: { dtype: uint8, shape: [media_bytes] }
          role: { kind: runtime, version: "1.0", role: media }
          source: { kind: request }
          required: false
          present_as: has_image_ref
        request.video_media:
          contract: { dtype: uint8, shape: [video_bytes] }
          role: { kind: runtime, version: "1.0", role: video_media }
          source: { kind: request }
          required: false
          present_as: has_video_ref
        request.denoising_strength:
          contract: { dtype: float32, shape: [1] }
          role: { kind: runtime, version: "1.0", role: denoising_strength }
          source: { kind: request }
          required: false
          default: 0.8
      outputs:
        video:
          family: { kind: materialized }
          contract: { dtype: float32, shape: [1, 3, 3, 16, 16], batch_layout: { kind: request_aligned, axis: 0 } }
          role: video
          value_range: negative_one_to_one
          stage: pre_adapter
      steps:
        - kind: invoke
          component: backbone
          inputs: { input_ids: prompt.ids }
          outputs: { features: shared.features }
        - kind: invoke
          component: video_head
          inputs: { features: shared.features }
          outputs: { video: out.video }
        - kind: emit
          value: out.video
          output: video
          mode: replace
    generate_video_audio:
      manifest: {}
      publication_mode: commit_only
      inputs:
        prompt.ids:
          contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          role: { kind: runtime, version: "1.0", role: prompt_tokens }
          source: { kind: request }
          required: true
        request.num_frames:
          contract: { dtype: int64, shape: [1] }
          role: { kind: runtime, version: "1.0", role: num_frames }
          source: { kind: request }
          required: false
          default: 3
        request.fps:
          contract: { dtype: float32, shape: [1] }
          role: { kind: runtime, version: "1.0", role: fps }
          source: { kind: request }
          required: false
          default: 24.0
        request.enable_audio:
          contract: { dtype: bool, shape: [1] }
          role: { kind: runtime, version: "1.0", role: enable_audio }
          source: { kind: request }
          required: false
          default: true
        request.media:
          contract: { dtype: uint8, shape: [media_bytes] }
          role: { kind: runtime, version: "1.0", role: media }
          source: { kind: request }
          required: false
          present_as: has_image_ref
      outputs:
        video:
          family: { kind: materialized }
          contract: { dtype: float32, shape: [1, 3, 3, 16, 16], batch_layout: { kind: request_aligned, axis: 0 } }
          role: video
          value_range: negative_one_to_one
          stage: pre_adapter
        audio:
          family: { kind: materialized }
          contract: { dtype: float32, shape: [1, 2, 4000], batch_layout: { kind: request_aligned, axis: 0 } }
          role: audio
          stage: pre_adapter
          media:
            container: raw
            encoding: pcm_f32_le
            sample_rate_hz: 48000
            channels: 2
      steps:
        - kind: invoke
          component: backbone
          inputs: { input_ids: prompt.ids }
          outputs: { features: shared.features }
        - kind: invoke
          component: video_head
          inputs: { features: shared.features }
          outputs: { video: out.video }
        - kind: invoke
          component: audio_head
          inputs: { features: shared.features }
          outputs: { audio: out.audio }
        - kind: emit
          value: out.video
          output: video
          mode: replace
        - kind: emit
          value: out.audio
          output: audio
          mode: replace
    generate_action:
      manifest: {}
      publication_mode: commit_only
      inputs:
        prompt.ids:
          contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          role: { kind: runtime, version: "1.0", role: prompt_tokens }
          source: { kind: request }
          required: true
        request.domain_id:
          contract: { dtype: int64, shape: [1] }
          role: { kind: runtime, version: "1.0", role: action_domain_id }
          source: { kind: request }
          required: false
          default: 1
        request.chunk_size:
          contract: { dtype: int64, shape: [1] }
          role: { kind: runtime, version: "1.0", role: action_chunk_size }
          source: { kind: request }
          required: false
          default: 4
        request.action_in:
          contract: { dtype: float32, shape: [1, steps, 9], batch_layout: { kind: request_aligned, axis: 0 } }
          role: { kind: runtime, version: "1.0", role: action_input }
          source: { kind: request }
          required: false
          present_as: has_action_in
        request.media:
          contract: { dtype: uint8, shape: [media_bytes] }
          role: { kind: runtime, version: "1.0", role: media }
          source: { kind: request }
          required: false
          present_as: has_image_ref
        request.video_media:
          contract: { dtype: uint8, shape: [video_bytes] }
          role: { kind: runtime, version: "1.0", role: video_media }
          source: { kind: request }
          required: false
          present_as: has_video_ref
      outputs:
        actions:
          family: { kind: materialized }
          contract: { dtype: float32, shape: [1, 4, 9], batch_layout: { kind: request_aligned, axis: 0 } }
          role: action
          stage: pre_adapter
        video:
          family: { kind: materialized }
          contract: { dtype: float32, shape: [1, 3, 3, 16, 16], batch_layout: { kind: request_aligned, axis: 0 } }
          role: video
          value_range: negative_one_to_one
          stage: pre_adapter
      steps:
        - kind: invoke
          component: backbone
          inputs: { input_ids: prompt.ids }
          outputs: { features: shared.features }
        - kind: invoke
          component: action_head
          inputs: { features: shared.features, domain_id: request.domain_id }
          outputs: { actions: out.actions }
        - kind: invoke
          component: video_head
          inputs: { features: shared.features }
          outputs: { video: out.video }
        - kind: emit
          value: out.actions
          output: actions
          mode: replace
        - kind: emit
          value: out.video
          output: video
          mode: replace
"#,
    )
    .unwrap();
    dir
}

fn build_app(dir: &std::path::Path) -> axum::Router {
    let mut config = ServerConfig {
        engine_config: EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
        parallel: ParallelWorkerCount::ONE,
        ..ServerConfig::default()
    };
    config.max_output_tokens = 8;
    let state = AppState::load_with_config(dir, Some("cosmos3-nano-test".to_string()), config)
        .expect("omnimodal v1.27 fixture should load cleanly on Native backend");
    app(state)
}

#[tokio::test]
async fn omnimodal_world_model_serves_all_six_api_routes_from_one_loaded_package() {
    let dir = build_omnimodal_fixture();
    let router = build_app(dir.path());

    // 1. POST /v1/images/generations (both PNG and JPEG via additional_workflows!)
    for (fmt, magic) in [
        ("png", &[0x89u8, b'P', b'N', b'G'][..]),
        ("jpeg", &[0xFFu8, 0xD8][..]),
    ] {
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/images/generations")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "cosmos3-nano-test",
                            "prompt": "hello world",
                            "response_format": "b64_json",
                            "output_format": fmt,
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "images/generations {fmt}");
        let body: Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1024 * 1024).await.unwrap())
                .unwrap();
        let b64 = body["data"][0]["b64_json"].as_str().unwrap();
        let decoded = STANDARD.decode(b64).unwrap();
        assert!(decoded.starts_with(magic), "expected {fmt} magic bytes");
    }

    // 2. POST /v1/videos/sync (video-only vs video+48kHz stereo audio)
    for (enable_audio, expect_twos) in [(false, false), (true, true)] {
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/videos/sync")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "cosmos3-nano-test",
                            "prompt": "hello world",
                            "fps": 24.0,
                            "enable_audio": enable_audio,
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[header::CONTENT_TYPE], "video/mp4");
        assert_eq!(resp.headers()["x-video-width"], "16");
        assert_eq!(resp.headers()["x-video-height"], "16");
        assert_eq!(resp.headers()["x-video-frames"], "3");
        if expect_twos {
            assert_eq!(resp.headers()["x-audio-sample-rate"], "48000");
        } else {
            assert!(resp.headers().get("x-audio-sample-rate").is_none());
        }
        let mp4 = to_bytes(resp.into_body(), 4 * 1024 * 1024).await.unwrap();
        assert_eq!(&mp4[4..8], b"ftyp");
        assert!(mp4.windows(4).any(|w| w == b"avc1"));
        assert_eq!(
            mp4.windows(4).any(|w| w == b"twos"),
            expect_twos,
            "audio track presence must match enable_audio={enable_audio}"
        );
    }

    // 3. POST /v1/videos (multipart/form-data) -> GET /v1/videos/{id} -> GET /v1/videos/{id}/content
    let boundary = "----WorldModelTestBoundary";
    let multipart_body = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; name=\"model\"\r\n\r\ncosmos3-nano-test\r\n\
         --{boundary}\r\n\
         Content-Disposition: form-data; name=\"prompt\"\r\n\r\nhello world\r\n\
         --{boundary}\r\n\
         Content-Disposition: form-data; name=\"seconds\"\r\n\r\n1\r\n\
         --{boundary}\r\n\
         Content-Disposition: form-data; name=\"enable_audio\"\r\n\r\ntrue\r\n\
         --{boundary}\r\n\
         Content-Disposition: form-data; name=\"input_reference\"; filename=\"ref.png\"\r\n\
         Content-Type: image/png\r\n\r\nPNGDATA\r\n\
         --{boundary}--\r\n"
    );
    let create_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/videos")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(multipart_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(create_resp.status(), StatusCode::ACCEPTED);
    let created: Value = serde_json::from_slice(
        &to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    let job_id = created["id"].as_str().unwrap().to_string();
    assert_eq!(created["status"], "queued");

    let mut completed = false;
    for _ in 0..50 {
        let poll = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/v1/videos/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(poll.status(), StatusCode::OK);
        let snap: Value =
            serde_json::from_slice(&to_bytes(poll.into_body(), 1024 * 1024).await.unwrap())
                .unwrap();
        if snap["status"] == "completed" {
            assert_eq!(snap["has_audio"], true);
            assert_eq!(snap["size"], "16x16");
            completed = true;
            break;
        }
        assert_ne!(snap["status"], "failed", "video job failed: {snap}");
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert!(completed, "async video job should complete promptly");

    let content_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri(format!("/v1/videos/{job_id}/content"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(content_resp.status(), StatusCode::OK);
    assert_eq!(content_resp.headers()[header::CONTENT_TYPE], "video/mp4");
    let mp4 = to_bytes(content_resp.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(&mp4[4..8], b"ftyp");
    assert!(mp4.windows(4).any(|w| w == b"twos"));

    // 4. POST /v1/actions/generations (policy + explicit domain_id)
    let act_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/actions/generations")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "cosmos3-nano-test",
                        "prompt": "hello world",
                        "mode": "policy",
                        "domain_id": 1,
                        "chunk_size": 4,
                        "return_video": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(act_resp.status(), StatusCode::OK);
    let act_json: Value = serde_json::from_slice(
        &to_bytes(act_resp.into_body(), 4 * 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(act_json["mode"], "policy");
    assert_eq!(act_json["data"][0]["domain_id"], 1);
    assert_eq!(act_json["data"][0]["chunk_size"], 4);
    assert_eq!(act_json["data"][0]["action_dim"], 9);
    assert!(act_json["data"][0]["video_b64"].as_str().is_some());

    // 5. POST /v1/infer (NVIDIA NIM Unified Route across T2I, T2V, Sim-Transfer, Action Policy, Reason)
    for (label, payload, expected_mode) in [
        (
            "NIM T2I",
            json!({ "model": "cosmos3-nano-test", "model_mode": "t2i", "prompt": "hello world" }),
            "t2i",
        ),
        (
            "NIM T2V+Audio",
            json!({ "model": "cosmos3-nano-test", "model_mode": "t2v", "prompt": "hello world", "enable_sound": true }),
            "t2v",
        ),
        (
            "NIM Sim-Transfer",
            json!({
                "model": "cosmos3-nano-test",
                "prompt": "hello world",
                "transfer": { "video": STANDARD.encode(b"FAKEVIDEO"), "denoising_strength": 0.6 }
            }),
            "sim_transfer",
        ),
        (
            "NIM Action Policy",
            json!({
                "model": "cosmos3-nano-test",
                "prompt": "hello world",
                "action_params": { "mode": "policy", "domain_id": 8, "chunk_size": 4 }
            }),
            "policy",
        ),
        (
            "NIM Reason",
            json!({ "model": "cosmos3-nano-test", "model_mode": "reason", "prompt": "hello world" }),
            "reason",
        ),
    ] {
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/infer")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 4 * 1024 * 1024).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{label} failed: {}",
            String::from_utf8_lossy(&bytes)
        );
        let parsed: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed["object"], "world.inference", "{label}");
        assert_eq!(parsed["mode"], expected_mode, "{label}");
    }

    // 6. POST /v1/chat/completions on the exact same loaded model
    let chat_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "cosmos3-nano-test",
                        "messages": [{ "role": "user", "content": "hello world" }],
                        "max_tokens": 2,
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(chat_resp.status(), StatusCode::OK);

    // 7. Actionable error checks: unknown NIM mode & missing video job
    let bad_mode = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/infer")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "model": "cosmos3-nano-test", "model_mode": "teleport" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_mode.status(), StatusCode::BAD_REQUEST);

    let missing_job = router
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/videos/video_does_not_exist")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_job.status(), StatusCode::NOT_FOUND);
}
