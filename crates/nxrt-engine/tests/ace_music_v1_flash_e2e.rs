#![cfg(feature = "native-backend")]

//! Native CPU end-to-end coverage with checked-in ONNX IR 14 / opset 29 fixtures
//! modeled on `ACE-Music/ACE-Music-V1-Flash`:
//! - Looped Qwen3.5 transformer (`lm_prelude` -> shared `lm_recurrent_block` x 2 passes
//!   with exact `orthoinj` boundary injection and independent per-pass hybrid KV / SSM /
//!   causal conv state groups -> `lm_coda`).
//! - Overlapping streaming window trigger (`window_gate` -> `Branch` with zero-copy no-op
//!   false arm -> nested 4-step Flow-Matching `dit_step` loop -> EAR-VAE2 SnakeBeta +
//!   ConvTranspose stereo 48 kHz `audio_decoder` emitting streaming PCM via `mode: append`).
//! - Named audio workflow owning window overlap and PCM publication.

use std::path::{Path, PathBuf};

use nxrt_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, NativeDecodeDevice,
    PipelineGenerateRequest,
};
use nxrt_model_io::Value;

#[derive(serde::Deserialize)]
struct ReferenceParity {
    tokens: Vec<i64>,
    pcm: Vec<f32>,
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows")
        .join(name)
}

fn native_cpu_config() -> EngineConfig {
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        ..Default::default()
    }
}

#[test]
fn authored_audio_workflow_preserves_overlap_and_emits_each_sample_once() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&fixture("ace_music_audio"), native_cpu_config())?;

    // Three denoising windows and several codec windows, including an
    // end-aligned one. A second, short invocation must reset the state.
    for frames in [1_281, 7] {
        let mut codes = vec![1; frames];
        if frames > 1_024 {
            codes[512] = 2;
            codes[1_024] = 3;
        }
        let request =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_input("prompt_ids", Value::from_slice_i64(&[1, 2], &[1, 2])?)
                .with_input("lyric_ids", Value::from_slice_i64(&[3], &[1, 1])?)
                .with_input(
                    "music_codes",
                    Value::from_slice_i64(&codes, &[frames as i64])?,
                )
                .with_input(
                    "noise",
                    Value::from_slice_f32(&vec![0.0; frames * 128], &[frames as i64, 128])?,
                );
        let output = engine.run_named_pipeline_outputs(Some("render_audio"), request)?;
        let pcm = output.aggregate("audio").expect("buffered PCM output");
        assert_eq!(pcm.shape(), &[1, 2, (frames * 2) as i64]);
        let samples = pcm.to_vec_f32()?;
        let (left, right) = samples.split_at(frames * 2);
        for (i, (&l, &r)) in left.iter().zip(right).enumerate() {
            let expected = match i / 2 {
                0..752 => -1.5,
                752..1_264 => -2.5,
                _ => -3.5,
            };
            assert!((l - expected).abs() < 1e-5, "left sample {i}: {l}");
            assert!((r + expected).abs() < 1e-5, "right sample {i}: {r}");
        }
    }
    Ok(())
}

fn run_song(
    engine: &mut Engine,
    max_tokens: usize,
) -> anyhow::Result<(Vec<i64>, Vec<i64>, Vec<f32>)> {
    let mut gen_req = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 5, 9]));
    gen_req.options.max_new_tokens = max_tokens;
    gen_req.options.stop_on_eos = false;
    gen_req.options.greedy = true;
    let request = PipelineGenerateRequest::new(gen_req)
        .with_input(
            "text_cond_ids",
            Value::from_slice_i64(&[2, 4, 6, 8], &[1, 4])?,
        )
        .with_input(
            "request.max_iterations",
            Value::from_slice_i64(&[max_tokens as i64], &[1])?,
        );
    let outputs = engine.run_pipeline_outputs(request)?;
    let tokens = outputs
        .aggregate("tokens")
        .or_else(|| outputs.rows("tokens").into_iter().next().map(|(_, v)| v))
        .ok_or_else(|| anyhow::anyhow!("missing streamed 'tokens' output"))?;
    let audio = outputs
        .aggregate("audio")
        .or_else(|| outputs.rows("audio").into_iter().next().map(|(_, v)| v))
        .ok_or_else(|| anyhow::anyhow!("missing streamed 'audio' output"))?;
    Ok((
        tokens.to_vec_i64()?,
        audio.shape().to_vec(),
        audio.to_vec_f32()?,
    ))
}

#[test]
fn ace_music_v1_flash_opset29_looped_transformer_and_streaming_dit_executes_natively()
-> anyhow::Result<()> {
    let fixture = fixture("ace_music_streaming");
    let parity: ReferenceParity =
        serde_json::from_slice(&std::fs::read(fixture.join("reference_parity.json"))?)?;

    let metadata_path = fixture.join("inference_metadata.yaml");
    let parsed = nxrt_metadata::load_metadata(&metadata_path)?;
    nxrt_metadata::validate_metadata(&parsed)
        .map_err(|errors| anyhow::anyhow!("metadata validation failed: {}", errors.join("; ")))?;

    // Verify all 12 hybrid state_service groups expanded cleanly from port_templates.
    let workflow = &parsed.pipeline.as_ref().expect("pipeline").workflow;
    let serving = workflow.serving.as_ref().expect("serving");
    assert_eq!(serving.state_service.groups.len(), 12);
    assert!(workflow.state.contains_key("recur_pass0_kv.key.0000"));
    assert!(workflow.state.contains_key("recur_pass1_kv.key.0000"));

    let mut engine = Engine::from_dir(&fixture, native_cpu_config())?;

    // 8 LM tokens trigger streaming audio windows at frames 4, 6, and 8
    // -> 3 windows * 16 stereo samples/window = [1, 2, 48] stereo PCM.
    let (tokens_a, audio_shape_a, pcm_a) = run_song(&mut engine, 8)?;
    assert_eq!(tokens_a.len(), 8, "expected 8 generated music tokens");
    assert_eq!(
        tokens_a, parity.tokens,
        "Native opset-29 execution must match ONNX ReferenceEvaluator token-for-token"
    );
    assert_eq!(
        audio_shape_a,
        vec![1, 2, 48],
        "expected 3 streaming stereo audio windows (3 * 16 samples)"
    );
    assert!(
        pcm_a
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
        "stereo PCM samples must be finite and within [-1, 1]"
    );
    assert!(
        pcm_a.iter().any(|s| s.abs() > 1e-4),
        "decoded stereo PCM waveform must be non-trivial"
    );
    assert_eq!(pcm_a.len(), parity.pcm.len());
    let max_pcm_diff = pcm_a
        .iter()
        .zip(&parity.pcm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_pcm_diff < 1e-4,
        "Native stereo PCM diverged from ONNX ReferenceEvaluator (max_abs_diff={max_pcm_diff})"
    );

    // Second run must be completely deterministic (clean invocation state reset).
    let (tokens_b, audio_shape_b, pcm_b) = run_song(&mut engine, 8)?;
    assert_eq!(tokens_a, tokens_b);
    assert_eq!(audio_shape_a, audio_shape_b);
    assert_eq!(pcm_a, pcm_b);

    // Exercise repeated emits beyond the first few windows.
    let (tokens_32, audio_shape_32, _pcm_32) = run_song(&mut engine, 32)?;
    assert_eq!(tokens_32.len(), 32);
    assert_eq!(audio_shape_32, vec![1, 2, 15 * 16]);
    Ok(())
}
