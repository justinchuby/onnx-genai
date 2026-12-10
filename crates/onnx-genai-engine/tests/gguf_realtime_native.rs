#![cfg(feature = "native-backend")]

use anyhow::Context;
use onnx_genai_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GenerationControl, GgufSourceSelection,
    ModelLoadControl, NativeDecodeDevice, TextResources,
    realtime::{RealtimeInput, RealtimeTokenBudget},
};
use onnx_genai_metadata::RealtimeMode;
use onnx_genai_model_io::TokenizationOptions;
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

#[test]
#[ignore = "requires paired original GGUFs and four explicitly selected JSON sources"]
fn original_realtime_source_admits_all_native_graphs_and_commits_pcm() -> anyhow::Result<()> {
    let path = |name| {
        std::env::var_os(name)
            .map(PathBuf::from)
            .with_context(|| format!("set {name} to the original local source file"))
    };
    let mut config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        mmproj: Some(GgufSourceSelection::Discover(path("LFM3_OMNI_MMPROJ")?)),
        context_limit: std::num::NonZeroUsize::new(128),
        ..EngineConfig::default()
    };
    config.gguf_import.hf_config = Some(path("LFM3_OMNI_CONFIG")?);
    config.gguf_import.auxiliary_configs = BTreeMap::from([
        ("processor".into(), path("LFM3_OMNI_PROCESSOR")?),
        ("audio_codec".into(), path("LFM3_OMNI_CODEC")?),
        ("audio_codec_math".into(), path("LFM3_OMNI_CODEC_MATH")?),
    ]);
    let prepared = Engine::prepare_model_source(
        &path("LFM3_OMNI_GGUF")?,
        &config,
        None,
        ModelLoadControl::uncancelled(),
    )?;
    let bos = prepared
        .inference_metadata()
        .and_then(|m| m.package.as_ref())
        .and_then(|p| p.tokenizer.as_ref())
        .and_then(|t| t.special_tokens.as_ref())
        .and_then(|t| t.bos_token_id)
        .context("admit real GGUF BOS fact")?;
    let wrapper_tokens = {
        let tokenizer = prepared.tokenizer()?;
        let mut count = 0;
        for fragment in [
            "<|im_start|>user\n<|vision_start|>",
            "<|vision_end|><|im_end|>\n",
        ] {
            count += tokenizer
                .encode_with_options(
                    fragment,
                    TokenizationOptions {
                        add_special: false,
                        parse_special: true,
                    },
                )?
                .len();
        }
        count
    };
    let response_prefix = prepared.tokenizer()?.encode_with_options(
        "<|im_start|>assistant\n<think></think><|audio_start|>",
        TokenizationOptions {
            add_special: false,
            parse_special: true,
        },
    )?;
    for role in config.gguf_import.auxiliary_configs.keys() {
        let mut changed = config.clone();
        changed
            .gguf_import
            .auxiliary_configs
            .insert(role.clone(), "not-the-admitted-config.json".into());
        let error = Engine::from_prepared(Arc::clone(&prepared), changed)
            .err()
            .context("changed source configuration should fail before session construction")?;
        assert!(error.to_string().contains(&format!(
            "configuration selection for role {role:?} changed"
        )));
    }
    let question = prepared.tokenizer()?.encode_with_options(
        "<|im_start|>user\nWhat is two plus two? Answer with only the digit.<|im_end|>\n",
        TokenizationOptions {
            add_special: false,
            parse_special: true,
        },
    )?;
    let text_prefix = prepared.tokenizer()?.encode_with_options(
        "<|im_start|>assistant\n<think></think>",
        TokenizationOptions {
            add_special: false,
            parse_special: true,
        },
    )?;
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), config)?;
    assert!(!engine.has_native_decode_session());
    {
        let (mut text, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[bos],
            TextResources::default(),
            GenerationControl::default(),
        )?;
        text.step(
            RealtimeInput::Text(&question),
            RealtimeTokenBudget::Unlimited,
            GenerationControl::default(),
        )?;
        let answer = text.step(
            RealtimeInput::Generate(&text_prefix),
            RealtimeTokenBudget::Remaining(1),
            GenerationControl::default(),
        )?;
        let decoded = prepared.tokenizer()?.decode(&answer.tokens)?;
        eprintln!("original native text answer: {decoded:?}");
        assert_eq!(decoded.trim(), "4");
    }
    let (mut session, initial) = engine.open_realtime_session(
        RealtimeMode::Realtime,
        &[bos],
        TextResources::default(),
        GenerationControl::default(),
    )?;
    assert_eq!(
        initial.prompt_tokens, 1,
        "BOS must execute the Native embedding and decoder"
    );
    let frame = session.contract().spec().input_frame_samples;
    let rate = session.contract().spec().input_sample_rate_hz as f32;
    let audio: Vec<_> = (0..frame)
        .map(|i| (std::f32::consts::TAU * 220.0 * i as f32 / rate).sin() * 0.1)
        .collect();
    let appended = session.step(
        RealtimeInput::Audio(&audio),
        RealtimeTokenBudget::Unlimited,
        GenerationControl::default(),
    )?;
    let committed = session.step(
        RealtimeInput::Commit,
        RealtimeTokenBudget::Unlimited,
        GenerationControl::default(),
    )?;
    assert!(
        appended.prompt_tokens + committed.prompt_tokens > wrapper_tokens,
        "audio turn must ingest actual projected PCM rows in addition to the trained wrappers"
    );
    assert!(
        committed.audio.is_empty(),
        "audio input commit must not publish fabricated speech"
    );
    let first = session.step(
        RealtimeInput::Generate(&response_prefix),
        RealtimeTokenBudget::Remaining(2),
        GenerationControl::default(),
    )?;
    assert!(
        !first.done && !first.audio.is_empty(),
        "first speech frame must leave a live response and synthesis tail"
    );
    let cancelled = session.step(
        RealtimeInput::Cancel,
        RealtimeTokenBudget::Unlimited,
        GenerationControl::default(),
    )?;
    assert!(
        cancelled.done && cancelled.audio.is_empty(),
        "cancellation must not publish the abandoned codec tail"
    );
    session.step(
        RealtimeInput::Audio(&audio[..frame / 2]),
        RealtimeTokenBudget::Unlimited,
        GenerationControl::default(),
    )?;
    let cancelled_input = session.step(
        RealtimeInput::Cancel,
        RealtimeTokenBudget::Unlimited,
        GenerationControl::default(),
    )?;
    assert!(
        cancelled_input.audio.is_empty(),
        "cancelling partial analysis must not synthesize output"
    );
    session.step(
        RealtimeInput::Audio(&audio),
        RealtimeTokenBudget::Unlimited,
        GenerationControl::default(),
    )?;
    let next_commit = session.step(
        RealtimeInput::Commit,
        RealtimeTokenBudget::Unlimited,
        GenerationControl::default(),
    )?;
    assert!(next_commit.audio.is_empty());
    let next = session.step(
        RealtimeInput::Generate(&response_prefix),
        RealtimeTokenBudget::Remaining(1),
        GenerationControl::default(),
    )?;
    assert!(next.done && next.audio.iter().all(|v| v.is_finite()));
    assert_eq!(
        next.audio.len(),
        1920,
        "fresh response must flush exactly its own frame, without cancelled mel/codec tails"
    );
    session.step(
        RealtimeInput::Text(&question),
        RealtimeTokenBudget::Unlimited,
        GenerationControl::default(),
    )?;
    let answer = session.step(
        RealtimeInput::Generate(&text_prefix),
        RealtimeTokenBudget::Remaining(1),
        GenerationControl::default(),
    )?;
    let decoded = prepared.tokenizer()?.decode(&answer.tokens)?;
    assert_eq!(
        decoded.trim(),
        "4",
        "conversation must remain usable after cancelling synthesis, partial audio input, and ending a response at its budget"
    );
    assert!(
        answer.audio.is_empty(),
        "text-only recovery must not emit discarded speech or switch output modes"
    );
    session.step(
        RealtimeInput::Generate(&response_prefix),
        RealtimeTokenBudget::Remaining(5),
        GenerationControl::default(),
    )?;
    let started = std::time::Instant::now();
    let mut samples = 0;
    for remaining in (2..=4).rev() {
        let output = session.step(
            RealtimeInput::Poll,
            RealtimeTokenBudget::Remaining(remaining),
            GenerationControl::default(),
        )?;
        samples += output.audio.len();
    }
    let elapsed = started.elapsed().as_secs_f64();
    drop(session);
    eprintln!(
        "warmed native speech: samples={samples}, seconds={elapsed:.6}, audio_rate={:.4}x",
        samples as f64 / 24000. / elapsed
    );
    eprintln!(
        "last warmed quantum: {:?}",
        engine.workflow_performance_diagnostic()
    );
    eprintln!("native source resources: {:?}", engine.resource_snapshot());
    Ok(())
}
