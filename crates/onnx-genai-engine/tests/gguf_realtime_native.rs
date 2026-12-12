#![cfg(feature = "native-backend")]

use anyhow::Context;
use onnx_genai_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GenerationControl, GgufSourceSelection,
    ModelLoadControl, NativeDecodeDevice, TextResources,
    realtime::{RealtimeInput, RealtimeTokenBudget},
};
use onnx_genai_metadata::RealtimeMode;
use onnx_genai_model_io::TokenizationOptions;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

fn source_path(name: &str) -> anyhow::Result<PathBuf> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .with_context(|| format!("set {name} to the original local source file"))
}

fn original_config(context: usize) -> anyhow::Result<EngineConfig> {
    let mut config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        mmproj: Some(GgufSourceSelection::Discover(source_path(
            "LFM3_OMNI_MMPROJ",
        )?)),
        context_limit: std::num::NonZeroUsize::new(context),
        ..EngineConfig::default()
    };
    config.gguf_import.hf_config = Some(source_path("LFM3_OMNI_CONFIG")?);
    config.gguf_import.auxiliary_configs = BTreeMap::from([
        ("processor".into(), source_path("LFM3_OMNI_PROCESSOR")?),
        ("audio_codec".into(), source_path("LFM3_OMNI_CODEC")?),
        (
            "audio_codec_math".into(),
            source_path("LFM3_OMNI_CODEC_MATH")?,
        ),
    ]);
    Ok(config)
}

#[test]
#[ignore = "requires paired original GGUFs and four explicitly selected JSON sources"]
fn original_realtime_source_admits_all_native_graphs_and_commits_pcm() -> anyhow::Result<()> {
    let config = original_config(128)?;
    let prepared = Engine::prepare_model_source(
        &source_path("LFM3_OMNI_GGUF")?,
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
        assert_eq!(answer.output_limit_reached, Some(true));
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
    eprintln!(
        "first speech PCM-f32 SHA256={:x}",
        Sha256::digest(
            first
                .audio
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect::<Vec<_>>()
        )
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
    eprintln!(
        "recovered speech PCM-f32 SHA256={:x}",
        Sha256::digest(
            next.audio
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect::<Vec<_>>()
        )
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
    eprintln!(
        "native block projection dense expansions={}",
        onnx_runtime_ep_cpu::kernels::block_quantized_matmul::BLOCK_QUANT_MATMUL_DENSE_EXPANSIONS
            .load(std::sync::atomic::Ordering::Relaxed)
    );
    Ok(())
}

#[test]
#[ignore = "requires paired original GGUFs and four explicitly selected JSON sources"]
fn original_realtime_explanation_reports_budget_cutoff_and_natural_completion() -> anyhow::Result<()>
{
    let config = original_config(2048)?;
    let prepared = Engine::prepare_model_source(
        &source_path("LFM3_OMNI_GGUF")?,
        &config,
        None,
        ModelLoadControl::uncancelled(),
    )?;
    let bos = prepared
        .inference_metadata()
        .and_then(|metadata| metadata.package.as_ref())
        .and_then(|package| package.tokenizer.as_ref())
        .and_then(|tokenizer| tokenizer.special_tokens.as_ref())
        .and_then(|tokens| tokens.bos_token_id)
        .context("admit original BOS")?;
    let tokenizer = prepared.tokenizer()?;
    let encode = |text| {
        tokenizer.encode_with_options(
            text,
            TokenizationOptions {
                add_special: false,
                parse_special: true,
            },
        )
    };
    let prompt = encode(
        "<|im_start|>user\nWhat is a large language model, and what are some recent architectures? Explain them.<|im_end|>\n",
    )?;
    let prefix = encode("<|im_start|>assistant\n<think></think>")?;
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), config)?;
    let mut short = Vec::new();
    for allowance in [64, 1024] {
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[bos],
            TextResources::default(),
            GenerationControl::default(),
        )?;
        session.step(
            RealtimeInput::Text(&prompt),
            RealtimeTokenBudget::Unlimited,
            GenerationControl::default(),
        )?;
        let mut tokens = Vec::new();
        let mut terminal = None;
        for used in 0..allowance {
            let output = session.step(
                if used == 0 {
                    RealtimeInput::Generate(&prefix)
                } else {
                    RealtimeInput::Poll
                },
                RealtimeTokenBudget::Remaining(allowance - used),
                GenerationControl::default(),
            )?;
            assert_eq!(output.output_tokens, 1);
            assert!(output.audio.is_empty());
            tokens.extend(output.tokens);
            if output.done {
                terminal = Some((used + 1, output.output_limit_reached));
                break;
            }
        }
        let (used, limited) =
            terminal.context("original response must terminate within its allowance")?;
        let text = tokenizer.decode(&tokens)?;
        eprintln!(
            "explanation allowance={allowance}, shared_slots={used}, limited={limited:?}, text={text:?}"
        );
        eprintln!("explanation allowance={allowance}, token_ids={tokens:?}");
        assert_eq!(limited, Some(allowance == 64));
        if allowance == 64 {
            assert_eq!(used, allowance);
            short = tokens;
        } else {
            assert!(used > 64 && used < allowance);
            assert!(
                tokens.starts_with(&short),
                "larger allowance must extend the identical greedy answer, not change its prefix"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires paired original GGUFs and four explicitly selected JSON sources"]
fn original_realtime_retains_backbone_context_and_prefills_only_the_new_turn() -> anyhow::Result<()>
{
    fn reply(
        session: &mut onnx_genai_engine::realtime::RealtimeSession<'_>,
        prefix: &[u32],
    ) -> anyhow::Result<(Vec<u32>, bool)> {
        let mut tokens = Vec::new();
        for remaining in (1..=64).rev() {
            let output = session.step(
                if remaining == 64 {
                    RealtimeInput::Generate(prefix)
                } else {
                    RealtimeInput::Poll
                },
                RealtimeTokenBudget::Remaining(remaining),
                GenerationControl::default(),
            )?;
            assert_eq!(
                output.output_tokens, 1,
                "original source counts one shared slot per generated quantum"
            );
            tokens.extend(output.tokens);
            assert!(output.audio.is_empty());
            if output.done {
                return Ok((
                    tokens,
                    output
                        .output_limit_reached
                        .context("original source must publish terminal provenance")?,
                ));
            }
        }
        anyhow::bail!("original realtime workflow failed to end at its explicit 64-slot allowance")
    }

    let config = original_config(2048)?;
    let prepared = Engine::prepare_model_source(
        &source_path("LFM3_OMNI_GGUF")?,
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
        .context("admit original BOS")?;
    let tokenizer = prepared.tokenizer()?;
    let encode = |text| {
        tokenizer.encode_with_options(
            text,
            TokenizationOptions {
                add_special: false,
                parse_special: true,
            },
        )
    };
    let prefix = encode("<|im_start|>assistant\n<think></think>")?;
    let remember =
        encode("<|im_start|>user\nRemember my secret code 39187. Reply only Noted.<|im_end|>\n")?;
    let question = encode(
        "<|im_start|>user\nWhat is my secret code? Reply only with the five digits.<|im_end|>\n",
    )?;
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), config)?;
    let workflow = engine
        .package_workflow()
        .context("original source has an executable workflow")?;
    let onnx_genai_metadata::WorkflowStep::Loop { steps, .. } = &workflow.steps[0] else {
        anyhow::bail!("original quantum must carry its committed session state");
    };
    let control = steps
        .iter()
        .find_map(|step| match step {
            onnx_genai_metadata::WorkflowStep::Branch { cases, outputs, .. }
                if cases.contains_key("6") =>
            {
                Some(outputs)
            }
            _ => None,
        })
        .context("original source must declare its Generate control branch")?;
    assert!(
        control.values().any(|output| output.cases.get("6")
            == Some(&workflow.state["rng"].initializer)
            && output.cases.get("7").is_some_and(|cell| cell == "rng")),
        "Generate must reset response-local sampling, while Poll carries the evolving RNG"
    );
    let backbone = workflow
        .state
        .iter()
        .filter(|(cell, _)| cell.starts_with("decoder."))
        .collect::<Vec<_>>();
    assert!(
        !backbone.is_empty(),
        "cache-preservation check requires actual backbone state"
    );
    for (cell, state) in backbone {
        assert!(
            !control
                .values()
                .any(|output| output.cases.get("6") == Some(&state.initializer)),
            "Generate must retain backbone state {cell}, not reset its cache to the initializer"
        );
    }
    {
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[bos],
            TextResources::default(),
            GenerationControl::default(),
        )?;
        let input = session.step(
            RealtimeInput::Text(&remember),
            RealtimeTokenBudget::Unlimited,
            GenerationControl::default(),
        )?;
        assert_eq!(input.prompt_tokens, remember.len());
        eprintln!(
            "first new-input stages: {:?}",
            session
                .workflow_performance_diagnostic()
                .last_stage_elapsed_ns
        );
        let (_, limited) = reply(&mut session, &prefix)?;
        let footer = encode(if limited { "<|im_end|>\n" } else { "\n" })?;
        let next = session.step(
            RealtimeInput::Text(&question),
            RealtimeTokenBudget::Unlimited,
            GenerationControl::default(),
        )?;
        assert_eq!(
            next.prompt_tokens,
            question.len() + footer.len(),
            "new-turn prefill must contain only the new message and trained previous-turn closure, never replay the transcript"
        );
        eprintln!(
            "retained new-input stages: {:?}",
            session
                .workflow_performance_diagnostic()
                .last_stage_elapsed_ns
        );
        let (tokens, limited) = reply(&mut session, &prefix)?;
        let answer = tokenizer.decode(&tokens)?;
        eprintln!(
            "retained-context answer={answer:?}, new_prompt_tokens={}, limited={limited}",
            next.prompt_tokens
        );
        assert!(
            answer.contains("39187"),
            "backbone must retain the previous turn's code: {answer:?}"
        );
        assert!(
            !limited,
            "a five-digit answer must finish naturally within the explicit allowance"
        );
    }
    let (mut fresh, _) = engine.open_realtime_session(
        RealtimeMode::Realtime,
        &[bos],
        TextResources::default(),
        GenerationControl::default(),
    )?;
    fresh.step(
        RealtimeInput::Text(&question),
        RealtimeTokenBudget::Unlimited,
        GenerationControl::default(),
    )?;
    let (tokens, _) = reply(&mut fresh, &prefix)?;
    let control = tokenizer.decode(&tokens)?;
    eprintln!("fresh-context control={control:?}");
    assert!(
        !control.contains("39187"),
        "fresh-session control must not know the prior session's secret"
    );
    Ok(())
}
