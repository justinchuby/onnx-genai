use onnx_genai_engine::{Engine, EngineConfig, GeneratePrompt, GenerateRequest, SpeculativeMode};
use onnx_genai_ort::SessionOptions;
use std::path::{Path, PathBuf};

fn tiny_llm() -> anyhow::Result<PathBuf> {
    Ok(Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-llm")
        .canonicalize()?)
}

fn deterministic_engine(
    fixture: &Path,
    speculative_mode: SpeculativeMode,
) -> anyhow::Result<Engine> {
    Engine::from_dir_with_session_options(
        fixture,
        EngineConfig {
            #[cfg(feature = "native-backend")]
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
            #[cfg(feature = "native-backend")]
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            #[cfg(not(feature = "native-backend"))]
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
            speculative_mode,
            ..Default::default()
        },
        SessionOptions::default().with_intra_op_threads(1),
    )
}

fn greedy_request(prompt: GeneratePrompt, max_new_tokens: usize) -> GenerateRequest {
    let mut request = GenerateRequest::new(prompt);
    request.options.max_new_tokens = max_new_tokens;
    request.options.temperature = 0.0;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request
}

#[test]
fn prompt_lookup_greedy_matches_plain_greedy_exactly() -> anyhow::Result<()> {
    let fixture = tiny_llm()?;
    let mut baseline = deterministic_engine(&fixture, SpeculativeMode::None)?;
    let mut prompt_lookup = deterministic_engine(
        &fixture,
        SpeculativeMode::PromptLookup {
            ngram: 1,
            max_tokens: 4,
        },
    )?;
    let mut request = greedy_request(GeneratePrompt::Text("hello".to_string()), 12);
    request.options.top_logprobs = Some(3);

    let expected = baseline.generate(request.clone())?;
    let actual = prompt_lookup.generate(request)?;
    let stats = prompt_lookup.last_speculative_stats();

    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.logprobs, expected.logprobs);
    assert_eq!(actual.finish_reason, expected.finish_reason);
    assert!(stats.proposed_tokens > 0);
    assert!(
        stats.accepted_tokens < stats.proposed_tokens,
        "fixture should exercise correction after a rejected proposal: {stats:?}"
    );
    Ok(())
}

#[test]
fn prompt_lookup_accepts_multiple_tokens_on_repetitive_context() -> anyhow::Result<()> {
    let fixture = tiny_llm()?;
    let prompt = vec![3, 26, 11, 9, 29, 3, 26, 11, 9, 29];
    let request = greedy_request(GeneratePrompt::TokenIds(prompt), 4);
    let mut baseline = deterministic_engine(&fixture, SpeculativeMode::None)?;
    let mut prompt_lookup = deterministic_engine(
        &fixture,
        SpeculativeMode::PromptLookup {
            ngram: 1,
            max_tokens: 4,
        },
    )?;

    let expected = baseline.generate(request.clone())?;
    let actual = prompt_lookup.generate(request)?;
    let stats = prompt_lookup.last_speculative_stats();

    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.finish_reason, expected.finish_reason);
    assert!(stats.accepted_tokens >= 2, "{stats:?}");
    assert!(stats.multi_token_accepts >= 1, "{stats:?}");
    Ok(())
}

#[test]
fn adaptive_p_feedback_survives_speculative_rejection_and_retry() -> anyhow::Result<()> {
    use onnx_genai_engine::{AdaptivePConfig, SamplerSequence, SamplerStage};
    let fixture = tiny_llm()?;
    let mut baseline = deterministic_engine(&fixture, SpeculativeMode::None)?;
    let mut speculative = deterministic_engine(
        &fixture,
        SpeculativeMode::PromptLookup {
            ngram: 1,
            max_tokens: 4,
        },
    )?;
    let mut request = greedy_request(GeneratePrompt::Text("hello".into()), 12);
    // A zero-temperature stage permits the deterministic speculative executor,
    // while the explicit selector still receives and checkpoints every choice.
    request.options.greedy = false;
    request.options.adaptive_p = AdaptivePConfig {
        target: 0.6,
        decay: 0.5,
    };
    request.options.sampler_order = Some(
        SamplerSequence::new(vec![SamplerStage::AdaptiveP, SamplerStage::Temperature]).unwrap(),
    );
    let expected = baseline.generate(request.clone())?;
    let actual = speculative.generate(request)?;
    let stats = speculative.last_speculative_stats();
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.finish_reason, expected.finish_reason);
    assert!(stats.proposed_tokens > 0, "{stats:?}");
    assert!(
        stats.accepted_tokens < stats.proposed_tokens,
        "fixture must reject a proposal: {stats:?}"
    );
    Ok(())
}

#[test]
fn prompt_lookup_processed_target_and_model_logprobs_match_plain() -> anyhow::Result<()> {
    let fixture = tiny_llm()?;
    let mut plain = deterministic_engine(&fixture, SpeculativeMode::None)?;
    let mut lookup = deterministic_engine(
        &fixture,
        SpeculativeMode::PromptLookup {
            ngram: 1,
            max_tokens: 4,
        },
    )?;
    let mut request = greedy_request(GeneratePrompt::TokenIds(vec![4, 4, 4, 4]), 6);
    request.options.top_logprobs = Some(3);
    // The committed distribution, not raw argmax, controls both acceptance
    // and the correction token. Repeated forced IDs guarantee a real draft.
    request
        .options
        .logit_bias
        .insert(4, onnx_genai_engine::logits::LogitBias::Add(1000.0));
    let expected = plain.generate(request.clone())?;
    let actual = lookup.generate(request.clone())?;
    let stats = lookup.last_speculative_stats();
    assert_eq!(actual.token_ids.as_slice(), [4, 4, 4, 4, 4, 4]);
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.logprobs, expected.logprobs);
    assert_eq!(actual.finish_reason, expected.finish_reason);
    assert!(
        stats.proposed_tokens > 0 && stats.accepted_tokens > 0,
        "{stats:?}"
    );
    let retry = lookup.generate(request)?;
    assert_eq!(retry.token_ids, expected.token_ids);
    assert_eq!(retry.logprobs, expected.logprobs);
    Ok(())
}
