use onnx_genai_engine::{Engine, EngineConfig, FinishReason, GeneratePrompt, GenerateRequest};
#[path = "support/speculative_speedup_config.rs"]
mod harness_config;
use harness_config::SpeculativeBenchmarkConfig;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const REQUIRED_SPEEDUP: f64 = 1.5;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn request(prompt: &str, max_new_tokens: usize, speculative_k: usize) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::Text(prompt.to_string()));
    request.options.max_new_tokens = max_new_tokens;
    request.options.temperature = 0.0;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.num_speculative_tokens = Some(speculative_k);
    request
}

fn timed_generate(
    engine: &mut Engine,
    prompt: &str,
    max_new_tokens: usize,
    speculative_k: usize,
) -> anyhow::Result<(onnx_genai_engine::TokenIds, FinishReason, Duration)> {
    let started = Instant::now();
    let result = engine.generate(request(prompt, max_new_tokens, speculative_k))?;
    Ok((result.token_ids, result.finish_reason, started.elapsed()))
}

fn tokens_per_second(tokens: usize, elapsed: Duration) -> f64 {
    tokens as f64 / elapsed.as_secs_f64().max(f64::EPSILON)
}

#[test]
#[ignore = "requires real target/draft models under models/; run scripts/bench_speculative.sh"]
fn speculative_decoding_exceeds_required_speedup_when_models_are_present() -> anyhow::Result<()> {
    let config = SpeculativeBenchmarkConfig::from_env();
    let target = config
        .spec_target
        .clone()
        .unwrap_or_else(|| workspace_root().join("models/tinystories-33m"));
    let draft = config
        .spec_draft
        .clone()
        .unwrap_or_else(|| workspace_root().join("models/tinystories-1m"));
    if !target.exists() || !draft.exists() {
        eprintln!(
            "skipping speculative benchmark: target={} exists={} draft={} exists={}",
            target.display(),
            target.exists(),
            draft.display(),
            draft.exists()
        );
        return Ok(());
    }

    let prompt = &config.spec_prompt;
    let max_new_tokens = config.spec_max_new_tokens;
    let speculative_k = config.spec_k;

    let mut baseline = Engine::from_dir(
        &target,
        EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
            ..EngineConfig::default()
        },
    )?;
    let (baseline_tokens, baseline_finish, baseline_elapsed) =
        timed_generate(&mut baseline, prompt, max_new_tokens, speculative_k)?;

    let mut speculative = Engine::from_dir(
        &target,
        EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
            draft_model: Some(draft.clone()),
            num_speculative_tokens: speculative_k,
            ..EngineConfig::default()
        },
    )?;
    let (spec_tokens, spec_finish, speculative_elapsed) =
        timed_generate(&mut speculative, prompt, max_new_tokens, speculative_k)?;

    assert_eq!(
        baseline_tokens, spec_tokens,
        "speculative greedy output must exactly match target-only greedy tokens"
    );
    assert_eq!(baseline_finish, spec_finish);

    let baseline_token_count = baseline_tokens.len();
    let speculative_token_count = spec_tokens.len();
    let baseline_tps = tokens_per_second(baseline_token_count, baseline_elapsed);
    let speculative_tps = tokens_per_second(speculative_token_count, speculative_elapsed);
    let speedup = speculative_tps / baseline_tps;

    eprintln!(
        "speculative_speedup target={} draft={} tokens={} baseline={:.3}s ({:.2} tok/s) speculative={:.3}s ({:.2} tok/s) speedup={:.3}x k={}",
        target.display(),
        draft.display(),
        baseline_token_count,
        baseline_elapsed.as_secs_f64(),
        baseline_tps,
        speculative_elapsed.as_secs_f64(),
        speculative_tps,
        speedup,
        speculative_k
    );

    if !config.spec_allow_slow {
        assert!(
            speedup >= REQUIRED_SPEEDUP,
            "speculative decoding speedup {speedup:.3}x did not meet {REQUIRED_SPEEDUP:.1}x"
        );
    }

    Ok(())
}
