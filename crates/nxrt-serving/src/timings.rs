//! llama.cpp timing fields rendered from engine-owned measurements.
use nxrt_engine::GenerationTimings;
use serde_json::{Value, json};

pub fn render(sample: GenerationTimings) -> Value {
    let prompt_ms = sample.prompt_elapsed.as_secs_f64() * 1000.0;
    let predicted_ms = if sample.generated_tokens > 0 {
        (sample.generation_elapsed.as_secs_f64() * 1000.0).max(0.001)
    } else {
        0.0
    };
    // The first token comes from the final prompt forward, so generation
    // throughput counts subsequent decode steps, as in pinned llama.cpp.
    let steps = sample.generated_tokens.saturating_sub(1);
    let per_token = |ms: f64, count: usize| if count > 0 { ms / count as f64 } else { 0.0 };
    let per_second = |ms: f64, count: usize| {
        if ms > 0.0 {
            count as f64 * 1000.0 / ms
        } else {
            0.0
        }
    };
    let mut wire = json!({
        "cache_n":sample.cached_prompt_tokens,
        "prompt_n":sample.prompt_tokens,
        "prompt_ms":prompt_ms,
        "prompt_per_token_ms":per_token(prompt_ms,sample.prompt_tokens),
        "prompt_per_second":per_second(prompt_ms,sample.prompt_tokens),
        "predicted_n":sample.generated_tokens,
        "predicted_ms":predicted_ms,
        "predicted_per_token_ms":per_token(predicted_ms,steps),
        "predicted_per_second":per_second(predicted_ms,steps)
    });
    if let Some(stats) = sample.speculative.filter(|stats| stats.proposed_tokens > 0) {
        wire["draft_n"] = json!(stats.proposed_tokens);
        wire["draft_n_accepted"] = json!(stats.accepted_tokens);
    }
    wire
}
