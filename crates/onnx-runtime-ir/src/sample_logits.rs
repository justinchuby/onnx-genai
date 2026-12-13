//! Internal device-portable logits sampling operator (`pkg.nxrt._private::SampleLogits`).
//!
//! Contract:
//! - Input 0 (`logits`): contiguous `Float32` tensor with shape `[vocab]`, `[1, vocab]`,
//!   or `[1, 1, vocab]` (`vocab >= 1`).
//! - Input 1 (`params`): contiguous `Float32` tensor with shape `[7]`:
//!   `[temperature, top_k as f32, top_p, min_p, greedy_flag (0.0 or 1.0), rng_value, temperature_last_flag (0.0 or 1.0)]`.
//!   When `temperature_last_flag != 0.0`, stages run in `llama.cpp` / `SamplerSequence::DEFAULT`
//!   order (`TopK -> TopP -> MinP -> Temperature`); otherwise `Temperature -> TopK -> TopP -> MinP`.
//! - Output 0 (`result`): contiguous `Int32` tensor with shape `[2]`:
//!   `[selected_token_id, non_finite_flag (0 or 1)]`.
//!
//! Any execution provider (Metal, CUDA, CPU, WebGPU) may claim this operator
//! through the standard kernel/graph-partition registry without custom C ABI
//! extensions.

/// Internal operator name under [`crate::RUNTIME_DOMAIN`].
pub const OP: &str = "SampleLogits";

/// Number of `f32` parameter elements in input 1 (`params`).
pub const PARAMS_LEN: usize = 7;

/// Number of `i32` output elements in output 0 (`result`: `[token_id, non_finite]`).
pub const RESULT_LEN: usize = 2;

/// Maximum `top_k` handled directly by the fast single-pass device sampler.
pub const MAX_FAST_TOP_K: usize = 64;

/// Encode canonical sampling parameters into the fixed `[7]` `f32` tensor payload.
#[inline]
pub fn encode_params(
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    greedy: bool,
    rng_value: f32,
    temperature_last: bool,
) -> [f32; PARAMS_LEN] {
    [
        temperature,
        top_k as f32,
        top_p,
        min_p,
        if greedy { 1.0 } else { 0.0 },
        rng_value,
        if temperature_last { 1.0 } else { 0.0 },
    ]
}

/// Extract the vocabulary extent from a single-row logits shape (`[V]`, `[1, V]`,
/// or `[1, 1, V]`), returning `None` for empty or multi-row shapes.
#[inline]
pub fn single_row_vocab(shape: &[usize]) -> Option<usize> {
    match *shape {
        [v] | [1, v] | [1, 1, v] if v > 0 => Some(v),
        _ => None,
    }
}
