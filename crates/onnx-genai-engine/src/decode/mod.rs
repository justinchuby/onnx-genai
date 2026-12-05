//! Engine-side decode policy and ORT decode-step adapters.
//!
//! The ORT crate owns a single forward pass and its runtime KV buffers. This
//! module converts engine token context into those low-level calls and exposes
//! [`DecodeBackend`] as the seam used by engine generation policy.
//! [`ModelDecodePath`] is only the model-I/O selection enum; despite the older
//! issue wording, it is not the boundary trait. Multi-step generation, token
//! selection, stopping, constraints, and KV-management policy remain in the
//! engine.

use crate::logits_batch::{LogitsBatch, LogitsRow};

use crate::config::{GenerateOptions, SessionId};
use crate::kv_bridge::{KvModelInfo, mirror_present_kv_to_pages};
use crate::logits::{ProcessorChain, ProcessorContext, TokenId};
use crate::processors::select_next_token_with_rng;
use crate::sampling::SamplingRng;
use crate::session::{DraftModel, DraftSession, EngineSession};
use anyhow::Context;
use onnx_genai_kv::{KvCacheOps, PagedKvCache};
use onnx_genai_metadata::{InferenceMetadata, LoopStatePair, PositionProgram};
use onnx_genai_model_io::Value;
use onnx_genai_model_io::decode_contract::name_contains_past_key_value;
use onnx_genai_model_io::{DataType, GraphIo, TensorInfo};
use onnx_genai_ort::{
    DecodeKvMode, DecodeSession, DecodeSessionOptions, DeviceSampleParams, Session,
    StaticCacheDecodeOptions, StaticCacheDecodeSession,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

mod logits;
mod metadata;
mod resolved_io;
mod state;
mod step;
mod token_sampling;
mod values;

#[cfg(test)]
mod tests;

pub(crate) use logits::extract_logits_sequence_with_io;
#[cfg(test)]
pub(crate) use logits::extract_next_token_logits_from_outputs;
#[cfg(feature = "native-backend")]
pub(crate) use metadata::{KeySequenceLengthsPolicy, key_sequence_lengths_policy};
pub(crate) use metadata::{
    SharedKvOffer, detect_model_decode_path, graph_accepts_padded_past,
    graph_uses_explicit_kv_length_attention, sink_tokens_from_metadata,
    sliding_window_from_metadata,
};
pub(crate) use state::{DecodeState, DecodeTurnBaseline};
pub(crate) use step::{run_decode_session_logits, run_decode_step};
pub(crate) use token_sampling::{
    DraftProposalRequest, apply_paged_sliding_window, next_session_token_argmax,
    next_session_token_logits, next_session_token_logits_and_hidden,
    next_session_token_logits_and_hiddens, next_session_token_sampled, propose_draft_tokens,
};
pub(crate) use values::{clone_value, is_kv_input};

use logits::{extract_logits_value_next, extract_logits_value_sequence};

#[derive(Debug, Clone)]
/// Model-I/O strategy used to construct the appropriate [`DecodeBackend`].
pub(crate) enum ModelDecodePath {
    /// Explicit generic static-cache execution. Metadata loading no longer
    /// selects this path; callers must opt into the low-level static-cache API.
    #[allow(dead_code)]
    StaticCache {
        max_len: usize,
    },
    PastPresent {
        shared_buffer: bool,
        max_len: Option<usize>,
        sliding_window: Option<usize>,
        /// Number of pinned leading attention-sink tokens (StreamingLLM), kept
        /// alongside the sliding window. `None`/`0` disables sink retention.
        sink_tokens: Option<usize>,
    },
    Generic,
}

impl ModelDecodePath {
    /// One-line summary of the decode path actually chosen, for startup
    /// reporting.
    ///
    /// This exists because the choice is invisible at the call site and silently
    /// changes what a measurement means. ORT CUDA-graph capture needs **two**
    /// things, and only one of them is the `enable_cuda_graph` request: the
    /// decode session captures only on `DecodeKvMode::SharedBuffer` (see
    /// `will_sample_on_device`). `PastPresent { shared_buffer: false }` rebinds a
    /// growing past every step, so it runs uncaptured no matter what the session
    /// options say, and per-token cost scales with context.
    ///
    /// Measured consequence: a native-vs-ORT benchmark can put captured,
    /// fixed-capacity native against uncaptured, growing-KV ORT and read like a
    /// backend comparison. Nothing in the output said so before this line.
    pub fn summary(&self) -> String {
        match self {
            Self::StaticCache { max_len } => {
                format!("static-cache max_len={max_len}")
            }
            Self::PastPresent {
                shared_buffer,
                max_len,
                sliding_window,
                sink_tokens,
            } => {
                let kv = if *shared_buffer {
                    "shared-buffer (fixed capacity, capture-eligible)"
                } else {
                    "zero-copy-rebind (growing past, capture-ineligible)"
                };
                let mut out = format!("past-present kv={kv}");
                if let Some(max_len) = max_len {
                    out.push_str(&format!(" max_len={max_len}"));
                }
                if let Some(window) = sliding_window {
                    out.push_str(&format!(" sliding_window={window}"));
                }
                if let Some(sinks) = sink_tokens {
                    out.push_str(&format!(" sink_tokens={sinks}"));
                }
                out
            }
            Self::Generic => "generic".to_string(),
        }
    }
}

/// Engine-facing boundary over low-level ORT forward-pass/KV-buffer sessions.
///
/// Implementations produce logits and maintain or rewind their local KV buffer
/// cursor. Callers decide which tokens to feed, when to stop, and how logical
/// KV state participates in generation.
pub(crate) trait DecodeBackend {
    fn decode(&mut self, token_ids: &[TokenId], past_len: usize) -> anyhow::Result<LogitsBatch>;
    /// Greedy fast path: run the decode step and return only the argmax token
    /// id of the final position, or `None` when this backend cannot select the
    /// token internally (the caller then falls back to [`Self::decode`] plus
    /// host-side sampling). Only valid when no logit processors run and greedy
    /// sampling is requested — the caller must enforce those preconditions.
    fn decode_argmax(
        &mut self,
        _token_ids: &[TokenId],
        _past_len: usize,
    ) -> anyhow::Result<Option<u32>> {
        Ok(None)
    }
    /// Whether [`Self::decode_argmax`] can select the token internally. Backends
    /// return `false` unless they support the fast path so callers can decide
    /// without triggering the step's side effects.
    fn supports_argmax(&self) -> bool {
        false
    }
    fn decode_sampled(
        &mut self,
        _token_ids: &[TokenId],
        _past_len: usize,
        _params: &DeviceSampleParams,
    ) -> anyhow::Result<Option<u32>> {
        Ok(None)
    }
    fn supports_sampled(&self) -> bool {
        false
    }
}

#[allow(clippy::large_enum_variant)]
enum DecodeRunner {
    StaticCache(StaticCacheDecodeSession<'static>),
    PastPresent(DecodeSession<'static>),
    // Kept for the planned native DecodeState runner construction path.
    #[cfg_attr(feature = "native-backend", allow(dead_code))]
    #[cfg(feature = "native-backend")]
    Native(crate::native_decode::NativeDecodeSession),
}

impl DecodeRunner {
    fn as_backend(&mut self) -> &mut dyn DecodeBackend {
        match self {
            DecodeRunner::StaticCache(runner) => runner,
            DecodeRunner::PastPresent(runner) => runner,
            #[cfg(feature = "native-backend")]
            DecodeRunner::Native(runner) => runner,
        }
    }

    fn supports_argmax(&self) -> bool {
        match self {
            DecodeRunner::StaticCache(runner) => runner.supports_argmax(),
            DecodeRunner::PastPresent(runner) => runner.supports_argmax(),
            #[cfg(feature = "native-backend")]
            DecodeRunner::Native(runner) => runner.supports_argmax(),
        }
    }

    /// The native runner iff it carries recurrent (Gated-DeltaNet SSM / conv1d)
    /// state, for the speculative recurrent-state commit. Every other runner —
    /// and a pure-dense native runner — answers `None`, so the commit machinery
    /// stays inert outside hybrid recurrent targets.
    #[cfg(feature = "native-backend")]
    fn native_recurrent_mut(&mut self) -> Option<&mut crate::native_decode::NativeDecodeSession> {
        match self {
            DecodeRunner::Native(runner) if runner.has_recurrent_state() => Some(runner),
            _ => None,
        }
    }

    fn supports_sampled(&self) -> bool {
        match self {
            DecodeRunner::PastPresent(runner) => runner.supports_sampled(),
            _ => false,
        }
    }
}

// A logical provider step is the narrowest exposed ORT execution boundary.
// Keep each physical step distinct (static-cache decode may loop), and disclose
// unknown completed work when this boundary fails during internal binding/readback.
fn observed_provider_step<T>(
    tokens: usize,
    total_len: usize,
    run: impl FnOnce() -> onnx_genai_ort::Result<T>,
) -> onnx_genai_ort::Result<T> {
    let observation = crate::execution_metrics::ForwardObservation::new(
        crate::execution_metrics::ExecutedTokens(tokens),
        crate::execution_metrics::SequenceLength(total_len),
        crate::execution_metrics::ForwardRows(1),
    );
    match run() {
        Ok(value) => {
            observation.completed();
            Ok(value)
        }
        Err(error) => {
            crate::execution_metrics::uncovered_operation();
            Err(error)
        }
    }
}

impl DecodeBackend for DecodeSession<'static> {
    fn decode(&mut self, token_ids: &[TokenId], past_len: usize) -> anyhow::Result<LogitsBatch> {
        let total_len = past_len + token_ids.len();
        let input_ids = token_ids
            .iter()
            .map(|&id| i64::from(id))
            .collect::<Vec<_>>();
        let attention_mask = vec![1_i64; total_len];
        let position_ids = (past_len..total_len)
            .map(|pos| i64::try_from(pos).context("position id exceeds i64 range"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let logits = observed_provider_step(token_ids.len(), total_len, || {
            self.step(&input_ids, &attention_mask, &position_ids)
        })?;
        let _extract = onnx_genai_ort::prof_span!("engine.logits_to_vec");
        extract_logits_value_sequence(&logits).map(LogitsBatch::from_host_rows)
    }

    fn decode_argmax(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<Option<u32>> {
        let prepare_span = onnx_genai_ort::prof_span!("engine.ort_prepare_inputs");
        let total_len = past_len + token_ids.len();
        let input_ids = token_ids
            .iter()
            .map(|&id| i64::from(id))
            .collect::<Vec<_>>();
        let attention_mask = vec![1_i64; total_len];
        let position_ids = (past_len..total_len)
            .map(|pos| i64::try_from(pos).context("position id exceeds i64 range"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        drop(prepare_span);
        let token = observed_provider_step(token_ids.len(), total_len, || {
            self.step_argmax(&input_ids, &attention_mask, &position_ids)
        })?;
        Ok(Some(token))
    }

    fn supports_argmax(&self) -> bool {
        true
    }

    fn decode_sampled(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        params: &DeviceSampleParams,
    ) -> anyhow::Result<Option<u32>> {
        let total_len = past_len + token_ids.len();
        let input_ids = token_ids
            .iter()
            .map(|&id| i64::from(id))
            .collect::<Vec<_>>();
        let attention_mask = vec![1_i64; total_len];
        let position_ids = (past_len..total_len)
            .map(|pos| i64::try_from(pos).context("position id exceeds i64 range"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Some(observed_provider_step(
            token_ids.len(),
            total_len,
            || self.step_sampled(&input_ids, &attention_mask, &position_ids, params),
        )?))
    }

    fn supports_sampled(&self) -> bool {
        self.will_sample_on_device()
    }
}

impl DecodeBackend for StaticCacheDecodeSession<'static> {
    fn decode(&mut self, token_ids: &[TokenId], _past_len: usize) -> anyhow::Result<LogitsBatch> {
        let input_ids = token_ids
            .iter()
            .map(|&id| i64::from(id))
            .collect::<Vec<_>>();
        if self.current_len() == 0 {
            let position_ids = (0..input_ids.len())
                .map(|pos| i64::try_from(pos).context("position id exceeds i64 range"))
                .collect::<anyhow::Result<Vec<_>>>()?;
            let logits = observed_provider_step(input_ids.len(), input_ids.len(), || {
                self.prefill(&input_ids, &position_ids)
            })?;
            extract_logits_value_sequence(&logits).map(LogitsBatch::from_host_rows)
        } else {
            let mut logits = Vec::with_capacity(input_ids.len());
            for &token in &input_ids {
                let pos =
                    i64::try_from(self.current_len()).context("position id exceeds i64 range")?;
                let value =
                    observed_provider_step(1, self.current_len().saturating_add(1), || {
                        self.step(&[token], &[pos])
                    })?;
                logits.push(extract_logits_value_next(&value)?);
            }
            Ok(LogitsBatch::from_host_rows(logits))
        }
    }
}
