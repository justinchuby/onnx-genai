//! Pure CUDA native-decode layout, sizing, and graph-capture policy helpers.
//!
//! Kept separate from the device-execution state machine in `cuda.rs` so
//! layout selection, KV capacity clamping, prefill query-width bucketing, and
//! capture-safety decisions can be reasoned about and unit-tested without CUDA
//! runtime state.

use super::kv_commit::KvCommitLayout;
use anyhow::{Context, bail};
use onnx_genai_metadata::KvOwnership;
use onnx_runtime_ir::DataType;

/// Below this the forward is so cheap that the padded rows cost more than the
/// recompile they avoid.
pub(crate) const MIN_PREFILL_QUERY_WIDTH: usize = 16;

/// How many distinct query widths a prefill is allowed to use, from the chunk
/// width down.
///
/// The kernel cache keeps a bounded number of compiled variants per node and
/// evicts the rest, so a shape set larger than that bound thrashes instead of
/// caching. Raising the bound is not the answer — a retained variant owns device
/// scratch, and a bound wide enough for eight prefill widths pushed a
/// 5.5k-token prompt past the mapped-memory ceiling. So the ladder is sized to
/// fit the bound that exists: three prefill widths, leaving one slot for the
/// single-token decode shape.
///
/// Keeping it above one is what stops a short prompt from paying for a full
/// chunk of arithmetic.
pub(crate) const PREFILL_QUERY_WIDTH_STEPS: usize = 3;

/// Resolve the physical KV-cache layout for the native CUDA binding layer.
///
/// The authoritative source is the model's [`DecoderAbi::kv_layout`] descriptor
/// (a seq-major descriptor selects [`KvCommitLayout::SeqMajor`]). Absent metadata
/// means head-major, preserving the historical behavior exactly. The
/// `ONNX_GENAI_CUDA_KV_LAYOUT` environment variable (`seq_major` / `bsnh` vs
/// `head_major` / `bnsh`) overrides the descriptor for residency diagnostics; it
/// never changes which kernels run, only how the binding layer accounts for and
/// commits residency.
pub(crate) fn resolve_cuda_kv_layout(
    metadata: Option<&onnx_genai_metadata::KvCacheLayout>,
) -> KvCommitLayout {
    if let Ok(value) = std::env::var("ONNX_GENAI_CUDA_KV_LAYOUT") {
        match value.trim().to_ascii_lowercase().as_str() {
            "seq_major" | "seq-major" | "bsnh" => return KvCommitLayout::SeqMajor,
            "head_major" | "head-major" | "bnsh" => return KvCommitLayout::HeadMajor,
            _ => {}
        }
    }
    match metadata.and_then(|layout| layout.gqa_attribute_value()) {
        Some(1) => KvCommitLayout::SeqMajor,
        _ => KvCommitLayout::HeadMajor,
    }
}

/// Structural safety inputs for whole-step CUDA graph capture.
///
/// The runtime decline machinery in `DecodeCudaState::new` remains the final
/// safety net: if a would-be capture still carries a dynamic auxiliary seam it
/// is transparently declined and decode continues eagerly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct GraphCaptureStructuralSafety {
    /// Decode runs on a CUDA device (device-resident, replayable bindings).
    pub(crate) device_is_cuda: bool,
    /// KV cache is owned/device-resident (not a borrowed shared-KV proposer).
    pub(crate) kv_ownership: KvOwnership,
}

impl GraphCaptureStructuralSafety {
    /// True when structural conditions make whole-step capture safe to attempt.
    #[cfg(test)]
    pub(crate) fn is_capture_safe(self) -> bool {
        self.device_is_cuda && self.kv_ownership == KvOwnership::Owned
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct GraphCaptureDecision {
    enabled: bool,
    decline_reason: Option<String>,
}

impl GraphCaptureDecision {
    pub(crate) fn enabled() -> Self {
        Self {
            enabled: true,
            decline_reason: None,
        }
    }

    pub(crate) fn declined(predicate: &str, detail: impl std::fmt::Display) -> Self {
        Self {
            enabled: false,
            decline_reason: Some(format!(
                "predicate `{predicate}` declined capture: {detail}"
            )),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[cfg(test)]
    pub(crate) fn decline_reason(&self) -> Option<&str> {
        self.decline_reason.as_deref()
    }

    pub(crate) fn decline_if_enabled(&mut self, predicate: &str, detail: impl std::fmt::Display) {
        if self.enabled {
            *self = Self::declined(predicate, detail);
        }
    }

    pub(crate) fn into_decline_reason(self) -> Option<String> {
        self.decline_reason
    }
}

/// Resolve whether whole-step CUDA graph capture should be attempted for the
/// native decode path, honoring explicit overrides before the structural
/// auto-decision.
///
/// Precedence:
/// 0. Live weight offload (`ONNX_GENAI_WEIGHT_OFFLOAD=1`) forces capture OFF
///    **only when its paging path is not stable-VA**. The legacy pager's
///    alloc/copy/free ops return a different device pointer per page-in, and a
///    captured graph bakes pointers into its recorded nodes, so the two are
///    mutually exclusive on that path (the decision records the named predicate).
///    When offload runs on the stable virtual-address VMM path (issue #716),
///    every retained weight keeps a reserved-once device VA whose physical
///    granules are remapped underneath, which is capture-safe, so this no longer
///    forces capture OFF and the normal precedence below applies.
/// 1. Programmatic `NativeDecodeCudaOptions::graph_capture` (`Some`) wins next.
/// 2. An explicitly-set `ONNX_GENAI_CUDA_GRAPH` env var (`=0` forces OFF, `=1`
///    forces ON) is honored next.
/// 3. When neither is set, auto-decide from `structural` safety: attempt capture
///    only when the decode topology is structurally graph-safe.
pub(crate) fn resolve_graph_capture_decision(
    programmatic: Option<bool>,
    env_explicit: bool,
    env_value: bool,
    structural: GraphCaptureStructuralSafety,
    weight_offload_enabled: bool,
    weight_offload_stable_va: Option<bool>,
) -> GraphCaptureDecision {
    let stable_va_safe = weight_offload_stable_va == Some(true);
    if weight_offload_enabled && !stable_va_safe {
        let source = match weight_offload_stable_va {
            Some(false) => "effective offload policy: pointer-unstable paging path",
            None => "caller default, cuda_offload_policy not supplied (unwrap_or false)",
            Some(true) => unreachable!("stable_va_safe would be true"),
        };
        return GraphCaptureDecision::declined(
            "weight_offload_enabled && !weight_offload_stable_va",
            format_args!(
                "weight_offload_enabled={weight_offload_enabled} \
                 weight_offload_stable_va={stable_va_safe} (source: {source})"
            ),
        );
    }
    if let Some(explicit) = programmatic {
        return if explicit {
            GraphCaptureDecision::enabled()
        } else {
            GraphCaptureDecision::declined(
                "NativeDecodeCudaOptions::graph_capture",
                "the programmatic override is Some(false)",
            )
        };
    }
    if env_explicit {
        return if env_value {
            GraphCaptureDecision::enabled()
        } else {
            GraphCaptureDecision::declined(
                "ONNX_GENAI_CUDA_GRAPH",
                "the process-wide runtime configuration captured an explicit value of 0 on first use",
            )
        };
    }
    if !structural.device_is_cuda {
        return GraphCaptureDecision::declined(
            "GraphCaptureStructuralSafety::device_is_cuda",
            "the decode device is not CUDA",
        );
    }
    if structural.kv_ownership != KvOwnership::Owned {
        return GraphCaptureDecision::declined(
            "GraphCaptureStructuralSafety::kv_ownership",
            format_args!(
                "KV ownership is {:?}, but capture requires Owned",
                structural.kv_ownership
            ),
        );
    }
    GraphCaptureDecision::enabled()
}

#[cfg(test)]
pub(crate) fn resolve_graph_capture_enabled(
    programmatic: Option<bool>,
    env_explicit: bool,
    env_value: bool,
    structural: GraphCaptureStructuralSafety,
    weight_offload_enabled: bool,
    weight_offload_stable_va: Option<bool>,
) -> bool {
    resolve_graph_capture_decision(
        programmatic,
        env_explicit,
        env_value,
        structural,
        weight_offload_enabled,
        weight_offload_stable_va,
    )
    .is_enabled()
}

/// Widen the query-seq axis of a token/position binding shape (the LAST axis:
/// `[1, 1]` → `[1, M]`, `[rank, 1, 1]` → `[rank, 1, M]`) to `M`, for the padded
/// fixed-M verify bindings. Returns `None` when the shape is empty or the axis
/// being widened is not currently `1` (so the caller declines verify capture
/// rather than mis-shaping a binding). No hardcoded dims — the width comes from
/// `num_speculative_tokens + 1`.
pub(crate) fn widen_query_last(shape: &[usize], m: usize) -> Option<Vec<usize>> {
    let last = shape.len().checked_sub(1)?;
    if shape[last] != 1 {
        return None;
    }
    let mut widened = shape.to_vec();
    widened[last] = m;
    Some(widened)
}

/// Widen the query-seq axis of a logits/aux output shape (the `len-2` axis,
/// since a trailing feature dim (vocab/hidden) is last: `[1, 1, vocab]` →
/// `[1, M, vocab]`) to `M`. Returns `None` when the shape has rank < 2 or the
/// query-seq axis is not currently `1` (decline verify capture rather than
/// mis-shape an output binding).
pub(crate) fn widen_query_seq(shape: &[usize], m: usize) -> Option<Vec<usize>> {
    let axis = shape.len().checked_sub(2)?;
    if shape[axis] != 1 {
        return None;
    }
    let mut widened = shape.to_vec();
    widened[axis] = m;
    Some(widened)
}

/// The query width a multi-row forward should actually run at.
///
/// Rounding the width up along an even step ladder up to `cap` bounds the
/// compiled kernel cache shape set while capping wasted arithmetic to at most
/// one step.
pub(crate) fn prefill_query_width(rows: usize, cap: usize) -> usize {
    if rows <= 1 || cap == 0 || rows > cap {
        return rows;
    }
    let step = cap
        .div_ceil(PREFILL_QUERY_WIDTH_STEPS)
        .max(MIN_PREFILL_QUERY_WIDTH);
    rows.div_ceil(step).saturating_mul(step).min(cap).max(rows)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CudaDeviceMemorySnapshot {
    pub(crate) free_bytes: usize,
    pub(crate) total_bytes: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CudaKvCapacity {
    pub(crate) max_len: usize,
    pub(crate) source: String,
    pub(crate) metadata_max_len: Option<usize>,
    pub(crate) device_memory: Option<CudaDeviceMemorySnapshot>,
    pub(crate) bytes_per_token: usize,
}

pub(crate) fn cuda_kv_max_len_from_env() -> anyhow::Result<Option<usize>> {
    match std::env::var("ONNX_GENAI_CUDA_KV_MAX_LEN") {
        Ok(value) => {
            let parsed = value.trim().parse::<usize>().with_context(|| {
                format!("invalid ONNX_GENAI_CUDA_KV_MAX_LEN={value:?}: expected a positive integer")
            })?;
            if parsed == 0 {
                bail!("ONNX_GENAI_CUDA_KV_MAX_LEN must be greater than zero");
            }
            Ok(Some(parsed))
        }
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error).context("read ONNX_GENAI_CUDA_KV_MAX_LEN"),
    }
}

pub(crate) fn checked_shape_bytes(shape: &[usize], dtype: DataType) -> Option<usize> {
    let elements = shape
        .iter()
        .try_fold(1usize, |product, &dim| product.checked_mul(dim))?;
    dtype.checked_storage_bytes(elements)
}

pub(crate) fn resolve_cuda_kv_capacity(
    programmatic_max_len: Option<usize>,
    env_max_len: Option<usize>,
    metadata_max_len: Option<usize>,
    bytes_per_token: usize,
    device_memory: Option<CudaDeviceMemorySnapshot>,
) -> anyhow::Result<CudaKvCapacity> {
    if bytes_per_token == 0 {
        bail!("CUDA KV bytes per token must be greater than zero");
    }
    let (configured, source) = if let Some(max_len) = programmatic_max_len {
        if let Some(metadata_len) = metadata_max_len
            && metadata_len < max_len
        {
            (
                metadata_len,
                format!(
                    "programmatic load_with_cuda_kv_max_len clamped by model.max_sequence_length ({metadata_len})"
                ),
            )
        } else {
            (max_len, "programmatic load_with_cuda_kv_max_len".to_owned())
        }
    } else if let Some(max_len) = env_max_len {
        if let Some(metadata_len) = metadata_max_len
            && metadata_len < max_len
        {
            (
                metadata_len,
                format!(
                    "ONNX_GENAI_CUDA_KV_MAX_LEN clamped by model.max_sequence_length ({metadata_len})"
                ),
            )
        } else {
            (max_len, "ONNX_GENAI_CUDA_KV_MAX_LEN".to_owned())
        }
    } else if let Some(max_len) = metadata_max_len {
        (max_len, "model.max_sequence_length".to_owned())
    } else {
        (
            usize::MAX,
            "unbounded (model.max_sequence_length unavailable)".to_owned(),
        )
    };
    if configured == 0 {
        bail!(
            "derived CUDA KV max length is zero from {source}; free more device memory or set a smaller ONNX_GENAI_CUDA_KV_MAX_LEN/load_with_cuda_kv_max_len value"
        );
    }
    Ok(CudaKvCapacity {
        max_len: configured,
        source,
        metadata_max_len,
        device_memory,
        bytes_per_token,
    })
}

pub(crate) fn cuda_kv_capacity_exceeded_message(
    requested: usize,
    capacity: &CudaKvCapacity,
) -> String {
    let metadata = capacity
        .metadata_max_len
        .map(|value| value.to_string())
        .unwrap_or_else(|| "unavailable".to_owned());
    let memory = capacity
        .device_memory
        .map(|memory| {
            format!(
                "CUDA free={} bytes, total={} bytes",
                memory.free_bytes, memory.total_bytes
            )
        })
        .unwrap_or_else(|| "CUDA free-memory query unavailable".to_owned());
    format!(
        "CUDA KV capacity exceeded: requested context length {requested}, configured max_len {} (source: {}; model.max_sequence_length: {metadata}; {memory}; KV bytes/token: {}). Increase the limit with ONNX_GENAI_CUDA_KV_MAX_LEN or load_with_cuda_kv_max_len if the device has enough VRAM, or reduce prompt/max_new_tokens.",
        capacity.max_len, capacity.source, capacity.bytes_per_token
    )
}
