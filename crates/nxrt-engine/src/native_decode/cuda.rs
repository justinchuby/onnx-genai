use super::*;

pub(crate) use super::cuda_policy::{
    CudaDeviceMemorySnapshot, CudaKvCapacity, GraphCaptureDecision, GraphCaptureStructuralSafety,
    checked_shape_bytes, cuda_kv_capacity_exceeded_message, cuda_kv_max_len_from_env,
    prefill_query_width, resolve_cuda_kv_capacity, resolve_cuda_kv_layout,
    resolve_graph_capture_decision, widen_query_last, widen_query_seq,
};
#[cfg(test)]
pub(crate) use super::cuda_policy::{PREFILL_QUERY_WIDTH_STEPS, resolve_graph_capture_enabled};
use super::kv_commit::{self, KvBindingGeometry, KvCommitLayout};
use crate::config::resolve_native_decode_batch;

static CUDA_STATE_INSTANCE_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

mod kv_growth;
mod scratch;
#[cfg(test)]
mod tests;
mod verify_capture;

pub(crate) use kv_growth::cuda_device_memory_snapshot;
#[cfg(test)]
pub(crate) use kv_growth::kv_growth_byte_layout;
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) use kv_growth::{InPlaceCopyRoute, in_place_copy_route};
use kv_growth::{
    device_present_kv_view, native_cuda_device_barrier, native_cuda_memset_zero,
    read_aux_hidden_last_row,
};
#[cfg(all(test, feature = "native-cuda"))]
use scratch::CUDA_FIXED_COMPLETION_FAILURE;
pub(crate) use scratch::{
    CsaCarryBindingSpec, CsaRecordBindingSpec, CudaFixedStateSnapshot, OwnedCudaScratch,
};
use scratch::{
    CsaRecordLayout, CsaSelectedIndicesLayout, CudaCheckpointGeometry, CudaScratchJournalTelemetry,
    CudaScratchRole, CudaStateIdentity, CudaStateRestorePoison, check_cuda_fixed_restore_stage,
    check_cuda_fixed_undo_stage,
};
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) use scratch::{
    CudaScratchJournalProbe, fail_cuda_fixed_completion, fail_cuda_fixed_restore_and_undo_at,
    fail_cuda_fixed_restore_at, fail_cuda_scratch_allocation_at,
};

fn cuda_step_profile_enabled() -> bool {
    std::env::var_os("ONNX_GENAI_PROFILE_CUDA_DECODE_STEPS").is_some_and(|value| {
        let value = value.to_string_lossy();
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Upper bound on the device-token-loop chain depth `k`, matching the scratch
/// token-log capacity. A small `k` keeps the host stop/EOS checks cheap (at most
/// `k - 1` speculatively-run replays are discarded when generation stops
/// mid-chain) while still amortizing the host token round-trip across the chain.
pub(crate) const DEVICE_TOKEN_LOOP_MAX_K: usize = 16;
/// Default chain depth when `ONNX_GENAI_DEVICE_TOKEN_LOOP` is set to an enabling
/// value without an explicit count (e.g. `1`/`true`/`on`).
const DEVICE_TOKEN_LOOP_DEFAULT_K: usize = 4;

/// Parse the requested device-token-loop chain depth from
/// `ONNX_GENAI_DEVICE_TOKEN_LOOP`. `0`/unset/`false`/`off` disable it; a bare
/// enabling value (`1`/`true`/`yes`/`on`) selects [`DEVICE_TOKEN_LOOP_DEFAULT_K`];
/// an explicit integer `>= 2` selects that depth, clamped to
/// [`DEVICE_TOKEN_LOOP_MAX_K`].
fn device_token_loop_k_from_env() -> usize {
    let Some(value) = std::env::var_os("ONNX_GENAI_DEVICE_TOKEN_LOOP") else {
        return 0;
    };
    let value = value.to_string_lossy();
    let value = value.trim().to_ascii_lowercase();
    match value.as_str() {
        "" | "0" | "false" | "no" | "off" => 0,
        "1" | "true" | "yes" | "on" => DEVICE_TOKEN_LOOP_DEFAULT_K,
        other => match other.parse::<usize>() {
            Ok(0) => 0,
            Ok(1) => DEVICE_TOKEN_LOOP_DEFAULT_K,
            Ok(k) => k.min(DEVICE_TOKEN_LOOP_MAX_K),
            Err(_) => 0,
        },
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct StepOffloadSnapshot {
    materialize_ns: u64,
    htod_ns: u64,
    admit_sync_ns: u64,
    page_ins: u64,
    staging_fill_bytes: u64,
    staging_fill_regions: u64,
    staging_fill_calls: u64,
    materialize_fallback_calls: u64,
    htod_bytes: u64,
    vram_alloc_ns: u64,
    vram_free_ns: u64,
    vram_free_sync_ns: u64,
}

impl StepOffloadSnapshot {
    fn read() -> Self {
        #[cfg(feature = "native-cuda")]
        {
            let stats = nxrt_ep_cuda::global_offload_stats();
            Self {
                materialize_ns: stats.materialize_ns,
                htod_ns: stats.htod_ns,
                admit_sync_ns: stats.admit_sync_ns,
                page_ins: stats.page_ins,
                staging_fill_bytes: stats.staging_fill_bytes,
                staging_fill_regions: stats.staging_fill_regions,
                staging_fill_calls: stats.staging_fill_calls,
                materialize_fallback_calls: stats.materialize_fallback_calls,
                htod_bytes: stats.htod_bytes,
                vram_alloc_ns: stats.vram_alloc_ns,
                vram_free_ns: stats.vram_free_ns,
                vram_free_sync_ns: stats.vram_free_sync_ns,
            }
        }
        #[cfg(not(feature = "native-cuda"))]
        {
            Self::default()
        }
    }

    fn delta(self, before: Self) -> Self {
        Self {
            materialize_ns: self.materialize_ns.saturating_sub(before.materialize_ns),
            htod_ns: self.htod_ns.saturating_sub(before.htod_ns),
            admit_sync_ns: self.admit_sync_ns.saturating_sub(before.admit_sync_ns),
            page_ins: self.page_ins.saturating_sub(before.page_ins),
            staging_fill_bytes: self
                .staging_fill_bytes
                .saturating_sub(before.staging_fill_bytes),
            staging_fill_regions: self
                .staging_fill_regions
                .saturating_sub(before.staging_fill_regions),
            staging_fill_calls: self
                .staging_fill_calls
                .saturating_sub(before.staging_fill_calls),
            materialize_fallback_calls: self
                .materialize_fallback_calls
                .saturating_sub(before.materialize_fallback_calls),
            htod_bytes: self.htod_bytes.saturating_sub(before.htod_bytes),
            vram_alloc_ns: self.vram_alloc_ns.saturating_sub(before.vram_alloc_ns),
            vram_free_ns: self.vram_free_ns.saturating_sub(before.vram_free_ns),
            vram_free_sync_ns: self
                .vram_free_sync_ns
                .saturating_sub(before.vram_free_sync_ns),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct CudaStepWallBreakdown {
    run_ms: f64,
    logits_read_ms: f64,
    capture_check_ms: f64,
    finite_check_ms: f64,
}

struct CudaStepProfile {
    past_len: usize,
    total_len: usize,
    before: StepOffloadSnapshot,
    start: std::time::Instant,
}

impl CudaStepProfile {
    fn begin(past_len: usize, total_len: usize) -> Option<Self> {
        if !cuda_step_profile_enabled() {
            return None;
        }
        // Phase accounting only. This deliberately does not switch on the
        // activation-memory planner, which used to come along with it: the
        // planner re-plans every activation on every run, so it taxed the very
        // decode steps this profiler exists to time. A caller that wants its
        // stats asks for them with `enable_activation_memory_plan_for_process`
        // or `NXRT_ACTIVATION_MEMORY_PLAN=1`.
        nxrt_session::diagnostics::enable_exec_phase_profile_for_process();
        nxrt_session::diagnostics::reset_exec_phase_profile();
        Some(Self {
            past_len,
            total_len,
            before: StepOffloadSnapshot::read(),
            start: std::time::Instant::now(),
        })
    }

    fn finish(self, path: &'static str, wall: CudaStepWallBreakdown) {
        let total_ms = self.start.elapsed().as_secs_f64() * 1_000.0;
        let delta = StepOffloadSnapshot::read().delta(self.before);
        let staging_ms = ns_to_ms(delta.materialize_ns);
        let h2d_ms = ns_to_ms(delta.htod_ns);
        let admit_sync_ms = ns_to_ms(delta.admit_sync_ns);
        let vram_alloc_ms = ns_to_ms(delta.vram_alloc_ns);
        let vram_free_ms = ns_to_ms(delta.vram_free_ns);
        let vram_free_sync_ms = ns_to_ms(delta.vram_free_sync_ns);
        let phase_stats = nxrt_session::diagnostics::exec_phase_stats();
        let phase_ms = |phase: &str| -> f64 {
            phase_stats
                .iter()
                .find_map(|(name, total_ns, _)| (*name == phase).then_some(*total_ns))
                .map(|ns| ns as f64 / 1_000_000.0)
                .unwrap_or(0.0)
        };
        let kernel_host_ms = phase_ms("exec_kernel.compute");
        let build_inputs_ms = phase_ms("exec_kernel.build_inputs");
        let build_inputs_attributed_ms =
            staging_ms + h2d_ms + admit_sync_ms + vram_alloc_ms + vram_free_ms + vram_free_sync_ms;
        let build_inputs_unattributed_ms = (build_inputs_ms - build_inputs_attributed_ms).max(0.0);
        let executor_other_ms = wall.run_ms - build_inputs_ms - kernel_host_ms;
        let run_unattributed_ms = build_inputs_unattributed_ms + executor_other_ms;
        let residual_ms = total_ms
            - staging_ms
            - h2d_ms
            - admit_sync_ms
            - vram_alloc_ms
            - vram_free_ms
            - vram_free_sync_ms
            - kernel_host_ms
            - build_inputs_unattributed_ms
            - executor_other_ms
            - wall.logits_read_ms
            - wall.capture_check_ms
            - wall.finite_check_ms;
        static HEADER: std::sync::Once = std::sync::Once::new();
        HEADER.call_once(|| {
            eprintln!(
                "[onnx-genai-cuda-step] path,past_len,total_len,total_ms,staging_fill_ms,h2d_copy_ms,kernel_host_dispatch_ms,admit_sync_ms,vram_alloc_ms,vram_free_ms,vram_free_sync_ms,build_inputs_unattributed_ms,executor_other_ms,run_unattributed_ms,logits_read_sync_ms,capture_check_ms,finite_check_ms,residual_ms,page_ins,staging_fill_bytes,staging_fill_regions,staging_fill_calls,materialize_fallback_calls,h2d_bytes"
            );
        });
        eprintln!(
            "[onnx-genai-cuda-step] {path},{},{},{total_ms:.3},{staging_ms:.3},{h2d_ms:.3},{kernel_host_ms:.3},{admit_sync_ms:.3},{vram_alloc_ms:.3},{vram_free_ms:.3},{vram_free_sync_ms:.3},{build_inputs_unattributed_ms:.3},{executor_other_ms:.3},{run_unattributed_ms:.3},{:.3},{:.3},{:.3},{residual_ms:.3},{},{},{},{},{},{}",
            self.past_len,
            self.total_len,
            wall.logits_read_ms,
            wall.capture_check_ms,
            wall.finite_check_ms,
            delta.page_ins,
            delta.staging_fill_bytes,
            delta.staging_fill_regions,
            delta.staging_fill_calls,
            delta.materialize_fallback_calls,
            delta.htod_bytes
        );
    }
}

fn ns_to_ms(ns: u64) -> f64 {
    ns as f64 / 1_000_000.0
}

/// Result of one [`NativeDecodeSession::leverb_phase0_capture_attempt`] call —
/// a THROWAWAY Lever-B Phase-0 probe (leverb-phase0), not part of any shipping
/// contract.
#[cfg(all(test, feature = "native-cuda"))]
#[derive(Clone, Debug, Default)]
pub(crate) struct LeverBPhase0CaptureAttempt {
    /// Query rows in the attempted forward (`k_max` for M=K, `1` for M=1).
    pub rows: usize,
    /// Committed past length the forward attended.
    pub past_len: usize,
    /// Physical KV bucket (`max_len`) the capture was frozen to.
    pub bucket: usize,
    /// Whether `try_capture_with_device_bindings` instantiated a device graph.
    pub captured: bool,
    /// Installed captured segment count (`1` = whole-subgraph, `>=2` = seamed).
    pub segments: usize,
    /// Decline reason when not captured, or a note when captured-with-caveat.
    pub decline: Option<String>,
    /// Device (allocations, frees) observed across the capture run — Phase-0
    /// pass criterion (a) requires zero alloc/free inside the captured region.
    pub alloc_delta: Option<(u64, u64)>,
    /// Device (allocations, frees) observed across the Increment-0 pre-capture
    /// warm forward at the M=K shape (grows the capture-safe scratch arena so
    /// the captured region itself stays alloc-free). `None` for the raw Phase-0
    /// probe, which performs no warm pass.
    pub warm_alloc_delta: Option<(u64, u64)>,
    /// Per-replay wall (ns), GPU-inclusive (synchronized by a logits read).
    pub replay_walls_ns: Vec<u64>,
    /// Increment-0 only: a compact summary of the eager seam nodes that split a
    /// segmented M=K capture (`op_type[seam_reason] × count`), the root cause of
    /// a >1-segment capture that never reaches the whole-graph replay fast path.
    pub seam_summary: Option<String>,
    /// Captured-vs-eager token parity (only populated when the attempt is asked
    /// to `collect_parity` with real token inputs): the per-row greedy argmax of
    /// the EAGER pre-capture warm forward. Empty when parity was not collected.
    pub warm_argmax: Vec<i64>,
    /// Captured-vs-eager token parity: the per-row greedy argmax of the last
    /// CAPTURED-graph replay over the identical device bindings. Empty when
    /// parity was not collected. Compared against [`Self::warm_argmax`] this is
    /// the "captured M=K matches eager M=K" token-equality cell.
    pub replay_argmax: Vec<i64>,
    /// Whether the raw logits bytes of the eager warm forward and the captured
    /// replay were byte-for-byte identical (the strongest captured-vs-eager
    /// statement). `None` when parity was not collected or capture declined.
    pub logits_byte_identical: Option<bool>,
}

/// Per-row greedy argmax over a `[rows, vocab]` logits buffer of raw device
/// bytes. Supports the three logits dtypes the decoder emits (f32/f16/bf16). Ties
/// resolve to the lowest index (matching the decoder's argmax tie-break).
#[cfg(all(test, feature = "native-cuda"))]
fn logits_rows_argmax(bytes: &[u8], dtype: DataType, rows: usize, vocab: usize) -> Vec<i64> {
    let mut out = Vec::with_capacity(rows);
    let decode = |b: &[u8]| -> f32 {
        match dtype {
            DataType::Float16 => half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32(),
            DataType::BFloat16 => {
                let bits = (u32::from(u16::from_le_bytes([b[0], b[1]]))) << 16;
                f32::from_bits(bits)
            }
            _ => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        }
    };
    let width = match dtype {
        DataType::Float16 | DataType::BFloat16 => 2,
        _ => 4,
    };
    for row in 0..rows {
        let base = row * vocab * width;
        let mut best_idx: i64 = 0;
        let mut best_val = f32::NEG_INFINITY;
        for col in 0..vocab {
            let off = base + col * width;
            if off + width > bytes.len() {
                break;
            }
            let val = decode(&bytes[off..off + width]);
            if val > best_val {
                best_val = val;
                best_idx = col as i64;
            }
        }
        out.push(best_idx);
    }
    out
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaKvDebugStats {
    pub logical_len: usize,
    pub max_len: usize,
    pub kv_committed_len: usize,
    pub hard_max_len: usize,
    pub max_len_source: String,
    pub device_ptrs: Vec<usize>,
    pub kv_committed_bytes: usize,
    pub kv_physical_bytes_by_binding: Vec<usize>,
    pub kv_transfers: DeviceBindingTransferStats,
    pub kv_growth_events: u64,
    pub kv_growth_d2d_copy_bytes: u64,
    /// Successful single-token CUDA decode submissions. This counts eager
    /// warmup, capture execution, and graph replay exactly once each.
    pub cuda_decode_submissions: u64,
    pub csa_record_device_ptrs: Vec<usize>,
    pub csa_record_logical_shapes: Vec<Vec<usize>>,
    pub csa_record_physical_shapes: Vec<Vec<usize>>,
    pub csa_record_growth_events: u64,
    /// `true` when the KV bindings are stored seq-major (BSNH) and the binding
    /// layer accounts residency by the dense live-prefix rule; `false` for the
    /// default head-major (BNSH) flat-bucket accounting. Surfaced so the
    /// committed-bytes measurement can attribute a residency number to the
    /// layout that produced it.
    pub kv_layout_seq_major: bool,
    pub graph: CudaGraphDebugStats,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CudaGraphDebugStats {
    pub enabled: bool,
    pub captures: u64,
    pub replays: u64,
    pub fallbacks: u64,
    pub invalidations: u64,
    /// Number of KV-cache growth events that **kept** the captured graph instead
    /// of invalidating it, because the growth provably changed none of the
    /// captured graph's baked dependencies (seq-major fixed full-context stride:
    /// stable device pointers, unchanged physical shapes, capacity-independent
    /// addressing). Head-major and the legacy realloc path never keep — they are
    /// counted under `invalidations`. Surfaced so an operator can attribute why a
    /// graph survived a growth (#804-style named reporting).
    pub growth_keeps: u64,
    pub allocation_counts: DeviceAllocationCounts,
    /// Opt-in source attribution for eager allocations outside DeviceAllocator.
    pub raw_allocation_sites: Vec<nxrt_ep_api::RawDeviceAllocationSiteStats>,
    /// Named decode-level predicate that declined capture, whether before the
    /// first attempt or during the runtime capture audit.
    pub decline_reason: Option<String>,
    /// The most recent KV-growth capture decision (kept vs invalidated) with the
    /// named predicate that produced it, so an operator can see *why* a graph was
    /// kept or invalidated across a growth — a silent "kept" is as dangerous as a
    /// silent capture decline.
    pub growth_decision: Option<String>,
    /// Structured reasons from the most recent capture fallback.
    pub fallback_report: Option<CaptureDeclineReport>,
    /// Configured device-token-loop chain depth (`0` = disabled/not armed).
    pub device_token_loop_k: usize,
    /// Chained device-token-loop replays run this session (each advanced the
    /// device one token without a host argmax→next-token round-trip).
    pub device_token_loop_steps: u64,
    /// Verify-slot (fixed-M option-c MTP verify) CUDA-graph captures.
    pub verify_captures: u64,
    /// Verify-slot replays — the proof the M=K verify graph is reused across
    /// steps instead of recaptured every verify (the pre-#1650 replays=0 pin).
    pub verify_replays: u64,
    /// Verify-slot capture declines (forward ran eagerly).
    pub verify_fallbacks: u64,
    /// Verify-slot invalidations (a binding shape/pointer change retired the
    /// captured verify graph; it re-warms and re-captures).
    pub verify_invalidations: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DecodeCudaGraphPhase {
    NeedsWarmup,
    Armed,
    Ready,
    Unsupported,
}

/// Result of a host-logits ragged batch step (stage 3b, #750): one `[vocab]` f32
/// row per batch slot plus the device→host transfer cost of reading them, so a
/// caller can report the D2H price of the host-logits sampler seam instead of
/// hiding it.
pub struct RaggedLogitsStep {
    /// Per-row host logits (`logits[r]` is row `r`'s `[vocab]` distribution).
    pub logits: Vec<Vec<f32>>,
    /// Bytes transferred device→host for this step's logits read.
    pub d2h_bytes: usize,
    /// Wall time of the logits device→host copy.
    pub d2h_time: std::time::Duration,
}

pub(crate) struct DecodeCudaState {
    /// Number of sequences the persistent decode bindings are shaped for (KV /
    /// mask / input / position / logits batch axis). **Constructor-fixed to `1`
    /// today** (stage 2b-impl-1, #750): the value is threaded through the shape
    /// and IO-binding layer so the batch extent is no longer a hard-coded `1`
    /// literal at those sites, but every current entry point still constructs
    /// the state at batch 1, so decode remains byte-identical. The token-writer,
    /// KV growth/commit geometry, device argmax and batch-symbol capture pinning
    /// that a real batch-N step also needs are owned by later increments
    /// (2b-impl-2..4) and are *not* generalized here.
    batch: usize,
    logical_len: usize,
    /// Per-row logical KV length (stage 3a, #750): `row_lens[r]` is the number of
    /// tokens sequence `r` has committed to its KV slice. In a *uniform* batch
    /// every entry equals `logical_len`; a *ragged* batch lets rows sit at
    /// genuinely different lengths (some admitted/advanced more than others). The
    /// per-row length drives that row's attention-mask window (which keys it may
    /// attend) and its `position_ids` value; the model derives each row's
    /// `seqlens_k` from its own mask window and writes present KV at its own
    /// offset, so a shared physical KV buffer carries rows of different lengths.
    /// `logical_len` remains the shared *physical* extent (`max(row_lens)`) used
    /// for capacity/KV-shape bookkeeping. Length `batch`, reset to `0` on
    /// `rewind(0)`.
    row_lens: Vec<usize>,
    /// Per-row admission state (stage 3b, #750). `row_active[r]` is `true` while
    /// row `r` holds a live sequence and `false` once it has been retired by
    /// [`Self::deactivate_row`] and is available for backfill by
    /// [`Self::assign_row`]. Every row starts `true` so the uniform/ragged batch
    /// entry points (which never call assign/deactivate) behave exactly as before
    /// — the whole batch is active from construction. Only the continuous-batch
    /// seam toggles this to swap a finished row's occupant mid-flight while its
    /// peers keep their captured graph. This is host-side bookkeeping; it changes
    /// no device binding shape, so toggling it never invalidates the captured
    /// decode graph.
    row_active: Vec<bool>,
    /// Current physical KV bucket for the native CUDA decode session. The hard
    /// maximum lives in `capacity.max_len`; this bucket grows on demand via the
    /// shared `nxrt_kv::kv_capacity_bucket` policy. Growth is a capture
    /// boundary: reallocation invalidates the old graph, then the normal
    /// warm-up/capture/replay state machine captures the new bucket.
    pub(crate) max_len: usize,
    pub(crate) bindings: Vec<DeviceIoBinding>,
    pub(crate) base_binding_count: usize,
    pub(crate) kv_binding_range: std::ops::Range<usize>,
    csa_record_binding_range: std::ops::Range<usize>,
    csa_record_layouts: Vec<CsaRecordLayout>,
    csa_selected_indices_layouts: Vec<CsaSelectedIndicesLayout>,
    csa_record_growth_events: u64,
    csa_initialization_fills: u64,
    csa_initialization_bytes: u64,
    /// Bindings for fixed-size recurrent/conv states (hybrid linear-attention
    /// `conv_state`/`recurrent_state`). Unlike growable KV — which is masked and
    /// tracked by `logical_len`, so stale slots are inert — these are wholesale
    /// rolling caches with no masking. They are zero-initialized once in `new()`;
    /// `rewind(0)` must re-zero them so a reused session starts every generation
    /// from the declared `init: zeros` state (see `rewind`). Empty for pure-KV
    /// decoders.
    pub(crate) fixed_state_binding_range: std::ops::Range<usize>,
    /// Set only when restoring the undo journal itself fails. A possibly mixed
    /// session must never dispatch or replay again.
    state_restore_poison: Option<CudaStateRestorePoison>,
    /// Exact physical decoder generation and optional logical owner.
    state_identity: CudaStateIdentity,
    scratch_journal_telemetry: Arc<CudaScratchJournalTelemetry>,
    pub(crate) auxiliary_binding_range: std::ops::Range<usize>,
    pub(crate) mask_binding: Option<usize>,
    pub(crate) input_ids_binding: usize,
    pub(crate) position_ids_binding: Option<usize>,
    pub(crate) logits_indices_binding: Option<usize>,
    /// Coordinate rank of the `position_ids` device binding (`1` = `[1, 1]`
    /// conventional; `N > 1` = `[N, 1, 1]` multi-axis mrope). The captured step
    /// writes `position_rank` copies of the current position, one per axis.
    position_rank: usize,
    /// Persistent per-step input bindings (embeds + routed ports) written each
    /// step then replayed by the captured decode graph (Inc3c). Empty unless the
    /// capture-step-inputs path is active.
    captured_step_inputs: Vec<CapturedStepInputBinding>,
    /// When `true`, single-token decode with `inputs_embeds`/routed ports writes
    /// those ports into their persistent bindings and drives the captured
    /// `run_one_token` state machine (Inc3c) instead of the eager owned path.
    /// Gated by `ONNX_GENAI_NATIVE_DECODER_CAPTURE_STEP_INPUTS` (default off) and
    /// only enabled when graph capture is structurally available.
    capture_step_inputs: bool,
    logits_binding: usize,
    logits_shape: Vec<usize>,
    logits_dtype: DataType,
    greedy_result: DeviceIoBinding,
    pub(crate) graph_enabled: bool,
    /// `true` when the attention-mask binding exposes its *logical* valid length
    /// (not the padded physical capacity) to at least one consumer that is not a
    /// capacity-aware kernel — e.g. GLM-5.2's `indexer` arithmetic branch, which
    /// combines a logical-width score with the mask and would break if the mask
    /// leaked at physical `max_len`. When set, single-token decode must expose the
    /// mask at the growing logical length rather than freezing it to `max_len`,
    /// which also forfeits CUDA-graph capture (mirroring the eager prefill path).
    mask_exposes_logical: bool,
    /// `true` when the attention-mask binding, though it [`mask_exposes_logical`]
    /// for multi-token prefill, is *decode-freeze-safe*: on a single-token decode
    /// step its causal-window arithmetic saturates (`q_seq == 1`), so freezing the
    /// mask to physical `max_len` yields a byte-identical additive bias and keeps
    /// `logical == physical`, restoring CUDA-graph capture eligibility. Set for
    /// masks that feed only the additive causal-mask builder cone (e.g.
    /// DeepSeek-V2-Lite); clear for logical-width combiners like GLM-5.2's indexer.
    ///
    /// [`mask_exposes_logical`]: Self::mask_exposes_logical
    mask_decode_freeze_safe: bool,
    graph_phase: DecodeCudaGraphPhase,
    /// Inc-1b PR-3: capture phase of the **decode-inline sibling** graph, tracked
    /// separately from `graph_phase` because the sibling executor owns its own
    /// capture schedule. Only advanced on the routed single-token decode path
    /// (a model with an inlineable single-trip `Scan`); `NeedsWarmup` and
    /// dormant otherwise.
    /// The sibling shares the main executor's EP (one graph slot + one latch), so
    /// this and `graph_phase` are never both past `NeedsWarmup` in one generation.
    inline_graph_phase: DecodeCudaGraphPhase,
    graph_captures: u64,
    graph_replays: u64,
    graph_fallbacks: u64,
    graph_invalidations: u64,
    cuda_decode_submissions: u64,
    kv_growth_events: u64,
    kv_growth_d2d_copy_bytes: u64,
    /// Count of KV-growth events that kept the captured graph (seq-major
    /// fixed-stride commit-on-demand path). Mutually exclusive with the
    /// growth-attributable slice of `graph_invalidations`.
    graph_growth_keeps: u64,
    /// Highest committed KV sequence length, in tokens. For the seq-major
    /// fixed-stride path this is the commit high-water mark that advances on
    /// growth **without** changing the reported physical shape; for head-major
    /// and legacy realloc it tracks the reported physical capacity.
    kv_committed_len: usize,
    /// Named rationale for the most recent KV-growth capture decision.
    graph_growth_decision: Option<String>,
    pub(crate) capacity: CudaKvCapacity,
    /// The KV bindings reserve their full context address range while the CUDA
    /// VMM allocator maps only the token stripes reached so far.
    kv_commits_on_demand: bool,
    /// The physical KV-cache layout this session's bindings are stored in,
    /// resolved from [`DecoderAbi::kv_layout`] (absent = head-major, exactly
    /// the historical behavior). Consumed by the residency accounting and the
    /// commit-geometry decision so the binding layer is no longer layout-blind:
    /// seq-major's live prefix is one dense contiguous run, so its committed
    /// windows follow `ceil(live_bytes / granule)` rather than a flat bucket.
    kv_layout: KvCommitLayout,
    pub(crate) graph_decline_reason: Option<String>,
    pub(crate) graph_fallback_reason: Option<String>,
    pub(crate) graph_fallback_report: Option<CaptureDeclineReport>,
    /// Structural reasons, recorded at binding time, why one or more auxiliary
    /// graph outputs could not be persistently bound (an unresolved symbolic
    /// dimension that is not batch or query-seq). Non-empty here means CUDA
    /// graph capture was declined up front and the eager device path is in
    /// force for this generation. Empty when every auxiliary output was
    /// statically bindable.
    pub(crate) auxiliary_bind_declines: Vec<String>,
    /// When `false` (today's default), `NativeDecodeSession::rewind` invalidates
    /// the captured decode graph before rolling the device KV back — correct for
    /// the eager M=K verify path (option (b)), which captures nothing.
    ///
    /// When `true`, rewind performs a *contents-only* mutation (zero the mask
    /// tail + truncate the KV logical length) and **retains** the captured graph.
    /// This is the option (c) invariant: a single fixed-topology M=maxK graph
    /// whose device-binding pointers stay invariant while only buffer contents /
    /// logical shapes change across steps — exactly the data-driven mutation the
    /// captured graph already tolerates on the M=1 replay path. Kept dormant
    /// (default `false`) until WP4 graduates verify to the captured path.
    pub(crate) retain_graph_on_rewind: bool,
    /// **Dormant seam (default `false`).** When `true`, the captured M=1 decode
    /// graph would be retained across a speculative verify+commit cycle instead
    /// of being torn down twice per step (once by the eager M>1 verify forward,
    /// once by the commit rewind), the two invalidations that pin MTP at
    /// `replays=0` (empirically 30 verify + 21 rewind invalidations over 10
    /// verify steps).
    ///
    /// Kept OFF because enabling it is **not capture-safe** as-is: the eager M>1
    /// verify reserves a larger StepScoped `step_workspace` that is freed after
    /// the run, so a later M=1 replay reads the captured graph's now-stale
    /// workspace pointer and yields non-finite logits (GPU-verified; the finite
    /// guard catches it — no silent corruption). Retaining across the rewind
    /// alone, or across the verify alone, is safe but useless (the other site
    /// still tears the graph down, so `replays` stays 0); retaining across both —
    /// the only config that actually replays — is what corrupts. A real speedup
    /// requires the M=K verify itself captured into a fixed-shape replayable
    /// graph with a pinned workspace (option-c padded verify capture), since the
    /// eager verify otherwise pays the full per-op launch overhead that graphed
    /// greedy avoids. See the decision note for the GPU evidence and plan.
    pub(crate) retain_decode_graph_across_spec: bool,
    /// Dormant option (c) scaffolding: the fixed query-row capacity (M=maxK) a
    /// padded single-capture verify graph would be captured at. `None` today —
    /// the eager verify path (option (b)) captures nothing. Set only by the
    /// dormant `configure_padded_verify_capture` switch (not on the hot path).
    #[cfg(test)]
    pub(crate) padded_query_capacity: Option<usize>,
    /// Device-resident token-feedback loop (opt-in via `ONNX_GENAI_DEVICE_TOKEN_LOOP`).
    /// `0` disables it; `k > 0` chains `k` captured decode replays back-to-back
    /// with a device token-writer stitched between them, so the host leaves the
    /// per-step critical path and drains `k` selected token ids in one D2H read.
    /// Only armed when the topology is device-loopable (see `device_token_loop_ready`).
    device_token_loop_k: usize,
    /// `true` when the persistent-decode topology supports the device token loop:
    /// batch 1, graph capture engaged, the attention-mask frozen to physical
    /// `max_len` (not logical-exposed), an i64 `input_ids`/mask, and — when the
    /// model exposes a `position_ids` binding — a rank-1 i64 one. When `false`
    /// the loop stays off regardless of `device_token_loop_k`.
    device_token_loop_ready: bool,
    /// `true` when the model exposes a persistent `position_ids` binding that the
    /// device token-writer must advance each step; `false` when position is
    /// derived from the attention mask alone (no position binding — e.g. GLM-4),
    /// in which case the writer only folds the token id and mask bit.
    device_token_loop_write_position: bool,
    /// Scratch device binding for the token loop: `k` u32 token-log slots
    /// followed by one u32 capture-error accumulator word (index `k`). The
    /// device token-writer appends each step's selected token and ORs the shared
    /// capture-error word here; the host drains all `k + 1` words in one D2H per
    /// chain. `None` unless the loop is armed.
    device_token_loop_scratch: Option<DeviceIoBinding>,
    /// Count of device-token-loop chained replays actually run (each advances the
    /// device one token without a host round-trip). A diagnostics counter.
    device_token_loop_steps: u64,
    /// Option-c native MTP verify capture (WP4). `Some(M)` once the fixed
    /// verify width M = k+1 (num_speculative_tokens + 1) is configured; the
    /// padded verify bindings below are allocated at that width and the M=K
    /// verify forward captures into the main executor's Verify graph slot.
    /// `None` keeps the eager verify path (byte-identical legacy behavior).
    verify_width: Option<usize>,
    /// Capture phase of the fixed-M verify graph, driven independently of the
    /// M=1 `graph_phase`/`inline_graph_phase` because it lives in a *separate* EP
    /// graph slot (Verify) on the main executor. `NeedsWarmup` and dormant until
    /// `verify_width` is configured.
    verify_graph_phase: DecodeCudaGraphPhase,
    /// Persistent padded `[1, M]` token-id binding for the verify forward. Its
    /// device pointer is stable across steps so the captured Verify graph replays
    /// against a fixed address. `None` until verify capture is configured.
    verify_token_binding: Option<DeviceIoBinding>,
    /// Persistent padded `[1, M]` position-ids binding for the verify forward
    /// (present only when the decoder declares a position input). Stable pointer.
    verify_position_binding: Option<DeviceIoBinding>,
    /// Persistent padded `[1, M, vocab]` logits binding for the verify forward.
    /// The production logits binding is single-token `[1, 1, vocab]`, so an M=K
    /// forward's `[1, M, vocab]` logits would materialize to host (vetoing
    /// capture); a device-resident padded binding lands them on-device with a
    /// stable pointer. `None` until configured.
    verify_logits_binding: Option<DeviceIoBinding>,
    /// Persistent padded `[1, M, ...]` bindings for every auxiliary graph output
    /// (e.g. the MTP hidden seed `hidden_states.63`), in `auxiliary_binding_range`
    /// order. An M=K forward produces `[1, M, ...]` aux outputs that do not fit
    /// the `[1, 1, ...]` decode aux bindings; without a padded device binding
    /// they materialize to host and veto capture. The verify discards these
    /// (the proposer reads its hidden seed from the M=1 base decode), but they
    /// must stay device-resident for the graph to be capturable. Empty until
    /// configured or when the decoder declares no auxiliary outputs.
    verify_aux_bindings: Vec<DeviceIoBinding>,
    /// Diagnostics: captures / replays of the fixed-M verify graph (the Verify
    /// slot), tracked separately from the Primary M=1 counters so both slots'
    /// reuse can be proven independently.
    verify_graph_captures: u64,
    verify_graph_replays: u64,
    verify_graph_fallbacks: u64,
    verify_graph_invalidations: u64,
}

pub(crate) struct DecodeCudaIo<'a> {
    pub(crate) input_ids: &'a str,
    /// Present only when the decoder's sequence source is `inputs_embeds` (a
    /// fused VLM decoder) rather than raw token ids. Carries the embed port
    /// name plus its element dtype and hidden width so the sequence device
    /// binding is allocated as a float `[1, 1, hidden]` embedding instead of an
    /// `Int64 [1, 1]` token id. `None` keeps the token-id path byte-identical.
    pub(crate) inputs_embeds: Option<CudaEmbedsBinding<'a>>,
    pub(crate) attention_mask: Option<&'a str>,
    pub(crate) position_ids: Option<&'a str>,
    pub(crate) logits_indices: Option<&'a str>,
    pub(crate) logits: &'a str,
    /// Routed non-KV step-input ports (Inc3c). Empty for a pure token-id or
    /// embeds-only decoder. Each becomes a persistent device binding so the
    /// Inc3c capture path can replay the step; the eager path (default) ignores
    /// these and re-binds owned inputs instead.
    pub(crate) routed: Vec<CudaRoutedBinding<'a>>,
}

/// Metadata for a CUDA `inputs_embeds` sequence input (Inc3a). The native CUDA
/// decoder receives one token's embedding per step as a routed host tensor and
/// binds it on-device, keeping the KV cache device-resident.
pub(crate) struct CudaEmbedsBinding<'a> {
    pub(crate) name: &'a str,
    pub(crate) dtype: DataType,
    pub(crate) hidden: usize,
}

/// Metadata for a persistent CUDA routed step-input binding (Inc3c capture). A
/// routed port (e.g. Gemma 3n's `per_layer_inputs`) that the decoder consumes
/// each step. The Inc3c capture path allocates a fixed `[1, 1, width]` device
/// binding (dynamic batch/sequence dims collapsed to 1) and writes the one-token
/// bytes into it each step — instead of re-binding a fresh owned input — so the
/// decode graph can be CUDA-graph captured and replayed.
pub(crate) struct CudaRoutedBinding<'a> {
    pub(crate) name: &'a str,
    pub(crate) dtype: DataType,
    /// Fixed device shape for a single decode step (dynamic dims collapsed to 1).
    pub(crate) shape: Vec<usize>,
}

/// A per-step input port with a persistent device binding written each step then
/// replayed by the captured decode graph (Inc3c): the `inputs_embeds` sequence
/// binding plus any routed ports. Position/token ids are generated (written via
/// [`DecodeCudaState::write_decode_inputs`]), not listed here.
struct CapturedStepInputBinding {
    name: String,
    binding_index: usize,
    byte_len: usize,
}

/// Whether the Inc3c captured per-step-input path is enabled. It is now
/// **default-on** (the CUDA-graph capture perf win for multi-component/routed
/// decoders): a capture-eligible `inputs_embeds`/routed decode step reuses the
/// persistent bindings + `run_one_token` graph instead of paying the eager
/// per-step kernel-launch cost. The env var
/// `ONNX_GENAI_NATIVE_DECODER_CAPTURE_STEP_INPUTS` is an **opt-out** escape
/// hatch: a falsy value (`0`/`false`/`no`/`off`) forces the eager owned path.
/// Any other value (including unset or truthy) keeps capture on. Structural
/// eligibility gates (`graph_enabled`, non-empty `captured_step_inputs`) still
/// decide whether an individual decoder actually captures, so an ineligible
/// decoder auto-declines to eager regardless of this flag.
fn capture_step_inputs_enabled() -> bool {
    capture_step_inputs_from_env_value(
        std::env::var("ONNX_GENAI_NATIVE_DECODER_CAPTURE_STEP_INPUTS")
            .ok()
            .as_deref(),
    )
}

/// Pure opt-out parse for `ONNX_GENAI_NATIVE_DECODER_CAPTURE_STEP_INPUTS`.
/// Capture is **default-on**: only an explicit falsy value
/// (`0`/`false`/`no`/`off`, case/whitespace-insensitive) opts out to eager;
/// unset (`None`) or any other value keeps capture enabled.
fn capture_step_inputs_from_env_value(value: Option<&str>) -> bool {
    match value {
        Some(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        None => true,
    }
}

pub(crate) fn trace_capture_declines(trace: &TraceContext, report: &CaptureDeclineReport) {
    for decline in &report.entries {
        if let Some(node_id) = decline.node_id {
            capture_rejected(
                trace,
                node_id,
                decline.op_type.as_str(),
                decline.domain.as_str(),
                decline.reason.as_str(),
            );
        }
    }
}

/// The narrowest query width worth padding a prefill forward up to.
///
/// Extend a `[1, rows, …]` per-token step tensor to `target_rows` rows by
/// repeating its last row.
///
/// The duplicated rows are never read: their outputs are dropped and the KV they
/// write sits past the sequence's logical length, where the next forward
/// overwrites it. Repeating a real row rather than zeroing keeps the padded
/// values in the same numeric range as the real ones, so the padding cannot be
/// what makes a forward overflow.
/// A multi-row forward widened to a padded query width.
struct PaddedPrefill {
    /// The prompt tokens followed by repeats of the last one.
    tokens: Vec<TokenId>,
    /// The supplied per-token ports, each widened to match.
    step_inputs: Vec<(String, Tensor)>,
}

fn pad_step_tensor(tensor: &Tensor, rows: usize, target_rows: usize) -> Option<Tensor> {
    if target_rows <= rows || rows == 0 {
        return None;
    }
    let [1, tensor_rows, rest @ ..] = tensor.shape.as_slice() else {
        return None;
    };
    if *tensor_rows != rows {
        return None;
    }
    let bytes = tensor.as_bytes();
    let row_bytes = bytes.len().checked_div(rows)?;
    if row_bytes == 0 || row_bytes * rows != bytes.len() {
        return None;
    }
    let mut padded = Vec::with_capacity(row_bytes * target_rows);
    padded.extend_from_slice(bytes);
    let last_row = &bytes[bytes.len() - row_bytes..];
    for _ in rows..target_rows {
        padded.extend_from_slice(last_row);
    }
    let mut shape = vec![1, target_rows];
    shape.extend_from_slice(rest);
    Tensor::from_raw(tensor.dtype, shape, &padded).ok()
}

fn cuda_supplied_step_inputs(
    supplied: &[(String, Tensor)],
) -> anyhow::Result<HashMap<&str, &Tensor>> {
    let mut inputs = HashMap::with_capacity(supplied.len());
    for (name, tensor) in supplied {
        anyhow::ensure!(
            inputs.insert(name.as_str(), tensor).is_none(),
            "native CUDA decode received duplicate routed step input '{name}'"
        );
    }
    Ok(inputs)
}

impl NativeDecodeSession {
    fn cuda_step_position<'a>(
        &self,
        source: Option<&'a Tensor>,
        past_len: usize,
        total_len: usize,
    ) -> anyhow::Result<std::borrow::Cow<'a, Tensor>> {
        use std::borrow::Cow;
        match source {
            Some(source) if source.dtype == self.position_dtype => {
                self.validate_routed_positions(source, total_len - past_len)?;
                Ok(Cow::Borrowed(source))
            }
            Some(source) => self
                .build_routed_positions(source, total_len - past_len)
                .map(Cow::Owned),
            None => self
                .build_step_positions(past_len, total_len)
                .map(Cow::Owned),
        }
    }

    pub(super) fn cuda_routed_step_capture_eligible(
        &self,
        rows: usize,
        supplied: &[(String, Tensor)],
    ) -> bool {
        rows == 1
            && self
                .cuda
                .as_ref()
                .is_some_and(|state| state.capture_step_inputs)
            && self
                .step_input_name(NativeStepInputSource::PositionIds)
                .is_none_or(|position| supplied.iter().all(|(name, _)| name != position))
    }

    /// The query width this multi-row forward should run at, and the padded
    /// token ids to run it with.
    ///
    /// Returns `None` when the forward must run at its exact width. Padding is
    /// refused for a decoder carrying recurrent or convolutional state: that
    /// state is not masked and not addressed by a logical length, so a
    /// duplicated row would advance it past the real sequence and there is
    /// nowhere to put the extra step back. Attention KV has no such problem —
    /// the padded rows land beyond the logical length, where the next forward
    /// overwrites them.
    fn padded_prefill_plan(&self, token_ids: &[TokenId]) -> Option<(Vec<TokenId>, usize)> {
        if !self.prefill_query_padding || self.has_recurrent_state() {
            return None;
        }
        let cap = self.prefill_chunk_size.map(NonZeroUsize::get).unwrap_or(0);
        let width = prefill_query_width(token_ids.len(), cap);
        if width == token_ids.len() {
            return None;
        }
        let mut padded = Vec::with_capacity(width);
        padded.extend_from_slice(token_ids);
        let last = *token_ids.last()?;
        padded.resize(width, last);
        Some((padded, width))
    }

    /// The padded token ids and per-step tensors a multi-row forward should run
    /// with, or `None` to run at the exact width.
    ///
    /// Every supplied per-token tensor has to be paddable for the plan to hold:
    /// a port whose rows this code cannot recognize (anything not shaped
    /// `[1, rows, …]`) might not be per-token at all, and inventing rows for it
    /// would change what the forward computes.
    fn padded_prefill_inputs(
        &self,
        token_ids: &[TokenId],
        step_inputs: &[(String, Tensor)],
    ) -> Option<PaddedPrefill> {
        let (tokens, width) = self.padded_prefill_plan(token_ids)?;
        let mut padded_inputs = Vec::with_capacity(step_inputs.len());
        for (name, tensor) in step_inputs {
            let padded = pad_step_tensor(tensor, token_ids.len(), width)?;
            padded_inputs.push((name.clone(), padded));
        }
        Some(PaddedPrefill {
            tokens,
            step_inputs: padded_inputs,
        })
    }
}

impl NativeDecodeSession {
    pub(crate) fn prepare_cuda_prefill_workspace(
        &mut self,
        token_ids: &[TokenId],
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        self.prepare_cuda_prefill_workspace_with_step_inputs(token_ids, 0, &[])
    }

    pub(crate) fn prepare_cuda_prefill_workspace_with_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        // A generation runs *two* forward shapes against the same session with
        // distinct governed-workspace lifetimes: the multi-token prefill/verify
        // shape here, and the steady-state single-token decode step. The
        // prepare-only planner reserves one workspace slot per *lifetime class*
        // from the shapes it is handed, and default-domain `Attention` classifies
        // its composite workspace by route — multi-row query (`q_seq > 1`) is the
        // per-call StepScoped route, single-row query (`batch == 1, q_seq == 1`)
        // is the capture-eligible SessionPersistent route. Preparing only the
        // multi-row prefill shape therefore reserves the StepScoped slot and
        // leaves the SessionPersistent slot empty, so the first single-token
        // decode reaches the `Attention` node with an unprepared
        // SessionPersistent workspace and fails (#1179). GQA/MoE sidestep this by
        // charging SessionPersistent for both routes, but MHA does not.
        //
        // Reserve the decode route's SessionPersistent slot up front by driving
        // one additional single-query-row pass. Workspace planning now binds the
        // growing KV cache at its physical capacity (see
        // `prepare_external_bindings_mode`), so this single-token pass reserves a
        // SessionPersistent workspace sized for the full-capacity attended
        // length — a valid upper bound for every single-token decode step until
        // the KV cache rebuckets. `reserve_prepared_workspace` only ever grows a
        // slot, so a model that already reserved a larger SessionPersistent slot
        // for the prefill shape (GQA/MoE) sees this as a no-op; MHA needs the
        // top-up. The subsequent prefill forward re-establishes the KV/mask
        // device state before it executes, so the decode pass's residual
        // single-token mask is not observed.
        // Plan at the width the forward will actually run at: a padded prefill
        // reserves workspace for its padded query rows, not its real ones.
        let padded = self.padded_prefill_inputs(token_ids, step_inputs);
        let (token_ids, step_inputs) = match &padded {
            Some(padded) => (padded.tokens.as_slice(), padded.step_inputs.as_slice()),
            None => (token_ids, step_inputs),
        };
        let rows = if step_inputs.is_empty() {
            token_ids.len()
        } else {
            self.invocation_sequence_rows(token_ids, step_inputs)?
        };
        let mut prefill =
            self.run_cuda_workspace_prepare_pass(token_ids, rows, past_len, step_inputs)?;
        if rows > 1 {
            let last_token = token_ids
                .last()
                .map(std::slice::from_ref)
                .unwrap_or_default();
            let decode = self
                .run_cuda_workspace_prepare_pass(last_token, 1, 0, &[])
                .context("prepare native CUDA single-token decode workspace")?;
            prefill = prefill.merge(decode);
        }
        Ok(prefill)
    }

    /// Resolve concrete metadata for one forward shape (`token_ids` at
    /// `past_len`, plus any routed `step_inputs`) and reserve the governed
    /// kernel workspace slots for it without executing any graph node. Shared by
    /// the multi-token prefill/verify reservation and the single-token decode
    /// top-up so both bind symbols and size workspaces through the identical
    /// path.
    fn run_cuda_workspace_prepare_pass(
        &mut self,
        token_ids: &[TokenId],
        input_len: usize,
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        if self.has_eager_step_inputs() {
            let workspace_nodes = self.session.workspace_node_locations();
            if workspace_nodes.is_empty() {
                return Ok(nxrt_session::WorkspacePreparationReport::NONE);
            }
        }
        let position_input = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned);
        use std::borrow::Cow;
        let total_len = past_len
            .checked_add(input_len)
            .context("native CUDA workspace preparation length overflow")?;
        let mut supplied = cuda_supplied_step_inputs(step_inputs)?;
        let mut owned =
            if let Some(name) = self.step_input_name(NativeStepInputSource::InputsEmbeds) {
                if let Some(tensor) = supplied.remove(name) {
                    vec![(name.to_owned(), Cow::Borrowed(tensor))]
                } else {
                    let meta = self
                        .session
                        .inputs()
                        .iter()
                        .find(|meta| meta.name == name)
                        .with_context(|| {
                            format!("missing native CUDA inputs_embeds metadata for '{name}'")
                        })?;
                    let hidden = match meta.shape.last() {
                        Some(Dim::Static(hidden)) => *hidden,
                        _ => bail!(
                            "prepare-only QMoE workspace planning cannot conservatively bind \
                             inputs_embeds '{name}': expected a static hidden width, got {:?}",
                            meta.shape
                        ),
                    };
                    vec![(
                        name.to_owned(),
                        Cow::Owned(Tensor::zeros(meta.dtype, vec![1, input_len, hidden])?),
                    )]
                }
            } else {
                let token_input = self
                    .step_input_name(NativeStepInputSource::TokenIds)
                    .context("native CUDA decoder has no token or inputs_embeds input binding")?
                    .to_owned();
                let ids = token_ids
                    .iter()
                    .map(|&id| i64::from(id))
                    .collect::<Vec<_>>();
                vec![(
                    token_input,
                    Cow::Owned(Tensor::from_i64(&[1, input_len], &ids)?),
                )]
            };
        if let Some(position_input) = position_input {
            let positions = self.cuda_step_position(
                supplied.remove(position_input.as_str()),
                past_len,
                total_len,
            )?;
            owned.push((position_input, positions));
        }
        owned.extend(
            supplied
                .into_iter()
                .map(|(name, tensor)| (name.to_owned(), Cow::Borrowed(tensor))),
        );
        if let Some(logits_indices_name) =
            self.step_input_name(NativeStepInputSource::LogitsIndices)
        {
            let row = input_len.saturating_sub(1) as i64;
            owned.push((
                logits_indices_name.to_owned(),
                Cow::Owned(Tensor::from_i64(&[1], &[row])?),
            ));
        }
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        state.ensure_capacity(&mut self.session, total_len)?;
        state.extend_mask(past_len, total_len, total_len)?;
        let inputs = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.as_ref()))
            .collect::<Vec<_>>();
        self.session
            .prepare_with_device_bindings(&inputs, &mut state.bindings[..state.base_binding_count])
            .context("prepare native CUDA prefill workspace")
    }

    /// Run one eager (uncaptured) `[1, K]` device forward pass and return host
    /// `[K, vocab]` logits.
    ///
    /// This is the shared body of `decode_cuda`'s multi-token branch and the
    /// `decode_cuda_eager` verify path: invalidate any captured graph, rebuild
    /// the host token/position input tensors, run against the device KV/mask
    /// bindings, collect and validate the logits output, and advance the KV
    /// logical length. `error_context` (`"decoder"` or `"verify"`) only selects
    /// the wording of the two diagnostic messages so the extraction stays
    /// byte-identical to the two original inlined bodies.
    ///
    /// The caller resolves the token/position input names and computes
    /// `total_len`, and is responsible for the preceding `extend_mask` call
    /// (whose exposed length differs between the two paths).
    #[allow(clippy::too_many_arguments)]
    fn run_cuda_eager_rows(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        total_len: usize,
        token_input: &str,
        position_input: Option<&str>,
        logits_row: Option<usize>,
        error_context: &str,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let ids = token_ids
            .iter()
            .map(|&id| i64::from(id))
            .collect::<Vec<_>>();
        let input_ids = Tensor::from_i64(&[1, token_ids.len()], &ids)?;
        let mut owned = Vec::with_capacity(3);
        owned.push((token_input.to_owned(), input_ids));
        if let Some(position_ids_name) = position_input {
            owned.push((
                position_ids_name.to_owned(),
                self.build_step_positions(past_len, total_len)?,
            ));
        }
        if let Some(logits_indices_name) =
            self.step_input_name(NativeStepInputSource::LogitsIndices)
        {
            let indices = if let Some(row) = logits_row {
                Tensor::from_i64(&[1], &[row as i64])?
            } else {
                let all: Vec<i64> = (0..token_ids.len() as i64).collect();
                Tensor::from_i64(&[token_ids.len()], &all)?
            };
            owned.push((logits_indices_name.to_owned(), indices));
        }
        self.run_cuda_eager_rows_owned(
            owned
                .into_iter()
                .map(|(name, tensor)| (name, std::borrow::Cow::Owned(tensor)))
                .collect(),
            total_len,
            token_ids.len(),
            error_context,
        )
    }

    /// Shared eager (uncaptured) device forward body: bind the caller-provided
    /// non-KV inputs (`owned` — a token or `inputs_embeds` sequence tensor plus
    /// optional position ids) against the persistent device KV/mask bindings,
    /// run, collect host `[K, vocab]` logits, and advance the KV logical length.
    ///
    /// Both the token path (via [`Self::run_cuda_eager_rows`]) and the
    /// `inputs_embeds` path (Inc3a) share this body; only the construction of
    /// `owned` differs, so the KV device-residency guarantee is identical.
    fn run_cuda_eager_rows_owned(
        &mut self,
        owned: Vec<(String, std::borrow::Cow<'_, Tensor>)>,
        total_len: usize,
        query_rows: usize,
        error_context: &str,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        // A multi-row forward is keyed in the kernel cache by its concrete input
        // shapes, so a query width nobody has run before recompiles every node in
        // the graph. Report the width and the compile count it cost, since that
        // is the only place the cost of a novel prefill shape is observable.
        let compiles_before = self.session.cache_stats().misses;
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        // An eager M>1 verify/prefill forward tears down the captured M=1 decode
        // graph here so the plain M=1 hot path re-warms cleanly — EXCEPT once
        // option-c verify capture is active, where each graph lives in its own
        // per-slot host capture state and must not be disturbed by the other.
        if state.verify_width.is_some() {
            // Option-c verify capture is active. The fixed-M verify forward runs
            // on a DEDICATED sibling executor (its own `Verify` slot + private
            // interior arena), so this eager path — the base decode / prefill on
            // the MAIN executor's `Primary` slot — must NOT invalidate: tearing
            // down the M=1 decode graph every verify step is exactly what pinned
            // MTP at replays=0 before option-c, and the sibling's captured verify
            // graph is independent of anything that happens here. This eager
            // forward is either the one-time prefill or a tail verify at width
            // != M; a plain eager run leaves both installed graphs (the main
            // Primary M=1 and the sibling Verify M=K) intact so the next step
            // still replays the matching one.
        } else if !state.retain_decode_graph_across_spec {
            state.invalidate_graph(&mut self.session)?;
        }
        // Auxiliary graph outputs (e.g. the MTP hidden-state seed
        // `hidden_states.63`) get a persistent device binding whose symbolic
        // query-seq axis is collapsed to `1` for the captured decode step
        // (`persistent_output_shape`). A multi-row eager forward (`m > 1`
        // prefill/verify) produces `[1, m, hidden]`, which cannot fit that
        // `[1, 1, hidden]` binding, so we EXCLUDE the auxiliary tail from the
        // device-binding slice here and let those outputs materialize to host
        // this step — mirroring how `logits` (bound past `base_binding_count`)
        // already materializes. The captured single-token path keeps the
        // persistent binding (it produces `m == 1`), preserving capture-safety.
        // For pure-attention models with no auxiliary outputs this range is
        // empty and the slice is byte-identical to `..base_binding_count`.
        let aux_start = state.auxiliary_binding_range.start;
        let aux_names = state.bindings[state.auxiliary_binding_range.clone()]
            .iter()
            .filter_map(|binding| binding.output_name().map(str::to_owned))
            .collect::<HashSet<_>>();
        let bindings = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.as_ref()))
            .collect::<Vec<_>>();
        let outputs = match self
            .session
            .run_with_device_bindings(&bindings, &mut state.bindings[..aux_start])
        {
            Ok(outputs) => outputs,
            Err(error) => {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                return Err(anyhow::Error::new(error).context(format!(
                    "native CUDA {error_context} forward pass failed{diagnosis}"
                )));
            }
        };
        let names = self
            .session
            .outputs()
            .iter()
            .map(|meta| meta.name.clone())
            .collect::<Vec<_>>();
        let mut named = names
            .into_iter()
            .zip(outputs)
            .filter_map(|(name, tensor)| tensor.map(|tensor| (name, tensor)))
            .collect::<HashMap<_, _>>();
        let logits = named
            .remove(&self.logits)
            .with_context(|| format!("native decoder omitted logits output '{}'", self.logits))?;
        // The declared hidden seed (if any) materialized to host because it is an
        // auxiliary output; record its last row so the MTP proposer can read it
        // via `last_conditioning()`. Inert when no hidden output is declared.
        let hidden = self
            .hidden_output
            .as_ref()
            .and_then(|name| named.remove(name.as_str()));
        // Every remaining materialized output must be an auxiliary output we
        // deliberately excluded from the device slice; a non-auxiliary
        // materialization signals a real binding bug and must still fail.
        if let Some(unexpected) = named.keys().find(|name| !aux_names.contains(name.as_str())) {
            bail!(
                "native CUDA {error_context} unexpectedly materialized bound output '{unexpected}'"
            );
        }
        self.last_conditioning = match (&self.hidden_output, hidden) {
            (Some(name), Some(tensor)) => Some(
                NativeConditioningOutputs::from_host_single(
                    self.conditioning_outputs.clone(),
                    extract_last_row(&tensor)?,
                )
                .with_context(|| format!("read native decoder hidden output '{name}'"))?,
            ),
            (Some(name), None) => {
                bail!("native decoder omitted declared hidden output '{name}'")
            }
            (None, _) => None,
        };
        let logits = extract_logits(&logits)?;
        if logits.iter().flatten().any(|value| !value.is_finite()) {
            bail!("native decoder produced non-finite logits");
        }
        state.set_logical_len(total_len)?;
        self.current_len = total_len;
        let stats = self.session.cache_stats();
        tracing::debug!(
            query_rows,
            total_len,
            kernels_compiled = stats.misses - compiles_before,
            kernel_cache_entries = stats.entries,
            kernel_cache_evictions = stats.evictions,
            "native CUDA multi-row forward"
        );
        Ok(logits)
    }

    /// Run one forward over `token_ids`, padding the query axis to a shape the
    /// kernel cache is likely to hold already.
    ///
    /// The padded rows are pure waste arithmetically, but they are also
    /// harmless: the causal mask keeps every real row from reading a padded
    /// one, the padded rows' logits are dropped, and the KV they write lands
    /// past the sequence's logical length, so the rewind below both hides it
    /// from the next forward and lets that forward overwrite it.
    pub(crate) fn decode_cuda(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
        last_logits_only: bool,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        crate::execution_metrics::uncovered_operation();
        let rows = self.invocation_sequence_rows(token_ids, step_inputs)?;
        let Some(padded) = self.padded_prefill_inputs(token_ids, step_inputs) else {
            let logits_row = last_logits_only.then(|| rows.saturating_sub(1));
            return self.decode_cuda_exact(token_ids, rows, past_len, step_inputs, logits_row);
        };
        let padded_rows = padded.tokens.len();
        let has_logits_indices = self
            .step_input_name(NativeStepInputSource::LogitsIndices)
            .is_some();
        let padded_logits_row =
            (last_logits_only && has_logits_indices).then(|| rows.saturating_sub(1));
        let mut logits = self.decode_cuda_exact(
            &padded.tokens,
            padded_rows,
            past_len,
            &padded.step_inputs,
            padded_logits_row,
        )?;
        if padded_logits_row.is_none() {
            if logits.len() < padded_rows {
                // This decoder does not answer one logits row per query row, so
                // there is no way to tell a real row's logits from a padded row's.
                // Give up on padding for good and redo the forward as asked.
                self.prefill_query_padding = false;
                self.rewind_inner(past_len)
                    .context("discard a padded native CUDA prefill this decoder cannot map back")?;
                let logits_row = last_logits_only.then(|| rows.saturating_sub(1));
                return self.decode_cuda_exact(token_ids, rows, past_len, step_inputs, logits_row);
            }
            logits.truncate(rows);
        }
        let real_len = past_len
            .checked_add(rows)
            .context("native decode context length overflow")?;
        self.rewind_inner(real_len)
            .context("roll a padded native CUDA prefill back to its real length")?;
        Ok(logits)
    }

    fn decode_cuda_exact(
        &mut self,
        token_ids: &[TokenId],
        rows: usize,
        past_len: usize,
        step_inputs: &[(String, Tensor)],
        logits_row: Option<usize>,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        crate::execution_metrics::uncovered_operation();
        let total_len = past_len
            .checked_add(rows)
            .context("native decode context length overflow")?;
        // Any declared `inputs_embeds` or generic `Routed` port forces the eager
        // device path: those ports arrive as per-step host tensors and are bound
        // as owned uploads, while the KV + attention-mask stay device-resident in
        // the persistent bindings (never round-tripping). The captured single-
        // token fast path below writes only the fixed token/mask/KV bindings, so
        // it cannot carry routed ports — a pure token-id decode (no routed ports)
        // keeps that byte-identical path. Inc3a introduced this for embeds; Inc3b
        // generalizes it to arbitrary routed ports via one shared owned build.
        let routed_positions = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .is_some_and(|position| step_inputs.iter().any(|(name, _)| name == position));
        if self.has_eager_step_inputs() || routed_positions {
            // Inc3c: for a single-token decode step, drive the per-step ports
            // through their persistent device bindings + the captured
            // `run_one_token` state machine (recovering the graph-capture fast
            // path lost to the eager owned uploads). This is default-on for
            // capture-eligible decoders (`state.capture_step_inputs`); multi-token
            // prefill, an ineligible decoder, or the `…CAPTURE_STEP_INPUTS=0`
            // opt-out use the eager owned path.
            let capture =
                token_ids.len() == 1 && self.cuda_routed_step_capture_eligible(rows, step_inputs);
            if capture {
                return self.decode_cuda_captured_step_inputs(
                    token_ids,
                    past_len,
                    total_len,
                    step_inputs,
                );
            }
            return self.decode_cuda_eager_step_inputs(
                token_ids,
                past_len,
                total_len,
                step_inputs,
                logits_row,
            );
        }
        if let Some((name, _)) = step_inputs.first() {
            bail!(
                "native CUDA target decode received routed host step input '{name}' but the decoder declares no matching inputs_embeds/routed port; declare a pipeline dataflow edge to this exact decoder port"
            );
        }
        let token_input = self
            .step_input_name(NativeStepInputSource::TokenIds)
            .context("native CUDA decoder has no token input binding")?
            .to_owned();
        let position_input = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned);
        // Inc-1b PR-2: decide decode-inline routing before borrowing `cuda`
        // mutably below (the decision reads `self.session`/`self.decode_inline`).
        let route_inline = self.route_decode_inline(token_ids);
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        // Single-token decode freezes the mask to the current physical bucket so
        // the step is CUDA-graph-capture eligible. This is not a fixed-capacity
        // constraint: when `ensure_capacity` grows the bucket, it invalidates the
        // old capture and the existing state machine re-captures against the new
        // buffers, matching ORT shared-buffer growth. Multi-token prefill keeps
        // the growing logical length (prefix-sensitive causal island). A mask
        // whose logical valid length feeds a non-capacity-aware consumer (see
        // `decode_mask_expose_len`) cannot be frozen and uses `total_len`.
        let mask_expose = if token_ids.len() == 1 {
            state.decode_mask_expose_len(total_len)
        } else {
            total_len
        };
        state.extend_mask(if grew { 0 } else { past_len }, total_len, mask_expose)?;

        if token_ids.len() == 1 {
            state.write_decode_inputs(token_ids[0], past_len)?;
            state.prepare_decode_workspace_after_capacity_growth(&mut self.session, grew)?;
            if route_inline {
                // Inc-1b PR-3: route this single-token decode step to the
                // decode-specialized inlined-body sibling exec and drive its
                // CUDA-graph capture state machine so the inlined body folds into
                // a replayed device graph (capture engages only because
                // `route_inline` is true — i.e. the model has an inlineable
                // single-trip recurrent `Scan` and a sibling was built). It binds the identical persistent device
                // KV/state bindings, so recurrent-state continuity across the
                // prefill→decode boundary is preserved (design §3). The main
                // exec's capture machine stays dormant on decode, so the shared
                // EP's single graph slot + capture-error latch are owned solely by
                // the sibling.
                let step_profile = CudaStepProfile::begin(past_len, total_len);
                let mut step_wall = CudaStepWallBreakdown::default();
                let run_start = std::time::Instant::now();
                if let Err(error) = state.run_one_token_inline(&mut self.session, &self.trace) {
                    let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                    return Err(error.context(format!(
                        "native CUDA decode-inline forward pass failed{diagnosis}"
                    )));
                }
                step_wall.run_ms = run_start.elapsed().as_secs_f64() * 1_000.0;
                let logits_start = std::time::Instant::now();
                let logits = state.read_logits()?;
                step_wall.logits_read_ms = logits_start.elapsed().as_secs_f64() * 1_000.0;
                // Detection-before-consumption (Harry #588 PR-3 rec #1): the
                // logits read above is the single per-step device→host sync.
                // Piggyback on it to poll the shared capture-error word — a
                // captured sibling replay that violated a device-side bound
                // latches the flag; fail hard before consuming the produced token.
                // The latch lives on the shared EP, so this reads the sibling's
                // replay result even though the poll is the main-exec-facing call.
                let capture_check_start = std::time::Instant::now();
                let capture_error = self.session.check_device_capture_error()?;
                step_wall.capture_check_ms = capture_check_start.elapsed().as_secs_f64() * 1_000.0;
                if capture_error != 0 {
                    let _ = state.invalidate_graph(&mut self.session);
                    bail!(
                        "native CUDA decode-inline aborted: device capture validation violation (flags=0x{capture_error:x}) detected during captured graph replay; the produced token was rejected before consumption and the decode-inline graph was invalidated"
                    );
                }
                let finite_check_start = std::time::Instant::now();
                if logits.iter().flatten().any(|value| !value.is_finite()) {
                    bail!("native decoder produced non-finite logits");
                }
                step_wall.finite_check_ms = finite_check_start.elapsed().as_secs_f64() * 1_000.0;
                if let Some(profile) = step_profile {
                    profile.finish("decode_inline", step_wall);
                }
                if let Some(hidden_output) = self.hidden_output.as_deref() {
                    self.last_conditioning = Some(NativeConditioningOutputs::from_host_single(
                        self.conditioning_outputs.clone(),
                        read_aux_hidden_last_row(state, hidden_output)?,
                    )?);
                }
                state.set_logical_len(total_len)?;
                self.current_len = total_len;
                return Ok(logits);
            }
            let step_profile = CudaStepProfile::begin(past_len, total_len);
            let mut step_wall = CudaStepWallBreakdown::default();
            let run_start = std::time::Instant::now();
            if let Err(error) = state.run_one_token(&mut self.session, &self.trace) {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                return Err(error.context(format!(
                    "native CUDA decoder forward pass failed{diagnosis}"
                )));
            }
            step_wall.run_ms = run_start.elapsed().as_secs_f64() * 1_000.0;
            let logits_start = std::time::Instant::now();
            let logits = state.read_logits()?;
            step_wall.logits_read_ms = logits_start.elapsed().as_secs_f64() * 1_000.0;
            // Detection-before-consumption: the logits read above is the single
            // per-step device→host sync. Piggyback on it to poll the shared
            // capture-error word (no extra synchronize). If a captured replay
            // violates a device-side bound, kernels latch the flag and avoid the
            // unsafe access, so fail hard before consuming the produced token.
            let capture_check_start = std::time::Instant::now();
            let capture_error = self.session.check_device_capture_error()?;
            step_wall.capture_check_ms = capture_check_start.elapsed().as_secs_f64() * 1_000.0;
            if capture_error != 0 {
                let _ = state.invalidate_graph(&mut self.session);
                bail!(
                    "native CUDA decoder aborted: device capture validation violation (flags=0x{capture_error:x}) detected during captured graph replay; the produced token was rejected before consumption and the decode graph was invalidated"
                );
            }
            let finite_check_start = std::time::Instant::now();
            if logits.iter().flatten().any(|value| !value.is_finite()) {
                bail!("native decoder produced non-finite logits");
            }
            step_wall.finite_check_ms = finite_check_start.elapsed().as_secs_f64() * 1_000.0;
            if let Some(profile) = step_profile {
                profile.finish("decode", step_wall);
            }
            if let Some(hidden_output) = self.hidden_output.as_deref() {
                self.last_conditioning = Some(NativeConditioningOutputs::from_host_single(
                    self.conditioning_outputs.clone(),
                    read_aux_hidden_last_row(state, hidden_output)?,
                )?);
            }
            state.set_logical_len(total_len)?;
            self.current_len = total_len;
            return Ok(logits);
        }

        self.run_cuda_eager_rows(
            token_ids,
            past_len,
            total_len,
            &token_input,
            position_input.as_deref(),
            logits_row,
            "decoder",
        )
    }

    /// True when the decoder declares any `inputs_embeds` or generic `Routed`
    /// step input — the ports that must be uploaded per step and therefore force
    /// the eager (uncaptured) CUDA device path in [`Self::decode_cuda`], and are
    /// excluded from the decode-inline fast path by `route_decode_inline`.
    pub(super) fn has_eager_step_inputs(&self) -> bool {
        self.step_input_name(NativeStepInputSource::InputsEmbeds)
            .is_some()
            || self
                .step_input_name(NativeStepInputSource::Routed)
                .is_some()
    }

    /// Inc3c captured single-token decode for decoders with `inputs_embeds`
    /// and/or routed ports. Instead of re-binding fresh owned inputs (the eager
    /// path), it writes the one-token embedding + routed bytes into their
    /// **persistent** device bindings — mirroring how the token path writes the
    /// token id via [`DecodeCudaState::write_decode_inputs`] — then drives the
    /// CUDA-graph warmup/capture/replay state machine (`run_one_token`). The mask
    /// is frozen to the physical bucket (capture-eligible) and the KV cache stays
    /// device-resident and is advanced inside the captured graph, exactly like
    /// the token-id captured path. This is the Inc3c perf lever: it recovers the
    /// graph-capture fast path the eager per-step uploads forfeited.
    fn decode_cuda_captured_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        total_len: usize,
        supplied: &[(String, Tensor)],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        crate::execution_metrics::uncovered_operation();
        debug_assert_eq!(
            token_ids.len(),
            1,
            "captured step-input path is single-token"
        );
        super::NATIVE_DECODER_CAPTURED_STEP_INPUT_DECODES
            .fetch_add(1, super::AtomicOrdering::Relaxed);
        let position = past_len;
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        // Freeze the mask to the physical bucket so the step stays capture
        // eligible (identical to the token-id captured path); bucket growth
        // re-captures against the new buffers.
        let mask_expose = state.decode_mask_expose_len(total_len);
        state.extend_mask(if grew { 0 } else { past_len }, total_len, mask_expose)?;
        state.write_captured_step_inputs(supplied, position)?;
        state.prepare_decode_workspace_after_capacity_growth(&mut self.session, grew)?;

        let step_profile = CudaStepProfile::begin(past_len, total_len);
        let mut step_wall = CudaStepWallBreakdown::default();
        let run_start = std::time::Instant::now();
        if let Err(error) = state.run_one_token(&mut self.session, &self.trace) {
            let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
            return Err(error.context(format!(
                "native CUDA decoder forward pass failed{diagnosis}"
            )));
        }
        step_wall.run_ms = run_start.elapsed().as_secs_f64() * 1_000.0;
        let logits_start = std::time::Instant::now();
        let logits = state.read_logits()?;
        step_wall.logits_read_ms = logits_start.elapsed().as_secs_f64() * 1_000.0;
        // Detection-before-consumption: piggyback on the single logits sync to
        // poll the shared capture-error word (mirrors the token captured path).
        let capture_check_start = std::time::Instant::now();
        let capture_error = self.session.check_device_capture_error()?;
        step_wall.capture_check_ms = capture_check_start.elapsed().as_secs_f64() * 1_000.0;
        if capture_error != 0 {
            let _ = self
                .cuda
                .as_mut()
                .context("CUDA decode state is not initialized")?
                .invalidate_graph(&mut self.session);
            bail!(
                "native CUDA decoder aborted: device capture validation violation (flags=0x{capture_error:x}) detected during captured graph replay of a per-step-input decode; the produced token was rejected before consumption and the decode graph was invalidated"
            );
        }
        let finite_check_start = std::time::Instant::now();
        if logits.iter().flatten().any(|value| !value.is_finite()) {
            bail!("native decoder produced non-finite logits");
        }
        step_wall.finite_check_ms = finite_check_start.elapsed().as_secs_f64() * 1_000.0;
        if let Some(profile) = step_profile {
            profile.finish("captured_step_inputs", step_wall);
        }
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        state.set_logical_len(total_len)?;
        self.current_len = total_len;
        Ok(logits)
    }

    /// [`Self::decode_cuda_captured_step_inputs`], but selecting the greedy token
    /// with the device argmax instead of returning host logits.
    ///
    /// The forward pass is the identical captured replay; only the epilogue
    /// differs, and that epilogue is where the cost was. Reading logits moves the
    /// whole vocabulary to the host every token — 404 KB for this repo's 202048
    /// -entry vocabulary — drains the stream to do it, and then walks all 202048
    /// values on the CPU for the finiteness check. Reading the greedy result
    /// moves eight bytes.
    ///
    /// Tie-breaking is `device_argmax`'s lowest-index rule, which is the same
    /// rule the host `sample_greedy` uses, so the token stream is unchanged.
    /// The device argmax also returns the shared capture-error word, so the
    /// detection-before-consumption check is preserved without a second sync
    /// (this is why there is no separate `check_device_capture_error` call).
    ///
    /// The dropped non-finite check is not a loss of safety here: a NaN logit
    /// cannot win an argmax whose comparison is a strict `>` seeded from
    /// negative infinity, and the capture-error word still catches a device-side
    /// violation. The host path keeps its check, since it is the path that hands
    /// raw logits to processors.
    pub(crate) fn decode_cuda_captured_step_inputs_greedy(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        total_len: usize,
        supplied: &[(String, Tensor)],
    ) -> anyhow::Result<TokenId> {
        crate::execution_metrics::uncovered_operation();
        debug_assert_eq!(
            token_ids.len(),
            1,
            "captured step-input path is single-token"
        );
        super::NATIVE_DECODER_CAPTURED_STEP_INPUT_DECODES
            .fetch_add(1, super::AtomicOrdering::Relaxed);
        let position = past_len;
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        let mask_expose = state.decode_mask_expose_len(total_len);
        state.extend_mask(if grew { 0 } else { past_len }, total_len, mask_expose)?;
        state.write_captured_step_inputs(supplied, position)?;
        state.prepare_decode_workspace_after_capacity_growth(&mut self.session, grew)?;

        if let Err(error) = state.run_one_token(&mut self.session, &self.trace) {
            let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
            return Err(error.context(format!(
                "native CUDA decoder forward pass failed{diagnosis}"
            )));
        }
        let (token_id, capture_error) = state.read_greedy_result(&mut self.session)?;
        if capture_error != 0 {
            let _ = state.invalidate_graph(&mut self.session);
            bail!(
                "native CUDA decoder aborted: device capture validation violation (flags=0x{capture_error:x}) detected during captured graph replay of a per-step-input greedy decode; the produced token was rejected before consumption and the decode graph was invalidated"
            );
        }
        state.set_logical_len(total_len)?;
        self.current_len = total_len;
        Ok(token_id)
    }

    /// Whether a single-token step carrying routed per-step ports can take the
    /// captured device-argmax epilogue above.
    pub(crate) fn captured_step_input_greedy_supported(&self) -> bool {
        self.has_eager_step_inputs()
            && self
                .cuda
                .as_ref()
                .is_some_and(|state| state.capture_step_inputs && state.greedy_fastpath_supported())
    }

    /// Generic eager CUDA decode step for decoders with `inputs_embeds` and/or
    /// arbitrary `Routed` ports (Inc3a embeds, generalized in Inc3b). Builds the
    /// owned per-step upload set from **every** declared non-KV step input the
    /// same way the CPU path does (`prepare_cpu_step_inputs`) — generating token
    /// ids / position ids, pulling `inputs_embeds`/routed tensors from `supplied`
    /// by exact graph-port name — with the single CUDA-specific exclusion that
    /// `attention_mask` is a **persistent device binding** (filled by
    /// `extend_mask`), never an owned input. So only the small per-step tensors
    /// (embedding + any routed hidden/state, one token's worth) cross host→
    /// device; the attention mask and KV cache stay device-resident on the GPU.
    fn decode_cuda_eager_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        total_len: usize,
        supplied: &[(String, Tensor)],
        logits_row: Option<usize>,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        crate::execution_metrics::uncovered_operation();
        let owned = self
            .prepare_cuda_owned_step_inputs(token_ids, past_len, total_len, supplied, logits_row)?;

        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        // These uploads are fresh device inputs every step, so this path is not
        // CUDA-graph captured; expose the growing logical mask width (matching the
        // eager token forward) rather than freezing to physical capacity.
        state.extend_mask(if grew { 0 } else { past_len }, total_len, total_len)?;
        // Re-prepare the governed workspace when the KV bucket grew so the
        // persistent `::Attention` fp32 score scratch is sized for the new,
        // larger bucket (Bug 1). #1189 added this to the captured/greedy decode
        // paths but not to this routed-step eager path, which can rebucket just
        // the same; without it the first execute past a power-of-two boundary
        // needs exactly 2× the reserved workspace and trips the prepared-
        // workspace invariant. Cheap: only fires on the rare `grew` transition.
        state.prepare_decode_workspace_after_capacity_growth(&mut self.session, grew)?;

        self.run_cuda_eager_rows_owned(owned, total_len, total_len - past_len, "decoder")
    }

    /// Build the owned per-step upload set for the eager CUDA path from every
    /// declared non-KV step input, mirroring the CPU `prepare_cpu_step_inputs`
    /// contract but skipping `attention_mask` (a persistent CUDA device binding).
    /// Errors on any routed port that was not supplied, or any supplied tensor
    /// that maps to no declared port — the same validation the CPU path applies.
    fn prepare_cuda_owned_step_inputs<'a>(
        &self,
        token_ids: &[TokenId],
        past_len: usize,
        total_len: usize,
        supplied: &'a [(String, Tensor)],
        logits_row: Option<usize>,
    ) -> anyhow::Result<Vec<(String, std::borrow::Cow<'a, Tensor>)>> {
        use std::borrow::Cow;
        let mut supplied_map = cuda_supplied_step_inputs(supplied)?;
        let rows = total_len - past_len;

        let mut owned = Vec::with_capacity(self.step_inputs.len());
        for binding in &self.step_inputs {
            let tensor = match binding.source {
                // The attention mask is a persistent device binding on CUDA
                // (filled by `extend_mask`), never an owned per-step upload.
                NativeStepInputSource::AttentionMask => continue,
                NativeStepInputSource::TokenIds => {
                    let ids = token_ids.iter().map(|&id| i64::from(id)).collect::<Vec<_>>();
                    Cow::Owned(Tensor::from_i64(&[1, token_ids.len()], &ids)?)
                }
                NativeStepInputSource::PositionIds => {
                    self.cuda_step_position(
                        supplied_map.remove(binding.name.as_str()), past_len, total_len,
                    )?
                }
                NativeStepInputSource::InputsEmbeds => supplied_map
                    .remove(binding.name.as_str())
                    .map(Cow::Borrowed)
                    .with_context(|| {
                        format!(
                            "declared inputs_embeds input '{}' was not supplied to the native CUDA decode step; route the current embedding component output to this exact decoder port",
                            binding.name
                        )
                    })?,
                NativeStepInputSource::LogitsIndices => {
                    Cow::Owned(if let Some(row) = logits_row {
                        Tensor::from_i64(&[1], &[row as i64])?
                    } else {
                        let all: Vec<i64> = (0..rows as i64).collect();
                        Tensor::from_i64(&[rows], &all)?
                    })
                }
                NativeStepInputSource::ValidTokens => {
                    bail!("Native CUDA does not admit the host-bound valid-tokens role");
                }
                NativeStepInputSource::Routed => supplied_map
                    .remove(binding.name.as_str())
                    .map(Cow::Borrowed)
                    .with_context(|| {
                        format!(
                            "native CUDA decode graph input '{}' has no generated role and no routed step tensor; declare a pipeline dataflow edge to this exact decoder port",
                            binding.name
                        )
                    })?,
            };
            owned.push((binding.name.clone(), tensor));
        }

        if !supplied_map.is_empty() {
            let mut unknown = supplied_map.keys().copied().collect::<Vec<_>>();
            unknown.sort_unstable();
            bail!(
                "native CUDA decode received routed step inputs that are not declared graph ports: {unknown:?}"
            );
        }
        Ok(owned)
    }

    /// Speculative **verify** primitive (option (b): the safe eager M=K path).
    ///
    /// Runs the `draft` candidate tokens (K = `draft.len()`) through the target
    /// in a single eager forward and returns `[K, vocab]` host logits — one
    /// predicted-distribution row per draft position. This is the primitive
    /// WP2/WP3 build on: the driver compares each row's argmax against `draft`
    /// to find the accepted prefix (plus the free bonus token) and then rewinds
    /// the device KV to the committed length.
    ///
    /// It never enters the M=1 captured-graph greedy hot path — it always takes
    /// the eager multi-token forward (`decode_cuda_eager`) so the 762 tok/s plain
    /// path stays byte-identical. Greedy is the target regime, but returning raw
    /// logits also lets a driver fall back to host sampling for non-greedy
    /// requests. `past` must equal the committed length (`current_len`).
    pub fn decode_verify(&mut self, draft: &[TokenId], past: usize) -> anyhow::Result<LogitsBatch> {
        if draft.is_empty() {
            bail!("native decode_verify requires at least one draft token");
        }
        if past != self.current_len {
            bail!(
                "native decode_verify past length mismatch: caller supplied {past}, adapter holds {}",
                self.current_len
            );
        }
        if self.cuda.is_some() {
            return self
                .decode_cuda_eager(draft, past)
                .map(LogitsBatch::from_host_rows);
        }
        // CPU/Plugin sessions run any M>1 forward eagerly through the shared
        // decode path, which preserves all preflight guards and explicit
        // chunking while keeping small speculative verify batches (`S <= 12`)
        // unchunked for single-forward trajectory capture.
        <Self as DecodeBackend>::decode(self, draft, past)
    }

    /// Eager multi-token (M=K) CUDA forward used by the verify primitive.
    ///
    /// Self-contained on purpose: it mirrors `decode_cuda`'s eager branch but is
    /// a *separate* method so the M=1 captured-graph hot path in `decode_cuda`
    /// stays byte-identical and out of verify's blast radius. It invalidates any
    /// captured graph (option (b) captures nothing), rebuilds host `[1,K]`
    /// input/position tensors, runs against the device KV/mask bindings, and
    /// advances the KV logical length to `past_len + K`.
    ///
    /// The whole pass is wrapped in its own trace span so Deckard's per-op
    /// timings under it remain attributable to the verify forward.
    fn decode_cuda_eager(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        crate::execution_metrics::uncovered_operation();
        let _verify_span = self
            .trace
            .span("native_decode_verify", "spec")
            .with_args(Args::new().with("rows", token_ids.len() as u64));
        let total_len = past_len
            .checked_add(token_ids.len())
            .context("native decode context length overflow")?;
        let token_input = self
            .step_input_name(NativeStepInputSource::TokenIds)
            .context("native CUDA decoder has no token input binding")?
            .to_owned();
        let position_input = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned);
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        state.extend_mask(if grew { 0 } else { past_len }, total_len, total_len)?;
        // Re-prepare the governed workspace when the KV bucket grew so the
        // persistent `::Attention` fp32 score scratch is sized for the new,
        // larger bucket (Bug 1). #1189 added this guard to the captured/greedy
        // decode paths but not to this spec-decode verify path, which rebuckets
        // when `past + K` crosses a power-of-two boundary; without it the verify
        // forward trips the prepared-workspace invariant. Only fires on `grew`.
        state.prepare_decode_workspace_after_capacity_growth(&mut self.session, grew)?;
        // Option-c: when verify capture is configured and this verify hits the
        // fixed width M, run it through the captured Verify graph slot (replayable
        // across steps) instead of the eager per-op-launch path. A tail verify at
        // width != M falls through to the eager path, which leaves the captured
        // verify graph installed for the next full-width step.
        if self.verify_capture_width() == Some(token_ids.len()) {
            return self.run_verify_captured(token_ids, past_len, total_len);
        }
        self.run_cuda_eager_rows(
            token_ids,
            past_len,
            total_len,
            &token_input,
            position_input.as_deref(),
            None,
            "verify",
        )
    }

    pub(crate) fn decode_cuda_greedy(
        &mut self,
        token_id: TokenId,
        past_len: usize,
    ) -> anyhow::Result<TokenId> {
        crate::execution_metrics::uncovered_operation();
        let route_inline = self.route_decode_inline(std::slice::from_ref(&token_id));
        let total_len = past_len
            .checked_add(1)
            .context("native decode context length overflow")?;
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        state.extend_mask(
            if grew { 0 } else { past_len },
            total_len,
            state.decode_mask_expose_len(total_len),
        )?;
        state.write_decode_inputs(token_id, past_len)?;
        state.prepare_decode_workspace_after_capacity_growth(&mut self.session, grew)?;
        if route_inline {
            // Inc-1b PR-3: run this single-token decode step through the
            // decode-specialized inlined-body sibling exec, driving its CUDA-graph
            // capture state machine so the inlined body folds into a replayed
            // device graph (flag-gated via `route_inline`). It binds the identical
            // persistent device KV/state bindings, so recurrent-state continuity
            // across the prefill→decode boundary is preserved (design §3). The
            // greedy token is read with the same device-argmax kernel the captured
            // path uses, so tie-breaking is byte-identical and the full logits
            // never round-trip to the host.
            if let Err(error) = state.run_one_token_inline(&mut self.session, &self.trace) {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                return Err(error.context(format!(
                    "native CUDA decode-inline forward pass failed{diagnosis}"
                )));
            }
            // Detection-before-consumption (Harry #588 PR-3 rec #1): the greedy
            // device-argmax read already returns the shared capture-error word;
            // reject the token before consumption if a captured sibling replay
            // latched a device-side violation.
            let (token_id, capture_error) = state.read_greedy_result(&mut self.session)?;
            if capture_error != 0 {
                let _ = state.invalidate_graph(&mut self.session);
                bail!(
                    "native CUDA decode-inline aborted: device capture validation violation (flags=0x{capture_error:x}) detected during captured graph replay; the produced token was rejected before consumption and the decode-inline graph was invalidated"
                );
            }
            state.set_logical_len(total_len)?;
            self.current_len = total_len;
            return Ok(token_id);
        }
        if let Err(error) = state.run_one_token(&mut self.session, &self.trace) {
            let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
            return Err(error.context(format!(
                "native CUDA decoder forward pass failed{diagnosis}"
            )));
        }
        let (token_id, capture_error) = state.read_greedy_result(&mut self.session)?;
        if capture_error != 0 {
            let _ = state.invalidate_graph(&mut self.session);
            bail!(
                "native CUDA decoder aborted: device capture validation violation (flags=0x{capture_error:x}) detected during captured graph replay; the produced token was rejected before consumption and the decode graph was invalidated"
            );
        }
        state.set_logical_len(total_len)?;
        self.current_len = total_len;
        Ok(token_id)
    }

    /// The configured device-token-loop chain depth for this session (`0` when
    /// the loop is disabled or the topology is not device-loopable).
    pub(crate) fn device_token_loop_k(&self) -> usize {
        self.cuda
            .as_ref()
            .map_or(0, DecodeCudaState::device_token_loop_k)
    }

    /// Device-resident token-feedback loop (opt-in via
    /// `ONNX_GENAI_DEVICE_TOKEN_LOOP`): enqueue up to `k_request` captured decode
    /// replays back-to-back with a device token-writer stitched between them, so
    /// the host leaves the per-step critical path (no argmax read-back sync, no
    /// next-token H2D between replays), and drain the accumulated token ids in
    /// **one** D2H read.
    ///
    /// Byte-identical to the per-token [`Self::decode_cuda_greedy`] path: the
    /// device token-writer folds the *same* device-argmax token (`greedy_result[0]`)
    /// into the *same* persistent `input_ids`/`position_ids`/mask bindings the
    /// host writes would, so the greedy token sequence is unchanged. Capture-error
    /// latching is preserved (the per-step words are OR-ed on-device and rejected
    /// at drain).
    ///
    /// Any structural reason to decline — the loop is off, the graph is not yet
    /// in the replay-ready phase, an inline-routed step, or a capacity boundary —
    /// falls back to a single captured [`Self::decode_cuda_greedy`] step, which
    /// owns the warmup/capture/growth state machine. Returns the `1..=k` selected
    /// token ids in order.
    pub(crate) fn decode_cuda_greedy_loop(
        &mut self,
        seed_token: TokenId,
        past_len: usize,
        k_request: usize,
    ) -> anyhow::Result<Vec<TokenId>> {
        crate::execution_metrics::uncovered_operation();
        // Keep inline-routing state coherent with the per-token entry point,
        // then decide whether the device loop applies to this step.
        self.maybe_enable_decode_inline(std::slice::from_ref(&seed_token));
        let route_inline = self.route_decode_inline(std::slice::from_ref(&seed_token));
        let applies = {
            let state = self
                .cuda
                .as_ref()
                .context("CUDA decode state is not initialized")?;
            state.device_token_loop_ready
                && state.device_token_loop_k >= 2
                && k_request >= 2
                && state.graph_phase == DecodeCudaGraphPhase::Ready
        };
        if route_inline || !applies {
            return Ok(vec![self.decode_cuda_greedy(seed_token, past_len)?]);
        }

        // Clamp the chain depth to the configured cap and keep the whole chain
        // inside the current KV bucket so no reallocation (which retires the
        // captured graph) happens mid-chain.
        let (cap_k, max_len, hard_max_len) = {
            let state = self.cuda.as_ref().unwrap();
            (
                state.device_token_loop_k,
                state.max_len,
                state.hard_max_len(),
            )
        };
        let mut k = k_request.min(cap_k);
        k = k.min(max_len.saturating_sub(past_len));
        if k < 2 || past_len + k > hard_max_len {
            return Ok(vec![self.decode_cuda_greedy(seed_token, past_len)?]);
        }
        let total_len = past_len + k;

        // Ensure capacity for the full chain up-front; a growth here retires the
        // captured graph, so route this step through the single captured path.
        let grew = {
            let state = self.cuda.as_mut().unwrap();
            state.ensure_capacity(&mut self.session, total_len)?
        };
        if grew || self.cuda.as_ref().unwrap().graph_phase != DecodeCudaGraphPhase::Ready {
            return Ok(vec![self.decode_cuda_greedy(seed_token, past_len)?]);
        }

        // Prime the first step on the host (one async H2D, no sync) so the chain
        // is byte-identical to the per-token path regardless of prior device
        // state, and clear the capture-error accumulator.
        {
            let state = self.cuda.as_mut().unwrap();
            state.write_decode_inputs(seed_token, past_len)?;
            let expose = state.decode_mask_expose_len(past_len + 1);
            state.extend_mask(past_len, past_len + 1, expose)?;
            state.reset_device_token_loop_error()?;
        }

        // Enqueue k replays back-to-back with the device token-writer stitched
        // between them — no host sync inside the loop.
        let mut produced = 0_usize;
        for step in 0..k {
            let state = self.cuda.as_mut().unwrap();
            if let Err(error) = state.run_one_token(&mut self.session, &self.trace) {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                return Err(error.context(format!(
                    "native CUDA device-token-loop forward pass failed{diagnosis}"
                )));
            }
            let still_ready = state.graph_phase == DecodeCudaGraphPhase::Ready;
            state.run_device_argmax()?;
            let next_position = i64::try_from(past_len + 1 + step)
                .context("device token loop position exceeds i64 range")?;
            state.device_token_writer_step(next_position, step as u32)?;
            state.device_token_loop_steps += 1;
            produced += 1;
            if !still_ready {
                // A control-flow branch flip retired the captured graph after
                // this step (its token was produced eagerly and is valid); stop
                // chaining and let the next call re-warm on the single-step path.
                break;
            }
        }

        // One D2H drain for the whole chain: the accumulated token ids plus the
        // OR-ed capture-error word (detection-before-consumption).
        let (tokens, capture_error) = {
            let state = self.cuda.as_mut().unwrap();
            state.drain_device_token_loop(produced)?
        };
        if capture_error != 0 {
            let state = self.cuda.as_mut().unwrap();
            let _ = state.invalidate_graph(&mut self.session);
            bail!(
                "native CUDA device-token-loop aborted: device capture validation violation (flags=0x{capture_error:x}) detected during a chained captured graph replay; the produced tokens were rejected before consumption and the decode graph was invalidated"
            );
        }

        let new_len = past_len + produced;
        {
            let state = self.cuda.as_mut().unwrap();
            // Undo the device token-writer's trailing mask bit one position past
            // the last consumed token so the persistent mask matches the
            // per-token path exactly (byte-identical, and no stale `1` leaks into
            // a later prefill after reset).
            state.clear_trailing_mask_bit(new_len)?;
            state.set_logical_len(new_len)?;
        }
        self.current_len = new_len;
        Ok(tokens)
    }

    /// sequences together, one token each, and return the `batch` selected token
    /// ids (row `i` = the greedy token of sequence `i`). Every sequence shares
    /// the uniform decode length `past_len → past_len + 1`, so a single mask
    /// window and one `run_one_token` forward drive all rows; the batched device
    /// argmax reads N rows back.
    ///
    /// This is the reachable batch-N entry point: `tokens.len()` must equal the
    /// pinned session batch. It is NOT wired into the single-sequence generation
    /// driver — presenting N real sequences with N independently seeded KV states
    /// is the stage 2c caller — so this is exercised directly by the batch
    /// measurement harness (`profile_native --native-decode-batch-sweep`) and by
    /// row-identity assertions there. The greedy device argmax already returns N
    /// rows (2b-impl-3), so no logits round-trip is needed.
    ///
    /// Uniform batches are the special case of the ragged path (stage 3a, #750):
    /// every row shares `past_len` and advances, so this forwards to
    /// [`Self::decode_cuda_greedy_batch_ragged`] with a uniform per-row length
    /// and an all-`true` advance mask. The delegation is byte-identical to the
    /// former single-shared-window implementation (identical mask windows,
    /// identical positions).
    pub(crate) fn decode_cuda_greedy_batch(
        &mut self,
        tokens: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<Vec<TokenId>> {
        crate::execution_metrics::uncovered_operation();
        let batch = self
            .cuda
            .as_ref()
            .context("CUDA decode state is not initialized")?
            .batch;
        let past_lens = vec![past_len; batch];
        let advances = vec![true; batch];
        self.decode_cuda_greedy_batch_ragged(tokens, &past_lens, &advances)
    }

    /// Ragged batch-N greedy decode step (stage 3a, #750): step `batch`
    /// sequences together, one token each, where row `r` sits at its own logical
    /// length `past_lens[r]` and advances only if `advances[r]`. Returns the
    /// `batch` selected token ids (row `i` = the greedy token of sequence `i`).
    ///
    /// Per-row geometry:
    /// - **Length.** Each row's attention-mask window is `past_lens[r] + 1` (its
    ///   own prefix plus the new token); the model reduces that to the row's
    ///   `seqlens_k = past_lens[r]` and writes present KV at that per-row offset.
    /// - **Position.** `position_ids[r] = past_lens[r]`, so each row's rotary
    ///   position and causal frame match what it would see run alone.
    /// - **Physical extent.** The shared KV logical length is advanced to
    ///   `max(past_lens) + 1`; shorter rows ignore the padded suffix via their
    ///   own (shorter) mask window.
    ///
    /// The mask width is frozen to the physical bucket, so only mask *values*
    /// vary per step and CUDA-graph capture survives per-row lengths. A held row
    /// (`advances[r] == false`) re-attends its own prefix and reprocesses at its
    /// current position; its present KV write lands at its unchanged offset
    /// (overwritten harmlessly next step) and its logical length does not grow —
    /// the mechanism a continuous batcher uses to stall a row while its peers
    /// advance.
    pub(crate) fn decode_cuda_greedy_batch_ragged(
        &mut self,
        tokens: &[TokenId],
        past_lens: &[usize],
        advances: &[bool],
    ) -> anyhow::Result<Vec<TokenId>> {
        crate::execution_metrics::uncovered_operation();
        let profile_past = past_lens.iter().copied().max().unwrap_or(0);
        let profile_total = profile_past.saturating_add(1);
        let step_profile = CudaStepProfile::begin(profile_past, profile_total);
        let mut step_wall = CudaStepWallBreakdown::default();

        let run_start = std::time::Instant::now();
        let valid_lens = self.run_ragged_forward(tokens, past_lens, advances)?;
        step_wall.run_ms = run_start.elapsed().as_secs_f64() * 1_000.0;

        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        let read_start = std::time::Instant::now();
        let rows = state.read_greedy_result_batch(&mut self.session)?;
        step_wall.logits_read_ms = read_start.elapsed().as_secs_f64() * 1_000.0;
        for (sequence, (_, capture_error)) in rows.iter().enumerate() {
            if *capture_error != 0 {
                let _ = state.invalidate_graph(&mut self.session);
                bail!(
                    "native CUDA batch decoder aborted: device capture validation violation \
                     (flags=0x{capture_error:x}) on sequence {sequence} during captured graph \
                     replay; the produced tokens were rejected before consumption and the decode \
                     graph was invalidated"
                );
            }
        }
        self.commit_ragged_advance(&valid_lens, advances)?;
        if let Some(profile) = step_profile {
            profile.finish("decode_batch", step_wall);
        }
        Ok(rows.into_iter().map(|(token, _)| token).collect())
    }

    /// Host-logits ragged batch-N step (stage 3b, #750): identical geometry to
    /// [`Self::decode_cuda_greedy_batch_ragged`], but instead of the device-argmax
    /// fast path it reads the full `[batch, 1, vocab]` logits back to the host —
    /// one `[vocab]` row per batch slot — so a real host sampler (top-k/top-p,
    /// temperature, penalties) can drive selection. The device-argmax path is
    /// **not** removed: it stays the default for greedy decode because it never
    /// pays the D2H of the full logits. This is the seam the
    /// `ContinuousBatchManager` sampler consumes.
    ///
    /// The device capture-error latch is still checked *before* the host logits
    /// are consumed (detection-before-consumption): the cheap 8-byte-per-row
    /// argmax read-back doubles as the capture-validation read, and a latched
    /// violation invalidates the graph and rejects the step. The full-logits D2H
    /// cost is returned so the caller can report it honestly rather than bury it.
    pub(crate) fn decode_cuda_greedy_batch_ragged_logits(
        &mut self,
        tokens: &[TokenId],
        past_lens: &[usize],
        advances: &[bool],
    ) -> anyhow::Result<RaggedLogitsStep> {
        crate::execution_metrics::uncovered_operation();
        let valid_lens = self.run_ragged_forward(tokens, past_lens, advances)?;
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        // Detection-before-consumption: read the shared capture-error latch (the
        // argmax read-back carries it) and reject before touching the logits.
        let guard = state.read_greedy_result_batch(&mut self.session)?;
        for (sequence, (_, capture_error)) in guard.iter().enumerate() {
            if *capture_error != 0 {
                let _ = state.invalidate_graph(&mut self.session);
                bail!(
                    "native CUDA batch decoder aborted: device capture validation violation \
                     (flags=0x{capture_error:x}) on sequence {sequence} during captured graph \
                     replay; the produced logits were rejected before consumption and the decode \
                     graph was invalidated"
                );
            }
        }
        let (logits, d2h_bytes, d2h_time) = state.read_batch_row_logits()?;
        self.commit_ragged_advance(&valid_lens, advances)?;
        Ok(RaggedLogitsStep {
            logits,
            d2h_bytes,
            d2h_time,
        })
    }

    /// Shared ragged-step preamble: validate the per-row inputs, size the mask
    /// window and physical extent, ensure KV capacity, write the ragged mask and
    /// the per-row token/position inputs, and run the fused forward. Returns the
    /// per-row valid mask widths (`past_lens[r] + 1`) so the caller can advance
    /// the stepped rows after it has validated/consumed the forward's output.
    /// Does **not** read results or advance `row_lens` — those differ between the
    /// device-argmax and host-logits consumers.
    fn run_ragged_forward(
        &mut self,
        tokens: &[TokenId],
        past_lens: &[usize],
        advances: &[bool],
    ) -> anyhow::Result<Vec<usize>> {
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if tokens.len() != state.batch {
            bail!(
                "native CUDA batch greedy decode expects {} tokens (pinned batch), got {}",
                state.batch,
                tokens.len()
            );
        }
        if past_lens.len() != state.batch || advances.len() != state.batch {
            bail!(
                "native CUDA ragged batch greedy decode expects {} per-row lengths and advances, \
                 got {} / {}",
                state.batch,
                past_lens.len(),
                advances.len()
            );
        }
        if !state.greedy_fastpath_supported() {
            bail!(
                "native CUDA batch greedy decode requires the device-argmax fast path; this \
                 decoder's logits binding does not support it"
            );
        }
        // Per-row valid mask width (prefix + the new token) and the shared
        // physical extent this step must cover.
        let mut valid_lens = Vec::with_capacity(state.batch);
        for &past_len in past_lens {
            valid_lens.push(
                past_len
                    .checked_add(1)
                    .context("native decode context length overflow")?,
            );
        }
        let max_total = valid_lens
            .iter()
            .copied()
            .max()
            .context("native CUDA ragged batch requires at least one row")?;
        if state.mask_binding.is_none()
            && state.batch > 1
            && (valid_lens.iter().any(|&len| len != max_total)
                || advances.windows(2).any(|w| w[0] != w[1]))
        {
            bail!(
                "native CUDA ragged batch decode requires an attention_mask binding to isolate \
                 per-row KV lengths; maskless models only support uniform-length batches with \
                 matching advances (got past_lens={past_lens:?}, advances={advances:?})"
            );
        }
        if max_total > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(max_total));
        }
        state.ensure_capacity(&mut self.session, max_total)?;
        state.extend_mask_ragged(&valid_lens, state.decode_mask_expose_len(max_total))?;
        state.write_decode_inputs_batch(tokens, past_lens)?;
        if let Err(error) = state.run_one_token(&mut self.session, &self.trace) {
            let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
            return Err(error.context(format!(
                "native CUDA batch decoder forward pass failed{diagnosis}"
            )));
        }
        Ok(valid_lens)
    }

    /// Advance the stepped rows' logical lengths after a ragged forward and
    /// re-derive the shared physical extent. A held row (`advances[r] == false`)
    /// keeps its length.
    fn commit_ragged_advance(
        &mut self,
        valid_lens: &[usize],
        advances: &[bool],
    ) -> anyhow::Result<()> {
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        for (row, &advance) in advances.iter().enumerate() {
            if advance {
                state.row_lens[row] = valid_lens[row];
            }
        }
        let new_max = state.row_lens.iter().copied().max().unwrap_or(0);
        state.set_logical_len(new_max)?;
        self.current_len = new_max;
        Ok(())
    }
}

impl DecodeCudaState {
    pub(crate) fn kv_bytes_per_token(
        session: &InferenceSession,
        present_to_past: &HashMap<String, String>,
        fixed_state_inputs: &HashSet<String>,
        csa_record_specs: &[CsaRecordBindingSpec],
    ) -> anyhow::Result<usize> {
        let mut bytes = std::mem::size_of::<i64>();
        let csa_record_inputs = csa_record_specs
            .iter()
            .map(|spec| spec.past.as_str())
            .collect::<HashSet<_>>();
        for past in present_to_past.values() {
            if fixed_state_inputs.contains(past) || csa_record_inputs.contains(past.as_str()) {
                continue;
            }
            let meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == *past)
                .with_context(|| format!("missing CUDA KV input metadata for '{past}'"))?;
            if !matches!(
                meta.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            ) || meta.shape.len() != 4
            {
                bail!(
                    "CUDA KV input '{past}' must be rank-4 f32, f16 or bf16, got {:?} {:?}",
                    meta.dtype,
                    meta.shape
                );
            }
            let mut elements_per_token = 1usize;
            for (axis, dim) in meta.shape.iter().copied().enumerate() {
                let dim = if axis == 0 || axis == 2 {
                    1
                } else if let Dim::Static(value) = dim {
                    value
                } else {
                    bail!(
                        "cannot infer CUDA KV dimension {axis} for '{past}' shape {:?}",
                        meta.shape
                    );
                };
                elements_per_token = elements_per_token.checked_mul(dim).with_context(|| {
                    format!(
                        "CUDA KV bytes-per-token overflow for '{past}' shape {:?}",
                        meta.shape
                    )
                })?;
            }
            bytes = bytes
                .checked_add(
                    meta.dtype
                        .checked_storage_bytes(elements_per_token)
                        .with_context(|| {
                            format!(
                                "CUDA KV bytes-per-token overflow for '{past}' shape {:?}",
                                meta.shape
                            )
                        })?,
                )
                .with_context(|| {
                    format!(
                        "CUDA KV bytes-per-token overflow for '{past}' shape {:?}",
                        meta.shape
                    )
                })?;
        }
        for spec in csa_record_specs {
            let meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == spec.past)
                .with_context(|| {
                    format!(
                        "missing CUDA CSA {:?} input metadata for '{}'",
                        spec.role, spec.past
                    )
                })?;
            let row_width = match meta.shape.as_slice() {
                [_, _, Dim::Static(width)] if *width > 0 => *width,
                _ => bail!(
                    "CUDA CSA {:?} input '{}' must be rank-3 [batch, records, static width], got \
                     {:?}",
                    spec.role,
                    spec.past,
                    meta.shape
                ),
            };
            let record_bytes = meta
                .dtype
                .checked_storage_bytes(row_width)
                .with_context(|| {
                    format!(
                        "CUDA CSA {:?} input '{}' record byte size overflows for dtype {:?} width \
                         {row_width}",
                        spec.role, spec.past, meta.dtype
                    )
                })?;
            bytes = bytes
                .checked_add(record_bytes.div_ceil(spec.ratio.tokens_per_record()))
                .with_context(|| {
                    format!(
                        "CUDA CSA {:?} input '{}' amortized bytes-per-token overflow",
                        spec.role, spec.past
                    )
                })?;
        }
        Ok(bytes)
    }

    /// Build the padded physical and initial logical shapes for a persistent KV
    /// (`fixed == false`) or recurrent-state (`fixed == true`) binding.
    ///
    /// The KV shape is always **BNSH** `[batch, kv_heads, max_len, head_dim]`,
    /// growing on axis 2, for *both* the head-major and seq-major layouts. The
    /// `batch` axis-0 extent is threaded from the caller (stage 2b-impl-1, #750)
    /// rather than hard-coded to `1`; every current caller passes `1`, so the
    /// emitted shape is unchanged. Threading `batch` must **not** disturb the
    /// axis order: the CUDA GQA node reads `present_capacity` from BNSH axis 2
    /// regardless of `kv_layout`, so axis 0 stays batch and axis 2 stays seq.
    /// This is deliberate and is the KV binding contract: the CUDA GQA node validates
    /// `past_key`/`past_value` as `[batch, kv_heads, seq, head_dim]` and reads
    /// `present_capacity` from axis 2 **regardless** of the `kv_layout`
    /// attribute (which only re-specializes the kernel's stride arithmetic). A
    /// seq-major binding therefore keeps this BNSH metadata shape; its BSNH
    /// physical byte layout — and the capacity-independent fixed per-token stride
    /// that lets it grow without moving data — is expressed by the growth/commit
    /// geometry (`kv_growth_byte_layout`, `apply_vmm_growth`,
    /// `build_grown_buffers`), not by permuting this shape. See
    /// `docs/memory/MEMORY_ARCHITECTURE.md`, "KV layout and residency".
    pub(crate) fn persistent_state_shapes(
        name: &str,
        dtype: DataType,
        shape: &[Dim],
        batch: usize,
        max_len: usize,
        fixed: bool,
    ) -> anyhow::Result<(Vec<usize>, Vec<usize>)> {
        if !matches!(
            dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            bail!(
                "CUDA decoder state input '{name}' must be f32, f16 or bf16, got {dtype:?} {shape:?}"
            );
        }
        if !fixed {
            if shape.len() != 4 {
                bail!(
                    "CUDA KV input '{name}' must be rank-4 f32, f16 or bf16, got {dtype:?} {shape:?}"
                );
            }
            let mut physical_shape = Vec::with_capacity(4);
            for (axis, dim) in shape.iter().copied().enumerate() {
                let value = if axis == 0 {
                    batch
                } else if axis == 2 {
                    max_len
                } else if let Dim::Static(value) = dim {
                    value
                } else {
                    bail!("cannot infer CUDA KV dimension {axis} for '{name}' shape {shape:?}");
                };
                physical_shape.push(value);
            }
            let mut logical_shape = physical_shape.clone();
            logical_shape[2] = 0;
            return Ok((physical_shape, logical_shape));
        }

        let physical_shape = shape
            .iter()
            .copied()
            .enumerate()
            .map(|(axis, dim)| {
                if axis == 0 {
                    Ok(batch)
                } else if let Dim::Static(value) = dim {
                    Ok(value)
                } else {
                    bail!(
                        "cannot allocate fixed CUDA decoder state '{name}': dimension {axis} in shape {shape:?} is symbolic; export a static recurrent-state geometry"
                    )
                }
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        checked_shape_bytes(&physical_shape, dtype).with_context(|| {
            format!(
                "fixed CUDA decoder state allocation size overflow for '{name}' shape {physical_shape:?}"
            )
        })?;
        Ok((physical_shape.clone(), physical_shape))
    }

    /// Collect the symbolic dimension ids that the native decoder structurally
    /// pins to `1` at decode time. Batch (axis 0 of every input) and query-seq
    /// (the remaining `input_ids` / `position_ids` axes, which are bound to a
    /// single token) are the only symbols that [`persistent_output_shape`] may
    /// safely collapse to `1`. `batch_only` restricts collection to axis 0 for
    /// inputs whose non-batch axes grow with the sequence (attention_mask and
    /// the past-KV tensors, whose total_seq axis is *not* a decode unit).
    pub(crate) fn collect_unit_symbols(
        shape: &[Dim],
        batch_only: bool,
        out: &mut HashSet<SymbolId>,
    ) {
        for (axis, dim) in shape.iter().enumerate() {
            if batch_only && axis != 0 {
                continue;
            }
            if let Dim::Symbolic(symbol) = dim {
                out.insert(*symbol);
            }
        }
    }

    /// First structurally-unresolved symbolic axis of an auxiliary output: a
    /// `Dim::Symbolic` that is *not* one of the decode-unit (batch / query-seq)
    /// symbols. Such a dimension is data-dependent (e.g. an accumulator indexed
    /// by total_seq / past+1), so collapsing it to `1` in a persistent device
    /// binding would under-allocate. Returns `(axis, symbol)` of the offender.
    pub(crate) fn unresolved_symbolic_axis(
        shape: &[Dim],
        unit_symbols: &HashSet<SymbolId>,
    ) -> Option<(usize, SymbolId)> {
        shape.iter().enumerate().find_map(|(axis, dim)| match dim {
            Dim::Symbolic(symbol) if !unit_symbols.contains(symbol) => Some((axis, *symbol)),
            _ => None,
        })
    }

    pub(crate) fn persistent_output_shape(
        name: &str,
        dtype: DataType,
        shape: &[Dim],
        batch: usize,
    ) -> anyhow::Result<Vec<usize>> {
        if matches!(dtype, DataType::Undefined | DataType::String) {
            bail!(
                "cannot bind auxiliary CUDA graph output '{name}' persistently: dtype {dtype:?} does not have fixed-size device tensor storage, but CUDA graph capture requires every declared graph output to use stable device storage; export this output as a numeric tensor or remove the unused graph output"
            );
        }
        // The batch axis (0) collapses to the threaded `batch` extent; every
        // other symbolic axis is a decode-unit (query-seq) that stays `1`. At
        // batch 1 (the only value any current caller passes) this is byte-
        // identical to the historical "collapse every symbolic dim to 1".
        let shape = shape
            .iter()
            .enumerate()
            .map(|(axis, dim)| match dim {
                Dim::Static(value) => *value,
                Dim::Symbolic(_) if axis == 0 => batch,
                Dim::Symbolic(_) => 1,
            })
            .collect::<Vec<_>>();
        let elements = shape.iter().try_fold(1usize, |product, &dim| {
            product.checked_mul(dim).with_context(|| {
                format!(
                    "cannot bind auxiliary CUDA graph output '{name}' persistently: shape {shape:?} overflows the device allocation size; export a bounded output shape or remove the unused graph output"
                )
            })
        })?;
        dtype.checked_storage_bytes(elements).with_context(|| {
            format!(
                "cannot bind auxiliary CUDA graph output '{name}' persistently: dtype {dtype:?} shape {shape:?} has no representable device allocation size; export a fixed-size numeric tensor or remove the unused graph output"
            )
        })?;
        Ok(shape)
    }

    pub(crate) fn validate_csa_binding_specs(
        session: &InferenceSession,
        records: &[CsaRecordBindingSpec],
        carries: &[CsaCarryBindingSpec],
    ) -> anyhow::Result<()> {
        let invalid =
            |message| anyhow::Error::new(CompressedStateLoadRefusal::InvalidRecordLayout(message));
        for spec in records {
            if spec.batch_axis != 0 || spec.sequence_axis != 1 {
                return Err(invalid(format!(
                    "CUDA compressed-attention record group '{}' role {:?} requires the operator \
                     ABI [batch, records, width] with batch_axis 0 and sequence_axis 1, got \
                     batch_axis {} and sequence_axis {}",
                    spec.group, spec.role, spec.batch_axis, spec.sequence_axis
                )));
            }
            let input = session
                .inputs()
                .iter()
                .find(|meta| meta.name == spec.past)
                .ok_or_else(|| {
                    invalid(format!(
                        "CUDA compressed-attention record group '{}' is missing input '{}'",
                        spec.group, spec.past
                    ))
                })?;
            let output = session
                .outputs()
                .iter()
                .find(|meta| meta.name == spec.present)
                .ok_or_else(|| {
                    invalid(format!(
                        "CUDA compressed-attention record group '{}' is missing output '{}'",
                        spec.group, spec.present
                    ))
                })?;
            if input.dtype != spec.dtype || output.dtype != spec.dtype {
                return Err(invalid(format!(
                    "CUDA compressed-attention record group '{}' role {:?} requires dtype {:?}, \
                     got input {:?} and output {:?}",
                    spec.group, spec.role, spec.dtype, input.dtype, output.dtype
                )));
            }
            let (input_width, output_width) =
                match (input.shape.as_slice(), output.shape.as_slice()) {
                    ([_, _, Dim::Static(input_width)], [_, _, Dim::Static(output_width)])
                        if *input_width > 0 && *output_width > 0 =>
                    {
                        (*input_width, *output_width)
                    }
                    _ => {
                        return Err(invalid(format!(
                            "CUDA compressed-attention record group '{}' role {:?} requires rank-3 \
                         [batch, records, static width] input/output tensors, got {:?} and {:?}",
                            spec.group, spec.role, input.shape, output.shape
                        )));
                    }
                };
            if input_width != output_width {
                return Err(invalid(format!(
                    "CUDA compressed-attention record group '{}' role {:?} changes record width \
                     from {input_width} to {output_width}",
                    spec.group, spec.role
                )));
            }
            let width_bytes = spec
                .dtype
                .checked_storage_bytes(input_width)
                .ok_or_else(|| {
                    invalid(format!(
                        "CUDA compressed-attention record group '{}' role {:?} has no \
                         representable byte width for {:?}[{input_width}]",
                        spec.group, spec.role, spec.dtype
                    ))
                })?;
            if width_bytes != spec.record_width_bytes {
                return Err(invalid(format!(
                    "CUDA compressed-attention record group '{}' role {:?} resolved \
                     {width_bytes} bytes per record, metadata admission resolved {}",
                    spec.group, spec.role, spec.record_width_bytes
                )));
            }
        }
        for spec in carries {
            if spec.batch_axis != 0 {
                return Err(invalid(format!(
                    "CUDA compressed-attention carry group '{}' role {:?} requires a \
                     request-batch axis at position 0, got {}",
                    spec.group, spec.role, spec.batch_axis
                )));
            }
            let input = session
                .inputs()
                .iter()
                .find(|meta| meta.name == spec.past)
                .ok_or_else(|| {
                    invalid(format!(
                        "CUDA compressed-attention carry group '{}' is missing input '{}'",
                        spec.group, spec.past
                    ))
                })?;
            let output = session
                .outputs()
                .iter()
                .find(|meta| meta.name == spec.present)
                .ok_or_else(|| {
                    invalid(format!(
                        "CUDA compressed-attention carry group '{}' is missing output '{}'",
                        spec.group, spec.present
                    ))
                })?;
            if input.dtype != spec.dtype || output.dtype != spec.dtype {
                return Err(invalid(format!(
                    "CUDA compressed-attention carry group '{}' role {:?} requires dtype {:?}, \
                     got input {:?} and output {:?}",
                    spec.group, spec.role, spec.dtype, input.dtype, output.dtype
                )));
            }
            if input.shape.len() != output.shape.len() || input.shape.is_empty() {
                return Err(invalid(format!(
                    "CUDA compressed-attention carry group '{}' role {:?} requires matching \
                     non-scalar input/output ranks, got {:?} and {:?}",
                    spec.group, spec.role, input.shape, output.shape
                )));
            }
            for (axis, (past, present)) in input
                .shape
                .iter()
                .copied()
                .zip(output.shape.iter().copied())
                .enumerate()
            {
                let valid = if axis == 0 {
                    matches!((past, present), (Dim::Symbolic(_), Dim::Symbolic(_)))
                        || matches!((past, present), (Dim::Static(a), Dim::Static(b)) if a == b)
                } else {
                    matches!((past, present), (Dim::Static(a), Dim::Static(b)) if a == b)
                };
                if !valid {
                    return Err(invalid(format!(
                        "CUDA compressed-attention carry group '{}' role {:?} axis {axis} must \
                         preserve one fixed extent outside request-batch axis 0, got {past:?} \
                         and {present:?}",
                        spec.group, spec.role
                    )));
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        session: &mut InferenceSession,
        io: DecodeCudaIo<'_>,
        present_to_past: &HashMap<String, String>,
        fixed_state_inputs: &HashSet<String>,
        csa_record_specs: &[CsaRecordBindingSpec],
        csa_carry_specs: &[CsaCarryBindingSpec],
        capacity: CudaKvCapacity,
        mut graph_capture: GraphCaptureDecision,
        position_rank: usize,
        kv_layout: KvCommitLayout,
        requested_batch: Option<usize>,
    ) -> anyhow::Result<Self> {
        Self::validate_csa_binding_specs(session, csa_record_specs, csa_carry_specs)?;
        let kv_commits_on_demand = session.commits_on_demand();
        // Stage 2b-impl-4 (#750): the persistent decode bindings are shaped for
        // `batch` sequences and batch-N is now turned ON. The batch extent comes
        // from `requested_batch` (how `--max-batch` reaches here) or, failing
        // that, `ONNX_GENAI_NATIVE_DECODE_BATCH`, defaulting to `1`. It is pinned
        // for the whole session so CUDA-graph capture binds a stable batch shape
        // (capture requires stable shapes). At the default `batch == 1`
        // every emitted shape, IO binding, mask/token/position write, KV commit
        // geometry and device-argmax read-back is byte-identical to the previous
        // hard-coded `1`, so decode stays the #750 byte-identity reference.
        let batch = resolve_native_decode_batch(requested_batch)?;
        // Seq-major KV addressing is capacity-independent at batch index 0 (the
        // only index native decode uses): token `t` always lands at
        // `t * kv_heads * head_dim`, and the baked `cache_capacity` scalar only
        // scales the batch term (= 0 here). So a seq-major VMM binding can report
        // a *fixed* full-context physical stride while committing token stripes
        // on demand — growth then changes neither device pointer nor physical
        // shape nor addressing, and the captured decode graph survives it. Head-
        // major uses `cache_capacity` as the per-head stride, so its addressing
        // shifts on growth and it must keep the growing-bucket (re-capture) model.
        // The legacy realloc path (no VMM) also keeps the growing-bucket model.
        let seq_major_fixed = kv_commits_on_demand && kv_layout.is_seq_major();
        let initial_bucket_len = nxrt_kv::kv_capacity_bucket(0, capacity.max_len);
        // The VMM path reserves the full context's virtual address range up
        // front, so it needs a concrete `max_len`. A metadata-less model leaves
        // `capacity.max_len` at the `usize::MAX` sentinel, which cannot be
        // reserved (issue #1266); resolve it — only for the VMM reservation —
        // to the largest token count the device could ever hold. On the non-VMM
        // path (or a model that declares its max length) this is just
        // `capacity.max_len`, so behaviour there is unchanged.
        let vmm_reserved_max_len = if kv_commits_on_demand && capacity.max_len == usize::MAX {
            Self::vmm_unbounded_reservation_len(&capacity)?
        } else {
            capacity.max_len
        };
        // The capacity reported to the bindings (physical axis-2 / mask island).
        // Seq-major fixed stride pins this at the hard maximum from the start;
        // everything else starts at the initial bucket and grows it.
        let reported_len = if seq_major_fixed {
            vmm_reserved_max_len
        } else {
            initial_bucket_len
        };
        let max_len = reported_len;
        let mask = if let Some(attention_mask) = io.attention_mask {
            // The mask binding is `[batch, len]`, so its committed / reserved byte
            // extents span `batch` rows (stage 2b-impl-2, #750). Every current
            // caller constructs at `batch == 1`, so the emitted byte counts are
            // byte-identical to the previous single-row `len × i64` computation.
            let mask_bytes = batch
                .checked_mul(max_len)
                .and_then(|elements| elements.checked_mul(std::mem::size_of::<i64>()))
                .context("initial CUDA mask size overflow")?;
            let binding = if kv_commits_on_demand {
                // The VMM committed-range binding reserves the full logical mask
                // island (`batch × vmm_reserved_max_len`) up front and commits only
                // the initial bucket. `vmm_reserved_max_len` is the sentinel
                // resolved to a concrete device-memory bound for a metadata-less
                // model (issue #1266), so this reservation multiply is always
                // bounded on the VMM path. The non-VMM binding below never reserves
                // the full extent, so it must not compute this value at all
                // (computing it unconditionally overflowed and aborted construction
                // for any metadata-less model even though the non-VMM path never
                // uses it).
                let full_mask_bytes = batch
                    .checked_mul(vmm_reserved_max_len)
                    .and_then(|elements| elements.checked_mul(std::mem::size_of::<i64>()))
                    .context("full CUDA mask reservation size overflow")?;
                // Seq-major fixed stride commits the whole (tiny) mask at
                // construction so the mask island is shape-static at the hard max
                // and never grows; every other path commits only the initial mask
                // bucket and grows it in place.
                let mask_committed_bytes = if seq_major_fixed {
                    full_mask_bytes
                } else {
                    mask_bytes
                };
                let committed = std::iter::once(0..mask_committed_bytes).collect::<Vec<_>>();
                let binding = session.allocate_device_binding_committed(
                    attention_mask,
                    None::<String>,
                    DataType::Int64,
                    vec![batch, max_len],
                    vec![batch, max_len],
                    full_mask_bytes,
                    committed,
                )?;
                native_cuda_memset_zero(binding.device_ptr() as usize, mask_committed_bytes)?;
                binding
            } else {
                // The non-VMM binding allocates exactly `[batch, max_len]` and never
                // reserves the full logical extent, so it never touches
                // `capacity.max_len` (which is `usize::MAX` for a metadata-less
                // model). Its committed region is the whole `mask_bytes` allocation.
                let binding = session.allocate_device_binding(
                    attention_mask,
                    None::<String>,
                    DataType::Int64,
                    vec![batch, max_len],
                    vec![batch, max_len],
                )?;
                native_cuda_memset_zero(binding.device_ptr() as usize, mask_bytes)?;
                binding
            };
            Some(binding)
        } else {
            None
        };

        let mut pairs = present_to_past
            .iter()
            .map(|(present, past)| (present.clone(), past.clone()))
            .collect::<Vec<_>>();
        pairs.sort_unstable_by(|left, right| left.1.cmp(&right.1));
        pairs.sort_by_key(|(_, past)| fixed_state_inputs.contains(past));
        let csa_record_inputs = csa_record_specs
            .iter()
            .map(|spec| spec.past.as_str())
            .collect::<HashSet<_>>();
        let mut bindings = Vec::with_capacity(4 + pairs.len());
        let mask_binding = mask.map(|binding| {
            let index = bindings.len();
            bindings.push(binding);
            index
        });
        let kv_start = bindings.len();
        for (present, past) in pairs.iter().filter(|(_, past)| {
            !fixed_state_inputs.contains(past) && !csa_record_inputs.contains(past.as_str())
        }) {
            let meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == *past)
                .with_context(|| format!("missing CUDA KV input metadata for '{past}'"))?;
            let (physical_shape, logical_shape) = Self::persistent_state_shapes(
                past,
                meta.dtype,
                &meta.shape,
                batch,
                max_len,
                false,
            )?;
            let binding = if kv_commits_on_demand {
                let allocation_bytes = Self::full_vmm_kv_allocation_bytes(
                    &physical_shape,
                    meta.dtype,
                    vmm_reserved_max_len,
                )
                .with_context(|| {
                    format!("sizing full VMM-backed CUDA KV reservation for '{past}'")
                })?;
                let initial_range = if seq_major_fixed {
                    // Physical shape is pinned at the hard max, but only the
                    // initial dense token prefix is mapped; growth commits more
                    // stripes without ever changing the reported shape.
                    let mut initial_shape = physical_shape.clone();
                    initial_shape[2] = initial_bucket_len;
                    Self::initial_vmm_kv_committed_range(&initial_shape, meta.dtype).with_context(
                        || format!("sizing initial VMM-backed CUDA KV bucket for '{past}'"),
                    )?
                } else {
                    Self::initial_vmm_kv_committed_range(&physical_shape, meta.dtype).with_context(
                        || format!("sizing initial VMM-backed CUDA KV bucket for '{past}'"),
                    )?
                };
                session.allocate_device_binding_committed(
                    past.clone(),
                    Some(present.clone()),
                    meta.dtype,
                    physical_shape,
                    logical_shape,
                    allocation_bytes,
                    vec![initial_range],
                )?
            } else {
                session.allocate_device_binding(
                    past.clone(),
                    Some(present.clone()),
                    meta.dtype,
                    physical_shape,
                    logical_shape,
                )?
            };
            bindings.push(binding);
        }
        let kv_end = bindings.len();
        if kv_commits_on_demand {
            for binding in &mut bindings[kv_start..kv_end] {
                // Zero only the committed region. For seq-major fixed stride the
                // physical shape is the hard max but only `initial_bucket_len`
                // tokens are mapped, so zeroing the full shape would touch
                // uncommitted pages and fault.
                let mut committed_shape = binding.physical_shape().to_vec();
                if seq_major_fixed {
                    committed_shape[2] = initial_bucket_len;
                }
                let bytes =
                    checked_shape_bytes(&committed_shape, binding.dtype).with_context(|| {
                        format!(
                            "initial VMM-backed CUDA KV '{}' bucket size overflows for shape {:?}",
                            binding.input_name(),
                            committed_shape
                        )
                    })?;
                native_cuda_memset_zero(binding.device_ptr() as usize, bytes)?;
            }
        }
        let csa_record_start = bindings.len();
        let mut csa_record_layouts = Vec::with_capacity(csa_record_specs.len());
        let mut csa_initialization_fills = 0_u64;
        let mut csa_initialization_bytes = 0_u64;
        for spec in csa_record_specs {
            let meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == spec.past)
                .with_context(|| {
                    format!("missing CUDA CSA record input metadata for '{}'", spec.past)
                })?;
            if meta.shape.len() != 3 {
                bail!(
                    "CUDA CSA {:?} input '{}' must be rank 3 [batch, records, width], got {:?}",
                    spec.role,
                    spec.past,
                    meta.shape
                );
            }
            let row_width = match meta.shape[2] {
                Dim::Static(width) if width > 0 => width,
                _ => bail!(
                    "CUDA CSA {:?} input '{}' requires a static non-zero record width, got {:?}",
                    spec.role,
                    spec.past,
                    meta.shape
                ),
            };
            let ratio = spec.ratio.tokens_per_record();
            let capacity_records = vmm_reserved_max_len.div_ceil(ratio);
            let physical_shape = vec![batch, capacity_records, row_width];
            let logical_shape = vec![batch, 0, row_width];
            let binding_index = bindings.len();
            let binding = session.allocate_device_binding_fixed_strides(
                spec.past.clone(),
                spec.present.clone(),
                meta.dtype,
                physical_shape.clone(),
                logical_shape,
            )?;
            let bytes = checked_shape_bytes(&physical_shape, meta.dtype).with_context(|| {
                format!(
                    "CUDA CSA {:?} allocation size overflow for '{}' shape {physical_shape:?}",
                    spec.role, spec.past
                )
            })?;
            native_cuda_memset_zero(binding.device_ptr() as usize, bytes)?;
            csa_initialization_fills = csa_initialization_fills
                .checked_add(1)
                .context("CUDA compressed-state initialization count overflow")?;
            csa_initialization_bytes = csa_initialization_bytes
                .checked_add(
                    u64::try_from(bytes)
                        .context("CUDA compressed-state initialization byte count exceeds u64")?,
                )
                .context("CUDA compressed-state initialization byte census overflow")?;
            let element_bytes = meta.dtype.checked_storage_bytes(1).with_context(|| {
                format!(
                    "CUDA CSA {:?} input '{}' has unsupported dtype {:?}",
                    spec.role, spec.past, meta.dtype
                )
            })?;
            let layout = CsaRecordLayout {
                binding_index,
                role: spec.role,
                ratio,
                batch,
                capacity_records,
                row_width,
                element_bytes,
            };
            if batch > 1 && capacity_records > 1 {
                let first_last = layout.record_offset_bytes(0, capacity_records - 1)?;
                let second_first = layout.record_offset_bytes(1, 0)?;
                let record_bytes = row_width
                    .checked_mul(element_bytes)
                    .context("CSA record byte width overflow")?;
                if first_last
                    .checked_add(record_bytes)
                    .context("CSA record row end overflow")?
                    > second_first
                {
                    bail!(
                        "CUDA CSA {:?} layout aliases batch rows for '{}'",
                        spec.role,
                        spec.past
                    );
                }
            }
            bindings.push(binding);
            csa_record_layouts.push(layout);
        }
        let csa_record_end = bindings.len();
        let csa_carry_inputs = csa_carry_specs
            .iter()
            .map(|spec| spec.past.as_str())
            .collect::<HashSet<_>>();
        for (present, past) in pairs
            .iter()
            .filter(|(_, past)| fixed_state_inputs.contains(past))
        {
            let meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == *past)
                .with_context(|| format!("missing fixed CUDA state input metadata for '{past}'"))?;
            let (physical_shape, logical_shape) =
                Self::persistent_state_shapes(past, meta.dtype, &meta.shape, batch, max_len, true)?;
            let binding = session.allocate_device_binding(
                past.clone(),
                Some(present.clone()),
                meta.dtype,
                physical_shape.clone(),
                logical_shape,
            )?;
            let bytes = checked_shape_bytes(&physical_shape, meta.dtype).with_context(|| {
                    format!(
                        "fixed CUDA decoder state allocation size overflow for '{past}' shape {physical_shape:?}"
                    )
                })?;
            native_cuda_memset_zero(binding.device_ptr() as usize, bytes)?;
            if csa_carry_inputs.contains(past.as_str()) {
                csa_initialization_fills = csa_initialization_fills
                    .checked_add(1)
                    .context("CUDA compressed-state initialization count overflow")?;
                csa_initialization_bytes =
                    csa_initialization_bytes
                        .checked_add(u64::try_from(bytes).context(
                            "CUDA compressed-state initialization byte count exceeds u64",
                        )?)
                        .context("CUDA compressed-state initialization byte census overflow")?;
            }
            bindings.push(binding);
        }
        let fixed_state_end = bindings.len();
        let expected_csa_bindings = csa_record_specs
            .len()
            .checked_add(csa_carry_specs.len())
            .context("CUDA compressed-state binding count overflow")?;
        if usize::try_from(csa_initialization_fills).ok() != Some(expected_csa_bindings) {
            bail!(
                "CUDA compressed-state setup initialized {csa_initialization_fills} of \
                 {expected_csa_bindings} governed record/carry bindings"
            );
        }

        let logits_meta = session
            .outputs()
            .iter()
            .find(|meta| meta.name == io.logits)
            .with_context(|| format!("missing CUDA logits output metadata for '{}'", io.logits))?;
        if !matches!(
            logits_meta.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) || logits_meta.shape.is_empty()
        {
            bail!(
                "CUDA logits output '{}' must be non-scalar f32, f16 or bf16, got {:?} {:?}",
                io.logits,
                logits_meta.dtype,
                logits_meta.shape
            );
        }
        let logits_dtype = logits_meta.dtype;
        let logits_shape =
            Self::persistent_output_shape(io.logits, logits_dtype, &logits_meta.shape, batch)?;
        let logits_device_binding = session.allocate_device_output_binding(
            io.logits,
            logits_dtype,
            logits_shape.clone(),
            logits_shape.clone(),
        )?;

        let present_outputs = present_to_past.keys().cloned().collect::<HashSet<_>>();
        let auxiliary_meta = session
            .outputs()
            .iter()
            .filter(|meta| meta.name != io.logits && !present_outputs.contains(&meta.name))
            .cloned()
            .collect::<Vec<_>>();

        // Structural safe-collapse analysis for auxiliary outputs. The native
        // decoder pins batch and query-seq to `1` at decode, so a symbolic aux
        // dimension is only safe to collapse to `1` when it is one of those
        // structurally-unit axes. Gather every symbol the decoder binds to `1`:
        // input_ids / position_ids (bound to `[1, 1]`) on all axes, plus the
        // batch axis (axis 0) of attention_mask and each past-KV input. Any
        // other symbolic aux dim (e.g. one indexed by total_seq / past+1) is
        // data-dependent and must not be collapsed. See RULES.md §2 — this is a
        // purely structural signal, never a model-name gate.
        let mut unit_symbols: HashSet<SymbolId> = HashSet::new();
        let sequence_input_name = io
            .inputs_embeds
            .as_ref()
            .map(|embeds| embeds.name)
            .unwrap_or(io.input_ids);
        if let Some(meta) = session
            .inputs()
            .iter()
            .find(|meta| meta.name == sequence_input_name)
        {
            Self::collect_unit_symbols(&meta.shape, false, &mut unit_symbols);
        }
        if let Some(position_ids) = io.position_ids
            && let Some(meta) = session
                .inputs()
                .iter()
                .find(|meta| meta.name == position_ids)
        {
            Self::collect_unit_symbols(&meta.shape, false, &mut unit_symbols);
        }
        // Captured decode binds `logits_indices` to a single row (see its
        // persistent binding below), so its row symbol is a decode unit too.
        // `persistent_output_shape` sizes a symbolic axis 0 by `batch`, so this
        // holds only for single-sequence decode.
        if batch == 1
            && let Some(logits_indices) = io.logits_indices
            && let Some(meta) = session
                .inputs()
                .iter()
                .find(|meta| meta.name == logits_indices)
        {
            Self::collect_unit_symbols(&meta.shape, false, &mut unit_symbols);
        }
        if let Some(attention_mask) = io.attention_mask
            && let Some(meta) = session
                .inputs()
                .iter()
                .find(|meta| meta.name == attention_mask)
        {
            Self::collect_unit_symbols(&meta.shape, true, &mut unit_symbols);
        }
        for past in present_to_past.values() {
            if let Some(meta) = session.inputs().iter().find(|meta| &meta.name == past) {
                Self::collect_unit_symbols(&meta.shape, true, &mut unit_symbols);
            }
        }

        let auxiliary_start = bindings.len();
        let mut declined_auxiliary: Vec<String> = Vec::new();
        let mut csa_selected_indices_layouts = Vec::new();
        for meta in auxiliary_meta {
            let csa_selected_layout = CsaRecordLayout::csa_selected_indices_persistent_shape(
                session.graph(),
                &meta.name,
                batch,
            );
            if csa_selected_layout.is_none()
                && let Some((axis, symbol)) =
                    Self::unresolved_symbolic_axis(&meta.shape, &unit_symbols)
            {
                // The output's extent on this axis is data-dependent and not
                // structurally identifiable as batch or query-seq. Collapsing
                // it to `1` (as a persistent device binding requires) would
                // under-allocate, so we deliberately do NOT bind it. The eager
                // executor JIT-sizes and materializes this output every step,
                // so decode still works; only CUDA graph capture is forfeited
                // (capture demands a stable device address for every output).
                let symbol_label = session
                    .graph()
                    .symbol_constraints
                    .get(&symbol)
                    .and_then(|constraints| constraints.name.clone())
                    .unwrap_or_else(|| format!("symbol#{}", symbol.0));
                declined_auxiliary.push(format!(
                    "'{}' (axis {axis} is symbolic dim '{symbol_label}', not structurally batch or query-seq)",
                    meta.name
                ));
                continue;
            }
            // Batch-symbol pinning (stage 2b-impl-4, #750): auxiliary outputs
            // whose axis 0 is the batch symbol are bound at the pinned `batch`
            // extent, exactly like the logits binding, so CUDA-graph capture
            // admits a batch-N grid for every declared output rather than sizing
            // one output to `1` and mis-shaping the replay. `persistent_output_shape`
            // maps a symbolic axis 0 → `batch` and every other symbolic (decode-
            // unit) axis → `1`; the `unresolved_symbolic_axis` gate above has
            // already declined any output with a non-unit symbolic axis. At
            // `batch == 1` this is byte-identical to the historical collapse.
            match csa_selected_layout {
                Some(mut layout) => {
                    layout.binding_index = bindings.len();
                    let physical_shape = layout.physical_shape();
                    let logical_shape = layout.logical_shape(0);
                    bindings.push(
                        session
                            .allocate_device_binding_fixed_strides(
                                "",
                                &meta.name,
                                meta.dtype,
                                physical_shape,
                                logical_shape,
                            )
                            .with_context(|| {
                                format!(
                                    "failed to allocate fixed-stride CUDA device binding for \
                                     compressed-state auxiliary output '{}'",
                                    meta.name
                                )
                            })?,
                    );
                    csa_selected_indices_layouts.push(layout);
                }
                None => {
                    let shape =
                        Self::persistent_output_shape(&meta.name, meta.dtype, &meta.shape, batch)?;
                    bindings.push(
                        session
                            .allocate_device_output_binding(
                                &meta.name,
                                meta.dtype,
                                shape.clone(),
                                shape,
                            )
                            .with_context(|| {
                                format!(
                                    "failed to allocate persistent CUDA device binding for auxiliary graph output '{}'; CUDA graph capture requires every declared output to keep a stable device address",
                                    meta.name
                                )
                            })?,
                    );
                }
            }
        }
        let auxiliary_end = bindings.len();
        let base_binding_count = bindings.len();

        // If any auxiliary output could not be persistently bound, CUDA graph
        // capture is impossible (an unbound output would materialize on the
        // host mid-capture). Decline capture up front, with a clear structural
        // reason, and fall back to the eager device path — which still decodes
        // correctly by dynamically allocating the unbindable output each step.
        if !declined_auxiliary.is_empty() {
            if graph_capture.is_enabled() {
                graph_capture.decline_if_enabled(
                    "auxiliary_outputs_have_fixed_persistent_shapes",
                    format_args!(
                        "auxiliary output(s) {} carry unresolved symbolic dimensions",
                        declined_auxiliary.join(", ")
                    ),
                );
            } else {
                tracing::debug!(
                    "native CUDA decode leaving auxiliary output(s) {} unbound (unresolved symbolic dimensions); eager path allocates them dynamically",
                    declined_auxiliary.join(", ")
                );
            }
        }

        let input_ids_binding = bindings.len();
        if let Some(embeds) = &io.inputs_embeds {
            // Fused VLM decoder (Inc3a): the sequence input is a float
            // `[1, 1, hidden]` embedding, not an `Int64 [1, 1]` token id. This
            // persistent binding keeps the sequence-binding index valid; the
            // eager inputs_embeds decode path binds the per-step embedding as an
            // owned input rather than through this slot, so it is never the
            // captured token-write target.
            bindings.push(session.allocate_device_binding(
                embeds.name,
                None::<String>,
                embeds.dtype,
                vec![batch, 1, embeds.hidden],
                vec![batch, 1, embeds.hidden],
            )?);
        } else {
            bindings.push(session.allocate_device_binding(
                io.input_ids,
                None::<String>,
                DataType::Int64,
                vec![batch, 1],
                vec![batch, 1],
            )?);
        }
        let position_ids_binding = if let Some(position_ids) = io.position_ids {
            let index = bindings.len();
            // A rank-N mrope decoder declares `position_ids [N, B, S]`; the single
            // decode step collapses sequence to 1 → `[N, batch, 1]`. Rank 1 is
            // the conventional `[batch, 1]`. At `batch == 1` this is byte-
            // identical to the historical `[1, 1]` / `[N, 1, 1]`.
            let shape = if position_rank == 1 {
                vec![batch, 1]
            } else {
                vec![position_rank, batch, 1]
            };
            bindings.push(session.allocate_device_binding(
                position_ids,
                None::<String>,
                DataType::Int64,
                shape.clone(),
                shape,
            )?);
            Some(index)
        } else {
            None
        };
        let logits_indices_binding = if let Some(name) = io.logits_indices {
            let index = bindings.len();
            let mut binding = session.allocate_device_binding(
                name,
                None::<String>,
                DataType::Int64,
                vec![1],
                vec![1],
            )?;
            binding.write_bytes(0, &0i64.to_le_bytes())?;
            bindings.push(binding);
            Some(index)
        } else {
            None
        };
        // Inc3c capture: record the per-step supplied ports that get a persistent
        // device binding — the `inputs_embeds` sequence binding (already allocated
        // above as `input_ids_binding`) plus each routed port (allocated here).
        // The Inc3c capture path writes these each step then replays the captured
        // graph; the default eager path leaves them untouched.
        let mut captured_step_inputs = Vec::with_capacity(io.routed.len() + 1);
        if let Some(embeds) = &io.inputs_embeds {
            captured_step_inputs.push(CapturedStepInputBinding {
                name: embeds.name.to_string(),
                binding_index: input_ids_binding,
                byte_len: embeds.dtype.storage_bytes(embeds.hidden),
            });
        }
        for routed in &io.routed {
            let index = bindings.len();
            let elems: usize = routed.shape.iter().product();
            bindings.push(session.allocate_device_binding(
                routed.name,
                None::<String>,
                routed.dtype,
                routed.shape.clone(),
                routed.shape.clone(),
            )?);
            captured_step_inputs.push(CapturedStepInputBinding {
                name: routed.name.to_string(),
                binding_index: index,
                byte_len: routed.dtype.storage_bytes(elems),
            });
        }
        let logits_binding = bindings.len();
        bindings.push(logits_device_binding);

        #[cfg(feature = "native-cuda")]
        let argmax_words = {
            let vocab = *logits_shape
                .last()
                .context("CUDA logits shape has no vocabulary dimension")?;
            // The device-argmax result buffer holds a `2 × batch` header (a token
            // id + capture-error pair per sequence) plus per-sequence scratch
            // (stage 2b-impl-3, #750). At `batch == 1` this is byte-identical to
            // the previous `2 + scratch_words(vocab)` allocation.
            2 * batch + nxrt_ep_api::offload::device_argmax_scratch_words(vocab, batch)
        };
        #[cfg(not(feature = "native-cuda"))]
        let argmax_words = 2 * batch;
        let greedy_result = session.allocate_device_output_binding(
            "__native_greedy_argmax",
            DataType::Uint32,
            vec![argmax_words],
            vec![2 * batch],
        )?;

        // CSA record sessions use segmented capture: nodes whose geometry
        // depends on a growing logical prefix remain eager seams while stable
        // device islands capture. Preserve the historical whole-run decline for
        // every other decoder until it has an equivalent state contract.
        if graph_capture.is_enabled() && csa_record_specs.is_empty() {
            let dynamic_logical = bindings
                .iter()
                .filter(|binding| binding.has_dynamic_logical_input_shape())
                .map(|binding| binding.input_name())
                .collect::<Vec<_>>();
            if !dynamic_logical.is_empty() {
                graph_capture.decline_if_enabled(
                    "persistent_inputs_have_fixed_logical_shapes",
                    format_args!(
                        "input binding(s) {} expose a growing logical prefix instead of fixed capacity",
                        dynamic_logical.join(", ")
                    ),
                );
            }
        }
        // The attention-mask binding (bindings[0]) is allocated with the
        // consumer-scoped capacity policy: it exposes its logical valid length
        // whenever any consumer is not a padded-capacity-safe kernel (Shape /
        // ReduceSum). Such a mask cannot be frozen to physical `max_len` during
        // single-token decode — doing so leaks the padded width into that
        // consumer (e.g. GLM-5.2's indexer `Add`, which broadcasts the mask
        // against a logical-width score). At construction the mask's logical and
        // physical shapes are still equal (`max_len`), so it is not yet caught by
        // the `has_dynamic_logical_input_shape` scan above; recognise it here from
        // the static policy so decode drives it at the growing logical length and,
        // like any growing logical input, forfeits CUDA-graph capture.
        let mask_exposes_logical =
            mask_binding.is_some_and(|index| bindings[index].exposes_logical_input_shape());
        let mask_decode_freeze_safe =
            mask_binding.is_none_or(|index| bindings[index].mask_decode_freeze_safe());
        if graph_capture.is_enabled()
            && csa_record_specs.is_empty()
            && mask_exposes_logical
            && !mask_decode_freeze_safe
            && let Some(mask_index) = mask_binding
        {
            graph_capture.decline_if_enabled(
                "attention_mask_consumers_are_capacity_aware",
                format_args!(
                    "attention-mask binding '{}' exposes its logical valid length to a non-capacity-aware consumer",
                    bindings[mask_index].input_name()
                ),
            );
        }
        let graph_enabled = graph_capture.is_enabled();
        let graph_decline_reason = graph_capture.into_decline_reason();
        if let Some(reason) = &graph_decline_reason {
            tracing::warn!(
                "native CUDA decode graph capture disabled: {reason}; decode continues eagerly"
            );
        }

        // Inc3c: enable the captured per-step-input path when (a) graph capture
        // is structurally available (`graph_enabled`), (b) the decoder actually
        // has per-step supplied ports (embeds/routed), and (c) the opt-out env
        // `ONNX_GENAI_NATIVE_DECODER_CAPTURE_STEP_INPUTS` is not falsy. This is
        // now **default-on**: a capture-eligible multi-component decoder reuses
        // the `run_one_token` graph instead of the eager owned uploads. The
        // structural gates (a)/(b) still auto-decline ineligible decoders (a
        // growing-logical binding or a mask exposed to a non-capacity-aware
        // consumer clears `graph_enabled`), so default-on never captures a wrong
        // decoder; the eager owned path stays as the byte-identical fallback.
        let capture_step_inputs =
            graph_enabled && !captured_step_inputs.is_empty() && capture_step_inputs_enabled();

        // Pin the fixed-capacity KV sequence-axis symbols CONSTANT so CUDA-graph
        // capture ADMITS the GroupQueryAttention (and capacity-Attention) nodes
        // instead of vetoing each per-layer node as a growing-seq eager seam. The
        // runtime has just bound fixed-capacity, device-resident KV at physical
        // `[.., max_len, ..]` with the valid attended length read on-device, so
        // the attention kernels' launch grids are capacity-sized (constant within
        // a capture) and a captured replay is shape-static. Gated on
        // `graph_enabled`: a growing/paged KV decoder clears it and never pins,
        // preserving the classifier's growing-seq veto for those paths. KV growth
        // / capacity-bucket rebucket invalidates and re-captures the graph, so a
        // pinned symbol is never replayed against a stale grid.
        if graph_enabled {
            let pinned = session.pin_fixed_capacity_kv_capture_symbols();
            if pinned > 0 {
                tracing::debug!(
                    max_len,
                    pinned,
                    "native CUDA decode: pinned fixed-capacity KV seq symbol(s) for graph capture"
                );
            }
        }

        // Arm the device-resident token-feedback loop (opt-in) when the topology
        // is device-loopable: graph capture engaged, a single sequence, a rank-1
        // i64 `position_ids` binding, and an i64 attention mask frozen to
        // physical `max_len` (not logical-exposed). The scratch binding holds `k`
        // u32 token-log slots plus one u32 capture-error accumulator word; the
        // device token-writer folds each step's token straight into the
        // persistent `input_ids`/`position_ids`/mask bindings device-to-device.
        let device_token_loop_k_req = device_token_loop_k_from_env();
        let input_ids_is_i64 = bindings[input_ids_binding].dtype == DataType::Int64;
        let position_is_i64 =
            position_ids_binding.is_some_and(|index| bindings[index].dtype == DataType::Int64);
        let mask_is_i64 =
            mask_binding.is_some_and(|index| bindings[index].dtype == DataType::Int64);
        // When the model has a persistent position_ids binding it must be a
        // rank-1 i64 binding the writer can advance; when there is none, position
        // is derived from the mask alone (still byte-identical) and the writer
        // only folds the token id and mask bit.
        let position_topology_ok = match position_ids_binding {
            Some(_) => position_rank == 1 && position_is_i64,
            None => true,
        };
        let device_token_loop_write_position = position_ids_binding.is_some();
        let device_token_loop_ready = device_token_loop_k_req > 0
            && graph_enabled
            && !mask_exposes_logical
            && batch == 1
            && input_ids_is_i64
            && mask_is_i64
            && position_topology_ok;
        let device_token_loop_k = if device_token_loop_ready {
            device_token_loop_k_req
        } else {
            0
        };
        let device_token_loop_scratch = if device_token_loop_ready {
            let words = device_token_loop_k + 1;
            Some(session.allocate_device_output_binding(
                "__native_device_token_loop",
                DataType::Uint32,
                vec![words],
                vec![words],
            )?)
        } else {
            None
        };
        if device_token_loop_k_req > 0 {
            tracing::info!(
                requested_k = device_token_loop_k_req,
                armed = device_token_loop_ready,
                effective_k = device_token_loop_k,
                write_position = device_token_loop_write_position,
                "native CUDA device token loop configuration"
            );
        }
        let state_instance = CUDA_STATE_INSTANCE_IDS
            .try_update(
                AtomicOrdering::Relaxed,
                AtomicOrdering::Relaxed,
                |current| current.checked_add(1),
            )
            .map_err(|_| anyhow::anyhow!("native CUDA decoder instance identity exhausted"))?;

        Ok(Self {
            batch,
            logical_len: 0,
            row_lens: vec![0; batch],
            row_active: vec![true; batch],
            max_len,
            bindings,
            base_binding_count,
            kv_binding_range: kv_start..kv_end,
            csa_record_binding_range: csa_record_start..csa_record_end,
            csa_record_layouts,
            csa_selected_indices_layouts,
            csa_record_growth_events: 0,
            csa_initialization_fills,
            csa_initialization_bytes,
            fixed_state_binding_range: csa_record_end..fixed_state_end,
            state_restore_poison: None,
            state_identity: CudaStateIdentity {
                instance: state_instance,
                physical_generation: 1,
                logical: None,
            },
            scratch_journal_telemetry: Arc::new(CudaScratchJournalTelemetry::default()),
            auxiliary_binding_range: auxiliary_start..auxiliary_end,
            mask_binding,
            input_ids_binding,
            position_ids_binding,
            logits_indices_binding,
            position_rank,
            captured_step_inputs,
            capture_step_inputs,
            logits_binding,
            logits_shape,
            logits_dtype,
            greedy_result,
            graph_enabled,
            mask_exposes_logical,
            mask_decode_freeze_safe,
            graph_phase: DecodeCudaGraphPhase::NeedsWarmup,
            inline_graph_phase: DecodeCudaGraphPhase::NeedsWarmup,
            graph_captures: 0,
            graph_replays: 0,
            graph_fallbacks: 0,
            graph_invalidations: 0,
            cuda_decode_submissions: 0,
            kv_growth_events: 0,
            kv_growth_d2d_copy_bytes: 0,
            graph_growth_keeps: 0,
            // Seq-major fixed stride starts with only the initial dense token
            // prefix mapped; every other path reports its physical capacity as
            // fully committed (head-major grows the bucket, legacy reallocates).
            kv_committed_len: if seq_major_fixed {
                initial_bucket_len
            } else {
                reported_len
            },
            graph_growth_decision: None,
            capacity,
            kv_commits_on_demand,
            kv_layout,
            graph_decline_reason,
            graph_fallback_reason: None,
            graph_fallback_report: None,
            auxiliary_bind_declines: declined_auxiliary,
            retain_graph_on_rewind: false,
            // Dormant seam (default off): retaining the M=1 graph across a spec
            // verify+commit cycle is not capture-safe until the M=K verify is
            // itself captured with a pinned workspace. See the field docs and the
            // decision note for the GPU evidence.
            retain_decode_graph_across_spec: false,
            #[cfg(test)]
            padded_query_capacity: None,
            device_token_loop_k,
            device_token_loop_ready,
            device_token_loop_write_position,
            device_token_loop_scratch,
            device_token_loop_steps: 0,
            verify_width: None,
            verify_graph_phase: DecodeCudaGraphPhase::NeedsWarmup,
            verify_token_binding: None,
            verify_position_binding: None,
            verify_logits_binding: None,
            verify_aux_bindings: Vec::new(),
            verify_graph_captures: 0,
            verify_graph_replays: 0,
            verify_graph_fallbacks: 0,
            verify_graph_invalidations: 0,
        })
    }

    /// Write the valid `1`s for keys `[start, end)` and set the mask's exposed
    /// logical length. `expose_len` is the last-dim extent the graph's mask
    /// island (and hence the Attention kernel) sees: for a single-token decode
    /// step it is the current physical bucket (`max_len`), which freezes the
    /// island to a shape-static `[1,1,1,max_len]` additive bias (correct for a
    /// single query row — verified: the padding suffix maps to `-inf`, the valid
    /// prefix to `0`). Bucket growth invalidates and re-captures the graph at the
    /// new bucket, exactly like ORT shared-buffer KV, so capture eligibility does
    /// not require a session-wide fixed capacity. Multi-token prefill passes
    /// `end` (the growing valid length) because the causal island is
    /// prefix-sensitive for `q_seq > 1` and must see the exact logical length.
    /// The last-dim extent to expose for the attention mask on a single-token
    /// decode step. Frozen to the current physical bucket (`max_len`) so the step
    /// stays CUDA-graph-capture eligible — *unless* the mask binding exposes its
    /// logical valid length to a non-capacity-aware consumer
    /// (`mask_exposes_logical`) that is **not** decode-freeze-safe
    /// (`mask_decode_freeze_safe`), in which case the true valid length
    /// (`total_len`) must be used or the padded width leaks into that consumer's
    /// arithmetic (see [`Self::mask_exposes_logical`]).
    ///
    /// A decode-freeze-safe mask (the additive causal-mask builder cone, e.g.
    /// DeepSeek-V2-Lite) exposes its logical length for prefill but freezes here:
    /// its query-window arithmetic saturates at `q_seq == 1`, so `max_len` yields
    /// the identical additive bias while restoring capture eligibility.
    fn decode_mask_expose_len(&self, total_len: usize) -> usize {
        if self.mask_exposes_logical && !self.mask_decode_freeze_safe {
            total_len
        } else {
            self.max_len
        }
    }

    fn prepare_decode_workspace_after_capacity_growth(
        &mut self,
        session: &mut InferenceSession,
        grew: bool,
    ) -> anyhow::Result<()> {
        if grew {
            session
                .prepare_with_device_bindings(&[], &mut self.bindings)
                .map(super::accept_eager_workspace_preparation)
                .context("prepare native CUDA decode workspace after KV capacity growth")?;
        }
        Ok(())
    }

    fn extend_mask(&mut self, start: usize, end: usize, expose_len: usize) -> anyhow::Result<()> {
        let Some(mask_index) = self.mask_binding else {
            return Ok(());
        };
        if end > self.max_len || start > end || expose_len > self.max_len || end > expose_len {
            bail!(
                "invalid CUDA mask update {start}..{end} (expose {expose_len}) for capacity {}",
                self.max_len
            );
        }
        // The mask binding is physically `[batch, max_len]`, so row `r`'s
        // `[start, end)` valid span sits `r × max_len` i64s from the base. Batch
        // decode is uniform-length (all sequences step together), so every row
        // gets the identical `1`s window (stage 2b-impl-4, #750). At `batch == 1`
        // this is a single write at `start × i64` — byte-identical to before.
        let ones = (start..end)
            .flat_map(|_| 1i64.to_le_bytes())
            .collect::<Vec<_>>();
        let row_stride = self.max_len * std::mem::size_of::<i64>();
        for sequence in 0..self.batch {
            let offset = sequence * row_stride + start * std::mem::size_of::<i64>();
            self.bindings[mask_index].write_bytes(offset, &ones)?;
        }
        self.bindings[mask_index].set_logical_shape(vec![self.batch, expose_len])?;
        Ok(())
    }

    /// Ragged per-row attention-mask update (stage 3a, #750). Unlike
    /// [`Self::extend_mask`], which writes one identical `1`s window to every row
    /// (uniform-length batch), this writes `valid_lens[r]` leading `1`s to row
    /// `r` and reflects that row's own length. The model reduces each row's mask
    /// to its own `seqlens_k` (= `valid_lens[r] - 1`) and writes present KV at
    /// that per-row offset, so a shared physical KV buffer carries rows of
    /// genuinely different lengths.
    ///
    /// The full `[0, valid_lens[r])` window is (re)written each step. Because
    /// per-row lengths are monotonic under decode (a row's window only grows, or
    /// stays put when the row is held), this leaves the persistent mask buffer in
    /// the same state an incremental write would, while remaining robust across a
    /// bucket reallocation (which discards prior contents). `expose_len` is
    /// frozen to the physical bucket (`max_len`) exactly as the uniform path
    /// does, so only mask *values* — not the mask *shape* — vary per step and
    /// CUDA-graph capture survives (the reduction sees a fixed-width island whose
    /// `1`-count, not its extent, encodes each row's length).
    ///
    /// At `batch == 1` with a single `valid_lens[0]` this is byte-identical to
    /// `extend_mask(0, valid_lens[0], expose_len)`.
    fn extend_mask_ragged(
        &mut self,
        valid_lens: &[usize],
        expose_len: usize,
    ) -> anyhow::Result<()> {
        let Some(mask_index) = self.mask_binding else {
            return Ok(());
        };
        if valid_lens.len() != self.batch {
            bail!(
                "ragged CUDA mask update expects {} per-row lengths, got {}",
                self.batch,
                valid_lens.len()
            );
        }
        if expose_len > self.max_len {
            bail!(
                "invalid ragged CUDA mask expose {expose_len} for capacity {}",
                self.max_len
            );
        }
        let word = std::mem::size_of::<i64>();
        let row_stride = self.max_len * word;
        for (sequence, &valid) in valid_lens.iter().enumerate() {
            if valid > expose_len {
                bail!(
                    "ragged CUDA mask row {sequence} valid length {valid} exceeds expose {expose_len}"
                );
            }
            let ones = (0..valid)
                .flat_map(|_| 1i64.to_le_bytes())
                .collect::<Vec<_>>();
            let offset = sequence * row_stride;
            self.bindings[mask_index].write_bytes(offset, &ones)?;
        }
        self.bindings[mask_index].set_logical_shape(vec![self.batch, expose_len])?;
        Ok(())
    }

    pub(crate) fn set_logical_len(&mut self, len: usize) -> anyhow::Result<()> {
        for binding in &mut self.bindings[self.kv_binding_range.clone()] {
            let mut shape = binding.physical_shape().to_vec();
            shape[2] = len;
            binding.set_logical_shape(shape)?;
        }
        let grew_records = self.csa_record_layouts.iter().any(|layout| {
            layout.records_for_tokens(len) > layout.records_for_tokens(self.logical_len)
        });
        for layout in &self.csa_record_layouts {
            let shape = layout.logical_shape(len);
            if shape[1] > layout.capacity_records {
                bail!(
                    "CUDA CSA {:?} needs {} records at token {len}, capacity is {}",
                    layout.role,
                    shape[1],
                    layout.capacity_records
                );
            }
            self.bindings[layout.binding_index].set_logical_shape(shape)?;
        }
        for layout in &self.csa_selected_indices_layouts {
            self.bindings[layout.binding_index].set_logical_shape(layout.logical_shape(len))?;
        }
        if grew_records {
            self.csa_record_growth_events = self.csa_record_growth_events.saturating_add(1);
        }
        self.logical_len = len;
        Ok(())
    }

    /// Zero the whole attention-mask row for sequence `r` (stage 3b, #750).
    ///
    /// The ragged mask writer ([`Self::extend_mask_ragged`]) only (re)writes each
    /// row's `[0, valid_lens[r])` leading `1`s, and the model derives that row's
    /// `seqlens_k` from the *count* of `1`s in its window. A row that is being
    /// recycled for a freshly-admitted sequence would therefore inherit its
    /// previous occupant's trailing `1`s beyond the new (shorter) window, which
    /// would inflate the new sequence's key count and let it attend stale KV.
    /// Wiping the row to all `0`s here means the next `extend_mask_ragged` leaves
    /// exactly the new sequence's window set — no leakage across the reuse
    /// boundary. This is a pure data write into the persistent mask binding (the
    /// same binding every step writes), so it changes no shape and does not
    /// disturb the captured graph or any peer row.
    fn zero_mask_row(&mut self, row: usize) -> anyhow::Result<()> {
        let Some(mask_index) = self.mask_binding else {
            return Ok(());
        };
        let word = std::mem::size_of::<i64>();
        let row_stride = self.max_len * word;
        let zeros = vec![0u8; row_stride];
        self.bindings[mask_index].write_bytes(row * row_stride, &zeros)?;
        Ok(())
    }

    /// Retire row `r`: mark it inactive so its slot may be recycled (stage 3b,
    /// #750). Host-side only — no device binding shape changes — so a captured
    /// decode graph is untouched and the peer rows keep replaying. The row's KV
    /// and mask are left as-is; [`Self::assign_row`] resets them when the slot is
    /// reused, and until then a deactivated row is simply never stepped
    /// (`advances[r] == false`).
    pub(crate) fn deactivate_row(&mut self, row: usize) -> anyhow::Result<()> {
        if row >= self.batch {
            bail!(
                "native CUDA deactivate_row {row} out of range for pinned batch {}",
                self.batch
            );
        }
        self.row_active[row] = false;
        Ok(())
    }

    /// Admit a fresh sequence into row `r` (stage 3b, #750): reset that row's
    /// cursor to length 0, wipe its mask window so no stale key survives the
    /// reuse boundary, and mark it active. Peers are untouched — their
    /// `row_lens`, mask windows and KV are unchanged — and no binding is
    /// reshaped or reallocated, so the captured decode graph survives (the next
    /// fused step replays the same graph with the reset row simply sitting at
    /// length 0). The row's stale KV is progressively overwritten as the new
    /// sequence prefills (each step writes present KV at its own ascending
    /// offset before that offset is ever attended), and the zeroed mask means it
    /// only ever attends keys it has itself just written.
    pub(crate) fn assign_row(&mut self, row: usize) -> anyhow::Result<()> {
        if row >= self.batch {
            bail!(
                "native CUDA assign_row {row} out of range for pinned batch {}",
                self.batch
            );
        }
        if self.batch > 1
            && self.mask_binding.is_none()
            && self
                .row_lens
                .iter()
                .enumerate()
                .any(|(peer, &len)| peer != row && len != 0)
        {
            bail!(
                "native CUDA independent row reuse requires an attention_mask binding when \
                 batch > 1; maskless models cannot isolate row {row} from sibling rows \
                 (row_lens={:?})",
                self.row_lens
            );
        }
        self.zero_mask_row(row)?;
        self.row_lens[row] = 0;
        self.row_active[row] = true;
        Ok(())
    }

    /// Active logical rows in ascending order (stage 3b, #750).
    pub(crate) fn active_rows(&self) -> Vec<usize> {
        (0..self.batch).filter(|&r| self.row_active[r]).collect()
    }

    /// Current logical length of row `r`.
    pub(crate) fn row_len(&self, row: usize) -> anyhow::Result<usize> {
        self.row_lens
            .get(row)
            .copied()
            .with_context(|| format!("native CUDA row_len {row} out of range"))
    }

    pub(crate) fn row_is_active(&self, row: usize) -> anyhow::Result<bool> {
        self.row_active
            .get(row)
            .copied()
            .with_context(|| format!("native CUDA row activity {row} out of range"))
    }

    /// Whether every mutable batch-row participant can be restored
    /// independently. Fixed recurrent/convolution bindings are currently
    /// shared device allocations without a row-slice snapshot seam, and
    /// maskless decoders cannot isolate per-row KV visibility when `batch > 1`.
    pub(crate) fn supports_row_transactions(&self) -> bool {
        self.fixed_state_binding_range.is_empty()
            && (self.batch <= 1 || self.mask_binding.is_some())
    }

    /// Restore one row's cursor, attention visibility, and activity without
    /// changing any sibling row.
    pub(crate) fn restore_row(
        &mut self,
        row: usize,
        target_len: usize,
        active: bool,
    ) -> anyhow::Result<()> {
        let current_len = self.row_len(row)?;
        if target_len > current_len {
            bail!(
                "cannot restore native CUDA row {row} from length {current_len} forward to \
                 baseline length {target_len}"
            );
        }
        if self.batch > 1
            && self.mask_binding.is_none()
            && self
                .row_lens
                .iter()
                .enumerate()
                .any(|(peer, &len)| peer != row && len != target_len)
        {
            bail!(
                "native CUDA independent row restore requires an attention_mask binding when \
                 batch > 1; cannot restore row {row} to {target_len} with sibling row_lens={:?}",
                self.row_lens
            );
        }
        if target_len < current_len
            && let Some(mask_index) = self.mask_binding
        {
            let word = std::mem::size_of::<i64>();
            let row_stride = self.max_len * word;
            let zeros = vec![0u8; (current_len - target_len) * word];
            self.bindings[mask_index].write_bytes(row * row_stride + target_len * word, &zeros)?;
        }
        self.row_lens[row] = target_len;
        self.row_active[row] = active;
        let logical_len = self.row_lens.iter().copied().max().unwrap_or_default();
        if let Some(mask_index) = self.mask_binding {
            self.bindings[mask_index].set_logical_shape(vec![self.batch, logical_len])?;
        }
        self.set_logical_len(logical_len)
    }

    /// Read the current `[batch, 1, vocab]` logits binding back to the host as
    /// one `[vocab]` f32 row per batch slot (stage 3b, #750). This is the
    /// host-logits seam the continuous-batch sampler consumes when a real
    /// (non-greedy) sampler is attached, in contrast to the device-argmax fast
    /// path which never round-trips the full logits. Returns the rows plus the
    /// number of bytes transferred device→host and the wall time of that copy so
    /// the caller can report the D2H cost honestly (`[B,1,vocab]` at vocab
    /// 151936 is ~608 KB per row per step in f32).
    fn read_batch_row_logits(
        &mut self,
    ) -> anyhow::Result<(Vec<Vec<f32>>, usize, std::time::Duration)> {
        let start = std::time::Instant::now();
        let bytes = self.bindings[self.logits_binding].read_bytes()?;
        let elapsed = start.elapsed();
        let transferred = bytes.len();
        let logits = Tensor::from_raw(self.logits_dtype, self.logits_shape.clone(), &bytes)?;
        let rows = extract_batch_row_logits(&logits, self.batch)?;
        Ok((rows, transferred, elapsed))
    }

    /// Whether every self-attention KV binding is a rank-4 CUDA cache
    /// (`[1, num_kv_heads, max_len, head_dim]`) in a dtype the paged store can
    /// round-trip losslessly — `f32` (GAP-3 Inc-D) or `f16` (GAP-3 Inc-D.1). The
    /// host paged store is `f32`; ORT already widens `f16` present-KV to `f32`
    /// when mirroring and narrows back on inject (`kv_bridge::mirror_present_kv_to_pages`
    /// / `load_materialized_past`), and the native read/seed use the same `half`
    /// convert ([`kv_dtype_to_f32`] / [`f32_slice_to_dtype_bytes`]), so the
    /// f16→f32→f16 round-trip is bit-exact and byte-comparable against ORT.
    ///
    /// `bf16`, non-rank-4, and in-place / CPU-resident caches stay gated to the
    /// non-paged fallback (Inc-D.2 and later) — no silent-wrong paged run.
    #[allow(dead_code)]
    pub(crate) fn kv_bindings_paged_rank4(&self) -> bool {
        let range = self.kv_binding_range.clone();
        if range.is_empty() {
            return false;
        }
        self.bindings[range].iter().all(|binding| {
            matches!(binding.dtype, DataType::Float32 | DataType::Float16)
                && binding.physical_shape().len() == 4
        })
    }

    /// Read the most recent step's accumulated present KV out of the device
    /// binding whose past-input port is `past_name`, as a host f32 buffer plus
    /// the shape whose row-major strides address it (GAP-3 Inc-D).
    ///
    /// The buffer returned is the FULL capacity-padded allocation
    /// (`[1, H, max_len, head_dim]`), and the shape returned is the matching
    /// **physical/capacity** shape — see [`device_present_kv_view`] for why the
    /// physical (not logical valid) shape is the one that correctly strides the
    /// padded buffer. The caller slices out the freshly-decoded tokens with the
    /// same `extract_present_token` geometry the host-growable and ORT paths use,
    /// so all three mirror byte-identical pages.
    ///
    /// Runs after the decode step's own device→host sync (the KV bindings hold
    /// the committed present KV once the step returns), so no extra
    /// synchronization is required here — this is a pure post-step reader,
    /// mirroring the per-step logits read in [`Self::read_logits`].
    ///
    /// The binding may be `f32` (Inc-D) or `f16` (Inc-D.1); the raw device bytes
    /// are widened to `f32` with the same `half` convert ORT uses
    /// ([`kv_dtype_to_f32`]) so the mirrored pages are byte-identical to ORT's.
    #[allow(dead_code)]
    pub(crate) fn read_present_kv(
        &mut self,
        past_name: &str,
    ) -> anyhow::Result<Option<(Vec<f32>, Vec<usize>)>> {
        let Some(index) = self
            .kv_binding_range
            .clone()
            .find(|&idx| self.bindings[idx].input_name() == past_name)
        else {
            return Ok(None);
        };
        // The device present-KV read-out below strides the padded buffer with
        // hard-coded head-major (BNSH) arithmetic: `capacity_head_stride =
        // physical_shape[2] * head_dim * elem` with a per-head compaction. Under
        // a seq-major (BSNH) physical buffer the same offsets index the wrong
        // bytes (heads are interleaved per token, not laid out as capacity
        // stripes), so this host mirror would silently return mis-indexed KV.
        // Only our own GQA kernel understands the seq-major byte geometry; a
        // host mirror / paged-prefix consumer of `present_*` is a fourth place
        // the layout lives that the seq-major byte geometry does not yet honor.
        // Refuse rather than mis-map (the runtime's hard "error, never
        // mis-index" gate for the converted path).
        if self.kv_layout.is_seq_major() {
            bail!(
                "device present-KV read-out for '{past_name}' is unavailable under the seq-major \
                 (BSNH) KV layout: the host mirror strides the padded buffer with head-major \
                 (BNSH) arithmetic and would mis-index the interleaved seq-major bytes. Seq-major \
                 is supported only on the pure decode path where our GQA kernel is the sole \
                 consumer of the device KV; host-mirror / paged-prefix reuse must run under \
                 head-major KV."
            );
        }
        let binding = &mut self.bindings[index];
        let dtype = binding.dtype;
        let mut physical_shape = binding.physical_shape().to_vec();
        let bytes = if self.kv_commits_on_demand {
            let seq_len = self.logical_len;
            let elem = dtype.checked_storage_bytes(1).with_context(|| {
                format!("device present KV '{past_name}' has unsized dtype {dtype:?}")
            })?;
            let heads = physical_shape[1];
            let head_dim = physical_shape[3];
            let capacity_head_stride = physical_shape[2] * head_dim * elem;
            let live_head_bytes = seq_len * head_dim * elem;
            let mut compact = Vec::with_capacity(heads * live_head_bytes);
            for head in 0..heads {
                compact.extend(
                    binding.read_bytes_range(head * capacity_head_stride, live_head_bytes)?,
                );
            }
            physical_shape[2] = seq_len;
            compact
        } else {
            binding
                .read_bytes()
                .with_context(|| format!("read device present KV for '{past_name}'"))?
        };
        let tensor = Tensor::from_raw(dtype, physical_shape.clone(), &bytes)
            .with_context(|| format!("interpret device present KV bytes for '{past_name}'"))?;
        let values = kv_dtype_to_f32(&tensor)
            .with_context(|| format!("widen device present KV for '{past_name}' to f32"))?;
        Ok(Some(device_present_kv_view(
            values,
            &physical_shape,
            binding.logical_shape(),
        )))
    }

    /// Seed a materialized paged prefix into the device KV bindings so a request
    /// that shares a prompt prefix resumes without recomputing it (GAP-3 Inc-D
    /// device counterpart of the host-growable [`NativeDecodeSession::seed_growable_kv`]).
    ///
    /// `entries` are `(past_input_name, row_major_f32, [1, H, seq_len, head_dim])`
    /// triples — the same compact prefix layout the host path seeds. Because the
    /// device buffer is capacity-strided (`max_len`) while the prefix is compact
    /// (`seq_len`), each head is written into its own capacity-offset slot rather
    /// than as one contiguous blob. The attention-mask prefix `[0, seq_len)` is
    /// marked attendable (the per-step decode only extends `[seq_len, total)`),
    /// and the KV logical length is advanced so the next step appends at
    /// `seq_len`.
    #[allow(dead_code)]
    pub(crate) fn seed_prefix(
        &mut self,
        session: &mut InferenceSession,
        entries: &[(String, Vec<f32>, Vec<usize>)],
        seq_len: usize,
    ) -> anyhow::Result<()> {
        if seq_len == 0 {
            bail!("device paged prefix reuse requires a non-empty prefix");
        }
        // The device seed below writes each head into its own capacity-offset
        // slot (`head * capacity_head_stride`), i.e. head-major (BNSH) byte
        // arithmetic. Under a seq-major (BSNH) physical buffer that offset
        // addresses the wrong bytes, so a shared-prefix seed would corrupt the
        // KV. Prefix sharing therefore does not "fall out" under seq-major with
        // the current device seed: refuse rather than mis-map (the runtime's
        // hard "error, never mis-index" gate for the converted path).
        if self.kv_layout.is_seq_major() {
            bail!(
                "device paged prefix reuse is unavailable under the seq-major (BSNH) KV layout: \
                 the device seed writes each head at a head-major (BNSH) capacity offset and would \
                 mis-index the interleaved seq-major bytes. Seq-major is supported only on the \
                 pure decode path where our GQA kernel is the sole consumer of the device KV; \
                 prefix reuse must run under head-major KV."
            );
        }
        self.ensure_capacity(session, seq_len)?;
        for (name, data, shape) in entries {
            let Some(index) = self
                .kv_binding_range
                .clone()
                .find(|&idx| self.bindings[idx].input_name() == name)
            else {
                bail!("device paged prefix names unknown KV past input '{name}'");
            };
            let binding = &mut self.bindings[index];
            let dtype = binding.dtype;
            let elem_size = dtype.checked_storage_bytes(1).with_context(|| {
                format!("device paged prefix KV '{name}' has unsized dtype {dtype:?}")
            })?;
            let physical = binding.physical_shape().to_vec();
            let heads = physical[1];
            let head_dim = physical[3];
            let max_len = physical[2];
            let expected = vec![1_usize, heads, seq_len, head_dim];
            if shape != &expected {
                bail!(
                    "device paged prefix KV '{name}' shape {shape:?} does not match the binding's \
                     [1, {heads}, {seq_len}, {head_dim}] capacity layout"
                );
            }
            if data.len() != heads * seq_len * head_dim {
                bail!(
                    "device paged prefix KV '{name}' has {} values, expected {}",
                    data.len(),
                    heads * seq_len * head_dim
                );
            }
            let compact_head_stride = seq_len * head_dim;
            let capacity_head_stride = max_len * head_dim;
            for head in 0..heads {
                let compact = &data[head * compact_head_stride..(head + 1) * compact_head_stride];
                // Narrow the f32 paged prefix back to the binding's dtype with the
                // same `half` convert ORT injects with, so f16 seed bytes are the
                // exact inverse of the f16→f32 read-out (bit-exact round-trip).
                let bytes = f32_slice_to_dtype_bytes(dtype, compact)?;
                binding.write_bytes(head * capacity_head_stride * elem_size, &bytes)?;
            }
        }
        self.set_logical_len(seq_len)?;
        self.row_lens.fill(seq_len);
        let expose = self.decode_mask_expose_len(seq_len);
        self.extend_mask(0, seq_len, expose)?;
        Ok(())
    }

    pub(crate) fn rewind(&mut self, target_len: usize) -> anyhow::Result<()> {
        if let Some(mask_index) = self.mask_binding {
            if target_len < self.logical_len {
                // Clear the now-invalid mask tail on *every* row (the mask binding is
                // physically `[batch, max_len]`). A uniform batch shares one length so
                // one row would suffice, but a ragged batch (stage 3a, #750) can leave
                // per-row `1`s beyond `target_len`; zeroing every row's tail keeps a
                // reused batched session from inheriting a stale attend window.
                let zeros = vec![0u8; (self.logical_len - target_len) * std::mem::size_of::<i64>()];
                let row_stride = self.max_len * std::mem::size_of::<i64>();
                for sequence in 0..self.batch {
                    let offset = sequence * row_stride + target_len * std::mem::size_of::<i64>();
                    self.bindings[mask_index].write_bytes(offset, &zeros)?;
                }
            }
            self.bindings[mask_index].set_logical_shape(vec![self.batch, target_len])?;
        }
        // Ragged per-row lengths collapse back to the uniform rewind target
        // (stage 3a, #750): after a rewind every row shares `target_len`.
        self.row_lens.fill(target_len);
        if target_len == 0 {
            // Fixed-size recurrent/conv states are unmasked rolling caches: a
            // reused session would otherwise inherit the previous generation's
            // terminal state, corrupting generation #2+. A full reset restores
            // the declared `init: zeros`. A speculative rewind to a *non-zero*
            // length cannot prefix-slice these destructive caches, so it is
            // handled out-of-band by snapshot + accepted-token re-advance
            // (`snapshot_fixed_states` / `restore_fixed_states`, driven by
            // `NativeDecodeSession::commit_recurrent_state_to_accepted`); only
            // the reset boundary re-zeros here.
            for index in self.fixed_state_binding_range.clone() {
                let binding = &self.bindings[index];
                let bytes = checked_shape_bytes(binding.physical_shape(), binding.dtype)
                    .with_context(|| {
                        format!(
                            "fixed CUDA decoder state re-zero size overflow for binding {index} shape {:?}",
                            binding.physical_shape()
                        )
                    })?;
                native_cuda_memset_zero(binding.device_ptr() as usize, bytes)?;
            }
            for index in self.csa_record_binding_range.clone() {
                let binding = &self.bindings[index];
                let bytes = checked_shape_bytes(binding.physical_shape(), binding.dtype)
                    .with_context(|| {
                        format!(
                            "CSA record state re-zero size overflow for binding {index} shape {:?}",
                            binding.physical_shape()
                        )
                    })?;
                native_cuda_memset_zero(binding.device_ptr() as usize, bytes)?;
            }
        }
        self.set_logical_len(target_len)
    }

    pub(crate) fn snapshot_state_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.csa_record_binding_range
            .clone()
            .chain(self.fixed_state_binding_range.clone())
    }

    pub(crate) fn csa_initialization_census(&self) -> (u64, u64) {
        (self.csa_initialization_fills, self.csa_initialization_bytes)
    }

    fn allocate_fixed_state_scratch(
        &self,
        role: &str,
        telemetry_role: CudaScratchRole,
        complete: bool,
    ) -> anyhow::Result<Vec<(usize, OwnedCudaScratch)>> {
        let mask_iter = complete.then_some(self.mask_binding).flatten().into_iter();
        let dense = mask_iter.chain(
            complete
                .then_some(self.kv_binding_range.clone())
                .into_iter()
                .flatten(),
        );
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(
                self.csa_record_binding_range.len()
                    + self.fixed_state_binding_range.len()
                    + if complete {
                        usize::from(self.mask_binding.is_some()) + self.kv_binding_range.len()
                    } else {
                        0
                    },
            )
            .with_context(|| format!("allocate fixed-state {role} journal"))?;
        for index in dense.chain(self.snapshot_state_indices()) {
            let binding = &self.bindings[index];
            let bytes = checked_shape_bytes(binding.physical_shape(), binding.dtype)
                .with_context(|| {
                    format!(
                        "fixed CUDA decoder state scratch size overflow for binding {index} shape {:?}",
                        binding.physical_shape()
                    )
                })?;
            let buffer = OwnedCudaScratch::allocate(
                binding,
                bytes,
                telemetry_role,
                &self.scratch_journal_telemetry,
                || format!("allocate device {role} scratch for binding {index}"),
            )?;
            scratch.push((index, buffer));
        }
        Ok(scratch)
    }

    fn allocate_rewind_mask_undo_scratch(&self) -> anyhow::Result<Option<OwnedCudaScratch>> {
        let Some(mask_index) = self.mask_binding else {
            return Ok(None);
        };
        let binding = &self.bindings[mask_index];
        let bytes =
            checked_shape_bytes(binding.physical_shape(), binding.dtype).with_context(|| {
                format!(
                    "CUDA attention-mask undo size overflow for shape {:?}",
                    binding.physical_shape()
                )
            })?;
        OwnedCudaScratch::allocate(
            binding,
            bytes,
            CudaScratchRole::MaskUndo,
            &self.scratch_journal_telemetry,
            || "allocate CUDA attention-mask restore undo scratch".to_string(),
        )
        .map(Some)
    }

    pub(super) fn state_restore_poisoned(&self) -> bool {
        self.state_restore_poison.is_some()
    }

    pub(crate) fn ensure_state_restore_healthy(&self) -> anyhow::Result<()> {
        if let Some(poison) = &self.state_restore_poison {
            let logical = poison.identity.logical.map_or_else(
                || "standalone logical owner".to_string(),
                |identity| {
                    format!(
                        "logical session {} generation {}",
                        identity.session_id, identity.generation
                    )
                },
            );
            bail!(
                "native CUDA state restore transaction is poisoned for {logical}, decoder \
                 instance {} physical generation {}, after its undo failed: {}; reset that exact \
                 logical generation or close it before dispatch",
                poison.identity.instance,
                poison.identity.physical_generation,
                poison.reason
            );
        }
        Ok(())
    }

    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn scratch_journal_probe(&self) -> CudaScratchJournalProbe {
        CudaScratchJournalProbe(Arc::clone(&self.scratch_journal_telemetry))
    }

    pub(crate) fn bind_logical_state(
        &mut self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<()> {
        self.ensure_state_restore_healthy()?;
        match self.state_identity.logical {
            Some(current) if current == identity => Ok(()),
            Some(current) => bail!(
                "native CUDA decoder instance {} physical generation {} is still bound to \
                 logical session {} generation {}; reset it before binding logical session {} \
                 generation {}",
                self.state_identity.instance,
                self.state_identity.physical_generation,
                current.session_id,
                current.generation,
                identity.session_id,
                identity.generation
            ),
            None => {
                self.state_identity.logical = Some(identity);
                Ok(())
            }
        }
    }

    pub(crate) fn ensure_logical_state(
        &self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<()> {
        self.ensure_state_restore_healthy()?;
        self.ensure_logical_state_owner(identity)
    }

    pub(crate) fn ensure_logical_state_owner(
        &self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<()> {
        if self.state_identity.logical != Some(identity) {
            bail!(
                "native CUDA decoder instance {} physical generation {} is not materializing \
                 logical session {} generation {}; current owner is {:?}",
                self.state_identity.instance,
                self.state_identity.physical_generation,
                identity.session_id,
                identity.generation,
                self.state_identity.logical
            );
        }
        Ok(())
    }

    pub(crate) fn owns_logical_state(&self, identity: NativeLogicalStateIdentity) -> bool {
        self.state_identity.logical == Some(identity)
    }

    fn poison_current_generation(&mut self, reason: impl Into<String>) {
        self.state_restore_poison = Some(CudaStateRestorePoison {
            identity: self.state_identity,
            reason: reason.into(),
        });
    }

    fn sync_state_bindings(&self, operation: &str) -> anyhow::Result<()> {
        self.bindings
            .first()
            .context("CUDA state has no bindings to synchronize")?
            .allocator()
            .sync()
            .with_context(|| format!("{operation}: wait for CUDA state binding work to complete"))
    }

    fn finish_fixed_state_transfer(&self, undo: bool) -> anyhow::Result<()> {
        let operation = if undo {
            "undo CUDA state restore"
        } else {
            "commit CUDA state restore"
        };
        #[cfg(all(test, feature = "native-cuda"))]
        if CUDA_FIXED_COMPLETION_FAILURE.with(|fault| {
            let (commit, rollback) = fault.get();
            if undo { rollback } else { commit }
        }) {
            bail!("{operation}: injected CUDA completion failure");
        }
        self.sync_state_bindings(operation)
    }

    pub(crate) fn reset_generation(
        &mut self,
        session: &mut InferenceSession,
    ) -> anyhow::Result<()> {
        let next_generation = self
            .state_identity
            .physical_generation
            .checked_add(1)
            .context("native CUDA physical generation exhausted during reset")?;
        if self.logical_len == 0
            && self.state_identity.logical.is_none()
            && self.state_restore_poison.is_none()
        {
            self.state_identity.physical_generation = next_generation;
            return Ok(());
        }
        let reset = (|| {
            self.sync_state_bindings("reset CUDA decoder generation")?;
            self.invalidate_graph(session)
                .context("invalidate CUDA graph before resetting decoder generation")?;
            if self.verify_width.is_some() {
                session
                    .reset_verify_sibling_device_graph()
                    .context("reset verify CUDA graph before resetting decoder generation")?;
            }
            self.reset_verify_graph_phase();
            self.rewind(0)
                .context("zero CUDA state for the next decoder generation")?;
            // Fixed-state zeroing also uses cudart's default stream, not just
            // the binder's compute and transfer streams.
            native_cuda_device_barrier(session).context("complete CUDA decoder generation reset")
        })();
        if let Err(error) = reset {
            self.poison_current_generation(format!("{error:#}"));
            return Err(error);
        }
        self.state_identity.physical_generation = next_generation;
        self.state_identity.logical = None;
        self.state_restore_poison = None;
        Ok(())
    }

    /// Device-resident analogue of [`Self::snapshot_fixed_states`]: stage every
    /// fixed recurrent/conv binding into its device scratch buffer with a
    /// stream-ordered device→device copy, avoiding the PCIe round-trip through
    /// host memory. The snapshot is ordered on the EP stream ahead of the verify
    /// forward that overwrites the state, so no host synchronization is needed.
    /// Paired with [`Self::restore_fixed_states_device`].
    pub(crate) fn snapshot_fixed_states_device(
        &mut self,
    ) -> anyhow::Result<CudaFixedStateSnapshot> {
        self.snapshot_device_state(false)
    }

    fn checkpoint_mapped_kv_len(&self) -> usize {
        if self.seq_major_fixed_stride() {
            self.kv_committed_len
        } else {
            self.max_len
        }
    }

    pub(super) fn snapshot_complete_device_state(
        &self,
        materialized_len: usize,
    ) -> anyhow::Result<CudaFixedStateSnapshot> {
        let mapped_len = self.checkpoint_mapped_kv_len();
        anyhow::ensure!(
            self.batch == 1 && self.logical_len == materialized_len && mapped_len == self.max_len,
            "independent CUDA checkpoints require a single materialized row and fully mapped physical KV bindings; the current owner has {} of {} physical positions mapped",
            mapped_len,
            self.max_len
        );
        anyhow::ensure!(
            self.verify_width.is_none() && self.csa_selected_indices_layouts.is_empty(),
            "independent CUDA checkpoints do not own active verify bindings or compressed selected-index sidecars; finish verification or use a supported host checkpoint"
        );
        let snapshot = self.snapshot_device_state(true)?;
        self.sync_state_bindings("capture independent CUDA checkpoint")?;
        Ok(snapshot)
    }

    fn snapshot_device_state(&self, complete: bool) -> anyhow::Result<CudaFixedStateSnapshot> {
        self.ensure_state_restore_healthy()?;
        let mut scratch =
            self.allocate_fixed_state_scratch("snapshot", CudaScratchRole::Snapshot, complete)?;
        for (index, scratch) in &mut scratch {
            let index = *index;
            let binding = &self.bindings[index];
            let bytes = checked_shape_bytes(binding.physical_shape(), binding.dtype)
                .with_context(|| {
                    format!(
                        "fixed CUDA decoder state device snapshot size overflow for binding {index} shape {:?}",
                        binding.physical_shape()
                    )
                })?;
            binding
                .snapshot_device_into(scratch.buffer_mut(), bytes)
                .with_context(|| {
                    format!("device snapshot of recurrent/conv state for binding {index}")
                })?;
        }
        Ok(CudaFixedStateSnapshot {
            identity: self.state_identity,
            complete: complete.then(|| CudaCheckpointGeometry {
                capacity: self.max_len,
                mask_len: self.mask_binding.map_or(self.logical_len, |index| {
                    self.bindings[index].logical_shape()[1]
                }),
                row_len: self.row_lens[0],
            }),
            buffers: scratch,
        })
    }

    /// Restore a [`Self::snapshot_fixed_states_device`] capture back into the
    /// device recurrent/conv bindings with a stream-ordered device→device copy.
    /// Leaves every binding's shape unchanged, so it never invalidates a
    /// captured decode graph.
    pub(crate) fn restore_fixed_states_device(
        &mut self,
        snapshot: &CudaFixedStateSnapshot,
    ) -> anyhow::Result<()> {
        self.restore_fixed_states_transaction(snapshot, None, None, false)
    }

    pub(crate) fn restore_fixed_states_and_rewind(
        &mut self,
        snapshot: &CudaFixedStateSnapshot,
        target_len: usize,
        session: &mut InferenceSession,
        invalidate_graph: bool,
    ) -> anyhow::Result<()> {
        self.restore_fixed_states_transaction(
            snapshot,
            Some(target_len),
            Some(session),
            invalidate_graph,
        )
    }

    fn restore_fixed_states_transaction(
        &mut self,
        snapshot: &CudaFixedStateSnapshot,
        target_len: Option<usize>,
        session: Option<&mut InferenceSession>,
        invalidate_graph: bool,
    ) -> anyhow::Result<()> {
        self.ensure_state_restore_healthy()?;
        if snapshot.identity != self.state_identity {
            bail!(
                "CUDA recurrent snapshot belongs to decoder instance {} physical generation {} \
                 owner {:?}, but restore targets decoder instance {} physical generation {} owner \
                 {:?}; discard the stale or foreign snapshot",
                snapshot.identity.instance,
                snapshot.identity.physical_generation,
                snapshot.identity.logical,
                self.state_identity.instance,
                self.state_identity.physical_generation,
                self.state_identity.logical
            );
        }
        let complete = snapshot.complete.as_ref();
        if let Some(geometry) = complete {
            let mapped_len = self.checkpoint_mapped_kv_len();
            anyhow::ensure!(
                mapped_len == self.max_len,
                "cannot restore an independent CUDA checkpoint into partially mapped KV bindings ({} of {} physical positions mapped); fully map the binding before restoring",
                mapped_len,
                self.max_len
            );
            anyhow::ensure!(
                target_len.is_some() && geometry.capacity == self.max_len,
                "CUDA checkpoint capacity {} does not match current binding capacity {}; capture a new checkpoint after KV growth",
                geometry.capacity,
                self.max_len,
            );
            anyhow::ensure!(
                self.verify_width.is_none(),
                "cannot restore an independent CUDA checkpoint during verification; finish the active verify turn before restoring"
            );
            for (index, scratch) in &snapshot.buffers {
                let binding = &self.bindings[*index];
                anyhow::ensure!(
                    checked_shape_bytes(binding.physical_shape(), binding.dtype)
                        .is_some_and(|bytes| bytes.max(1) == scratch.bytes),
                    "CUDA checkpoint binding {index} no longer has its captured allocation extent; capture a new checkpoint after binding growth"
                );
            }
        }
        let expected = self.snapshot_state_indices().count()
            + if complete.is_some() {
                1 + self.kv_binding_range.len()
            } else {
                0
            };
        if snapshot.buffers.len() != expected {
            bail!(
                "device recurrent restore requested before a matching device snapshot (have {} scratch buffers, need {})",
                snapshot.buffers.len(),
                expected
            );
        }
        if let Some(target_len) = target_len
            && complete.is_none()
            && target_len > self.logical_len
        {
            bail!(
                "cannot restore native CUDA state forward from {} to {target_len}",
                self.logical_len
            );
        }
        let mut undo_scratch = self.allocate_fixed_state_scratch(
            "restore undo",
            CudaScratchRole::RestoreUndo,
            complete.is_some(),
        )?;
        let mut mask_undo = if target_len.is_some() && complete.is_none() {
            self.allocate_rewind_mask_undo_scratch()?
        } else {
            None
        };

        let old_logical_len = self.logical_len;
        let old_mask_len = self.mask_binding.map_or(self.logical_len, |index| {
            self.bindings[index].logical_shape()[1]
        });
        let mut old_row_lens = Vec::new();
        old_row_lens
            .try_reserve_exact(self.row_lens.len())
            .context("allocate CUDA row-length restore journal")?;
        old_row_lens.extend_from_slice(&self.row_lens);
        if let (Some(mask_index), Some(mask_undo)) = (self.mask_binding, &mut mask_undo) {
            let mask = &self.bindings[mask_index];
            let bytes = checked_shape_bytes(mask.physical_shape(), mask.dtype)
                .context("CUDA attention-mask undo byte count")?;
            mask.snapshot_device_into(mask_undo.buffer_mut(), bytes)
                .context("snapshot CUDA attention mask before state rollback")?;
        }
        for (index, undo) in &mut undo_scratch {
            let index = *index;
            let binding = self.bindings.get(index).with_context(|| {
                format!("fixed-state undo journal names out-of-range binding {index}")
            })?;
            let bytes = checked_shape_bytes(binding.physical_shape(), binding.dtype)
                .with_context(|| {
                    format!(
                        "fixed CUDA decoder undo snapshot size overflow for binding {index} shape {:?}",
                        binding.physical_shape()
                    )
                })?;
            binding
                .snapshot_device_into(undo.buffer_mut(), bytes)
                .with_context(|| {
                    format!("snapshot live recurrent/conv state for binding {index}")
                })?;
        }
        self.sync_state_bindings("prepare CUDA state restore journal")?;
        // A complete restore at the same cut changes bytes, not any captured
        // shape, address, or cursor. Keep the existing graph in that case.
        let same_complete_cut = complete.is_some_and(|geometry| {
            let current_mask_len = self.mask_binding.map_or(self.logical_len, |index| {
                self.bindings[index].logical_shape()[1]
            });
            target_len == Some(self.logical_len)
                && self.row_lens[0] == geometry.row_len
                && current_mask_len == geometry.mask_len
        });
        if invalidate_graph && !same_complete_cut {
            self.invalidate_graph(
                session.context("CUDA state rollback graph invalidation requires its session")?,
            )
            .context("invalidate CUDA graph before committing state rollback")?;
        }

        let attempt = (|| {
            if let Some(target_len) = target_len
                && complete.is_none()
            {
                self.rewind_dense_state_only(target_len)?;
            }
            for (slot, (index, scratch)) in snapshot.buffers.iter().enumerate() {
                let index = *index;
                check_cuda_fixed_restore_stage(slot, index)?;
                let binding = self.bindings.get_mut(index).with_context(|| {
                    format!(
                        "recurrent device snapshot names out-of-range fixed-state binding {index}"
                    )
                })?;
                let bytes = checked_shape_bytes(binding.physical_shape(), binding.dtype)
                    .with_context(|| {
                        format!(
                            "fixed CUDA decoder state device restore size overflow for binding \
                             {index} shape {:?}",
                            binding.physical_shape()
                        )
                    })?;
                binding
                    .restore_device_from(scratch.buffer(), bytes)
                    .with_context(|| {
                        format!("device restore of recurrent/conv state for binding {index}")
                    })?;
            }
            if let Some((geometry, len)) = complete.zip(target_len) {
                if let Some(mask_index) = self.mask_binding {
                    self.bindings[mask_index]
                        .set_logical_shape(vec![self.batch, geometry.mask_len])?;
                }
                self.row_lens[0] = geometry.row_len;
                self.set_logical_len(len)?;
            }
            self.finish_fixed_state_transfer(false)
        })();
        let Err(primary) = attempt else {
            return Ok(());
        };

        let mut undo_errors = Vec::new();
        if let (Some(mask_index), Some(mask_undo)) = (self.mask_binding, &mask_undo) {
            let mask = &mut self.bindings[mask_index];
            let bytes = checked_shape_bytes(mask.physical_shape(), mask.dtype)
                .context("CUDA attention-mask undo byte count");
            match bytes {
                Ok(bytes) => {
                    if let Err(error) = mask.restore_device_from(mask_undo.buffer(), bytes) {
                        undo_errors.push(
                            anyhow::Error::from(error).context(
                                "restore CUDA attention mask after state rollback failure",
                            ),
                        );
                    }
                }
                Err(error) => undo_errors.push(error),
            }
        }
        for (slot, (index, undo)) in undo_scratch.iter().enumerate() {
            let index = *index;
            if let Err(error) = check_cuda_fixed_undo_stage(slot, index) {
                undo_errors.push(error);
                continue;
            }
            let Some(binding) = self.bindings.get_mut(index) else {
                undo_errors.push(anyhow::anyhow!(
                    "fixed-state undo journal names out-of-range binding {index}"
                ));
                continue;
            };
            let bytes = match checked_shape_bytes(binding.physical_shape(), binding.dtype)
                .with_context(|| {
                    format!(
                        "fixed CUDA decoder undo restore size overflow for binding {index} shape {:?}",
                        binding.physical_shape()
                    )
                }) {
                Ok(bytes) => bytes,
                Err(error) => {
                    undo_errors.push(error);
                    continue;
                }
            };
            if let Err(error) = binding.restore_device_from(undo.buffer(), bytes) {
                undo_errors.push(
                    anyhow::Error::from(error)
                        .context(format!("undo recurrent/conv state for binding {index}")),
                );
            }
        }
        if target_len.is_some() {
            if let Some(mask_index) = self.mask_binding
                && let Err(error) = self.bindings[mask_index]
                    .set_logical_shape(vec![self.batch, old_mask_len])
                    .context("restore CUDA attention-mask logical shape after rollback failure")
            {
                undo_errors.push(error);
            }
            self.row_lens = old_row_lens;
            if let Err(error) = self
                .set_logical_len(old_logical_len)
                .context("restore CUDA KV logical length after rollback failure")
            {
                undo_errors.push(error);
            }
        }
        if let Err(error) = self.finish_fixed_state_transfer(true) {
            undo_errors.push(error);
        }
        if !undo_errors.is_empty() {
            self.poison_current_generation(
                undo_errors
                    .iter()
                    .map(|error| format!("{error:#}"))
                    .collect::<Vec<_>>()
                    .join("; "),
            );
            return Err(anyhow::Error::new(NativeStateRestoreTransactionError {
                primary,
                undo: undo_errors,
            }));
        }
        Err(primary)
    }

    fn rewind_dense_state_only(&mut self, target_len: usize) -> anyhow::Result<()> {
        if let Some(mask_index) = self.mask_binding {
            if target_len < self.logical_len {
                let bytes_per_word = std::mem::size_of::<i64>();
                let tail_bytes = self
                    .logical_len
                    .checked_sub(target_len)
                    .and_then(|words| words.checked_mul(bytes_per_word))
                    .context("CUDA rewind mask tail byte count overflow")?;
                let mut zeros = Vec::new();
                zeros
                    .try_reserve_exact(tail_bytes)
                    .context("allocate CUDA rewind mask tail")?;
                zeros.resize(tail_bytes, 0);
                let row_stride = self
                    .max_len
                    .checked_mul(bytes_per_word)
                    .context("CUDA rewind mask row stride overflow")?;
                for sequence in 0..self.batch {
                    let offset = sequence
                        .checked_mul(row_stride)
                        .and_then(|offset| {
                            target_len
                                .checked_mul(bytes_per_word)
                                .and_then(|tail| offset.checked_add(tail))
                        })
                        .context("CUDA rewind mask offset overflow")?;
                    self.bindings[mask_index].write_bytes(offset, &zeros)?;
                }
            }
            self.bindings[mask_index].set_logical_shape(vec![self.batch, target_len])?;
        }
        self.row_lens.fill(target_len);
        self.set_logical_len(target_len)
    }

    fn write_decode_inputs(&mut self, token_id: TokenId, position: usize) -> anyhow::Result<()> {
        // Single-token decode replicates the token/position across all `batch`
        // rows so the persistent batch grid stays coherent when a single-sequence
        // caller drives a batch-N binding (stage 2b-impl-4, #750). At `batch == 1`
        // this is a single i64 write at offset 0 — byte-identical to before.
        self.write_decode_inputs_batch(&vec![token_id; self.batch], &vec![position; self.batch])
    }

    /// Write N selected token ids into the N `input_ids` slots and N positions
    /// into the `position_ids` binding, one per sequence (stage 2b-impl-4, #750).
    /// The `input_ids` binding is physically `[batch, 1]`, so sequence `s`'s
    /// token is one i64 at offset `s × 8`; positions fan out per
    /// [`Self::write_position_binding_batch`]. `tokens.len()` and
    /// `positions.len()` must both equal the pinned `batch`.
    fn write_decode_inputs_batch(
        &mut self,
        tokens: &[TokenId],
        positions: &[usize],
    ) -> anyhow::Result<()> {
        if tokens.len() != self.batch || positions.len() != self.batch {
            bail!(
                "native CUDA batch decode expects {} tokens and {} positions, got {} / {}",
                self.batch,
                self.batch,
                tokens.len(),
                positions.len()
            );
        }
        let word = std::mem::size_of::<i64>();
        for (sequence, token) in tokens.iter().enumerate() {
            self.bindings[self.input_ids_binding]
                .write_bytes(sequence * word, &i64::from(*token).to_le_bytes())?;
        }
        self.write_position_binding_batch(positions)
    }

    /// Write the current position into the persistent `position_ids` device
    /// binding, replicated across every declared coordinate axis (`position_rank`
    /// copies). For a rank-1 decoder this is a single `i64` at offset 0, identical
    /// to before; a rank-N mrope decoder gets `[position; N]` — the one-token
    /// `linear_increment` coordinate for all axes.
    fn write_position_binding(&mut self, position: usize) -> anyhow::Result<()> {
        self.write_position_binding_batch(&vec![position; self.batch])
    }

    /// Write N per-sequence positions into the persistent `position_ids` binding
    /// (stage 2b-impl-4, #750). A rank-1 decoder binds `position_ids [batch, 1]`,
    /// so sequence `s`'s position is one i64 at offset `s × 8`. A rank-R mrope
    /// decoder binds `[R, batch, 1]`; element `(r, s)` sits at `(r × batch + s) × 8`
    /// and every coordinate axis gets the same per-sequence position (the
    /// one-token `linear_increment`). At `batch == 1, rank == 1` this is a single
    /// i64 at offset 0 — byte-identical to before.
    fn write_position_binding_batch(&mut self, positions: &[usize]) -> anyhow::Result<()> {
        if positions.len() != self.batch {
            bail!(
                "native CUDA batch decode expects {} positions, got {}",
                self.batch,
                positions.len()
            );
        }
        if let Some(index) = self.position_ids_binding {
            let axis_bytes = std::mem::size_of::<i64>();
            for axis in 0..self.position_rank {
                for (sequence, position) in positions.iter().enumerate() {
                    let position =
                        i64::try_from(*position).context("position id exceeds i64 range")?;
                    let offset = (axis * self.batch + sequence) * axis_bytes;
                    self.bindings[index].write_bytes(offset, &position.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }

    /// Inc3c: write the one-token `inputs_embeds`/routed bytes into their
    /// persistent device bindings (and the generated position id), so the
    /// captured decode graph can be replayed. Each supplied tensor must map by
    /// exact port name to a declared persistent binding and match its byte
    /// capacity; any unmapped supplied tensor or unfilled port is an error — the
    /// same strict contract the eager owned build applies.
    fn write_captured_step_inputs(
        &mut self,
        supplied: &[(String, Tensor)],
        position: usize,
    ) -> anyhow::Result<()> {
        let mut supplied_map = HashMap::with_capacity(supplied.len());
        for (name, tensor) in supplied {
            if supplied_map.insert(name.as_str(), tensor).is_some() {
                bail!("native CUDA decode received duplicate routed step input '{name}'");
            }
        }
        for captured in &self.captured_step_inputs {
            let tensor = supplied_map.remove(captured.name.as_str()).with_context(|| {
                format!(
                    "declared per-step input '{}' was not supplied to the captured native CUDA decode step; route the producing component output to this exact decoder port",
                    captured.name
                )
            })?;
            let bytes = tensor.as_bytes();
            if bytes.len() != captured.byte_len {
                bail!(
                    "captured native CUDA decode step input '{}' has {} bytes but its persistent device binding holds {} — the per-step port geometry is not fixed to one token",
                    captured.name,
                    bytes.len(),
                    captured.byte_len
                );
            }
            self.bindings[captured.binding_index].write_bytes(0, bytes)?;
        }
        if !supplied_map.is_empty() {
            let mut unknown = supplied_map.keys().copied().collect::<Vec<_>>();
            unknown.sort_unstable();
            bail!(
                "captured native CUDA decode received routed step inputs that are not declared graph ports: {unknown:?}"
            );
        }
        self.write_position_binding(position)
    }

    fn run_one_token(
        &mut self,
        session: &mut InferenceSession,
        trace: &TraceContext,
    ) -> anyhow::Result<()> {
        debug_assert!(self.auxiliary_binding_range.end <= self.base_binding_count);
        if !self.graph_enabled {
            session.run_with_device_bindings(&[], &mut self.bindings)?;
            self.cuda_decode_submissions = self.cuda_decode_submissions.saturating_add(1);
            return Ok(());
        }

        match self.graph_phase {
            DecodeCudaGraphPhase::NeedsWarmup => {
                session.run_with_device_bindings(&[], &mut self.bindings)?;
                self.graph_phase = DecodeCudaGraphPhase::Armed;
            }
            DecodeCudaGraphPhase::Armed => {
                match session.try_capture_with_device_bindings(&[], &mut self.bindings)? {
                    DeviceGraphCaptureResult::Captured(outputs) => {
                        if outputs.iter().any(Option::is_some) {
                            bail!("captured CUDA decode unexpectedly materialized a host output");
                        }
                        self.graph_captures += 1;
                        self.graph_phase = DecodeCudaGraphPhase::Ready;
                        tracing::debug!(
                            capacity = self.max_len,
                            captures = self.graph_captures,
                            "native CUDA decode graph captured"
                        );
                    }
                    DeviceGraphCaptureResult::NotCapturable(report) => {
                        self.graph_fallbacks += 1;
                        self.graph_phase = DecodeCudaGraphPhase::Unsupported;
                        trace_capture_declines(trace, &report);
                        let reason = report.to_string();
                        self.graph_decline_reason = Some(reason.clone());
                        self.graph_fallback_reason = Some(reason.clone());
                        self.graph_fallback_report = Some(report);
                        tracing::warn!(
                            "native CUDA decode graph capture disabled for this generation: {reason}"
                        );
                        session.run_with_device_bindings(&[], &mut self.bindings)?;
                    }
                }
            }
            DecodeCudaGraphPhase::Ready => {
                let still_valid = session.replay_device_graph(&mut self.bindings)?;
                self.graph_replays += 1;
                if !still_valid {
                    // A control-flow branch flip (e.g. LongRoPE short↔long at the
                    // context threshold) changed a seeded output shape and retired
                    // the captured graph after producing this token eagerly.
                    // Re-warm and re-capture for the new branch.
                    self.graph_phase = DecodeCudaGraphPhase::NeedsWarmup;
                }
            }
            DecodeCudaGraphPhase::Unsupported => {
                session.run_with_device_bindings(&[], &mut self.bindings)?;
            }
        }
        self.cuda_decode_submissions = self.cuda_decode_submissions.saturating_add(1);
        Ok(())
    }

    /// Inc-1b PR-3: run one **routed** single-token decode step through the
    /// decode-inline sibling executor, driving the same warm-up → arm → capture →
    /// replay CUDA-graph state machine as [`Self::run_one_token`] but on the
    /// sibling entry points (`cohaagen-inc1b-pr3-scope.md`). The inlined body ops
    /// fold into the captured graph via the identical segmenter/warm-seeded
    /// machinery; body ops that sync/host-read (Transpose/Slice/Tile/ReduceSum)
    /// stay quarantined to eager seams by the sibling executor's own
    /// `capture_quarantine_ops`, exactly like the main path. Reached only when
    /// `route_inline` is true (a model with an inlineable single-trip recurrent
    /// `Scan` whose sibling was built), so capture engagement here is
    /// graph-property-gated; with no such `Scan` this is never called and the
    /// sibling is never even built.
    ///
    /// The main decode capture machine ([`Self::run_one_token`]) is NOT reached on
    /// routed steps, so the shared EP's single graph slot + capture-error latch
    /// are owned solely by the sibling — no double-capture, no cross-latch bleed.
    fn run_one_token_inline(
        &mut self,
        session: &mut InferenceSession,
        trace: &TraceContext,
    ) -> anyhow::Result<()> {
        debug_assert!(self.auxiliary_binding_range.end <= self.base_binding_count);
        if !self.graph_enabled {
            session.run_decode_inline_with_device_bindings(&[], &mut self.bindings)?;
            self.cuda_decode_submissions = self.cuda_decode_submissions.saturating_add(1);
            return Ok(());
        }

        match self.inline_graph_phase {
            DecodeCudaGraphPhase::NeedsWarmup => {
                session.run_decode_inline_with_device_bindings(&[], &mut self.bindings)?;
                self.inline_graph_phase = DecodeCudaGraphPhase::Armed;
            }
            DecodeCudaGraphPhase::Armed => {
                match session
                    .try_capture_decode_inline_with_device_bindings(&[], &mut self.bindings)?
                {
                    DeviceGraphCaptureResult::Captured(outputs) => {
                        if outputs.iter().any(Option::is_some) {
                            bail!(
                                "captured CUDA decode-inline step unexpectedly materialized a host output"
                            );
                        }
                        self.graph_captures += 1;
                        self.inline_graph_phase = DecodeCudaGraphPhase::Ready;
                        tracing::debug!(
                            capacity = self.max_len,
                            captures = self.graph_captures,
                            segments = session.decode_inline_captured_graph_segment_count(),
                            "native CUDA decode-inline graph captured"
                        );
                    }
                    DeviceGraphCaptureResult::NotCapturable(report) => {
                        self.graph_fallbacks += 1;
                        self.inline_graph_phase = DecodeCudaGraphPhase::Unsupported;
                        trace_capture_declines(trace, &report);
                        let reason = report.to_string();
                        self.graph_decline_reason = Some(reason.clone());
                        self.graph_fallback_reason = Some(reason.clone());
                        self.graph_fallback_report = Some(report);
                        tracing::warn!(
                            "native CUDA decode-inline graph capture disabled for this generation: {reason}"
                        );
                        session.run_decode_inline_with_device_bindings(&[], &mut self.bindings)?;
                    }
                }
            }
            DecodeCudaGraphPhase::Ready => {
                let still_valid = session.replay_decode_inline_device_graph(&mut self.bindings)?;
                self.graph_replays += 1;
                if !still_valid {
                    // A control-flow seam retired the sibling's captured graph
                    // after producing this token eagerly; re-warm and re-capture.
                    self.inline_graph_phase = DecodeCudaGraphPhase::NeedsWarmup;
                }
            }
            DecodeCudaGraphPhase::Unsupported => {
                session.run_decode_inline_with_device_bindings(&[], &mut self.bindings)?;
            }
        }
        self.cuda_decode_submissions = self.cuda_decode_submissions.saturating_add(1);
        Ok(())
    }

    fn read_logits(&mut self) -> anyhow::Result<Vec<Vec<f32>>> {
        let bytes = self.bindings[self.logits_binding].read_bytes()?;
        let logits = Tensor::from_raw(self.logits_dtype, self.logits_shape.clone(), &bytes)?;
        extract_logits(&logits)
    }

    /// The configured device-token-loop chain depth (`0` when disabled or the
    /// topology is not device-loopable).
    pub(crate) fn device_token_loop_k(&self) -> usize {
        self.device_token_loop_k
    }

    /// Launch the device argmax over the current logits into `greedy_result`
    /// **without** the host read-back, so a chained replay can proceed on-stream
    /// with no host sync (the device token-writer consumes `greedy_result[0]`).
    fn run_device_argmax(&mut self) -> anyhow::Result<()> {
        let vocab = *self
            .logits_shape
            .last()
            .context("CUDA logits shape has no vocabulary dimension")?;
        self.bindings[self.logits_binding].device_argmax(
            vocab,
            self.batch,
            &mut self.greedy_result,
        )?;
        Ok(())
    }

    /// Clear the device-token-loop capture-error accumulator (the u32 word at
    /// index `k` of the scratch binding) before enqueuing a fresh chain.
    fn reset_device_token_loop_error(&mut self) -> anyhow::Result<()> {
        let k = self.device_token_loop_k;
        let scratch = self
            .device_token_loop_scratch
            .as_mut()
            .context("device token loop scratch is not allocated")?;
        scratch.write_bytes(k * std::mem::size_of::<u32>(), &0u32.to_ne_bytes())?;
        Ok(())
    }

    /// Clear the single trailing attention-mask `1` the device token-writer set
    /// one position beyond the chain's last consumed token. The writer sets
    /// `mask[next_position]` on *every* step (so the following in-chain replay
    /// attends the new token); on the final step there is no following replay, so
    /// that bit is one past `current_len` and must be undone to leave the mask in
    /// exactly the state the per-token path leaves — otherwise, with the mask
    /// frozen to physical width (`mask_exposes_logical == false`), that stray `1`
    /// inflates the derived sequence length for a later prefill after `reset()`.
    /// No-op when the position is at/over physical capacity (the writer guarded
    /// it, so nothing was written).
    fn clear_trailing_mask_bit(&mut self, position: usize) -> anyhow::Result<()> {
        let Some(mask_index) = self.mask_binding else {
            return Ok(());
        };
        if position >= self.max_len {
            return Ok(());
        }
        let word = std::mem::size_of::<i64>();
        let row_stride = self.max_len * word;
        for sequence in 0..self.batch {
            let offset = sequence * row_stride + position * word;
            self.bindings[mask_index].write_bytes(offset, &0i64.to_le_bytes())?;
        }
        Ok(())
    }

    /// Stitch the just-selected token (in `greedy_result`) into the persistent
    /// decode bindings for the next replay: token id → `input_ids`,
    /// `next_position` → `position_ids`, mask `1` at `next_position`, token →
    /// `scratch[step]`, capture-error OR-ed into `scratch[k]`. Device-to-device,
    /// no host sync.
    fn device_token_writer_step(&self, next_position: i64, step: u32) -> anyhow::Result<()> {
        let scratch = self
            .device_token_loop_scratch
            .as_ref()
            .context("device token loop scratch is not allocated")?;
        let mask_index = self
            .mask_binding
            .context("device token loop requires an attention_mask binding")?;
        let position_binding = if self.device_token_loop_write_position {
            let position_index = self
                .position_ids_binding
                .context("device token loop requires a position_ids binding")?;
            Some(&self.bindings[position_index])
        } else {
            None
        };
        self.greedy_result.device_token_writer(
            &self.bindings[self.input_ids_binding],
            position_binding,
            &self.bindings[mask_index],
            scratch,
            self.device_token_loop_k,
            next_position,
            self.max_len,
            step,
        )?;
        Ok(())
    }

    /// Drain the enqueued chain in one D2H read: the first `produced` token-log
    /// slots as token ids, plus the OR-ed capture-error accumulator word.
    fn drain_device_token_loop(&mut self, produced: usize) -> anyhow::Result<(Vec<TokenId>, u32)> {
        let k = self.device_token_loop_k;
        let scratch = self
            .device_token_loop_scratch
            .as_mut()
            .context("device token loop scratch is not allocated")?;
        let word = std::mem::size_of::<u32>();
        let mut bytes = vec![0_u8; (k + 1) * word];
        self.bindings[self.logits_binding].read_derived_bytes_into(scratch, &mut bytes)?;
        let mut tokens = Vec::with_capacity(produced);
        for slot in 0..produced {
            let base = slot * word;
            tokens.push(u32::from_ne_bytes(
                bytes[base..base + word]
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("four token-id bytes"))?,
            ));
        }
        let error = u32::from_ne_bytes(
            bytes[k * word..k * word + word]
                .try_into()
                .map_err(|_| anyhow::anyhow!("four capture-error bytes"))?,
        );
        Ok((tokens, error))
    }

    pub(crate) fn greedy_fastpath_supported(&self) -> bool {
        self.bindings[self.logits_binding].device_argmax_supported()
    }

    /// The pinned persistent-decode batch extent (stage 2b-impl-4, #750).
    pub(crate) fn batch(&self) -> usize {
        self.batch
    }

    /// The hard physical KV capacity (`max_len`) ceiling this decode state can
    /// grow to. Used by the continuous-batch manager to clamp per-request context
    /// limits to what the persistent bindings can actually hold.
    pub(crate) fn hard_max_len(&self) -> usize {
        self.capacity.max_len
    }

    /// Run the batched device argmax over the `[batch, 1, vocab]` logits binding
    /// and read back the `batch` selected token ids paired with the shared
    /// device capture-error word (stage 2b-impl-3, #750). Row `i` of the returned
    /// vector is the greedy token of sequence `i`; every row carries the same
    /// latched capture-error bitmask (the kernel copies the one shared word into
    /// each slot). At `batch == 1` the argmax launch geometry and the 8-byte
    /// read-back are byte-identical to the previous single-sequence path.
    fn read_greedy_result_batch(
        &mut self,
        session: &mut InferenceSession,
    ) -> anyhow::Result<Vec<(TokenId, u32)>> {
        let vocab = *self
            .logits_shape
            .last()
            .context("CUDA logits shape has no vocabulary dimension")?;
        self.bindings[self.logits_binding].device_argmax(
            vocab,
            self.batch,
            &mut self.greedy_result,
        )?;
        let word = std::mem::size_of::<u32>();
        let mut bytes = vec![0_u8; self.batch * 2 * word];
        if let Err(error) = self.bindings[self.logits_binding]
            .read_derived_bytes_into(&mut self.greedy_result, &mut bytes)
        {
            // Clear any failed device validation boundary immediately so caller
            // rollback (`invalidate_graph` + KV length restore) does not trip
            // the same stale receipt and poison an otherwise recoverable session.
            let _ = self.invalidate_graph(session);
            return Err(error.into());
        }
        let mut rows = Vec::with_capacity(self.batch);
        for sequence in 0..self.batch {
            let base = sequence * 2 * word;
            let token = u32::from_ne_bytes(
                bytes[base..base + word]
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("four token-id bytes"))?,
            );
            let capture_error = u32::from_ne_bytes(
                bytes[base + word..base + 2 * word]
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("four capture-error bytes"))?,
            );
            rows.push((token, capture_error));
        }
        Ok(rows)
    }

    fn read_greedy_result(
        &mut self,
        session: &mut InferenceSession,
    ) -> anyhow::Result<(TokenId, u32)> {
        let rows = self.read_greedy_result_batch(session)?;
        rows.into_iter()
            .next()
            .context("device argmax returned no rows")
    }

    pub(crate) fn invalidate_graph(
        &mut self,
        session: &mut InferenceSession,
    ) -> anyhow::Result<()> {
        session.reset_device_graph()?;
        // The sibling shares the main executor's EP, so the reset above already
        // cleared the shared EP graph + capture-error latch; additionally clear
        // the sibling executor's host-side capture schedule so a routed decode
        // step re-warms rather than replaying a graph the EP has dropped.
        session.reset_decode_inline_device_graph()?;
        // NOTE: the verify-dedicated sibling is deliberately NOT reset here. Its
        // captured M=K graph binds only the (fixed-capacity, non-moving) external
        // KV/state buffers plus its own private interior arena, so the per-step
        // Primary teardowns on this path (the M=1 decode / spec-rewind churn)
        // leave it valid — resetting it every step would pin the verify at
        // replays=0. It is reset out-of-band ONLY at the generation-reset
        // boundary (`rewind` to len 0), where the recurrent/conv states are
        // re-zeroed, via `reset_verify_graph` — see `rewind`.
        self.graph_phase = DecodeCudaGraphPhase::NeedsWarmup;
        self.inline_graph_phase = DecodeCudaGraphPhase::NeedsWarmup;
        self.graph_invalidations += 1;
        Ok(())
    }

    /// Re-arm the verify-dedicated sibling's capture phase to `NeedsWarmup`.
    /// Called at the generation-reset boundary (`rewind` to len 0) so a verify
    /// graph captured in the previous generation is re-warmed + recaptured next
    /// generation rather than replayed against reset recurrent/conv state. The
    /// caller separately resets the sibling executor's device graph via
    /// [`InferenceSession::reset_verify_sibling_device_graph`].
    pub(crate) fn reset_verify_graph_phase(&mut self) {
        self.verify_graph_phase = DecodeCudaGraphPhase::NeedsWarmup;
    }

    /// Swap the persistent padded verify bindings (`[1, M]` token / position,
    /// `[1, M, vocab]` logits, `[1, M, ...]` aux) into the device binding vector
    /// in place of the M=1 decode bindings, or swap them back out. `std::mem::swap`
    /// is its own inverse, so calling this twice around a verify forward restores
    /// the decode bindings exactly. Inert (no fields set) until
    /// [`NativeDecodeSession::configure_verify_capture`] has run.
    fn swap_verify_bindings(&mut self) {
        let token_index = self.input_ids_binding;
        let position_index = self.position_ids_binding;
        let logits_index = self.logits_binding;
        let aux_start = self.auxiliary_binding_range.start;
        if let Some(token) = self.verify_token_binding.as_mut() {
            std::mem::swap(&mut self.bindings[token_index], token);
        }
        if let (Some(index), Some(position)) =
            (position_index, self.verify_position_binding.as_mut())
        {
            std::mem::swap(&mut self.bindings[index], position);
        }
        if let Some(logits) = self.verify_logits_binding.as_mut() {
            std::mem::swap(&mut self.bindings[logits_index], logits);
        }
        for (offset, aux) in self.verify_aux_bindings.iter_mut().enumerate() {
            std::mem::swap(&mut self.bindings[aux_start + offset], aux);
        }
    }

    /// Dormant option (c) switch (kept off until WP4). Arm the padded single
    /// M=maxK captured verify graph: fix the query-row capacity at `max_query_rows`
    /// and retain the captured graph across `rewind` (contents-only mutation)
    /// instead of invalidating it. Not reachable from the plain M=1 hot path nor
    /// the eager (option (b)) verify path; only a future WP4 driver flips it on.
    #[cfg(test)]
    pub(crate) fn configure_padded_verify_capture(&mut self, max_query_rows: usize) {
        self.padded_query_capacity = Some(max_query_rows);
        self.retain_graph_on_rewind = true;
    }

    /// Toggle whether `rewind` retains the captured decode graph (option (c),
    /// contents-only mutation) or invalidates it (option (b), the eager default).
    /// Dormant: only exercised by option-(c) correctness tests until WP4.
    #[cfg(test)]
    pub(crate) fn set_retain_graph_on_rewind(&mut self, retain: bool) {
        self.retain_graph_on_rewind = retain;
    }

    /// Fixed query-row capacity (M=maxK) of the dormant padded verify capture, or
    /// `None` while the eager (option (b)) verify path is in force.
    #[cfg(test)]
    pub(crate) fn padded_query_capacity(&self) -> Option<usize> {
        self.padded_query_capacity
    }

    pub(crate) fn debug_stats(&self, session: &InferenceSession) -> CudaKvDebugStats {
        let mut transfers = DeviceBindingTransferStats::default();
        let mut kv_committed_bytes = 0usize;
        let mut kv_physical_bytes_by_binding = Vec::new();
        let device_ptrs = self.bindings[self.kv_binding_range.clone()]
            .iter()
            .map(|binding| {
                let stats = binding.transfer_stats();
                transfers.host_upload_calls += stats.host_upload_calls;
                transfers.host_upload_bytes += stats.host_upload_bytes;
                transfers.host_download_calls += stats.host_download_calls;
                transfers.host_download_bytes += stats.host_download_bytes;
                kv_committed_bytes += binding.committed_bytes();
                kv_physical_bytes_by_binding.push(
                    checked_shape_bytes(binding.physical_shape(), binding.dtype).unwrap_or(0),
                );
                binding.device_ptr() as usize
            })
            .collect();
        CudaKvDebugStats {
            logical_len: self.logical_len,
            max_len: self.max_len,
            kv_committed_len: self.kv_committed_len,
            hard_max_len: self.capacity.max_len,
            max_len_source: self.capacity.source.clone(),
            device_ptrs,
            kv_committed_bytes,
            kv_physical_bytes_by_binding,
            kv_transfers: transfers,
            kv_growth_events: self.kv_growth_events,
            kv_growth_d2d_copy_bytes: self.kv_growth_d2d_copy_bytes,
            cuda_decode_submissions: self.cuda_decode_submissions,
            csa_record_device_ptrs: self.bindings[self.csa_record_binding_range.clone()]
                .iter()
                .map(|binding| binding.device_ptr() as usize)
                .collect(),
            csa_record_logical_shapes: self.bindings[self.csa_record_binding_range.clone()]
                .iter()
                .map(|binding| binding.logical_shape().to_vec())
                .collect(),
            csa_record_physical_shapes: self.bindings[self.csa_record_binding_range.clone()]
                .iter()
                .map(|binding| binding.physical_shape().to_vec())
                .collect(),
            csa_record_growth_events: self.csa_record_growth_events,
            kv_layout_seq_major: self.kv_layout.is_seq_major(),
            graph: CudaGraphDebugStats {
                enabled: self.graph_enabled,
                captures: self.graph_captures,
                replays: self.graph_replays,
                fallbacks: self.graph_fallbacks,
                invalidations: self.graph_invalidations,
                growth_keeps: self.graph_growth_keeps,
                allocation_counts: session.device_allocation_counts().unwrap_or_default(),
                raw_allocation_sites: session.raw_device_allocation_site_stats(),
                decline_reason: self.graph_decline_reason.clone(),
                growth_decision: self.graph_growth_decision.clone(),
                fallback_report: self.graph_fallback_report.clone(),
                device_token_loop_k: self.device_token_loop_k,
                device_token_loop_steps: self.device_token_loop_steps,
                verify_captures: self.verify_graph_captures,
                verify_replays: self.verify_graph_replays,
                verify_fallbacks: self.verify_graph_fallbacks,
                verify_invalidations: self.verify_graph_invalidations,
            },
        }
    }
}
