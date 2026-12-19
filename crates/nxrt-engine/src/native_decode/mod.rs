//! Native nxrt adapter for the engine's existing decode loop.

use crate::logits_batch::{LogitsBatch, LogitsRow};

use crate::config::{GenerateOptions, GenerateResult, GenerateTokenCallback, SessionId};
use crate::decode::DecodeBackend;
use crate::decode_loop::{DecodeLoopBackend, DecodeLoopState, PreparedPrompt};
use crate::logits::{ProcessorChain, TokenId};
use crate::pipeline::generation::GenerationRequest;
use crate::sampling::sample_greedy;
use anyhow::{Context, bail};
use nxrt_ir::{DataType, DeviceType, Dim, SymbolId};
use nxrt_metadata::{DecoderAbi, KvOwnership, SequenceInputKind};
use nxrt_model_io::Tokenizer;
use nxrt_session::{
    CaptureDeclineReport, DecodePrecision, DeviceAllocationCounts, DeviceBindingTransferStats,
    DeviceBuffer, DeviceGraphCaptureResult, DeviceIoBinding, DevicePreference, InferenceSession,
    Tensor,
};
use nxrt_tracer::{Args, TraceContext, capture_rejected};
use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

/// Build a per-owner provider around the decoder's funded host executor.
/// The placement may share immutable programs, never mutable decoder state.
pub trait HostPlacement: std::any::Any + std::fmt::Debug + Send + Sync {
    fn attach(
        &self,
        cpu: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    ) -> anyhow::Result<(
        Arc<dyn nxrt_ep_api::ExecutionProvider>,
        Box<dyn HostPlacementRun>,
    )>;
}

/// A placement whose lifetime includes every execution using its reservations.
pub trait HostPlacementRun: Send + Sync {
    /// Optional shared occupancy for placements combining concurrent rows.
    fn active_decoders(&self) -> Option<&std::sync::atomic::AtomicUsize> {
        None
    }
    /// Successful cross-worker dispatches performed by this owner.
    fn paired_dispatches(&self) -> usize {
        0
    }

    /// Admit selected regions after optimization, before the first forward.
    fn commit(
        &self,
        graph: &nxrt_ir::Graph,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<()>;
    /// Check the optimized graph before an adaptive trial. A Host route
    /// with no admitted work at this row count would only run fallback.
    fn has_prefill_work(&self, graph: &nxrt_ir::Graph, rows: NonZeroUsize) -> anyhow::Result<bool>;
    /// Freeze the primary owner's placement for independently loaded workers.
    fn worker_policy(&self) -> Arc<dyn HostPlacement>;
}

mod backend;
mod cpu;
pub(crate) use cpu::NativeCpuVerifyTail;
#[cfg(all(test, unix))]
pub(crate) use state_bindings::fixed_slot_tests::compact_hybrid_verify_fixture;
#[cfg(all(test, target_os = "macos"))]
pub(crate) use state_bindings::fixed_slot_tests::compact_retained_verify_fixture;
mod csa;
mod cuda;
mod cuda_policy;
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) use cuda::fail_cuda_fixed_completion;
mod device_sampler;
mod external_kv;
pub(crate) use external_kv::ExternalKvLoop;
pub use external_kv::{NativeDecodeExtent, NativeExternalKvDecoder};
mod hidden;
mod io;
mod shared_state_pool;
pub(crate) mod split_prefill;
pub use split_prefill::{HostPrefill, PrefillCost, PrefillLoad, PrefillParticipant};
mod slot_batch;
#[cfg(test)]
mod state_binding_tests;
mod state_bindings;
pub(crate) use state_bindings::{
    FixedKvAccess, FixedStageSeed, fixed_kv_access, fixed_multi_slot_partition, fixed_stage_seeds,
};
mod tiered_prefix;
mod verify_traces;
use hidden::NativeConditioningOutputs;
pub(crate) use slot_batch::NativeSlotState;
mod fixed_capacity_import;
mod kv_commit;
mod load;
mod paged_gqa;
mod parameter_bindings;
mod prefix_window;
mod request_bindings;
pub(crate) mod resident;
pub(crate) mod sequence_state;
pub mod static_kv_dual;
pub use fixed_capacity_import::FixedCapacityHostDecoder;
pub(crate) use parameter_bindings::{
    NativeLowRankFactors, NativeParameterResolver, NativeParameterTarget,
};
pub(crate) use request_bindings::NativeParameterBindingCheckpoint;
pub use request_bindings::{
    NativeConditioningIdentity, NativeRequestBindingScope, NativeRequestBindings,
    NativeRequestInputValues,
};
pub use static_kv_dual::{
    StaticKvDualGraphConfig, StaticKvDualGraphDecoder, StaticKvDualStats, StaticKvModelSource,
};
pub(crate) mod node_state;
pub(crate) use node_state::NativeNodeState;
mod past_state;
use past_state::{NativePastMap, PendingPastMap};
mod snapshot_descriptors;
mod state_file;
mod stream_cursor;
pub(crate) use state_file::NativePastPortableLayout;
pub use state_file::NativeStateFileLimits;
pub(crate) use stream_cursor::{NativeGenerationCursor, NativeQuantumContinuation};
mod tensor;
pub use csa::{
    CompressedStateLoadRefusal, CompressedStateTensorPhase, CompressedStateTransitionRefusal,
    compressed_state_map_lookups,
};
pub(crate) use tensor::host_tensors_for_session;
#[cfg(feature = "native-cuda")]
pub(crate) use tensor::recurrent_state_bytes_from_graph;
pub(crate) use tensor::{StochasticVerifyOutcome, sample_slice_f32, verify_draft_stochastic_f32};
#[cfg(test)]
mod hidden_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::state_coupled_hybrid_decoder;

#[cfg(all(test, feature = "native-cuda"))]
mod leverb_phase0_probe;

pub(crate) use backend::{NativeLoopAdapter, NativeLoopState};
use cpu::DecodeCpuKvState;
use cpu::*;
use cuda::DecodeCudaState;
use cuda::*;
pub use cuda::{CudaGraphDebugStats, CudaKvDebugStats, RaggedLogitsStep};

#[cfg(feature = "native-cuda")]
pub(crate) fn configured_cuda_kv_max_len() -> anyhow::Result<Option<usize>> {
    cuda::cuda_kv_max_len_from_env()
}
use io::*;
pub(crate) use load::NativeDecodeLoadOptions;
pub use load::{NativeDecodeMetadataRefusal, native_cuda_provider_construction_attempts};
pub use paged_gqa::{
    GQA_PRESENT_ALLOCATIONS, PagedGqaConfig, flat_gqa_decode_step, gqa_present_allocations,
    paged_gqa_decode_step,
};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use tensor::*;

/// Counter proving the incremental-prefill fast path fires.
/// Process-global count of decode steps that took the Inc3c captured
/// per-step-input branch (as opposed to the eager owned branch). This is a test
/// instrumentation seam only: it lets a parity test prove *non-tautologically*
/// that enabling the flag genuinely routes the `inputs_embeds`/routed decode
/// step through the captured graph path instead of silently declining to eager.
/// The captured and eager branches are distinct functions, so a non-zero delta
/// here after a run with the flag on — and a zero delta with it off — is direct
/// evidence the intended path executed.
pub static NATIVE_DECODER_CAPTURED_STEP_INPUT_DECODES: AtomicU64 = AtomicU64::new(0);
pub static NATIVE_SESSION_INCREMENTAL_PREFILL_TEST_HITS: AtomicU64 = AtomicU64::new(0);

/// Device requested for a native decode session.
///
/// Defined outside this module so ungated code can name it; re-exported here so
/// every existing `native_decode::NativeDecodeDevice` path still resolves.
pub use crate::native_decode_device::NativeDecodeDevice;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NativeDecodeCudaOptions {
    pub kv_max_len: Option<usize>,
    pub metadata_max_len: Option<usize>,
    pub graph_capture: Option<bool>,
    pub weight_offload_enabled: Option<bool>,
    /// Whether live weight offload runs on the **stable virtual address** VMM
    /// paging path (issue #716). When `Some(true)`, every retained weight is
    /// served from a reserved-once device VA whose physical granules are
    /// mapped/unmapped underneath, so a captured CUDA graph that baked a weight
    /// pointer stays valid across evict→repage — which is what lets whole-step
    /// graph capture stay ON while offload is active. `Some(false)`/`None` means
    /// the pointer-unstable `alloc_raw`/`free_raw` path, so offload keeps forcing
    /// capture OFF as before.
    pub weight_offload_stable_va: Option<bool>,

    /// Persistent decode batch extent, i.e. how many sequences one fused forward
    /// advances (#750). `None` defers to `ONNX_GENAI_NATIVE_DECODE_BATCH`, which
    /// itself defaults to `1`.
    ///
    /// This exists so batch-N can be *requested* rather than only enabled by an
    /// environment variable: `--max-batch N` on the server is a supported option
    /// that failed at startup because the capability was derived from a session
    /// nobody had asked to build in batch shape (#1064). An explicit value wins
    /// over the environment, so a caller who asks for a batch extent gets it or
    /// gets an error, never a silent 1.
    pub decode_batch: Option<usize>,
}

/// Stateful decoder-with-past adapter over the pure-Rust native runtime.
pub struct NativeDecodeSession {
    program_context: Option<crate::native_model_source::NativeExecutorContext>,
    target_verification: nxrt_metadata::TargetVerification,
    physical_output_origin: Arc<()>,
    cpu_owner_isolation: bool,
    semantic_payload_scope: Option<crate::ProcessorAllocationScope>,
    shared_state_allocator:
        Option<Arc<nxrt_ep_api::abi::shared_tensor::PluginSharedTensorAllocator>>,
    shared_state_pool: Option<shared_state_pool::Pool>,
    shared_prefix_outputs: bool,
    device_sampler: Option<device_sampler::DeviceLogitsSampler>,
    prefill_progress: Option<crate::decode_loop::PrefillProgressScope>,
    kv_dirty_rows: usize,
    /// Explicit multi-slot interleaved continuous batch capacity requested on
    /// non-CUDA (CPU / Drift Metal / hybrid) decoders via `--max-batch N` /
    /// `EngineConfig.native_decode_batch`.
    requested_slot_batch: usize,
    session: InferenceSession,
    // Release reservations after the session and its bound programs.
    pub(crate) placement_run: Option<Box<dyn HostPlacementRun>>,
    prefill_worker: Option<Box<split_prefill::Worker>>,
    pub(crate) prefill_load: Option<Arc<PrefillParticipant>>,
    pub(crate) fixed_pipeline: Option<Box<crate::engine::fixed_stage::OnlinePipeline>>,
    resident_plan: Option<resident::ResidentPlan>,
    pub(crate) state_identity: Option<[u8; 32]>,
    // Pre-optimization identity, independent of EP-specific graph rewrites.
    pub(crate) fixed_prefix_identity: Option<[u8; 32]>,
    step_inputs: Vec<NativeStepInputBinding>,
    request_bindings: Option<NativeRequestBindings>,
    // These ports are factory-created alongside this exact lowered graph.
    // Their names alone never grant public routed-input override permission.
    parameter_inputs: Vec<nxrt_ir::parameter_overlay::ParameterInputLayout>,
    conditioning_identity: Option<NativeConditioningIdentity>,
    exact_source_ports: Vec<String>,
    logits: String,
    hidden_output: Option<String>,
    conditioning_outputs: Arc<[String]>,
    kv_inputs: Vec<String>,
    present_to_past: HashMap<String, String>,
    state_bindings: state_bindings::NativeStateBindings,
    compact_gqa: Vec<paged_gqa::CompactGqaBinding>,
    prefix_window: Option<prefix_window::Binding>,
    fixed_attention_context: Option<usize>,
    /// Resolved CSA/HCA record transitions whose growth axis is a
    /// backend-owned compressed-record cursor, not the token count.
    ///
    /// A growable KV cache present output has its sequence axis equal to the
    /// running token length (`past_len + tokens`), which the CPU decode path
    /// asserts to catch a mis-bound cache. A CompressedSparseAttention record
    /// buffer (`compressed_kv`, `index_key`) instead grows by roughly
    /// `tokens / compression_ratio` records — a cursor the op owns and the ABI
    /// declares is not inferable from the token count. These sets are classified
    /// from the canonical [`nxrt_metadata::StatePortRole`] and
    /// [`nxrt_metadata::StateGroupProperties`] at load time (never from
    /// tensor shape).
    ///
    /// The plan owns one descriptor per property-typed input→output transition
    /// plus name indexes. Runtime validation, accounting, state reporting, and
    /// operation refusals all consume this same authority.
    compressed_state: csa::CompressedStatePlan,
    compressed_state_stats: CompressedStatePathStats,
    past: NativePastMap,
    cuda: Option<DecodeCudaState>,
    cpu_kv: Option<DecodeCpuKvState>,
    cpu_step_cache: cpu::CpuStepInputCache,
    trace: TraceContext,
    pub(crate) current_len: usize,
    last_conditioning: Option<NativeConditioningOutputs>,
    /// Bounded step-state traces captured during the most recent `2 <= S <= 12`
    /// verify forward for zero-replay partial acceptance rollback.
    last_verify_traces: Option<verify_traces::VerifyStepTraces>,
    /// Last committed row of `mtp_hidden_state` (`[streams * hidden]`) for GGUF MTP / DMTP.
    last_mtp_hidden: Option<Vec<f32>>,
    /// All committed rows `(row_count, flat_f32)` of `mtp_hidden_state` from the
    /// most recent prefill or verify forward (used to sync MTP sidecar KV).
    last_mtp_hidden_rows: Option<(usize, Vec<f32>)>,
    /// Last committed prefix rows `(row_count, flat_f32)` of `hidden_tap_features`
    /// for DFlash2 / DMTP / EAGLE-3.
    last_tap_features: Option<(usize, Vec<f32>)>,
    /// Cumulative zero-replay verify commits (diagnostic counter for tests & benchmarks).
    verify_trace_commits: u64,
    uses_decode_pool: bool,
    has_plugin_fused: bool,
    has_sparse_indexed_attention: bool,
    #[cfg(target_os = "macos")]
    retained_host_kv_allocator: Option<nxrt_session::HostTensorAllocator>,
    /// Coordinate rank of the `position_ids` input, derived from the graph's
    /// declared physical shape (`1` = conventional `[1, S]`; `N > 1` = multi-axis
    /// mrope `[N, 1, S]`). All position tensors this session builds honor it, so
    /// a rank-3 mrope decoder gets rank-3 coordinates while a rank-2 decoder is
    /// byte-identical to before.
    position_rank: usize,
    position_dtype: DataType,
    /// Inc-1b PR-2 decode-inline plan state. Graph-property gated: the sibling
    /// is built (and single-token decode steps routed to it) automatically iff
    /// the model's decode graph has an inlineable single-trip (extent==1)
    /// recurrent `Scan` that `inline_single_trip_scan_bodies` can lower. For a
    /// model with no such `Scan` this latches `Disabled` and every decode step
    /// uses today's Scan child-session executor unchanged (no sibling built).
    decode_inline: DecodeInlineState,
    /// Prompt tokens per prefill forward, from
    /// `model.runtime_configurable.chunked_prefill.chunk_size`.
    ///
    /// A prefill forward's activations scale with the number of tokens in it,
    /// while decode's do not. Feeding a whole prompt in one forward therefore
    /// makes peak device memory a function of prompt length: measured on a 30B
    /// INT4 model, a 469-token prompt peaked at 38 GiB and a 2757-token prompt
    /// at 72 GiB, which is the combined mapped ceiling on an 80 GiB card, after
    /// which unrelated requests began failing (#1362). Chunking bounds that peak
    /// at a constant independent of prompt length.
    ///
    /// The flat ORT pipeline has honored this metadata since it was introduced;
    /// this backend did not, so a model that declared `chunk_size` got chunked
    /// prefill on one backend and not the other. `None` preserves the old
    /// whole-prompt behaviour for models that declare nothing.
    prefill_chunk_size: Option<NonZeroUsize>,
    /// Optional interactive plugin/Metal prefill chunk cap applied only when
    /// `prefill_chunk_size` is `None` and clamped against long-context scratch
    /// caps so model metadata and 1M-context safety bounds are never bypassed.
    interactive_prefill_chunk_cap: Option<NonZeroUsize>,
    /// Whether this decoder's multi-row forwards may be padded on the query
    /// axis. Cleared the first time a padded forward comes back with fewer
    /// logits rows than it was given query rows: such a graph reduces the query
    /// axis internally, so its rows cannot be mapped back to input positions and
    /// padding would silently answer with a padded row.
    prefill_query_padding: bool,
    #[cfg(test)]
    fail_next_reset: bool,
    #[cfg(test)]
    panic_next_reset: bool,
    #[cfg(test)]
    fail_past_restores: usize,
    #[cfg(test)]
    panic_past_restores: bool,
    #[cfg(test)]
    fail_rewind_after: Option<usize>,
    // Last: imported maps/conditioning and executor backing release before grants.
    snapshot_funding: Option<NativeSnapshotFundingOwner>,
    #[cfg(feature = "native-cuda")]
    cuda_owner_recipe: Option<load::CudaOwnerLoadRecipe>,
    #[cfg(feature = "native-cuda")]
    cuda_owner_leases: Option<crate::engine::memory_plan::CudaOwnerLeases>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeStateOperation {
    Snapshot,
    Restore,
    Rollback,
    Rewind,
    Fork,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeStateOperationRefusal {
    pub operation: NativeStateOperation,
    pub target_len: Option<usize>,
    pub state_inputs: Vec<String>,
}

impl std::fmt::Display for NativeStateOperationRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let operation = match self.operation {
            NativeStateOperation::Snapshot => "snapshot",
            NativeStateOperation::Restore => "restore",
            NativeStateOperation::Rollback => "rollback",
            NativeStateOperation::Rewind => "rewind",
            NativeStateOperation::Fork => "fork",
        };
        write!(
            formatter,
            "native compressed-attention state does not support {operation}"
        )?;
        if let Some(target) = self.target_len {
            write!(formatter, " to token length {target}")?;
        }
        write!(
            formatter,
            ": record cursors and partial compressor carries cannot be reconstructed at an \
             arbitrary token boundary; reset to zero is supported. State inputs: {:?}",
            self.state_inputs
        )
    }
}

impl std::error::Error for NativeStateOperationRefusal {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedRecordStateInfo {
    pub group: String,
    pub layer: usize,
    pub role: nxrt_metadata::StatePortRole,
    pub input: String,
    pub ratio: nxrt_metadata::CompressionRatio,
    pub dtype: DataType,
    pub batch: usize,
    pub records: usize,
    pub record_width_bytes: usize,
}

/// Deterministic process-local accounting for the host compressed-state path.
///
/// Each committed record output is one executor-allocated host tensor replacing
/// the corresponding past binding. The root PR deliberately exposes these
/// counts rather than implying device residency: a future device loader must
/// drive both fields to zero during warmed decode and use the session's device
/// allocation/transfer/synchronization counters for its positive proof.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompressedStatePathStats {
    /// Canonical compressed-state manifest plans admitted at setup. This is one
    /// for an enabled plan and zero when compressed state is absent.
    pub manifest_lookups: u64,
    /// External state-source opens. The v1.8 native loader accepts no path/URI
    /// source, so supported plans keep this at zero.
    pub source_opens: u64,
    /// External state-source read operations.
    pub source_reads: u64,
    /// External state-source bytes read.
    pub source_bytes_read: u64,
    /// External state-source memory mappings.
    pub source_mmaps: u64,
    /// Hash-map probes made against the enabled compressed-state transition
    /// index. A disabled plan owns no index, so this remains exactly zero.
    pub state_map_lookups: u64,
    /// Successful typed record/carry contract validations.
    pub transitions_validated: u64,
    /// Host tensors allocated for compressed-state outputs.
    pub host_output_allocations: u64,
    /// Logical compressed-state output bytes materialized on the host.
    pub host_output_bytes: u64,
    /// Device allocations owned exclusively by compressed-state handling.
    pub device_allocations: u64,
    /// One-time device zero-fill operations used to initialize governed state.
    pub device_zero_fills: u64,
    /// Bytes initialized by one-time governed-state device zero fills.
    pub device_zero_fill_bytes: u64,
    /// Host-to-device copies requested by compressed-state handling.
    pub host_to_device_copies: u64,
    /// Device-to-host copies requested by compressed-state handling.
    pub device_to_host_copies: u64,
    /// Device-to-device copies requested by compressed-state handling.
    pub device_to_device_copies: u64,
    /// Host-visible device synchronizations requested by compressed-state handling.
    pub synchronizations: u64,
    /// Device events recorded solely for compressed-state setup or decode.
    pub device_events: u64,
    /// Compressed-state telemetry updates.
    pub telemetry_updates: u64,
    /// Metadata clones performed solely to serve compressed-state handling.
    pub metadata_clones: u64,
    /// Environment-variable reads performed solely to configure compressed state.
    pub environment_reads: u64,
}

#[derive(Clone, Copy)]
pub(crate) enum NativeSnapshotPurpose {
    Independent,
    InstallationUndo,
}

/// Deep-copy of host-owned native state at a prefix or transaction boundary.
///
/// Host-native state includes the `past` tensor map and optional in-place CPU
/// KV bindings. The snapshot retains both, together with hidden conditioning,
/// so restoring a boundary restores executable state rather than just lengths.
/// Its input-conditioning identity follows that complete state. An active
/// request must match it; otherwise a later conditioned forward must bind its
/// own matching input owners before reuse. The snapshot does not retain those
/// potentially large input payloads merely to keep an address-based cache key.
pub(crate) struct NativePastSnapshot {
    node_states: Vec<node_state::NativeNodeState>,
    past: NativePastMap,
    len: usize,
    bytes: u64,
    last_conditioning: Option<NativeConditioningOutputs>,
    cpu_kv: Option<cpu::CpuKvSnapshot>,
    conditioning_identity: Option<NativeConditioningIdentity>,
    snapshot_descriptors: NativeSnapshotDescriptors,
    // Last: every parsed descriptor and payload owner precedes its grants.
    snapshot_funding: Option<NativeSnapshotFundingOwner>,
}

/// Complete same-decoder historical boundary. Its immutable Host past shares
/// the original map, tensor and funding owners; mutable CPU bindings and typed
/// kernel/RNG state remain independently captured. Only this factory can select
/// shared capture, and restoration still validates the complete state contract.
pub(crate) struct NativeReplayBoundary {
    state: NativePastSnapshot,
    // Inline references are funded by the complete enclosing anchor's actual
    // sizeof difference; both retain their original owner, not a new payload.
    physical_origin: Arc<()>,
    loaded_identity: Option<[u8; 32]>,
}
impl NativeReplayBoundary {
    pub(crate) fn state(&self) -> &NativePastSnapshot {
        &self.state
    }
    pub(crate) fn copied_reservation_bytes(&self) -> anyhow::Result<u64> {
        let shared = self.state.past.values().try_fold(0_u64, |sum, tensor| {
            sum.checked_add(u64::try_from(tensor.as_bytes().len())?)
                .context("Native replay shared past byte count overflows")
        })?;
        self.state
            .reservation_bytes()?
            .checked_sub(shared)
            .context("Native replay shared past exceeds its complete legacy payload inventory")
    }
}

#[derive(Clone)]
enum NativeSnapshotDescriptors {
    Intrinsic(Arc<crate::ProcessorExternalAdmission>),
    Imported { _funding: Arc<NativeReadFunding> },
}
impl NativeSnapshotDescriptors {
    fn bytes(&self) -> u64 {
        match self {
            Self::Intrinsic(owner) => owner.bytes(),
            Self::Imported { .. } => 0,
        }
    }
}

pub(crate) struct NativeReadFunding {
    publication: crate::native_file_publication::NativeFileReadLease,
    // This mandatory read-container allowance is not a replaceable capture quota.
    _container: Arc<nxrt_memory_governor::MemoryLease>,
    _canonical_metadata: Option<Arc<nxrt_memory_governor::MemoryLease>>,
    _generated_metadata: Option<Arc<nxrt_memory_governor::MemoryLease>>,
    _parsed_metadata: Arc<nxrt_memory_governor::MemoryLease>,
}
pub(crate) struct NativeSnapshotFunding {
    _legacy_snapshot_quota: Option<Arc<nxrt_memory_governor::MemoryLease>>,
    // Shared imported backing keeps this single original read owner, never an
    // operation-history chain. Further read-quota reconciliation is explicit.
    _read: Option<Arc<NativeReadFunding>>,
}

/// Shared lifetime for the major snapshot lease and original imported backing.
/// Small Arc/wrapper overhead needs no separate capacity token.
#[derive(Clone)]
pub(crate) struct NativeSnapshotFundingOwner {
    backing: Arc<NativeSnapshotFunding>,
}
impl std::ops::Deref for NativeSnapshotFundingOwner {
    type Target = NativeSnapshotFunding;
    fn deref(&self) -> &Self::Target {
        &self.backing
    }
}
impl NativeSnapshotFundingOwner {
    fn imported(read: Arc<NativeReadFunding>) -> Self {
        Self {
            backing: Arc::new(NativeSnapshotFunding {
                _legacy_snapshot_quota: None,
                _read: Some(read),
            }),
        }
    }
}

impl NativePastSnapshot {
    /// Keep the major capture lease with the shared snapshot funding owner.
    pub(crate) fn retain_snapshot_lease(&mut self, lease: nxrt_memory_governor::MemoryLease) {
        let read = self
            .snapshot_funding
            .as_ref()
            .and_then(|funding| funding._read.clone());
        self.snapshot_funding = Some(NativeSnapshotFundingOwner {
            backing: Arc::new(NativeSnapshotFunding {
                _legacy_snapshot_quota: Some(Arc::new(lease)),
                _read: read,
            }),
        });
    }

    pub(crate) fn tensor_state_entries(&self) -> usize {
        self.past.len() + self.cpu_kv.as_ref().map_or(0, |state| state.entries.len())
    }
    pub(crate) fn semantic_state_entries(&self) -> usize {
        self.node_states.len()
    }
    pub(crate) fn hidden_state_elements(&self) -> usize {
        self.last_conditioning
            .as_ref()
            .map_or(0, |hidden| hidden.values().len())
    }
    pub(crate) fn conditioning_identity(&self) -> Option<NativeConditioningIdentity> {
        self.conditioning_identity
    }
    #[cfg(test)]
    pub(crate) fn host_contents(
        &self,
    ) -> std::collections::BTreeMap<String, (Vec<usize>, DataType, Vec<u8>)> {
        self.past
            .iter()
            .map(|(name, tensor)| {
                (
                    name.clone(),
                    (
                        tensor.shape.clone(),
                        tensor.dtype,
                        tensor.as_bytes().to_vec(),
                    ),
                )
            })
            .collect()
    }
    #[cfg(test)]
    pub(crate) fn semantic_contents(&self) -> Vec<(String, Vec<u8>)> {
        self.node_states
            .iter()
            .map(|state| (state.schema.clone(), state.payload.to_vec()))
            .collect()
    }
    #[cfg(test)]
    pub(crate) fn cpu_kv_snapshot(&self) -> Option<&cpu::CpuKvSnapshot> {
        self.cpu_kv.as_ref()
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
    /// Per-capsule payload plus its newly copied intrinsic descriptor owner.
    /// Shared imported metadata/legacy quotas are not unique process RSS.
    pub(crate) fn retained_bytes(&self) -> anyhow::Result<u64> {
        let past_descriptors = self.past.descriptor_bytes()?;
        self.bytes
            .checked_add(self.snapshot_descriptors.bytes())
            .and_then(|bytes| bytes.checked_add(past_descriptors))
            .context("Native retained payload/descriptor bytes overflow; reduce the retained state")
    }
    pub(crate) fn reservation_bytes(&self) -> anyhow::Result<u64> {
        let semantic = self.node_states.iter().try_fold(0_u64, |sum, state| {
            sum.checked_add(u64::try_from(state.payload.len())?)
                .context("Native semantic payload byte accounting overflow")
        })?;
        self.bytes
            .checked_sub(semantic)
            .context("Native semantic payload exceeds complete retained snapshot bytes")
    }
}

/// Pre-draft snapshot of native state that cannot be prefix-sliced.
///
/// Unlike [`NativePastSnapshot`] (which clones the whole host past for prefix
/// caching), this captures only destructive recurrent/conv bindings plus typed
/// compressed-attention record/carry groups. Dense KV remains prefix-sliceable.
/// Exactly one of `host` (host tensors keyed by past-input name) or
/// `device_scratch` (owned device bindings staged into scratch) indicates where the
/// captured state lives, depending on which decode backend produced it.
/// `len` is the committed length the snapshot was taken at, asserted against the
/// commit's `base_len`. Its conditioning must match both the materialized dense
/// KV and any active input scope: unlike a complete snapshot, partial carries
/// cannot establish a different conditioning context by themselves.
pub(crate) struct RecurrentStateSnapshot {
    len: usize,
    conditioning_identity: Option<NativeConditioningIdentity>,
    host: Option<NativePastMap>,
    /// Fixed zero-seeded KV tensors left exclusively owned in `self.past`
    /// during speculative verify so fixed KV keeps aliasing in place instead
    /// of copying out-of-place. On rollback, dirty rows past the committed
    /// boundary are zeroed in place.
    in_place_kv: Vec<(String, usize)>,
    /// CUDA fixed-state bindings staged by device→device copies. The snapshot
    /// owns the allocations and their exact providers, so dropping the handle
    /// submits every allocation to provider-fenced deferred release.
    device_scratch: Option<CudaFixedStateSnapshot>,
}

pub(crate) struct NativeCudaSessionBoundary {
    snapshot: RecurrentStateSnapshot,
    conditioning: NativeConditioningCheckpoint,
}

impl NativeCudaSessionBoundary {
    pub(crate) fn len(&self) -> usize {
        self.snapshot.len
    }
}

/// Exact logical owner of one materialized native decoder generation.
///
/// Session ids are never reused within an engine, while `generation` advances
/// when reset keeps the same public id but starts a clean conversation. The
/// pair prevents a stale snapshot or poison record from authorizing a later
/// generation of the same logical session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NativeLogicalStateIdentity {
    pub(crate) session_id: SessionId,
    pub(crate) generation: u64,
}

impl RecurrentStateSnapshot {
    #[cfg(test)]
    pub(crate) fn committed_len(&self) -> usize {
        self.len
    }
}

/// Opaque public handle wrapping a [`RecurrentStateSnapshot`], returned by
/// [`NativeDecodeSession::snapshot_recurrent_state_public`] so out-of-crate
/// diagnostics can restore recurrent/conv state around an eager verify forward
/// without exposing the snapshot internals.
pub struct NativeRecurrentSnapshot(RecurrentStateSnapshot);

#[derive(Debug)]
struct NativeStateRestoreTransactionError {
    primary: anyhow::Error,
    undo: Vec<anyhow::Error>,
}

impl std::fmt::Display for NativeStateRestoreTransactionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "native state rollback failed: {}", self.primary)?;
        if !self.undo.is_empty() {
            write!(formatter, "; restoring the pre-attempt state also failed")?;
            for (index, error) in self.undo.iter().enumerate() {
                write!(formatter, " [undo {index}: {error}]")?;
            }
            write!(
                formatter,
                "; the session is poisoned and refuses further dispatch"
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for NativeStateRestoreTransactionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.primary.as_ref())
    }
}

#[cfg(test)]
thread_local! {
    static HOST_FIXED_RESTORE_FAILURE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct HostFixedRestoreFailureGuard;

#[cfg(test)]
impl Drop for HostFixedRestoreFailureGuard {
    fn drop(&mut self) {
        HOST_FIXED_RESTORE_FAILURE.set(None);
    }
}

#[cfg(test)]
fn fail_host_fixed_restore_at(index: usize) -> HostFixedRestoreFailureGuard {
    HOST_FIXED_RESTORE_FAILURE.set(Some(index));
    HostFixedRestoreFailureGuard
}

fn check_host_fixed_restore_stage(index: usize, name: &str) -> anyhow::Result<()> {
    #[cfg(test)]
    if HOST_FIXED_RESTORE_FAILURE.get() == Some(index) {
        bail!("injected host fixed-state restore failure at slot {index} ('{name}')");
    }
    let _ = (index, name);
    Ok(())
}

/// State of the Inc-1b PR-2 decode-specialized inlined-body plan for a session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DecodeInlineState {
    /// Not yet probed (the sibling build is lazy, at first decode step).
    Untried,
    /// The model has no single-trip-eligible `Scan` (a dense / non-hybrid
    /// decoder): use the main (Scan child-session) executor for every step.
    Disabled,
    /// A decode-inline sibling executor is built; route single-token decode
    /// steps to it (extent≠1 steps still fall back to the main executor).
    Enabled,
}

/// Pure decision for whether a decode step routes to the decode-inline sibling
/// exec (Inc-1b PR-2/PR-3). Encapsulates guard #2: the decode-inline plan is a
/// single-iteration (scan-axis extent 1) specialization, so it is used only for
/// a single-token step and only when a sibling was actually built; every
/// multi-token (extent≠1) step falls back to the main Scan executor.
///
/// `has_eager_step_inputs` is the PR-3 scope-lock (Harry #588 rec #4): a decoder
/// with `inputs_embeds`/routed ports is never routed to the sibling regardless of
/// state/readiness/token-count, because those per-step ports are served by the
/// eager/captured step-input paths, not the token fast path the sibling
/// specializes. This keeps the author's stated scope locked by construction.
fn route_decode_inline_decision(
    state: DecodeInlineState,
    sibling_ready: bool,
    token_count: usize,
    has_eager_step_inputs: bool,
) -> bool {
    !has_eager_step_inputs
        && state == DecodeInlineState::Enabled
        && sibling_ready
        && token_count == 1
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NativeStepInputSource {
    TokenIds,
    InputsEmbeds,
    AttentionMask,
    PositionIds,
    LogitsIndices,
    ValidTokens,
    Routed,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct NativeStepInputBinding {
    name: String,
    source: NativeStepInputSource,
    has_default: bool,
}

impl NativeDecodeSession {
    /// Load a decoder-with-past ONNX model on the requested native device.
    pub fn load(path: impl AsRef<Path>, device: NativeDecodeDevice) -> anyhow::Result<Self> {
        Self::load_with_cuda_options(path, device, NativeDecodeCudaOptions::default())
    }
}

impl NativeDecodeSession {
    pub(crate) fn is_cpu_executor(&self) -> bool {
        self.cpu_owner_isolation && self.session.device_id().device_type == DeviceType::Cpu
    }

    pub(crate) fn physical_output_origin(&self) -> &Arc<()> {
        &self.physical_output_origin
    }

    pub(crate) fn logits_output_name(&self) -> &str {
        &self.logits
    }
    /// Immutable graph actually compiled by the selected Native provider.
    /// Inspect fusion and placement before forwarding inputs without exposing
    /// mutable executor or weight ownership.
    pub fn compiled_graph(&self) -> &nxrt_ir::Graph {
        self.session.graph()
    }

    pub(crate) fn inference_session(&self) -> &InferenceSession {
        &self.session
    }

    pub(crate) fn bind_logical_state(
        &mut self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<()> {
        if let Some(cuda) = &mut self.cuda {
            cuda.bind_logical_state(identity)?;
        }
        Ok(())
    }

    pub(crate) fn ensure_logical_state(
        &self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<()> {
        if let Some(cuda) = &self.cuda {
            cuda.ensure_logical_state(identity)?;
        }
        Ok(())
    }

    pub(crate) fn ensure_logical_state_owner(
        &self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<()> {
        if let Some(cuda) = &self.cuda {
            cuda.ensure_logical_state_owner(identity)?;
        }
        Ok(())
    }

    pub(crate) fn owns_logical_state(&self, identity: NativeLogicalStateIdentity) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|cuda| cuda.owns_logical_state(identity))
    }

    #[cfg(test)]
    pub(crate) fn fail_past_restores_for_test(&mut self, count: usize) {
        self.fail_past_restores = count;
        self.panic_past_restores = false;
    }

    #[cfg(test)]
    pub(crate) fn panic_past_restores_for_test(&mut self, count: usize) {
        self.fail_past_restores = count;
        self.panic_past_restores = true;
    }

    #[cfg(test)]
    pub(crate) fn fail_next_reset_for_test(&mut self) {
        self.fail_next_reset = true;
        self.panic_next_reset = false;
    }

    #[cfg(test)]
    pub(crate) fn panic_next_reset_for_test(&mut self) {
        self.fail_next_reset = true;
        self.panic_next_reset = true;
    }

    #[cfg(test)]
    pub(crate) fn fail_rewind_after_for_test(&mut self, successful_rewinds: usize) {
        self.fail_rewind_after = Some(successful_rewinds);
    }

    #[cfg(test)]
    fn check_rewind_failure_for_test(&mut self) -> anyhow::Result<()> {
        if let Some(remaining) = self.fail_rewind_after.as_mut() {
            if *remaining == 0 {
                self.fail_rewind_after = None;
                bail!("injected native decoder rewind failure");
            }
            *remaining -= 1;
        }
        Ok(())
    }

    pub fn current_len(&self) -> usize {
        self.current_len
    }

    /// Actual graph-visible compressed-record extents currently carried by the
    /// CPU session. Empty before the first step or for a decoder without
    /// compressed-attention state.
    pub fn compressed_record_state(&self) -> anyhow::Result<Vec<CompressedRecordStateInfo>> {
        let mut state = Vec::with_capacity(self.compressed_state.len());
        for spec in self.compressed_state.records() {
            let Some(tensor) = self.past.get(&spec.input) else {
                continue;
            };
            let records = *tensor.shape.get(spec.sequence_axis).with_context(|| {
                format!(
                    "compressed state '{}' record axis {} is outside shape {:?}",
                    spec.input, spec.sequence_axis, tensor.shape
                )
            })?;
            state.push(CompressedRecordStateInfo {
                group: spec.group.clone(),
                layer: spec.layer,
                role: spec.role,
                input: spec.input.clone(),
                ratio: spec.ratio,
                dtype: tensor.dtype,
                batch: tensor.shape[0],
                records,
                record_width_bytes: spec.record_width_bytes,
            });
        }
        state.sort_by(|left, right| left.input.cmp(&right.input));
        Ok(state)
    }

    pub fn compressed_state_path_stats(&self) -> CompressedStatePathStats {
        CompressedStatePathStats {
            state_map_lookups: self.compressed_state.map_lookups(),
            ..self.compressed_state_stats
        }
    }

    pub fn kv_layer_count(&self) -> usize {
        let compressed_state_enabled = !self.compressed_state.is_empty();
        self.kv_inputs
            .iter()
            .filter(|name| !compressed_state_enabled || !self.compressed_state.contains_past(name))
            .filter(|name| {
                self.session
                    .inputs()
                    .iter()
                    .find(|meta| &meta.name == *name)
                    .is_some_and(|meta| !is_recurrent_state_shape(&meta.shape))
            })
            .count()
            / 2
    }

    /// Stage 2a (#750): run **one fused forward** over `token_ids.len()`
    /// independent single-token rows on the batch axis, with an **empty past**,
    /// returning one `[vocab]` logits row per batch row.
    ///
    /// This is the batch-N *input binding + fused forward* validated in isolation
    /// from the batched KV *layout* (stage 2b). Every row is a fresh length-1
    /// sequence at position 0: `input_ids [N,1]`, `attention_mask [N,1]`,
    /// `position_ids [N,1]` (or `[rank,N,1]` for multi-axis mrope) and empty
    /// `past_key_values.* [N, heads, 0, head_dim]`. Because the past is empty
    /// there is no KV row addressing to change, and the present-KV outputs are
    /// materialized and discarded. The rows are genuinely independent (no
    /// cross-row attention), so row `i` is byte-identical to a batch-1 forward of
    /// `token_ids[i]` — the guard `native_fused_batch_prefill_row_identical`
    /// asserts exactly this.
    ///
    /// The point being measured is **weight-streaming amortization**: the CUDA
    /// weight-offload residency is keyed purely by weight identity with no batch
    /// dimension, so this single forward pages each weight in at most once and
    /// emits `N` rows — `htod_bytes` is (near-)batch-invariant, so
    /// `htod_bytes / N` falls ~`1/N`.
    ///
    /// This is a stateless probe: it runs a plain eager `session.run` with owned
    /// inputs and does **not** touch the persistent decode state (`self.past`,
    /// `self.current_len`, the CUDA persistent bindings), so it never engages
    /// CUDA-graph capture (an eager forward is not captured) and leaves an
    /// in-progress decode untouched. Decoders with `inputs_embeds`/routed
    /// per-step ports are rejected — the probe only binds token ids.
    pub fn run_fused_batch_prefill(
        &mut self,
        token_ids: &[TokenId],
    ) -> anyhow::Result<LogitsBatch> {
        self.run_fused_batch_forward(token_ids, 0)
    }

    /// Stage 2b (#750): the stage 2a fused forward generalized to a **non-empty
    /// batched KV past** of `past_len` positions per row.
    ///
    /// Every row is a single new token at position `past_len` attending over
    /// `past_len` zero-seeded past-KV positions: `input_ids [N,1]`,
    /// `attention_mask [N, past_len + 1]` (all valid), `position_ids [N,1] =
    /// past_len` (or `[rank,N,1]` for mrope) and `past_key_values.* [N, heads,
    /// past_len, head_dim]`. Unlike stage 2a's empty past, this drives the ONNX
    /// attention **batch coupling across QKV / mask / past-KV** at `N > 1` with
    /// real past content — the coupling `persistent_state_shapes` pins to batch 1
    /// in the persistent decode path — and commits `N × past_len` of KV so the
    /// weight-residency reclaim under the elastic budget (#866) is observable as
    /// `htod_bytes_per_token` rising with `N` and `past_len`.
    ///
    /// Still a **stateless** probe: it never touches `self.past`,
    /// `self.current_len`, or the CUDA persistent bindings, so `cuda.rs` KV
    /// governance is untouched and CUDA-graph capture is not engaged (`past_len =
    /// 0` is byte-identical to [`run_fused_batch_prefill`]). Row `i` is
    /// byte-identical to a batch-1 forward of `token_ids[i]` at the same
    /// `past_len` (the rows are independent; zero past is identical per row).
    pub fn run_fused_batch_forward(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<LogitsBatch> {
        if token_ids.is_empty() {
            bail!("run_fused_batch_forward requires at least one token");
        }
        self.check_fixed_attention_context(past_len, 1)?;
        let batch = token_ids.len();
        if self.has_eager_step_inputs() {
            bail!(
                "run_fused_batch_forward supports token-id decoders only; this decoder declares inputs_embeds/routed per-step ports"
            );
        }
        let token_input = self
            .step_input_name(NativeStepInputSource::TokenIds)
            .context("native decoder has no token input binding")?
            .to_owned();
        let mask_input = self
            .step_input_name(NativeStepInputSource::AttentionMask)
            .map(str::to_owned);
        let position_input = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned);

        let allocator = tensor::host_tensors_for_session(&self.session)?;
        let mut owned: Vec<(String, Tensor)> = Vec::with_capacity(3 + self.kv_inputs.len());
        owned.push((
            token_input,
            tensor::i64_tensor_with(&allocator, vec![batch, 1], |index| {
                i64::from(token_ids[index])
            })?,
        ));
        if let Some(mask) = mask_input {
            let mask_len = past_len
                .checked_add(1)
                .context("native batched attention-mask length overflow")?;
            owned.push((
                mask,
                tensor::i64_tensor_with(&allocator, vec![batch, mask_len], |_| 1)?,
            ));
        }
        if let Some(position) = position_input {
            let pos = i64::try_from(past_len).context("past_len exceeds i64 range")?;
            let shape = if self.position_rank <= 1 {
                vec![batch, 1]
            } else {
                vec![self.position_rank, batch, 1]
            };
            owned.push((
                position.clone(),
                tensor::position_tensor_with(
                    &allocator,
                    shape,
                    self.position_dtype,
                    &position,
                    pos,
                    pos,
                    |_| pos,
                )?,
            ));
        }
        // Length-`past_len` batched past for every KV / recurrent-state input,
        // batch axis = N.
        for name in &self.kv_inputs {
            let logical_len = if self.compressed_state.is_empty() {
                past_len
            } else {
                self.compressed_state
                    .record_for_past(name)
                    .map(|spec| past_len / spec.ratio.tokens_per_record())
                    .unwrap_or(past_len)
            };
            let tensor = make_past_input_tensor_batched(&self.session, name, batch, logical_len)?;
            owned.push((name.clone(), tensor));
        }

        let bindings = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect::<Vec<_>>();
        let outputs = match self.session.run(&bindings) {
            Ok(outputs) => outputs,
            Err(error) => {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                bail!("native fused batch forward failed{diagnosis}: {error}");
            }
        };
        let logits = self
            .session
            .outputs()
            .iter()
            .zip(outputs)
            .find(|(meta, _)| meta.name == self.logits)
            .map(|(_, tensor)| tensor)
            .with_context(|| format!("native decoder omitted logits output '{}'", self.logits))?;
        let rows = tensor::extract_owned_batch_row_logits(
            logits,
            batch,
            &tensor::host_tensors_for_session(&self.session)?,
        )?;
        if rows.iter().flatten().any(|value| !value.is_finite()) {
            bail!("native fused batch forward produced non-finite logits");
        }
        Ok(rows)
    }

    pub(crate) fn supports_past_snapshots(&self) -> bool {
        // A complete host capture contains the declared record cursors and
        // partial carries too. It restores a saved boundary, not an arbitrary
        // prefix inferred from a token count.
        self.cuda.is_none() && !self.has_resident_plan()
    }

    pub(crate) fn capture_cuda_turn_checkpoint(
        &mut self,
    ) -> anyhow::Result<Option<RecurrentStateSnapshot>> {
        let Some(cuda) = self.cuda.as_mut() else {
            return Ok(None);
        };
        Ok(Some(RecurrentStateSnapshot {
            len: self.current_len,
            conditioning_identity: self.conditioning_identity,
            host: None,
            in_place_kv: Vec::new(),
            device_scratch: Some(cuda.snapshot_fixed_states_device()?),
        }))
    }

    pub(crate) fn capture_cuda_session_boundary(
        &mut self,
        identity: NativeLogicalStateIdentity,
    ) -> anyhow::Result<NativeCudaSessionBoundary> {
        self.ensure_logical_state(identity)?;
        anyhow::ensure!(
            !self.has_semantic_node_state()?,
            "independent CUDA checkpoints do not own semantic node state; use a host checkpoint or a CUDA decoder without mutable node participants"
        );
        let cuda = self
            .cuda
            .as_ref()
            .context("CUDA checkpoint requires native CUDA bindings")?;
        Ok(NativeCudaSessionBoundary {
            snapshot: RecurrentStateSnapshot {
                len: self.current_len,
                conditioning_identity: self.conditioning_identity,
                host: None,
                in_place_kv: Vec::new(),
                device_scratch: Some(cuda.snapshot_complete_device_state(self.current_len)?),
            },
            conditioning: self.capture_conditioning_checkpoint(),
        })
    }

    pub(crate) fn restore_cuda_session_boundary(
        &mut self,
        identity: NativeLogicalStateIdentity,
        boundary: &NativeCudaSessionBoundary,
    ) -> anyhow::Result<()> {
        self.ensure_logical_state(identity)?;
        self.restore_cuda_turn_checkpoint(&boundary.snapshot, boundary.conditioning.clone())
    }

    pub(crate) fn cuda_state_restore_poisoned(&self) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|cuda| cuda.state_restore_poisoned())
    }

    pub(crate) fn restore_cuda_turn_checkpoint(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
        conditioning: NativeConditioningCheckpoint,
    ) -> anyhow::Result<()> {
        self.validate_conditioning_checkpoint(&conditioning)?;
        self.restore_state_snapshot_at(snapshot, snapshot.len)?;
        self.last_conditioning = conditioning.outputs;
        Ok(())
    }

    fn recurrent_past_names(&self) -> HashSet<String> {
        self.state_bindings.replacements().cloned().collect()
    }

    fn compressed_state_refusal(
        &self,
        operation: NativeStateOperation,
        target_len: Option<usize>,
    ) -> Option<anyhow::Error> {
        if self.compressed_state.is_empty() {
            return None;
        }
        let mut state_inputs = self
            .compressed_state
            .state_past_names()
            .cloned()
            .collect::<Vec<_>>();
        state_inputs.sort();
        Some(anyhow::Error::new(NativeStateOperationRefusal {
            operation,
            target_len,
            state_inputs,
        }))
    }

    /// Check whether a state operation is supported by every declared state
    /// group before attempting it. Unsupported compressed-record operations
    /// return [`NativeStateOperationRefusal`], which callers may downcast.
    pub fn ensure_state_operation_supported(
        &self,
        operation: NativeStateOperation,
        target_len: Option<usize>,
    ) -> anyhow::Result<()> {
        if operation == NativeStateOperation::Rewind && target_len == Some(0) {
            return Ok(());
        }
        if let Some(error) = self.compressed_state_refusal(operation, target_len) {
            return Err(error);
        }
        Ok(())
    }

    pub(crate) fn has_recurrent_state(&self) -> bool {
        !self.recurrent_past_names().is_empty() || !self.compressed_state.is_empty()
    }

    /// True when the decoder has destructive recurrent/sparse state beyond
    /// zero-seeded fixed-capacity attention KV (which supports O(1) in-place
    /// tail-zeroing via `rewind_in_place_fixed_kv`).
    pub(crate) fn has_non_kv_recurrent_state(&self) -> bool {
        !self.compressed_state.is_empty()
            || self.state_bindings.replacements().any(|name| {
                !self.state_bindings.get(name).is_some_and(|binding| {
                    binding.single_slot_alias
                        && binding.multi_slot_alias_producer.is_some()
                        && binding.is_zero_seed()
                })
            })
    }

    pub(crate) fn past_snapshot_bytes(&mut self) -> anyhow::Result<u64> {
        self.past.require_host_completion()?;
        let node_bytes = self.node_state_payload_bytes()?;
        let past = self.past.values().try_fold(node_bytes, |sum, tensor| {
            sum.checked_add(u64::try_from(tensor.as_bytes().len())?)
                .context("native state snapshot byte count overflow")
        })?;
        let past = past
            .checked_add(
                self.cpu_kv
                    .as_ref()
                    .map_or(Ok(0), DecodeCpuKvState::snapshot_bytes)?,
            )
            .context("native in-place KV snapshot byte count overflow")?;
        let hidden = self
            .last_conditioning
            .as_ref()
            .map_or(Ok(0), NativeConditioningOutputs::bytes)?;
        past.checked_add(hidden)
            .context("native complete state snapshot byte count overflow")
    }

    /// Legacy non-semantic buffers/metadata still require the outer snapshot
    /// lease; each semantic codec payload already owns its exact scope grant.
    pub(crate) fn snapshot_reservation_bytes(&mut self) -> anyhow::Result<u64> {
        self.past_snapshot_bytes()?
            .checked_sub(self.node_state_payload_bytes()?)
            .context("Native semantic payload exceeds complete snapshot bytes; reload this decoder")
    }
    pub(crate) fn empty_past_snapshot(&mut self) -> anyhow::Result<NativePastSnapshot> {
        anyhow::ensure!(
            self.supports_past_snapshots(),
            "empty Native snapshots require host-owned state"
        );
        let mut descriptors = self.admit_snapshot_descriptors(true)?;
        let cpu_kv = self
            .cpu_kv
            .as_ref()
            .map(|cpu| -> anyhow::Result<_> {
                let mut entries = Vec::new();
                entries
                    .try_reserve_exact(cpu.state_layout().count())
                    .context(
                        "reserve admitted empty Native CPU KV entry descriptors before copying",
                    )?;
                for (pair, shape, dtype) in cpu.state_layout() {
                    let blocks = shape[0]
                        .checked_mul(shape[1])
                        .context("empty CPU KV snapshot block count overflow")?;
                    let mut shape = shape.to_vec();
                    shape[2] = 0;
                    entries.push(cpu::CpuKvSnapshotEntry {
                        pair: pair.clone(),
                        shape,
                        dtype,
                        rows: cpu::CpuKvSnapshotRows::new(
                            &self.session.host_tensor_allocator()?,
                            blocks,
                            0,
                        )?,
                    });
                }
                Ok(cpu::CpuKvSnapshot {
                    logical_len: 0,
                    entries,
                })
            })
            .transpose()?;
        let node_states = self.capture_initial_node_states()?;
        let bytes = self.initial_node_state_payload_bytes()?;
        descriptors.audit_parts(&node_states, node_states.capacity(), cpu_kv.as_ref())?;
        let snapshot = NativePastSnapshot {
            node_states,
            past: NativePastMap::empty(),
            len: 0,
            bytes,
            last_conditioning: None,
            cpu_kv,
            conditioning_identity: self.conditioning_identity,
            snapshot_funding: None,
            snapshot_descriptors: NativeSnapshotDescriptors::Intrinsic(descriptors.into_owner()),
        };
        Ok(snapshot)
    }

    fn uses_shared_outputs(&self) -> bool {
        (self.has_plugin_fused || self.shared_prefix_outputs)
            && self.shared_state_allocator.is_some()
    }

    /// Allocate this Host prefill session's replacement outputs in the
    /// decoder's CPU-accessible plugin allocator. Ownership stays with the
    /// prefill session until a successful prefix transfer.
    pub fn share_fixed_prefix_outputs_with(&mut self, decoder: &Self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.fixed_prefix_identity.is_some()
                && self.fixed_prefix_identity == decoder.fixed_prefix_identity
                && self.fixed_attention_context.is_some()
                && self.fixed_attention_context == decoder.fixed_attention_context
                && self.session.device_id().device_type == nxrt_ir::DeviceType::Cpu
                && !self.has_plugin_fused
                && self.shared_state_allocator.is_none()
                && self.semantic_payload_scope.is_some()
                && self.current_len == 0
                && decoder.current_len == 0,
            "shared prefix outputs require a fresh Host prefill and matching fixed-attention decoder"
        );
        let allocator = decoder
            .shared_state_allocator
            .as_ref()
            .filter(|a| a.is_host_accessible())
            .context("decode plugin must provide a Host-accessible shared allocator")?;
        anyhow::ensure!(
            self.state_bindings.replacements().all(|name| self
                .state_bindings
                .get(name)
                .and_then(|state| state.shared_output_shape(0, allocator))
                .is_some()),
            "shared allocator cannot represent all fixed prefix outputs"
        );
        self.shared_state_allocator = Some(allocator.clone());
        self.shared_prefix_outputs = true;
        Ok(())
    }

    /// Transfer a committed, unpadded fixed-attention prefix into a reset
    /// decoder of the same imported program. Both sessions retain their own
    /// executors. Tensor buffers and allocation credits travel together.
    pub fn transfer_fixed_prefix_to(&mut self, next: &mut Self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.fixed_prefix_identity.is_some()
                && self.fixed_prefix_identity == next.fixed_prefix_identity
                && self.fixed_attention_context.is_some()
                && self.fixed_attention_context == next.fixed_attention_context
                && self.present_to_past == next.present_to_past
                && self.conditioning_outputs == next.conditioning_outputs,
            "prefix handoff requires identical fixed-attention programs, weights, ports and capacity"
        );
        anyhow::ensure!(
            self.current_len > 0 && next.current_len == 0,
            "prefix handoff requires a nonempty source and a reset destination"
        );
        if self.shared_prefix_outputs {
            anyhow::ensure!(
                self.shared_state_allocator
                    .as_ref()
                    .zip(next.shared_state_allocator.as_ref())
                    .is_some_and(|(source, destination)| Arc::ptr_eq(source, destination)),
                "transfer the prefix to the decoder that supplied its shared allocator"
            );
        }
        for session in [&mut *self, &mut *next] {
            session.session.ensure_original_host_arena()?;
            anyhow::ensure!(
                session.requested_slot_batch <= 1
                    && session.cuda.is_none()
                    && !session.has_resident_plan(),
                "prefix handoff requires single-sequence Host storage"
            );
            anyhow::ensure!(
                session.cpu_kv.is_none()
                    && session.compact_gqa.is_empty()
                    && session.prefix_window.is_none()
                    && session.compressed_state.is_empty(),
                "prefix handoff cannot move auxiliary KV. Use only invariant replacement ports"
            );
            anyhow::ensure!(
                session.parameter_inputs.is_empty()
                    && !session.has_request_static_inputs()
                    && session.conditioning_identity.is_none(),
                "prefix handoff requires token-only input without adapters or request bindings"
            );
            anyhow::ensure!(
                !session.has_semantic_node_state()?,
                "prefix handoff cannot transfer private node state. Retain the original decoder"
            );
            session.past.require_host_completion()?;
            anyhow::ensure!(
                !session.past.is_empty()
                    && session.past.len() == session.state_bindings.replacements().count()
                    && session.past.len() == session.present_to_past.len()
                    && session.past.has_exclusive_entries(),
                "prefix handoff requires exclusive fixed replacement state. Release snapshots first"
            );
            for name in session.state_bindings.replacements() {
                let binding = session
                    .state_bindings
                    .get(name)
                    .context("missing fixed state binding")?;
                let tensor = session
                    .past
                    .get(name)
                    .context("missing fixed state payload")?;
                anyhow::ensure!(
                    binding.is_zero_seed()
                        && tensor.dtype == binding.dtype()
                        && tensor.shape == binding.seed_shape()
                        && tensor.layout.is_contiguous(&tensor.shape)
                        && Arc::strong_count(tensor) == 1
                        && Arc::weak_count(tensor) == 0,
                    "prefix handoff requires an exclusive contiguous fixed KV tensor for {name}"
                );
            }
        }
        // No fallible operation after this point. Exchange the destination's
        // empty seed for the live prefix without retaining a second tensor Arc.
        std::mem::swap(&mut self.last_conditioning, &mut next.last_conditioning);
        std::mem::swap(&mut self.past, &mut next.past);
        std::mem::swap(&mut self.current_len, &mut next.current_len);
        std::mem::swap(&mut self.kv_dirty_rows, &mut next.kv_dirty_rows);
        Ok(())
    }

    pub(crate) fn snapshot_past(&mut self) -> anyhow::Result<NativePastSnapshot> {
        self.snapshot_past_with_purpose(NativeSnapshotPurpose::Independent)
    }
    pub(crate) fn capture_replay_boundary(&mut self) -> anyhow::Result<NativeReplayBoundary> {
        Ok(NativeReplayBoundary {
            state: self.snapshot_past_with_purpose(NativeSnapshotPurpose::InstallationUndo)?,
            physical_origin: Arc::clone(self.physical_output_origin()),
            loaded_identity: self.state_identity,
        })
    }

    /// Private installation retains immutable owners from this same borrowed
    /// decoder. The existing descriptor admission funds the complete snapshot
    /// header; no additional replay wrapper or unfunded capsule is created.
    pub(crate) fn snapshot_installation_undo(&mut self) -> anyhow::Result<NativePastSnapshot> {
        self.snapshot_past_with_purpose(NativeSnapshotPurpose::InstallationUndo)
    }
    pub(crate) fn installation_undo_reservation_bytes(&mut self) -> anyhow::Result<u64> {
        self.past.require_host_completion()?;
        let shared_past = self.past.values().try_fold(0u64, |sum, tensor| {
            sum.checked_add(u64::try_from(tensor.as_bytes().len())?)
                .context("private Native installation past payload count overflows")
        })?;
        self.snapshot_reservation_bytes()?.checked_sub(shared_past)
            .context("shared Native installation past exceeds the legacy non-semantic snapshot inventory")
    }
    fn snapshot_past_with_purpose(
        &mut self,
        purpose: NativeSnapshotPurpose,
    ) -> anyhow::Result<NativePastSnapshot> {
        if !self.supports_past_snapshots() {
            bail!(
                "complete native state snapshots require host-owned state; this decoder keeps state on the device"
            );
        }
        // Validate against borrowed factory metadata without temporary cloned
        // name sets before descriptor admission.
        let complete_recurrent = self
            .recurrent_past_names()
            .iter()
            .all(|name| self.past.contains_key(name));
        if self.current_len > 0 && !complete_recurrent {
            bail!("cannot snapshot recurrent prefix before all recurrent tensors are materialized");
        }
        let mut descriptors = self.admit_snapshot_descriptors(false)?;
        let bytes = self.past_snapshot_bytes()?;
        let allocator = self.session.host_tensor_allocator()?;
        let cpu_kv = self
            .cpu_kv
            .as_mut()
            .map(|cpu| cpu.snapshot(&allocator, purpose))
            .transpose()?;
        let past = match purpose {
            NativeSnapshotPurpose::Independent => self
                .past
                .clone_admitted(Some(self.semantic_payload_scope()?))?,
            NativeSnapshotPurpose::InstallationUndo => self.past.clone(),
        };
        let node_states = self.capture_node_states(purpose)?;
        descriptors.audit_parts(&node_states, node_states.capacity(), cpu_kv.as_ref())?;
        let snapshot = NativePastSnapshot {
            node_states,
            past,
            len: self.current_len,
            bytes,
            last_conditioning: self.last_conditioning.clone(),
            cpu_kv,
            conditioning_identity: self.conditioning_identity,
            snapshot_funding: self.snapshot_funding.clone(),
            snapshot_descriptors: NativeSnapshotDescriptors::Intrinsic(descriptors.into_owner()),
        };
        Ok(snapshot)
    }

    pub(crate) fn validate_past_snapshot(
        &mut self,
        snapshot: &NativePastSnapshot,
    ) -> anyhow::Result<()> {
        self.ensure_full_snapshot_context(snapshot.conditioning_identity)?;
        self.validate_past_snapshot_payload(snapshot)
    }
    fn validate_past_snapshot_payload(
        &mut self,
        snapshot: &NativePastSnapshot,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.supports_past_snapshots(),
            "complete native state snapshots require host-owned state; this decoder keeps state on the device"
        );
        self.validate_conditioning_snapshot(snapshot)?;
        for (name, tensor) in &snapshot.past {
            if let Some(binding) = self.state_bindings.get(name) {
                binding.validate_shape(name, tensor.dtype, &tensor.shape, snapshot.len)?;
            }
        }
        self.validate_node_states(&snapshot.node_states)?;
        match (self.cpu_kv.as_ref(), snapshot.cpu_kv.as_ref()) {
            (Some(state), Some(saved)) => {
                anyhow::ensure!(
                    saved.logical_len == snapshot.len,
                    "Native snapshot CPU cursor differs from its token prefix; restore an intact complete boundary"
                );
                state.validate_snapshot_layout(saved)?;
            }
            (None, None) => {}
            _ => bail!(
                "native state snapshot uses a different CPU KV storage mode; restore with the original decoder"
            ),
        }
        Ok(())
    }
    pub(crate) fn restore_past_snapshot(
        &mut self,
        snapshot: &NativePastSnapshot,
    ) -> anyhow::Result<()> {
        self.session.ensure_original_host_arena().context(
            "restore complete Native state only after its original Host arena has returned",
        )?;
        self.validate_past_snapshot(snapshot)?;
        let restored = snapshot
            .past
            .clone_admitted(Some(self.semantic_payload_scope()?))?;
        self.restore_cpu_snapshot(snapshot.cpu_kv.as_ref())?;
        self.restore_node_states(&snapshot.node_states)?;
        self.past = restored;
        self.current_len = snapshot.len;
        self.kv_dirty_rows = usize::MAX;
        self.last_conditioning = snapshot.last_conditioning.clone();
        self.conditioning_identity = snapshot.conditioning_identity;
        self.snapshot_funding = snapshot.snapshot_funding.clone();
        Ok(())
    }

    pub(crate) fn restore_replay_boundary(
        &mut self,
        boundary: &NativeReplayBoundary,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            boundary.loaded_identity == self.state_identity,
            "Native complete replay boundary belongs to another loaded decoder/provider; restore the original target owner before any CPU or kernel state writes"
        );
        self.restore_affine_host_snapshot(boundary.state(), &boundary.physical_origin)
    }

    pub(crate) fn restore_affine_host_snapshot(
        &mut self,
        snapshot: &NativePastSnapshot,
        origin: &Arc<()>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(origin, self.physical_output_origin()),
            "Native state belongs to another decoder/provider; restore on the original physical owner before any CPU or kernel state writes"
        );
        self.session.ensure_original_host_arena().context(
            "restore complete Native state only after its original Host arena has returned",
        )?;
        self.validate_past_snapshot(snapshot)?;
        self.restore_cpu_snapshot(snapshot.cpu_kv.as_ref())?;
        self.restore_node_states(&snapshot.node_states)?;
        self.past = snapshot.past.clone();
        self.current_len = snapshot.len;
        self.kv_dirty_rows = usize::MAX;
        self.last_conditioning = snapshot.last_conditioning.clone();
        self.conditioning_identity = snapshot.conditioning_identity;
        self.snapshot_funding = snapshot.snapshot_funding.clone();
        Ok(())
    }

    /// Restore a transaction-owned capture without allocating a second copy.
    pub(crate) fn restore_owned_past_snapshot(
        &mut self,
        snapshot: NativePastSnapshot,
    ) -> anyhow::Result<()> {
        self.ensure_full_snapshot_context(snapshot.conditioning_identity)?;
        self.restore_owned_past_snapshot_inner(snapshot)
    }

    pub(crate) fn restore_owned_turn_snapshot(
        &mut self,
        snapshot: NativePastSnapshot,
        authority: &crate::engine::NativeTurnOutputAuthority,
    ) -> anyhow::Result<()> {
        authority.ensure_rollback_native(self)?;
        self.restore_owned_past_snapshot_inner(snapshot)
    }

    fn restore_owned_past_snapshot_inner(
        &mut self,
        snapshot: NativePastSnapshot,
    ) -> anyhow::Result<()> {
        self.session.ensure_original_host_arena().context(
            "restore complete Native state only after its original Host arena has returned",
        )?;
        self.validate_past_snapshot_payload(&snapshot)?;
        self.restore_cpu_snapshot(snapshot.cpu_kv.as_ref())?;
        self.restore_node_states(&snapshot.node_states)?;
        #[cfg(test)]
        if self.fail_past_restores > 0 {
            self.fail_past_restores -= 1;
            assert!(
                !self.panic_past_restores,
                "injected native state restore panic after CPU KV writes"
            );
            bail!("injected native state restore failure after CPU KV writes");
        }
        self.past = snapshot.past;
        self.current_len = snapshot.len;
        self.kv_dirty_rows = usize::MAX;
        self.last_conditioning = snapshot.last_conditioning;
        self.conditioning_identity = snapshot.conditioning_identity;
        self.snapshot_funding = snapshot.snapshot_funding;
        Ok(())
    }

    fn restore_cpu_snapshot(
        &mut self,
        snapshot: Option<&cpu::CpuKvSnapshot>,
    ) -> anyhow::Result<()> {
        match (self.cpu_kv.as_mut(), snapshot) {
            (Some(state), Some(snapshot)) => {
                state.validate_snapshot_layout(snapshot)?;
                state.grow_to(&self.session, snapshot.logical_len, self.current_len)?;
                state.restore_snapshot(snapshot)
            }
            (None, None) => Ok(()),
            _ => bail!(
                "native state snapshot uses a different CPU KV storage mode; restore with the original decoder"
            ),
        }
    }

    /// A retained fixed KV version blocks the exclusive Host write loan in
    /// decode. Verification can replace the live tensor, but cannot mutate the
    /// saved version. Other recurrent records keep their snapshot contract.
    fn share_fixed_kv_snapshot(&self, name: &str) -> bool {
        self.state_bindings.get(name).is_some_and(|binding| {
            binding.single_slot_alias
                || matches!(
                    binding.verify_state,
                    state_bindings::VerifyState::CompactKv(..)
                )
        })
    }

    /// Snapshot native state that cannot be token-prefix-sliced as of the last
    /// committed token, so a speculative verify window or atomic turn can
    /// advance it and later restore the exact committed boundary. This includes
    /// recurrent/conv state and typed compressed-attention records/carries. See
    /// [`Self::commit_recurrent_state_to_accepted`].
    ///
    /// Host whole-replacement bindings come from the once-resolved canonical
    /// state update declarations; CUDA uses its fixed-state binding range.
    /// Growable attention KV remains prefix-sliceable. Fixed attention KV
    /// retains its immutable version alongside the recurrent snapshot.
    pub(crate) fn snapshot_recurrent_state(&mut self) -> anyhow::Result<RecurrentStateSnapshot> {
        self.past.require_host_completion()?;
        if self.cuda.is_none() && self.current_len == 0 && self.past.is_empty() {
            self.past = self.initial_replacement_map()?;
        }
        if !self.has_recurrent_state() {
            bail!("snapshot_recurrent_state requires a decoder that carries recurrent state");
        }
        let len = self.current_len;
        if let Some(checkpoint) = self.capture_cuda_turn_checkpoint()? {
            return Ok(checkpoint);
        }
        let mut snapshot_names = self.recurrent_past_names();
        if !self.compressed_state.is_empty() {
            snapshot_names.extend(self.compressed_state.state_past_names().cloned());
        }
        if let Some(cpu_kv) = &self.cpu_kv {
            for name in &snapshot_names {
                if cpu_kv.contains_past(name) {
                    bail!(
                        "recurrent-state snapshot cannot capture state '{name}' because it is bound inside the in-place cpu-kv cache; keep recurrent state in the host past map"
                    );
                }
            }
        }
        // When fixed zero-seeded KV tensors are exclusively owned on a plugin
        // session (e.g. Qwen4 Drift Metal), keep their Arcs exclusively in
        // `self.past` so verify aliases KV in place instead of copying ~320 MiB
        // out of place, and retain non-aliased recurrent states via zero-copy
        // Arc::clone (safe because non-aliased outputs are never mutated in
        // place and shared_state_pool recycles only when the last Arc drops).
        let can_in_place_kv = self.has_plugin_fused
            && !self.has_request_static_inputs()
            && !self.has_eager_step_inputs()
            && self.past.has_exclusive_entries()
            && self.kv_dirty_rows != usize::MAX;
        let mut in_place_kv = Vec::new();
        let mut retained_names = Vec::with_capacity(snapshot_names.len());
        for name in &snapshot_names {
            let tensor = self.past.get(name).with_context(|| {
                format!("state '{name}' is not materialized yet; snapshot it after a step")
            })?;
            let is_fixed_zero_kv = can_in_place_kv
                && self.state_bindings.get(name).is_some_and(|binding| {
                    binding.single_slot_alias
                        && binding.multi_slot_alias_producer.is_some()
                        && binding.is_zero_seed()
                        && tensor.dtype == binding.dtype()
                        && tensor.shape == binding.seed_shape()
                        && matches!(tensor.shape.as_slice(), &[1, _, _, _])
                        && tensor.layout.is_contiguous(&tensor.shape)
                        && Arc::strong_count(tensor) == 1
                        && Arc::weak_count(tensor) == 0
                });
            if is_fixed_zero_kv {
                in_place_kv.push((name.clone(), Arc::as_ptr(tensor) as usize));
            } else {
                retained_names.push(name.clone());
            }
        }
        let share_all_retained = !in_place_kv.is_empty();
        let mut host = PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            retained_names.iter().map(|name| {
                let tensor = &self.past[name];
                Ok((
                    name.as_str(),
                    tensor.shape.len(),
                    !(share_all_retained || self.share_fixed_kv_snapshot(name)),
                ))
            }),
        )?;
        for name in &retained_names {
            let tensor = &self.past[name];
            if share_all_retained || self.share_fixed_kv_snapshot(name) {
                host.insert_shared(name, Arc::clone(tensor));
            } else {
                host.insert_owned(name, tensor.try_clone()?, tensor.shape.len())?;
            }
        }
        let host = host.finish()?;
        Ok(RecurrentStateSnapshot {
            len,
            conditioning_identity: self.conditioning_identity,
            host: Some(host),
            in_place_kv,
            device_scratch: None,
        })
    }

    /// Restore the bindings carried by a previously captured
    /// [`RecurrentStateSnapshot`], leaving growable attention KV and the
    /// logical length untouched. Used by [`Self::commit_recurrent_state_to_accepted`] between
    /// the KV rewind and the accepted-token re-advance.
    pub(crate) fn restore_recurrent_state(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
    ) -> anyhow::Result<()> {
        self.ensure_partial_snapshot_context(snapshot.conditioning_identity)?;
        if let Some(device_scratch) = &snapshot.device_scratch {
            let cuda = self.cuda.as_mut().context(
                "recurrent snapshot targets the CUDA fixed-state bindings but this session has no CUDA state",
            )?;
            cuda.restore_fixed_states_device(device_scratch)?;
            return Ok(());
        }
        if !snapshot.in_place_kv.is_empty() {
            self.restore_in_place_recurrent_snapshot(snapshot, snapshot.len)?;
            self.last_verify_traces = None;
            return Ok(());
        }
        if let Some(host) = &snapshot.host {
            for name in host.keys() {
                anyhow::ensure!(
                    self.past.contains_key(name),
                    "native state '{name}' is not materialized; cannot restore snapshot"
                );
            }
            let mut restored = PendingPastMap::new(
                self.semantic_payload_scope.as_ref(),
                self.past.iter().map(|(name, tensor)| {
                    Ok((
                        name.as_str(),
                        tensor.shape.len(),
                        host.contains_key(name) && !self.share_fixed_kv_snapshot(name),
                    ))
                }),
            )?;
            for (name, tensor) in &self.past {
                if let Some(saved) = host.get(name) {
                    if self.share_fixed_kv_snapshot(name) {
                        restored.insert_shared(name, Arc::clone(saved));
                    } else {
                        restored.insert_owned(name, saved.try_clone()?, saved.shape.len())?;
                    }
                } else {
                    restored.insert_shared(name, Arc::clone(tensor));
                }
            }
            self.past = restored.finish()?;
            self.kv_dirty_rows = usize::MAX;
            return Ok(());
        }
        bail!("recurrent snapshot carried neither host nor device state");
    }

    fn stage_host_state_restore(
        &self,
        snapshot: &RecurrentStateSnapshot,
        target_len: usize,
    ) -> anyhow::Result<NativePastMap> {
        let host = snapshot
            .host
            .as_ref()
            .context("host state restore requires a host recurrent snapshot")?;
        if target_len > self.current_len {
            bail!(
                "cannot restore native state forward from {} to {target_len}",
                self.current_len
            );
        }
        let mut state_names = self.recurrent_past_names();
        if !self.compressed_state.is_empty() {
            state_names.extend(self.compressed_state.state_past_names().cloned());
        }
        let snapshot_names = host.keys().cloned().collect::<HashSet<_>>();
        if snapshot_names != state_names {
            let mut missing = state_names
                .difference(&snapshot_names)
                .cloned()
                .collect::<Vec<_>>();
            let mut extra = snapshot_names
                .difference(&state_names)
                .cloned()
                .collect::<Vec<_>>();
            missing.sort();
            extra.sort();
            bail!(
                "native state snapshot does not match the session's fixed-state bindings: \
                 missing {missing:?}, extra {extra:?}"
            );
        }

        let mut next = PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            self.past
                .iter()
                .filter(|(name, _)| target_len > 0 || state_names.contains(*name))
                .map(|(name, tensor)| {
                    Ok((
                        name.as_str(),
                        tensor.shape.len(),
                        !self.share_fixed_kv_snapshot(name),
                    ))
                }),
        )?;

        if target_len > 0 {
            let mut dense_names = self
                .past
                .keys()
                .filter(|name| !state_names.contains(*name))
                .cloned()
                .collect::<Vec<_>>();
            dense_names.sort();
            for name in dense_names {
                let tensor = &self.past[&name];
                let axis = self
                    .state_bindings
                    .get(&name)
                    .and_then(|binding| binding.sequence_axis)
                    .or_else(|| tensor.shape.len().checked_sub(2))
                    .with_context(|| {
                        format!("native append state '{name}' has no declared sequence axis")
                    })?;
                let tensor = prefix_slice(
                    &tensor::host_tensors_for_session(&self.session)?,
                    tensor,
                    axis,
                    target_len,
                )
                .with_context(|| format!("stage native KV tensor '{name}' for rollback"))?;
                let rank = tensor.shape.len();
                next.insert_owned(&name, tensor, rank)?;
            }
        }

        let mut fixed_names = state_names.into_iter().collect::<Vec<_>>();
        fixed_names.sort();
        for (index, name) in fixed_names.into_iter().enumerate() {
            check_host_fixed_restore_stage(index, &name)?;
            if !self.past.contains_key(&name) {
                bail!("native state '{name}' is not materialized; cannot restore snapshot");
            }
            if self.share_fixed_kv_snapshot(&name) {
                next.insert_shared(&name, Arc::clone(&host[&name]));
                continue;
            }
            let tensor = host[&name]
                .try_clone()
                .map_err(anyhow::Error::from)
                .with_context(|| {
                    format!("stage fixed native state '{name}' for atomic rollback")
                })?;
            let rank = tensor.shape.len();
            next.insert_owned(&name, tensor, rank)?;
        }
        next.finish()
    }

    /// Restore an exact transaction boundary while bypassing the public bare
    /// rewind refusal for non-prefix-sliceable state. The caller must hold the
    /// snapshot taken at `target_len`. Host dense KV and fixed state are built
    /// into one replacement map before publication. CUDA journals the current
    /// mask, lengths, and fixed bindings, then restores that journal on any
    /// failed device operation before returning the initiating error.
    pub(crate) fn restore_state_snapshot_at(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
        target_len: usize,
    ) -> anyhow::Result<()> {
        self.ensure_partial_snapshot_context(snapshot.conditioning_identity)?;
        if snapshot.len != target_len {
            bail!(
                "native state snapshot length {} does not match restore target {target_len}",
                snapshot.len
            );
        }
        if let Some(device_scratch) = &snapshot.device_scratch {
            let state = self.cuda.as_mut().context(
                "recurrent snapshot targets the CUDA fixed-state bindings but this session has no CUDA state",
            )?;
            let retain = state.retain_graph_on_rewind
                || (state.retain_decode_graph_across_spec && target_len != 0);
            if target_len == 0 {
                self.session.reset_verify_sibling_device_graph()?;
                state.reset_verify_graph_phase();
            }
            state.restore_fixed_states_and_rewind(
                device_scratch,
                target_len,
                &mut self.session,
                !retain,
            )?;
            self.current_len = target_len;
            return Ok(());
        }
        if !snapshot.in_place_kv.is_empty() {
            self.restore_in_place_recurrent_snapshot(snapshot, target_len)?;
            self.last_verify_traces = None;
            if target_len == 0 {
                self.last_conditioning = None;
                self.last_mtp_hidden = None;
                self.last_tap_features = None;
            }
            return Ok(());
        }
        let restored = self.stage_host_state_restore(snapshot, target_len)?;
        self.past = restored;
        self.current_len = target_len;
        self.kv_dirty_rows = usize::MAX;
        self.last_verify_traces = None;
        if target_len == 0 {
            self.last_conditioning = None;
            self.last_mtp_hidden = None;
            self.last_tap_features = None;
        }
        Ok(())
    }

    fn zero_in_place_kv_tail(
        entries: &mut HashMap<String, Arc<past_state::NativePastTensor>>,
        in_place_kv: &[(String, usize)],
        keep_len: usize,
        dirty_rows: usize,
    ) -> anyhow::Result<()> {
        for (name, expected_ptr) in in_place_kv {
            let owner = entries.get_mut(name).with_context(|| {
                format!("Native Host in-place verify rollback missing fixed KV '{name}'")
            })?;
            anyhow::ensure!(
                Arc::as_ptr(owner) as usize == *expected_ptr,
                "Native Host in-place KV '{name}' backing changed during verify"
            );
            let tensor = Arc::get_mut(owner)
                .and_then(past_state::NativePastTensor::ready_mut)
                .with_context(|| {
                    format!("Native Host in-place KV '{name}' is not exclusively writable")
                })?;
            anyhow::ensure!(
                matches!(tensor.shape.as_slice(), &[1, _, _, _])
                    && tensor.layout.is_contiguous(&tensor.shape)
                    && tensor.unique_host_bytes_mut().is_ok(),
                "Native Host in-place KV '{name}' lost contiguous writable storage"
            );
        }
        for (name, _) in in_place_kv {
            let tensor = Arc::get_mut(entries.get_mut(name).expect("validated"))
                .and_then(past_state::NativePastTensor::ready_mut)
                .expect("validated");
            let &[1, heads, capacity, width] = tensor.shape.as_slice() else {
                unreachable!("validated 4D fixed KV shape");
            };
            let elem_bytes = tensor.dtype.byte_size();
            let clear_end = dirty_rows.min(capacity);
            if clear_end > keep_len {
                let bytes = tensor.unique_host_bytes_mut().expect("validated");
                let row_bytes = width * elem_bytes;
                let head_bytes = capacity * row_bytes;
                let start_offset = keep_len * row_bytes;
                let span_bytes = (clear_end - keep_len) * row_bytes;
                for head in 0..heads {
                    let base = head * head_bytes + start_offset;
                    bytes[base..base + span_bytes].fill(0);
                }
            }
        }
        Ok(())
    }

    fn restore_in_place_recurrent_snapshot(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
        target_len: usize,
    ) -> anyhow::Result<()> {
        let host = snapshot
            .host
            .as_ref()
            .context("in-place recurrent restore requires retained host states")?;
        anyhow::ensure!(
            target_len <= self.current_len,
            "cannot restore native state forward from {} to {target_len}",
            self.current_len
        );
        let dirty_rows = self.kv_dirty_rows;
        let entries = self
            .past
            .exclusive_entries()
            .context("Native Host in-place verify rollback requires exclusive past entries")?;
        Self::zero_in_place_kv_tail(entries, &snapshot.in_place_kv, target_len, dirty_rows)?;
        for (name, saved) in host {
            anyhow::ensure!(
                entries.contains_key(name),
                "Native Host in-place verify rollback missing state '{name}'"
            );
            entries.insert(name.clone(), Arc::clone(saved));
        }
        self.current_len = target_len;
        self.kv_dirty_rows = target_len;
        Ok(())
    }

    /// Zero-replay partial-accept commit using bounded step-state traces captured
    /// by the preceding `2 <= S <= 12` verify forward. Writes every sliced state
    /// directly in place into `self.past`'s already-mapped, exclusively owned
    /// UMA buffers (zero Metal buffer reallocation, zero page-fault churn).
    fn try_commit_verify_traces(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
        base_len: usize,
        accepted_tokens: &[TokenId],
    ) -> anyhow::Result<bool> {
        let accepted = accepted_tokens.len();
        let Some(traces) = self.last_verify_traces.as_ref() else {
            tracing::warn!("try_commit_verify_traces declined: no last_verify_traces");
            return Ok(false);
        };
        if accepted == 0
            || accepted >= traces.rows
            || traces.base_len != base_len
            || !self.past.has_exclusive_entries()
        {
            tracing::warn!(
                accepted,
                trace_rows = traces.rows,
                trace_base = traces.base_len,
                base_len,
                exclusive = self.past.has_exclusive_entries(),
                "try_commit_verify_traces declined: boundary/exclusivity check"
            );
            return Ok(false);
        }
        let Some(host) = snapshot.host.as_ref() else {
            return Ok(false);
        };
        // Decline zero-replay if `self.past` carries any growable Append KV
        // binding outside `host` and `in_place_kv` (growable KV requires
        // prefix-slicing rather than in-place dirty-row zeroing).
        if self.past.len() != host.len() + snapshot.in_place_kv.len() {
            tracing::warn!(
                past_len = self.past.len(),
                host_len = host.len(),
                in_place_kv_len = snapshot.in_place_kv.len(),
                "try_commit_verify_traces declined: uncovered append KV bindings"
            );
            return Ok(false);
        }
        // Pre-validate every retained non-KV state has an exact trace rule AND
        // its live `self.past` slot is exclusively writable before mutating.
        for name in host.keys() {
            let Some((layer_idx, suffix)) = verify_traces::parse_hybrid_past_state(name) else {
                return Ok(false);
            };
            let has_trace = match suffix {
                "gdn_recurrent" => traces.gdn_trajectories.contains_key(&layer_idx),
                "gdn_conv" => traces.gdn_conv_ins.contains_key(&layer_idx),
                "ple_tokens" => true,
                "ple_conv" => traces.ple_conv_ins.contains_key(&layer_idx),
                "tail" => traces.qsa_tail_ins.contains_key(&layer_idx),
                "pooled" => host
                    .get(&format!("past_state.{layer_idx}.tail"))
                    .is_some_and(|t| matches!(t.shape.as_slice(), &[1, g, _] if g > 0)),
                _ => false,
            };
            if !has_trace {
                return Ok(false);
            }
            let Some(live) = self.past.get(name) else {
                return Ok(false);
            };
            if Arc::strong_count(live) != 1 || Arc::weak_count(live) != 0 {
                return Ok(false);
            }
        }

        // Compute small non-trajectory replacements (`gdn_conv`, `ple_tokens`,
        // `ple_conv`, `tail`) before touching `self.past`.
        let mut small_bytes: Vec<(String, Vec<u8>)> = Vec::new();
        let mut gdn_layers: Vec<(String, usize)> = Vec::new();
        let mut pooled_layers: Vec<(String, usize)> = Vec::new();
        for (name, base_owner) in host {
            let (layer_idx, suffix) =
                verify_traces::parse_hybrid_past_state(name).expect("pre-validated");
            match suffix {
                "gdn_recurrent" => {
                    gdn_layers.push((name.clone(), layer_idx));
                }
                "pooled" => {
                    let tail_name = format!("past_state.{layer_idx}.tail");
                    let group_size = host[&tail_name].shape[1];
                    pooled_layers.push((name.clone(), group_size));
                }
                "gdn_conv" => {
                    let t = verify_traces::slice_conv_history(
                        base_owner,
                        &traces.gdn_conv_ins[&layer_idx],
                        accepted,
                    )?;
                    small_bytes.push((name.clone(), t.try_as_host_bytes()?.to_vec()));
                }
                "ple_tokens" => {
                    let t = verify_traces::shift_ple_token_history(base_owner, accepted_tokens)?;
                    small_bytes.push((name.clone(), t.try_as_host_bytes()?.to_vec()));
                }
                "ple_conv" => {
                    let t = verify_traces::slice_conv_history(
                        base_owner,
                        &traces.ple_conv_ins[&layer_idx],
                        accepted,
                    )?;
                    small_bytes.push((name.clone(), t.try_as_host_bytes()?.to_vec()));
                }
                "tail" => {
                    let t = verify_traces::slice_qsa_tail(
                        base_owner,
                        &traces.qsa_tail_ins[&layer_idx],
                        base_len,
                        accepted,
                    )?;
                    small_bytes.push((name.clone(), t.try_as_host_bytes()?.to_vec()));
                }
                _ => unreachable!("pre-validated"),
            }
        }

        // Extract conditioning hidden row `accepted - 1` and prefix tap rows `0..accepted`.
        let next_mtp_hidden = traces
            .mtp_hidden
            .as_ref()
            .map(|t| verify_traces::extract_row_f32(t, accepted - 1))
            .transpose()?;
        let next_mtp_hidden_rows = traces
            .mtp_hidden
            .as_ref()
            .map(|t| verify_traces::extract_prefix_rows_f32(t, accepted))
            .transpose()?;
        let next_tap_features = traces
            .tap_features
            .as_ref()
            .map(|t| verify_traces::extract_prefix_rows_f32(t, accepted))
            .transpose()?;

        let verify_rows = traces.rows;
        let dirty_rows = self.kv_dirty_rows;
        let traces_owned = self.last_verify_traces.take().expect("checked");
        let entries = self
            .past
            .exclusive_entries()
            .context("verify trace commit requires exclusive past entries")?;
        if !snapshot.in_place_kv.is_empty() {
            Self::zero_in_place_kv_tail(
                entries,
                &snapshot.in_place_kv,
                base_len + accepted,
                dirty_rows,
            )?;
        }
        // Copy sliced GDN recurrent planes directly into existing UMA buffers.
        for (name, layer_idx) in gdn_layers {
            let dst = Arc::get_mut(entries.get_mut(&name).expect("pre-validated"))
                .and_then(past_state::NativePastTensor::ready_mut)
                .expect("pre-validated exclusive");
            verify_traces::copy_gdn_trajectory_step_into(
                &traces_owned.gdn_trajectories[&layer_idx],
                accepted - 1,
                dst,
            )?;
        }
        // Zero uncommitted QSA pooled groups directly in place.
        for (name, group_size) in pooled_layers {
            let dst = Arc::get_mut(entries.get_mut(&name).expect("pre-validated"))
                .and_then(past_state::NativePastTensor::ready_mut)
                .expect("pre-validated exclusive");
            verify_traces::zero_qsa_pooled_tail_in_place(
                dst,
                base_len,
                accepted,
                verify_rows,
                group_size,
            )?;
        }
        // Overwrite small conv/ple/tail UMA buffers directly in place.
        for (name, bytes) in small_bytes {
            let dst = Arc::get_mut(entries.get_mut(&name).expect("pre-validated"))
                .and_then(past_state::NativePastTensor::ready_mut)
                .expect("pre-validated exclusive");
            let dst_bytes = dst.unique_host_bytes_mut()?;
            anyhow::ensure!(
                dst_bytes.len() == bytes.len(),
                "in-place verify trace update size mismatch for '{name}': {} != {}",
                dst_bytes.len(),
                bytes.len()
            );
            dst_bytes.copy_from_slice(&bytes);
        }
        self.current_len = base_len + accepted;
        self.kv_dirty_rows = self.current_len;
        if let Some(h) = next_mtp_hidden {
            self.last_mtp_hidden = Some(h);
        }
        if let Some(rows) = next_mtp_hidden_rows {
            self.last_mtp_hidden_rows = Some(rows);
        }
        if let Some(t) = next_tap_features {
            self.last_tap_features = Some(t);
        }
        self.verify_trace_commits = self.verify_trace_commits.saturating_add(1);
        Ok(true)
    }

    pub(crate) fn has_verify_trajectories(&self) -> bool {
        self.session
            .outputs()
            .iter()
            .any(|o| verify_traces::is_verify_trace_output(&o.name))
    }

    pub(crate) fn last_mtp_hidden(&self) -> Option<&[f32]> {
        self.last_mtp_hidden.as_deref()
    }

    pub(crate) fn last_mtp_hidden_rows(&self) -> Option<(usize, &[f32])> {
        self.last_mtp_hidden_rows
            .as_ref()
            .map(|(rows, data)| (*rows, data.as_slice()))
    }

    #[allow(dead_code)] // Consumed by Phase 4/5 DFlash2 & EAGLE-3 proposers.
    pub(crate) fn last_tap_features(&self) -> Option<(usize, &[f32])> {
        self.last_tap_features
            .as_ref()
            .map(|(rows, data)| (*rows, data.as_slice()))
    }

    /// Rewind a fixed zero-seeded in-place KV session (such as the 1-layer Qwen4
    /// MTP sidecar) to `target_len` by zeroing dirty rows `[target_len .. dirty_rows]`
    /// in place while preserving `Arc::strong_count == 1`. Falls back to ordinary
    /// `rewind(target_len)` if the session does not use in-place fixed KV.
    pub(crate) fn rewind_in_place_fixed_kv(&mut self, target_len: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            target_len <= self.current_len,
            "cannot rewind fixed KV forward from {} to {target_len}",
            self.current_len
        );
        if target_len == self.current_len {
            return Ok(());
        }
        if self.cuda.is_none()
            && self.has_plugin_fused
            && self.past.has_exclusive_entries()
            && self.kv_dirty_rows != usize::MAX
        {
            let in_place_kv: Vec<(String, usize)> = self
                .past
                .iter()
                .filter_map(|(name, owner)| {
                    let is_fixed_zero = self.state_bindings.get(name).is_some_and(|binding| {
                        binding.single_slot_alias
                            && binding.multi_slot_alias_producer.is_some()
                            && binding.is_zero_seed()
                            && owner.dtype == binding.dtype()
                            && owner.shape == binding.seed_shape()
                            && matches!(owner.shape.as_slice(), &[1, _, _, _])
                            && owner.layout.is_contiguous(&owner.shape)
                            && Arc::strong_count(owner) == 1
                            && Arc::weak_count(owner) == 0
                    });
                    is_fixed_zero.then(|| (name.clone(), Arc::as_ptr(owner) as usize))
                })
                .collect();
            if !in_place_kv.is_empty() && in_place_kv.len() == self.past.len() {
                let dirty_rows = self.kv_dirty_rows;
                let entries = self
                    .past
                    .exclusive_entries()
                    .context("in-place fixed KV rewind requires exclusive past entries")?;
                Self::zero_in_place_kv_tail(entries, &in_place_kv, target_len, dirty_rows)?;
                self.current_len = target_len;
                self.kv_dirty_rows = target_len;
                return Ok(());
            }
        }
        self.rewind(target_len)
    }

    /// Always execute a greedy forward with explicit per-step activation inputs
    /// (such as `hidden_states` for GGUF MTP), returning the last-row argmax
    /// token without copying full vocabulary logits on Host/Plugin backends.
    pub(crate) fn decode_greedy_with_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<TokenId> {
        if let Some(cuda) = &self.cuda {
            cuda.ensure_state_restore_healthy()?;
        }
        if past_len != self.current_len {
            bail!(
                "native greedy step-input decode past length mismatch: caller supplied {past_len}, adapter holds {}",
                self.current_len
            );
        }
        if self.fixed_attention_context.is_some() {
            self.check_fixed_attention_context(
                past_len,
                self.invocation_sequence_rows(token_ids, step_inputs)?,
            )?;
        }
        if self.cuda.is_some() || self.cpu_kv.is_some() {
            let mut rows = self.decode_with_step_inputs(token_ids, past_len, step_inputs)?;
            let last = rows
                .pop()
                .context("decode_greedy_with_step_inputs produced no logits row")?;
            return Ok(sample_greedy(&last));
        }
        match self.decode_cpu(
            token_ids,
            past_len,
            true,
            step_inputs,
            cpu::NativeCpuForwardPurpose::Generation,
        )? {
            cpu::NativeCpuDecodeResult::Token(tok) => Ok(tok),
            cpu::NativeCpuDecodeResult::Logits(mut rows) => {
                let last = rows
                    .pop()
                    .context("decode_greedy_with_step_inputs produced no logits row")?;
                Ok(sample_greedy(&last))
            }
        }
    }

    pub(crate) fn has_mtp_hidden_output(&self) -> bool {
        self.session
            .outputs()
            .iter()
            .any(|o| o.name == verify_traces::MTP_HIDDEN_OUTPUT)
    }

    pub(crate) fn has_hidden_tap_output(&self) -> bool {
        self.session
            .outputs()
            .iter()
            .any(|o| o.name == verify_traces::HIDDEN_TAP_FEATURES_OUTPUT)
    }

    pub(crate) fn has_verify_trace_outputs(&self) -> bool {
        self.has_verify_trajectories()
    }

    pub(crate) fn clear_verify_traces(&mut self) {
        self.last_verify_traces = None;
    }

    pub(crate) fn verify_trace_commits(&self) -> u64 {
        self.verify_trace_commits
    }

    /// Commit the recurrent/conv state to exactly `accepted_tokens.len()` tokens
    /// past the snapshot boundary, the destructive-cache counterpart of the
    /// attention-KV prefix-slice rewind.
    ///
    /// When the decoder exports bounded verify step-state traces (`2 <= S <= 12`),
    /// partial acceptances slice every recurrent/conv/tail state directly to step
    /// `accepted - 1` with zero target replay forwards. Otherwise, falls back to
    /// snapshot restore + M=1 accepted-token replay.
    pub(crate) fn commit_recurrent_state_to_accepted(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
        base_len: usize,
        accepted_tokens: &[TokenId],
    ) -> anyhow::Result<()> {
        if snapshot.len != base_len {
            bail!(
                "recurrent snapshot length {} does not match commit base length {base_len}",
                snapshot.len
            );
        }
        if base_len > self.current_len {
            bail!(
                "cannot commit recurrent state forward from base {base_len} to current {}",
                self.current_len
            );
        }
        if !accepted_tokens.is_empty()
            && self.has_verify_trace_outputs()
            && self.try_commit_verify_traces(snapshot, base_len, accepted_tokens)?
        {
            return Ok(());
        }
        // Attention KV keeps the ordinary prefix-slice rewind (this skips the
        // recurrent/conv states, which have no sliceable history).
        self.restore_state_snapshot_at(snapshot, base_len)?;
        // Re-advance ONE token at a time (M=1) rather than a single M=num_accepted
        // batch. The recurrent/conv state advance is inherently sequential, so a
        // per-token replay is state-equivalent to a batched forward, but it keeps
        // the shared `Primary` decode executor pinned at the [1,1] shape: a
        // batched M=num_accepted forward would resize the Primary interior arena
        // to [1,num_accepted] and invalidate the captured M=1 decode graph every
        // spec step (Blocker B). Feeding single tokens matches the M=1 base decode
        // shape so the Primary graph stays valid and replays.
        for &token in accepted_tokens {
            let past_len = self.current_len;
            self.decode_argmax(&[token], past_len)?;
        }
        Ok(())
    }

    pub(crate) fn prefill_prefix(&mut self, tokens: &[TokenId]) -> anyhow::Result<()> {
        let _phase =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::Prompt);
        if tokens.is_empty() {
            return Ok(());
        }
        let past_len = self.current_len;
        self.decode_argmax(tokens, past_len)?
            .context("native prefix prefill produced no argmax token")?;
        Ok(())
    }

    /// Whether this session keeps its self-attention KV as plain host tensors
    /// that can be read out for paged present-KV mirroring and re-seeded from a
    /// materialized paged prefix (GAP-3 Inc-C).
    ///
    /// True only for the host-resident *growable* CPU path: the CUDA
    /// (device-resident) and in-place CPU-KV (`GroupQueryAttention` append)
    /// stores do not expose a host present tensor here, and f16 / non-rank-4
    /// caches would not round-trip losslessly through the f32 paged store — both
    /// are deferred to Inc-D. Every declared KV past input must be a rank-4 f32
    /// cache (`[1, num_kv_heads, seq, head_dim]`).
    ///
    /// Hybrid recurrent decoders (conv/recurrent `fixed_state` alongside
    /// attention KV) are excluded: prefix mirroring restores only attention KV,
    /// but their unmasked recurrent/conv state is not reconstructed from a reused
    /// prefix, so a mirrored continuation would run a fresh-zero recurrent state
    /// against a reused attention prefix and silently emit wrong logits (#695).
    /// Gating the mirror off forces a full recompute for these models — correct,
    /// if slower — until per-prefix recurrent-state restore lands.
    #[allow(dead_code)]
    pub(crate) fn supports_host_kv_mirror(&self) -> bool {
        if self.cuda.is_some()
            || self.cpu_kv.is_some()
            || !self.compact_gqa.is_empty()
            || self.prefix_window.is_some()
            || self.kv_inputs.is_empty()
            || self.has_recurrent_state()
        {
            return false;
        }
        self.kv_inputs.iter().all(|name| {
            self.session
                .inputs()
                .iter()
                .find(|meta| &meta.name == name)
                .is_some_and(|meta| meta.dtype == DataType::Float32 && meta.shape.len() == 4)
        })
    }

    /// Whether this session keeps its self-attention KV **device-resident** in
    /// rank-4 CUDA bindings that can be read out for paged present-KV mirroring
    /// and re-seeded from a materialized paged prefix — `f32` (GAP-3 Inc-D) or
    /// `f16` (GAP-3 Inc-D.1).
    ///
    /// This is the device-resident counterpart of
    /// [`supports_host_kv_mirror`](Self::supports_host_kv_mirror): it lifts the
    /// Inc-C gate for a native CUDA decoder whose present-KV lives in device
    /// buffers, landing that KV in the *same* host f32 paged store via the same
    /// `extract_present_token` / `append_token_kv` geometry (a mechanical device
    /// read-out, [`DecodeCudaState::read_present_kv`]). f16 caches are widened to
    /// f32 with the same `half` convert ORT uses (bit-exact round-trip); `bf16`,
    /// non-rank-4, and in-place / CPU-resident caches stay gated to the non-paged
    /// fallback — no silent-wrong paged run.
    ///
    /// Hybrid recurrent decoders (conv/recurrent `fixed_state` alongside
    /// attention KV) are excluded for the same reason as the host path
    /// ([`supports_host_kv_mirror`](Self::supports_host_kv_mirror)): device
    /// prefix reuse (`DecodeCudaState::seed_prefix`) restores only attention KV,
    /// while the recurrent/conv state is reconstructed only on a full
    /// `rewind(0)`, so a mirrored continuation runs a fresh-zero recurrent state
    /// against a reused attention prefix and silently emits wrong logits (#695).
    #[allow(dead_code)]
    pub(crate) fn supports_device_kv_mirror(&self) -> bool {
        if self.kv_inputs.is_empty() || self.has_recurrent_state() {
            return false;
        }
        self.cuda
            .as_ref()
            .is_some_and(DecodeCudaState::kv_bindings_paged_rank4)
    }

    /// The most recent step's accumulated present KV for one self-attention past
    /// input, as a host f32 buffer plus the shape whose row-major strides address
    /// it, or `None` before any step ran / when the past input is unknown.
    ///
    /// Unifies the host-growable path (GAP-3 Inc-C — the growable host cache the
    /// CPU decode path leaves in `self.past`, returned with its compact
    /// `[1, num_kv_heads, total_len, head_dim]` shape) and the device-resident
    /// path (GAP-3 Inc-D — the capacity-padded CUDA binding, returned with its
    /// physical `[1, num_kv_heads, max_len, head_dim]` shape). In both cases the
    /// caller slices out the freshly-decoded tokens with the same
    /// `extract_present_token` geometry the ORT decoder uses, so all three paths
    /// mirror byte-identical pages.
    #[allow(dead_code)]
    pub(crate) fn present_kv(
        &mut self,
        past_name: &str,
    ) -> anyhow::Result<Option<(Vec<f32>, Vec<usize>)>> {
        if let Some(cuda) = self.cuda.as_mut() {
            return cuda.read_present_kv(past_name);
        }
        Ok(self.host_present_kv(past_name))
    }

    /// The most recent step's accumulated present KV for one self-attention past
    /// input, as a host f32 buffer plus its `[1, num_kv_heads, total_len,
    /// head_dim]` shape, or `None` before any step ran. Reads the growable host
    /// cache the CPU decode path leaves in `self.past` keyed by the past-input
    /// name; the caller slices out the freshly-decoded tokens with the same
    /// `extract_present_token` geometry the ORT decoder uses.
    #[allow(dead_code)]
    pub(crate) fn host_present_kv(&self, past_name: &str) -> Option<(Vec<f32>, Vec<usize>)> {
        self.past
            .get(past_name)
            .map(|tensor| (tensor.to_vec_f32(), tensor.shape.clone()))
    }

    #[cfg(all(test, target_os = "macos", feature = "staged-kv-tail-test-probe"))]
    pub(crate) fn host_state_bytes_for_test(&self, name: &str) -> anyhow::Result<&[u8]> {
        Ok(self
            .past
            .get(name)
            .with_context(|| format!("test fixture has not materialized state '{name}'"))?
            .try_as_host_bytes()?)
    }

    /// Seed the growable host KV cache from a materialized paged prefix so a
    /// later request that shares a prompt prefix resumes without recomputing it.
    ///
    /// `entries` are `(past_input_name, row_major_f32, shape)` triples the caller
    /// built from the paged cache with the same `[1, num_kv_heads, seq, head_dim]`
    /// layout the ORT decoder injects (`kv_bridge::past_shape`), so native and
    /// ORT prefix reuse are byte-identical. Only valid on the host-growable path
    /// (`supports_host_kv_mirror`).
    #[allow(dead_code)]
    pub(crate) fn seed_growable_kv(
        &mut self,
        entries: Vec<(String, Vec<f32>, Vec<usize>)>,
        current_len: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.compact_gqa.is_empty() && self.prefix_window.is_none(),
            "dense prefix seeding cannot restore compact Native CPU GQA; restore an exact retained window or reset and replay"
        );
        if self.cuda.is_some() || self.cpu_kv.is_some() {
            bail!(
                "native paged prefix reuse requires the host-growable KV path; this session keeps \
                 KV device-resident or in-place (Inc-D)"
            );
        }
        let allocator = tensor::host_tensors_for_session(&self.session)?;
        let mut staged = PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            self.past
                .iter()
                .filter(|(name, _)| !entries.iter().any(|(new_name, _, _)| new_name == *name))
                .map(|(name, value)| Ok((name.as_str(), value.shape.len(), false)))
                .chain(
                    entries
                        .iter()
                        .map(|(name, _, shape)| Ok((name.as_str(), shape.len(), true))),
                ),
        )?;
        for (name, value) in &self.past {
            if !entries.iter().any(|(new_name, _, _)| new_name == name) {
                staged.insert_shared(name, Arc::clone(value));
            }
        }
        for (name, data, shape) in entries {
            let tensor = allocator
                .from_f32(&shape, &data)
                .with_context(|| format!("seed native paged prefix KV '{name}'"))?;
            staged.insert_owned(&name, tensor, shape.len())?;
        }
        self.past = staged.finish()?;
        self.current_len = current_len;
        self.kv_dirty_rows = usize::MAX;
        Ok(())
    }

    /// Seed a materialized paged prefix into this session's KV state, dispatching
    /// to the host-growable path (GAP-3 Inc-C) or the device-resident CUDA path
    /// (GAP-3 Inc-D) by how the session keeps its KV. `entries` carry the same
    /// compact `[1, num_kv_heads, seq, head_dim]` layout for both paths, so
    /// native (host or device) and ORT prefix reuse stay byte-identical.
    #[allow(dead_code)]
    pub(crate) fn seed_kv(
        &mut self,
        entries: Vec<(String, Vec<f32>, Vec<usize>)>,
        current_len: usize,
    ) -> anyhow::Result<()> {
        if self.cuda.is_some() {
            return self.seed_device_kv(entries, current_len);
        }
        self.seed_growable_kv(entries, current_len)
    }

    /// Device-resident counterpart of [`seed_growable_kv`](Self::seed_growable_kv):
    /// write the shared prefix into the CUDA KV bindings, advance the mask/KV
    /// logical length, and commit `current_len` so the next step appends after it
    /// (GAP-3 Inc-D). The `&mut self.session` / `&mut self.cuda` split borrow lets
    /// the device seed grow the KV bucket if the prefix exceeds the current
    /// capacity, exactly as a decode step would.
    #[allow(dead_code)]
    fn seed_device_kv(
        &mut self,
        entries: Vec<(String, Vec<f32>, Vec<usize>)>,
        current_len: usize,
    ) -> anyhow::Result<()> {
        let cuda = self
            .cuda
            .as_mut()
            .context("device paged prefix reuse requires a CUDA decode session")?;
        cuda.seed_prefix(&mut self.session, &entries, current_len)?;
        self.current_len = current_len;
        Ok(())
    }

    /// Build the per-step `position_ids` tensor for the half-open sequence range
    /// `[past_len, total_len)`, honoring the decoder's declared coordinate rank.
    ///
    /// A rank-1 (conventional) decoder yields `[1, S]`; a rank-N mrope decoder
    /// yields `[N, 1, S]` with every coordinate axis advancing linearly with the
    /// sequence position (the pure-text `linear_increment` continuation). The
    /// values use the same axis-major position formula as
    /// [`crate::decode::position_ids_from_starts`], written directly into admitted
    /// backing instead of first constructing an unowned payload vector.
    fn build_step_positions(&self, past_len: usize, total_len: usize) -> anyhow::Result<Tensor> {
        let input_len = total_len
            .checked_sub(past_len)
            .context("position range end precedes its start")?;
        let absolute_start = i64::try_from(past_len).context("position id exceeds i64 range")?;
        let last_offset =
            i64::try_from(input_len.saturating_sub(1)).context("position offset exceeds i64")?;
        absolute_start
            .checked_add(last_offset)
            .context("position id overflow")?;
        let dims = if self.position_rank == 1 {
            vec![1, input_len]
        } else {
            vec![self.position_rank, 1, input_len]
        };
        let name = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .unwrap_or("<position input>");
        tensor::position_tensor_with(
            &tensor::host_tensors_for_session(&self.session)?,
            dims,
            self.position_dtype,
            name,
            absolute_start,
            absolute_start + last_offset,
            |index| absolute_start + (index % input_len) as i64,
        )
    }

    /// Routed coordinates have the same shape contract as generated positions.
    /// Preserve actual values; only a checked integer-width conversion is allowed.
    fn build_routed_positions(&self, source: &Tensor, input_len: usize) -> anyhow::Result<Tensor> {
        let bytes = self.validate_routed_positions(source, input_len)?;
        if source.dtype == self.position_dtype {
            return tensor::copy_step_tensor(
                &tensor::host_tensors_for_session(&self.session)?,
                source,
            );
        }
        let name = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .unwrap_or("<position input>");
        let expected = source.shape.clone();
        let coordinate = |index: usize| -> i64 {
            if source.dtype == DataType::Int32 {
                i64::from(i32::from_le_bytes(
                    bytes[index * 4..index * 4 + 4]
                        .try_into()
                        .expect("validated tensor element"),
                ))
            } else {
                i64::from_le_bytes(
                    bytes[index * 8..index * 8 + 8]
                        .try_into()
                        .expect("validated tensor element"),
                )
            }
        };
        let count = nxrt_ir::checked_numel(&expected).with_context(|| {
            format!(
                "Native routed position input '{name}' shape {expected:?} element count overflows"
            )
        })?;
        // Scan the original backing before allocating conversion storage.
        let (mut lower, mut upper) = (0, 0);
        if count > 0 {
            lower = coordinate(0);
            upper = lower;
            for index in 1..count {
                let value = coordinate(index);
                lower = lower.min(value);
                upper = upper.max(value);
            }
        }
        tensor::position_tensor_with(
            &tensor::host_tensors_for_session(&self.session)?,
            expected,
            self.position_dtype,
            name,
            lower,
            upper,
            coordinate,
        )
    }

    fn validate_routed_positions<'a>(
        &self,
        source: &'a Tensor,
        input_len: usize,
    ) -> anyhow::Result<&'a [u8]> {
        let name = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .unwrap_or("<position input>");
        let expected = if self.position_rank == 1 {
            vec![1, input_len]
        } else {
            vec![self.position_rank, 1, input_len]
        };
        anyhow::ensure!(
            source.shape == expected
                && source.device().is_host_accessible()
                && source.layout.is_contiguous(&source.shape)
                && matches!(source.dtype, DataType::Int32 | DataType::Int64),
            "Native routed position input '{name}' has dtype {:?}, shape {:?}, device {:?}; require contiguous Host Int32/Int64 coordinates with shape {expected:?}",
            source.dtype,
            source.shape,
            source.device()
        );
        let bytes = source.try_as_host_bytes().with_context(||
            format!("read Native routed position input '{name}' {:?} shape {expected:?}; supply complete Host coordinate backing", source.dtype))?;
        let required_bytes = nxrt_ir::checked_expected_bytes(source.dtype, &expected)
            .with_context(|| format!("Native routed position input '{name}' {:?} shape {expected:?} byte extent overflows", source.dtype))?;
        anyhow::ensure!(
            bytes.len() == required_bytes,
            "Native routed position input '{name}' {:?} shape {expected:?} has {} payload bytes, required {required_bytes}; supply complete contiguous coordinate backing",
            source.dtype,
            bytes.len()
        );
        Ok(bytes)
    }

    /// Bind exactly the requested graph outputs before the first forward.
    /// Neither model family nor layer count determines this inventory.
    pub(crate) fn declare_conditioning_outputs(&mut self, names: &[String]) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.current_len == 0 && self.last_conditioning.is_none(),
            "Native conditioning bindings cannot change after a forward; declare target feature outputs before starting a session"
        );
        let mut bindings: Vec<String> = self.hidden_output.iter().cloned().collect();
        for (index, name) in names.iter().enumerate() {
            anyhow::ensure!(
                !name.is_empty() && !names[..index].contains(name),
                "Native conditioning output '{name}' is empty or duplicated; declare each target graph output once"
            );
            anyhow::ensure!(
                name != &self.logits && !self.present_to_past.contains_key(name),
                "Native conditioning output '{name}' overlaps logits or mutable state; declare an independent graph feature output"
            );
            let output = self.session.outputs().iter().find(|output| output.name == *name)
                .with_context(|| format!("Native conditioning output '{name}' is not a declared graph output; export it explicitly"))?;
            anyhow::ensure!(
                matches!(
                    output.dtype,
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16
                ),
                "Native conditioning output '{name}' has unsupported dtype {:?}; export floating features",
                output.dtype
            );
            if !bindings.contains(name) {
                bindings.push(name.clone());
            }
        }
        anyhow::ensure!(
            self.cuda.is_none() || bindings.len() <= 1,
            "Native CUDA conditioning currently exposes one declared auxiliary output; select Native CPU for multiple target features"
        );
        self.conditioning_outputs = bindings.into();
        Ok(())
    }
    pub(crate) fn conditioning_output(&self, name: &str) -> Option<&[f32]> {
        self.last_conditioning.as_ref()?.get(name)
    }
    fn validate_conditioning_snapshot(&self, snapshot: &NativePastSnapshot) -> anyhow::Result<()> {
        match &snapshot.last_conditioning {
            Some(outputs) => anyhow::ensure!(
                outputs.names().as_ref() == self.conditioning_outputs.as_ref(),
                "Native conditioning snapshot binding inventory differs from this executor; restore its original target output configuration"
            ),
            None => anyhow::ensure!(
                snapshot.len == 0 || self.conditioning_outputs.is_empty(),
                "Native snapshot omitted conditioning outputs for an initialized prefix; restore an intact complete snapshot"
            ),
        }
        Ok(())
    }
    /// Last target hidden-state row produced by the most recent forward.
    pub(crate) fn primary_conditioning(&self) -> Option<&[f32]> {
        self.last_conditioning
            .as_ref()?
            .get(self.hidden_output.as_deref()?)
    }

    pub fn cuda_kv_debug_stats(&self) -> Option<CudaKvDebugStats> {
        self.cuda
            .as_ref()
            .map(|state| state.debug_stats(&self.session))
    }

    #[cfg(feature = "native-cuda")]
    pub(crate) fn cuda_hard_kv_len(&self) -> Option<usize> {
        self.cuda.as_ref().map(DecodeCudaState::hard_max_len)
    }

    /// Number of captured device-graph segments installed by the most recent
    /// capture on the main decode graph slot (1 = whole-subgraph capture that
    /// reaches the zero-host-work replay fast path; >=2 = a segmented capture
    /// whose replay must interleave eager seam-node execution every step). This
    /// is the batch-decode `M>=2` cliff signal: batch=1 typically captures as a
    /// single graph while `M>=2` fragments into segments.
    pub fn captured_graph_segment_count(&self) -> usize {
        self.session.captured_graph_segment_count()
    }

    /// One `op_type[seam_reason]xN` summary per eager seam node that split the
    /// most recent segmented capture on the main decode graph slot — the root
    /// cause of a `>1`-segment graph. Empty for a whole-subgraph capture.
    pub fn captured_graph_seam_summary(&self) -> Option<String> {
        let mut counts: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for decline in self.session.capture_segmentation() {
            let seam = decline
                .seam_reason
                .map(|reason| format!("{reason:?}"))
                .unwrap_or_else(|| "graph".to_string());
            *counts
                .entry(format!("{}[{}]", decline.op_type, seam))
                .or_default() += 1;
        }
        if counts.is_empty() {
            None
        } else {
            Some(
                counts
                    .into_iter()
                    .map(|(key, count)| format!("{key}x{count}"))
                    .collect::<Vec<_>>()
                    .join(", "),
            )
        }
    }

    pub fn cuda_graph_fallback_reason(&self) -> Option<&str> {
        self.cuda
            .as_ref()
            .and_then(|state| state.graph_fallback_reason.as_deref())
    }

    /// Named decode-level predicate that declined CUDA graph capture, either
    /// before the first attempt or during the runtime capture audit.
    pub fn cuda_graph_decline_reason(&self) -> Option<&str> {
        self.cuda
            .as_ref()
            .and_then(|state| state.graph_decline_reason.as_deref())
    }

    /// Structural reasons, if any, why CUDA graph capture was declined at
    /// binding time because an auxiliary graph output carries an unresolved
    /// symbolic dimension (not batch or query-seq) that cannot be collapsed to
    /// a fixed persistent device binding. Empty when every auxiliary output was
    /// statically bindable. Decode still runs eagerly when this is non-empty.
    pub fn cuda_auxiliary_bind_declines(&self) -> &[String] {
        self.cuda
            .as_ref()
            .map(|state| state.auxiliary_bind_declines.as_slice())
            .unwrap_or(&[])
    }

    /// Structured reasons from the most recent CUDA graph fallback.
    pub fn cuda_graph_fallback_report(&self) -> Option<&CaptureDeclineReport> {
        self.cuda
            .as_ref()
            .and_then(|state| state.graph_fallback_report.as_ref())
    }

    /// Attach the shared runtime trace context used for capture-fallback events
    /// and per-op executor spans (kernel-variant + capture-rejection reasons).
    pub fn set_trace_context(&mut self, trace: TraceContext) {
        self.session.set_trace_context(trace.clone());
        self.trace = trace;
    }

    /// Bytes of fixed-size recurrent state this decoder keeps, and the tier they
    /// live on.
    ///
    /// Zero for a decoder with no recurrent layers, which is most of them, and
    /// not a failure.
    ///
    /// One instance, not one per concurrent sequence. Native decode runs a
    /// single serialized session: other sequences retain tokens and are
    /// re-prefilled rather than each holding a live state tensor, so multiplying
    /// by the scheduler's batch size would reserve up to 32x memory that is
    /// never allocated and refuse models that fit.
    ///
    /// The tier comes from where the state actually is rather than from the
    /// caller. On the CPU backend it is built through `shared_cpu_ep()` and is
    /// host memory; a CUDA session's fixed-state bindings genuinely occupy the
    /// device. Charging the wrong one is the same class of mistake as the KV
    /// pool being charged to `Device` in the pipeline while the engine charged
    /// it to `Host`.
    /// How many recurrent-state instances physically exist at once.
    ///
    /// One: native decode runs a single serialized session, and other sequences
    /// retain tokens and are re-prefilled rather than each holding a live state
    /// tensor.
    ///
    /// Explicit rather than a bare `1` in the arithmetic, because the number
    /// that belongs here is *how many rows exist*, not *how many sequences the
    /// scheduler admits*. Reserving `max_batch_size` of them over-counts by up
    /// to 32x against memory that is never allocated, which is what the first
    /// version of this did. If native decode later keeps several rows live,
    /// this is the one place to change, and the caller's arithmetic stays right.
    pub fn concurrent_state_rows(&self) -> usize {
        1
    }

    pub fn recurrent_state_reservation(&self) -> anyhow::Result<(u64, nxrt_memory_api::Tier)> {
        let specialized = self
            .present_to_past
            .iter()
            .filter(|(_, past)| self.state_bindings.get(past).is_none())
            .map(|(a, b)| (a.clone(), b.clone()))
            .collect();
        let per_row = self.state_bindings.payload_bytes(false, 0)?.saturating_add(
            crate::native_decode::tensor::recurrent_state_bytes_per_sequence(
                &self.session,
                &specialized,
            )?,
        );
        let bytes = per_row.saturating_mul(self.concurrent_state_rows() as u64);
        let tier = if self.session.device_id().is_host_accessible() {
            nxrt_memory_api::Tier::Host
        } else {
            nxrt_memory_api::Tier::Device
        };
        Ok((bytes, tier))
    }

    /// Whether this session's execution provider commits device memory as it
    /// is used rather than when it is requested.
    ///
    /// Decides whether a worst-case figure -- KV at the model's full context,
    /// for instance -- has to be *held* or merely *checked*.
    pub fn commits_on_demand(&self) -> bool {
        self.session.commits_on_demand()
    }

    /// Bytes of KV this session's past/present tensors hold at full context,
    /// with the tier they are actually allocated on.
    ///
    /// The native path's page table is bookkeeping only, so unlike the ONNX
    /// Runtime path there is no pool whose construction leases the KV. Without
    /// this the ledger's largest per-sequence cost is simply missing, and every
    /// consumer that reads a tier total -- admission, the profile breakdown, a
    /// third-party governor deciding whether to grant -- works from a number
    /// that is low by an unknown amount.
    pub fn kv_reservation(
        &self,
        max_context: usize,
    ) -> anyhow::Result<(u64, nxrt_memory_api::Tier)> {
        let specialized = self
            .present_to_past
            .iter()
            .filter(|(_, past)| self.state_bindings.get(past).is_none())
            .map(|(a, b)| (a.clone(), b.clone()))
            .collect();
        let bytes = self
            .state_bindings
            .payload_bytes(true, max_context)?
            .saturating_add(crate::native_decode::tensor::kv_cache_bytes_per_sequence(
                &self.session,
                &specialized,
                &self.compressed_state,
                max_context,
            )?);
        // Same reasoning as `recurrent_state_reservation`: where these live is a
        // fact about the running system, not about the holder. A CPU EP session
        // holds them in host memory.
        let tier = if self.session.device_id().is_host_accessible() {
            nxrt_memory_api::Tier::Host
        } else {
            nxrt_memory_api::Tier::Device
        };
        Ok((bytes, tier))
    }

    /// Place any long-lived device memory this session's provider holds under
    /// `governor`.
    ///
    /// The execution provider is built before the engine's governor exists, so
    /// a provider that keeps a standing pool -- the CUDA weight-residency cache
    /// is the one that does -- sizes it for itself. Until this is called that
    /// size is a second claim on memory the governor is already dividing up, and
    /// neither side can see the other.
    ///
    /// Returns the bytes now governed; zero means the provider holds no standing
    /// pool, which is the common case and not a failure.
    pub fn adopt_memory_governor(
        &self,
        governor: &dyn nxrt_memory_governor::MemoryGovernor,
        tier: nxrt_memory_api::Tier,
        holder: nxrt_memory_governor::HolderId,
    ) -> anyhow::Result<u64> {
        Ok(self.session.adopt_memory_governor(governor, tier, holder)?)
    }

    /// Resize a provider-owned weight-residency budget before governor adoption.
    ///
    /// The native CUDA loader initially knows only the explicit VRAM limit. Once
    /// the session has loaded, it can size KV/recurrent state and leave those
    /// bytes out of the weight budget instead of reproducing #712 by letting
    /// weights consume the whole ceiling.
    pub fn set_weight_residency_budget(&self, budget_bytes: u64) -> anyhow::Result<Option<u64>> {
        Ok(self.session.set_weight_residency_budget(budget_bytes)?)
    }

    /// Largest set of lazy weights one native executor node may need resident
    /// at the same time.
    pub fn max_lazy_weight_working_set_bytes(&self) -> u64 {
        self.session.max_lazy_weight_working_set_bytes()
    }

    /// Dormant option (c) bring-up control (WP4): arm the padded single M=maxK
    /// captured verify graph and retain the captured graph across `rewind`. No-op
    /// on non-CUDA sessions. Not wired into any live decode path yet; exercised
    /// only by the option-(c) rewind-correctness tests.
    #[cfg(test)]
    pub(crate) fn configure_padded_verify_capture(&mut self, max_query_rows: usize) {
        if let Some(state) = self.cuda.as_mut() {
            state.configure_padded_verify_capture(max_query_rows);
        }
    }

    /// Toggle the option (c) "rewind retains the captured graph" guard directly.
    /// Dormant: bring-up / correctness tests only.
    #[cfg(test)]
    pub(crate) fn set_retain_graph_on_rewind(&mut self, retain: bool) {
        if let Some(state) = self.cuda.as_mut() {
            state.set_retain_graph_on_rewind(retain);
        }
    }

    /// Fixed query-row capacity of the dormant padded verify capture, or `None`.
    #[cfg(test)]
    pub(crate) fn padded_query_capacity(&self) -> Option<usize> {
        self.cuda
            .as_ref()
            .and_then(DecodeCudaState::padded_query_capacity)
    }

    pub fn decode(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<LogitsBatch> {
        <Self as DecodeBackend>::decode(self, token_ids, past_len)
    }

    /// Run one step for next-token sampling. A decoder with a declared logits
    /// index port evaluates only its final vocabulary projection row.
    pub fn decode_next_logits(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<LogitsBatch> {
        self.decode_next_logits_with_step_inputs(token_ids, past_len, &[])
    }

    /// Whether this decoder carries destructive recurrent/conv state (a hybrid
    /// GDN + attention model). Exposed for diagnostics (e.g. `verify_logits_probe`)
    /// so a caller that rewinds the attention KV can also restore the recurrent
    /// state to the correct committed boundary before an eager verify forward,
    /// exactly as the speculative driver does around a draft window.
    pub fn has_recurrent_state_public(&self) -> bool {
        self.has_recurrent_state()
    }

    /// Snapshot the non-prefix-sliceable state at the current committed
    /// length. The opaque handle includes recurrent state and fixed KV where
    /// declared. See [`Self::snapshot_recurrent_state`].
    pub fn snapshot_recurrent_state_public(&mut self) -> anyhow::Result<NativeRecurrentSnapshot> {
        self.ensure_state_operation_supported(NativeStateOperation::Snapshot, None)?;
        Ok(NativeRecurrentSnapshot(self.snapshot_recurrent_state()?))
    }

    /// Restore the bindings carried by a [`NativeRecurrentSnapshot`].
    /// Growable attention KV and the logical length retain their current
    /// values. See [`Self::restore_recurrent_state`].
    pub fn restore_recurrent_state_public(
        &mut self,
        snapshot: &NativeRecurrentSnapshot,
    ) -> anyhow::Result<()> {
        self.ensure_state_operation_supported(NativeStateOperation::Restore, Some(snapshot.0.len))?;
        self.restore_recurrent_state(&snapshot.0)
    }

    /// Speculative rollback for a recurrent decoder: rewind dense KV to
    /// `base_len`, restore snapshotted conv/SSM carries, then deterministically
    /// re-advance by `accepted_tokens`. Compressed-record groups that do not
    /// declare rollback support return [`NativeStateOperationRefusal`].
    pub fn rollback_recurrent_to_accepted(
        &mut self,
        snapshot: &NativeRecurrentSnapshot,
        base_len: usize,
        accepted_tokens: &[TokenId],
    ) -> anyhow::Result<()> {
        self.ensure_state_operation_supported(NativeStateOperation::Rollback, Some(base_len))?;
        self.commit_recurrent_state_to_accepted(&snapshot.0, base_len, accepted_tokens)
    }

    /// Batch-N greedy decode step (stage 2b-impl-4, #750). Steps the pinned
    /// `batch` sequences together — one token per sequence — and returns the
    /// `batch` selected token ids. Requires a CUDA decode session pinned at the
    /// same batch extent (via `ONNX_GENAI_NATIVE_DECODE_BATCH`) whose logits
    /// binding supports the device-argmax fast path; otherwise it errors. This is
    /// the reachable batch-N exercise seam (the single-sequence generation driver
    /// is unchanged and stays the batch-1 byte-identity reference); it is used by
    /// the batch measurement harness in `profile_native`.
    pub fn decode_greedy_batch(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<Vec<TokenId>> {
        if past_len != self.current_len {
            bail!(
                "native batch decode past length mismatch: caller supplied {past_len}, adapter holds {}",
                self.current_len
            );
        }
        if self.cuda.is_none() {
            bail!("native batch greedy decode requires a CUDA decode session");
        }
        self.decode_cuda_greedy_batch(token_ids, past_len)
    }

    /// Ragged batch-N greedy decode step (stage 3a, #750). Steps the pinned
    /// `batch` sequences together where row `r` sits at its own logical length
    /// `past_lens[r]` and advances only if `advances[r]`. Returns the `batch`
    /// selected token ids. This is the ragged generalization of
    /// [`Self::decode_greedy_batch`]: per-row attention-mask window, per-row
    /// `position_ids`, and a per-row logical length, so genuinely
    /// different-length requests can share one fused forward (the geometry a
    /// continuous batcher needs). Like the uniform entry point it requires a CUDA
    /// decode session pinned at the same batch extent whose logits binding
    /// supports the device-argmax fast path. The single-sequence generation
    /// driver is unchanged and stays the batch-1 byte-identity reference; this is
    /// exercised by `profile_native --ragged-solo-equivalence-prompts`.
    pub fn decode_greedy_batch_ragged(
        &mut self,
        token_ids: &[TokenId],
        past_lens: &[usize],
        advances: &[bool],
    ) -> anyhow::Result<Vec<TokenId>> {
        if self.cuda.is_none() {
            bail!("native ragged batch greedy decode requires a CUDA decode session");
        }
        self.decode_cuda_greedy_batch_ragged(token_ids, past_lens, advances)
    }

    /// Host-logits ragged batch-N step (stage 3b, #750). Same per-row geometry as
    /// [`Self::decode_greedy_batch_ragged`], but returns host `[batch][vocab]`
    /// logits (one row per batch slot) plus the D2H cost of reading them, instead
    /// of device-argmax token ids. This is the sampler seam a continuous-batch
    /// manager consumes when a real (non-greedy) sampler is attached; the
    /// device-argmax fast path stays the default for greedy decode. Requires a
    /// CUDA decode session pinned at the same batch extent whose logits binding
    /// supports the device-argmax fast path (used for the capture-error latch
    /// read that guards the logits before consumption).
    pub fn decode_greedy_batch_ragged_logits(
        &mut self,
        token_ids: &[TokenId],
        past_lens: &[usize],
        advances: &[bool],
    ) -> anyhow::Result<RaggedLogitsStep> {
        if self.cuda.is_none() {
            bail!("native ragged batch host-logits decode requires a CUDA decode session");
        }
        self.decode_cuda_greedy_batch_ragged_logits(token_ids, past_lens, advances)
    }

    /// Retire batch row `row` mid-flight (stage 3b, #750): mark its slot inactive
    /// so it is no longer stepped and may be recycled by
    /// [`Self::assign_batch_row`]. Host-side only — the captured decode graph and
    /// every peer row are untouched.
    pub fn deactivate_batch_row(&mut self, row: usize) -> anyhow::Result<()> {
        self.cuda
            .as_mut()
            .context("native batch row deactivate requires a CUDA decode session")?
            .deactivate_row(row)
    }

    /// Admit a fresh sequence into batch row `row` mid-flight (stage 3b, #750):
    /// reset that row's cursor to 0 and wipe its mask window so no state leaks
    /// from the previous occupant, then mark it active. Peers keep their lengths,
    /// KV, mask and captured graph — this mutates exactly one row between steps.
    pub fn assign_batch_row(&mut self, row: usize) -> anyhow::Result<()> {
        self.cuda
            .as_mut()
            .context("native batch row assign requires a CUDA decode session")?
            .assign_row(row)
    }

    /// Active batch rows in ascending order (stage 3b, #750).
    pub fn active_batch_rows(&self) -> Vec<usize> {
        self.cuda
            .as_ref()
            .map(DecodeCudaState::active_rows)
            .unwrap_or_default()
    }

    /// Current logical length of batch row `row` (stage 3b, #750).
    pub fn batch_row_len(&self, row: usize) -> anyhow::Result<usize> {
        self.cuda
            .as_ref()
            .context("native batch row length requires a CUDA decode session")?
            .row_len(row)
    }

    pub fn batch_row_is_active(&self, row: usize) -> anyhow::Result<bool> {
        self.cuda
            .as_ref()
            .context("native batch row activity requires a CUDA decode session")?
            .row_is_active(row)
    }

    pub fn snapshot_batch_row_supported(&self) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(DecodeCudaState::supports_row_transactions)
    }

    pub fn restore_batch_row(
        &mut self,
        row: usize,
        target_len: usize,
        active: bool,
    ) -> anyhow::Result<()> {
        self.cuda
            .as_mut()
            .context("native batch row restore requires a CUDA decode session")?
            .restore_row(row, target_len, active)
    }

    /// The pinned persistent-decode batch extent (1 unless
    /// `ONNX_GENAI_NATIVE_DECODE_BATCH` requested batch-N and a CUDA session was
    /// built). Lets a harness confirm the session actually bound the batch grid.
    pub fn native_decode_batch(&self) -> usize {
        self.cuda.as_ref().map(DecodeCudaState::batch).unwrap_or(1)
    }

    /// The hard physical KV capacity (`max_len`) of the persistent CUDA decode
    /// bindings, if a CUDA decode session is bound. This is the ceiling a
    /// continuous-batch manager clamps per-request context limits to. `None` when
    /// there is no CUDA session (the batched path is unavailable anyway).
    pub fn batch_kv_max_len(&self) -> Option<usize> {
        self.cuda.as_ref().map(DecodeCudaState::hard_max_len)
    }

    /// Run one target step with arbitrary named tensors supplied by pipeline
    /// routing. Generated roles (token ids, attention mask, and position ids)
    /// come from `DecoderAbi`; every other non-KV graph input is resolved by its
    /// exact graph port name from `step_inputs`.
    pub(crate) fn decode_with_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<LogitsBatch> {
        self.decode_with_cpu_purpose(
            token_ids,
            past_len,
            step_inputs,
            cpu::NativeCpuForwardPurpose::Generation,
        )
    }

    pub(crate) fn decode_next_logits_with_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<LogitsBatch> {
        self.decode_with_cpu_purpose(
            token_ids,
            past_len,
            step_inputs,
            cpu::NativeCpuForwardPurpose::NextToken,
        )
    }

    pub(crate) fn validate_historical_host_arena(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !(self.cpu_kv.is_some()
                && route_decode_inline_decision(
                    self.decode_inline,
                    self.session.decode_inline_ready(),
                    1,
                    self.has_eager_step_inputs()
                )),
            "historical storage isolation for the loaded decode-inline sibling family is not implemented yet; preserve the original target owner"
        );
        let funding = self.semantic_payload_scope()?.host_resource_funding()?;
        self.session.validate_temporary_host_arena(&funding).context("validate actual target Host arena and allocation authority before Model publication")
    }
    /// Prepare only storage: no model input or seed executes here. The complete
    /// anchor continues to own CPU/KV/node/RNG/cursor/conditioning semantics.
    pub(crate) fn begin_historical_host_arena(
        &mut self,
        maximum_runs: usize,
    ) -> anyhow::Result<nxrt_session::HostArenaTicket> {
        anyhow::ensure!(
            !(self.cpu_kv.is_some()
                && route_decode_inline_decision(
                    self.decode_inline,
                    self.session.decode_inline_ready(),
                    1,
                    self.has_eager_step_inputs()
                )),
            "historical storage isolation for the loaded decode-inline sibling family is not implemented yet; keep this target's original owner and do not advertise complete replay support"
        );
        let funding = self.semantic_payload_scope()?.host_resource_funding().context("obtain the original target Host books/process authority before historical arena admission")?;
        self.session.begin_temporary_host_arena(&funding, maximum_runs).context("admit and move-preserve original target Host activation storage before historical replay")
    }
    pub(crate) fn finish_historical_host_arena(
        &mut self,
        ticket: nxrt_session::HostArenaTicket,
    ) -> anyhow::Result<()> {
        self.session.finish_temporary_host_arena(ticket).context("retire only temporary historical target storage and return the original arena; failure invalidates this generation")
    }

    /// Execute an actual historical input. Fresh invocation-only inputs and
    /// conditioning keep their original provider's retirement authority; old
    /// committed state is never assigned a candidate's retirement intent.
    pub(crate) fn decode_historical_replay_input(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        arena: &nxrt_session::HostArenaTicket,
    ) -> anyhow::Result<LogitsBatch> {
        anyhow::ensure!(
            self.supports_past_snapshots(),
            "historical Native replay requires complete Host-owned decoder state; use the admitted original target"
        );
        self.decode_with_cpu_purpose(
            token_ids,
            past_len,
            &[],
            cpu::NativeCpuForwardPurpose::HistoricalReplay(arena),
        )
    }

    fn decode_with_cpu_purpose(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
        purpose: cpu::NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<LogitsBatch> {
        if let Some(cuda) = &self.cuda {
            cuda.ensure_state_restore_healthy()?;
        }
        if token_ids.is_empty()
            && self
                .step_input_name(NativeStepInputSource::InputsEmbeds)
                .is_none()
        {
            bail!("native decode requires at least one token");
        }
        if past_len != self.current_len {
            bail!(
                "native decode past length mismatch: caller supplied {past_len}, adapter holds {}",
                self.current_len
            );
        }
        if self.fixed_attention_context.is_some() {
            self.check_fixed_attention_context(
                past_len,
                self.invocation_sequence_rows(token_ids, step_inputs)?,
            )?;
        }
        if step_inputs.is_empty()
            && !matches!(purpose, cpu::NativeCpuForwardPurpose::HistoricalReplay(_))
            && self.route_prefill(token_ids.len())
        {
            let mode = if matches!(purpose, cpu::NativeCpuForwardPurpose::NextToken) {
                split_prefill::Output::LastLogits
            } else {
                split_prefill::Output::AllLogits
            };
            return self.run_prefill(token_ids.len(), mode, |worker| {
                worker.decode_with_cpu_purpose(token_ids, 0, &[], purpose)
            });
        }
        // A step input belongs to specific token positions, so it can only be
        // chunked when its leading sequence axis matches this step's tokens
        // (an `inputs_embeds` prefill is exactly that: one row per token). A
        // step input shaped any other way is not sliceable, so that forward
        // stays whole rather than being fed a mismatched slice.
        let chunkable_step_inputs = step_inputs
            .iter()
            .all(|(_, tensor)| sequence_aligned_rows(tensor) == Some(token_ids.len()));
        // Small `Generation` verify batches (`S <= 12`) must stay unchunked on
        // the automatic plugin prefill ladder so single-forward verify traces
        // and multi-row hidden taps cover the full verify window; explicit
        // `prefill_chunk_size` overrides are still honored.
        let suppress_auto_ladder_for_verify = self.prefill_chunk_size.is_none()
            && matches!(purpose, cpu::NativeCpuForwardPurpose::Generation)
            && token_ids.len() <= 12;
        let chunks = if chunkable_step_inputs && !suppress_auto_ladder_for_verify {
            prefill_chunk_plan_with_interactive_cap(
                self.prefill_chunk_size,
                self.interactive_prefill_chunk_cap,
                self.has_plugin_fused,
                self.has_sparse_indexed_attention,
                self.supports_padded_prefill_buckets()
                    && step_inputs.is_empty()
                    && matches!(purpose, cpu::NativeCpuForwardPurpose::NextToken),
                matches!(purpose, cpu::NativeCpuForwardPurpose::HistoricalReplay(_)),
                self.fixed_attention_context,
                past_len,
                token_ids.len(),
            )
        } else {
            None
        };
        let Some(chunks) = chunks else {
            return self.decode_forward(token_ids, past_len, step_inputs, purpose);
        };
        // `Generation` callers (including `decode_verify`) consume every row
        // of the returned `LogitsBatch`, so keep `Generation` on every chunk
        // and concatenate all chunk rows. `NextToken`/`HistoricalReplay` only
        // consume the final chunk's logits, so earlier chunks use `NextToken`
        // (single-row `logits_indices` when declared) to skip discarded heads.
        let keep_all_rows = matches!(purpose, cpu::NativeCpuForwardPurpose::Generation);
        let mut collected_rows = Vec::new();
        let mut collected_mtp_rows: usize = 0;
        let mut collected_mtp_hidden: Vec<f32> = Vec::new();
        let mut collected_tap_rows: usize = 0;
        let mut collected_tap_features: Vec<f32> = Vec::new();
        let mut logits = LogitsBatch::empty();
        let mut offset = 0usize;
        for chunk_len in chunks {
            let slice = &token_ids[offset..offset + chunk_len];
            let past_len = self.current_len;
            let sliced = slice_step_inputs(
                step_inputs,
                offset,
                slice.len(),
                &tensor::host_tensors_for_session(&self.session)?,
            )?;
            let is_last_chunk = offset + slice.len() >= token_ids.len();
            let chunk_purpose = if keep_all_rows
                || is_last_chunk
                || matches!(purpose, cpu::NativeCpuForwardPurpose::HistoricalReplay(_))
            {
                purpose
            } else {
                cpu::NativeCpuForwardPurpose::NextToken
            };
            let chunk_logits = self.decode_forward(slice, past_len, &sliced, chunk_purpose)?;
            if let Some((rows, data)) = &self.last_mtp_hidden_rows {
                collected_mtp_rows += *rows;
                collected_mtp_hidden.extend_from_slice(data);
            }
            if let Some((rows, data)) = &self.last_tap_features {
                collected_tap_rows += *rows;
                collected_tap_features.extend_from_slice(data);
            }
            if keep_all_rows {
                collected_rows.extend(chunk_logits);
            } else {
                logits = chunk_logits;
            }
            offset += slice.len();
            if offset < token_ids.len()
                && let Some(scope) = self.prefill_progress.as_ref()
            {
                scope
                    .control
                    .check(crate::GenerationBoundary::AfterDecoderForward)?;
                scope
                    .control
                    .report_prompt_progress(crate::pipeline::PromptProgress {
                        total: scope.total,
                        cache: scope.cache,
                        processed: (scope.base_processed + offset).min(scope.total),
                        elapsed: scope.base_elapsed + scope.started.elapsed(),
                    })?;
            }
        }
        if collected_mtp_rows > 0 {
            self.last_mtp_hidden_rows = Some((collected_mtp_rows, collected_mtp_hidden));
        }
        if collected_tap_rows > 0 {
            self.last_tap_features = Some((collected_tap_rows, collected_tap_features));
        }
        Ok(if keep_all_rows {
            LogitsBatch::from_rows(collected_rows)
        } else {
            logits
        })
    }

    fn check_fixed_attention_context(&self, past_len: usize, rows: usize) -> anyhow::Result<()> {
        if let Some(limit) = self.fixed_attention_context {
            anyhow::ensure!(
                rows <= limit.saturating_sub(past_len) && past_len <= limit,
                "Native Host decoder cannot append {rows} positions to {past_len} committed positions: \
                 its prepared context limit is {limit} and the graph declares invariant replacement \
                 attention state, not a migratable prefix. Shorten the input or prepare a new \
                 decoder at a larger supported context and replay the history; live migration is unsupported."
            );
        }
        Ok(())
    }

    /// One forward over `token_ids`, with no chunking.
    fn decode_forward(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
        purpose: cpu::NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<LogitsBatch> {
        anyhow::ensure!(
            !self.has_resident_plan(),
            "trusted Device decoder requires the named Engine resident turn; use append-only conversation generation"
        );
        self.maybe_enable_decode_inline(token_ids);
        if self.cuda.is_some() {
            let last_logits_only = !matches!(purpose, cpu::NativeCpuForwardPurpose::Generation);
            return self
                .decode_cuda(token_ids, past_len, step_inputs, last_logits_only)
                .map(LogitsBatch::from_host_rows);
        }
        if self.cpu_kv.is_some() {
            return match self.decode_cpu_inplace(
                token_ids,
                past_len,
                false,
                step_inputs,
                purpose,
            )? {
                NativeCpuDecodeResult::Logits(logits) => Ok(logits),
                NativeCpuDecodeResult::Token(_) => unreachable!("logits decode requested"),
            };
        }
        match self.decode_cpu(token_ids, past_len, false, step_inputs, purpose)? {
            NativeCpuDecodeResult::Logits(logits) => Ok(logits),
            NativeCpuDecodeResult::Token(_) => unreachable!("logits decode requested"),
        }
    }

    /// Inc-1b PR-2: lazily probe and, if the model is eligible, build the
    /// decode-specialized inlined-body sibling executor at the **first decode
    /// step** (not at load — only models that actually take the hybrid decode
    /// path pay the transform+compile, once). Graph-property gated: the sibling
    /// is built iff the decode graph has a single-trip-eligible recurrent
    /// `Scan`. A probe that finds no such `Scan` latches `Disabled`, so a dense
    /// decoder never builds a sibling, never retries, and stays byte-identical
    /// on the main path.
    ///
    /// "Byte-identical" here is the *inline-sibling-vs-main-executor* property,
    /// verified by the Scan-equivalence tests
    /// (`decode_inline_sibling_is_byte_exact_with_scan_and_preserves_state` and
    /// its persistent-state sibling): when a single-trip `Scan` IS lowered, the
    /// sibling reproduces the main executor's result exactly, including a
    /// non-zero loop-carried recurrent state. It is NOT a claim that the main
    /// executor mishandles recurrent state — it does not (confirmed on the real
    /// Qwen3 GDN hybrid, whose recurrence is expressed as ordinary custom ops
    /// with top-level `past/present` state I/O and therefore has NO `Scan` at
    /// all: it latches `Disabled` and runs entirely on the main executor, eager
    /// multi-token verify forwards included, bit-matching an m=1 greedy step).
    ///
    /// A build failure is non-fatal: it latches `Disabled` and decode proceeds
    /// on the main executor.
    fn maybe_enable_decode_inline(&mut self, token_ids: &[TokenId]) {
        if self.decode_inline != DecodeInlineState::Untried {
            return;
        }
        // Probe at the first genuine decode step (a single new token); a
        // multi-token prefill step is not a decode step and keeps the main plan.
        if token_ids.len() != 1 {
            return;
        }
        self.decode_inline = match self.session.enable_decode_inline() {
            Ok(true) => {
                tracing::debug!("Inc-1b: decode-inline plan enabled (single-trip Scan lowered)");
                DecodeInlineState::Enabled
            }
            Ok(false) => DecodeInlineState::Disabled,
            Err(error) => {
                tracing::warn!(
                    "Inc-1b: decode-inline plan build failed, staying on the Scan child-session \
                     path: {error}"
                );
                DecodeInlineState::Disabled
            }
        };
    }

    /// Whether this decode step should route to the decode-inline sibling exec
    /// (Inc-1b PR-2/PR-3). Guard #2 (runtime scan-axis extent==1 fallback): only a
    /// single-token step is single-trip; any multi-token step falls back to the
    /// main (Scan) executor so a wrongly-collapsed graph is never run.
    ///
    /// Scope-lock (Harry #588 PR-3 rec #4): never route a decoder that declares
    /// `inputs_embeds`/routed ports. Those ports are uploaded per step and are
    /// served by the eager/captured step-input paths, not the token fast path the
    /// decode-inline sibling specializes; excluding them here locks the author's
    /// stated scope by construction on every entry path (both `decode_cuda` and
    /// the `decode_cuda_greedy` fast path), independent of the caller's dispatch.
    fn route_decode_inline(&self, token_ids: &[TokenId]) -> bool {
        route_decode_inline_decision(
            self.decode_inline,
            self.session.decode_inline_ready(),
            token_ids.len(),
            self.has_eager_step_inputs(),
        )
    }

    /// Rewind by prefix-slicing every carried host KV tensor.
    ///
    /// A CSA/HCA compressed-record cache cannot be prefix-sliced to an
    /// arbitrary non-zero token boundary (its cursor advances at the per-layer
    /// compression rate and its compressor carry is not reconstructible mid
    /// block), so a bare rewind to a non-zero length with CSA state present is
    /// a typed refusal rather than a silent corruption. `rewind(0)` (a full
    /// teardown via [`Self::reset`]) always clears it. Snapshot and rollback
    /// likewise refuse unless the declared group capabilities can support them.
    pub fn rewind(&mut self, target_len: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.has_resident_plan() || target_len == self.current_len,
            "trusted Device decoder cannot rewind resident state; reload the model"
        );
        self.session.ensure_original_host_arena().context("reset/rewind cannot reuse an active or poisoned historical storage owner; complete its original cleanup or reload the decoder")?;
        if target_len > 0
            && let Some(error) =
                self.compressed_state_refusal(NativeStateOperation::Rewind, Some(target_len))
        {
            return Err(error);
        }
        if target_len > 0
            && target_len < self.current_len
            && self.state_bindings.replacements().next().is_some()
        {
            bail!(
                "nonzero partial rewind cannot reconstruct whole replacement state; restore an exact state snapshot at that prefix or replay accepted tokens from a saved boundary"
            );
        }
        self.rewind_inner(target_len)
    }

    /// Return a `BoundGraph` sharing this session's immutable `WeightStore`
    /// with a sibling worker only when none of its external mappings carry a
    /// `ResourceDomain`-bound admission lease. Mappings governed by a
    /// `ResourceMappingAdmission` belong exclusively to this worker's domain
    /// and must be mapped independently under each sibling worker's domain.
    pub(crate) fn shareable_bound_model_source(
        &self,
    ) -> Option<crate::native_model_source::NativeModelSource> {
        let weights = self.session.initializer_store();
        if weights
            .retained_external_mappings()
            .any(|mapping| mapping.admission_lease().is_some())
        {
            return None;
        }
        Some(crate::native_model_source::NativeModelSource::BoundGraph {
            graph: Box::new(self.session.graph().clone()),
            weights: Arc::clone(weights),
        })
    }

    pub fn reset(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.has_resident_plan() || self.current_len == 0,
            "trusted Device decoder cannot reset a committed conversation; reload the model"
        );
        self.session.ensure_original_host_arena().context("reset/rewind cannot reuse an active or poisoned historical storage owner; complete its original cleanup or reload the decoder")?;
        #[cfg(test)]
        if std::mem::take(&mut self.fail_next_reset) {
            assert!(
                !std::mem::take(&mut self.panic_next_reset),
                "injected native decoder reset panic"
            );
            bail!("injected native decoder reset failure");
        }
        if let Some(state) = &mut self.cuda {
            state.reset_generation(&mut self.session)?;
            self.current_len = 0;
            self.last_conditioning = None;
            return Ok(());
        }
        self.rewind(0)?;
        self.prefill_progress = None;
        self.last_verify_traces = None;
        self.last_mtp_hidden = None;
        self.last_mtp_hidden_rows = None;
        self.last_tap_features = None;
        if !self.uses_shared_outputs() {
            self.shared_state_pool = None;
        }
        self.cpu_step_cache.clear();
        Ok(())
    }

    /// Generate through the engine's shared token loop, not a backend-local loop.
    pub(crate) fn generate(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: &crate::pipeline::WorkflowRuntime,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_callback(prompt_tokens, options, chain, tokenizer, runtime, None)
    }

    /// Generate through the shared loop and optionally stream generated tokens.
    pub(crate) fn generate_with_callback(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: &crate::pipeline::WorkflowRuntime,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_callback_and_staged_observer(
            prompt_tokens,
            options,
            chain,
            tokenizer,
            runtime,
            None,
            None,
            callback,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_with_callback_and_staged_observer(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: &crate::pipeline::WorkflowRuntime,
        control: Option<&crate::pipeline::GenerationControl>,
        staged_output_observer: Option<&mut crate::pipeline::ToolCallStagedOutputObserver>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        pipeline_request: Option<crate::pipeline::PipelineGenerateRequest>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_from_zero_with_callback_and_staged_observer(
            prompt_tokens,
            options,
            chain,
            tokenizer,
            runtime,
            control,
            staged_output_observer,
            callback,
            pipeline_request,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_bound_with_callback_and_staged_observer(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: &crate::pipeline::WorkflowRuntime,
        control: Option<&crate::pipeline::GenerationControl>,
        staged_output_observer: Option<&mut crate::pipeline::ToolCallStagedOutputObserver>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        pipeline_request: Option<crate::pipeline::PipelineGenerateRequest>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_from_zero_with_callback_and_staged_observer(
            prompt_tokens,
            options,
            chain,
            tokenizer,
            runtime,
            control,
            staged_output_observer,
            callback,
            pipeline_request,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_from_zero_with_callback_and_staged_observer(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: &crate::pipeline::WorkflowRuntime,
        control: Option<&crate::pipeline::GenerationControl>,
        staged_output_observer: Option<&mut crate::pipeline::ToolCallStagedOutputObserver>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        pipeline_request: Option<crate::pipeline::PipelineGenerateRequest>,
        reset_owner: bool,
    ) -> anyhow::Result<GenerateResult> {
        if prompt_tokens.is_empty()
            && !(pipeline_request.is_some()
                && self
                    .step_input_name(NativeStepInputSource::InputsEmbeds)
                    .is_some())
        {
            bail!("native generation requires at least one prompt token");
        }
        if reset_owner {
            self.reset()?;
        } else {
            self.rewind(0)?;
            self.prefill_progress = None;
            self.last_verify_traces = None;
            self.last_mtp_hidden = None;
            self.last_mtp_hidden_rows = None;
            self.last_tap_features = None;
            if !self.uses_shared_outputs() {
                self.shared_state_pool = None;
            }
            self.cpu_step_cache.clear();
        }
        let device_loop_k = if chain.has_dynamic_passthrough() {
            0
        } else {
            self.device_token_loop_k()
        };
        let mut continuation = NativeLoopState {
            prompt_tokens: prompt_tokens.to_vec(),
            pending_tokens: prompt_tokens.to_vec(),
            device_loop_k,
            lookahead: std::collections::VecDeque::new(),
        };
        let mut backend = NativeLoopAdapter {
            session: self,
            state: &mut continuation,
            resident: None,
        };
        let mut state = DecodeLoopState::new(
            0,
            options.seed,
            options.top_logprobs,
            chain.allocation_scope().clone(),
        );
        crate::pipeline::generation::generate_with_decode_core_and_staged_observer(
            runtime,
            &mut backend,
            &mut state,
            prompt_tokens,
            GenerationRequest {
                control,
                options,
                chain,
                tokenizer,
                max_context: options.max_context,
            },
            staged_output_observer,
            callback,
            pipeline_request,
        )
    }

    fn unprepared_workspace_report(&self) -> nxrt_session::WorkspacePreparationReport {
        let pending = self.session.workspace_node_locations();
        if pending.is_empty() {
            nxrt_session::WorkspacePreparationReport::NONE
        } else {
            nxrt_session::WorkspacePreparationReport::Deferred {
                known: nxrt_session::WorkspaceBounds::NONE,
                pending: pending.to_vec(),
            }
        }
    }

    pub(crate) fn prepare_generation_workspace_for_query_rows(
        &mut self,
        prompt_tokens: &[TokenId],
        query_rows: usize,
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        self.prepare_generation_workspace_inner(prompt_tokens, query_rows, false)
    }

    pub(crate) fn prepare_generation_workspace_preserving_state(
        &mut self,
        prompt_tokens: &[TokenId],
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        self.prepare_generation_workspace_inner(prompt_tokens, prompt_tokens.len(), false)
    }

    #[allow(dead_code)]
    pub(crate) fn prepare_generation_workspace_with_step_inputs(
        &mut self,
        tokens: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        if tokens.is_empty()
            && self
                .step_input_name(NativeStepInputSource::InputsEmbeds)
                .is_none()
        {
            bail!("native workspace preparation requires at least one input token");
        }
        if self.cuda.is_some() {
            self.prepare_cuda_prefill_workspace_with_step_inputs(tokens, past_len, step_inputs)
        } else {
            Ok(self.unprepared_workspace_report())
        }
    }

    fn prepare_generation_workspace_inner(
        &mut self,
        prompt_tokens: &[TokenId],
        query_rows: usize,
        reset: bool,
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        if prompt_tokens.is_empty() {
            bail!("native workspace preparation requires at least one prompt token");
        }
        if reset {
            self.reset()?;
        }
        if self.cuda.is_some() {
            if query_rows <= prompt_tokens.len() {
                self.prepare_cuda_prefill_workspace(prompt_tokens)
            } else {
                let mut planning_tokens = Vec::with_capacity(query_rows);
                planning_tokens.extend_from_slice(prompt_tokens);
                planning_tokens.resize(query_rows, prompt_tokens[0]);
                self.prepare_cuda_prefill_workspace(&planning_tokens)
            }
        } else {
            Ok(self.unprepared_workspace_report())
        }
    }

    /// Generate from an authoritative physical prefix. Its provenance records
    /// whether those tokens were reused or evaluated earlier in this request,
    /// so input-reuse counters and progress never infer reuse from a cursor.
    /// The caller must prove the prefix matches the currently materialized state.
    ///
    /// If `resume_from > current_len`, behaves like full generation from 0.
    /// If `resume_from < current_len`, rewinds the KV cache to `resume_from`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_incremental_with_callback_and_staged_observer(
        &mut self,
        prompt_tokens: &[TokenId],
        prefix: PreparedPrompt,
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: &crate::pipeline::WorkflowRuntime,
        control: Option<&crate::pipeline::GenerationControl>,
        staged_output_observer: Option<&mut crate::pipeline::ToolCallStagedOutputObserver>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        resident: Option<&mut resident::ResidentCandidate>,
    ) -> anyhow::Result<GenerateResult> {
        if prompt_tokens.is_empty() {
            bail!("native generation requires at least one prompt token");
        }
        let resume_from = if resident.is_some() {
            anyhow::ensure!(
                prefix.tokens() == self.current_len && self.current_len < prompt_tokens.len(),
                "trusted Device decoder requires a nonempty append at position {}; extend the committed prefix",
                self.current_len
            );
            self.current_len
        } else if let PreparedPrompt::Exact { tokens } = prefix {
            anyhow::ensure!(
                tokens == self.current_len && tokens < prompt_tokens.len(),
                "exact CPU continuation requires a nonempty suffix at materialized position {tokens}, but the decoder is at {} and the prompt has {} tokens; restore the original boundary and extend its logical prefix",
                self.current_len,
                prompt_tokens.len()
            );
            tokens
        } else {
            let resume_from = prefix.tokens().min(prompt_tokens.len());
            if resume_from == 0 || resume_from > self.current_len {
                return self.generate_bound_with_callback_and_staged_observer(
                    prompt_tokens,
                    options,
                    chain,
                    tokenizer,
                    runtime,
                    control,
                    staged_output_observer,
                    callback,
                    None,
                );
            }
            if self.current_len > resume_from {
                self.rewind(resume_from)?;
            }
            resume_from
        };
        NATIVE_SESSION_INCREMENTAL_PREFILL_TEST_HITS.fetch_add(1, AtomicOrdering::Relaxed);

        let new_tokens = &prompt_tokens[resume_from..];
        if new_tokens.is_empty() {
            bail!(
                "incremental generation requires at least one new token beyond the cached prefix"
            );
        }
        let device_loop_k = if chain.has_dynamic_passthrough() {
            0
        } else {
            self.device_token_loop_k()
        };
        let mut continuation = NativeLoopState {
            prompt_tokens: prompt_tokens.to_vec(),
            pending_tokens: new_tokens.to_vec(),
            device_loop_k,
            lookahead: std::collections::VecDeque::new(),
        };
        let mut backend = NativeLoopAdapter {
            session: self,
            state: &mut continuation,
            resident,
        };
        let mut state = DecodeLoopState::new(
            prefix.cached_tokens(),
            options.seed,
            options.top_logprobs,
            chain.allocation_scope().clone(),
        );
        state.clock.prepare_prompt(prefix);
        crate::pipeline::generation::generate_with_decode_core_and_staged_observer(
            runtime,
            &mut backend,
            &mut state,
            prompt_tokens,
            GenerationRequest {
                control,
                options,
                chain,
                tokenizer,
                max_context: options.max_context,
            },
            staged_output_observer,
            callback,
            None,
        )
    }

    fn make_empty_past(&self, name: &str) -> anyhow::Result<Tensor> {
        if let Some(binding) = self.state_bindings.get(name) {
            return binding
                .seed(&self.session, 1)
                .with_context(|| format!("materialize actual initial Native state '{name}'"));
        }
        make_empty_input_tensor(&self.session, name)
    }

    fn step_input_name(&self, source: NativeStepInputSource) -> Option<&str> {
        self.step_inputs
            .iter()
            .find(|binding| binding.source == source)
            .map(|binding| binding.name.as_str())
    }
}

/// Rows along a step input's sequence axis, when it has one.
///
/// A pipeline step input is laid out `[1, sequence, ...]` (e.g. `inputs_embeds`
/// is `[1, tokens, hidden]`). Anything else — a scalar, a rank-1 tensor, or a
/// batch dimension the decode path does not use — has no sequence axis to slice.
fn sequence_aligned_rows(tensor: &Tensor) -> Option<usize> {
    match tensor.shape.as_slice() {
        [1, sequence, ..] => Some(*sequence),
        _ => None,
    }
}

/// Take rows `[offset, offset + len)` of each step input's sequence axis.
///
/// The tensors are row-major and contiguous, so a row range is a contiguous byte
/// range; the slice is copied into a fresh tensor because the callee binds owned
/// inputs.
fn slice_step_inputs(
    step_inputs: &[(String, Tensor)],
    offset: usize,
    len: usize,
    allocator: &nxrt_session::HostTensorAllocator,
) -> anyhow::Result<Vec<(String, Tensor)>> {
    let mut sliced = Vec::with_capacity(step_inputs.len());
    for (port, tensor) in step_inputs {
        let rows = sequence_aligned_rows(tensor)
            .with_context(|| format!("step input '{port}' has no sequence axis to chunk"))?;
        if offset.checked_add(len).is_none_or(|end| end > rows) {
            bail!("step input '{port}' holds {rows} rows, cannot take {len} from offset {offset}");
        }
        let mut shape = tensor.shape.clone();
        shape[1] = len;
        let bytes = tensor.as_bytes();
        let row_bytes = if rows == 0 {
            0
        } else {
            bytes.len() / rows.max(1)
        };
        debug_assert_eq!(row_bytes * rows, bytes.len());
        let start = offset * row_bytes;
        let end = start + len * row_bytes;
        let slice = allocator
            .from_raw(tensor.dtype, shape, &bytes[start..end])
            .map_err(|error| anyhow::anyhow!("failed to slice step input '{port}': {error}"))?;
        sliced.push((port.clone(), slice));
    }
    Ok(sliced)
}

/// Scheduler admission is not a proof that all workspace has been reserved.
/// Exact deferred demands remain governed at eager dispatch, and failures use
/// the existing turn-abort path rather than becoming preparation success.
pub(crate) fn accept_eager_workspace_preparation(report: nxrt_session::WorkspacePreparationReport) {
    use nxrt_session::WorkspacePreparationReport;
    match report {
        WorkspacePreparationReport::Complete(known) => {
            tracing::debug!(
                persistent_bytes = known.persistent().capacity.minimum(),
                step_bytes = known.step().capacity.minimum(),
                "native metadata workspace bounds reserved"
            );
        }
        WorkspacePreparationReport::Deferred { known, pending } => {
            tracing::debug!(persistent_bytes = known.persistent().capacity.minimum(), step_bytes = known.step().capacity.minimum(),
                pending_nodes = ?pending, "native workspace preparation deferred; exact demands will be admitted at eager dispatch");
        }
    }
}

/// Whole-graph plugin sessions keep intermediate activations resident across layers.
/// live across the partition. Above 2560 prompt tokens (or at long fixed
/// contexts), chunk prefill so scratch stays bounded and below `i32::MAX`:
/// - Sparse-indexed QSA partitions eliminate the `[1, 1, chunk, ctx]` i32 bool
///   mask, leaving `[1, chunk, ctx/4]` f32 indexer scores (`chunk * ctx` bytes),
///   bounded to 512 MiB (`512` at 768K/1M, `1024` at 512K, `2048` at <=256K).
/// - Dense fixed-attention partitions retain the conservative 256 MiB dense
///   `[1, 1, chunk, ctx]` mask cap (`chunk * ctx * 4` bytes).
const DEFAULT_PLUGIN_PREFILL_CHUNK_SIZE: usize = 2048;
const DEFAULT_PLUGIN_PREFILL_CHUNK_THRESHOLD: usize = 2560;
const DEFAULT_PLUGIN_DENSE_MASK_SCRATCH_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_PLUGIN_INDEXER_SCRATCH_BYTES: usize = 512 * 1024 * 1024;

/// Canonical power-of-two chunk widths used to decompose variable-length
/// whole-graph plugin prompts when right-padded buckets are unavailable.
const PLUGIN_PREFILL_LADDER: &[usize] = &[2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 1];

/// Canonical right-padded prefill bucket widths (13 entries, <= `MAX_CACHED_PREFILL_SHAPES`).
/// Any prompt chunk up to `DEFAULT_PLUGIN_PREFILL_CHUNK_THRESHOLD` (2560) executes
/// in ONE GPU forward with at most 1.5x padding overhead and zero shader/pipeline
/// recompilation on unseen lengths.
const PLUGIN_PADDED_PREFILL_BUCKETS: &[usize] = &[
    16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 2560,
];

fn plugin_prefill_ladder_enabled() -> bool {
    std::env::var_os("ONNX_GENAI_PREFILL_LADDER").is_none_or(|value| value != "0")
}

pub(super) fn padded_prefill_bucket(
    valid_len: usize,
    past_len: usize,
    fixed_attention_context: Option<usize>,
    cap: usize,
) -> Option<usize> {
    if valid_len <= 3 || valid_len > cap {
        return None;
    }
    let bucket = PLUGIN_PADDED_PREFILL_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= valid_len && b <= cap)?;
    if let Some(limit) = fixed_attention_context
        && past_len.saturating_add(bucket) > limit
    {
        return None;
    }
    Some(bucket)
}

fn decompose_prefill_ladder(mut remaining: usize, cap: usize) -> Vec<usize> {
    let mut plan = Vec::new();
    for &width in PLUGIN_PREFILL_LADDER {
        if width > cap {
            continue;
        }
        while remaining >= width {
            plan.push(width);
            remaining -= width;
        }
        if remaining == 0 {
            break;
        }
    }
    while remaining > 0 {
        let take = remaining.min(cap.max(1));
        plan.push(take);
        remaining -= take;
    }
    plan
}

fn plugin_prefill_scratch_cap(
    has_sparse_indexed_attention: bool,
    fixed_attention_context: Option<usize>,
) -> Option<usize> {
    if has_sparse_indexed_attention {
        fixed_attention_context
            .filter(|&ctx| ctx > 262_144)
            .map(|ctx| {
                // `[1, chunk, ctx / 4]` f32 indexer scores = `chunk * ctx` bytes.
                let rows = DEFAULT_PLUGIN_INDEXER_SCRATCH_BYTES / ctx.max(1);
                (rows.clamp(64, DEFAULT_PLUGIN_PREFILL_CHUNK_SIZE) / 64) * 64
            })
    } else {
        fixed_attention_context
            .filter(|&ctx| ctx > 32_768)
            .map(|ctx| {
                // Dense `[1, 1, chunk, ctx]` i32 bool mask = `chunk * ctx * 4` bytes.
                let rows = DEFAULT_PLUGIN_DENSE_MASK_SCRATCH_BYTES / ctx.saturating_mul(4).max(1);
                (rows.clamp(64, DEFAULT_PLUGIN_PREFILL_CHUNK_SIZE) / 64) * 64
            })
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn prefill_chunk_plan(
    explicit: Option<NonZeroUsize>,
    has_plugin_fused: bool,
    has_sparse_indexed_attention: bool,
    can_pad_bucket: bool,
    is_historical_replay: bool,
    fixed_attention_context: Option<usize>,
    past_len: usize,
    prompt_len: usize,
) -> Option<Vec<usize>> {
    prefill_chunk_plan_with_interactive_cap(
        explicit,
        None,
        has_plugin_fused,
        has_sparse_indexed_attention,
        can_pad_bucket,
        is_historical_replay,
        fixed_attention_context,
        past_len,
        prompt_len,
    )
}

#[allow(clippy::too_many_arguments)]
fn prefill_chunk_plan_with_interactive_cap(
    explicit: Option<NonZeroUsize>,
    interactive_cap: Option<NonZeroUsize>,
    has_plugin_fused: bool,
    has_sparse_indexed_attention: bool,
    can_pad_bucket: bool,
    is_historical_replay: bool,
    fixed_attention_context: Option<usize>,
    past_len: usize,
    prompt_len: usize,
) -> Option<Vec<usize>> {
    if prompt_len <= 1 {
        return None;
    }
    if let Some(chunk) = explicit.map(NonZeroUsize::get) {
        if prompt_len <= chunk {
            return None;
        }
        let mut plan = Vec::with_capacity(prompt_len.div_ceil(chunk));
        let mut remaining = prompt_len;
        while remaining > 0 {
            let take = remaining.min(chunk);
            plan.push(take);
            remaining -= take;
        }
        return Some(plan);
    }
    if !has_plugin_fused || is_historical_replay {
        return None;
    }
    let scratch_cap =
        plugin_prefill_scratch_cap(has_sparse_indexed_attention, fixed_attention_context);
    let effective_cap = match (scratch_cap, interactive_cap.map(NonZeroUsize::get)) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    if plugin_prefill_ladder_enabled() {
        let cap = effective_cap.unwrap_or(DEFAULT_PLUGIN_PREFILL_CHUNK_SIZE);
        if can_pad_bucket {
            let single_cap = effective_cap.unwrap_or(DEFAULT_PLUGIN_PREFILL_CHUNK_THRESHOLD);
            let mut plan = Vec::new();
            let mut remaining = prompt_len;
            let mut cursor = past_len;
            while remaining > single_cap {
                plan.push(cap);
                remaining -= cap;
                cursor = cursor.saturating_add(cap);
            }
            if remaining > 0 {
                if remaining <= 3 {
                    plan.extend(std::iter::repeat_n(1, remaining));
                } else if padded_prefill_bucket(
                    remaining,
                    cursor,
                    fixed_attention_context,
                    single_cap,
                )
                .is_some()
                {
                    plan.push(remaining);
                } else {
                    plan.extend(decompose_prefill_ladder(remaining, cap));
                }
            }
            return (plan.len() > 1).then_some(plan);
        }
        let plan = decompose_prefill_ladder(prompt_len, cap);
        return (plan.len() > 1).then_some(plan);
    }
    let chunk = match scratch_cap {
        Some(cap) => Some(cap),
        None if prompt_len > DEFAULT_PLUGIN_PREFILL_CHUNK_THRESHOLD => {
            Some(DEFAULT_PLUGIN_PREFILL_CHUNK_SIZE)
        }
        None => None,
    }
    .filter(|&chunk| prompt_len > chunk)?;
    let mut plan = Vec::with_capacity(prompt_len.div_ceil(chunk));
    let mut remaining = prompt_len;
    while remaining > 0 {
        let take = remaining.min(chunk);
        plan.push(take);
        remaining -= take;
    }
    Some(plan)
}

#[cfg(test)]
mod prefill_chunk_tests {
    use super::*;

    fn embeds(rows: usize, hidden: usize) -> Tensor {
        let values: Vec<f32> = (0..rows * hidden).map(|value| value as f32).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Tensor::from_raw(DataType::Float32, vec![1, rows, hidden], &bytes).expect("embeds")
    }

    #[test]
    fn only_a_leading_batch_of_one_exposes_a_sequence_axis() {
        assert_eq!(sequence_aligned_rows(&embeds(4, 2)), Some(4));
        let flat = Tensor::from_raw(DataType::Float32, vec![4], &[0u8; 16]).expect("flat");
        assert_eq!(sequence_aligned_rows(&flat), None);
    }

    #[test]
    fn slicing_a_step_input_takes_exactly_its_row_range() {
        let hidden = 3;
        let step_inputs = vec![("inputs_embeds".to_string(), embeds(4, hidden))];
        let sliced = slice_step_inputs(
            &step_inputs,
            1,
            2,
            &nxrt_session::HostTensorAllocator::standalone(),
        )
        .expect("slice");
        let (port, tensor) = &sliced[0];
        assert_eq!(port, "inputs_embeds");
        assert_eq!(tensor.shape, vec![1, 2, hidden]);
        let taken: Vec<f32> = tensor
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        // Rows 1 and 2 of a [1, 4, 3] tensor numbered 0..12.
        assert_eq!(taken, vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn slicing_past_the_sequence_axis_is_refused() {
        let step_inputs = vec![("inputs_embeds".to_string(), embeds(4, 3))];
        let error = slice_step_inputs(
            &step_inputs,
            3,
            2,
            &nxrt_session::HostTensorAllocator::standalone(),
        )
        .expect_err("out of range");
        assert!(
            error.to_string().contains("cannot take"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn plugin_sessions_decompose_variable_and_long_prompts_without_affecting_exact_or_replay() {
        // Exact ladder widths stay a single forward; variable lengths decompose cleanly
        // when padded buckets are unavailable.
        assert_eq!(
            prefill_chunk_plan(None, true, true, false, false, Some(8192), 0, 2048),
            None
        );
        assert_eq!(
            prefill_chunk_plan(None, true, true, false, false, Some(8192), 0, 180),
            Some(vec![128, 32, 16, 4])
        );
        // With `valid_tokens` bucket padding enabled, 4..=2560 runs in ONE forward
        // and >2560 runs full 2048 chunks plus ONE padded tail forward.
        assert_eq!(
            prefill_chunk_plan(None, true, false, true, false, Some(8192), 0, 180),
            None
        );
        assert_eq!(
            prefill_chunk_plan(None, true, false, true, false, Some(8192), 0, 2283),
            None
        );
        assert_eq!(
            prefill_chunk_plan(None, true, false, true, false, Some(8192), 0, 3000),
            Some(vec![2048, 952])
        );
        assert_eq!(
            prefill_chunk_plan(None, true, false, true, false, Some(8192), 0, 3),
            Some(vec![1, 1, 1])
        );
        // Near end of fixed context where padding would exceed capacity, fall back to exact ladder.
        assert_eq!(
            prefill_chunk_plan(None, true, false, true, false, Some(8192), 8150, 35),
            Some(vec![32, 1, 1, 1])
        );
        assert_eq!(
            prefill_chunk_plan(None, true, true, false, false, Some(8192), 0, 2560),
            Some(vec![2048, 512])
        );
        assert_eq!(
            prefill_chunk_plan(None, true, true, false, false, Some(8192), 0, 4096),
            Some(vec![2048, 2048])
        );
        // Sparse-indexed QSA partitions (512K..1M) bound indexer scratch to <= 512 MiB.
        assert_eq!(
            prefill_chunk_plan(None, true, true, false, false, Some(262_144), 0, 4096),
            Some(vec![2048, 2048])
        );
        assert_eq!(
            prefill_chunk_plan(None, true, true, false, false, Some(524_288), 0, 2048),
            Some(vec![1024, 1024])
        );
        assert_eq!(
            prefill_chunk_plan(None, true, true, false, false, Some(1_048_576), 0, 1024),
            Some(vec![512, 512])
        );
        // Dense fixed-attention partitions retain the conservative 256 MiB mask cap.
        assert_eq!(
            prefill_chunk_plan(None, true, false, false, false, Some(131_072), 0, 1024),
            Some(vec![512, 512])
        );
        assert_eq!(
            prefill_chunk_plan(None, true, false, false, false, Some(1_048_576), 0, 256),
            Some(vec![64, 64, 64, 64])
        );
        // Non-plugin sessions and historical replays do not auto-chunk.
        assert_eq!(
            prefill_chunk_plan(None, false, true, false, false, Some(1_048_576), 0, 4096),
            None
        );
        assert_eq!(
            prefill_chunk_plan(None, true, true, false, true, Some(1_048_576), 0, 4096),
            None
        );
        // Explicit metadata chunk size always takes precedence.
        assert_eq!(
            prefill_chunk_plan(
                NonZeroUsize::new(512),
                true,
                false,
                true,
                false,
                Some(1_048_576),
                0,
                1024
            ),
            Some(vec![512, 512])
        );
    }
}

#[cfg(test)]
mod owned_payload_tests;
#[cfg(test)]
mod plugin_integration_tests;

impl NativeDecodeSession {
    pub(crate) fn declare_target_verification(
        &mut self,
        verification: nxrt_metadata::TargetVerification,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.current_len() == 0,
            "cannot change target verification semantics after materialization; load the original package's declared capability before forwarding"
        );
        self.target_verification = verification;
        Ok(())
    }

    pub(crate) fn batch_verification_is_admitted(&mut self) -> anyhow::Result<bool> {
        Ok(
            self.target_verification == nxrt_metadata::TargetVerification::PrefixEquivalent
                && !self.has_semantic_node_state()?,
        )
    }

    pub(crate) fn gguf_mtp_target_is_admitted(&mut self) -> anyhow::Result<bool> {
        Ok(self.has_mtp_hidden_output()
            && (self.has_verify_trajectories() || self.supports_past_snapshots())
            && self.batch_verification_is_admitted()?)
    }
}

enum HostPastCheckpointState {
    Full(NativePastMap),
    /// Keeps `self.past` uniquely owned so fixed-slot zero-seeded KV tensors
    /// continue aliasing in place during append/streaming turns while non-aliased
    /// entries (e.g. recurrent/conv state) retain their exact prior owners for
    /// zero-allocation rollback.
    InPlaceAppend {
        saved_entries: HashMap<String, Arc<past_state::NativePastTensor>>,
        in_place_kv: Vec<(String, usize)>,
    },
}

/// Immutable Host map/tensor owners retained before a turn mutates physical
/// state. Restoring this proof never allocates a replacement past map under
/// pressure. Dense in-place CPU buffers preserve prefix rows independently.
pub(crate) struct NativeHostPastCheckpoint {
    state: HostPastCheckpointState,
    origin: Arc<()>,
    len: usize,
}
impl NativeHostPastCheckpoint {
    pub(in crate::native_decode) fn full_past(&self) -> Option<&NativePastMap> {
        match &self.state {
            HostPastCheckpointState::Full(past) => Some(past),
            HostPastCheckpointState::InPlaceAppend { .. } => None,
        }
    }
}
impl NativeDecodeSession {
    pub(crate) fn capture_host_past_checkpoint(&self) -> Option<NativeHostPastCheckpoint> {
        if self.cuda.is_some() {
            return None;
        }
        let state = if self.has_plugin_fused
            && !self.has_request_static_inputs()
            && !self.has_eager_step_inputs()
            && self.past.has_exclusive_entries()
            && self.kv_dirty_rows != usize::MAX
        {
            let mut saved_entries = HashMap::new();
            let mut in_place_kv = Vec::new();
            for (name, owner) in &self.past {
                let is_fixed_zero_kv = self.state_bindings.get(name).is_some_and(|binding| {
                    binding.single_slot_alias
                        && binding.multi_slot_alias_producer.is_some()
                        && binding.is_zero_seed()
                        && owner.dtype == binding.dtype()
                        && owner.shape == binding.seed_shape()
                        && matches!(owner.shape.as_slice(), &[1, _, _, _])
                        && owner.layout.is_contiguous(&owner.shape)
                        && Arc::strong_count(owner) == 1
                        && Arc::weak_count(owner) == 0
                });
                if is_fixed_zero_kv {
                    in_place_kv.push((name.clone(), Arc::as_ptr(owner) as usize));
                } else {
                    saved_entries.insert(name.clone(), Arc::clone(owner));
                }
            }
            if in_place_kv.is_empty() {
                HostPastCheckpointState::Full(self.past.clone())
            } else {
                HostPastCheckpointState::InPlaceAppend {
                    saved_entries,
                    in_place_kv,
                }
            }
        } else {
            HostPastCheckpointState::Full(self.past.clone())
        };
        Some(NativeHostPastCheckpoint {
            state,
            origin: Arc::clone(&self.physical_output_origin),
            len: self.current_len,
        })
    }
    pub(crate) fn restore_host_past_checkpoint(
        &mut self,
        checkpoint: NativeHostPastCheckpoint,
    ) -> anyhow::Result<()> {
        use sequence_state::StateGroup as _;
        anyhow::ensure!(
            Arc::ptr_eq(&checkpoint.origin, &self.physical_output_origin) && self.cuda.is_none(),
            "Native Host past checkpoint belongs to another executor; retain its original physical owner"
        );
        match checkpoint.state {
            HostPastCheckpointState::Full(past) => {
                let past = past.prepare_restore(self)?;
                #[cfg(test)]
                self.check_rewind_failure_for_test()?;
                anyhow::ensure!(
                    checkpoint.len <= self.current_len,
                    "Native Host append rollback cannot restore forward from {} to {}; restore the complete original boundary",
                    self.current_len,
                    checkpoint.len
                );
                if let Some(cpu) = &mut self.cpu_kv {
                    cpu.set_logical_len(checkpoint.len)?;
                }
                self.past = past;
                self.current_len = checkpoint.len;
                self.kv_dirty_rows = usize::MAX;
                Ok(())
            }
            HostPastCheckpointState::InPlaceAppend {
                saved_entries,
                in_place_kv,
            } => {
                #[cfg(test)]
                self.check_rewind_failure_for_test()?;
                anyhow::ensure!(
                    checkpoint.len <= self.current_len,
                    "Native Host append rollback cannot restore forward from {} to {}; restore the complete original boundary",
                    self.current_len,
                    checkpoint.len
                );
                let expected_count = saved_entries.len() + in_place_kv.len();
                anyhow::ensure!(
                    self.past.has_exclusive_entries() && self.past.len() == expected_count,
                    "Native Host in-place append rollback lost exclusive state ownership; restore the complete original boundary"
                );
                let dirty_rows = self.kv_dirty_rows;
                let entries = self.past.exclusive_entries().context(
                    "Native Host in-place append rollback requires exclusive past entries",
                )?;
                for (name, expected_ptr) in &in_place_kv {
                    let owner = entries.get_mut(name).with_context(|| {
                        format!("Native Host in-place rollback missing fixed KV '{name}'")
                    })?;
                    anyhow::ensure!(
                        Arc::as_ptr(owner) as usize == *expected_ptr,
                        "Native Host in-place KV '{name}' backing changed during append turn"
                    );
                    let tensor = Arc::get_mut(owner)
                        .and_then(past_state::NativePastTensor::ready_mut)
                        .with_context(|| {
                            format!("Native Host in-place KV '{name}' is not exclusively writable")
                        })?;
                    anyhow::ensure!(
                        matches!(tensor.shape.as_slice(), &[1, _, _, _])
                            && tensor.layout.is_contiguous(&tensor.shape)
                            && tensor.unique_host_bytes_mut().is_ok(),
                        "Native Host in-place KV '{name}' lost contiguous writable storage"
                    );
                }
                for name in saved_entries.keys() {
                    anyhow::ensure!(
                        entries.contains_key(name),
                        "Native Host in-place rollback missing saved state '{name}'"
                    );
                }
                if let Some(cpu) = &mut self.cpu_kv {
                    cpu.set_logical_len(checkpoint.len)?;
                }
                for (name, _) in in_place_kv {
                    let tensor = Arc::get_mut(entries.get_mut(&name).expect("validated"))
                        .and_then(past_state::NativePastTensor::ready_mut)
                        .expect("validated");
                    let &[1, heads, capacity, width] = tensor.shape.as_slice() else {
                        unreachable!("validated 4D fixed KV shape");
                    };
                    let elem_bytes = tensor.dtype.byte_size();
                    let clear_end = dirty_rows.min(capacity);
                    if clear_end > checkpoint.len {
                        let bytes = tensor.unique_host_bytes_mut().expect("validated");
                        let row_bytes = width * elem_bytes;
                        let head_bytes = capacity * row_bytes;
                        let start_offset = checkpoint.len * row_bytes;
                        let span_bytes = (clear_end - checkpoint.len) * row_bytes;
                        for head in 0..heads {
                            let base = head * head_bytes + start_offset;
                            bytes[base..base + span_bytes].fill(0);
                        }
                    }
                }
                for (name, saved) in saved_entries {
                    entries.insert(name, saved);
                }
                self.current_len = checkpoint.len;
                self.kv_dirty_rows = checkpoint.len;
                Ok(())
            }
        }
    }
}

/// Read-only target features retained with their original allocator lifetime.
/// Prefix KV undo must restore this exact row owner too, not a later forward's
/// features or a replay-generated approximation.
#[derive(Clone)]
pub(crate) struct NativeConditioningCheckpoint {
    origin: Arc<()>,
    outputs: Option<NativeConditioningOutputs>,
}
impl NativeDecodeSession {
    pub(crate) fn capture_conditioning_checkpoint(&self) -> NativeConditioningCheckpoint {
        NativeConditioningCheckpoint {
            origin: self.physical_output_origin.clone(),
            outputs: self.last_conditioning.clone(),
        }
    }
    pub(crate) fn validate_conditioning_checkpoint(
        &self,
        checkpoint: &NativeConditioningCheckpoint,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(&checkpoint.origin, &self.physical_output_origin),
            "Native conditioning undo belongs to another decoder/provider; restore the actual owning executable boundary"
        );
        if let Some(outputs) = &checkpoint.outputs {
            anyhow::ensure!(
                outputs.names().as_ref() == self.conditioning_outputs.as_ref(),
                "Native conditioning undo binding inventory changed; reload the original target configuration before rollback"
            );
        }
        Ok(())
    }
    pub(crate) fn restore_conditioning_checkpoint(
        &mut self,
        checkpoint: &NativeConditioningCheckpoint,
    ) -> anyhow::Result<()> {
        use sequence_state::StateGroup as _;
        self.last_conditioning = checkpoint.prepare_restore(self)?;
        Ok(())
    }
}

impl NativeDecodeSession {
    pub(crate) fn named_program_sources(
        &self,
        component: &str,
    ) -> anyhow::Result<crate::pipeline::NativeProgramSources> {
        let context = self.program_context.clone().context(
            "this Native decoder has no recorded source load context for an independent program executor; load it through Engine::prepare_model_source and Engine::from_prepared")?;
        // The generic component constructor currently has the same complete
        // resource/placement contract for CPU. Other decoder placements have
        // additional offload/capture configuration and must not be guessed.
        anyhow::ensure!(
            matches!(&context.device, NativeDecodeDevice::Cpu),
            "hosted named-program source cannot reproduce this decoder placement {:?}; an admitted executor sibling must carry its complete device/offload context",
            context.device
        );
        Ok(crate::pipeline::NativeProgramSources::from_loaded_session(
            component,
            &self.session,
            context,
            self.semantic_payload_scope.clone(),
        ))
    }
}
