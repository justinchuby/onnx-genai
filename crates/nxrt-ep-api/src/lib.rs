//! # `nxrt-ep-api`
//!
//! The Execution Provider (EP) interface for the ORT 2.0 runtime
//! (see `docs/architecture/ORT2.md` §4). Every backend — CPU, CUDA, MLX, or a legacy ORT
//! plugin loaded via `dlopen` — implements the same [`ExecutionProvider`]
//! trait; only the loading mechanism differs.
//!
//! Traits and types share the [`nxrt_ir`] contract across concrete
//! backends. The native ORT plugin bridge implements graph claim/compile,
//! owned callback lifetimes, Host tensor staging and cold session options.
//!
//! ## Modules
//! * [`provider`] — [`ExecutionProvider`], [`EpConfig`], device buffers/fences.
//! * [`kernel`] — [`Kernel`] trait, [`KernelMatch`], [`Cost`].
//! * [`registry`] — [`OpRegistry`], [`OpKey`], [`KernelFactory`], [`EpRegistry`].
//! * [`epcontext`] — [`EpContext`] runtime form + `source`-keyed [`EpContextRegistry`] (§55).
//! * [`tensor`] — [`TensorView`] / [`TensorMut`] zero-copy device views.
//! * [`weight`] — capability-negotiated lazy [`WeightHandle`] delivery.
//! * [`abi`] — native Host for ORT plugin graph/compile/compute and configuration APIs.
//! * [`host_parallel`] — the host runtime's own thread pool, borrowed per compute call.

// This crate hands raw pointers across an FFI boundary, so keeping a Rust
// value alive past its scope is a recurring temptation. It is almost never the
// answer: a pointer that outlives its owner needs the *owner* moved somewhere
// longer-lived, not its destructor skipped.
//
// `HostNode::fused` learned this the hard way. It built value infos, took raw
// pointers into them, and called `mem::forget` so the pointers could not
// dangle -- reasoning that the leak was "tiny". It was tiny per call, and the
// call happens once per session, so a long-lived server leaked forever. The
// fix was to give the node ownership of the boxes its pointers reference,
// which is exactly what `HostGraph` a hundred lines away had always done.
#![deny(clippy::mem_forget)]

#[cfg(feature = "ort-bridge")]
pub mod abi;
pub mod affine_gather;
pub mod attention_window;
pub mod bit_cast;
pub mod bitshift;
pub mod det;
pub mod epcontext;
pub mod expert_banks;
pub use expert_banks::ExpertBankMetadata;
pub mod float8_cast;
pub mod gemm;
pub mod host_buffer;
mod host_output;
pub mod host_parallel;
pub use host_output::HostOutputBytes;
mod host_tensor_ref;
pub mod kernel;
pub mod mean_variance_normalization;
pub mod negative_log_likelihood_loss;
pub mod offload;
pub mod one_hot;
pub mod packed_routed;
pub mod provider;
pub mod random;
pub mod registry;
pub mod resources;
pub mod reverse_sequence;
pub mod rnn;
pub mod routed_execution;
pub mod routed_experts;
pub mod shared_weights;
pub mod slice;
pub mod sources;
pub mod standard_activation;
pub mod standard_math;
pub mod tensor;
pub use host_tensor_ref::HostTensorRef;
pub mod weight;
pub mod window;
pub mod workspace;
pub use workspace::{WorkspaceContextKey, WorkspaceContextReader, WorkspaceLayout};

pub mod executor_artifacts {
    //! Executor-level artifact lifecycle and route-residency bookkeeping.
    pub use crate::provider::{
        ExecutorArtifactGeneration, ExecutorArtifactPending, ExecutorArtifactPolicy,
        ExecutorArtifactProviderId, ExecutorArtifactReadinessEpoch, ExecutorArtifactReport,
        ExecutorArtifactRequirementState, ExecutorArtifactState, ExecutorArtifactUseGuard,
        ExecutorInstanceId, ExecutorKernelScope, ExecutorRouteResidencyConfig,
    };
}

pub mod tracing_helpers {
    //! Kernel-variant and worker tracing constants and recording helpers.
    pub use crate::kernel::{
        ARG_BYTES, ARG_DEVICE, ARG_FLOPS, ARG_KERNEL_VARIANT, ARG_KERNEL_VARIANT_REASON,
        CAT_KERNEL_WORKER, kernel_variant_tracing_enabled, kernel_worker_span,
        record_kernel_metrics, record_kernel_variant_selection,
        record_kernel_variant_stage_selection,
    };
}

pub use epcontext::{EpContext, EpContextRegistry, build_ep_context_registry};
pub use error::{EpError, Result};
pub use host_parallel::HostParallel;
pub use kernel::{
    BlockQuantizedMoeTraffic, CaptureSupport, Cost, DeviceGraphResource, HostAdmissionAttempt,
    HostAdmissionDecision, HostAdmissionRequirement, HostKernelData, HostKernelInput,
    HostKernelOutput, HostStringInput, HostWorkspaceOffer, ImmutableConstantOwner, Kernel,
    KernelConstantInput, KernelInput, KernelMatch, KernelShapeFacts, KernelSizedOutput,
    KernelSizedOutputMetadata, KernelSizedOutputPolicy, KernelVariantSelection, NodeRunState,
    OutputMetadata, ResolvedWorkspace, ShapeEvolution, TensorMetadata, ViewOutput,
    WorkspaceAdmissionRequest, WorkspaceCaptureSpan, WorkspaceExecutionPreparation,
    WorkspaceLifetime, WorkspacePlanning, WorkspacePreparation, WorkspaceRequirement,
    WorkspaceTightFloor, WorkspaceView, structural_input_bytes,
};
pub use provider::{
    ArgmaxTieBreak, BoundBufferOwnership, BufferRetirement, CaptureRegionShapeStatus, DeviceBuffer,
    DeviceGraphOwner, DeviceGraphSlot, DeviceGraphToken, DeviceValidationCompletion,
    DeviceValidationOwner, DeviceValidationRegistration, DeviceValidationToken, EpConfig, EpId,
    ExecutionProvider, ExternalDeviceAllocation, Fence, GraphKernelClaims, GraphKernelCompiler,
    GraphKernelRequest, GraphKernelScope, HostPayloadFunding, HostToDeviceCopier,
    HostWorkspaceExecutionProof, NestedGraphPolicy, RawDeviceAllocationSiteStats,
    SealedDeviceAllocation, StableInputBacking, StructuralCaptureDecline, SynchronousHostWorkspace,
    TensorBodyOutputStorage, TensorBodyRequest, WorkspaceAllocation, WorkspaceUpgradeAttempts,
};
pub use shared_weights::{
    EpArtifactNamespace, SharedEpContextArtifact, SharedEpWeightArtifact, SharedWeightGroup,
    SharedWeightGroupStats, SharedWeightRecord, SharedWeightRegistration, SharedWeightSessionGuard,
    WeightId,
};
mod expert_placement;
pub use expert_placement::{ExpertCachePolicy, ExpertCostEstimate, ExpertPlacementPolicy};

pub use registry::{
    EpRegistry, ExpertProgramBuilder, ExpertProgramContext, KernelFactory, OpKey, OpRegistry,
};
pub use tensor::{
    DevicePtr, DevicePtrMut, ExternalMmapRegion, RetainedInputBacking, TensorBacking, TensorMut,
    TensorView,
};
pub use weight::{
    AdmissionPolicyInput, AtomicWeightBank, EvictionClass, ExecutionProviderCapabilities,
    ExpertBankDelivery, ExpertWeightGroup, FinalizedExpertBank, FinalizedExpertWeight,
    LazyDeviceWeightBinder, LazyWeight, LazyWeightBoundary, LazyWeightCandidate,
    LazyWeightDelivery, MappedWeight, MmapRegionSource, NXRT_WEIGHT_PAGING_CAPABILITY,
    NegotiatedWeight, NodeWeightDelivery, PagedWeight, Phase3aHostOnlyBinder, ResidencyDecision,
    ResidencyDegradationReason, ResidencyPlan, ResidencyPolicy, ResidencyPolicyInput,
    ResidencyResizeOutcome, ResidencyResizePlan, ResidencyResizeRequest, ResidentWeight,
    ResidentWeightMaterializer, ResizeDirection, ResizeRejection, ResizeSafePoint,
    RoutedResidencyCoverage, RoutedResidencyGuardHandle, RoutedResidencyProof,
    RoutedResidencyRequirement, StaticProfileResidencyPolicy, WeightHandle, WeightHandleError,
    WholeBankReason, WholeBankResidentPolicy, expert_weight_groups, lazy_weight_candidates,
    plan_residency, plan_resize, prove_routed_residency, retain_complete_expert_groups,
};

// Re-export the device vocabulary from the IR so EP authors have one import.
pub use nxrt_ir::{DeviceId, DeviceType};

mod error {
    use std::path::PathBuf;

    /// A convenience `Result` alias for EP operations.
    pub type Result<T> = std::result::Result<T, EpError>;

    /// Errors produced by execution providers and kernels (subset of the
    /// runtime top-level `Error`, `docs/architecture/ORT2.md` §22).
    #[derive(Debug, thiserror::Error)]
    pub enum EpError {
        #[error("no EP handler for {domain}::{op_type} at opset {opset} on any available device")]
        NoEpForOp {
            domain: String,
            op_type: String,
            opset: u64,
        },

        #[error("kernel execution failed: {0}")]
        KernelFailed(String),

        /// Raw plugin Compute status, without inferring capacity or replay safety.
        #[error(
            "plugin {path} failed to run fused subgraph {fusion_index} with ORT error code {code}: {message}; check the subgraph inputs and backend device diagnostics, then correct the reported cause before retrying"
        )]
        PluginExecutionFailed {
            path: PathBuf,
            fusion_index: usize,
            code: u32,
            message: String,
        },

        #[error("backend operation {operation} failed: {source}")]
        Backend {
            operation: &'static str,
            #[source]
            source: Box<dyn std::error::Error + Send + Sync>,
        },

        #[error("EP panicked during execution")]
        EpPanicked,

        #[error("EP plugin load failed: {path}: {reason}")]
        EpLoadFailed { path: PathBuf, reason: String },

        #[error("device OOM: requested {requested} bytes, available {available}")]
        OutOfMemory { requested: usize, available: usize },

        #[error("allocation alignment mismatch")]
        AlignmentError,

        #[error("invalid tensor view: {reason}")]
        InvalidTensorView { reason: String },

        /// A bad input value, reported after the kernel's validation has
        /// completed. This does not replace the invocation stream fence.
        #[error("invalid tensor data: {reason}")]
        InvalidTensorData { reason: String },

        #[error("EP not initialized")]
        NotInitialized,

        #[error("no EP is registered for EPContext source key {source_key:?}")]
        NoEpForContext { source_key: Option<String> },

        #[error("EP {ep} does not support EPContext save/load")]
        UnsupportedContext { ep: String },

        #[error(
            "duplicate EPContext source key {source_key:?}: already registered to {existing:?}, \
             cannot re-register to {new:?}"
        )]
        DuplicateContextSource {
            source_key: String,
            existing: crate::provider::EpId,
            new: crate::provider::EpId,
        },

        #[error(transparent)]
        Ir(#[from] nxrt_ir::IrError),

        #[error(transparent)]
        WeightHandle(#[from] crate::weight::WeightHandleError),

        #[error("{0}")]
        Memory(#[from] nxrt_memory_api::MemoryError),
    }
}

/// Validated required and optional workspace capacity bounds.
pub use nxrt_memory_governor::CapacityRange;
