//! # `nxrt-session`
//!
//! The user-facing session and inference API for the ORT 2.0 runtime
//! (see `docs/architecture/ORT2.md` §20). Design goal: **zero-config by default** — the user
//! never has to know what an execution provider is; the runtime auto-detects
//! hardware and picks a strategy.
//!
//! **Phase 1 skeleton:** the intent-based [`SessionBuilder`] and
//! [`InferenceSession`] surfaces are defined; `build`/`run` bodies are
//! `todo!()` pending the sequential executor (Phase 1 task `ort2-session`).
//!
//! ```ignore
//! let mut session = nxrt_session::load("model.onnx")?;
//! let outputs = session.run(&[("input_ids", &tensor)])?;
//! ```

// SessionError intentionally preserves rich, structured diagnostics in the
// public API; boxing it would be an API and behavior change rather than a lint fix.
#![allow(clippy::result_large_err)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use nxrt_ir::{DataType, DeviceType, Shape};
use nxrt_tracer::{Args, SpanGuard};

pub use epcontext::{
    CompiledPartition, EpContextPlacement, dump_session_ep_context, load_ep_context_nodes,
};
pub use epcontext_cache::{
    EpContextCacheEntry, EpContextCacheKey, EpContextCacheLookup, EpContextDiskCache,
    EpContextGroupManifest, EpContextProfileEntry, collect_graph_weight_ids, compat_sidecar_path,
    compute_model_fingerprint,
};
pub use error::SessionError;
pub use executor::{
    ActivationMemoryPlanStats, CacheStats, CaptureDecline, CaptureDeclineReport, CapturePathKind,
    ControlFlowStats, DeviceAllocationCounts, DeviceGraphCaptureResult, ExecutionProviderDecline,
    ExecutionProviderFallbackReport, HostArenaTicket, SeamReason,
};
pub use nxrt_cost_model::{
    DynamicShapeSupport, EpHardwareProfile, ExecutionPhase, MemoryTopology, PhaseKind,
    PlacementCostModel, QuantizationFormat, RooflineRegime, WorkloadClass,
};
pub use nxrt_ep_api::{
    EpArtifactNamespace, SharedEpContextArtifact, SharedEpWeightArtifact, SharedWeightGroup,
    SharedWeightGroupStats, SharedWeightRecord, SharedWeightRegistration, SharedWeightSessionGuard,
    WeightId,
};
pub use placement::{
    EpCandidate, EpResourceSummary, KvPlacementPreference, PartitionPlacementRecord,
    PhasePlacementOverride, PlacementControl, PlacementPlan, PlacementPlanner, PlacementRationale,
    RegionSelector,
};
pub mod diagnostics {
    //! Process-wide executor profiling, dense-weight prefetch telemetry, and
    //! double-buffer scheduling helpers.
    pub use crate::executor::{
        DENSE_WEIGHT_PREFETCH_LOOKAHEAD_ENV, DensePrefetchGapStats, PrefetchStep,
        dense_prefetch_gap_stats, dense_weight_prefetch_lookahead_nodes, drive_double_buffer,
        enable_activation_memory_plan_for_process, enable_exec_phase_profile_for_process,
        exec_phase_stats, plan_double_buffer, print_exec_phase_profile,
        reset_dense_prefetch_gap_stats, reset_exec_phase_profile,
    };
}
pub use nxrt_ep_api::DeviceBuffer;
pub use nxrt_ep_api::DeviceGraphSlot;
pub use nxrt_ep_api::WorkspaceRequirement;
pub use nxrt_executor::{
    DeviceBindingOutputs, SessionBufferAllocation, SessionBufferStorage, SessionOutput,
    WorkspaceBounds, WorkspacePreparationReport,
};
pub use nxrt_loader::OnnxLoadLimits;
#[cfg(test)]
mod selected_sibling_tests;
mod session_build;
mod session_plan;
mod shape_specialization;
mod sibling_storage;
pub use sibling_storage::{HostExecutorFunding, SiblingStoragePolicy};
mod cpu_workers;
#[cfg(test)]
mod load_limit_tests;
pub use cpu_workers::CpuWorkerPlan;
pub use external_tensor_binding::ExternalTensorBinding;
pub use nxrt_executor::{
    NodeExecutionStateGraphStep, NodeExecutionStatePath, NodeStateVisitResult,
};
pub use nxrt_loader::{
    EpContextDumpConfig, EpContextPartition, Model as EncoderModel, ModelMetadata,
};
pub use plugin_provider::PluginExecutionProvider;
pub mod plugin_interop {
    //! Low-level native execution-provider plugin ABI and host-staging interop.
    pub use crate::plugin_provider::ExternalDeviceInvocation;
    pub use nxrt_ep_api::abi::{
        HostPluginPlacement, NativePluginProfile, NativePluginSpec, PluginDeviceEnumeration,
        PluginDeviceFactory, PluginDeviceGeometry, PluginDeviceInput, PluginDeviceOutput,
        PluginDeviceTensor, PluginOutputDisposition, PreparedDeviceInvocation,
        StrictDevicePluginSpec, is_plugin_fused_node, plugin_host_kv_tail_rows,
        plugin_host_retained_kv_tail_rows, plugin_shape_graph, plugin_supports_host_alias,
    };
    #[cfg(feature = "staged-kv-tail-test-probe")]
    pub use nxrt_ep_api::abi::{
        plugin_staged_caller_sized_kv_tail_rows_for_test, plugin_uses_kernel_sized_outputs_for_test,
    };
}
pub use nxrt_tensor::{
    DeviceBindingTransferStats, DeviceIoBinding, ExternalMemorySpec, HostTensorAllocator,
    PendingHostTensor, PersistentInputBacking, Tensor, TensorError,
};
pub use session_build::cpu_allocator;
mod epcontext;
pub mod epcontext_cache;
use nxrt_executor::selected as executor;
mod external_tensor_binding;
mod fp16_decode;
pub mod hetero;
pub mod placement;
mod plugin_provider;
pub use nxrt_ep_api::HostTensorRef;
pub use nxrt_tensor::sequence;
pub(crate) use nxrt_tensor::tensor;
#[cfg(all(test, target_os = "macos"))]
#[path = "tensor/mlx_input_backing_tests.rs"]
mod mlx_input_backing_tests;

fn trace_span(name: &'static str, cat: &'static str) -> Option<SpanGuard> {
    nxrt_tracer::global_context()
        .filter(|trace| trace.is_enabled())
        .map(|trace| trace.span(name, cat))
}

pub use nxrt_executor::OpsetVersion;

mod error {
    use super::OpsetVersion;

    struct UnsupportedOpRemediation<'a> {
        opset: OpsetVersion,
        domain: &'a str,
    }

    impl std::fmt::Display for UnsupportedOpRemediation<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            if self.opset == OpsetVersion::Undeclared {
                write!(
                    f,
                    "declare an opset_import for domain {:?} in the model, ",
                    self.domain
                )?;
            }
            f.write_str(
                "enable another EP that supports this operator and opset, convert or decompose \
                 the model operator, or file an nxrt issue with the model details",
            )
        }
    }

    fn unsupported_op_remediation(
        opset: OpsetVersion,
        domain: &str,
    ) -> UnsupportedOpRemediation<'_> {
        UnsupportedOpRemediation { opset, domain }
    }

    /// Errors produced by the session layer.
    #[non_exhaustive]
    #[derive(Debug, thiserror::Error)]
    pub enum SessionError {
        #[error(
            "semantic state inventory for {node} failed: {source}; implement the selected provider's complete node-state inventory before capture or restore"
        )]
        NodeExecutionStateInventory {
            node: crate::NodeExecutionStatePath,
            #[source]
            source: std::sync::Arc<nxrt_ep_api::EpError>,
        },
        #[error("node execution-state visitor for {node} failed: {source}")]
        ExecutionStateVisitor {
            node: crate::NodeExecutionStatePath,
            #[source]
            source: Box<dyn std::error::Error + Send + Sync>,
        },
        #[error("portable node execution state is unsupported: {reason}")]
        UnsupportedExecutionState { reason: String },
        #[error(
            "CPU worker plan is unsupported: {reason}; keep a single executor or supply a supported external-mapped CPU graph"
        )]
        UnsupportedCpuWorkerPlan { reason: String },
        #[error(
            "fallback_execution_provider '{provider}' is bound to {device:?}; pass a CPU provider initialized with this session's memory resources"
        )]
        InvalidFallbackProvider {
            provider: String,
            device: nxrt_ir::DeviceId,
        },
        #[error("session not initialized")]
        NotInitialized,

        #[error("input not found: {name}")]
        InputNotFound { name: String },

        #[error("invalid model dimension overrides: {0}")]
        InvalidDimensionOverrides(String),

        #[error("invalid varying boundary extent: {0}")]
        InvalidVaryingBoundaryExtent(String),

        #[error("unknown session option: {key}")]
        UnknownOption { key: String },

        #[error("invalid value {value:?} for session option {key:?}: expected one of {expected}")]
        InvalidOption {
            key: String,
            value: String,
            expected: String,
        },

        #[error(
            "standard ONNX opset conversion failed: {diagnostics}; correct the listed nodes or set opset_conversion=none to retain their source revisions"
        )]
        OpsetConversion { diagnostics: String },

        #[error("no model source: set a path or bytes on the builder")]
        NoModelSource,

        #[error(transparent)]
        ParameterOverlay(#[from] nxrt_ir::parameter_overlay::ParameterOverlayError),

        #[error(
            "compiled adapter parameter {parameter:?} lost its original immutable source owner: {source}"
        )]
        ParameterBaseOwner {
            parameter: String,
            #[source]
            source: nxrt_loader::LoaderError,
        },

        #[error("execution provider unavailable: {0}")]
        ExecutionProviderUnavailable(String),

        #[error(
            "CUDA execution required by SessionRuntimePolicy::require_cuda, but CPU fallback is needed: \
             {unsupported_nodes}"
        )]
        HeterogeneousPlacementRequired { unsupported_nodes: String },

        #[error("CUDA kernel creation failed for {op_type} at {node}, opset {opset}: {source}")]
        CudaKernelCreationFailed {
            node: String,
            op_type: String,
            opset: OpsetVersion,
            source: nxrt_ep_api::EpError,
        },

        #[error("the ordered provider cannot cover the whole graph: {reason}")]
        OrderedProviderDeclined { reason: String },

        #[error(transparent)]
        ExecutionPolicy(Box<dyn std::error::Error + Send + Sync>),

        #[error(
            "the heterogeneous executor cannot run this graph or API safely: \
             {placement_summary}. The first #603 execution slice supports fully-static, \
             tensor-only acyclic graphs through ordinary run/run_outputs; unset \
             ONNX_GENAI_HETERO if you opted into mixed numeric placement"
        )]
        HeterogeneousExecutionUnsupported { placement_summary: String },

        #[error(
            "model source is preserved faithfully but is not executable by this runtime: {reason}"
        )]
        UnsupportedModel { reason: String },

        #[error(
            "unsupported operator {domain}::{op_type}: no available execution provider has a \
             kernel; node {node}, opset {opset}; decline reason: {reason}; consulted execution \
             providers (priority order): {execution_providers}. To fix: {remediation}",
            remediation = unsupported_op_remediation(*.opset, .domain)
        )]
        UnsupportedOp {
            op_type: String,
            domain: String,
            node: String,
            opset: OpsetVersion,
            reason: String,
            execution_providers: String,
        },

        #[error("value has a non-static (symbolic) shape and no binding to resolve it: {value}")]
        DynamicShape { value: String },

        #[error(
            "symbol {symbol} bound to conflicting sizes {first} and {second} across bound inputs"
        )]
        SymbolConflict {
            symbol: String,
            first: usize,
            second: usize,
        },

        #[error("input {name}: rank mismatch (graph declares rank {expected}, got {got})")]
        RankMismatch {
            name: String,
            expected: usize,
            got: usize,
        },

        #[error("no inferred shape for value {value} produced by op {op}")]
        UnresolvedShape { value: String, op: String },

        #[error(
            "{provider} executor {executor} provider artifacts are pending at readiness epoch \
             {readiness_epoch}: {reason}; no kernel execution or capture was started"
        )]
        ExecutionProviderArtifactsPending {
            provider: String,
            executor: u64,
            readiness_epoch: u64,
            reason: String,
        },

        #[error(
            "{provider} executor {executor} provider-artifact finalization failed at readiness \
             epoch {readiness_epoch}: {reason}; no kernel execution or capture was started"
        )]
        ExecutionProviderArtifactFinalizationFailed {
            provider: String,
            executor: u64,
            readiness_epoch: u64,
            reason: String,
        },
        #[error("cannot commit provider artifacts after staged buffer cleanup failed: {source}")]
        ArtifactCommitCleanupFailed {
            #[source]
            source: nxrt_ep_api::EpError,
        },

        #[error(
            "session build failed: {build}; exact provider-artifact rollback also failed: \
             {rollback}"
        )]
        ExecutionProviderArtifactRollbackFailed {
            #[source]
            build: Box<SessionError>,
            rollback: nxrt_ep_api::EpError,
        },

        #[error(
            "cannot size Native tensor storage for value '{value}' with dtype Undefined (dims {dims:?}): the element type is unresolved; run or fix ONNX type inference, or supply a valid explicit tensor type before execution"
        )]
        UnresolvedTensorType { value: String, dims: Vec<usize> },

        #[error(transparent)]
        Tensor(nxrt_tensor::TensorError),

        #[error(
            "op {op} produced {got} data-dependent output shape(s) but has {expected} output(s)"
        )]
        OutputShapeCountMismatch {
            op: String,
            expected: usize,
            got: usize,
        },

        #[error(
            "runtime broadcast shape resolution failed for node {node} ({domain}::{op_type}): \
             concrete input shapes {input_shapes:?} are not broadcast-compatible, so no valid \
             elementwise output shape exists. To fix: update the model or runtime inputs so each \
             aligned dimension is equal or one of them is 1"
        )]
        RuntimeBroadcastIncompatible {
            node: String,
            domain: String,
            op_type: String,
            input_shapes: Vec<Vec<usize>>,
        },

        #[error("input {name}: dtype mismatch (expected {expected}, got {got})")]
        DtypeMismatch {
            name: String,
            expected: String,
            got: String,
        },

        #[error("input {name}: shape mismatch (expected {expected:?}, got {got:?})")]
        ShapeMismatch {
            name: String,
            expected: Vec<usize>,
            got: Vec<usize>,
        },

        #[error("internal executor error: {0}")]
        Internal(String),

        #[error("Sequence op {op}: {reason}")]
        SequenceOp { op: String, reason: String },
        #[error("ONNX Optional operator {op}: {reason}")]
        OptionalOp { op: String, reason: String },

        #[error("control-flow op {op}: {reason}")]
        ControlFlow { op: String, reason: String },

        #[error(
            "EPContext reference node (main_context=0) has no matching primary \
             (source={source_key:?}, partition_name={partition_name:?})"
        )]
        DanglingEpContext {
            source_key: Option<String>,
            partition_name: Option<String>,
        },

        #[error(
            "EPContext export failed: operator {domain}::{op_type} at node {node} has \
             in-memory IR version {node_version}, but the graph-level opset_import for \
             domain '{domain}' is {graph_version}. Why: Node.version supports mixed-opset \
             graph rewrites in memory, but ONNX protobuf has no per-node version field, so \
             writing this graph would silently claim the wrong operator version. How to fix: \
             export before EP fusion, or disable the fusion for an export run"
        )]
        EpContextMixedNodeVersion {
            op_type: String,
            node: String,
            domain: String,
            node_version: u64,
            graph_version: String,
        },

        #[error(transparent)]
        Load(#[from] nxrt_loader::LoaderError),

        #[error(transparent)]
        Ep(#[from] nxrt_ep_api::EpError),

        #[error(transparent)]
        Ir(#[from] nxrt_ir::IrError),

        #[error(transparent)]
        Graph(#[from] nxrt_ir::GraphError),

        #[error(transparent)]
        Optimize(#[from] nxrt_ir::graph_rewrite::OptimizerError),

        #[error(transparent)]
        ShapeInfer(#[from] nxrt_shape_inference::ShapeInferError),
    }

    impl SessionError {
        pub(crate) fn shape_overflow(value: String, dims: Vec<usize>) -> Self {
            nxrt_tensor::TensorError::ShapeOverflow { value, dims }.into()
        }

        pub(crate) fn unsupported_op(
            node: &nxrt_ir::Node,
            node_id: nxrt_ir::NodeId,
            opset: u64,
            execution_providers: impl Into<String>,
            reason: impl Into<String>,
        ) -> Self {
            nxrt_executor::UnsupportedOperator::new(
                node,
                node_id,
                opset,
                execution_providers,
                reason,
            )
            .into()
        }
    }

    impl From<nxrt_executor::UnsupportedOperator> for SessionError {
        fn from(error: nxrt_executor::UnsupportedOperator) -> Self {
            Self::UnsupportedOp {
                op_type: error.op_type,
                domain: error.domain,
                node: error.node,
                opset: error.opset,
                reason: error.reason,
                execution_providers: error.execution_providers,
            }
        }
    }

    impl From<nxrt_executor::PreparationError> for SessionError {
        fn from(error: nxrt_executor::PreparationError) -> Self {
            use nxrt_executor::PreparationError as E;
            match error {
                E::Load(source) => Self::Load(source),
                E::Ep(source) => Self::Ep(source),
                E::ShapeInfer(source) => Self::ShapeInfer(source),
                E::Optimize(source) => Self::Optimize(source),
                E::Internal(reason) => Self::Internal(reason),
                E::DanglingEpContext {
                    source_key,
                    partition_name,
                } => Self::DanglingEpContext {
                    source_key,
                    partition_name,
                },
                E::EpContextMixedNodeVersion {
                    op_type,
                    node,
                    domain,
                    node_version,
                    graph_version,
                } => Self::EpContextMixedNodeVersion {
                    op_type,
                    node,
                    domain,
                    node_version,
                    graph_version,
                },
                E::UnsupportedOp(source) => (*source).into(),
            }
        }
    }

    impl From<nxrt_executor::RuntimeError> for SessionError {
        fn from(error: nxrt_executor::RuntimeError) -> Self {
            use nxrt_executor::RuntimeError as E;
            match error {
                E::NodeExecutionStateInventory { node, source } => {
                    Self::NodeExecutionStateInventory { node, source }
                }
                E::ExecutionStateVisitor { node, source } => {
                    Self::ExecutionStateVisitor { node, source }
                }
                E::UnsupportedExecutionState { reason } => {
                    Self::UnsupportedExecutionState { reason }
                }
                E::ExecutionProviderArtifactsPending {
                    provider,
                    executor,
                    readiness_epoch,
                    reason,
                } => Self::ExecutionProviderArtifactsPending {
                    provider,
                    executor,
                    readiness_epoch,
                    reason,
                },
                E::ExecutionProviderArtifactFinalizationFailed {
                    provider,
                    executor,
                    readiness_epoch,
                    reason,
                } => Self::ExecutionProviderArtifactFinalizationFailed {
                    provider,
                    executor,
                    readiness_epoch,
                    reason,
                },
                E::ArtifactCommitCleanupFailed { source } => {
                    Self::ArtifactCommitCleanupFailed { source }
                }
                E::CudaKernelCreationFailed {
                    node,
                    op_type,
                    opset,
                    source,
                } => Self::CudaKernelCreationFailed {
                    node,
                    op_type,
                    opset,
                    source,
                },
                E::UnsupportedOp(source) => (*source).into(),
                E::Internal(reason) => Self::Internal(reason),
                E::Ep(source) => Self::Ep(source),
                E::Preparation(source) => source.into(),
                E::Load(source) => Self::Load(source),
                E::Graph(source) => Self::Graph(source),
                E::Ir(source) => Self::Ir(source),
                E::ShapeInfer(source) => Self::ShapeInfer(source),
                E::Tensor(source) => source.into(),
                E::InputNotFound { name } => Self::InputNotFound { name },
                E::SymbolConflict {
                    symbol,
                    first,
                    second,
                } => Self::SymbolConflict {
                    symbol,
                    first,
                    second,
                },
                E::RankMismatch {
                    name,
                    expected,
                    got,
                } => Self::RankMismatch {
                    name,
                    expected,
                    got,
                },
                E::DtypeMismatch {
                    name,
                    expected,
                    got,
                } => Self::DtypeMismatch {
                    name,
                    expected,
                    got,
                },
                E::ShapeMismatch {
                    name,
                    expected,
                    got,
                } => Self::ShapeMismatch {
                    name,
                    expected,
                    got,
                },
                E::UnresolvedShape { value, op } => Self::UnresolvedShape { value, op },
                E::UnresolvedTensorType { value, dims } => {
                    Self::UnresolvedTensorType { value, dims }
                }
                E::OutputShapeCountMismatch { op, expected, got } => {
                    Self::OutputShapeCountMismatch { op, expected, got }
                }
                E::RuntimeBroadcastIncompatible {
                    node,
                    domain,
                    op_type,
                    input_shapes,
                } => Self::RuntimeBroadcastIncompatible {
                    node,
                    domain,
                    op_type,
                    input_shapes,
                },
                E::SequenceOp { op, reason } => Self::SequenceOp { op, reason },
                E::OptionalOp { op, reason } => Self::OptionalOp { op, reason },
                E::ControlFlow { op, reason } => Self::ControlFlow { op, reason },
                E::UnsupportedModel { reason } => Self::UnsupportedModel { reason },
                E::UnsupportedCpuWorkerPlan { reason } => Self::UnsupportedCpuWorkerPlan { reason },
                E::InvalidFallbackProvider { provider, device } => {
                    Self::InvalidFallbackProvider { provider, device }
                }
                E::OrderedProviderDeclined { reason } => Self::OrderedProviderDeclined { reason },
                E::ExecutionProviderArtifactRollbackFailed { build, rollback } => {
                    Self::ExecutionProviderArtifactRollbackFailed {
                        build: Box::new((*build).into()),
                        rollback,
                    }
                }
                E::Composition(error) => match error.downcast::<Self>() {
                    Ok(session) => *session,
                    Err(source) => Self::ExecutionPolicy(source),
                },
            }
        }
    }

    impl From<nxrt_tensor::TensorError> for SessionError {
        fn from(error: nxrt_tensor::TensorError) -> Self {
            match error {
                nxrt_tensor::TensorError::Ep(source) => Self::Ep(source),
                nxrt_tensor::TensorError::Ir(source) => Self::Ir(source),
                nxrt_tensor::TensorError::SequenceOp { op, reason } => {
                    Self::SequenceOp { op, reason }
                }
                other => Self::Tensor(other),
            }
        }
    }

    impl From<nxrt_tensor::sequence::SequenceError> for SessionError {
        fn from(error: nxrt_tensor::sequence::SequenceError) -> Self {
            nxrt_tensor::TensorError::from(error).into()
        }
    }

    /// Session `Result` alias.
    pub type Result<T> = std::result::Result<T, SessionError>;
}

use error::Result;

/// Metadata describing a model input or output (§20.2).
#[derive(Clone, Debug)]
pub struct IoMeta {
    pub name: String,
    pub dtype: DataType,
    pub shape: Shape,
}

/// Intent-based device preference (§20.4). The runtime maps this to concrete
/// EPs during `build`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DevicePreference {
    /// Pick the best available device automatically.
    #[default]
    Auto,
    /// Prefer CPU execution.
    Cpu,
    /// Prefer a GPU / accelerator, optionally by ordinal.
    Gpu { index: Option<u32> },
    /// Pin to a specific device class + ordinal.
    Explicit { device_type: DeviceType, index: u32 },
}

/// A shape to pre-compile kernels for at session init (§11.3).
#[derive(Clone, Debug)]
pub struct WarmupShape {
    pub input_name: String,
    pub shape: Vec<usize>,
}

/// Decoder-wide numeric precision for the session's decode graph.
///
/// This is a generic, model-agnostic knob selected via
/// [`SessionBuilder::decode_precision`]. The default,
/// [`DecodePrecision::Model`], runs the graph exactly as authored, so default
/// runtime behaviour is byte-identical to a build with no precision knob at all.
///
/// [`DecodePrecision::Fp16`] requests a whole-decoder fp32→fp16 rewrite (see
/// [`fp16_decode`]). It only takes effect on a GPU device and only for an
/// fp32-activation int4/block-32 quantized decoder (fp32-scale `MatMulNBits`);
/// for every other model — including native fp16-activation models — it is a
/// strict no-op, leaving the graph bit-identical.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecodePrecision {
    /// Run the decoder at the precision authored in the model graph (default).
    #[default]
    Model,
    /// Cast an fp32-activation int4/block-32 decoder to a fully fp16 graph so a
    /// GPU backend runs it through the fp16-fused decode kernels. No-op unless
    /// the session targets a GPU and the graph is fp32-activation quantized.
    Fp16,
}

/// Graph-optimization level for the session's `optimize` pipeline stage
/// (`docs/architecture/ORT2.md` §18). Selected via the generic `"optimization"` session
/// option (see [`SessionBuilder::option`]).
///
/// The default is [`OptimizationLevel::All`], running the device-independent
/// optimization stage (constant folding, dead-node elimination, pre-EP
/// `com.microsoft` lowering via
/// [`nxrt_optimizer::MicrosoftDomainLowering`], and portable
/// standard-ONNX `ai.onnx` opset 17–29 fusion via
/// [`nxrt_optimizer::StandardOpFusion`]). Set `"optimization"` to
/// `"none"` to make the device-independent `optimize` stage a no-op, or
/// `"basic"` to skip device-independent lowering and fusion. Provider-scoped
/// preparation and custom passes still run separately during executor
/// compilation.
///
/// This is a generic, model-agnostic knob — no level ever special-cases a model
/// name or op. Provider-private fused operators remain EP-scoped.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OptimizationLevel {
    /// No passes — the `optimize` stage is a strict no-op escape hatch.
    None,
    /// Structure-preserving passes only: constant folding then dead-node
    /// elimination. No operator lowering or fusion, so the op set the executor
    /// sees is a subset of the loaded graph's.
    Basic,
    /// The full device-independent pipeline (default): constant folding,
    /// dead-node elimination, pre-EP `com.microsoft` lowering via
    /// [`nxrt_optimizer::MicrosoftDomainLowering`], and portable
    /// standard-ONNX (`ai.onnx` opset 17–29) operator fusion via
    /// [`nxrt_optimizer::StandardOpFusion`]. Provider-scoped fusion
    /// still runs later through
    /// [`nxrt_ep_api::ExecutionProvider::custom_passes`].
    #[default]
    All,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum OpsetConversionPolicy {
    #[default]
    Auto,
    Strict,
    None,
}

impl OpsetConversionPolicy {
    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "strict" => Some(Self::Strict),
            "none" | "off" | "0" => Some(Self::None),
            _ => None,
        }
    }
}

impl OptimizationLevel {
    /// Parse the `"optimization"` option value. Accepts `"none"`, `"basic"`,
    /// and `"all"` (case-insensitive).
    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "0" => Some(Self::None),
            "basic" => Some(Self::Basic),
            "all" => Some(Self::All),
            _ => None,
        }
    }

    /// The optimizer passes this level enables, optionally disabling opset
    /// bumping (e.g. when EPContext export requires one serializable opset per
    /// domain). Empty for [`OptimizationLevel::None`].
    fn passes_for(
        self,
        allow_opset_bump: bool,
    ) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        use nxrt_optimizer::{ConstantFolding, DeadNodeElimination, StandardOpFusionConfig};
        match self {
            Self::None => Vec::new(),
            Self::Basic => vec![Box::new(ConstantFolding), Box::new(DeadNodeElimination)],
            Self::All => {
                nxrt_optimizer::standard_fusion_passes_with_config(StandardOpFusionConfig {
                    allow_opset_bump,
                    ..StandardOpFusionConfig::default()
                })
            }
        }
    }
}

pub use nxrt_loader::KeyedWeightFile;

type Provider = std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>;

/// Initialized native execution providers in descending priority.
///
/// The first provider is mandatory. The session never discovers additional
/// providers; the standalone CPU fallback follows the explicitly configured list.
#[derive(Clone)]
pub struct ExecutionProviderOrder {
    primary: Provider,
    additional: Vec<Provider>,
}

impl ExecutionProviderOrder {
    pub fn new(primary: Provider) -> Self {
        Self {
            primary,
            additional: Vec::new(),
        }
    }

    /// Append a lower-priority provider.
    pub fn then(mut self, provider: Provider) -> Self {
        self.additional.push(provider);
        self
    }
}

/// Explicit runtime execution policies supplied to [`SessionBuilder`].
///
/// `nxrt-session` does not read process-global GenAI configuration;
/// callers pass these policies explicitly via [`SessionBuilder::runtime_policy`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct SessionRuntimePolicy {
    /// Reject session build instead of falling back to CPU when CUDA cannot
    /// claim every executable node.
    pub require_cuda: bool,
    /// Log build-time and KV-pinning capture-disqualifying symbol diagnostics
    /// to stderr.
    pub log_growing_symbols: bool,
}

impl SessionRuntimePolicy {
    /// Set [`Self::require_cuda`].
    #[must_use]
    pub fn with_require_cuda(mut self, require_cuda: bool) -> Self {
        self.require_cuda = require_cuda;
        self
    }

    /// Set [`Self::log_growing_symbols`].
    #[must_use]
    pub fn with_log_growing_symbols(mut self, log_growing_symbols: bool) -> Self {
        self.log_growing_symbols = log_growing_symbols;
        self
    }
}

struct SessionExecutionConfig {
    load_limits: nxrt_loader::OnnxLoadLimits,
    runtime_policy: SessionRuntimePolicy,
    sibling_storage: Option<SiblingStoragePolicy>,
    providers: ExecutionProviderOrder,
    fallback_provider: Option<Provider>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    shared_weights: Option<std::sync::Arc<SharedWeightSessionGuard>>,
    placement_plan: Option<PlacementPlan>,
}

/// An admitted ONNX source with its graph, model metadata and weight owners.
/// Clone this source to build multiple Session shape profiles without rereading
/// the original model or remapping its external weights.
#[derive(Clone)]
pub struct PreparedSessionModel {
    graph: nxrt_ir::Graph,
    weights: std::sync::Arc<nxrt_loader::WeightStore>,
    model_dir: PathBuf,
    model_path: Option<PathBuf>,
    metadata: ModelMetadata,
}

impl PreparedSessionModel {
    /// Inspect the prepared IR graph before shape specialization or EP compilation.
    pub fn graph(&self) -> &nxrt_ir::Graph {
        &self.graph
    }
}

enum ModelSource {
    Path(PathBuf),
    Bytes(Vec<u8>),
    Bound(PreparedSessionModel),
    Keyed {
        graph: nxrt_ir::Graph,
        files: Vec<KeyedWeightFile>,
    },
}

/// How [`SessionBuilder`] selects execution providers.
#[non_exhaustive]
pub enum ExecutionPolicy {
    /// Auto-select a built-in execution provider for the requested hardware.
    Auto(DevicePreference),
    /// Use an explicit ordered list of execution providers instead of
    /// auto-selection.
    Explicit(ExecutionProviderOrder),
}

impl Default for ExecutionPolicy {
    fn default() -> Self {
        Self::Auto(DevicePreference::default())
    }
}

/// Builder for advanced session configuration (§20.6).
#[derive(Default)]
pub struct SessionBuilder {
    dimension_overrides: Vec<(String, usize, usize)>,
    varying_boundary_extents: Vec<(String, usize)>,
    load_limits: nxrt_loader::OnnxLoadLimits,
    runtime_policy: SessionRuntimePolicy,
    sibling_storage: Option<SiblingStoragePolicy>,
    model_source: Option<ModelSource>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    keyed_weight_files: Vec<KeyedWeightFile>,
    external_mapping_admission:
        Option<std::sync::Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>>,
    shared_external_mappings: Option<std::sync::Arc<std::sync::Mutex<nxrt_loader::WeightStore>>>,
    execution_policy: ExecutionPolicy,
    cpu_fallback_provider: Option<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>>,
    warmup_shapes: Vec<WarmupShape>,
    decode_precision: DecodePrecision,
    ep_context_cache_dir: Option<PathBuf>,
    weight_sharing_group: Option<SharedWeightGroup>,
    weight_sharing_profile_name: Option<String>,
    placement_control: Option<PlacementControl>,
    placement_cost_model: Option<PlacementCostModel>,
    options: HashMap<String, String>,
}

impl SessionBuilder {
    /// Fix a named model input or output axis at build time. Every occurrence
    /// of the same ONNX dimension symbol takes the supplied extent.
    /// A session built this way accepts inputs consistent with that shape.
    pub fn dimension_override(
        mut self,
        port: impl Into<String>,
        axis: usize,
        extent: usize,
    ) -> Self {
        self.dimension_overrides.push((port.into(), axis, extent));
        self
    }

    /// Declare that a named input or output axis can vary across invocations.
    /// Capture uses the axis's final symbol as a conservative shape dependency;
    /// it does not change shapes, allocation sizes, or legal input values.
    pub fn varying_boundary_extent(mut self, port: impl Into<String>, axis: usize) -> Self {
        self.varying_boundary_extents.push((port.into(), axis));
        self
    }

    /// Coarse limits applied before ONNX decoding and model expansion.
    /// These do not govern caller-created IR graphs or total process RSS.
    pub fn load_limits(mut self, limits: nxrt_loader::OnnxLoadLimits) -> Self {
        self.load_limits = limits;
        self
    }

    /// Supply explicit runtime execution policies (CUDA fallback rejection and
    /// capture-symbol diagnostics) instead of reading process-global config.
    pub fn runtime_policy(mut self, policy: SessionRuntimePolicy) -> Self {
        self.runtime_policy = policy;
        self
    }

    /// Select actual Host funding for optional executor header backing. Managed
    /// Engine callers must supply their existing Host/process capability.
    pub fn sibling_executor_storage(mut self, policy: SiblingStoragePolicy) -> Self {
        self.sibling_storage = Some(policy);
        self
    }

    pub fn new() -> Self {
        Self::default()
    }

    /// Require admission before opening or mapping each unique external weight file.
    /// The mapping retains its returned lease until the final shared store is dropped.
    pub fn external_weight_mapping_admission(
        mut self,
        admission: std::sync::Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>,
    ) -> Self {
        self.external_mapping_admission = Some(admission);
        self
    }

    /// Share already-admitted external file mappings across sibling sessions in
    /// the same package while preserving `read_model_binary` limits, `.textproto`
    /// support, and provider-aware function loading.
    pub fn shared_external_mappings(
        mut self,
        shared: std::sync::Arc<std::sync::Mutex<nxrt_loader::WeightStore>>,
    ) -> Self {
        self.shared_external_mappings = Some(shared);
        self
    }

    /// Load the model from a file path, replacing any previously configured model source.
    pub fn model(mut self, path: impl AsRef<Path>) -> Self {
        self.model_source = Some(ModelSource::Path(path.as_ref().to_path_buf()));
        self
    }

    /// Transfer encoded model ownership without an unchecked intermediate copy,
    /// replacing any previously configured model source. Admission is applied
    /// at build time using the final configured limits.
    pub fn model_bytes(mut self, bytes: Vec<u8>) -> Self {
        self.model_source = Some(ModelSource::Bytes(bytes));
        self
    }

    /// Supply an already loaded graph and its original weight owners,
    /// replacing any previously configured model source.
    pub fn model_graph(
        self,
        graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
    ) -> Self {
        self.prepared_model(PreparedSessionModel {
            graph,
            weights,
            model_dir: PathBuf::from("."),
            model_path: None,
            metadata: ModelMetadata::default(),
        })
    }

    /// Supply a previously loaded model with its original directory and metadata,
    /// replacing any previously configured model source.
    pub fn prepared_model(mut self, model: PreparedSessionModel) -> Self {
        self.model_source = Some(ModelSource::Bound(model));
        self
    }

    /// Admit and load the model without shape specialization or EP compilation.
    /// Keep the same primary provider when building profiles so model-local
    /// function lowering stays consistent with its capability declaration.
    pub fn prepare_model(mut self) -> Result<PreparedSessionModel> {
        let providers = self.resolve_providers()?;
        self.load_model_source(&providers.primary)
    }

    /// Bind caller-built IR to named original GGUF/SafeTensors sources before
    /// the ordinary optimization/provider pipeline, replacing any previously
    /// configured model source. No ONNX file is produced. Mapping admission,
    /// load limits and execution resources remain those of this builder; no
    /// standalone/default provider is constructed here.
    pub fn model_graph_with_keyed_weights(
        mut self,
        graph: nxrt_ir::Graph,
        files: Vec<KeyedWeightFile>,
    ) -> Self {
        self.model_source = Some(ModelSource::Keyed { graph, files });
        self
    }
    /// Retain explicitly prepared native arenas throughout this session.
    /// Child plans borrow these same scopes without per-run/expert admission.
    /// This is retained capacity, not an automatic idle-return policy.
    ///
    /// Cold executor construction binds the final loaded `WeightStore` sources
    /// into a fresh context while preserving this context and its existing
    /// sources. Every mapped source with a recognized `ResourceMappingAdmission`
    /// receipt must share this resource domain, even if unused by the graph;
    /// foreign-domain receipts fail construction. Unknown/custom receipts are
    /// not certified and remain eligible for copying. Binding does not repeat
    /// mapping funding or add per-run admission.
    pub fn execution_resources(
        mut self,
        resources: std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>,
    ) -> Self {
        self.execution_resources = Some(resources);
        self
    }

    /// Add a keyed GGUF or SafeTensors file for external initializers with no
    /// ONNX location. May be called more than once for a sharded weight set.
    pub fn keyed_weight_file(mut self, file: KeyedWeightFile) -> Self {
        self.keyed_weight_files.push(file);
        self
    }

    /// Set the provider selection policy, replacing any prior [`Self::device`],
    /// [`Self::execution_provider`], or [`Self::execution_providers`] call.
    pub fn execution_policy(mut self, policy: ExecutionPolicy) -> Self {
        self.execution_policy = policy;
        self
    }

    /// Auto-select a built-in provider for `pref`, replacing any previously
    /// configured explicit execution provider list.
    pub fn device(mut self, pref: DevicePreference) -> Self {
        self.execution_policy = ExecutionPolicy::Auto(pref);
        self
    }

    /// Use an explicitly constructed execution provider, replacing any prior
    /// [`Self::device`] or [`Self::execution_providers`] selection.
    ///
    /// For an explicitly trusted Device plugin (including CUDA), bind a
    /// [`plugin_interop::StrictDevicePluginSpec`] to a CPU staging provider
    /// using [`PluginExecutionProvider::new`]. This bypasses built-in CUDA
    /// construction; an exclusive plugin's load or claim failure does not
    /// select another provider. The session still exposes host-staged inputs
    /// and outputs, not resident allocations on the plugin's execution device.
    pub fn execution_provider(
        mut self,
        execution_provider: std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>,
    ) -> Self {
        self.execution_policy =
            ExecutionPolicy::Explicit(ExecutionProviderOrder::new(execution_provider));
        self
    }

    /// Replace any prior device or provider selection with this ordered
    /// provider list.
    pub fn execution_providers(mut self, providers: ExecutionProviderOrder) -> Self {
        self.execution_policy = ExecutionPolicy::Explicit(providers);
        self
    }

    /// CPU provider used for heterogeneous CPU node placement and whole-session
    /// CPU fallback. Its configured factories/resources are shared with every
    /// executor sibling.
    pub fn cpu_fallback_provider(
        mut self,
        provider: std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>,
    ) -> Self {
        self.cpu_fallback_provider = Some(provider);
        self
    }

    pub fn warmup(mut self, shapes: Vec<WarmupShape>) -> Self {
        self.warmup_shapes = shapes;
        self
    }

    /// Enable optional host-side `EPContext` disk caching in `dir`.
    ///
    /// When the primary provider is a [`PluginExecutionProvider`], `nxrt`
    /// hashes the specialized graph topology, resolved static shapes,
    /// initializers, and plugin options into a SHA-256 fingerprint, delegates
    /// compatibility validation (`ValidateCompiledModelCompatibilityInfo`) and
    /// binary serialization (`ep.context_enable=1` + `ep.context_file_path`)
    /// to the plugin EP, and reloads cached `*_ctx.onnx` files on subsequent
    /// runs.
    pub fn ep_context_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.ep_context_cache_dir = Some(dir.into());
        self
    }

    /// Select the decoder-wide numeric precision (see [`DecodePrecision`]).
    /// Defaults to [`DecodePrecision::Model`] (graph as authored); selecting
    /// [`DecodePrecision::Fp16`] opts into the fp32→fp16 decode rewrite, which
    /// only takes effect on a GPU fp32-activation quantized decoder.
    pub fn decode_precision(mut self, precision: DecodePrecision) -> Self {
        self.decode_precision = precision;
        self
    }

    /// Join a general cross-session [`SharedWeightGroup`] so immutable weights
    /// (keyed by content [`WeightId`]), EP-compiled weight artifacts, and
    /// multi-graph shared binary contexts are deduplicated across arbitrary
    /// sibling sessions (prefill + decode, multi-context buckets, speculative
    /// draft + verify, LoRA/overlay siblings, or concurrent serving sessions).
    pub fn weight_sharing_group(mut self, group: &SharedWeightGroup) -> Self {
        self.weight_sharing_group = Some(group.clone());
        self
    }

    /// Optional profile label identifying this session within its
    /// [`SharedWeightGroup`] and on-disk [`EpContextGroupManifest`] (e.g.
    /// `"prefill-ar64"`, `"decode-ar1"`, `"ar128"`).
    pub fn weight_sharing_profile_name(mut self, name: impl Into<String>) -> Self {
        self.weight_sharing_profile_name = Some(name.into());
        self
    }

    /// Attach dynamic caller [`PlacementControl`] (hard region pins, EP
    /// exclusions, exclusive EP requirement, device byte ceilings, latency vs.
    /// memory bias, KV placement policy, and phase overrides).
    pub fn placement_control(mut self, control: PlacementControl) -> Self {
        self.placement_control = Some(control);
        self
    }

    /// Supply a calibrated [`PlacementCostModel`] used when evaluating
    /// [`Self::placement_control`] during session construction.
    pub fn placement_cost_model(mut self, cost_model: PlacementCostModel) -> Self {
        self.placement_cost_model = Some(cost_model);
        self
    }

    /// Set a namespaced option. Unknown keys — and unknown values for a known
    /// key — are rejected at [`Self::build`].
    ///
    /// # Recognized options
    ///
    /// | Key                     | Values                       | Default  | Effect |
    /// |-------------------------|------------------------------|----------|--------|
    /// | `"optimization"`        | `"none"`, `"basic"`, `"all"` | `"all"`  | Graph optimization level (see [`OptimizationLevel`]). |
    /// | `"opset_conversion"`    | `"auto"`, `"strict"`, `"none"` | `"auto"` | Upgrade standard ONNX to opset 29 when proven compatible. |
    /// | `"ep.context_enable"`   | `"0"`/`"1"`/`"false"`/`"true"` | `"0"`  | Dump a `*_ctx.onnx` EPContext model after compile (§21.4 / §55.4). |
    /// | `"ep.context_file_path"`| any path                     | `<orig>_ctx.onnx` | Output path for the generated context model. |
    /// | `"ep.context_embed_mode"`| `"0"` (external) / `"1"` (embed) | `"1"` | How the compiled blob is stored in each EPContext node. |
    ///
    /// `"optimization"` = `"all"` (the default) runs constant folding,
    /// dead-node elimination, and portable standard-ONNX (`ai.onnx` opset
    /// 17–29) operator fusion. `"basic"` runs constant folding + dead-node
    /// elimination without fusion; `"none"` leaves the loaded graph untouched
    /// as a strict no-op escape hatch. When any pass runs, the session re-runs
    /// shape inference on the rewritten graph before compiling so
    /// fused/introduced nodes get inferred shapes.
    /// `"opset_conversion" = "strict"` requires a complete conversion; `"none"`
    /// retains the source versions. `"auto"` retains them with a diagnostic when
    /// conversion is unproven, and does not upgrade EPContext export models.
    pub fn option(mut self, key: &str, value: &str) -> Self {
        self.options.insert(key.to_string(), value.to_string());
        self
    }

    /// Parse every set session option in a single pass, rejecting any unknown
    /// key or unparseable value up front (no silent compat shim — an
    /// unrecognized key is a typo, never a no-op). Returns the resolved
    /// [`OptimizationLevel`] and the EPContext dump config (§21.4 / §55.5)
    /// driven by the `ep.context_*` keys.
    ///
    /// # Recognized keys
    ///
    /// * `"optimization"` → [`OptimizationLevel`] (`none` / `basic` / `all`).
    /// * `"ep.context_enable"` → [`EpContextDumpConfig::enable`]
    ///   (`1`/`0`/`true`/`false`, case-insensitive).
    /// * `"ep.context_file_path"` → [`EpContextDumpConfig::file_path`] (an empty
    ///   value clears it back to the `<orig>_ctx.onnx` default).
    /// * `"ep.context_embed_mode"` → [`EpContextDumpConfig::embed_mode`]
    ///   (`0` external file / `1` embed; any other value is rejected).
    fn parse_options(
        options: &HashMap<String, String>,
    ) -> Result<(
        OptimizationLevel,
        EpContextDumpConfig,
        OpsetConversionPolicy,
    )> {
        let mut level = OptimizationLevel::All;
        let mut ctx = EpContextDumpConfig::default();
        let mut conversion = OpsetConversionPolicy::Auto;
        for (key, value) in options {
            match key.as_str() {
                "optimization" => {
                    level = OptimizationLevel::parse(value).ok_or_else(|| {
                        SessionError::InvalidOption {
                            key: key.clone(),
                            value: value.clone(),
                            expected: "none, basic, all".to_string(),
                        }
                    })?;
                }
                "opset_conversion" => {
                    conversion = OpsetConversionPolicy::parse(value).ok_or_else(|| {
                        SessionError::InvalidOption {
                            key: key.clone(),
                            value: value.clone(),
                            expected: "auto, strict, none".to_string(),
                        }
                    })?;
                }
                "ep.context_enable" => {
                    ctx.enable = parse_bool_option(key, value)?;
                }
                "ep.context_file_path" => {
                    // Empty/unset ⇒ None (fall back to `<orig>_ctx.onnx`).
                    ctx.file_path = if value.trim().is_empty() {
                        None
                    } else {
                        Some(PathBuf::from(value))
                    };
                }
                "ep.context_embed_mode" => {
                    ctx.embed_mode = parse_embed_mode(key, value)?;
                }
                // No compat shim: an unrecognized key is a typo, not a silent
                // no-op.
                _ => return Err(SessionError::UnknownOption { key: key.clone() }),
            }
        }
        Ok((level, ctx, conversion))
    }

    /// Build the session: load → detect device → optimize → compile → allocate.
    ///
    /// The `optimize` stage is driven by the `"optimization"` session option and
    /// defaults to [`OptimizationLevel::All`]. Set `"optimization"` to `"none"`
    /// to make the device-independent `optimize` stage a no-op, or `"basic"` to
    /// run only constant folding and dead-node elimination; provider-scoped
    /// preparation and custom passes still run during executor compilation. When
    /// device-independent optimization is enabled the pipeline is:
    ///
    /// ```text
    /// load (+ loader shape inference)
    ///   → run optimizer passes (constant-fold / DCE / fusion)
    ///   → re-run shape inference on the rewritten graph
    ///   → compile (kernel per node) → allocate
    /// ```
    ///
    /// The re-inference step is essential: fusion can replace a multi-op
    /// decomposition (e.g. the 9-op LayerNorm) with a single fused node whose
    /// output has no inferred shape yet, and the compile/execute stages require
    /// every value to carry a resolved shape.
    ///
    /// Device selection keeps CPU as the default and selects CUDA only when
    /// explicitly requested in a CUDA-enabled build. "Compile" resolves a
    /// kernel per node into the shape-keyed cache.
    pub fn build(self) -> Result<InferenceSession> {
        self.build_prepared(None).map(|(session, _)| session)
    }

    /// Lower proven ordinary matrix updates before optimization and compilation.
    /// The returned port layout belongs to this exact loaded graph; source
    /// WeightStore ownership and the original model I/O values are preserved.
    pub fn build_with_parameter_overlays(
        self,
        sources: &[nxrt_ir::parameter_overlay::ParameterSource],
    ) -> Result<(
        InferenceSession,
        Vec<nxrt_ir::parameter_overlay::ParameterInputLayout>,
    )> {
        self.build_prepared(Some(sources))
    }

    fn resolve_providers(&mut self) -> Result<ExecutionProviderOrder> {
        // EP selection is graph-independent (it only inspects the requested
        // device / explicit override), so resolve it *before* loading. The
        // loader then keeps a function-call node as an op — instead of inlining
        // it into its body — whenever this EP's claim gate reports a fused kernel
        // for it (the general "keep-as-op iff a kernel claims it, else inline"
        // policy). With no fused kernel the predicate declines and inlining is
        // byte-identical to the default path.

        let mut span = trace_span("session.select_execution_provider", "session");
        let providers = match std::mem::take(&mut self.execution_policy) {
            ExecutionPolicy::Explicit(providers) => providers,
            ExecutionPolicy::Auto(device) => {
                ExecutionProviderOrder::new(select_execution_provider(&device)?)
            }
        };
        let ep = &providers.primary;
        if let Some(span) = span.as_mut() {
            span.set_args(
                Args::new()
                    .with("provider", ep.name().to_string())
                    .with("device", ep.device_type().trace_name().into_owned())
                    .with("device_index", ep.device_id().index as u64),
            );
        }
        Ok(providers)
    }

    fn load_model_source(&mut self, provider: &Provider) -> Result<PreparedSessionModel> {
        let keep_as_op = |node: &nxrt_ir::Node,
                          opset: u64,
                          dtypes: &[nxrt_ir::DataType],
                          function: &nxrt_ir::onnx::FunctionProto,
                          has_local_calls: bool| {
            provider.retains_model_function(node, opset, dtypes, function, has_local_calls)
        };
        let (graph, weights, model_dir, model_path, metadata) = match self.model_source.take() {
            Some(ModelSource::Bound(mut model)) => {
                if !self.keyed_weight_files.is_empty() {
                    return Err(nxrt_loader::LoaderError::GraphBuild(
                            "model_graph(graph, store) already supplies bound weight owners and cannot also use keyed_weight_file; use model_graph_with_keyed_weights(graph, files) to bind unresolved initializers, or supply only the original bound store".into(),
                        ).into());
                }
                model.graph.refresh_model_function_specializations();
                return Ok(model);
            }
            Some(ModelSource::Keyed { graph, mut files }) => {
                files.append(&mut self.keyed_weight_files);
                let (graph, weights) = nxrt_loader::bind_graph_keyed_weights(
                    graph,
                    &files,
                    self.external_mapping_admission.clone(),
                    &self.load_limits,
                )?;
                (
                    graph,
                    weights,
                    PathBuf::from("."),
                    None,
                    ModelMetadata::default(),
                )
            }
            Some(ModelSource::Path(path)) => {
                // The EPContext load path resolves `embed_mode=0` external blob
                // paths relative to the model file's directory (§55.3), so
                // retain it (same base dir the loader used for external data).
                let model_dir = path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."));
                let bytes = nxrt_loader::read_model_binary(&path, &self.load_limits)?;
                let metadata = {
                    let mut span = trace_span("load.model_metadata", "load");
                    let metadata = model_metadata_from_bytes(&bytes, &self.load_limits)?;
                    if let Some(span) = span.as_mut() {
                        span.set_args(
                            Args::new()
                                .bytes(bytes.len() as u64)
                                .with("metadata_props", metadata.metadata_props.len() as u64),
                        );
                    }
                    metadata
                };
                let (g, w) = if let Some(shared) = &self.shared_external_mappings {
                    nxrt_loader::load_model_bytes_with_keyed_weights_filtered_and_shared_mappings(
                        &bytes,
                        &model_dir,
                        &self.keyed_weight_files,
                        &keep_as_op,
                        self.external_mapping_admission.clone(),
                        shared,
                        &self.load_limits,
                    )?
                } else {
                    nxrt_loader::load_model_bytes_with_keyed_weights_filtered(
                        &bytes,
                        &model_dir,
                        &self.keyed_weight_files,
                        &keep_as_op,
                        self.external_mapping_admission.clone(),
                        &self.load_limits,
                    )?
                };
                (g, w, model_dir, Some(path), metadata)
            }
            Some(ModelSource::Bytes(bytes)) => {
                let metadata = {
                    let mut span = trace_span("load.model_metadata", "load");
                    let metadata = model_metadata_from_bytes(&bytes, &self.load_limits)?;
                    if let Some(span) = span.as_mut() {
                        span.set_args(
                            Args::new()
                                .bytes(bytes.len() as u64)
                                .with("metadata_props", metadata.metadata_props.len() as u64),
                        );
                    }
                    metadata
                };
                let (g, w) = nxrt_loader::load_model_bytes_with_keyed_weights_filtered(
                    &bytes,
                    ".",
                    &self.keyed_weight_files,
                    &keep_as_op,
                    self.external_mapping_admission.clone(),
                    &self.load_limits,
                )?;
                (g, w, PathBuf::from("."), None, metadata)
            }
            None => return Err(SessionError::NoModelSource),
        };
        Ok(PreparedSessionModel {
            graph,
            weights,
            model_dir,
            model_path,
            metadata,
        })
    }

    fn build_prepared(
        mut self,
        sources: Option<&[nxrt_ir::parameter_overlay::ParameterSource]>,
    ) -> Result<(
        InferenceSession,
        Vec<nxrt_ir::parameter_overlay::ParameterInputLayout>,
    )> {
        let (level, ep_context_config, opset_conversion) = Self::parse_options(&self.options)?;

        let target_is_gpu = match &self.execution_policy {
            ExecutionPolicy::Auto(device) => device_preference_is_gpu(device),
            ExecutionPolicy::Explicit(order) => !order.primary.device_type().is_host_accessible(),
        };
        let providers = self.resolve_providers()?;
        let PreparedSessionModel {
            mut graph,
            weights,
            model_dir,
            model_path,
            metadata: model_metadata,
        } = self.load_model_source(&providers.primary)?;
        executor::prepare_execution(&mut graph)?;
        shape_specialization::apply(&mut graph, &self.dimension_overrides)?;
        shape_specialization::declare_varying_extents(&mut graph, &self.varying_boundary_extents)?;

        let parameter_inputs = if let Some(sources) = sources.filter(|sources| !sources.is_empty())
        {
            let names = nxrt_ir::parameter_overlay::resolve_parameter_sources(&graph, sources)?;
            let lowered =
                nxrt_ir::parameter_overlay::plan_parameter_overlays(graph, &names)?.lower()?;
            let (lowered, inputs) = lowered.into_parts();
            graph = lowered;
            inputs
        } else {
            Vec::new()
        };

        // Decoder precision rewrite (opt-in). Applied here — on the freshly
        // loaded graph, before the I/O signature (`IoMeta`) is computed and
        // before EP optimization — so the KV/logits buffers and the executor
        // graph agree on the rewritten dtype. A strict no-op for the default
        // `DecodePrecision::Model`, for non-GPU devices, and for any graph that
        // is not an fp32-activation quantized decoder, so the default path and
        // native fp16 models stay bit-identical.
        {
            let nodes_before = graph.num_nodes();
            let mut span = trace_span("session.fp16_decode", "session");
            fp16_decode::maybe_convert_decode_fp16(
                &mut graph,
                &weights,
                self.decode_precision,
                target_is_gpu,
            );
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("nodes_before", nodes_before as u64)
                        .with("nodes_after", graph.num_nodes() as u64)
                        .with("device_gpu", target_is_gpu),
                );
            }
        }

        // Optimize stage (defaults to OptimizationLevel::All; "none" is a no-op).
        // When EPContext export is enabled, keep the graph at one serializable
        // opset per domain so export_ep_context never sees mixed Node.version values.
        optimize_graph(
            &mut graph,
            &weights,
            level,
            !ep_context_config.enable,
            opset_conversion,
            Some(ConversionProviders {
                order: &providers,
                cpu_fallback: self.cpu_fallback_provider.as_deref(),
                require_cuda: self.runtime_policy.require_cuda,
            }),
        )?;

        let mut providers = providers;
        let shared_weight_guard: Option<std::sync::Arc<SharedWeightSessionGuard>> =
            if let Some(group) = &self.weight_sharing_group {
                providers
                    .primary
                    .attach_shared_weight_group(group)
                    .map_err(SessionError::Ep)?;
                for extra in &providers.additional {
                    extra
                        .attach_shared_weight_group(group)
                        .map_err(SessionError::Ep)?;
                }
                let label = self
                    .weight_sharing_profile_name
                    .clone()
                    .or_else(|| {
                        model_path
                            .as_deref()
                            .and_then(Path::file_stem)
                            .and_then(|s| s.to_str())
                            .map(str::to_owned)
                    })
                    .unwrap_or_else(|| "session".to_owned());
                let guard = std::sync::Arc::new(group.attach_session(label));
                let mut deduplicated_inline: Vec<(
                    nxrt_ir::ValueId,
                    std::sync::Arc<nxrt_ir::TensorData>,
                )> = Vec::new();
                for (&vid, wref) in graph.initializers() {
                    if let Some(digest) = weights.content_digest(wref) {
                        let wid = WeightId::from_digest(digest);
                        let byte_len = weights.bytes(wref).map_or(0, |b| b.len());
                        let host_backing: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> =
                            match wref {
                                nxrt_ir::WeightRef::Inline(tensor) => {
                                    Some(std::sync::Arc::clone(tensor)
                                        as std::sync::Arc<dyn std::any::Any + Send + Sync>)
                                }
                                _ => weights.retained_bytes(wref).map(|tb| {
                                    std::sync::Arc::new(tb)
                                        as std::sync::Arc<dyn std::any::Any + Send + Sync>
                                }),
                            };
                        let reg = group.register_weight(
                            guard.as_ref(),
                            wid,
                            wref.dtype(),
                            wref.dims().to_vec(),
                            byte_len,
                            host_backing,
                        );
                        // Rebind duplicate inline initializers to the group's
                        // canonical `Arc<TensorData>` so sibling sessions truly
                        // share one physical host allocation.
                        if reg.was_deduplicated
                            && matches!(wref, nxrt_ir::WeightRef::Inline(_))
                            && let Some(canonical_any) = reg.canonical_backing
                            && let Ok(canonical_tensor) =
                                canonical_any.downcast::<nxrt_ir::TensorData>()
                            && canonical_tensor.dtype == wref.dtype()
                            && canonical_tensor.dims == wref.dims()
                        {
                            deduplicated_inline.push((vid, canonical_tensor));
                        }
                    }
                }
                for (vid, canonical_tensor) in deduplicated_inline {
                    graph.set_initializer(vid, nxrt_ir::WeightRef::Inline(canonical_tensor));
                }
                Some(guard)
            } else {
                None
            };

        let placement_plan = if let Some(mut control) = self.placement_control.take() {
            if control.shared_weight_group.is_none()
                && let Some(group) = &self.weight_sharing_group
            {
                control.shared_weight_group = Some(group.clone());
            }
            let candidates: Vec<EpCandidate> = std::iter::once(&providers.primary)
                .chain(providers.additional.iter())
                .enumerate()
                .map(|(idx, ep)| {
                    EpCandidate::from_provider(
                        nxrt_ep_api::EpId(idx as u32),
                        std::sync::Arc::clone(ep),
                    )
                })
                .collect();
            let mut planner = PlacementPlanner::new(candidates).with_control(control);
            if let Some(cost_model) = self.placement_cost_model.take() {
                planner = planner.with_cost_model(cost_model);
            }
            Some(planner.plan(&graph, Some(weights.as_ref()), &self.load_limits)?)
        } else {
            None
        };

        let mut pending_manifest_profile: Option<(PathBuf, String, EpContextProfileEntry)> = None;

        let plan_allows_primary_plugin_cache = placement_plan.as_ref().is_none_or(|plan| {
            plan.heterogeneous
                .node_placement
                .values()
                .all(|&ep| ep == nxrt_ep_api::EpId(0))
        });

        if let Some(cache_dir) = self.ep_context_cache_dir.as_deref()
            && plan_allows_primary_plugin_cache
            && parameter_inputs.is_empty()
            && !graph
                .nodes()
                .values()
                .any(|n| n.op_type == "EPContext" && n.domain() == "com.microsoft")
            && let Some(plugin) = providers
                .primary
                .as_any()
                .and_then(|any| any.downcast_ref::<PluginExecutionProvider>())
            && plugin.spec().options().get("ep.context_enable") != Some("1")
        {
            let cache = epcontext_cache::EpContextDiskCache::new(cache_dir);
            let key = cache.compute_fingerprint_with_group(
                &graph,
                &weights,
                plugin.spec(),
                self.weight_sharing_group.as_ref(),
            )?;
            let lookup = cache.lookup(
                &key,
                plugin.library().ok(),
                plugin.spec().registration(),
                plugin.spec().device_type(),
                plugin.spec().profile(),
            );
            let make_manifest_profile =
                |target_path: &Path| -> Result<Option<(PathBuf, String, EpContextProfileEntry)>> {
                    let Some(group) = &self.weight_sharing_group else {
                        return Ok(None);
                    };
                    let profile_name = self
                        .weight_sharing_profile_name
                        .clone()
                        .unwrap_or_else(|| key.as_str()[..16].to_owned());
                    let weight_ids = epcontext_cache::collect_graph_weight_ids(&graph, &weights)?
                        .into_iter()
                        .map(|id| id.to_hex())
                        .collect();
                    let now_secs = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_secs());
                    Ok(Some((
                        cache_dir.to_path_buf(),
                        group.group_id().to_owned(),
                        EpContextProfileEntry {
                            profile_name,
                            cache_key: key.clone(),
                            ctx_onnx_path: target_path.to_path_buf(),
                            compat_path: epcontext_cache::compat_sidecar_path(target_path),
                            plugin_provider: plugin.spec().provider_name().to_owned(),
                            weight_ids,
                            added_at_unix_secs: now_secs,
                        },
                    )))
                };
            let write_target = match lookup {
                epcontext_cache::EpContextCacheLookup::Hit(ctx_path) => {
                    if let Ok(reload_ep) = plugin.without_ep_context_dump() {
                        let mut reload_providers = providers.clone();
                        reload_providers.primary = std::sync::Arc::new(reload_ep);
                        let mut reload_builder = SessionBuilder::new()
                            .model(&ctx_path)
                            .execution_providers(reload_providers)
                            .load_limits(self.load_limits)
                            .runtime_policy(self.runtime_policy)
                            .warmup(self.warmup_shapes.clone());
                        for (port, axis, extent) in &self.dimension_overrides {
                            reload_builder =
                                reload_builder.dimension_override(port.clone(), *axis, *extent);
                        }
                        if let Some(storage) = self.sibling_storage.clone() {
                            reload_builder = reload_builder.sibling_executor_storage(storage);
                        }
                        if let Some(cpu) = self.cpu_fallback_provider.clone() {
                            reload_builder = reload_builder.cpu_fallback_provider(cpu);
                        }
                        if let Some(group) = &self.weight_sharing_group {
                            reload_builder = reload_builder.weight_sharing_group(group);
                        }
                        if let Some(profile_name) = &self.weight_sharing_profile_name {
                            reload_builder =
                                reload_builder.weight_sharing_profile_name(profile_name.clone());
                        }
                        reload_builder.execution_resources = self.execution_resources.clone();
                        if let Ok(mut cached_session) = reload_builder.build() {
                            cached_session.placement_plan = placement_plan;
                            if let Some((dir, group_id, profile_entry)) =
                                make_manifest_profile(&ctx_path)?
                            {
                                let manifest_cache = epcontext_cache::EpContextDiskCache::new(dir);
                                manifest_cache.register_group_profile(
                                    &group_id,
                                    profile_entry,
                                    None,
                                )?;
                            }
                            return Ok((cached_session, parameter_inputs));
                        }
                    }
                    // Cached entry failed to load (e.g. corrupt file or driver
                    // upgrade rejected it); fall back to fresh compile.
                    let _ = std::fs::remove_file(&ctx_path);
                    let _ = std::fs::remove_file(epcontext_cache::compat_sidecar_path(&ctx_path));
                    ctx_path
                }
                epcontext_cache::EpContextCacheLookup::Miss(entry) => entry.ctx_onnx_path,
            };
            if let Some(parent) = write_target.parent().filter(|p| !p.as_os_str().is_empty()) {
                let _ = std::fs::create_dir_all(parent);
            }
            pending_manifest_profile = make_manifest_profile(&write_target)?;
            let dump_ep = plugin
                .with_ep_context_cache_target(&write_target)
                .map_err(SessionError::Ep)?;
            providers.primary = std::sync::Arc::new(dump_ep);
        }

        let original_weights = std::sync::Arc::clone(&weights);
        let mut session = InferenceSession::from_parts_with_model_path(
            graph,
            weights,
            &model_dir,
            model_path,
            ep_context_config,
            model_metadata,
            SessionExecutionConfig {
                load_limits: self.load_limits,
                runtime_policy: self.runtime_policy,
                sibling_storage: self.sibling_storage,
                providers,
                fallback_provider: self.cpu_fallback_provider,
                execution_resources: self.execution_resources,
                shared_weights: shared_weight_guard,
                placement_plan,
            },
        )?;
        if let Some((cache_dir, group_id, profile_entry)) = pending_manifest_profile
            && profile_entry.ctx_onnx_path.is_file()
        {
            let cache = epcontext_cache::EpContextDiskCache::new(cache_dir);
            cache.register_group_profile(&group_id, profile_entry, None)?;
        }
        // Packed overlay capabilities are published only after the actual
        // provider has compiled the base without expanding its original matrix.
        for ports in &parameter_inputs {
            for (original, compiled) in ports.compiled_packed_sources(session.graph())? {
                original_weights
                    .validate_shared_backing(original, session.exec.core().weights(), compiled)
                    .map_err(|source| SessionError::ParameterBaseOwner {
                        parameter: ports.parameter().name().to_owned(),
                        source,
                    })?;
            }
        }
        if !self.warmup_shapes.is_empty() {
            let mut span = trace_span("session.warmup", "session");
            session.warmup(&self.warmup_shapes)?;
            if let Some(span) = span.as_mut() {
                span.set_args(Args::new().with("shape_count", self.warmup_shapes.len() as u64));
            }
        }
        Ok((session, parameter_inputs))
    }
}

/// Whether a [`DevicePreference`] targets a GPU / accelerator (non-host) device.
/// Used to gate GPU-only graph rewrites such as the fp16 decode precision mode.
fn device_preference_is_gpu(preference: &DevicePreference) -> bool {
    match preference {
        DevicePreference::Gpu { .. } => true,
        DevicePreference::Explicit { device_type, .. } => !device_type.is_host_accessible(),
        DevicePreference::Auto | DevicePreference::Cpu => false,
    }
}

fn select_execution_provider(
    preference: &DevicePreference,
) -> Result<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    match preference {
        // Keep the zero-config/default behavior CPU-only. CUDA is an explicit
        // opt-in until heterogeneous placement and fallback exist.
        DevicePreference::Auto | DevicePreference::Cpu => session_build::auto_detect_cpu_ep(),
        DevicePreference::Explicit {
            device_type: DeviceType::Cpu,
            index: 0,
        } => session_build::auto_detect_cpu_ep(),
        DevicePreference::Gpu { index } => cuda_execution_provider(index.unwrap_or(0)),
        DevicePreference::Explicit {
            device_type: DeviceType::Cuda,
            index,
        } => cuda_execution_provider(*index),
        #[cfg(target_os = "linux")]
        DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index,
        } => amdgpu_plugin_provider(*index),
        DevicePreference::Explicit { device_type, index } => {
            Err(SessionError::ExecutionProviderUnavailable(format!(
                "{device_type:?}:{index} is not implemented by nxrt-session"
            )))
        }
    }
}

#[cfg(target_os = "linux")]
fn amdgpu_plugin_provider(
    index: u32,
) -> Result<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    use nxrt_ep_api::abi::amdgpu_plugin::{
        AMDGPU_ORDINAL_OPTION, AMDGPU_PROVIDER_NAME, discover_amdgpu_plugin_library,
    };
    use nxrt_ep_api::abi::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, PluginSessionOptions,
        StrictDevicePluginSpec,
    };

    let library = discover_amdgpu_plugin_library()?;
    let options = PluginSessionOptions::new([(
        format!("nxrt.pre_factory.{AMDGPU_ORDINAL_OPTION}"),
        index.to_string(),
    )])?;
    // SAFETY: Explicit ROCm selection loads the trusted first-party image from
    // the installation, whose HIP transfers and kernels complete synchronously.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            library,
            None,
            AMDGPU_PROVIDER_NAME,
            DeviceType::Rocm,
            options,
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
    }?;
    let provider = PluginExecutionProvider::new(spec, session_build::auto_detect_cpu_ep()?)?;
    Ok(std::sync::Arc::new(provider))
}

/// Dynamically discover and wrap `nxrt-ep-cuda-plugin` as an
/// [`nxrt_ep_api::ExecutionProvider`] without statically linking
/// `nxrt-ep-cuda`.
///
/// Forwards registered wheel search roots (`set_cuda_plugin_search_paths`),
/// the target GPU `ordinal`, an optional [`nxrt_ep_api::offload::DeviceOffloadPolicy`],
/// and an optional host [`nxrt_memory_governor::MemoryGovernor`] via
/// `nxrt_ep_query_extensions_v1` (`configure` + `create_governed_factory`).
pub fn load_cuda_plugin_provider(
    ordinal: u32,
    offload_policy: Option<nxrt_ep_api::offload::DeviceOffloadPolicy>,
    governor: Option<std::sync::Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>>,
    cpu: std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>,
) -> Result<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    use nxrt_ep_api::abi::{
        GovernedDeviceMemory, PluginDeviceEnumeration, PluginDeviceFactory, PluginSessionOptions,
        cuda_plugin,
    };

    let library = cuda_plugin::discover_cuda_plugin_library()?;
    let entries: Vec<(String, String)> =
        cuda_plugin::cuda_plugin_pre_factory_pairs(ordinal, offload_policy)
            .map_err(|error| SessionError::ExecutionProviderUnavailable(error.to_string()))?
            .into_iter()
            .map(|(key, value)| (format!("nxrt.pre_factory.{key}"), value))
            .collect();
    let options = PluginSessionOptions::new(entries)?;
    let factory = match governor {
        Some(gov) => {
            let governed = GovernedDeviceMemory::new(ordinal, gov).map_err(|error| {
                SessionError::ExecutionProviderUnavailable(format!(
                    "cannot bind governed CUDA plugin memory on device {ordinal}: {error}"
                ))
            })?;
            PluginDeviceFactory::Governed(governed)
        }
        None => PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
    };
    // SAFETY: `discover_cuda_plugin_library` resolved a local first-party CUDA
    // plugin image (or explicit absolute `ONNX_GENAI_CUDA_EP_LIB` override).
    // `staged_device` preserves CPU fallback for unclaimed operators while
    // dispatching claimed subgraphs on CUDA.
    let spec = unsafe {
        nxrt_ep_api::abi::NativePluginSpec::staged_device(
            library,
            None,
            "cuda_ep",
            nxrt_ir::DeviceType::Cuda,
            options,
            factory,
        )
    }?;
    let provider = PluginExecutionProvider::new(spec, cpu)?;
    Ok(std::sync::Arc::new(provider))
}

#[cfg(feature = "cuda")]
fn cuda_execution_provider(
    index: u32,
) -> Result<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    let mut ep = nxrt_ep_cuda::CudaExecutionProvider::new(index)?;
    nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default())?;
    Ok(std::sync::Arc::new(ep))
}

#[cfg(not(feature = "cuda"))]
fn cuda_execution_provider(
    index: u32,
) -> Result<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    Err(SessionError::ExecutionProviderUnavailable(format!(
        "CUDA:{index} requested, but nxrt-session was built without the `cuda` feature"
    )))
}

fn model_metadata_from_bytes(
    bytes: &[u8],
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<ModelMetadata> {
    let model = nxrt_loader::proto::decode_model(bytes, limits)?;
    Ok(ModelMetadata {
        ir_version: model.ir_version,
        producer_name: model.producer_name,
        producer_version: model.producer_version,
        domain: model.domain,
        model_version: model.model_version,
        doc_string: (!model.doc_string.is_empty()).then_some(model.doc_string),
        graph_name: model.graph.map(|graph| graph.name).unwrap_or_default(),
        metadata_props: model
            .metadata_props
            .into_iter()
            .map(|entry| (entry.key, entry.value))
            .collect(),
    })
}

/// Parse a boolean-ish session-option value (§21.4). Accepts `1`/`0` and
/// `true`/`false` (case-insensitive), mirroring how ORT's C API treats its
/// `int`-typed `ep.context_enable` flag while also allowing the textual form.
/// Any other value is a typo, surfaced as [`SessionError::InvalidOption`].
fn parse_bool_option(key: &str, value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" => Ok(true),
        "0" | "false" => Ok(false),
        _ => Err(SessionError::InvalidOption {
            key: key.to_string(),
            value: value.to_string(),
            expected: "0, 1, true, false".to_string(),
        }),
    }
}

/// Parse the `ep.context_embed_mode` option (§21.4): `0` = external sidecar
/// file, `1` = embed the blob inline. Any other value is rejected with
/// [`SessionError::InvalidOption`] (mirroring [`OptimizationLevel::parse`]'s
/// fail-closed rejection rather than silently clamping).
fn parse_embed_mode(key: &str, value: &str) -> Result<u8> {
    match value.trim() {
        "0" => Ok(0),
        "1" => Ok(1),
        _ => Err(SessionError::InvalidOption {
            key: key.to_string(),
            value: value.to_string(),
            expected: "0, 1".to_string(),
        }),
    }
}

struct ConversionProviders<'a> {
    order: &'a ExecutionProviderOrder,
    cpu_fallback: Option<&'a dyn nxrt_ep_api::ExecutionProvider>,
    require_cuda: bool,
}

/// Run the optimizer passes selected by `level`, then re-run shape inference so
/// any rewritten values get a fully inferred shape/dtype before compile.
///
/// A no-op when `level` is [`OptimizationLevel::None`] — the graph is returned
/// untouched and no re-inference runs.
fn optimize_graph(
    graph: &mut nxrt_ir::Graph,
    weights: &std::sync::Arc<nxrt_loader::WeightStore>,
    level: OptimizationLevel,
    allow_opset_bump: bool,
    conversion: OpsetConversionPolicy,
    providers: Option<ConversionProviders<'_>>,
) -> Result<()> {
    if conversion == OpsetConversionPolicy::Strict && level != OptimizationLevel::All {
        return Err(SessionError::OpsetConversion {
            diagnostics: "strict conversion requires optimization=all; enable full optimization or select opset_conversion=none".into(),
        });
    }
    if level == OptimizationLevel::All
        && (conversion == OpsetConversionPolicy::Strict
            || (conversion == OpsetConversionPolicy::Auto && allow_opset_bump))
        && has_standard_nodes(graph)
    {
        match onnx_std::VersionConverter::new()
            .convert_graph_candidate(graph, onnx_std::TARGET_OPSET)
        {
            Ok((candidate, report)) if report.is_success() => {
                let decline = candidate.as_ref().and_then(|candidate| {
                    providers.as_ref().and_then(|providers| {
                        changed_provider_decline(
                            candidate, graph, weights, &report, providers, conversion,
                        )
                    })
                });
                if let Some(decline) = decline {
                    if conversion == OpsetConversionPolicy::Strict {
                        return Err(SessionError::OpsetConversion {
                            diagnostics: decline,
                        });
                    }
                    tracing::warn!(diagnostics = %decline, "retaining source ONNX opset after provider validation declined the conversion");
                } else {
                    if let Some(candidate) = candidate {
                        *graph = candidate;
                    }
                    if report.messages.is_empty() {
                        tracing::debug!(
                            source = report.source_opset,
                            target = report.target_opset,
                            converted = report.ops_converted,
                            decomposed = report.ops_decomposed,
                            "standard ONNX opset conversion"
                        );
                    } else {
                        tracing::warn!(source = report.source_opset, target = report.target_opset, diagnostics = %report.diagnostics(), "standard ONNX opset conversion succeeded with diagnostics");
                    }
                }
            }
            Ok((_, report)) if conversion == OpsetConversionPolicy::Strict => {
                return Err(SessionError::OpsetConversion {
                    diagnostics: report.diagnostics(),
                });
            }
            Ok((_, report)) => {
                tracing::warn!(source = report.source_opset, target = report.target_opset, diagnostics = %report.diagnostics(), "retaining source ONNX opset; set opset_conversion=none to suppress this diagnostic");
            }
            Err(error) if conversion == OpsetConversionPolicy::Strict => {
                return Err(SessionError::OpsetConversion {
                    diagnostics: error.to_string(),
                });
            }
            Err(error) => {
                tracing::warn!(%error, "retaining source ONNX opset; set opset_conversion=none to suppress this diagnostic");
            }
        }
    }
    let passes = level.passes_for(allow_opset_bump);
    if passes.is_empty() {
        return Ok(());
    }
    // Do not run optimizer passes on an already-invalid input graph; let the
    // session's structural validation / executor report the original graph error
    // instead of a misleading optimizer postcondition failure.
    if graph.validate().is_err() {
        return Ok(());
    }

    let registry = nxrt_shape_inference::InferenceRegistry::native_runtime_registry();
    let pass_ctx =
        nxrt_ir::graph_rewrite::PassContext::new().with_initializer_resolver(std::sync::Arc::new(
            nxrt_executor::WeightStoreInitializerResolver(std::sync::Arc::clone(weights)),
        ));
    let preserve_single_opset = !allow_opset_bump;
    loop {
        let nodes_before = graph.num_nodes();
        {
            let mut span = trace_span("session.optimize_graph", "session");
            if preserve_single_opset && nxrt_executor::validate_ep_context_opsets(graph).is_ok() {
                for pass in &passes {
                    let snapshot = graph.clone();
                    nxrt_optimizer::run_passes(graph, std::slice::from_ref(pass), &pass_ctx)?;
                    if nxrt_executor::validate_ep_context_opsets(graph).is_err() {
                        *graph = snapshot;
                    }
                }
            } else {
                nxrt_optimizer::run_passes(graph, &passes, &pass_ctx)?;
            }
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("passes", passes.len() as u64)
                        .with("nodes_before", nodes_before as u64)
                        .with("nodes_after_passes", graph.num_nodes() as u64),
                );
            }
        }

        // Re-infer shapes over the rewritten graph using the post-pass opset
        // imports (StandardOpFusion may bump the default-domain opset).
        // Best-effort on a clone so runtime-validated invalid op arguments
        // still surface at execution time rather than aborting session build.
        {
            let opset_imports = graph.opset_imports().clone();
            let mut span = trace_span("session.optimize_shape_inference", "session");
            let mut refreshed = graph.clone();
            if registry
                .infer_graph(
                    &mut refreshed,
                    &opset_imports,
                    nxrt_shape_inference::MergePolicy::Permissive,
                )
                .is_ok()
            {
                *graph = refreshed;
            }
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("nodes", graph.num_nodes() as u64)
                        .with("opset_domains", opset_imports.len() as u64),
                );
            }
        }

        // Shape inference can resolve a runtime tensor's geometry after its
        // shape arguments were folded. Revisit Shape consumers of those facts.
        if graph.num_nodes() >= nodes_before
            || !graph.nodes().values().any(|node| {
                node.is_default_domain()
                    && node.op_type == "Shape"
                    && node.input_values().next().is_some_and(|input| {
                        graph.try_value(input).is_some_and(|value| {
                            value
                                .tensor_shape()
                                .is_some_and(|shape| nxrt_ir::is_fully_static(shape))
                        })
                    })
            })
        {
            break;
        }
    }

    Ok(())
}

fn has_standard_nodes(graph: &nxrt_ir::Graph) -> bool {
    graph.nodes().values().any(|node| node.is_default_domain())
        || graph.nodes().values().any(|node| {
            node.attributes
                .iter()
                .any(|(name, attribute)| match attribute {
                    nxrt_ir::Attribute::Graph(body) => {
                        graph
                            .subgraph(node.id(), &nxrt_ir::GraphAttribute::single(name))
                            .is_none()
                            && has_standard_nodes(body)
                    }
                    nxrt_ir::Attribute::Graphs(bodies) => {
                        bodies.iter().enumerate().any(|(index, body)| {
                            graph
                                .subgraph(node.id(), &nxrt_ir::GraphAttribute::element(name, index))
                                .is_none()
                                && has_standard_nodes(body)
                        })
                    }
                    _ => false,
                })
        })
        || graph.subgraphs().values().any(has_standard_nodes)
        || graph
            .model_functions
            .values()
            .any(|function| has_standard_nodes(&function.body))
}

fn changed_provider_decline(
    graph: &nxrt_ir::Graph,
    original: &nxrt_ir::Graph,
    weights: &std::sync::Arc<nxrt_loader::WeightStore>,
    report: &onnx_std::ConvertReport,
    providers: &ConversionProviders<'_>,
    conversion: OpsetConversionPolicy,
) -> Option<String> {
    let order = providers.order;
    let alternatives_allowed =
        !providers.require_cuda && !order.primary.requires_exclusive_graph_claim();
    let additional = if alternatives_allowed {
        order.additional.as_slice()
    } else {
        &[]
    };
    let fallback = if alternatives_allowed {
        providers.cpu_fallback
    } else {
        None
    };
    let providers = std::iter::once(order.primary.as_ref())
        .chain(additional.iter().map(AsRef::as_ref))
        .chain(fallback)
        .collect::<Vec<_>>();
    let initializers =
        nxrt_executor::WeightStoreInitializerResolver(std::sync::Arc::clone(weights));
    let mut plugin_claims = HashMap::new();
    let mut admits = |index: usize,
                      provider: &dyn nxrt_ep_api::ExecutionProvider,
                      scope: &nxrt_ir::Graph,
                      node: &nxrt_ir::Node,
                      opset|
     -> std::result::Result<(), String> {
        let leaf = nxrt_executor::node_capability_at_opset(scope, node, opset, provider);
        if leaf.is_supported() {
            return Ok(());
        }
        if let Some(plugin) = provider
            .as_any()
            .and_then(|provider| provider.downcast_ref::<PluginExecutionProvider>())
        {
            // Leaf support sees only compiled plugin nodes. Preflight needs
            // the plugin's source-graph claim, once per provider and scope.
            let claimed = plugin_claims
                .entry((index, std::ptr::from_ref(scope)))
                .or_insert_with(|| {
                    plugin
                        .uncompiled_claims(scope, &initializers)
                        .map_err(|error| error.to_string())
                });
            match claimed {
                Ok(nodes) if nodes.contains(&node.id()) => return Ok(()),
                Err(error) => return Err(format!("could not query plugin graph claims: {error}")),
                Ok(_) => {}
            }
        }
        Err(leaf.reason().unwrap_or("no actionable claim reason").into())
    };
    for changed in &report.changed_nodes {
        let Some((scope, node)) = changed
            .resolve_scope(graph)
            .and_then(|scope| scope.try_node(changed.node_id).map(|node| (scope, node)))
        else {
            return Some(format!(
                "{}/node #{} ({}) could not be located for provider validation; retain the source opset",
                changed.scope, changed.node_id.0, changed.op_type
            ));
        };
        if !node.is_default_domain()
            || (additional.is_empty() && executor::executor_owns_node(node))
        {
            continue;
        }
        let opset = scope
            .effective_opset(node)
            .unwrap_or(u64::from(onnx_std::TARGET_OPSET));
        let mut reasons = Vec::new();
        let mut supported = false;
        for (index, &provider) in providers.iter().enumerate() {
            if let Err(reason) = admits(index, provider, scope, node, opset) {
                reasons.push(format!("{}: {reason}", provider.name()));
            } else {
                supported = true;
                if index > 0
                    && let Some(source) = changed.source_version
                {
                    let Some((old_scope, old_node)) =
                        changed.resolve_scope(original).and_then(|scope| {
                            scope.try_node(changed.node_id).map(|node| (scope, node))
                        })
                    else {
                        return Some(format!(
                            "{}/node #{} ({}) could not be located in the source graph for provider validation; retain the source opset",
                            changed.scope, changed.node_id.0, changed.op_type
                        ));
                    };
                    if let Some((_, earlier)) =
                        providers[..index].iter().enumerate().find(|&(rank, &ep)| {
                            admits(rank, ep, old_scope, old_node, u64::from(source)).is_ok()
                        })
                    {
                        let movement = format!(
                            "{}/node #{} '{}' ({}) would move from higher-priority provider '{}' at opset {source} to '{}' at opset {opset}: {}",
                            changed.scope,
                            node.id().0,
                            node.name,
                            node.op_type,
                            earlier.name(),
                            provider.name(),
                            reasons.join("; ")
                        );
                        if conversion == OpsetConversionPolicy::Auto {
                            return Some(format!(
                                "{movement}; use strict conversion to allow this provider change"
                            ));
                        }
                        tracing::warn!(diagnostics = %movement, "strict ONNX opset conversion changes provider support");
                    }
                }
                break;
            }
        }
        if !supported {
            return Some(format!(
                "{}/{} ({} opset {opset}) is unsupported after conversion: {}; retain the source opset or select a provider that implements the changed operator at the target opset",
                changed.scope,
                if node.name.is_empty() {
                    format!("#{} ({})", node.id().0, node.op_type)
                } else {
                    node.name.clone()
                },
                node.op_type,
                reasons.join("; ")
            ));
        }
    }
    None
}

/// Coarse traffic phase selected by a BlockQuantizedMoE observer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockQuantizedMoeTrafficPhase {
    Load,
    Warmup,
    Prefill,
    Decode,
}

/// Request identity used to arm session-owned BlockQuantizedMoE traffic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQuantizedMoeTrafficConfig {
    pub request_id: u32,
}

/// One explicit phase snapshot from the production device record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQuantizedMoeTrafficSnapshot {
    pub phase: BlockQuantizedMoeTrafficPhase,
    pub request_id: u32,
    pub traffic: nxrt_ep_api::BlockQuantizedMoeTraffic,
}

/// Exclusive session/request owner for FreeToken-style BlockQuantizedMoE
/// observability. The borrow prevents arm/disarm from racing execution, while
/// captured graphs retain the exact immutable device record they reference.
///
/// ```compile_fail
/// # use nxrt_session::{
/// #     BlockQuantizedMoeTrafficConfig, InferenceSession,
/// # };
/// # fn concurrent_reconfiguration(session: &mut InferenceSession) {
/// let observer = session
///     .observe_block_quantized_moe_traffic(BlockQuantizedMoeTrafficConfig {
///         request_id: 1,
///     })
///     .unwrap();
/// let _ = session.run_with_device_bindings(&[], &mut []);
/// drop(observer);
/// # }
/// ```
pub struct BlockQuantizedMoeTrafficObserver<'a> {
    session: &'a mut InferenceSession,
    phase: BlockQuantizedMoeTrafficPhase,
    request_id: u32,
    active: bool,
}

impl BlockQuantizedMoeTrafficObserver<'_> {
    pub fn reset_phase(&mut self, phase: BlockQuantizedMoeTrafficPhase) -> Result<()> {
        self.session
            .exec
            .core_mut()
            .finish_device_validation_boundary()?;
        self.session
            .exec
            .core_mut()
            .reset_block_quantized_moe_traffic()?;
        self.phase = phase;
        Ok(())
    }

    pub fn snapshot(&mut self) -> Result<BlockQuantizedMoeTrafficSnapshot> {
        self.session
            .exec
            .core_mut()
            .finish_device_validation_boundary()?;
        Ok(BlockQuantizedMoeTrafficSnapshot {
            phase: self.phase,
            request_id: self.request_id,
            traffic: self
                .session
                .exec
                .core()
                .snapshot_block_quantized_moe_traffic()?,
        })
    }

    pub fn prepare_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<WorkspacePreparationReport> {
        self.session.prepare_with_device_bindings(inputs, bindings)
    }

    pub fn warmup(&mut self, shapes: &[WarmupShape]) -> Result<()> {
        self.session.warmup(shapes)
    }

    pub fn run_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.session.exec.run_with_device_bindings(inputs, bindings)
    }

    pub fn try_capture_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        self.session
            .exec
            .try_capture_with_device_bindings(inputs, bindings)
    }

    pub fn replay_device_graph(&mut self, bindings: &mut [DeviceIoBinding]) -> Result<bool> {
        self.session.exec.replay_device_graph(bindings)
    }

    pub fn reset_device_graph(&mut self) -> Result<bool> {
        self.session.exec.reset_device_graph()
    }

    pub fn finish(mut self) -> Result<()> {
        self.cleanup()
    }

    fn cleanup(&mut self) -> Result<()> {
        let validation = self
            .session
            .exec
            .core_mut()
            .finish_device_validation_boundary();
        let disarm = self
            .session
            .exec
            .core_mut()
            .disarm_block_quantized_moe_traffic();
        if disarm.is_ok() {
            self.active = false;
        }
        match (validation, disarm) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error.into()),
            (Err(validation), Err(disarm)) => Err(SessionError::Internal(format!(
                "BlockQuantizedMoE observer validation failed: {validation}; cleanup also failed: \
                 {disarm}"
            ))),
        }
    }
}

impl Drop for BlockQuantizedMoeTrafficObserver<'_> {
    fn drop(&mut self) {
        if self.active
            && let Err(error) = self.cleanup()
        {
            eprintln!(
                "[nxrt-session] BlockQuantizedMoE observer drop observed a cleanup \
                 failure after attempting validation and graph-safe disarm: {error}"
            );
        }
    }
}

/// A loaded model ready to run inference (§20.2).
/// Loaded, executable inference session.
///
/// Executor artifact authority is private to the native runtime and cannot be
/// named through the session API:
///
/// ```compile_fail
/// use nxrt_session::executor::ExecutorArtifactConfig;
/// ```
pub struct InferenceSession {
    inputs: Vec<IoMeta>,
    outputs: Vec<IoMeta>,
    model_metadata: ModelMetadata,
    exec: session_plan::SessionPlan,
    runtime_policy: SessionRuntimePolicy,
    /// Decode-specialized sibling executor whose single-trip recurrent `Scan`
    /// bodies are inlined into the parent graph (Inc-1b PR-2). Built lazily and
    /// only when [`InferenceSession::enable_decode_inline`] is called on a model
    /// that is on the hybrid single-trip Scan path; `None` otherwise (the
    /// default), so no sibling heap backing or header grant exists until an
    /// eligible plan is actually built. It
    /// shares `exec`'s `Arc<WeightStore>` and `Arc<dyn ExecutionProvider>`, so a
    /// decode step routed to it binds the identical persistent state buffers.
    decode_inline_exec: Option<sibling_storage::OwnedSibling>,
    /// Verify-dedicated sibling executor for native MTP self-speculative decode
    /// (built lazily by [`InferenceSession::enable_verify_sibling`]). Runs the
    /// fixed M=k+1 verify forward with its OWN interior device-buffer arena so
    /// the M=2 verify's JIT-sized interior scratch is never resized by the
    /// interleaved M=1 base decode on `exec` (the shared-arena clobber that made
    /// the verify capture decline). Shares `exec`'s `Arc<WeightStore>` and
    /// `Arc<dyn ExecutionProvider>`, so a verify step routed here binds the
    /// identical persistent external KV/recurrent-state buffers; it drives the
    /// EP's [`DeviceGraphSlot::Verify`] slot, independent of `exec`'s `Primary`
    /// M=1 decode graph. `None` (the default) for every non-MTP session, so an
    /// ordinary session has no sibling heap backing or header grant.
    verify_exec: Option<sibling_storage::OwnedSibling>,
    /// EPContext dump config parsed from the `ep.context_*` session options
    /// (§21.4). Drives [`InferenceSession::export_ep_context`]; disabled by
    /// default so an ordinary session never touches the dump path.
    ep_context_config: EpContextDumpConfig,
    sibling_storage: Option<SiblingStoragePolicy>,
    /// RAII membership handle keeping this session's references in its
    /// [`SharedWeightGroup`] alive until the session drops.
    shared_weights: Option<std::sync::Arc<SharedWeightSessionGuard>>,
    /// Explicit inspectable [`PlacementPlan`] when built with
    /// [`SessionBuilder::placement_control`].
    placement_plan: Option<PlacementPlan>,
}

fn io_meta(graph: &nxrt_ir::Graph, values: &[nxrt_ir::ValueId]) -> Vec<IoMeta> {
    values
        .iter()
        .map(|&vid| {
            let v = graph.value(vid);
            IoMeta {
                name: v.name.clone().unwrap_or_default(),
                dtype: v.dtype(),
                shape: v.shape().to_vec(),
            }
        })
        .collect()
}

impl InferenceSession {
    /// Borrow declared initial codecs without mutating live kernel progression.
    /// This is a reset/cold-owner boundary, not an implicit per-request reseed.
    pub fn visit_initial_node_execution_states(
        &self,
        mut visitor: impl FnMut(
            &NodeExecutionStatePath,
            &dyn nxrt_ep_api::NodeRunState,
        ) -> NodeStateVisitResult,
    ) -> Result<()> {
        if self.decode_inline_exec.is_some() || self.verify_exec.is_some() {
            return Err(SessionError::UnsupportedExecutionState {
                reason: "initial node state requires explicit sibling provenance; implement a complete logical-node inventory before resetting this session".into(),
            });
        }
        self.exec.require_selected(|| SessionError::UnsupportedExecutionState {
            reason: "initial heterogeneous state requires explicit provider-state transfer participants before capture or restore".into(),
        })?;
        Ok(self
            .exec
            .core()
            .visit_initial_node_execution_states(&mut visitor)?)
    }
    /// Borrow every semantic node-state codec under exclusive session access.
    /// The visitor admits and supplies its own payload/undo storage; this method
    /// does not allocate serialized buffers or certify a full workflow snapshot.
    /// Provider inventory is resolved before invoking the first visitor.
    pub fn visit_node_execution_states(
        &mut self,
        mut visitor: impl FnMut(
            &NodeExecutionStatePath,
            &dyn nxrt_ep_api::NodeRunState,
        ) -> NodeStateVisitResult,
    ) -> Result<()> {
        if self.decode_inline_exec.is_some() || self.verify_exec.is_some() {
            return Err(SessionError::UnsupportedExecutionState {
                reason: "node execution-state access requires explicit sibling provenance; disable inline/verify executors or supply a complete shared logical-node inventory before capture or restore".into(),
            });
        }
        self.exec.require_selected(|| SessionError::UnsupportedExecutionState {
            reason: "heterogeneous state requires explicit provider-state transfer participants before capture or restore".into(),
        })?;
        Ok(self
            .exec
            .core_mut()
            .visit_node_execution_states(&mut visitor)?)
    }
    /// Original canonical initializer owners, independent of optimized graph
    /// liveness. Sharing this store retains existing mapping grants and inline
    /// payloads; it does not admit additional payload allocations.
    pub fn initializer_store(&self) -> &std::sync::Arc<nxrt_loader::WeightStore> {
        self.exec.core().weights()
    }

    /// Primary entry point: load a model with auto device detection.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::builder().model(path).build()
    }

    /// Load a model from an in-memory buffer.
    pub fn load_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::builder().model_bytes(bytes).build()
    }

    /// Build a session directly from an in-memory IR [`Graph`](nxrt_ir::Graph).
    ///
    /// Initializer bytes are read from the graph's inline [`WeightRef`]s, so no
    /// on-disk model or weight store is required. Useful for programmatically
    /// constructed graphs and tests.
    pub fn from_graph(mut graph: nxrt_ir::Graph) -> Result<Self> {
        let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
        let providers = ExecutionProviderOrder::new(session_build::auto_detect_cpu_ep()?);
        optimize_graph(
            &mut graph,
            &weights,
            OptimizationLevel::All,
            true,
            OpsetConversionPolicy::Auto,
            Some(ConversionProviders {
                order: &providers,
                cpu_fallback: None,
                require_cuda: false,
            }),
        )?;
        // No on-disk model: `embed_mode=0` external EPContext blobs resolve
        // relative to the current directory (consistent with the loader's
        // in-memory `base_dir` default).
        Self::from_parts(
            graph,
            weights,
            Path::new("."),
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers,
                fallback_provider: None,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
    }

    /// Build a session from an in-memory IR [`Graph`](nxrt_ir::Graph)
    /// with a caller-supplied execution provider and weight store.
    ///
    /// Like [`Self::from_graph`] but lets the caller choose the execution
    /// provider (e.g. a native CUDA EP) and supply the [`WeightStore`] whose
    /// mmap backs the graph's initializer [`WeightRef`]s. This is how the MTP
    /// draft LM-head projection reuses the target model's already-loaded int4
    /// `MatMulNBits` initializers zero-copy on the native CUDA EP, without
    /// re-exporting a sidecar or dequantising the weight host-side.
    /// `fallback` supplies the initialized CPU provider and its session resources;
    /// `None` selects the standalone CPU defaults if fallback is needed.
    pub fn from_graph_with_provider(
        graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
        provider: std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>,
        fallback: Option<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>>,
    ) -> Result<Self> {
        Self::from_graph_with_providers(
            graph,
            weights,
            model_dir,
            ExecutionProviderOrder::new(provider),
            fallback,
        )
    }

    /// Build a session from in-memory IR with explicitly ordered native providers.
    ///
    /// The ordered path prefers a whole-graph provider. Numeric partitioning
    /// still requires `ONNX_GENAI_HETERO=1` and the supported static subset.
    pub fn from_graph_with_providers(
        mut graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
        providers: ExecutionProviderOrder,
        fallback: Option<Provider>,
    ) -> Result<Self> {
        optimize_graph(
            &mut graph,
            &weights,
            OptimizationLevel::All,
            true,
            OpsetConversionPolicy::Auto,
            Some(ConversionProviders {
                order: &providers,
                cpu_fallback: fallback.as_deref(),
                require_cuda: false,
            }),
        )?;
        Self::from_parts(
            graph,
            weights,
            model_dir,
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers,
                fallback_provider: fallback,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
    }

    fn from_parts(
        graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
        ep_context_config: EpContextDumpConfig,
        model_metadata: ModelMetadata,
        execution: SessionExecutionConfig,
    ) -> Result<Self> {
        Self::from_parts_with_model_path(
            graph,
            weights,
            model_dir,
            None,
            ep_context_config,
            model_metadata,
            execution,
        )
    }

    fn from_parts_with_model_path(
        graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
        model_path: Option<PathBuf>,
        ep_context_config: EpContextDumpConfig,
        model_metadata: ModelMetadata,
        execution: SessionExecutionConfig,
    ) -> Result<Self> {
        let SessionExecutionConfig {
            load_limits,
            runtime_policy,
            sibling_storage,
            providers,
            fallback_provider,
            execution_resources,
            shared_weights,
            placement_plan,
        } = execution;
        // Establish the canonical-domain invariant for programmatically built
        // graphs (the loader already normalizes at proto-materialization time):
        // the default ONNX domain is `""`, never `"ai.onnx"`. The executor and
        // validators rely on this, comparing `domain.is_empty()` directly.
        let mut graph = graph;
        executor::prepare_execution(&mut graph)?;
        {
            let mut span = trace_span("session.normalize_validate", "session");
            graph.normalize_domains();

            nxrt_loader::validate_model_for_native_execution(&graph)?;
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("nodes", graph.num_nodes() as u64)
                        .with("values", graph.values().len() as u64),
                );
            }
        }

        let (inputs, outputs) = {
            let mut span = trace_span("session.io_meta", "session");
            let inputs = io_meta(&graph, graph.inputs());
            let outputs = io_meta(&graph, graph.outputs());
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("inputs", inputs.len() as u64)
                        .with("outputs", outputs.len() as u64),
                );
            }
            (inputs, outputs)
        };
        // EPContext consume path (§55.3): restore any pre-compiled EP contexts
        // before building the executor. Dispatch is a pure `source`-key lookup
        // over the session's selected EP, so a model carrying EPContext nodes
        // for an unloaded compiled EP fails with a clear `NoEpForContext`. The
        // executor then bypasses these nodes (they are pre-compiled, never run
        // as ordinary kernels).
        let ep = &providers.primary;
        if ep.handles_ep_context_in_custom_passes() {
            epcontext::validate_ep_context_nodes_before_plugin(&graph, model_dir)?;
        } else {
            let eps: [(nxrt_ep_api::EpId, &dyn nxrt_ep_api::ExecutionProvider); 1] =
                [(nxrt_ep_api::EpId(0), ep.as_ref())];
            let mut span = trace_span("session.epcontext_restore", "session");
            epcontext::load_ep_context_nodes(&graph, model_dir, &eps)?;
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("provider", ep.name().to_string())
                        .with("model_dir", model_dir.display().to_string()),
                );
            }
        }

        let exec = {
            let mut span = trace_span("session.executor_build", "session");
            let exec = crate::session_build::build_ordered(
                graph,
                weights,
                providers,
                fallback_provider,
                execution_resources,
                runtime_policy,
                ep_context_config.enable,
                &load_limits,
                model_path,
                shared_weights.clone(),
                placement_plan.as_ref().map(|p| p.heterogeneous.clone()),
            )?;
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new().with("cache_entries", exec.core().cache_stats().entries as u64),
                );
            }
            exec
        };
        Ok(Self {
            inputs,
            outputs,
            model_metadata,
            // A mixed result uses a Host scaffold, not a CUDA-only executor.
            runtime_policy: runtime_policy
                .with_require_cuda(runtime_policy.require_cuda && !exec.is_mixed()),
            exec,
            decode_inline_exec: None,
            sibling_storage,
            verify_exec: None,
            ep_context_config,
            shared_weights,
            placement_plan,
        })
    }

    /// Return the [`SharedWeightGroup`] this session participates in, if any.
    pub fn weight_sharing_group(&self) -> Option<&SharedWeightGroup> {
        self.shared_weights
            .as_deref()
            .map(SharedWeightSessionGuard::group)
    }

    /// Return the inspectable [`PlacementPlan`] computed during session build,
    /// if [`SessionBuilder::placement_control`] was supplied.
    pub fn placement_plan(&self) -> Option<&PlacementPlan> {
        self.placement_plan.as_ref()
    }

    /// Start a configuration builder.
    pub fn builder() -> SessionBuilder {
        SessionBuilder::new()
    }

    /// Visit directly managed resident/shared primary-executor handles without
    /// allocating a collection. This is not a complete arena/kernel/provider or
    /// sibling-executor inventory. Borrowed/unmanaged handles are omitted; do
    /// not infer an allocation's absence or residency solely from this view.
    pub fn visit_primary_managed_buffers<'a>(
        &'a self,
        mut visitor: impl FnMut(SessionBufferAllocation<'a>),
    ) {
        self.exec.core().visit_primary_managed_buffers(&mut visitor);
    }

    /// Run inference with named inputs, returning the graph outputs in order.
    pub fn run(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<Tensor>> {
        self.exec.run(inputs)
    }

    /// Run with contiguous host bytes whose owner remains borrowed until return.
    /// Applies the same alignment, immutable-use, dtype and shape guards as
    /// `run`; padding is excluded and input aliases are removed on unwind too.
    /// Uses ordinary storage planning: executor-owned input staging may remain
    /// allocated across calls. This differs from `run_scoped_host_inputs`, whose
    /// eligible Host inputs enter the invocation-scoped external-binding path.
    /// Heterogeneous plans require owned Tensor inputs via `run`.
    pub fn run_host_inputs(&mut self, inputs: &[(&str, HostTensorRef<'_>)]) -> Result<Vec<Tensor>> {
        self.exec.run_host_inputs(inputs)
    }

    /// Execute with invocation-scoped Host inputs. Eligible aligned read-only
    /// inputs become external loans and do not resize executor-owned input
    /// staging. Inputs also published as graph outputs retain the existing
    /// owned-staging fallback. Every loan ends on return, error or unwind;
    /// scoped addresses cannot enter capture/replay or pinned workspace lanes.
    /// Requires one Host provider and tensor graph outputs.
    pub fn run_scoped_host_inputs(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.exec.run_scoped_host_inputs(inputs)
    }

    /// Check the loaded storage/inventory and exact Host funding without
    /// executing inputs, allocating an arena or issuing a reservation.
    pub fn validate_temporary_host_arena(
        &self,
        funding: &nxrt_ep_api::resources::ResourceFunding,
    ) -> Result<()> {
        self.exec
            .require_selected(|| executor::synchronous_host_arena_error().into())?;
        Ok(self
            .exec
            .core()
            .validate_temporary_host_arena_funding(funding)?)
    }
    /// Prepare a bounded synchronous Host storage transaction. Unlike scoped
    /// input loans, this preserves the original activation containers by move.
    /// Semantic KV/RNG state must be restored separately by its complete owner.
    pub fn begin_temporary_host_arena(
        &mut self,
        funding: &nxrt_ep_api::resources::ResourceFunding,
        maximum_runs: usize,
    ) -> Result<HostArenaTicket> {
        self.exec
            .require_selected(|| executor::synchronous_host_arena_error().into())?;
        Ok(self
            .exec
            .core_mut()
            .begin_temporary_host_arena(funding, maximum_runs)?)
    }
    /// Retire transaction-issued backing and restore original live storage.
    /// Unborrowed idle blocks may be reissued and physically released. A failed
    /// provider cleanup permanently invalidates reuse and retains real ownership.
    pub fn finish_temporary_host_arena(&mut self, ticket: HostArenaTicket) -> Result<()> {
        Ok(self.exec.core_mut().finish_temporary_host_arena(ticket)?)
    }
    pub fn run_in_temporary_host_arena(
        &mut self,
        ticket: &HostArenaTicket,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        Ok(self
            .exec
            .core_mut()
            .run_in_temporary_host_arena(ticket, inputs)?)
    }
    pub fn run_in_temporary_host_arena_with_device_bindings(
        &mut self,
        ticket: &HostArenaTicket,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        Ok(self
            .exec
            .core_mut()
            .run_in_temporary_host_arena_with_bindings(ticket, inputs, bindings)?)
    }
    /// Reject semantic writes while storage retirement is unresolved.
    pub fn ensure_original_host_arena(&self) -> Result<()> {
        Ok(self.exec.core().ensure_original_host_arena()?)
    }

    /// Attach the shared runtime trace context. When enabled, the executor opens
    /// one span per executed op so kernels can attach kernel-variant and
    /// capture-rejection reasons to a live span. Defaults to a disabled no-op
    /// context, so untraced runs pay only a single relaxed atomic load per op.
    pub fn set_trace_context(&mut self, trace: nxrt_tracer::TraceContext) {
        self.exec.set_trace_context(trace);
    }

    /// Run inference and preserve tensor or sequence graph-output types.
    pub fn run_outputs(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<SessionOutput>> {
        self.exec.run_outputs(inputs)
    }

    /// F5 Stage 1 decode-plan memo activity counters `(primed, rebuilt, replayed,
    /// ineligible)` over this session's lifetime. `replayed > 0` after a decode
    /// run proves the memo actually engaged on the real (persistent-KV-binding)
    /// path; the coordinator's on-model A/B reads this to reject a vacuous pass.
    pub fn decode_memo_counts(&self) -> (u64, u64, u64, u64) {
        self.exec.core().decode_memo_counts()
    }

    /// F5 Stage 2 view-plan activity counters `(views_reused, dispatch_elided)`
    /// over this session's lifetime. Both `> 0` after a decode run prove the
    /// invariant zero-copy view reuse and pure-view dispatch elision actually
    /// fired on the real path (not a vacuous pass); an on-model A/B reads this
    /// alongside [`Self::decode_memo_counts`].
    pub fn decode_view_plan_counts(&self) -> (u64, u64) {
        self.exec.core().decode_view_plan_counts()
    }

    /// Most recent activation-memory planner measurement.
    ///
    /// Populated only by measured top-level eager runs, after concrete shapes
    /// and zero-copy view aliases are known. Stage-2 replay and nested runs skip
    /// re-planning and leave the last measured result. The planner's
    /// `naive_bytes` is an upper-bound activation-owner baseline, not the
    /// executor's exact current allocation behavior (in-place aliases and
    /// sequences can allocate less).
    pub fn activation_memory_plan_stats(&self) -> Option<ActivationMemoryPlanStats> {
        self.exec.core().activation_memory_plan_stats()
    }

    /// How many times the single-trip `Scan` inline dual-path
    /// (`ONNX_GENAI_SCAN_INLINE_SINGLE_TRIP`) engaged over this session's
    /// lifetime. `> 0` after a decode run proves the runtime `trip_count == 1`
    /// inline path actually fired (not a silently gated-out pass); an on-model
    /// flag-on/flag-off A/B reads this alongside the token stream to prove the
    /// dual-path is both engaged and byte-exact.
    pub fn scan_inline_single_trip_count(&self) -> u64 {
        self.exec.core().scan_inline_single_trip_count()
    }

    /// Run with persistent device allocations supplying graph inputs and,
    /// optionally, aliasing graph outputs. Bound outputs are returned as `None`
    /// because their bytes remain resident in the caller-owned allocation.
    pub fn run_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.exec.run_with_device_bindings(inputs, bindings)
    }

    /// Synchronously loan eligible read-only Host inputs while retaining actual
    /// caller-owned device I/O allocations (including in-place KV). Captures of
    /// loaned inputs share their borrow; misaligned/movable-output inputs use
    /// owned staging. Temporary addresses never enter graph capture signatures
    /// or survive return/error/unwind. Requires one Host EP.
    pub fn run_host_inputs_with_device_bindings(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.exec
            .run_scoped_host_inputs_with_device_bindings(inputs, bindings)
    }

    /// Run with compact loans for certified terminal KV outputs and original
    /// retained Host history. All other outputs keep ordinary metadata.
    pub fn run_host_inputs_with_retained_kv_tails(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
    ) -> Result<DeviceBindingOutputs> {
        self.exec
            .run_with_caller_sized_kv_tails(inputs, bindings, pairs, positions, true)
    }

    /// Evidence-only synchronous run with exact draft-shaped loans for named,
    /// certified terminal K/V outputs on caller-sized plugin partitions. Other
    /// outputs retain the ordinary caller-sized shape and allocation contract.
    #[cfg(feature = "staged-kv-tail-test-probe")]
    #[doc(hidden)]
    pub fn run_host_inputs_with_caller_sized_kv_tails_for_test(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
    ) -> Result<DeviceBindingOutputs> {
        self.exec
            .run_with_caller_sized_kv_tails(inputs, bindings, pairs, positions, false)
    }

    /// Arm production BlockQuantizedMoE traffic before capture and hold
    /// exclusive session ownership through all observed phases.
    pub fn observe_block_quantized_moe_traffic(
        &mut self,
        config: BlockQuantizedMoeTrafficConfig,
    ) -> Result<BlockQuantizedMoeTrafficObserver<'_>> {
        let armed = self
            .exec
            .core_mut()
            .arm_block_quantized_moe_traffic(config.request_id)?;
        if armed == 0 {
            return Err(SessionError::Internal(
                "session has no prepared BlockQuantizedMoE kernel to observe".into(),
            ));
        }
        Ok(BlockQuantizedMoeTrafficObserver {
            session: self,
            phase: BlockQuantizedMoeTrafficPhase::Load,
            request_id: config.request_id,
            active: true,
        })
    }

    /// Reserve known metadata workspace bounds without launching kernels. Inspect
    /// Complete versus Deferred; unresolved demand is admitted at actual eager
    /// dispatch, and neither report grants capture readiness.
    pub fn prepare_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<WorkspacePreparationReport> {
        self.exec
            .require_persistent("workspace preparation with persistent device bindings")?;
        Ok(self
            .exec
            .core_mut()
            .prepare_with_device_bindings(inputs, bindings)?)
    }

    pub fn prepare_mapped_growth(
        &self,
        bytes: u64,
        role: nxrt_memory_api::MemoryRole,
    ) -> Result<Option<nxrt_memory_governor::MappedGrowthGrant>> {
        Ok(self.exec.core().prepare_mapped_growth(bytes, role)?)
    }

    pub fn release_mapped_growth(&self, bytes: u64, role: nxrt_memory_api::MemoryRole) {
        self.exec.core().release_mapped_growth(bytes, role);
    }

    /// Locations of graph nodes that declare owned kernel workspace.
    pub fn workspace_node_locations(&self) -> &[String] {
        self.exec.core().workspace_node_locations()
    }

    /// Lazily build the decode-specialized inlined-body sibling executor
    /// (Inc-1b PR-2, `cohaagen-27b-inc1b-design.md` §1). Idempotent: a second
    /// call is a no-op. Returns `true` when a decode-inline plan is now
    /// available (the model is on the hybrid single-trip recurrent `Scan`
    /// path), or `false` when the model has no such `Scan` and the caller must
    /// keep today's Scan child-session path. The main/prefill executor is left
    /// byte-identical either way.
    ///
    /// The caller probes this automatically at the first decode step; the
    /// session itself reads no env and takes no user knob — the graph property
    /// (an inlineable single-trip recurrent `Scan`) is the only gate.
    pub fn enable_decode_inline(&mut self) -> Result<bool> {
        if self.decode_inline_exec.is_none() {
            self.decode_inline_exec = session_build::build_decode_inline_sibling(
                &self.exec,
                self.runtime_policy,
                self.sibling_storage.as_ref(),
            )?;
        }
        Ok(self.decode_inline_exec.is_some())
    }

    /// Whether a decode-inline sibling executor is built and ready to run.
    pub fn decode_inline_ready(&self) -> bool {
        self.decode_inline_exec.is_some()
    }

    /// Run one decode step through the decode-inline sibling executor (eager),
    /// binding the identical persistent device buffers `bindings` supplies so
    /// recurrent-state continuity across the prefill→decode boundary is
    /// preserved (design §3). Only valid for a **single-trip** (scan-axis
    /// extent 1) decode step: the caller must route any extent≠1 step to
    /// [`Self::run_with_device_bindings`] (the main exec) instead — the
    /// decode-inline graph is specialized to one iteration and would otherwise
    /// run a wrongly-collapsed graph.
    ///
    /// Errors if [`Self::enable_decode_inline`] has not built a sibling.
    pub fn run_decode_inline_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        let exec = self.decode_inline_exec.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(
                "decode-inline executor requested but not built; call enable_decode_inline first"
                    .into(),
            )
        })?;
        exec.run_with_device_bindings(inputs, bindings)
    }

    /// Scoped Host-input counterpart of the eager decode-inline entry point.
    /// It preserves the same persistent KV/state owners and never captures a
    /// temporary Host address. Enable the sibling before choosing this API.
    pub fn run_decode_inline_host_inputs_with_device_bindings(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        let exec = self.decode_inline_exec.as_deref_mut().ok_or_else(|| SessionError::Internal("decode-inline scoped Host executor is not built; call enable_decode_inline before selecting this entry point".into()))?;
        exec.run_scoped_host_inputs_with_device_bindings(inputs, bindings)
    }

    /// Inc-1b PR-3: capture-record one decode step of the **decode-inline
    /// sibling** into a device graph (`cohaagen-inc1b-pr3-scope.md`, bucket-A).
    /// Mirrors [`Self::try_capture_with_device_bindings`] but drives the sibling
    /// executor instead of the main one, so the inlined-body ops fold into the
    /// CUDA graph exactly like any other kernel — the same segmenter/warm-seeded
    /// machinery, no #443/#543 shared-capture-code change. The sibling shares the
    /// main executor's `Arc<dyn ExecutionProvider>` (one EP graph slot + one
    /// capture-error latch), so callers MUST keep the main decode capture machine
    /// dormant while routing single-token decode here (no double-capture).
    ///
    /// Errors if [`Self::enable_decode_inline`] has not built a sibling.
    pub fn try_capture_decode_inline_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        let exec = self.decode_inline_exec.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(
                "decode-inline capture requested but no sibling built; call enable_decode_inline first"
                    .into(),
            )
        })?;
        exec.try_capture_with_device_bindings(inputs, bindings)
    }

    /// Replay the decode-inline sibling's installed device graph. Mirrors
    /// [`Self::replay_device_graph`] on the sibling executor. Returns `false`
    /// when a control-flow seam retired the graph this step (token produced
    /// eagerly; caller re-warms/re-captures).
    ///
    /// Errors if [`Self::enable_decode_inline`] has not built a sibling.
    pub fn replay_decode_inline_device_graph(
        &mut self,
        bindings: &mut [DeviceIoBinding],
    ) -> Result<bool> {
        let exec = self.decode_inline_exec.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(
                "decode-inline replay requested but no sibling built; call enable_decode_inline first"
                    .into(),
            )
        })?;
        exec.replay_device_graph(bindings)
    }

    /// Invalidate the decode-inline sibling's installed device graph (before
    /// reset, KV-bucket growth, shape change, or binding destruction). A no-op
    /// returning `false` when no sibling has been built. Because the sibling
    /// shares the main executor's EP, the underlying EP graph + capture-error
    /// latch are also cleared by [`Self::reset_device_graph`]; this additionally
    /// clears the sibling executor's host-side capture schedule so it re-warms
    /// rather than replaying a stale graph.
    pub fn reset_decode_inline_device_graph(&mut self) -> Result<bool> {
        match self.decode_inline_exec.as_deref_mut() {
            Some(exec) => exec.reset_device_graph(),
            None => Ok(false),
        }
    }

    /// Number of captured device-graph segments installed by the most recent
    /// [`Self::try_capture_decode_inline_with_device_bindings`] call on the
    /// sibling (`0` when no sibling, or nothing captured; `>= 1` once the
    /// inlined body folds; `>= 2` when eager seams split it). Backs the PR-3
    /// capture-engagement test.
    pub fn decode_inline_captured_graph_segment_count(&self) -> usize {
        self.decode_inline_exec
            .as_deref()
            .map(|plan| plan.core().captured_segment_count())
            .unwrap_or(0)
    }

    /// Structured segment boundaries from the sibling's most recent capture (one
    /// entry per eager seam node between captured segments, with its seam kind and
    /// `CaptureSupport` decline reason). Empty for a whole-subgraph capture or no
    /// sibling.
    pub fn decode_inline_capture_segmentation(&self) -> &[CaptureDecline] {
        self.decode_inline_exec
            .as_deref()
            .map(|plan| plan.core().capture_segmentation())
            .unwrap_or(&[])
    }

    /// Lazily build the verify-dedicated sibling executor for native MTP
    /// self-speculative decode. Idempotent: a second call is a no-op. The
    /// sibling is a structural clone of the main executor's graph with its own
    /// interior device-buffer arena (so the fixed M=k+1 verify's interior scratch
    /// is never resized by the interleaved M=1 decode on the main executor), and
    /// it drives the [`DeviceGraphSlot::Verify`] slot. Also pins the sibling's
    /// fixed-capacity KV sequence-axis symbols so its captured verify graph
    /// admits the attention nodes, mirroring the main executor. The main/prefill
    /// executor is left byte-identical.
    pub fn enable_verify_sibling(&mut self) -> Result<bool> {
        if self.verify_exec.is_none() {
            let mut sibling = session_build::build_verify_sibling(
                &self.exec,
                self.runtime_policy,
                self.sibling_storage.as_ref(),
            )?;
            sibling.pin_fixed_capacity_kv_capture_symbols();
            self.verify_exec = Some(sibling);
        }
        Ok(self.verify_exec.is_some())
    }

    /// Whether the verify-dedicated sibling executor is built and ready to run.
    pub fn verify_sibling_ready(&self) -> bool {
        self.verify_exec.is_some()
    }

    /// Run one fixed M=k+1 verify forward through the verify-dedicated sibling
    /// executor (eager), binding the identical persistent external device buffers
    /// `bindings` supplies (KV cache, recurrent/conv state) while the sibling's
    /// interior scratch stays private. Errors if
    /// [`Self::enable_verify_sibling`] has not built a sibling.
    pub fn run_verify_sibling_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        let exec = self.verify_exec.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(
                "verify sibling requested but not built; call enable_verify_sibling first".into(),
            )
        })?;
        exec.run_with_device_bindings(inputs, bindings)
    }

    /// Capture-record one fixed M=k+1 verify forward of the verify-dedicated
    /// sibling into its `Verify`-slot device graph. Mirrors
    /// [`Self::try_capture_with_device_bindings`] but drives the sibling executor,
    /// whose interior arena is private so the captured graph's baked interior
    /// pointers are not resized by the interleaved M=1 decode. Errors if
    /// [`Self::enable_verify_sibling`] has not built a sibling.
    pub fn try_capture_verify_sibling_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        let exec = self.verify_exec.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(
                "verify sibling capture requested but no sibling built; call enable_verify_sibling first".into(),
            )
        })?;
        exec.try_capture_with_device_bindings(inputs, bindings)
    }

    /// Replay the verify-dedicated sibling's installed `Verify`-slot device graph.
    /// Returns `false` when a seam retired the graph this step (logits produced
    /// eagerly; caller re-warms/re-captures). Errors if
    /// [`Self::enable_verify_sibling`] has not built a sibling.
    pub fn replay_verify_sibling_device_graph(
        &mut self,
        bindings: &mut [DeviceIoBinding],
    ) -> Result<bool> {
        let exec = self.verify_exec.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(
                "verify sibling replay requested but no sibling built; call enable_verify_sibling first".into(),
            )
        })?;
        exec.replay_device_graph(bindings)
    }

    /// Invalidate the verify-dedicated sibling's installed device graph. A no-op
    /// returning `false` when no sibling has been built.
    pub fn reset_verify_sibling_device_graph(&mut self) -> Result<bool> {
        match self.verify_exec.as_deref_mut() {
            Some(exec) => exec.reset_device_graph(),
            None => Ok(false),
        }
    }

    /// Number of captured device-graph segments installed by the most recent
    /// verify-sibling capture (`0` when no sibling or nothing captured).
    pub fn verify_sibling_captured_graph_segment_count(&self) -> usize {
        self.verify_exec
            .as_deref()
            .map(|plan| plan.core().captured_segment_count())
            .unwrap_or(0)
    }

    /// Allocate a persistent buffer on this session's execution device.
    pub fn allocate_device_binding(
        &self,
        input_name: impl Into<String>,
        output_name: Option<impl Into<String>>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<DeviceIoBinding> {
        self.exec
            .require_persistent("persistent device-binding allocation")?;
        Ok(self.exec.core().allocate_device_binding(
            input_name.into(),
            output_name.map(Into::into),
            dtype,
            physical_shape,
            logical_shape,
        )?)
    }

    /// Allocate a fixed-stride persistent binding. An empty `input_name`
    /// creates an output-only binding whose logical output may be a subshape of
    /// the capture-stable physical allocation.
    pub fn allocate_device_binding_fixed_strides(
        &self,
        input_name: impl Into<String>,
        output_name: impl Into<String>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<DeviceIoBinding> {
        Ok(self.exec.core().allocate_device_binding_fixed_strides(
            input_name.into(),
            output_name.into(),
            dtype,
            physical_shape,
            logical_shape,
        )?)
    }

    /// Allocate a persistent binding whose virtual allocation is larger than
    /// the shape currently exposed to kernels.
    ///
    /// Lazy device allocators use `committed_ranges` to map only the parts that
    /// are live. Eager allocators preserve the old behaviour and commit the
    /// whole allocation, so callers must gate memory-sensitive use on
    /// [`InferenceSession::commits_on_demand`].
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_device_binding_committed(
        &self,
        input_name: impl Into<String>,
        output_name: Option<impl Into<String>>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
        allocation_bytes: usize,
        committed_ranges: Vec<std::ops::Range<usize>>,
    ) -> Result<DeviceIoBinding> {
        self.exec
            .require_persistent("persistent committed device-binding allocation")?;
        Ok(self.exec.core().allocate_device_binding_committed(
            input_name.into(),
            output_name.map(Into::into),
            dtype,
            physical_shape,
            logical_shape,
            allocation_bytes,
            committed_ranges,
        )?)
    }

    /// Bind a persistent buffer the **caller** allocated on this session's
    /// execution device.
    ///
    /// [`Session::allocate_device_binding`] has the execution provider allocate,
    /// which puts the bytes outside any budget kept elsewhere. This entry point
    /// is for the opposite arrangement: a memory manager owns the allocation and
    /// lends it to the session, so device memory can be leased, pooled, or
    /// migrated by code this crate knows nothing about.
    ///
    /// The session **borrows**; dropping the binding does not free the buffer.
    ///
    /// # Safety
    ///
    /// * `ptr` must be non-null, on this session's device, correctly aligned,
    ///   and at least `len_bytes` long; `len_bytes` must cover
    ///   `physical_shape` (this part is checked and reported).
    /// * The allocation must outlive the returned binding and every run that
    ///   reads or writes it, including a captured device graph that recorded
    ///   its address.
    /// * Nothing else may write to the memory while the binding is live.
    pub unsafe fn device_binding_from_external_memory(
        &self,
        spec: crate::tensor::ExternalMemorySpec,
    ) -> Result<DeviceIoBinding> {
        self.exec
            .require_persistent("persistent external-memory device binding")?;
        // SAFETY: delegated to this function's contract.
        unsafe { Ok(self.exec.core().device_binding_from_external_memory(spec)?) }
    }

    /// Allocate a persistent buffer for a graph output without also binding it
    /// as an input.
    pub fn allocate_device_output_binding(
        &self,
        output_name: impl Into<String>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<DeviceIoBinding> {
        self.exec
            .require_persistent("persistent output device-binding allocation")?;
        Ok(self.exec.core().allocate_device_output_binding(
            output_name.into(),
            dtype,
            physical_shape,
            logical_shape,
        )?)
    }

    /// Execute once while recording the kernel launches into a device graph.
    ///
    /// `NotCapturable` means the mandatory all-kernel audit rejected the run
    /// before stream capture began, so callers may safely retry eagerly.
    pub fn try_capture_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        self.exec.try_capture_with_device_bindings(inputs, bindings)
    }

    /// Replay the installed device graph after the caller has refreshed any
    /// persistent scalar inputs. Returns `true` when the graph is still valid for
    /// the next step, or `false` when a control-flow branch flip retired it this
    /// step (the token was produced correctly via eager fallback) and the caller
    /// should re-warm and re-capture.
    pub fn replay_device_graph(&mut self, bindings: &mut [DeviceIoBinding]) -> Result<bool> {
        self.exec.replay_device_graph(bindings)
    }

    /// Invalidate the installed device graph before reset, rewind, shape change,
    /// or binding destruction.
    pub fn reset_device_graph(&mut self) -> Result<bool> {
        self.exec.reset_device_graph()
    }

    /// Which captured-graph slot the main executor currently drives.
    pub fn main_exec_graph_slot(&self) -> DeviceGraphSlot {
        self.exec.core().graph_slot()
    }

    /// Route the **main** executor's CUDA-graph capture/replay/reset to the given
    /// slot. The main executor defaults to [`DeviceGraphSlot::Primary`]; native
    /// MTP self-speculative decode retargets it to [`DeviceGraphSlot::Verify`]
    /// around each fixed M=k+1 verify forward so that forward captures/replays
    /// into an independent slot, then switches back to `Primary` for the M=1
    /// decode. Because the executor now holds **per-slot** host capture state,
    /// the switch is a pure retarget — it does NOT reset the other slot's
    /// installed graph — so `Primary` (M=1) and `Verify` (M=k+1) graphs coexist
    /// and each replays across steps.
    ///
    /// Safe to leave at Primary (the default) for every non-MTP path, which keeps
    /// greedy byte-identical: all main-exec graph calls then route to the same
    /// single slot they always did.
    pub fn set_main_exec_graph_slot(&mut self, slot: DeviceGraphSlot) -> Result<()> {
        Ok(self.exec.core_mut().set_graph_slot(slot)?)
    }

    /// Whether the main executor's workspace lane is pinned across runs.
    pub fn main_exec_workspace_lane_pinned(&self) -> bool {
        self.exec.core().workspace_lane_pinned()
    }

    /// Pin (or unpin) both **main** executor workspace lifetime peaks across runs.
    /// Native MTP verify capture pins it so the captured fixed-M verify graph
    /// replays against a stable scratch pointer even though the M=1 decode step
    /// (on the sibling executor) reserves a smaller scratch in between (#1647).
    /// Inert by default; leaving it unpinned keeps every non-verify path
    /// byte-identical.
    pub fn set_main_exec_pin_workspace_lane(&mut self, pin: bool) {
        self.exec.core_mut().set_pin_workspace_lane(pin);
    }

    /// Pin the fixed-capacity KV sequence-axis symbols CONSTANT so CUDA-graph
    /// capture ADMITS the attention nodes (`GroupQueryAttention` in particular)
    /// instead of vetoing each as a growing-seq eager seam. Returns the total
    /// number of symbols pinned across this session's executors.
    ///
    /// Call this ONLY once the engine has bound fixed-capacity, device-resident
    /// KV (physical `[.., max_len, ..]`, valid length read on-device) and CUDA
    /// graphs are enabled — see
    /// [`executor::Executor::pin_fixed_capacity_kv_capture_symbols`] for the full
    /// correctness argument. A growing/paged KV decoder must NOT call this.
    pub fn pin_fixed_capacity_kv_capture_symbols(&mut self) -> usize {
        let mut pinned = self.exec.pin_fixed_capacity_kv_capture_symbols();
        if let Some(inline) = self.decode_inline_exec.as_deref_mut() {
            pinned += inline.pin_fixed_capacity_kv_capture_symbols();
        }
        if let Some(verify) = self.verify_exec.as_deref_mut() {
            pinned += verify.pin_fixed_capacity_kv_capture_symbols();
        }
        pinned
    }

    /// Number of captured device-graph segments installed by the most recent
    /// [`Self::try_capture_with_device_bindings`] call.
    ///
    /// `1` for a whole-subgraph capture; `>= 2` when the CUDA EP claimed the
    /// subgraph but split it into segments around non-capturable seam nodes.
    pub fn captured_graph_segment_count(&self) -> usize {
        self.exec.core().captured_segment_count()
    }

    /// Structured, transparent segment boundaries from the most recent capture:
    /// one entry per non-capturable seam node the EP ran eagerly between captured
    /// segments (with its structural seam kind and `CaptureSupport` decline reason).
    /// Empty for a whole-subgraph capture.
    pub fn capture_segmentation(&self) -> &[CaptureDecline] {
        self.exec.core().capture_segmentation()
    }

    /// Read (without clearing) any latching device capture-safety error recorded
    /// during graph replay, as a raw violation bitmask (zero when none). Callers
    /// poll this at the per-step logits sync to fail before consuming a token
    /// produced from an out-of-range captured replay.
    pub fn check_device_capture_error(&self) -> Result<u32> {
        Ok(self.exec.core().check_device_capture_error()?)
    }

    pub fn device_allocation_counts(&self) -> Option<DeviceAllocationCounts> {
        self.exec.core().device_allocation_counts()
    }

    pub fn raw_device_allocation_site_stats(
        &self,
    ) -> Vec<nxrt_ep_api::RawDeviceAllocationSiteStats> {
        self.exec.core().raw_device_allocation_site_stats()
    }

    /// Place any long-lived device memory this session's provider holds under
    /// `governor`.
    ///
    /// A provider that keeps a standing pool -- the CUDA weight-residency cache
    /// is one -- otherwise sizes it for itself, which is a second claim on
    /// memory the governor is already dividing up. Returns the bytes now
    /// governed; zero means this provider holds no standing pool.
    /// Whether the memory behind this session commits physically as it is used.
    ///
    /// Answered by the allocator rather than by the backend, so a caller does
    /// not need to know whether it is holding a native session or an ONNX
    /// Runtime one -- both reach the same `DeviceAllocator` seam.
    pub fn commits_on_demand(&self) -> bool {
        self.exec.core().commits_on_demand()
    }

    pub fn adopt_memory_governor(
        &self,
        governor: &dyn nxrt_memory_governor::MemoryGovernor,
        tier: nxrt_memory_api::Tier,
        holder: nxrt_memory_governor::HolderId,
    ) -> Result<u64> {
        Ok(self
            .exec
            .core()
            .adopt_memory_governor(governor, tier, holder)?)
    }

    /// Release each intermediate value's buffer once its last consumer has run.
    ///
    /// Off by default: a session that records a device graph needs stable buffer
    /// addresses across the recording run and its replays, and freeing lets the
    /// allocator hand out a different address next time. Enable it on graphs that
    /// never capture -- a prompt-phase vision encoder is the motivating case,
    /// where holding all 2545 intermediates at once cost ~20x the live set.
    pub fn set_release_dead_values(&mut self, enabled: bool) {
        self.exec.core_mut().set_release_dead_values(enabled);
    }

    pub fn set_weight_residency_budget(&self, budget_bytes: u64) -> Result<Option<u64>> {
        Ok(self.exec.core().set_weight_residency_budget(budget_bytes)?)
    }

    pub fn max_lazy_weight_working_set_bytes(&self) -> u64 {
        self.exec.core().max_lazy_weight_working_set_bytes()
    }

    /// Construct owned host tensors through this session's allocation domain.
    /// Returned tensors retain their provider and allocation owners independently
    /// of the session lifetime. No implicit cross-device transfer is performed.
    pub fn host_tensor_allocator(&self) -> Result<HostTensorAllocator> {
        self.exec.require_selected(|| SessionError::Internal("host tensor allocation requires an explicit single host provider; mixed-provider sessions must select their host allocation owner explicitly".into()))?;
        Ok(self.exec.core().host_tensor_allocator()?)
    }

    pub fn device_id(&self) -> nxrt_ir::DeviceId {
        self.exec.device_id()
    }

    /// Report why an explicitly requested accelerator session was assigned to
    /// CPU instead. `None` means the requested EP serves the whole graph.
    pub fn execution_provider_fallback_report(&self) -> Option<&ExecutionProviderFallbackReport> {
        self.exec.core().execution_provider_fallback_report()
    }

    /// Per-provider node counts and cross-provider transfer count for an
    /// heterogeneous session. `None` for the single-EP path.
    pub fn heterogeneous_placement_report(&self) -> Option<&str> {
        self.exec.heterogeneous_placement_report()
    }

    /// The first graph operation dispatched by the session's host executor
    /// rather than through an EP kernel, if any. Host-side tensor transfers
    /// are not graph operations.
    pub fn host_graph_op(&self) -> Option<&nxrt_ir::Node> {
        self.exec.core().host_graph_op()
    }

    /// Input metadata.
    pub fn inputs(&self) -> &[IoMeta] {
        &self.inputs
    }

    /// Output metadata.
    pub fn outputs(&self) -> &[IoMeta] {
        &self.outputs
    }

    /// Model-level metadata from the source `ModelProto`.
    pub fn model_metadata(&self) -> &ModelMetadata {
        &self.model_metadata
    }

    /// Kernel-cache statistics (§11.1); useful to observe warmup/run reuse.
    pub fn cache_stats(&self) -> CacheStats {
        self.exec.core().cache_stats()
    }

    /// Control-flow subgraph build/run statistics. A Loop or Scan body with a
    /// stable input-shape signature should build once and run many times.
    pub fn control_flow_stats(&self) -> ControlFlowStats {
        self.exec.core().control_flow_stats()
    }

    /// Pre-compile kernels for common shapes to avoid first-inference latency
    /// (§11.3). Phase-1 minimal: the compiled plan's shapes already key the
    /// cache, so this repopulates it for the plan; `shapes` are validated to
    /// name real inputs.
    pub fn warmup(&mut self, shapes: &[WarmupShape]) -> Result<()> {
        for ws in shapes {
            if !self.inputs.iter().any(|m| m.name == ws.input_name) {
                return Err(SessionError::InputNotFound {
                    name: ws.input_name.clone(),
                });
            }
        }
        Ok(self.exec.core_mut().warmup()?)
    }

    /// The EPContext dump configuration parsed from the `ep.context_*` session
    /// options (§21.4). Disabled by default.
    pub fn ep_context_config(&self) -> &EpContextDumpConfig {
        &self.ep_context_config
    }

    /// The session's (post-optimize) compiled graph.
    ///
    /// This is the graph the executor runs and the same one
    /// [`Self::export_ep_context`] serialises — a caller identifying the
    /// [`NodeId`](nxrt_ir::NodeId)s of a compiled partition (the
    /// [`CompiledPartition::covered_nodes`]) must read them from here so they
    /// reference the exact nodes the exporter will splice out. This is the
    /// compiler-integration seam: a real compiling EP inspects this graph to
    /// choose the subgraphs it claims.
    pub fn graph(&self) -> &nxrt_ir::Graph {
        self.exec.graph()
    }

    /// Executor ownership identity used by provider lifecycle diagnostics.
    #[doc(hidden)]
    pub fn executor_instance_id(&self) -> nxrt_ep_api::executor_artifacts::ExecutorInstanceId {
        self.exec.core().instance_id()
    }

    /// Export a `com.microsoft::EPContext` context-cache model for this session
    /// (§55.4 dump path), driven by the `ep.context_*` session options
    /// ([`Self::ep_context_config`]).
    ///
    /// `orig_path` is the source model path the default output location
    /// (`<orig>_ctx.onnx`) is derived from when `ep.context_file_path` is unset.
    /// `partitions` are the EP-compiled partitions to serialise — each names the
    /// [`ExecutionProvider`](nxrt_ep_api::ExecutionProvider) that
    /// compiled it, so the driver pulls the blob + SDK version via
    /// [`save_context`](nxrt_ep_api::ExecutionProvider::save_context) and
    /// the `source` key via
    /// [`context_source_keys`](nxrt_ep_api::ExecutionProvider::context_source_keys)
    /// (§55.6 — nothing is hardcoded).
    ///
    /// When `ep.context_enable` is `false` (the default) this is a **no-op**: no
    /// EP `save_context` is called and no files are written; it returns the path
    /// it *would* have written to.
    ///
    /// # Compiler-integration seam
    ///
    /// The Phase-1 CPU EP has **no compile step**, so no real EP yet yields
    /// [`CompiledPartition`]s — `partitions` is therefore supplied by the
    /// caller (proven end-to-end with a mock compiling EP in the crate tests).
    /// TODO(compiler): when a real compiling EP lands, collect its partitions
    /// from the compile/placement stage and call this internally at build time
    /// so a session created with `ep.context_enable=1` dumps automatically.
    pub fn export_ep_context(
        &self,
        orig_path: &Path,
        partitions: &[CompiledPartition],
    ) -> Result<PathBuf> {
        if self.ep_context_config.enable {
            nxrt_executor::validate_ep_context_opsets(self.exec.graph())?;
        }
        let model =
            EncoderModel::new(self.exec.graph()).with_weights(self.exec.core().weights().as_ref());
        dump_session_ep_context(&model, orig_path, partitions, &self.ep_context_config)
    }
}

/// Load a model. Auto-detects the best available hardware (§20.2).
///
/// This is the primary entry point — no configuration required.
pub fn load(path: impl AsRef<Path>) -> Result<InferenceSession> {
    InferenceSession::load(path)
}

#[cfg(test)]
mod device_binding_tests {
    use super::*;
    #[cfg(feature = "cuda")]
    use nxrt_ir::Attribute;
    #[cfg(feature = "cuda")]
    use nxrt_ir::static_shape;
    use nxrt_ir::{Graph, Node, NodeId};

    #[test]
    fn persistent_binding_aliases_input_output_and_suppresses_materialization() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let length = graph.intern_symbol("length");
        let input = graph.create_named_value("input", DataType::Float32, vec![length.into()]);
        graph.add_input(input);
        let output = graph.create_named_value("output", DataType::Float32, vec![length.into()]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(input)],
            vec![output],
        ));
        graph.add_output(output);
        let mut session = InferenceSession::from_graph(graph).unwrap();
        let mut binding = session
            .allocate_device_binding("input", Some("output"), DataType::Float32, vec![4], vec![2])
            .unwrap();
        let ptr = binding.device_ptr();
        let bytes = [-2.0f32, 3.0, -4.0, 5.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        binding.write_bytes(0, &bytes).unwrap();

        let outputs = session
            .run_with_device_bindings(&[], std::slice::from_mut(&mut binding))
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert!(outputs[0].is_none());
        assert_eq!(binding.device_ptr(), ptr);
        assert_eq!(binding.logical_shape(), &[2]);
        let values = binding
            .read_bytes()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect::<Vec<_>>();
        assert_eq!(values, vec![0.0, 3.0, -4.0, 5.0]);
        assert_eq!(
            binding.transfer_stats(),
            DeviceBindingTransferStats {
                host_upload_calls: 1,
                host_upload_bytes: 16,
                host_download_calls: 1,
                host_download_bytes: 16,
            }
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_graph_replay_uses_persistent_io_without_device_allocations() {
        let Ok(mut ep) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
            eprintln!("skipping session CUDA graph test: CUDA runtime unavailable");
            return;
        };
        nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default()).unwrap();

        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let input = graph.create_named_value("input", DataType::Int64, static_shape([1]));
        graph.add_input(input);
        let output = graph.create_named_value("output", DataType::Float32, static_shape([1]));
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast);
        graph.add_output(output);

        let mut session = InferenceSession::from_parts(
            graph,
            std::sync::Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers: ExecutionProviderOrder::new(std::sync::Arc::new(ep)),
                fallback_provider: None,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
        .unwrap();
        let mut input = session
            .allocate_device_binding("input", None::<String>, DataType::Int64, vec![1], vec![1])
            .unwrap();
        let output = session
            .allocate_device_output_binding("output", DataType::Float32, vec![1], vec![1])
            .unwrap();
        input.write_bytes(0, &7i64.to_le_bytes()).unwrap();
        let mut bindings = vec![input, output];
        session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        assert_eq!(read_bound_f32(&mut bindings[1]), 7.0);

        input_write(&mut bindings[0], 11);
        assert!(matches!(
            session
                .try_capture_with_device_bindings(&[], &mut bindings)
                .unwrap(),
            DeviceGraphCaptureResult::Captured(_)
        ));
        assert_eq!(read_bound_f32(&mut bindings[1]), 11.0);

        let before = session.device_allocation_counts().unwrap();
        input_write(&mut bindings[0], 23);
        session.replay_device_graph(&mut bindings).unwrap();
        assert_eq!(read_bound_f32(&mut bindings[1]), 23.0);
        assert_eq!(session.device_allocation_counts().unwrap(), before);
        assert!(session.reset_device_graph().unwrap());

        input_write(&mut bindings[0], 31);
        assert!(matches!(
            session
                .try_capture_with_device_bindings(&[], &mut bindings)
                .unwrap(),
            DeviceGraphCaptureResult::Captured(_)
        ));
        assert_eq!(read_bound_f32(&mut bindings[1]), 31.0);
        input_write(&mut bindings[0], 47);
        session.replay_device_graph(&mut bindings).unwrap();
        assert_eq!(read_bound_f32(&mut bindings[1]), 47.0);
        assert!(session.reset_device_graph().unwrap());
    }

    /// The main executor can drive the **Verify** captured-graph slot (the second
    /// independent slot added for option-c) end-to-end through the session +
    /// executor layers, not just at the raw EP: retargeting the slot, capturing,
    /// replaying with persistent I/O, and resetting all succeed on the Verify
    /// slot exactly as they do on Primary. This is the executor-level lift of the
    /// EP-level `primary_and_verify_graph_slots_are_independent` proof — the
    /// plumbing native MTP verify capture will drive.
    #[cfg(feature = "cuda")]
    #[test]
    fn main_exec_drives_verify_graph_slot_end_to_end() {
        let Ok(mut ep) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
            eprintln!("skipping session Verify-slot test: CUDA runtime unavailable");
            return;
        };
        nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default()).unwrap();

        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let input = graph.create_named_value("input", DataType::Int64, static_shape([1]));
        graph.add_input(input);
        let output = graph.create_named_value("output", DataType::Float32, static_shape([1]));
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast);
        graph.add_output(output);

        let mut session = InferenceSession::from_parts(
            graph,
            std::sync::Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers: ExecutionProviderOrder::new(std::sync::Arc::new(ep)),
                fallback_provider: None,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
        .unwrap();

        // Default routing is Primary; retarget the main executor to Verify.
        assert_eq!(session.main_exec_graph_slot(), DeviceGraphSlot::Primary);
        session
            .set_main_exec_graph_slot(DeviceGraphSlot::Verify)
            .unwrap();
        assert_eq!(session.main_exec_graph_slot(), DeviceGraphSlot::Verify);

        let mut input = session
            .allocate_device_binding("input", None::<String>, DataType::Int64, vec![1], vec![1])
            .unwrap();
        let output = session
            .allocate_device_output_binding("output", DataType::Float32, vec![1], vec![1])
            .unwrap();
        input.write_bytes(0, &7i64.to_le_bytes()).unwrap();
        let mut bindings = vec![input, output];
        session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        assert_eq!(read_bound_f32(&mut bindings[1]), 7.0);

        // Capture into the Verify slot and replay with persistent I/O (no new
        // device allocations across the replay) — the same guarantees Primary has.
        input_write(&mut bindings[0], 11);
        assert!(matches!(
            session
                .try_capture_with_device_bindings(&[], &mut bindings)
                .unwrap(),
            DeviceGraphCaptureResult::Captured(_)
        ));
        assert_eq!(read_bound_f32(&mut bindings[1]), 11.0);

        let before = session.device_allocation_counts().unwrap();
        input_write(&mut bindings[0], 23);
        session.replay_device_graph(&mut bindings).unwrap();
        assert_eq!(read_bound_f32(&mut bindings[1]), 23.0);
        assert_eq!(session.device_allocation_counts().unwrap(), before);
        assert!(session.reset_device_graph().unwrap());

        // Switching back to Primary keeps the API working (resets the Verify slot
        // on the way out) — proving the retarget is reversible and inert.
        session
            .set_main_exec_graph_slot(DeviceGraphSlot::Primary)
            .unwrap();
        assert_eq!(session.main_exec_graph_slot(), DeviceGraphSlot::Primary);
        input_write(&mut bindings[0], 31);
        assert!(matches!(
            session
                .try_capture_with_device_bindings(&[], &mut bindings)
                .unwrap(),
            DeviceGraphCaptureResult::Captured(_)
        ));
        assert_eq!(read_bound_f32(&mut bindings[1]), 31.0);
        input_write(&mut bindings[0], 47);
        session.replay_device_graph(&mut bindings).unwrap();
        assert_eq!(read_bound_f32(&mut bindings[1]), 47.0);
        assert!(session.reset_device_graph().unwrap());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn segmented_cuda_graph_claims_whole_subgraph_around_eager_seam() {
        let Ok(mut ep) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
            eprintln!("skipping segmented session CUDA graph test: CUDA runtime unavailable");
            return;
        };
        nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default()).unwrap();

        // A decoder-like chain with a deliberately non-capturable node in the
        // middle: input -> Cast(f32) -> Clip(min/max attrs) -> Cast(i64) -> out.
        // Cast is CUDA-graph capture-safe (it skips its trailing sync while the
        // stream is capturing); Clip declines capture, so it forces a segment
        // boundary while remaining CUDA-placed. Over integer inputs and a wide
        // clip the chain round-trips to the identity.
        let n = 4usize;
        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let input = graph.create_named_value("input", DataType::Int64, static_shape([n]));
        graph.add_input(input);
        let as_float = graph.create_named_value("as_float", DataType::Float32, static_shape([n]));
        let mut cast_in = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![as_float]);
        cast_in
            .attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast_in);
        let clipped = graph.create_named_value("clipped", DataType::Float32, static_shape([n]));
        let mut clip = Node::new(NodeId(1), "Clip", vec![Some(as_float)], vec![clipped]);
        clip.attributes
            .insert("min".into(), Attribute::Float(-1000.0));
        clip.attributes
            .insert("max".into(), Attribute::Float(1000.0));
        graph.insert_node(clip);
        let output = graph.create_named_value("output", DataType::Int64, static_shape([n]));
        let mut cast_out = Node::new(NodeId(2), "Cast", vec![Some(clipped)], vec![output]);
        cast_out
            .attributes
            .insert("to".into(), Attribute::Int(DataType::Int64 as i64));
        graph.insert_node(cast_out);
        graph.add_output(output);

        let mut session = InferenceSession::from_parts(
            graph,
            std::sync::Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers: ExecutionProviderOrder::new(std::sync::Arc::new(ep)),
                fallback_provider: None,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
        .unwrap();

        let input_binding = session
            .allocate_device_binding("input", None::<String>, DataType::Int64, vec![n], vec![n])
            .unwrap();
        let output_binding = session
            .allocate_device_output_binding("output", DataType::Int64, vec![n], vec![n])
            .unwrap();
        let mut bindings = vec![input_binding, output_binding];

        // Warmup / eager reference for input A (also warms the shape-keyed
        // kernels the capture pass requires).
        let values_a = [-2i64, 3, -4, 5];
        write_bound_i64(&mut bindings[0], &values_a);
        session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        let eager_a = read_bound_i64_vec(&mut bindings[1]);
        assert_eq!(
            eager_a,
            values_a.to_vec(),
            "Cast∘Clip∘Cast round-trips ints"
        );

        // Segmented capture: the whole subgraph is still claimed and run on the
        // CUDA EP even though Clip is not capturable.
        match session
            .try_capture_with_device_bindings(&[], &mut bindings)
            .unwrap()
        {
            DeviceGraphCaptureResult::Captured(outputs) => {
                assert!(
                    outputs.iter().all(Option::is_none),
                    "device-bound outputs must not materialize to host"
                );
            }
            DeviceGraphCaptureResult::NotCapturable(report) => {
                panic!(
                    "expected the CUDA EP to claim the whole subgraph via segmented capture, \
                     got a full decline: {report}"
                );
            }
        }
        // Whole-subgraph claim, split into two captured segments around one seam.
        assert_eq!(
            session.captured_graph_segment_count(),
            2,
            "Clip should split the plan into two captured Cast segments"
        );
        let seams = session.capture_segmentation();
        assert_eq!(seams.len(), 1, "exactly one eager seam node (Clip)");
        assert_eq!(seams[0].op_type, "Clip");
        // Token-exact: the segmented capture pass matches the eager reference.
        assert_eq!(read_bound_i64_vec(&mut bindings[1]), eager_a);

        // Segmented replay for a new input B interleaves the two captured Cast
        // segment graphs with the eager Clip seam, and stays token-exact.
        let values_b = [7i64, -1, 0, -8];
        write_bound_i64(&mut bindings[0], &values_b);
        session.replay_device_graph(&mut bindings).unwrap();
        let replay_b = read_bound_i64_vec(&mut bindings[1]);

        // Independent eager reference for input B.
        assert!(session.reset_device_graph().unwrap());
        write_bound_i64(&mut bindings[0], &values_b);
        session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        let eager_b = read_bound_i64_vec(&mut bindings[1]);
        assert_eq!(
            replay_b, eager_b,
            "segmented replay must be bit-identical to eager execution"
        );
        assert_eq!(replay_b, values_b.to_vec());
    }

    /// Inc-1b PR-3 capture-engagement (design §4 / Harry #588 rec #2, #3): the
    /// decode-inline sibling folds its inlined body ops into a captured device
    /// graph (`decode_inline_captured_graph_segment_count() >= 1`) while staying
    /// byte-exact with the eager sibling run — and the shared-EP invalidation path
    /// (`reset_decode_inline_device_graph`) drops that graph cleanly. Distinct
    /// (non-aliased) present/past bindings per design §3, so each run is idempotent
    /// for a fixed input and the eager vs captured comparison is exact.
    #[cfg(feature = "cuda")]
    #[test]
    fn decode_inline_sibling_folds_body_into_captured_graph_byte_exact() {
        use nxrt_ir::Dim;

        let Ok(mut ep) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
            eprintln!("skipping decode-inline capture-engagement test: CUDA runtime unavailable");
            return;
        };
        nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default()).unwrap();

        const W: usize = 3;
        // Hybrid single-trip recurrent Scan: state threaded through the body,
        // one scan input at decode extent 1. Body: present = state + scan_in;
        // scan_out = present * scan_in. Distinct present/past (no in-place alias).
        let mut body = Graph::new();
        body.set_opset_import("", 17);
        let state = body.create_named_value("state", DataType::Float32, static_shape([W]));
        let scan_in = body.create_named_value("scan_in", DataType::Float32, static_shape([W]));
        body.add_input(state);
        body.add_input(scan_in);
        let present = body.create_named_value("present", DataType::Float32, static_shape([W]));
        body.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(state), Some(scan_in)],
            vec![present],
        ));
        let y = body.create_named_value("y", DataType::Float32, static_shape([W]));
        body.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(present), Some(scan_in)],
            vec![y],
        ));
        body.add_output(present);
        body.add_output(y);

        let mut graph = Graph::new();
        graph.set_opset_import("", 17);
        let seq = graph.intern_symbol("seq");
        let past_state =
            graph.create_named_value("past_state", DataType::Float32, static_shape([W]));
        graph.add_input(past_state);
        let x =
            graph.create_named_value("x", DataType::Float32, vec![Dim::from(seq), Dim::Static(W)]);
        graph.add_input(x);
        let present_state =
            graph.create_named_value("present_state", DataType::Float32, static_shape([W]));
        let scan_out = graph.create_named_value(
            "scan_out",
            DataType::Float32,
            vec![Dim::from(seq), Dim::Static(W)],
        );
        let mut scan = Node::new(
            NodeId(0),
            "Scan",
            vec![Some(past_state), Some(x)],
            vec![present_state, scan_out],
        );
        scan.attributes
            .insert("num_scan_inputs".to_string(), Attribute::Int(1));
        let scan_id = graph.insert_node(scan);
        graph.set_subgraph(scan_id, "body", body);
        graph.add_output(present_state);
        graph.add_output(scan_out);

        let mut session = InferenceSession::from_parts(
            graph,
            std::sync::Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers: ExecutionProviderOrder::new(std::sync::Arc::new(ep)),
                fallback_provider: None,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
        .unwrap();

        assert!(
            session.enable_decode_inline().unwrap(),
            "single-trip recurrent Scan must yield a decode-inline sibling"
        );

        // Persistent device bindings: past_state + x as inputs, present_state +
        // scan_out as outputs (every graph output MUST be persistently bound for
        // capture). Decode extent 1, so x is [1, W].
        let mut past = session
            .allocate_device_binding(
                "past_state",
                None::<String>,
                DataType::Float32,
                vec![W],
                vec![W],
            )
            .unwrap();
        let mut x_bind = session
            .allocate_device_binding(
                "x",
                None::<String>,
                DataType::Float32,
                vec![1, W],
                vec![1, W],
            )
            .unwrap();
        let present_bind = session
            .allocate_device_output_binding("present_state", DataType::Float32, vec![W], vec![W])
            .unwrap();
        let scan_bind = session
            .allocate_device_output_binding("scan_out", DataType::Float32, vec![1, W], vec![1, W])
            .unwrap();
        let write_f32 = |b: &mut DeviceIoBinding, v: &[f32]| {
            let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            b.write_bytes(0, &bytes).unwrap();
        };
        let read_f32 = |b: &mut DeviceIoBinding| -> Vec<f32> {
            b.read_bytes()
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        write_f32(&mut past, &[1.0, 2.0, 3.0]);
        write_f32(&mut x_bind, &[0.5, 1.5, 2.5]);
        let mut bindings = vec![past, x_bind, present_bind, scan_bind];

        // Eager warmup (also warms the shape-keyed kernels capture requires).
        session
            .run_decode_inline_with_device_bindings(&[], &mut bindings)
            .unwrap();
        let eager_present = read_f32(&mut bindings[2]);
        let eager_scan = read_f32(&mut bindings[3]);
        // present = past + x ; scan_out = present * x.
        assert_eq!(eager_present, vec![1.5, 3.5, 5.5]);
        assert_eq!(eager_scan, vec![0.75, 5.25, 13.75]);

        // Capture pass: the inlined body (Add + Mul) must fold into >= 1 captured
        // device-graph segment (Harry #2: segment growth over the body) while
        // staying byte-exact with the eager reference (Harry #3: the inlined
        // interior shapes were warm-seeded so capture engages).
        match session
            .try_capture_decode_inline_with_device_bindings(&[], &mut bindings)
            .unwrap()
        {
            DeviceGraphCaptureResult::Captured(outputs) => {
                assert!(
                    outputs.iter().all(Option::is_none),
                    "device-bound outputs must not materialize to host"
                );
            }
            DeviceGraphCaptureResult::NotCapturable(report) => {
                panic!("decode-inline body did not fold into a captured graph: {report}");
            }
        }
        assert!(
            session.decode_inline_captured_graph_segment_count() >= 1,
            "the inlined body must fold into at least one captured segment (engagement proof)"
        );
        assert_eq!(
            read_f32(&mut bindings[2]),
            eager_present,
            "captured present-state must be byte-exact"
        );
        assert_eq!(
            read_f32(&mut bindings[3]),
            eager_scan,
            "captured scan-out must be byte-exact"
        );

        // Replay stays byte-exact for the same inputs.
        session
            .replay_decode_inline_device_graph(&mut bindings)
            .unwrap();
        assert_eq!(read_f32(&mut bindings[2]), eager_present);
        assert_eq!(read_f32(&mut bindings[3]), eager_scan);

        // Shared-EP invalidation drops the sibling graph cleanly.
        assert!(session.reset_decode_inline_device_graph().unwrap());
        assert_eq!(
            session.decode_inline_captured_graph_segment_count(),
            0,
            "reset must clear the sibling's captured schedule"
        );
    }

    #[cfg(feature = "cuda")]
    fn write_bound_i64(binding: &mut DeviceIoBinding, values: &[i64]) {
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        binding.write_bytes(0, &bytes).unwrap();
    }

    #[cfg(feature = "cuda")]
    fn read_bound_i64_vec(binding: &mut DeviceIoBinding) -> Vec<i64> {
        binding
            .read_bytes()
            .unwrap()
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
            .collect()
    }

    #[cfg(feature = "cuda")]
    fn input_write(binding: &mut DeviceIoBinding, value: i64) {
        binding.write_bytes(0, &value.to_le_bytes()).unwrap();
    }

    #[cfg(feature = "cuda")]
    fn read_bound_f32(binding: &mut DeviceIoBinding) -> f32 {
        let bytes = binding.read_bytes().unwrap();
        f32::from_le_bytes(bytes.try_into().unwrap())
    }
}

#[cfg(test)]
mod option_tests {
    use super::*;

    fn opts(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn level_of(pairs: &[(&str, &str)]) -> Result<OptimizationLevel> {
        SessionBuilder::parse_options(&opts(pairs)).map(|(level, _, _)| level)
    }

    fn ctx_of(pairs: &[(&str, &str)]) -> Result<EpContextDumpConfig> {
        SessionBuilder::parse_options(&opts(pairs)).map(|(_, ctx, _)| ctx)
    }

    #[test]
    fn optimization_folds_shape_after_inferring_slice_with_folded_bounds() {
        use nxrt_ir::{DataType, Dim, Graph, Node, NodeId, TensorData, WeightRef, static_shape};

        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 14);
        let data = graph.create_named_value("data", DataType::Float32, static_shape([4]));
        let start = graph.create_named_value("start", DataType::Int64, static_shape([1]));
        let end = graph.create_named_value("end", DataType::Int64, static_shape([1]));
        let axis = graph.create_symbol(None);
        let sliced =
            graph.create_named_value("sliced", DataType::Float32, vec![Dim::Symbolic(axis)]);
        let output = graph.create_named_value("output", DataType::Int64, static_shape([1]));
        graph.add_input(data);
        graph.add_output(output);
        graph.set_initializer(
            start,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], 1i64.to_le_bytes().to_vec()).into(),
            ),
        );
        graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(data)], vec![end]));
        graph.insert_node(Node::new(
            NodeId(1),
            "Slice",
            vec![Some(data), Some(start), Some(end)],
            vec![sliced],
        ));
        graph.insert_node(Node::new(
            NodeId(2),
            "Shape",
            vec![Some(sliced)],
            vec![output],
        ));

        let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
        optimize_graph(
            &mut graph,
            &weights,
            OptimizationLevel::Basic,
            true,
            OpsetConversionPolicy::Auto,
            None,
        )
        .unwrap();

        let WeightRef::Inline(output_data) = &graph.initializers()[&output] else {
            panic!("expected an inline output for Shape(Slice(...))");
        };
        assert_eq!(&output_data.data[..], &3i64.to_le_bytes());
    }

    #[test]
    fn optimization_defaults_to_all_when_unset() {
        assert_eq!(level_of(&[]).unwrap(), OptimizationLevel::All);
    }

    #[test]
    fn runtime_policy_propagates_to_executor_and_enforces_ordered_cuda_requirement() {
        use nxrt_ir::{DataType, Graph, Node, NodeId, static_shape};

        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let input = graph.create_named_value("x", DataType::Float32, static_shape([1]));
        let output = graph.create_named_value("y", DataType::Float32, static_shape([1]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(input)],
            vec![output],
        ));

        let cpu = session_build::auto_detect_cpu_ep().unwrap();
        let policy = SessionRuntimePolicy::default().with_log_growing_symbols(true);
        let session = SessionBuilder::new()
            .model_graph(
                graph.clone(),
                std::sync::Arc::new(nxrt_loader::WeightStore::new()),
            )
            .execution_provider(cpu.clone())
            .runtime_policy(policy)
            .build()
            .unwrap();
        assert_eq!(session.runtime_policy, policy);

        let err = match SessionBuilder::new()
            .model_graph(graph, std::sync::Arc::new(nxrt_loader::WeightStore::new()))
            .execution_providers(ExecutionProviderOrder::new(cpu.clone()).then(cpu))
            .runtime_policy(SessionRuntimePolicy::default().with_require_cuda(true))
            .build()
        {
            Err(err) => err,
            Ok(_) => panic!("require_cuda with non-CUDA primary in ordered list must fail"),
        };
        assert!(matches!(err, SessionError::ExecutionProviderUnavailable(_)));
    }

    #[test]
    fn explicit_execution_provider_is_retained_by_builder() {
        let builder =
            SessionBuilder::new().execution_provider(session_build::auto_detect_cpu_ep().unwrap());
        assert!(matches!(
            builder.execution_policy,
            ExecutionPolicy::Explicit(_)
        ));
        let overridden = builder.device(DevicePreference::Cpu);
        assert!(matches!(
            overridden.execution_policy,
            ExecutionPolicy::Auto(DevicePreference::Cpu)
        ));
    }

    #[test]
    fn model_source_setters_are_mutually_exclusive() {
        let bytes_last = SessionBuilder::new()
            .model("/nonexistent/ignored.onnx")
            .model_bytes(vec![1, 2, 3]);
        assert!(matches!(
            bytes_last.model_source.as_ref(),
            Some(ModelSource::Bytes(bytes)) if bytes == &[1, 2, 3]
        ));

        let path_last = SessionBuilder::new()
            .model_bytes(vec![1, 2, 3])
            .model("/tmp/selected.onnx");
        assert!(matches!(
            path_last.model_source.as_ref(),
            Some(ModelSource::Path(path)) if path == Path::new("/tmp/selected.onnx")
        ));
    }

    #[test]
    fn optimization_parses_known_values() {
        for (v, want) in [
            ("none", OptimizationLevel::None),
            ("off", OptimizationLevel::None),
            ("BASIC", OptimizationLevel::Basic),
            ("All", OptimizationLevel::All),
        ] {
            assert_eq!(
                level_of(&[("optimization", v)]).unwrap(),
                want,
                "value {v:?}"
            );
        }
    }

    #[test]
    fn opset_conversion_policies_are_explicit_and_auto_is_proven_only() {
        use nxrt_ir::{DataType, Graph, Node, NodeId, static_shape};
        fn model(op: &str) -> Graph {
            let mut graph = Graph::new();
            graph.set_opset_import("", 11);
            let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
            let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
            graph.add_input(x);
            graph.add_output(y);
            graph.insert_node(Node::new(NodeId(0), op, vec![Some(x)], vec![y]));
            graph
        }
        let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
        let mut graph = model("Relu");
        optimize_graph(
            &mut graph,
            &weights,
            OptimizationLevel::All,
            true,
            OpsetConversionPolicy::Auto,
            None,
        )
        .unwrap();
        assert_eq!(graph.opset_import(""), Some(29));
        let mut graph = model("Relu");
        optimize_graph(
            &mut graph,
            &weights,
            OptimizationLevel::All,
            true,
            OpsetConversionPolicy::None,
            None,
        )
        .unwrap();
        assert_eq!(graph.opset_import(""), Some(11));
        let mut graph = model("Relu");
        optimize_graph(
            &mut graph,
            &weights,
            OptimizationLevel::All,
            false,
            OpsetConversionPolicy::Auto,
            None,
        )
        .unwrap();
        assert_eq!(graph.opset_import(""), Some(11));
        let mut graph = model("Relu");
        optimize_graph(
            &mut graph,
            &weights,
            OptimizationLevel::All,
            false,
            OpsetConversionPolicy::Strict,
            None,
        )
        .unwrap();
        assert_eq!(graph.opset_import(""), Some(29));
        let mut graph = model("FutureOp");
        optimize_graph(
            &mut graph,
            &weights,
            OptimizationLevel::All,
            true,
            OpsetConversionPolicy::Auto,
            None,
        )
        .unwrap();
        assert_eq!(graph.opset_import(""), Some(11));
        let error = optimize_graph(
            &mut graph,
            &weights,
            OptimizationLevel::All,
            true,
            OpsetConversionPolicy::Strict,
            None,
        )
        .unwrap_err();
        assert!(
            matches!(error, SessionError::OpsetConversion { diagnostics } if diagnostics.contains("FutureOp"))
        );
        assert!(matches!(
            optimize_graph(
                &mut graph,
                &weights,
                OptimizationLevel::None,
                true,
                OpsetConversionPolicy::Strict,
                None,
            ),
            Err(SessionError::OpsetConversion { .. })
        ));
    }

    #[test]
    fn unknown_option_key_is_rejected() {
        let err = level_of(&[("optimisation", "all")]).unwrap_err();
        assert!(matches!(err, SessionError::UnknownOption { key } if key == "optimisation"));
    }

    #[test]
    fn invalid_optimization_value_is_rejected() {
        let err = level_of(&[("optimization", "aggressive")]).unwrap_err();
        assert!(matches!(
            err,
            SessionError::InvalidOption { key, value, .. } if key == "optimization" && value == "aggressive"
        ));
    }

    #[test]
    fn optimization_level_selects_expected_passes() {
        assert!(OptimizationLevel::None.passes_for(true).is_empty());
        assert_eq!(OptimizationLevel::Basic.passes_for(true).len(), 2);
        let all_passes = OptimizationLevel::All.passes_for(true);
        assert_eq!(
            all_passes.len(),
            nxrt_optimizer::standard_fusion_passes().len()
        );
        let names: Vec<&str> = all_passes.iter().map(|p| p.name()).collect();
        let lower_idx = names
            .iter()
            .position(|&name| name == "MicrosoftDomainLowering")
            .expect("OptimizationLevel::All must include MicrosoftDomainLowering");
        let fuse_idx = names
            .iter()
            .position(|&name| name == "StandardOpFusion")
            .expect("OptimizationLevel::All must include StandardOpFusion");
        assert!(
            lower_idx < fuse_idx,
            "MicrosoftDomainLowering must run before StandardOpFusion: {names:?}"
        );
    }

    // ── EPContext dump options (§21.4 / §55.5) ────────────────────────────────

    #[test]
    fn ep_context_defaults_to_disabled() {
        let ctx = ctx_of(&[]).unwrap();
        assert_eq!(ctx, EpContextDumpConfig::default());
        assert!(!ctx.enable);
        assert_eq!(ctx.file_path, None);
        assert_eq!(ctx.embed_mode, 1);
    }

    #[test]
    fn ep_context_enable_parses_bool_forms() {
        for (v, want) in [
            ("1", true),
            ("0", false),
            ("true", true),
            ("TRUE", true),
            ("false", false),
            ("False", false),
        ] {
            let ctx = ctx_of(&[("ep.context_enable", v)]).unwrap();
            assert_eq!(ctx.enable, want, "value {v:?}");
        }
    }

    #[test]
    fn ep_context_enable_rejects_garbage() {
        let err = ctx_of(&[("ep.context_enable", "yes")]).unwrap_err();
        assert!(matches!(
            err,
            SessionError::InvalidOption { key, value, .. }
                if key == "ep.context_enable" && value == "yes"
        ));
    }

    #[test]
    fn ep_context_file_path_parses_and_empty_clears() {
        let ctx = ctx_of(&[("ep.context_file_path", "/out/net_ctx.onnx")]).unwrap();
        assert_eq!(ctx.file_path, Some(PathBuf::from("/out/net_ctx.onnx")));

        // Empty value falls back to the `<orig>_ctx.onnx` default (None).
        let ctx = ctx_of(&[("ep.context_file_path", "")]).unwrap();
        assert_eq!(ctx.file_path, None);
    }

    #[test]
    fn ep_context_embed_mode_parses_and_rejects() {
        assert_eq!(
            ctx_of(&[("ep.context_embed_mode", "0")])
                .unwrap()
                .embed_mode,
            0
        );
        assert_eq!(
            ctx_of(&[("ep.context_embed_mode", "1")])
                .unwrap()
                .embed_mode,
            1
        );

        let err = ctx_of(&[("ep.context_embed_mode", "2")]).unwrap_err();
        assert!(matches!(
            err,
            SessionError::InvalidOption { key, value, expected }
                if key == "ep.context_embed_mode" && value == "2" && expected == "0, 1"
        ));
    }

    #[test]
    fn ep_context_options_combine_with_optimization() {
        let (level, ctx, conversion) = SessionBuilder::parse_options(&opts(&[
            ("optimization", "all"),
            ("ep.context_enable", "1"),
            ("ep.context_file_path", "/tmp/out_ctx.onnx"),
            ("ep.context_embed_mode", "0"),
            ("opset_conversion", "strict"),
        ]))
        .unwrap();
        assert_eq!(level, OptimizationLevel::All);
        assert_eq!(conversion, OpsetConversionPolicy::Strict);
        assert!(ctx.enable);
        assert_eq!(ctx.file_path, Some(PathBuf::from("/tmp/out_ctx.onnx")));
        assert_eq!(ctx.embed_mode, 0);
    }
}

#[cfg(test)]
mod host_tensor_tests;

pub use nxrt_tensor::{HostElement, OwnedHostArray, PendingHostArray};

#[cfg(all(test, target_os = "macos"))]
mod mlx_controlflow_semantic_tests;
