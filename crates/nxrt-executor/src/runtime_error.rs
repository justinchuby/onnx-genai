use std::sync::Arc;

use nxrt_ep_api::EpError;

use crate::{NodeExecutionStatePath, OpsetVersion, PreparationError, UnsupportedOperator};
use nxrt_tensor::TensorError;

pub type RuntimeResult<T> = Result<T, RuntimeError>;

/// Typed failures from selected kernel compilation, compiled state, and artifacts.
#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error(
        "semantic state inventory for {node} failed: {source}; implement the selected provider's complete node-state inventory before capture or restore"
    )]
    NodeExecutionStateInventory {
        node: NodeExecutionStatePath,
        #[source]
        source: Arc<EpError>,
    },
    #[error("node execution-state visitor for {node} failed: {source}")]
    ExecutionStateVisitor {
        node: NodeExecutionStatePath,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("portable node execution state is unsupported: {reason}")]
    UnsupportedExecutionState { reason: String },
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
        source: EpError,
    },
    #[error("CUDA kernel creation failed for {op_type} at {node}, opset {opset}: {source}")]
    CudaKernelCreationFailed {
        node: String,
        op_type: String,
        opset: OpsetVersion,
        source: EpError,
    },
    #[error(transparent)]
    UnsupportedOp(Box<UnsupportedOperator>),
    #[error("internal executor error: {0}")]
    Internal(String),
    #[error(transparent)]
    Ep(#[from] EpError),
    #[error(transparent)]
    Preparation(#[from] PreparationError),
    #[error(transparent)]
    Load(#[from] nxrt_loader::LoaderError),
    #[error(transparent)]
    Graph(#[from] nxrt_ir::GraphError),
    #[error(transparent)]
    Ir(#[from] nxrt_ir::IrError),
    #[error(transparent)]
    ShapeInfer(#[from] nxrt_shape_inference::ShapeInferError),
    #[error(transparent)]
    Tensor(TensorError),
    #[error("input not found: {name}")]
    InputNotFound { name: String },
    #[error("symbol {symbol} bound to conflicting sizes {first} and {second} across bound inputs")]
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
    #[error("no inferred shape for value {value} produced by op {op}")]
    UnresolvedShape { value: String, op: String },
    #[error(
        "cannot size Native tensor storage for value '{value}' with dtype Undefined (dims {dims:?}): the element type is unresolved; run or fix ONNX type inference, or supply a valid explicit tensor type before execution"
    )]
    UnresolvedTensorType { value: String, dims: Vec<usize> },
    #[error("op {op} produced {got} data-dependent output shape(s) but has {expected} output(s)")]
    OutputShapeCountMismatch {
        op: String,
        expected: usize,
        got: usize,
    },
    #[error(
        "runtime broadcast shape resolution failed for node {node} ({domain}::{op_type}): concrete input shapes {input_shapes:?} are not broadcast-compatible, so no valid elementwise output shape exists. To fix: update the model or runtime inputs so each aligned dimension is equal or one of them is 1"
    )]
    RuntimeBroadcastIncompatible {
        node: String,
        domain: String,
        op_type: String,
        input_shapes: Vec<Vec<usize>>,
    },
    #[error("Sequence op {op}: {reason}")]
    SequenceOp { op: String, reason: String },
    #[error("ONNX Optional operator {op}: {reason}")]
    OptionalOp { op: String, reason: String },
    #[error("control-flow op {op}: {reason}")]
    ControlFlow { op: String, reason: String },
    #[error("model source is preserved faithfully but is not executable by this runtime: {reason}")]
    UnsupportedModel { reason: String },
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
    #[error("the ordered provider cannot cover the whole graph: {reason}")]
    OrderedProviderDeclined { reason: String },
    #[error(
        "session build failed: {build}; exact provider-artifact rollback also failed: {rollback}"
    )]
    ExecutionProviderArtifactRollbackFailed {
        #[source]
        build: Box<RuntimeError>,
        rollback: EpError,
    },
    #[error(transparent)]
    Composition(Box<dyn std::error::Error + Send + Sync>),
}

impl RuntimeError {
    pub(crate) fn shape_overflow(value: String, dims: Vec<usize>) -> Self {
        TensorError::ShapeOverflow { value, dims }.into()
    }

    pub(crate) fn unsupported_op(
        node: &nxrt_ir::Node,
        node_id: nxrt_ir::NodeId,
        opset: u64,
        execution_providers: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        UnsupportedOperator::new(node, node_id, opset, execution_providers, reason).into()
    }
}

impl From<TensorError> for RuntimeError {
    fn from(error: TensorError) -> Self {
        match error {
            TensorError::Ep(source) => Self::Ep(source),
            TensorError::Ir(source) => Self::Ir(source),
            TensorError::SequenceOp { op, reason } => Self::SequenceOp { op, reason },
            other => Self::Tensor(other),
        }
    }
}

impl From<nxrt_tensor::sequence::SequenceError> for RuntimeError {
    fn from(error: nxrt_tensor::sequence::SequenceError) -> Self {
        TensorError::from(error).into()
    }
}

impl From<UnsupportedOperator> for RuntimeError {
    fn from(error: UnsupportedOperator) -> Self {
        Self::UnsupportedOp(Box::new(error))
    }
}
