use std::sync::Arc;

use nxrt_ep_api::EpError;

use crate::{NodeExecutionStatePath, OpsetVersion, UnsupportedOperator};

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
}

impl From<UnsupportedOperator> for RuntimeError {
    fn from(error: UnsupportedOperator) -> Self {
        Self::UnsupportedOp(Box::new(error))
    }
}
