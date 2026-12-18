//! Graph preparation and native execution over a selected provider. Session
//! composes selected plans; plugin factories use the fixed Host graph compiler.

// Runtime errors preserve typed geometry, provider, and rollback details at
// the Session ABI boundary rather than allocating a box on every failure.
#![allow(clippy::result_large_err)]

mod artifacts;
mod epcontext;
mod functions;
mod host_graph;
mod initializers;
mod kernel;
mod maps;
mod node_state;
mod passes;
mod runtime_error;
pub mod selected;
mod semantic_path;
mod workspace;

pub use artifacts::{
    ArtifactBuildFailure, ArtifactBuildTransaction, ArtifactScope,
    CapturedProviderArtifactRequirement, CompiledProviderArtifacts, ExecutorRouteResidency,
    cleanup_provider_call, record_cleanup_error,
};
pub use epcontext::{EpContextPlacement, restore_ep_context_nodes, validate_ep_context_opsets};
pub use functions::{
    MANAGED_STRING_DEVICE_DECLINE, ProviderPlacement, assign_nodes, contains_model_function_calls,
    expand_model_function_nodes, legalize_declined_model_functions, legalize_for_placement,
    node_capability, node_capability_at_opset, uses_managed_strings,
};
pub use host_graph::{NativeGraphKernel, ScopedHostGraph};
pub use initializers::PendingInitializerBuffers;
pub use kernel::{
    CompiledKernel, ConstantState, KernelCompilation, NodeConstantStates, SelectedGraph,
    SelectedGraphRequest, format_node_identity, is_immutable_initializer,
    resolve_kernel_constant_inputs,
};
pub use maps::{FastMap, FastSet, FxBuildHasher};
pub use node_state::{NodeRunStateRegistry, NodeStateScope, StateVisitor};
pub use nxrt_ep_api::HostTensorRef;
#[cfg(test)]
use nxrt_session::{InferenceSession, PluginExecutionProvider, plugin_interop};
#[cfg(test)]
use nxrt_tensor::PendingHostTensor;
use nxrt_tensor::tensor;
pub use nxrt_tensor::{HostTensorAllocator, Tensor, TensorError, sequence};
pub use passes::{WeightStoreInitializerResolver, run_ep_scoped_passes};
pub use runtime_error::{RuntimeError, RuntimeResult};
pub use selected::NativeGraphCompiler;
#[cfg(test)]
use selected::{HostArenaTicket, test_build as session_build};
pub use workspace::{WorkspaceBounds, WorkspacePreparationReport};

pub type DeviceBindingOutputs = smallvec::SmallVec<[Option<Tensor>; 16]>;

/// Which selected-executor container holds the allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionBufferStorage {
    Resident,
    Shared,
}

/// An observation of a buffer handle, not a memory accounting record.
#[derive(Clone, Copy, Debug)]
pub struct SessionBufferAllocation<'a> {
    pub value: nxrt_ir::ValueId,
    pub name: Option<&'a str>,
    pub allocation: nxrt_memory_api::AllocationIdentity,
    pub buffer_bytes: usize,
    pub storage: SessionBufferStorage,
}

/// A graph output produced by the runtime.
#[derive(Debug)]
pub enum SessionOutput {
    Tensor(Tensor),
    Sequence(sequence::SequenceValue),
}

impl SessionOutput {
    pub fn as_tensor(&self) -> Option<&Tensor> {
        match self {
            Self::Tensor(tensor) => Some(tensor),
            Self::Sequence(_) => None,
        }
    }

    pub fn as_sequence(&self) -> Option<&sequence::SequenceValue> {
        match self {
            Self::Tensor(_) => None,
            Self::Sequence(sequence) => Some(sequence),
        }
    }

    pub fn into_tensor(self) -> Option<Tensor> {
        match self {
            Self::Tensor(tensor) => Some(tensor),
            Self::Sequence(_) => None,
        }
    }

    pub fn into_sequence(self) -> Option<sequence::SequenceValue> {
        match self {
            Self::Tensor(_) => None,
            Self::Sequence(sequence) => Some(sequence),
        }
    }
}
pub use semantic_path::{
    NodeExecutionStateGraphStep, NodeExecutionStatePath, NodeStateVisitResult,
};

/// Whether the node is a standard ONNX operator with executable graph bodies.
pub fn is_control_flow_op(op_type: &str, domain: &str) -> bool {
    domain.is_empty() && matches!(op_type, "If" | "Loop" | "Scan")
}

pub type Result<T> = std::result::Result<T, PreparationError>;

#[derive(Debug, thiserror::Error)]
pub enum PreparationError {
    #[error(transparent)]
    Load(#[from] nxrt_loader::LoaderError),
    #[error(transparent)]
    Ep(#[from] nxrt_ep_api::EpError),
    #[error(transparent)]
    ShapeInfer(#[from] nxrt_shape_inference::ShapeInferError),
    #[error(transparent)]
    Optimize(#[from] nxrt_ir::graph_rewrite::OptimizerError),
    #[error("{0}")]
    Internal(String),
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
    UnsupportedOp(Box<UnsupportedOperator>),
}

/// Operator-set version associated with an operator dispatch failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpsetVersion {
    Known(u64),
    Undeclared,
}

impl From<u64> for OpsetVersion {
    fn from(version: u64) -> Self {
        if version == u64::MAX {
            Self::Undeclared
        } else {
            Self::Known(version)
        }
    }
}

impl std::fmt::Display for OpsetVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Known(version) => version.fmt(f),
            Self::Undeclared => f.write_str("<undeclared>"),
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error(
    "unsupported operator {domain}::{op_type} at {node}, opset {opset}: \
     {reason}; consulted {execution_providers}. Declare missing opset imports, \
     use a provider that supports the operator and opset, or decompose the operator"
)]
pub struct UnsupportedOperator {
    pub op_type: String,
    pub domain: String,
    pub node: String,
    pub opset: OpsetVersion,
    pub reason: String,
    pub execution_providers: String,
}

impl UnsupportedOperator {
    pub fn new(
        node: &nxrt_ir::Node,
        node_id: nxrt_ir::NodeId,
        opset: u64,
        execution_providers: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            op_type: node.op_type.clone(),
            domain: if node.domain().is_empty() {
                "ai.onnx".to_string()
            } else {
                node.domain().to_owned()
            },
            node: if node.name.is_empty() {
                format!("<unnamed node #{}>", node_id.0)
            } else {
                format!("{:?}", node.name)
            },
            opset: opset.into(),
            reason: reason.into(),
            execution_providers: execution_providers.into(),
        }
    }
}

impl From<UnsupportedOperator> for PreparationError {
    fn from(error: UnsupportedOperator) -> Self {
        Self::UnsupportedOp(Box::new(error))
    }
}
