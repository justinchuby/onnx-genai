//! The executable graph source, independent of decoder/component purpose.
//! This selection configures the caller's existing session builder; placement,
//! source admission, resources, limits and cancellation remain with the caller.
use onnx_runtime_session::{KeyedWeightFile, SessionBuilder};
use std::path::PathBuf;

#[derive(Clone)]
pub(crate) enum NativeModelSource {
    File(PathBuf),
    KeyedGraph(Box<onnx_runtime_ir::Graph>),
    GgufGraph(Box<onnx_runtime_ir::Graph>),
    /// An already loaded graph with its original immutable initializer owner.
    BoundGraph {
        graph: Box<onnx_runtime_ir::Graph>,
        weights: std::sync::Arc<onnx_runtime_loader::WeightStore>,
    },
}
impl NativeModelSource {
    /// Already loaded IR shares a fixed initializer-store identity. It must
    /// never be folded/reindexed again when constructing another executor.
    pub(crate) fn optimization_for(&self, requested: &'static str) -> &'static str {
        match self {
            Self::BoundGraph { .. } => "none",
            Self::File(_) | Self::KeyedGraph(_) | Self::GgufGraph(_) => requested,
        }
    }
    pub(crate) fn configure(
        self,
        builder: SessionBuilder,
        weights: &[KeyedWeightFile],
    ) -> SessionBuilder {
        match self {
            Self::File(path) => {
                let mut builder = builder.model(path);
                for file in weights {
                    builder = builder.keyed_weight_file(file.clone());
                }
                builder
            }
            Self::BoundGraph {
                graph,
                weights: owner,
            } => {
                let mut builder = builder.model_graph(*graph, owner);
                // If an internal caller supplies conflicting keyed files, let
                // SessionBuilder's canonical Bound+Keyed error reject them.
                for file in weights {
                    builder = builder.keyed_weight_file(file.clone());
                }
                builder
            }
            Self::KeyedGraph(graph) | Self::GgufGraph(graph) => {
                builder.model_graph_with_keyed_weights(*graph, weights.to_vec())
            }
        }
    }
}

/// Exact cold load context for a new executor over immutable loaded sources.
/// Captured from the real loader, never reconstructed from an EP flag/env.
#[derive(Clone)]
pub(crate) struct NativeExecutorContext {
    pub(crate) device: crate::native_decode::NativeDecodeDevice,
    pub(crate) cpu_resources: onnx_runtime_ep_cpu::CpuMemoryResources,
    pub(crate) limits: onnx_runtime_loader::OnnxLoadLimits,
}
