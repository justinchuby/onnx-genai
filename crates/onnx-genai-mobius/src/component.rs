//! Format-independent stateless graph artifact. Execution and actual source
//! admission stay with the canonical runtime loader and caller.
use crate::{ModelGraphInfo, Result};
use onnx_runtime_ir::{DataType, Graph};

/// Original keyed initializer geometry. Storage and decoded logical dimensions
/// remain distinct; actual source offsets/authority belong to the input frontend
/// and canonical loader, not the shared topology builder.
#[derive(Clone, Debug)]
pub struct TensorBinding {
    pub name: String,
    pub storage_dtype: DataType,
    pub storage_shape: Vec<usize>,
    pub logical_shape: Vec<usize>,
    pub packed_format: Option<String>,
}

#[derive(Clone, Debug)]
pub struct LinearWeights {
    pub weight: String,
    pub bias: Option<String>,
}

pub struct GraphArtifact {
    pub graph: Graph,
    pub source_bindings: Vec<TensorBinding>,
}
impl GraphArtifact {
    pub fn graph_info(&self) -> Result<ModelGraphInfo> {
        crate::io::model_graph_info(&self.graph)
    }
}
