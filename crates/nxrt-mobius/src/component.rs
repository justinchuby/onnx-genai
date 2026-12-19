//! Format-independent stateless graph artifact. Execution and actual source
//! admission stay with the canonical runtime loader and caller.
use crate::{ModelGraphInfo, Result};
use nxrt_ir::{DataType, Graph};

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

impl TensorBinding {
    /// GGUF exporters may pad a tensor's outer rank with singleton axes. Keep
    /// those axes at storage, but remove them only at the semantic boundary.
    pub(crate) fn trim_leading_singletons(&mut self, rank: usize) {
        while self.logical_shape.len() > rank && self.logical_shape[0] == 1 {
            self.logical_shape.remove(0);
        }
    }

    pub(crate) fn has_redundant_storage_axes(&self) -> bool {
        let n = self.storage_shape.len();
        let m = self.logical_shape.len();
        self.packed_format.is_none()
            && n > m
            && self.storage_shape[..n - m].iter().all(|&d| d == 1)
            && self.storage_shape[n - m..] == self.logical_shape
    }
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
