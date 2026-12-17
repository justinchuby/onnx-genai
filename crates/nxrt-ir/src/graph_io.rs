//! Loader-independent public graph port inventory.

/// One graph tensor declaration supplied by the package loader.
///
/// This inventory comes from the ONNX graph interface itself, so compatibility
/// conversion can preserve actual sparse ports, ranks, and dtypes instead of
/// expanding architecture-sized guesses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphTensorInfo {
    pub name: String,
    pub dtype: String,
    /// One entry per axis; `None` denotes a symbolic dimension.
    pub dimensions: Vec<Option<usize>>,
}

/// Explicit input/output inventory for one ONNX component.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelGraphInfo {
    pub inputs: Vec<GraphTensorInfo>,
    pub outputs: Vec<GraphTensorInfo>,
}
