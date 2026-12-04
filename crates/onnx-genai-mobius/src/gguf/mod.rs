//! GGUF input resolution into shared typed architecture builders. Selection is
//! owned here; Engine callers never dispatch on model-family names.
mod dense;
use crate::models::dense as model;
use crate::{MobiusError, Result};
pub use model::BuiltModel;
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue};

/// Coarse construction guards. No per-node credit or mutable budget owner.
#[derive(Clone, Copy, Debug)]
pub struct BuildOptions {
    pub cache_dtype: DataType,
    pub max_layers: usize,
    pub max_tensors: usize,
    pub max_nodes: usize,
    pub max_inline_bytes: usize,
}
/// Build the architecture actually declared by this admitted GGUF index.
/// Current direct production coverage is explicit dense causal LLAMA/Qwen2/Qwen3/Gemma profiles. Other
/// Mobius architecture routes remain explicit work, not a generic fallback.
pub fn build(index: &GgufIndex<'_>, options: BuildOptions) -> Result<BuiltModel> {
    match index.metadata.get("general.architecture") {
        Some(GgufMetadataValue::String("llama")) => {
            let config = dense::resolve_dense(
                index, dense::DenseProfile::Llama, options.cache_dtype, options.max_layers, options.max_tensors,
            )?;
            model::build(&config, options.max_nodes, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("qwen2")) => {
            let config=dense::resolve_dense(index,dense::DenseProfile::Qwen2,options.cache_dtype,options.max_layers,options.max_tensors)?;
            model::build(&config,options.max_nodes,options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("qwen3")) => {
            let config = dense::resolve_dense(index, dense::DenseProfile::Qwen3,
                options.cache_dtype, options.max_layers, options.max_tensors)?;
            model::build(&config, options.max_nodes, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("gemma")) => {
            let config = dense::resolve_dense(index, dense::DenseProfile::Gemma,
                options.cache_dtype, options.max_layers, options.max_tensors)?;
            model::build(&config, options.max_nodes, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String(architecture)) => Err(MobiusError::InvalidArgument(format!(
            "GGUF architecture {architecture:?} has no direct typed builder in this revision; implement its complete declared topology, tensor transforms and state contract rather than treating it as LLAMA"
        ))),
        _ => Err(MobiusError::InvalidArgument(
            "GGUF general.architecture must be an actual string metadata field; supply a complete model container".into(),
        )),
    }
}
/// Small source segments for the caller's existing framed identity digest.
pub fn compiler_source_inputs() -> [(&'static str, &'static [u8]); 5] {
    [
        ("gguf/mod.rs", include_bytes!("mod.rs")),
        ("gguf/dense.rs", include_bytes!("dense.rs")),
        ("models/mod.rs", include_bytes!("../models/mod.rs")),
        ("models/dense.rs", include_bytes!("../models/dense.rs")),
        ("graph_builder.rs", include_bytes!("../graph_builder.rs")),
    ]
}
