//! Shared typed graph construction and model contracts with explicit input frontends.
//!
//! Runtime source mapping and execution stay with the caller's admitted weight
//! owner. `graph_recipe` preserves the existing rendering implementation as a
//! transitional regression oracle, not the final production lowering API.
#![forbid(unsafe_code)]
pub mod builder;
pub mod component;
pub mod gguf;
pub mod graph_recipe;
pub mod io;
pub mod metadata;
pub mod models;
pub mod nn;
pub use onnx_genai_genai_config::{GraphTensorInfo, ModelGraphInfo};

#[derive(Debug, thiserror::Error)]
pub enum MobiusError {
    #[error("invalid model graph construction: {0}")]
    InvalidArgument(String),
    #[error("inspect model/graph source: {0}")]
    Loader(#[from] onnx_runtime_loader::LoaderError),
    #[error("construct model graph IR: {0}")]
    Ir(#[from] onnx_runtime_ir::IrError),
    #[error("validate model graph topology: {0}")]
    Graph(#[from] onnx_runtime_ir::GraphError),
}
pub type Result<T> = std::result::Result<T, MobiusError>;

/// Immutable compiler-contract inputs for the caller's framed identity digest.
/// These bytes contain code only: no tensor or original source payload is read.
/// Chain with the selected frontend/builder's own compiler_source_inputs.
pub fn compiler_source_inputs() -> [(&'static str, &'static [u8]); 3] {
    [
        ("mobius/lib.rs", include_bytes!("lib.rs")),
        ("mobius/io.rs", include_bytes!("io.rs")),
        ("mobius/metadata.rs", include_bytes!("metadata.rs")),
    ]
}
