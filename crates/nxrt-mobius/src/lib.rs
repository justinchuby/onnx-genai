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
use nxrt_ir::graph_io::{GraphTensorInfo, ModelGraphInfo};

#[derive(Debug, thiserror::Error)]
pub enum MobiusError {
    #[error("invalid model graph construction: {0}")]
    InvalidArgument(String),
    #[error("inspect model/graph source: {0}")]
    Loader(#[from] nxrt_loader::LoaderError),
    #[error("construct model graph IR: {0}")]
    Ir(#[from] nxrt_ir::IrError),
    #[error("validate model graph topology: {0}")]
    Graph(#[from] nxrt_ir::GraphError),
}
pub type Result<T> = std::result::Result<T, MobiusError>;
