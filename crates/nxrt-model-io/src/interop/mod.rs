//! Advanced backend-integration and engine interop contracts.
//!
//! Kept outside the crate root so the default surface stays focused on
//! backend-neutral text, tokenization, and tensor/graph I/O.

#[cfg(feature = "cuda")]
pub mod cuda;

pub use crate::decoder_abi::derive_decoder_abi_from_graph;
pub use crate::proposer_graph::ProposerGraphExecution;
