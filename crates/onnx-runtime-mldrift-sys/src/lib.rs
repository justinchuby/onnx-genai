//! Raw bindings for the ML Drift bridge. Loading and safe ownership belong to
//! the caller. No native library is linked by this crate.

#![allow(non_camel_case_types)]

/// Primitive ABI for graph construction and device execution.
pub mod v4;
