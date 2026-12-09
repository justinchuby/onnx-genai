//! Raw bindings for the ML Drift bridge. Loading and safe ownership belong to
//! the caller. No native library is linked by this crate.

#![allow(non_camel_case_types)]

/// Primitive ABI for the new bridge.
pub mod v1;

/// Builder ABI exported by the current native backend.
pub mod builder_v8;
