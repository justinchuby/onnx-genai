//! # `nxrt-ep-qnn`
//!
//! Native, pure-Rust Qualcomm QAIRT/QNN Execution Provider supporting **both**
//! `QnnHtp` (Hexagon NPU) and `QnnGpu` (Adreno GPU) with zero compile-time C++/CMake
//! or Qualcomm SDK dependencies.
//!
//! ## Architecture
//!
//! * [`ffi`] — Thin, Miri-sound `#[repr(C)]` bindings to Qualcomm QAIRT C API v2.x
//!   (`QnnInterface.h`, `QnnTypes.h`, `QnnBackend.h`, `QnnDevice.h`, `QnnContext.h`,
//!   `QnnGraph.h`, `QnnTensor.h`, `QnnMem.h`, `QnnSystemContext.h`, plus HTP and GPU
//!   custom configs).
//! * [`loader`] — Dynamic `libloading` loader for `QnnHtp`, `QnnGpu`, and `QnnSystem`
//!   with graceful degradation when absent (`RULES.md` Rule 9).
//! * [`runtime`] — Safe RAII wrappers for backend, device, HTP burst DCVS v3 power
//!   voting, `backendValidateOpConfig`, and `QnnSystemContext` metadata inspection.
//! * [`shared_context`] — General cross-session [`QnnSharedContext`] deduplicating
//!   identical constant weights across arbitrary sessions (`AR-64` prefill + `AR-1`
//!   decode, multi-context buckets, speculative draft+verify, sibling sessions) via
//!   content-addressed [`WeightId`] and serializing into a single shared `.bin` context.
//! * [`lowering`] — Pure standard ONNX opset 21/23 -> `qti.aisw` lowering (zero
//!   `com.microsoft::MatMulNBits`, zero `com.microsoft::GroupQueryAttention`) with
//!   EP-internal QDQ fusion (`DequantizeLinear(INT4/UINT4/INT8, block_size=32) -> MatMul`,
//!   full-QDQ `uint16` residual preservation, and opset 23 `Attention` decomposition).
//!   LPBQ re-encoding preserves the declared block scales or falls back to another lowering.
//!   Explicit [`HtpPrecision::Float16`] also permits `BW_FLOAT_BLOCK` for a graph-declared
//!   FP16 MatMul with signed INT8 or INT4 weights, complete blocks along K, and scalar A16
//!   Q/DQ. INT4 prefers a validated, exact LPBQ lowering. `BW_FLOAT_BLOCK` preserves
//!   the original coefficients and per-block affine entries and computes in FP16.
//! * [`partition`] — Dynamic capability validation via `backendValidateOpConfig` and
//!   convex (acyclic) subgraph partitioning.
//! * [`provider`] — Unified [`QnnExecutionProvider`] implementing
//!   [`nxrt_ep_api::ExecutionProvider`] for both HTP and GPU.

#![deny(clippy::mem_forget)]

pub mod config;
pub mod error;
pub mod ffi;
pub mod kernel;
pub mod loader;
pub mod lowering;
#[cfg(all(windows, target_arch = "aarch64"))]
mod mapped_context;
pub mod partition;
pub mod provider;
pub mod rpcmem;
pub mod runtime;
pub mod shared_context;

#[cfg(test)]
pub(crate) mod mock;

pub use config::{
    GpuConfig, GpuPerformanceHint, GpuPrecision, HtpConfig, HtpPerformanceMode, HtpPrecision,
    QnnBackendKind, QnnConfig, QnnLogLevel,
};
pub use error::{QnnError, Result};
pub use kernel::QnnCompiledGraphKernel;
pub use loader::{QnnLibrary, QnnSystemLibrary};
pub use partition::{QnnPartition, compile_partition, partition_graph};
pub use provider::{
    QNN_FUSED_DOMAIN, QNN_FUSED_OP, QnnExecutionProvider, compiled_qnn_backend, is_qnn_fused_node,
};
pub use rpcmem::{HtpSharedBufferSlice, RegisteredQnnMem, RpcMemBuffer, RpcMemLoader};
pub use runtime::{ContextBinaryMetadata, QnnRuntime};
pub use shared_context::{
    BwFloatBlockBitwidth, IoTensorSpec, OwnedQnnTensor, QnnSharedContext, QnnSharedContextArtifact,
    QuantEncoding, RegisteredContextWeight, SharedContextStats, WeightId,
};
