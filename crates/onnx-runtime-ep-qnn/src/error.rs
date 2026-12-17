//! Actionable errors for the native pure-Rust QAIRT/QNN execution provider.
//!
//! Follows `RULES.md` Rule 1: every error names the QNN operation, backend,
//! decoded QNN status code/category, and remediation guidance.

use std::path::PathBuf;

use onnx_runtime_ep_api::EpError;

use crate::config::QnnBackendKind;
use crate::ffi::Qnn_ErrorHandle_t;

/// Convenience result alias for QNN EP operations.
pub type Result<T> = std::result::Result<T, QnnError>;

/// Structured, actionable errors produced by `onnx-runtime-ep-qnn`.
#[derive(Debug, thiserror::Error)]
pub enum QnnError {
    #[error(
        "failed to load QNN {backend} library ({library}): {reason}; searched paths: {searched:?}. \
         Install Qualcomm QAIRT runtime libraries or configure QnnConfig::with_backend_library / \
         QnnConfig::with_library_dir"
    )]
    LibraryNotFound {
        backend: QnnBackendKind,
        library: String,
        searched: Vec<PathBuf>,
        reason: String,
    },

    #[error(
        "QNN {backend} library {path} does not export required symbol '{symbol}': {reason}; \
         verify this is a valid Qualcomm QAIRT {backend} backend library (QNN API v2.x)"
    )]
    MissingSymbol {
        backend: QnnBackendKind,
        path: PathBuf,
        symbol: &'static str,
        reason: String,
    },

    #[error(
        "QNN {backend} interface version {major}.{minor}.{patch} is incompatible (expected QNN core API v2.x); \
         upgrade or match the QAIRT runtime DLL/SO"
    )]
    IncompatibleApiVersion {
        backend: QnnBackendKind,
        major: u32,
        minor: u32,
        patch: u32,
    },

    #[error("QNN {backend} call `{operation}` failed with status {code} ({category}): {detail}")]
    ApiFailed {
        backend: QnnBackendKind,
        operation: &'static str,
        raw_handle: Qnn_ErrorHandle_t,
        code: u16,
        category: &'static str,
        detail: String,
    },

    #[error("QNN {backend} does not expose required vtable entry `{entry}`")]
    MissingVtableEntry {
        backend: QnnBackendKind,
        entry: &'static str,
    },

    #[error(
        "QNN {backend} graph compilation rejected node '{node}' ({domain}::{op_type}): {reason}"
    )]
    UnsupportedOp {
        backend: QnnBackendKind,
        node: String,
        domain: String,
        op_type: String,
        reason: String,
    },

    #[error(
        "QNN {backend} requires static tensor shapes for '{tensor}': got shape {shape}; \
         specialize symbolic dimensions via SessionBuilder::with_dimension_override before compiling"
    )]
    DynamicShapeUnsupported {
        backend: QnnBackendKind,
        tensor: String,
        shape: String,
    },

    #[error("QNN shared context conflict for {resource}: {reason}")]
    SharedContext { resource: String, reason: String },

    #[error(
        "QNN {backend} execution shape/size mismatch for tensor '{tensor}': expected {expected_bytes} bytes, got {actual_bytes} bytes; \
         verify input/output tensor shapes and dtypes match the compiled static graph"
    )]
    TensorByteMismatch {
        backend: QnnBackendKind,
        tensor: String,
        expected_bytes: usize,
        actual_bytes: usize,
    },

    #[error("QNN invalid configuration ({field}): {reason}")]
    InvalidConfig { field: &'static str, reason: String },

    #[error("QNN I/O failure for {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl QnnError {
    /// Construct an actionable API error from a raw `Qnn_ErrorHandle_t`.
    pub fn from_status(
        backend: QnnBackendKind,
        operation: &'static str,
        raw_handle: Qnn_ErrorHandle_t,
        detail: impl Into<String>,
    ) -> Self {
        let code = (raw_handle & 0xFFFF) as u16;
        let category = classify_qnn_error_code(code);
        Self::ApiFailed {
            backend,
            operation,
            raw_handle,
            code,
            category,
            detail: detail.into(),
        }
    }

    /// True if this error represents an unsupported feature / not-supported status.
    pub fn is_not_supported(&self) -> bool {
        matches!(self, Self::ApiFailed { code: 1000, .. })
    }
}

/// Decode the 16-bit QNN component error code from `QnnCommon.h` ranges.
pub fn classify_qnn_error_code(code: u16) -> &'static str {
    match code {
        0 => "QNN_SUCCESS",
        1000 => "QNN_COMMON_ERROR_NOT_SUPPORTED",
        1002 => "QNN_COMMON_ERROR_MEM_ALLOC",
        1003 => "QNN_COMMON_ERROR_SYSTEM",
        1004 => "QNN_COMMON_ERROR_INVALID_ARGUMENT",
        1005 => "QNN_COMMON_ERROR_OPERATION_NOT_PERMITTED",
        1006 => "QNN_COMMON_ERROR_PLATFORM_NOT_SUPPORTED",
        1007 => "QNN_COMMON_ERROR_SYSTEM_COMMUNICATION",
        1008 => "QNN_COMMON_ERROR_INCOMPATIBLE_BINARIES",
        1009 => "QNN_COMMON_ERROR_LOADING_BINARIES",
        1010 => "QNN_COMMON_ERROR_RESOURCE_UNAVAILABLE",
        1011 => "QNN_COMMON_ERROR_SYSTEM_COMMUNICATION_FATAL",
        1100 => "QNN_COMMON_ERROR_GENERAL",
        1001..=1999 => "QNN_COMMON_ERROR",
        2000..=2999 => "QNN_PROPERTY_ERROR",
        3000..=3999 => "QNN_OP_PACKAGE_ERROR",
        4000 => "QNN_BACKEND_ERROR_CANNOT_INITIALIZE",
        4003 => "QNN_BACKEND_ERROR_NOT_SUPPORTED",
        4004 => "QNN_BACKEND_ERROR_INVALID_ARGUMENT",
        4011 => "QNN_BACKEND_ERROR_INVALID_HANDLE",
        4012 => "QNN_BACKEND_ERROR_INVALID_CONFIG",
        4001..=4999 => "QNN_BACKEND_ERROR",
        5000 => "QNN_CONTEXT_ERROR_INVALID_ARGUMENT",
        5001 => "QNN_CONTEXT_ERROR_CTX_DOES_NOT_EXIST",
        5002 => "QNN_CONTEXT_ERROR_INVALID_HANDLE",
        5003 => "QNN_CONTEXT_ERROR_NOT_FINALIZED",
        5004 => "QNN_CONTEXT_ERROR_BINARY_VERSION",
        5005 => "QNN_CONTEXT_ERROR_CREATE_FROM_BINARY",
        5006 => "QNN_CONTEXT_ERROR_GET_BINARY_SIZE_FAILED",
        5007 => "QNN_CONTEXT_ERROR_GET_BINARY_FAILED",
        5008 => "QNN_CONTEXT_ERROR_BINARY_CONFIGURATION",
        5010 => "QNN_CONTEXT_ERROR_INVALID_CONFIG",
        5011 => "QNN_CONTEXT_ERROR_BINARY_SUBOPTIMAL",
        5009..=5999 => "QNN_CONTEXT_ERROR",
        6000 => "QNN_GRAPH_ERROR_INVALID_ARGUMENT",
        6001 => "QNN_GRAPH_ERROR_INVALID_HANDLE",
        6002 => "QNN_GRAPH_ERROR_GRAPH_DOES_NOT_EXIST",
        6003 => "QNN_GRAPH_ERROR_INVALID_NAME",
        6004 => "QNN_GRAPH_ERROR_INVALID_TENSOR",
        6005 => "QNN_GRAPH_ERROR_INVALID_OP_CONFIG",
        6007 => "QNN_GRAPH_ERROR_UNCONNECTED_NODE",
        6020 => "QNN_GRAPH_ERROR_CREATE_FAILED",
        6021 => "QNN_GRAPH_ERROR_OPTIMIZATION_FAILED",
        6022 => "QNN_GRAPH_ERROR_FINALIZE_FAILED",
        6023 => "QNN_GRAPH_ERROR_GRAPH_NOT_FINALIZED",
        6024 => "QNN_GRAPH_ERROR_GRAPH_FINALIZED",
        6006..=6999 => "QNN_GRAPH_ERROR",
        7000..=7999 => "QNN_TENSOR_ERROR",
        8000..=8999 => "QNN_MEM_ERROR",
        9000..=9999 => "QNN_SIGNAL_ERROR",
        10000..=10999 => "QNN_ERROR_API_ERROR",
        11000..=11999 => "QNN_LOG_ERROR",
        12000..=12999 => "QNN_PROFILE_ERROR",
        13000..=13999 => "QNN_PERF_INFRASTRUCTURE_ERROR",
        14000..=14999 => "QNN_DEVICE_ERROR",
        15000..=15999 => "QNN_GLOBAL_CONFIG_ERROR",
        30000..=49999 => "QNN_SYSTEM_ERROR",
        60000..=60999 => "QNN_INTERFACE_ERROR",
        _ => "QNN_UNKNOWN_ERROR",
    }
}

impl From<QnnError> for EpError {
    fn from(err: QnnError) -> Self {
        match err {
            QnnError::LibraryNotFound {
                library, reason, ..
            } => EpError::EpLoadFailed {
                path: PathBuf::from(library),
                reason,
            },
            QnnError::MissingSymbol { path, reason, .. } => EpError::EpLoadFailed { path, reason },
            other => EpError::KernelFailed(other.to_string()),
        }
    }
}
