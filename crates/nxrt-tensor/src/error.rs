#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum TensorError {
    #[error(
        "tensor dimensions or storage geometry cannot be represented for value {value} (dims {dims:?}); reduce tensor dimensions or the requested storage extent"
    )]
    ShapeOverflow { value: String, dims: Vec<usize> },

    #[error("external buffer for device binding '{binding}' cannot be used: {reason}")]
    ExternalBuffer { binding: String, reason: String },

    #[error(
        "device binding '{binding}' validation registration failed: {initialization}; releasing its unpublished backing also failed: {cleanup}; original ownership remains retained or quarantined, so inspect the provider's release diagnostics before recreating its context"
    )]
    DeviceBindingRollbackFailed {
        binding: String,
        #[source]
        initialization: Box<nxrt_ep_api::EpError>,
        cleanup: Box<nxrt_ep_api::EpError>,
    },

    #[error(
        "initialize Host tensor {dtype:?} {shape:?} payload: {source}; repair the initializer or release memory before retrying"
    )]
    HostTensorInitialization {
        dtype: nxrt_ir::DataType,
        shape: Vec<usize>,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    #[error("tensor storage error: {0}")]
    Internal(String),

    #[error("Sequence op {op}: {reason}")]
    SequenceOp { op: String, reason: String },

    #[error(transparent)]
    Ep(#[from] nxrt_ep_api::EpError),

    #[error(transparent)]
    Ir(#[from] nxrt_ir::IrError),
}

pub type Result<T> = std::result::Result<T, TensorError>;
