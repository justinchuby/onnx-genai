#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ModelIoError {
    #[cfg(feature = "cuda")]
    #[error("CUDA error: {0}")]
    Cuda(String),
    #[error("{backend} {operation}: {source}")]
    BackendExecution {
        backend: &'static str,
        operation: String,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("{operation}: {source}")]
    Context {
        operation: String,
        #[source]
        source: Box<ModelIoError>,
    },
    #[error("Invalid argument: {0}")]
    InvalidArgument(String),
    #[error("Tokenizer error: {0}")]
    Tokenizer(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}
pub type Result<T> = std::result::Result<T, ModelIoError>;
