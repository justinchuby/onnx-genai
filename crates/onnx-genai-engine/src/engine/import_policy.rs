//! Explicit bounded opaque-constructor policy for bare-container preparation.
use std::num::NonZeroUsize;

/// Actual authored ONNX cache storage, separate from the paged logical KV codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportedKvStorage {
    Float32,
    Float16,
    Bfloat16,
}
/// Bare GGUF in-memory construction limits. These bound major scratch and logical
/// third-party constructor inputs; they do not claim aggregate Host/RSS coverage.
#[derive(Clone, Debug)]
pub struct GgufImportPolicy {
    pub kv_storage: ImportedKvStorage,
    pub graph_bytes: NonZeroUsize,
    pub header_bytes: NonZeroUsize,
    pub max_shards: NonZeroUsize,
    pub metadata_bytes: NonZeroUsize,
    pub max_fact_values: NonZeroUsize,
}
impl Default for GgufImportPolicy {
    fn default() -> Self {
        Self {
            kv_storage: ImportedKvStorage::Float32,
            graph_bytes: NonZeroUsize::new(1024 * 1024).unwrap(),
            header_bytes: NonZeroUsize::new(64 * 1024 * 1024).unwrap(),
            max_shards: NonZeroUsize::new(256).unwrap(),
            metadata_bytes: NonZeroUsize::new(1024 * 1024).unwrap(),
            max_fact_values: NonZeroUsize::new(1024 * 1024).unwrap(),
        }
    }
}
