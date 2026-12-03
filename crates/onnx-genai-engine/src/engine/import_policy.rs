//! Explicit bounded opaque-constructor policy for bare-container preparation.
use std::{
    num::{NonZeroU64, NonZeroUsize},
    path::PathBuf,
};

/// Actual authored ONNX cache storage, separate from the paged logical KV codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportedKvStorage {
    Float32,
    Float16,
    Bfloat16,
}
#[cfg(feature = "native-backend")]
impl ImportedKvStorage {
    pub(super) fn onnx_code(self) -> u32 {
        match self {
            Self::Float32 => 1,
            Self::Float16 => 10,
            Self::Bfloat16 => 16,
        }
    }
}

/// Bare GGUF import output/cache limits. These bound owned scratch and logical
/// third-party constructor inputs; they do not claim aggregate Host/RSS coverage.
#[derive(Clone, Debug)]
pub struct GgufImportPolicy {
    /// Writable independently of the immutable source directory.
    pub cache_root: PathBuf,
    pub kv_storage: ImportedKvStorage,
    pub graph_bytes: NonZeroUsize,
    pub header_bytes: NonZeroUsize,
    pub metadata_bytes: NonZeroUsize,
    pub max_fact_values: NonZeroUsize,
    pub max_fact_text_bytes: NonZeroUsize,
    pub render_operations: NonZeroU64,
}
impl Default for GgufImportPolicy {
    fn default() -> Self {
        Self {
            cache_root: std::env::temp_dir().join("nxrt-prepared-models"),
            kv_storage: ImportedKvStorage::Float32,
            graph_bytes: NonZeroUsize::new(1024 * 1024).unwrap(),
            header_bytes: NonZeroUsize::new(64 * 1024 * 1024).unwrap(),
            metadata_bytes: NonZeroUsize::new(1024 * 1024).unwrap(),
            max_fact_values: NonZeroUsize::new(1024 * 1024).unwrap(),
            max_fact_text_bytes: NonZeroUsize::new(16 * 1024 * 1024).unwrap(),
            render_operations: NonZeroU64::new(10_000_000).unwrap(),
        }
    }
}
