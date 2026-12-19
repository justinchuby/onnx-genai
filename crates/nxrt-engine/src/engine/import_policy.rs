//! Model construction policy and coarse guards for bare GGUF preparation.
use crate::EngineConfig;
use nxrt_model_io::gguf_inspection::{DEFAULT_GGUF_HEADER_BYTES, DEFAULT_GGUF_MAX_SHARDS};
use std::{num::NonZeroUsize, path::Path};

/// Actual authored ONNX cache storage, separate from the paged logical KV codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportedKvStorage {
    Float32,
    Float16,
    Bfloat16,
    Float8E4M3Fn,
}

impl ImportedKvStorage {
    /// Attention KV storage when none is requested: Float16, as llama.cpp
    /// stores its KV cache by default. Convolution and recurrent state stay
    /// Float32. Architectures listed here keep Float32 until their narrow-KV
    /// graph supports fixed-capacity, graph-captured decode on every Native
    /// device (Gemma 4 KV-shared layers read the source layer's present cache;
    /// NemoChonk implements only Float32 state).
    pub fn default_for_gguf_architecture(architecture: Option<&str>) -> Self {
        match architecture {
            Some("gemma4" | "nemochonk") => Self::Float32,
            _ => Self::Float16,
        }
    }
}
/// Bare GGUF in-memory construction limits. These bound major scratch and logical
/// third-party constructor inputs; they do not claim aggregate Host/RSS coverage.
#[derive(Clone, Debug)]
pub struct GgufImportPolicy {
    /// Explicit original HF model configuration; never discovered or downloaded.
    /// Its typed source frontend may supplement missing semantic facts only.
    pub hf_config: Option<std::path::PathBuf>,
    /// Explicit original JSON sources consumed by a paired source frontend.
    /// Keys name semantic source roles, never files discovered beside weights.
    pub auxiliary_configs: std::collections::BTreeMap<String, std::path::PathBuf>,
    /// Request a fixed-capacity unpadded dense attention graph.
    pub fixed_attention: bool,
    /// Requested attention KV storage. `None` selects
    /// [`ImportedKvStorage::default_for_gguf_architecture`] (Float32 for the
    /// windowed image worker); an explicit value is honored or rejected.
    pub kv_storage: Option<ImportedKvStorage>,
    /// Opt in to a Native CPU windowed-image worker with this combined Host KV
    /// payload ceiling. The ordinary GGUF workflows do not select this mode.
    pub windowed_image_max_peak_kv_bytes: Option<NonZeroUsize>,
    /// Opt in, through the Engine API only, to disposable eager Native CUDA
    /// image generation with this logical Device KV payload ceiling. Actual
    /// Device allocations remain charged by the Native CUDA governor.
    pub windowed_cuda_image_max_peak_kv_bytes: Option<NonZeroUsize>,
    pub graph_bytes: NonZeroUsize,
    pub header_bytes: NonZeroUsize,
    pub max_shards: NonZeroUsize,
    pub metadata_bytes: NonZeroUsize,
    pub max_fact_values: NonZeroUsize,
}
impl Default for GgufImportPolicy {
    fn default() -> Self {
        Self {
            hf_config: None,
            auxiliary_configs: Default::default(),
            fixed_attention: false,
            kv_storage: None,
            windowed_image_max_peak_kv_bytes: None,
            windowed_cuda_image_max_peak_kv_bytes: None,
            graph_bytes: NonZeroUsize::new(1024 * 1024).unwrap(),
            header_bytes: DEFAULT_GGUF_HEADER_BYTES,
            max_shards: DEFAULT_GGUF_MAX_SHARDS,
            metadata_bytes: NonZeroUsize::new(1024 * 1024).unwrap(),
            max_fact_values: NonZeroUsize::new(1024 * 1024).unwrap(),
        }
    }
}

impl GgufImportPolicy {
    pub(super) fn windowed_image_peak_kv_bytes(&self) -> anyhow::Result<Option<NonZeroUsize>> {
        anyhow::ensure!(
            self.windowed_image_max_peak_kv_bytes.is_none()
                || self.windowed_cuda_image_max_peak_kv_bytes.is_none(),
            "select exactly one windowed image KV policy: Host for Native CPU or Device for disposable Native CUDA"
        );
        Ok(self
            .windowed_image_max_peak_kv_bytes
            .or(self.windowed_cuda_image_max_peak_kv_bytes))
    }

    /// Whether an explicit JSON source requires a bare GGUF consumer.
    pub fn has_source_configs(&self) -> bool {
        self.hf_config.is_some() || !self.auxiliary_configs.is_empty()
    }
}

/// Engine options accepted at the authored workflow package boundary.
pub(crate) struct WorkflowPackageConfig(EngineConfig);

impl WorkflowPackageConfig {
    pub(crate) fn admit(directory: &Path, config: EngineConfig) -> anyhow::Result<Self> {
        anyhow::ensure!(
            config.gguf_import.windowed_image_peak_kv_bytes()?.is_none(),
            "workflow package {} cannot select the original GGUF windowed image worker; prepare the original decoder and its mmproj",
            directory.display()
        );
        anyhow::ensure!(
            !config.gguf_import.has_source_configs(),
            "workflow package {} has no GGUF source configuration consumer; remove --hf-config/--gguf-source-config or select original GGUF sources",
            directory.display()
        );
        anyhow::ensure!(
            config.startup_lora.is_empty(),
            "--lora/--lora-scaled startup files require an ordinary Native CPU contracted decoder and its proved low-rank targets; this composite workflow has no startup file-registration capability"
        );
        Ok(Self(config))
    }

    pub(crate) fn into_inner(self) -> EngineConfig {
        self.0
    }
}
