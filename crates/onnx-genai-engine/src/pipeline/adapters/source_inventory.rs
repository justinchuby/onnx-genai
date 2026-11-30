//! Saved source facts. Neither names nor geometry authorize physical ONNX
//! application until the Native session proves its own matching initializer.
use super::MemoryLease;
use onnx_genai_metadata::AdapterFactorStoragePair;
use std::sync::Arc;

pub(crate) struct SourceFactor {
    pub(crate) prefix: Arc<str>,
    pub(crate) source_parameter: Arc<str>,
    pub(crate) input_features: usize,
    pub(crate) output_features: usize,
    pub(crate) rank: usize,
    pub(crate) alpha: f64,
    pub(crate) factor_storage: Option<AdapterFactorStoragePair>,
}
pub(crate) struct SourceFactors {
    pub(crate) entries: Vec<SourceFactor>,
    pub(crate) _lease: MemoryLease,
}

/// Distinguish each saved format's real identity boundary. JSON has no separate
/// header/configuration, so its bounded streamed container digest is the proof.
#[cfg(feature = "native-backend")]
enum Snapshot {
    Peft {
        configuration: [u8; 32],
        header: [u8; 32],
    },
    Gguf {
        header: [u8; 32],
    },
    Json {
        container: [u8; 32],
    },
}
#[cfg(feature = "native-backend")]
pub(super) struct SourceInventory {
    pub(super) factors: SourceFactors,
    snapshot: Snapshot,
}
#[cfg(feature = "native-backend")]
impl SourceInventory {
    pub(super) fn inspect(
        root: &std::path::Path,
        weight: &onnx_genai_metadata::AdapterWeightArtifact,
        artifact: &onnx_genai_metadata::AdapterArtifact,
        authority: &dyn super::MemoryGovernor,
    ) -> anyhow::Result<Self> {
        use onnx_genai_metadata::AdapterWeightFormat;
        let (factors, snapshot) = match weight.format {
            AdapterWeightFormat::HfPeft => {
                let inventory =
                    super::peft::inventory::inspect_source(root, weight, artifact, authority)?;
                (
                    inventory.factors,
                    Snapshot::Peft {
                        configuration: inventory.configuration_digest,
                        header: inventory.header_digest,
                    },
                )
            }
            AdapterWeightFormat::Gguf => {
                let inventory =
                    super::gguf::inventory::inspect_source(root, weight, artifact, authority)?;
                (
                    inventory.factors,
                    Snapshot::Gguf {
                        header: inventory.header_digest,
                    },
                )
            }
            AdapterWeightFormat::Json => {
                let inventory =
                    super::json_inventory::inspect_source(root, weight, artifact, authority)?;
                (
                    inventory.factors,
                    Snapshot::Json {
                        container: inventory.digest,
                    },
                )
            }
            _ => anyhow::bail!(
                "automatic adapter discovery cannot inspect source format {:?}; choose a declared portable JSON, HF PEFT or GGUF source",
                weight.format
            ),
        };
        Ok(Self { factors, snapshot })
    }
    pub(super) fn verify(&self, alias: &str, loaded: &super::LoadedAdapter) -> anyhow::Result<()> {
        use super::AdapterSourceIdentity;
        let matches = match (
            &self.snapshot,
            loaded.source_identity,
            loaded.source_header_digest,
        ) {
            (
                Snapshot::Peft {
                    configuration,
                    header,
                },
                AdapterSourceIdentity::PeftConfig(actual),
                Some(actual_header),
            ) => *configuration == actual && *header == actual_header,
            (
                Snapshot::Gguf { header },
                AdapterSourceIdentity::GgufContainer(_),
                Some(actual_header),
            ) => *header == actual_header,
            (Snapshot::Json { container }, AdapterSourceIdentity::Json, Some(actual_container)) => {
                *container == actual_container
            }
            _ => false,
        };
        anyhow::ensure!(
            matches,
            "automatic adapter {alias:?} saved source format/configuration/header changed after graph discovery; restore its immutable source or reload the package before execution"
        );
        Ok(())
    }
}
