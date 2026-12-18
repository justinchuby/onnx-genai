use anyhow::Context;
use nxrt_ir::DataType;
use nxrt_metadata::{AdapterArtifact, AdapterFactorStorage};

/// Admitted saved factor storage; all portable arithmetic remains F32.
#[derive(Clone, Copy)]
pub enum ScalarFactorStorage {
    F32,
    F16,
    Bf16,
}
impl ScalarFactorStorage {
    pub fn declared(artifact: &AdapterArtifact) -> anyhow::Result<Self> {
        Self::parse(&artifact.dtype).with_context(||format!("adapter {}@{} storage dtype {:?} is unsupported; declare F32, F16 or BF16 ordinary linear factors",artifact.identity,artifact.version,artifact.dtype))
    }
    pub fn parse(dtype: &str) -> Option<Self> {
        match dtype {
            "float32" | "fp32" => Some(Self::F32),
            "float16" | "fp16" => Some(Self::F16),
            "bfloat16" | "bf16" => Some(Self::Bf16),
            _ => None,
        }
    }

    pub fn dtype(self) -> DataType {
        match self {
            Self::F32 => DataType::Float32,
            Self::F16 => DataType::Float16,
            Self::Bf16 => DataType::BFloat16,
        }
    }
    pub(crate) const fn manifest_storage(self) -> AdapterFactorStorage {
        match self {
            Self::F32 => AdapterFactorStorage::Float32,
            Self::F16 => AdapterFactorStorage::Float16,
            Self::Bf16 => AdapterFactorStorage::Bfloat16,
        }
    }
    #[inline]
    pub fn width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }
    /// Widen one little-endian scalar without changing its numeric policy.
    #[inline]
    pub fn decode(self, bytes: &[u8]) -> anyhow::Result<f32> {
        Ok(match self {
            Self::F32 => f32::from_le_bytes(
                bytes
                    .try_into()
                    .context("decode F32 factor scalar; supply exactly 4 bytes")?,
            ),
            Self::F16 => half::f16::from_le_bytes(
                bytes
                    .try_into()
                    .context("decode F16 factor scalar; supply exactly 2 bytes")?,
            )
            .to_f32(),
            Self::Bf16 => half::bf16::from_le_bytes(
                bytes
                    .try_into()
                    .context("decode BF16 factor scalar; supply exactly 2 bytes")?,
            )
            .to_f32(),
        })
    }
}
