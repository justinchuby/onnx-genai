//! Fund ordinary saved source descriptors without authorizing a model target.
use super::super::source_inventory::{SourceFactor, SourceFactors};
use super::{Holder, MemoryGovernor, inspect_header};
use anyhow::{Context, ensure};
use nxrt_metadata::{
    AdapterArtifact, AdapterScaleEncoding, AdapterWeightArtifact, AdapterWeightFormat,
};
use nxrt_model_io::gguf_lora::Header;
use std::{path::Path, sync::Arc};

pub(crate) struct GgufSourceInventory {
    pub(crate) factors: SourceFactors,
    pub(crate) header_digest: [u8; 32],
}
fn discover(
    header: &Header<'_>,
    artifact: &AdapterArtifact,
    weight: &AdapterWeightArtifact,
    authority: &dyn MemoryGovernor,
) -> anyhow::Result<SourceFactors> {
    let alpha = header.alpha(&weight.scale_encoding)?;
    if let Some(alpha) = alpha
        && weight.scale_encoding == AdapterScaleEncoding::AlphaOverRank
    {
        ensure!(
            alpha == artifact.alpha,
            "GGUF saved alpha={alpha} disagrees with declared adapter {}@{} alpha={}; correct the authoritative source contract",
            artifact.identity,
            artifact.version,
            artifact.alpha
        );
    }
    let (capacity, bytes) = header
        .inventory_budget(4 * std::mem::size_of::<usize>() + std::mem::size_of::<SourceFactor>())?;
    let lease = authority.reserve(nxrt_memory_api::Tier::Host, u64::try_from(bytes)?, Holder::CpuDerivedWeights.role(), Holder::CpuDerivedWeights.id()).context("admit GGUF source descriptors before deriving factor pairs; release Host owners or increase the Host budget")?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(capacity)
        .context("allocate admitted GGUF discovered pairs")?;
    header.for_each_pair(|pair| {
        entries.push(SourceFactor {
            prefix: Arc::from(pair.prefix),
            source_parameter: Arc::from(pair.prefix),
            input_features: pair.input_features,
            output_features: pair.output_features,
            rank: pair.rank,
            alpha: alpha.unwrap_or(artifact.alpha),
            factor_storage: Some(pair.storage),
        });
    })?;
    Ok(SourceFactors {
        entries,
        _lease: lease,
    })
}

pub(crate) fn inspect_source(
    root: &Path,
    weight: &AdapterWeightArtifact,
    artifact: &AdapterArtifact,
    authority: &dyn MemoryGovernor,
) -> anyhow::Result<GgufSourceInventory> {
    ensure!(
        weight.format == AdapterWeightFormat::Gguf,
        "GGUF discovery requires a declared gguf source; preserve the actual container format"
    );
    let root = root
        .canonicalize()
        .context("resolve GGUF discovery package root")?;
    let path = root
        .join(&weight.location)
        .canonicalize()
        .with_context(|| format!("resolve GGUF discovery source {:?}", weight.location))?;
    ensure!(
        path.starts_with(&root),
        "GGUF discovery source {} resolves outside package {}; use a package-owned adapter",
        path.display(),
        root.display()
    );
    let file = std::fs::File::open(&path)
        .with_context(|| format!("open GGUF discovery source {}", path.display()))?;
    inspect_header(file, authority, |header| {
        Ok(GgufSourceInventory {
            factors: discover(&header, artifact, weight, authority)?,
            header_digest: super::super::content_digest(header.prefix()),
        })
    })
    .with_context(|| {
        format!(
            "inspect GGUF discovery source {} for {}@{}",
            path.display(),
            artifact.identity,
            artifact.version
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    use nxrt_metadata::AdapterFactorStorage;
    use nxrt_model_io::{ScalarFactorStorage, gguf_lora::Source};
    fn string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }
    fn fixture(packed: bool, extra: bool) -> (Vec<u8>, usize) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&(if extra { 5u64 } else { 4 }).to_le_bytes());
        for (name, value) in [("general.type", "adapter"), ("adapter.type", "lora")] {
            string(&mut bytes, name);
            bytes.extend_from_slice(&8u32.to_le_bytes());
            string(&mut bytes, value);
        }
        string(&mut bytes, "adapter.lora.alpha");
        bytes.extend_from_slice(&6u32.to_le_bytes());
        bytes.extend_from_slice(&(-2f32).to_le_bytes());
        string(&mut bytes, "general.quantization_version");
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&2u32.to_le_bytes());
        if extra {
            string(&mut bytes, "adapter.dora");
            bytes.extend_from_slice(&7u32.to_le_bytes());
            bytes.push(1);
        }
        for (name, dims, kind, offset) in [
            (
                "literal.parameter.lora_a",
                [if packed { 32u64 } else { 3 }, 2],
                if packed { 2u32 } else { 0 },
                0u64,
            ),
            (
                "literal.parameter.lora_b",
                [2u64, 3],
                1u32,
                if packed { 64u64 } else { 32 },
            ),
        ] {
            string(&mut bytes, name);
            bytes.extend_from_slice(&2u32.to_le_bytes());
            for dim in dims {
                bytes.extend_from_slice(&dim.to_le_bytes());
            }
            bytes.extend_from_slice(&kind.to_le_bytes());
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        let header_len = bytes.len();
        let base = header_len.next_multiple_of(32);
        bytes.resize(base + if packed { 76 } else { 44 }, 0);
        (bytes, header_len)
    }
    fn artifact() -> AdapterArtifact {
        AdapterArtifact {
            index: 0,
            identity: "saved-gguf".into(),
            version: "1".into(),
            rank: 2,
            alpha: -2.0,
            dtype: "float32".into(),
            weights: vec![AdapterWeightArtifact {
                location: "adapter.gguf".into(),
                loader_capability: "onnx-genai.adapters.gguf@1".into(),
                config_location: None,
                scale_encoding: AdapterScaleEncoding::AlphaOverRank,
                format: AdapterWeightFormat::Gguf,
            }],
            bindings: vec![],
            provenance: None,
        }
    }
    #[test]
    fn gguf_discovery_uses_real_scalar_packed_headers_and_exact_source_prefixes() {
        let root = tempfile::tempdir().unwrap();
        let artifact = artifact();
        for packed in [false, true] {
            let (bytes, header_len) = fixture(packed, false);
            std::fs::write(root.path().join("adapter.gguf"), &bytes).unwrap();
            let books = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
            let found =
                inspect_source(root.path(), &artifact.weights[0], &artifact, &books).unwrap();
            let materialized = Source::from_bytes(
                &bytes,
                &AdapterScaleEncoding::AlphaOverRank,
                ScalarFactorStorage::F32,
            )
            .unwrap();
            assert_eq!(materialized.header_prefix(), &bytes[..header_len]);
            assert_eq!(
                found.header_digest,
                super::super::super::content_digest(materialized.header_prefix())
            );
            let factor = &found.factors.entries[0];
            assert_eq!(factor.prefix.as_ref(), "literal.parameter");
            assert_eq!(factor.source_parameter.as_ref(), "literal.parameter");
            assert_eq!(
                (
                    factor.rank,
                    factor.input_features,
                    factor.output_features,
                    factor.alpha
                ),
                (2, if packed { 32 } else { 3 }, 3, -2.0)
            );
            let pair = factor.factor_storage.unwrap();
            assert_eq!(
                pair.a,
                if packed {
                    AdapterFactorStorage::GgufQ4_0
                } else {
                    AdapterFactorStorage::Float32
                }
            );
            assert_eq!(pair.b, AdapterFactorStorage::Float16);
            assert!(artifact.bindings.is_empty());
            drop(found);
            assert_eq!(books.used(Tier::Host), 0);
        }
    }
    #[test]
    fn gguf_discovery_ignores_sparse_payload_size_but_refuses_semantics_and_quota() {
        let root = tempfile::tempdir().unwrap();
        let artifact = artifact();
        let path = root.path().join("adapter.gguf");
        std::fs::write(&path, fixture(true, false).0).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(1 << 27)
            .unwrap();
        let books = LedgerGovernor::new(LeaseLedger::new(0, 64 << 10, 0));
        let found = inspect_source(root.path(), &artifact.weights[0], &artifact, &books).unwrap();
        assert_eq!(found.factors.entries.len(), 1);
        drop(found);
        assert_eq!(books.used(Tier::Host), 0);
        let books = LedgerGovernor::new(LeaseLedger::new(0, 32, 0));
        assert!(inspect_source(root.path(), &artifact.weights[0], &artifact, &books).is_err());
        assert_eq!(books.used(Tier::Host), 0);
        std::fs::write(&path, fixture(false, true).0).unwrap();
        let books = LedgerGovernor::new(LeaseLedger::new(0, 64 << 10, 0));
        let error = match inspect_source(root.path(), &artifact.weights[0], &artifact, &books) {
            Err(e) => format!("{e:#}"),
            Ok(_) => panic!("unknown GGUF semantics accepted"),
        };
        assert!(
            error.contains("adapter.dora") && error.contains("unsupported"),
            "{error}"
        );
        assert_eq!(books.used(Tier::Host), 0);
    }
}
