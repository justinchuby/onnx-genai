//! Header-only discovery uses canonical GGUF logical dimensions and exact
//! saved parameter prefixes. Packed storage is a format fact, not a target map.
use super::super::{
    header_source::HeaderSource,
    source_inventory::{SourceFactor, SourceFactors},
};
use super::*;
use onnx_genai_metadata::{AdapterFactorStoragePair, AdapterWeightFormat};
use onnx_runtime_loader::{GgufIndex, GgufTensorMetadata};
use std::sync::Arc;

pub(crate) struct GgufSourceInventory {
    pub(crate) factors: SourceFactors,
    pub(crate) header_digest: [u8; 32],
}
fn encoding(value: &GgufTensorMetadata) -> anyhow::Result<AdapterFactorStorage> {
    use onnx_runtime_ir::DataType;
    let result = match (value.storage.dtype, value.packed_format) {
        (DataType::Float32, None) => AdapterFactorStorage::Float32,
        (DataType::Float16, None) => AdapterFactorStorage::Float16,
        (DataType::BFloat16, None) => AdapterFactorStorage::Bfloat16,
        (DataType::Uint8, Some("gguf:q4_0")) => AdapterFactorStorage::GgufQ4_0,
        (DataType::Uint8, Some("gguf:q4_1")) => AdapterFactorStorage::GgufQ4_1,
        (DataType::Uint8, Some("gguf:q5_0")) => AdapterFactorStorage::GgufQ5_0,
        (DataType::Uint8, Some("gguf:q5_1")) => AdapterFactorStorage::GgufQ5_1,
        (DataType::Uint8, Some("gguf:q8_0")) => AdapterFactorStorage::GgufQ8_0,
        (DataType::Uint8, Some("gguf:q2_k")) => AdapterFactorStorage::GgufQ2K,
        (DataType::Uint8, Some("gguf:q3_k")) => AdapterFactorStorage::GgufQ3K,
        (DataType::Uint8, Some("gguf:q4_k")) => AdapterFactorStorage::GgufQ4K,
        (DataType::Uint8, Some("gguf:q5_k")) => AdapterFactorStorage::GgufQ5K,
        (DataType::Uint8, Some("gguf:q6_k")) => AdapterFactorStorage::GgufQ6K,
        (dtype, packing) => anyhow::bail!(
            "GGUF LoRA saved storage {dtype:?}/{packing:?} has no implemented ordinary factor decoder; re-export supported scalar or GGML packed factors"
        ),
    };
    Ok(result)
}
fn shape(value: &GgufTensorMetadata) -> &[usize] {
    value
        .decoded_shape
        .as_deref()
        .unwrap_or(&value.storage.shape)
}
fn discover(
    index: &GgufIndex<'_>,
    artifact: &AdapterArtifact,
    weight: &AdapterWeightArtifact,
    authority: &dyn MemoryGovernor,
) -> anyhow::Result<SourceFactors> {
    let alpha = validate_metadata(&index.adapter_metadata, artifact, weight)?;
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
    let bytes = index
        .tensors
        .iter()
        .try_fold(0usize, |total, (name, _)| {
            name.len()
                .checked_mul(2)
                .and_then(|n| {
                    n.checked_add(
                        4 * std::mem::size_of::<usize>() + std::mem::size_of::<SourceFactor>(),
                    )
                })
                .and_then(|n| total.checked_add(n))
        })
        .context("GGUF discovered source descriptor byte budget overflow")?;
    let lease = authority.reserve(onnx_runtime_memory_api::Tier::Host, u64::try_from(bytes)?, Holder::CpuDerivedWeights.role(), Holder::CpuDerivedWeights.id()).context("admit GGUF source descriptors before deriving factor pairs; release Host owners or increase the Host budget")?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(index.tensors.len() / 2)
        .context("allocate admitted GGUF discovered pairs")?;
    let mut paired = 0usize;
    for (name, a) in &index.tensors {
        let Some(prefix) = name.strip_suffix(".lora_a") else {
            continue;
        };
        ensure!(
            !prefix.is_empty(),
            "GGUF factor {name:?} has an empty saved parameter prefix; export exact named linear factors"
        );
        let b_name = format!("{prefix}.lora_b");
        let b = index.tensors.get(&b_name).with_context(|| format!("GGUF factor {name:?} has no paired {b_name:?}; export complete ordinary linear factors"))?;
        let a_shape = shape(a);
        let b_shape = shape(b);
        ensure!(
            a_shape.len() == 2
                && b_shape.len() == 2
                && a_shape.iter().chain(b_shape).all(|n| *n > 0)
                && a_shape[0] == b_shape[1],
            "GGUF source {prefix:?} shapes {a_shape:?}/{b_shape:?} do not prove ordinary [rank,input]/[output,rank]; fused, embedding or composite factors require an explicit implemented contract"
        );
        entries.push(SourceFactor {
            prefix: Arc::from(prefix),
            source_parameter: Arc::from(prefix),
            input_features: a_shape[1],
            output_features: b_shape[0],
            rank: a_shape[0],
            alpha: alpha.unwrap_or(artifact.alpha),
            factor_storage: Some(AdapterFactorStoragePair {
                a: encoding(a)?,
                b: encoding(b)?,
            }),
        });
        paired = paired
            .checked_add(2)
            .context("GGUF discovered pair count overflow")?;
    }
    ensure!(
        !entries.is_empty() && paired == index.tensors.len(),
        "GGUF LoRA discovery requires only complete exact .lora_a/.lora_b ordinary linear pairs; unknown, embedding and composite tensors cannot be silently ignored"
    );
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
    let mut source =
        HeaderSource::new(file, authority).context("create funded GGUF header source")?;
    onnx_runtime_loader::scan_gguf_header(&mut source)
        .context("read only admitted GGUF header; no payload target is authorized yet")?;
    let header_digest = super::super::content_digest(source.bytes());
    let bytes = source
        .bytes()
        .len()
        .checked_mul(16)
        .context("GGUF header index budget overflow")?;
    let _parse_lease = authority
        .reserve(
            onnx_runtime_memory_api::Tier::Host,
            u64::try_from(bytes)?,
            Holder::CpuDerivedWeights.role(),
            Holder::CpuDerivedWeights.id(),
        )
        .context("admit GGUF metadata index before parsing header descriptors")?;
    let index = onnx_runtime_loader::gguf_index(source.bytes(), source.file_len())
        .context("validate GGUF header and actual opened payload ranges")?;
    let factors = discover(&index, artifact, weight, authority)?;
    Ok(GgufSourceInventory {
        factors,
        header_digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};
    fn string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }
    fn fixture(packed: bool, extra: bool) -> Vec<u8> {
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
        let base = bytes.len().next_multiple_of(32);
        bytes.resize(base + if packed { 76 } else { 44 }, 0);
        bytes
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
            let bytes = fixture(packed, false);
            std::fs::write(root.path().join("adapter.gguf"), &bytes).unwrap();
            let books = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
            let found =
                inspect_source(root.path(), &artifact.weights[0], &artifact, &books).unwrap();
            assert_eq!(
                found.header_digest,
                super::super::super::header_source::digest(&bytes).unwrap()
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
        std::fs::write(&path, fixture(true, false)).unwrap();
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
        std::fs::write(&path, fixture(false, true)).unwrap();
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
