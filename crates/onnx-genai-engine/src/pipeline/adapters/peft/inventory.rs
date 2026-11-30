//! Inspect saved factor identities and geometry without reading their payload.
//! These descriptors are source facts, not an executable ONNX target catalogue.
use super::*;
use onnx_runtime_loader::KeyedTensorMetadata;
use std::{collections::BTreeMap, sync::Arc};

use super::super::source_inventory::{SourceFactor, SourceFactors};

pub(crate) fn discover(
    config: &serde_json::Map<String, Value>,
    artifact: &AdapterArtifact,
    index: &BTreeMap<String, KeyedTensorMetadata>,
    authority: &dyn MemoryGovernor,
) -> anyhow::Result<SourceFactors> {
    let Options {
        rank,
        alpha,
        modules,
        rank_patterns,
        alpha_patterns,
    } = options(config, authority)?;
    ensure!(
        rank == artifact.rank && alpha == artifact.alpha,
        "PEFT default r={rank}/lora_alpha={alpha} disagrees with adapter {}@{} r={}/alpha={}; correct the authoritative source declaration before discovery",
        artifact.identity,
        artifact.version,
        artifact.rank,
        artifact.alpha
    );
    let storage = FactorStorage::declared(artifact)?;
    // Every source name appears in the already admitted header index. Charge
    // the new descriptor Vec and two derived Arc<str> owners before creating
    // either, including the Arc refcount headers and appended weight suffix.
    let bytes = index
        .iter()
        .try_fold(0usize, |total, (name, _)| {
            let strings = name
                .len()
                .checked_mul(2)
                .and_then(|n| n.checked_add(7 + 4 * std::mem::size_of::<usize>()));
            strings
                .and_then(|n| n.checked_add(std::mem::size_of::<SourceFactor>()))
                .and_then(|n| total.checked_add(n))
        })
        .context("PEFT discovered descriptor byte budget overflow")?;
    let lease = authority.reserve(onnx_runtime_memory_api::Tier::Host, u64::try_from(bytes)?, super::super::Holder::CpuDerivedWeights.role(), super::super::Holder::CpuDerivedWeights.id())
        .context("admit PEFT source descriptors before discovering saved factor pairs; release Host owners or increase the Host budget")?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(index.len() / 2)
        .context("allocate admitted PEFT factor descriptors")?;
    let mut paired = 0usize;
    for (name, a) in index {
        let Some(prefix) = name.strip_suffix(".lora_A.weight") else {
            continue;
        };
        let module = prefix.strip_prefix("base_model.model.").unwrap_or(prefix);
        ensure!(
            !module.is_empty(),
            "PEFT tensor {name:?} has an empty source module; export named ordinary linear factors"
        );
        ensure!(
            modules.iter().any(|m| {
                let m = m.as_str().expect("validated module string");
                module == m || module.strip_suffix(m).is_some_and(|p| p.ends_with('.'))
            }),
            "PEFT saved module {module:?} is outside target_modules; correct adapter_config.json rather than guessing an ONNX target"
        );
        let rank = rank_patterns
            .resolve(module, "rank_pattern", rank)
            .with_context(|| format!("resolve discovered PEFT module {module:?}"))?;
        let alpha = alpha_patterns
            .resolve(module, "alpha_pattern", alpha)
            .with_context(|| format!("resolve discovered PEFT module {module:?}"))?;
        let b_name = format!("{prefix}.lora_B.weight");
        let b = index.get(&b_name).with_context(|| format!("PEFT tensor {name:?} has no paired {b_name:?}; export complete ordinary linear A/B factors"))?;
        ensure!(
            a.dtype == storage.dtype() && b.dtype == storage.dtype(),
            "PEFT module {module:?} factor dtypes {:?}/{:?} differ from declared {:?}; correct the source storage contract",
            a.dtype,
            b.dtype,
            storage.dtype()
        );
        ensure!(
            a.shape.len() == 2
                && b.shape.len() == 2
                && a.shape[0] == rank
                && b.shape[1] == rank
                && a.shape[1] > 0
                && b.shape[0] > 0,
            "PEFT module {module:?} A/B shapes {:?}/{:?} do not prove positive ordinary linear [rank,input]/[output,rank] with configured rank {rank}; embedding/Conv/fused factor interpretations need an explicit implementation",
            a.shape,
            b.shape
        );
        entries.push(SourceFactor {
            prefix: Arc::from(prefix),
            source_parameter: Arc::from(format!("{module}.weight")),
            input_features: a.shape[1],
            output_features: b.shape[0],
            rank,
            alpha,
            factor_storage: None,
        });
        paired = paired.checked_add(2).context("PEFT pair count overflow")?;
    }
    ensure!(
        !entries.is_empty() && paired == index.len(),
        "PEFT safetensors must contain only complete ordinary linear .lora_A.weight/.lora_B.weight pairs; embedding, named-adapter, modules_to_save or unknown source tensors require an explicit format contract"
    );
    // One artifact supplies one unambiguous pair per original parameter.
    // Rust's unstable sort uses no auxiliary heap; the existing admitted Vec
    // owns every descriptor. Restore raw A-header order for valid sources.
    entries.sort_unstable_by(|left, right| left.source_parameter.cmp(&right.source_parameter));
    for pair in entries.windows(2) {
        ensure!(
            pair[0].source_parameter != pair[1].source_parameter,
            "PEFT adapter {}@{} has ambiguous saved prefixes {:?} and {:?}: both identify original parameter {:?} after the PEFT checkpoint wrapper is removed; remove the duplicate pair or export one canonical saved pair per parameter rather than implicitly applying both",
            artifact.identity,
            artifact.version,
            pair[0].prefix,
            pair[1].prefix,
            pair[0].source_parameter,
        );
    }
    entries.sort_unstable_by(|left, right| {
        left.prefix
            .bytes()
            .chain(b".lora_A.weight".iter().copied())
            .cmp(
                right
                    .prefix
                    .bytes()
                    .chain(b".lora_A.weight".iter().copied()),
            )
    });
    Ok(SourceFactors {
        entries,
        _lease: lease,
    })
}

/// An inspected source snapshot, not a future payload read capability. The
/// materializer must compare these identities on its own opened source and
/// validate the real factors again before publishing any execution frame.
pub(crate) struct PeftSourceInventory {
    pub factors: SourceFactors,
    pub configuration_digest: [u8; 32],
    pub header_digest: [u8; 32],
}
pub(crate) fn inspect_source(
    root: &Path,
    weight: &AdapterWeightArtifact,
    artifact: &AdapterArtifact,
    authority: &dyn MemoryGovernor,
) -> anyhow::Result<PeftSourceInventory> {
    ensure!(
        matches!(
            weight.format,
            onnx_genai_metadata::AdapterWeightFormat::HfPeft
        ),
        "PEFT source discovery requires an hf_peft source; declare the actual saved format instead of applying PEFT naming rules to another container"
    );
    ensure!(
        matches!(
            weight.scale_encoding,
            onnx_genai_metadata::AdapterScaleEncoding::AlphaOverRank
        ),
        "HF PEFT discovery requires alpha_over_rank source scaling; declare the saved PEFT format rather than treating it as baked factors"
    );
    let configuration = configuration(root, weight, authority)?;
    let config: Value = serde_json::from_slice(configuration.bytes()).context(
        "parse PEFT discovery adapter_config.json; supply valid saved PEFT configuration",
    )?;
    let config = config
        .as_object()
        .context("PEFT discovery adapter_config.json must contain an object")?;
    let root = root
        .canonicalize()
        .context("resolve PEFT discovery package root")?;
    let path = root
        .join(&weight.location)
        .canonicalize()
        .with_context(|| format!("resolve PEFT discovery factor file {:?}", weight.location))?;
    ensure!(
        path.starts_with(&root),
        "PEFT discovery factor path {} resolves outside package root {}; use a package-owned factor file",
        path.display(),
        root.display()
    );
    let mut file = std::fs::File::open(&path)
        .with_context(|| format!("open PEFT discovery factor file {}", path.display()))?;
    let metadata = file
        .metadata()
        .context("inspect opened PEFT discovery factor file")?;
    ensure!(
        metadata.is_file(),
        "PEFT discovery factor path {} must be a regular file",
        path.display()
    );
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)
        .context("read PEFT SafeTensors header length; supply a complete factor container")?;
    let header_len = u64::from_le_bytes(prefix);
    // This is the SafeTensors format header bound, not a model/factor-size
    // heuristic. Payload size is validated against this same opened file by
    // the canonical metadata index; no payload bytes are read here.
    ensure!(
        header_len <= 100_000_000,
        "PEFT SafeTensors header length {header_len} exceeds the 100 MB format limit; export a valid bounded header"
    );
    let input_len = header_len
        .checked_add(8)
        .context("PEFT header input length overflow")?;
    ensure!(
        input_len <= metadata.len(),
        "PEFT SafeTensors header length {header_len} exceeds opened file length {}; restore a complete factor container",
        metadata.len()
    );
    let staging_bytes = input_len
        .checked_mul(16)
        .context("PEFT header parsing reservation overflow")?;
    let _header_lease = authority.reserve(onnx_runtime_memory_api::Tier::Host, staging_bytes, super::super::Holder::CpuDerivedWeights.role(), super::super::Holder::CpuDerivedWeights.id())
        .with_context(|| format!("admit PEFT header/index parsing before reading {} header bytes from {}; release Host owners or increase Host capacity", input_len, path.display()))?;
    let length = usize::try_from(input_len).context("PEFT header exceeds host address space")?;
    let mut header = Vec::new();
    header
        .try_reserve_exact(length)
        .context("allocate admitted PEFT discovery header")?;
    header.extend_from_slice(&prefix);
    header.resize(length, 0);
    file.read_exact(&mut header[8..]).context(
        "read complete admitted PEFT SafeTensors header; replace source files atomically",
    )?;
    let index = onnx_runtime_loader::safetensors_index(&header, metadata.len())
        .context("validate PEFT factor header/ranges without reading payload")?;
    let factors = discover(config, artifact, &index, authority)?;
    Ok(PeftSourceInventory {
        factors,
        configuration_digest: super::super::content_digest(configuration.bytes()),
        header_digest: super::super::content_digest(&header),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::DataType;
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};
    use serde_json::json;
    fn fixture() -> (
        serde_json::Map<String, Value>,
        AdapterArtifact,
        BTreeMap<String, KeyedTensorMetadata>,
    ) {
        let config = json!({"peft_type":"LORA","r":1,"lora_alpha":1.0,"target_modules":["投影","other"],"rank_pattern":{},"alpha_pattern":{}}).as_object().unwrap().clone();
        let artifact = serde_json::from_value(json!({"index":0,"identity":"actual-source","version":"1","rank":1,"alpha":1.0,"dtype":"float32"})).unwrap();
        let mut index = BTreeMap::new();
        for (suffix, shape) in [("A", vec![1, 3]), ("B", vec![5, 1])] {
            index.insert(
                format!("base_model.model.模块.投影.lora_{suffix}.weight"),
                KeyedTensorMetadata {
                    dtype: DataType::Float32,
                    bytes: shape.iter().product::<usize>() * 4,
                    shape,
                    offset: 0,
                },
            );
        }
        (config, artifact, index)
    }
    #[test]
    fn peft_discovery_uses_literal_saved_pairs_without_manual_target_bindings() {
        let (config, artifact, index) = fixture();
        assert!(artifact.bindings.is_empty());
        let governor = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
        let found = discover(&config, &artifact, &index, &governor).unwrap();
        assert_eq!(found.entries.len(), 1);
        let entry = &found.entries[0];
        assert_eq!(entry.prefix.as_ref(), "base_model.model.模块.投影");
        assert!(
            entry.factor_storage.is_none(),
            "PEFT scalar storage comes from the saved configuration, not an invented packed override"
        );
        assert_eq!(entry.source_parameter.as_ref(), "模块.投影.weight");
        assert_eq!(
            (
                entry.input_features,
                entry.output_features,
                entry.rank,
                entry.alpha
            ),
            (3, 5, 1, 1.0)
        );
        assert!(governor.used(onnx_runtime_memory_api::Tier::Host) > 0);
        drop(found);
        assert_eq!(governor.used(onnx_runtime_memory_api::Tier::Host), 0);
    }
    #[test]
    fn peft_source_inspection_reads_only_admitted_header_of_large_sparse_container() {
        use std::io::Write;
        let root = tempfile::tempdir().unwrap();
        let (config, artifact, _) = fixture();
        std::fs::write(
            root.path().join("adapter_config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        let output = 1usize << 20;
        let mut header = serde_json::to_vec(&json!({
            "base_model.model.模块.投影.lora_A.weight":{"dtype":"F32","shape":[1,3],"data_offsets":[0,12]},
            "base_model.model.模块.投影.lora_B.weight":{"dtype":"F32","shape":[output,1],"data_offsets":[12,12+output*4]}
        })).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut file = std::fs::File::create(root.path().join("adapter.safetensors")).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        file.set_len((8 + header.len() + 12 + output * 4) as u64)
            .unwrap();
        drop(file);
        let weight = AdapterWeightArtifact {
            location: "adapter.safetensors".into(),
            loader_capability: "onnx-genai.adapters.hf-peft@1".into(),
            config_location: Some("adapter_config.json".into()),
            scale_encoding: onnx_genai_metadata::AdapterScaleEncoding::AlphaOverRank,
            format: onnx_genai_metadata::AdapterWeightFormat::HfPeft,
        };
        // The payload alone exceeds this actual Host budget. Successful source
        // inspection therefore cannot be the old full-container staging path.
        let governor = LedgerGovernor::new(LeaseLedger::new(0, 64 * 1024, 0));
        let facts = inspect_source(root.path(), &weight, &artifact, &governor).unwrap();
        assert_eq!(facts.factors.entries[0].output_features, output);
        assert_eq!(
            facts.configuration_digest,
            super::super::super::content_digest(
                &std::fs::read(root.path().join("adapter_config.json")).unwrap()
            )
        );
        assert_eq!(
            facts.header_digest,
            super::super::super::content_digest(
                &[&(header.len() as u64).to_le_bytes()[..], header.as_slice()].concat()
            )
        );
        assert!(governor.used(onnx_runtime_memory_api::Tier::Host) < 64 * 1024);
        drop(facts);
        assert_eq!(governor.used(onnx_runtime_memory_api::Tier::Host), 0);
    }

    #[test]
    fn peft_discovery_refuses_quota_and_unpaired_or_non_linear_source_metadata() {
        let (config, artifact, mut index) = fixture();
        let tiny = LedgerGovernor::new(LeaseLedger::new(0, 0, 0));
        let error = discover(&config, &artifact, &index, &tiny).err().unwrap();
        assert!(
            error.to_string().contains("admit PEFT source descriptors"),
            "{error:#}"
        );
        assert_eq!(tiny.used(onnx_runtime_memory_api::Tier::Host), 0);
        let governor = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
        let b = index
            .get_mut("base_model.model.模块.投影.lora_B.weight")
            .unwrap();
        b.shape = vec![5, 2];
        let error = discover(&config, &artifact, &index, &governor)
            .err()
            .unwrap();
        assert!(error.to_string().contains("configured rank 1"), "{error:#}");
        assert_eq!(governor.used(onnx_runtime_memory_api::Tier::Host), 0);
        index.remove("base_model.model.模块.投影.lora_B.weight");
        let error = discover(&config, &artifact, &index, &governor)
            .err()
            .unwrap();
        assert!(error.to_string().contains("has no paired"), "{error:#}");
        assert_eq!(governor.used(onnx_runtime_memory_api::Tier::Host), 0);
    }
    #[test]
    fn peft_discovery_rejects_canonical_wrapper_collisions_and_refunds_before_retry() {
        let (config, artifact, mut index) = fixture();
        for suffix in ["A", "B"] {
            let old = index
                .get(&format!("base_model.model.模块.投影.lora_{suffix}.weight"))
                .unwrap();
            let metadata = KeyedTensorMetadata {
                dtype: old.dtype,
                bytes: old.bytes,
                shape: old.shape.clone(),
                offset: old.offset,
            };
            index.insert(format!("模块.投影.lora_{suffix}.weight"), metadata);
        }
        let governor = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
        let error = discover(&config, &artifact, &index, &governor)
            .err()
            .unwrap();
        let message = format!("{error:#}");
        for required in [
            "ambiguous saved prefixes",
            "base_model.model.模块.投影",
            "模块.投影.weight",
            "actual-source@1",
            "one canonical saved pair",
        ] {
            assert!(message.contains(required), "{message}");
        }
        assert_eq!(governor.used(onnx_runtime_memory_api::Tier::Host), 0);
        index.remove("模块.投影.lora_A.weight");
        index.remove("模块.投影.lora_B.weight");
        let restored = discover(&config, &artifact, &index, &governor).unwrap();
        assert_eq!(restored.entries.len(), 1);
        assert_eq!(
            restored.entries[0].source_parameter.as_ref(),
            "模块.投影.weight"
        );
        drop(restored);
        assert_eq!(governor.used(onnx_runtime_memory_api::Tier::Host), 0);
    }

    #[test]
    fn peft_discovery_preserves_raw_header_order_for_distinct_canonical_parameters() {
        let (mut config, artifact, mut index) = fixture();
        config.insert(
            "target_modules".into(),
            json!(["投影", "other", "other.child"]),
        );
        for module in ["other", "other.child"] {
            for (suffix, shape) in [("A", vec![1, 3]), ("B", vec![5, 1])] {
                index.insert(
                    format!("{module}.lora_{suffix}.weight"),
                    KeyedTensorMetadata {
                        dtype: DataType::Float32,
                        bytes: shape.iter().product::<usize>() * 4,
                        shape,
                        offset: 0,
                    },
                );
            }
        }
        let expected = index
            .keys()
            .filter_map(|name| name.strip_suffix(".lora_A.weight"))
            .collect::<Vec<_>>();
        let governor = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
        let found = discover(&config, &artifact, &index, &governor).unwrap();
        assert_eq!(
            found
                .entries
                .iter()
                .map(|factor| factor.prefix.as_ref())
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(found.entries.len(), 3);
        drop(found);
        assert_eq!(governor.used(onnx_runtime_memory_api::Tier::Host), 0);
    }
}
