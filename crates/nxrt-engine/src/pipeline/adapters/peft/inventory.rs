//! Inspect saved factor identities and geometry without reading their payload.
//! These descriptors are source facts, not an executable ONNX target catalogue.
use super::*;
use std::sync::Arc;

use super::super::source_inventory::{SourceFactor, SourceFactors};

fn discover(
    config: &peft_lora::Config,
    artifact: &AdapterArtifact,
    header: &peft_lora::Header<'_>,
    authority: &dyn MemoryGovernor,
) -> anyhow::Result<SourceFactors> {
    let options = config.options(|bytes| reserve(authority, bytes))?;
    let (rank, alpha) = options.defaults();
    ensure!(
        rank == artifact.rank && alpha == artifact.alpha,
        "PEFT default r={rank}/lora_alpha={alpha} disagrees with adapter {}@{} r={}/alpha={}; correct the authoritative source declaration before discovery",
        artifact.identity,
        artifact.version,
        artifact.rank,
        artifact.alpha
    );
    let storage = ScalarFactorStorage::declared(artifact)?;
    let (capacity, bytes) = header
        .inventory_budget(4 * std::mem::size_of::<usize>() + std::mem::size_of::<SourceFactor>())?;
    let lease = reserve(authority, u64::try_from(bytes)?)
        .context("admit PEFT source descriptors before discovering saved factor pairs; release Host owners or increase the Host budget")?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(capacity)
        .context("allocate admitted PEFT factor descriptors")?;
    header.for_each_pair(&options, storage, |pair| {
        entries.push(SourceFactor {
            prefix: Arc::from(pair.prefix),
            source_parameter: Arc::from(pair.source_parameter()),
            input_features: pair.input_features,
            output_features: pair.output_features,
            rank: pair.rank,
            alpha: pair.alpha,
            factor_storage: None,
        });
    })?;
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
    entries
        .sort_unstable_by(|left, right| peft_lora::saved_prefix_order(&left.prefix, &right.prefix));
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
        matches!(weight.format, nxrt_metadata::AdapterWeightFormat::HfPeft),
        "PEFT source discovery requires an hf_peft source; declare the actual saved format instead of applying PEFT naming rules to another container"
    );
    peft_lora::validate_scaling(&weight.scale_encoding)?;
    let configuration = configuration(root, weight, authority)?;
    let config = configuration.parse(weight, artifact)?;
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
    let file = std::fs::File::open(&path)
        .with_context(|| format!("open PEFT discovery factor file {}", path.display()))?;
    peft_lora::inspect_header(
        file,
        |bytes| reserve(authority, bytes),
        |header| {
            Ok(PeftSourceInventory {
                factors: discover(&config, artifact, &header, authority)?,
                configuration_digest: configuration.digest(),
                header_digest: super::super::content_digest(header.prefix()),
            })
        },
    )
    .with_context(|| {
        format!(
            "inspect PEFT discovery factor file {} for {}@{}",
            path.display(),
            artifact.identity,
            artifact.version
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    use serde_json::{Value, json};
    use std::{collections::BTreeMap, fs::File, io::Write};

    type Shapes = BTreeMap<String, [usize; 2]>;

    fn fixture() -> (serde_json::Map<String, Value>, AdapterArtifact, Shapes) {
        let config = json!({"peft_type":"LORA","r":1,"lora_alpha":1.0,"target_modules":["投影","other"],"rank_pattern":{},"alpha_pattern":{}}).as_object().unwrap().clone();
        let artifact = serde_json::from_value(json!({"index":0,"identity":"actual-source","version":"1","rank":1,"alpha":1.0,"dtype":"float32"})).unwrap();
        let shapes = BTreeMap::from([
            ("base_model.model.模块.投影.lora_A.weight".into(), [1, 3]),
            ("base_model.model.模块.投影.lora_B.weight".into(), [5, 1]),
        ]);
        (config, artifact, shapes)
    }

    fn write_factors(mut file: &File, shapes: &Shapes) -> anyhow::Result<Vec<u8>> {
        let mut offset = 0;
        let tensors = shapes
            .iter()
            .map(|(name, shape)| {
                let end = offset + shape.iter().product::<usize>() * 4;
                let tensor = json!({"dtype":"F32","shape":shape,"data_offsets":[offset,end]});
                offset = end;
                (name.clone(), tensor)
            })
            .collect::<serde_json::Map<_, _>>();
        let mut header = serde_json::to_vec(&tensors)?;
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut prefix = (header.len() as u64).to_le_bytes().to_vec();
        prefix.extend(header);
        file.write_all(&prefix)?;
        file.set_len((prefix.len() + offset) as u64)?;
        Ok(prefix)
    }

    fn discover_fixture(
        config: &serde_json::Map<String, Value>,
        artifact: &AdapterArtifact,
        shapes: &Shapes,
        authority: &dyn MemoryGovernor,
    ) -> anyhow::Result<SourceFactors> {
        let file = tempfile::NamedTempFile::new()?;
        write_factors(file.as_file(), shapes)?;
        let config = peft_lora::Config::parse(&serde_json::to_vec(config)?)?;
        // The separate fixture grant lets these cases target descriptor admission.
        peft_lora::inspect_header(
            file.reopen()?,
            |_| Ok(()),
            |header| discover(&config, artifact, &header, authority),
        )
    }

    fn weight() -> AdapterWeightArtifact {
        AdapterWeightArtifact {
            location: "adapter.safetensors".into(),
            loader_capability: "onnx-genai.adapters.hf-peft@1".into(),
            config_location: Some("adapter_config.json".into()),
            scale_encoding: nxrt_metadata::AdapterScaleEncoding::AlphaOverRank,
            format: nxrt_metadata::AdapterWeightFormat::HfPeft,
        }
    }
    #[test]
    fn peft_discovery_uses_literal_saved_pairs_without_manual_target_bindings() {
        let (config, artifact, index) = fixture();
        assert!(artifact.bindings.is_empty());
        let governor = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
        let found = discover_fixture(&config, &artifact, &index, &governor).unwrap();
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
        assert!(governor.used(nxrt_memory_api::Tier::Host) > 0);
        drop(found);
        assert_eq!(governor.used(nxrt_memory_api::Tier::Host), 0);
    }

    #[test]
    fn peft_discovery_resolves_independent_rank_and_signed_alpha_on_the_original_module() {
        let (_, artifact, _) = fixture();
        let config = json!({
            "peft_type": "LORA", "r": 1, "lora_alpha": 1.0,
            "target_modules": ["module.projection"],
            "rank_pattern": {"^module\\.projection": 2},
            "alpha_pattern": {"projection": -4.0},
        });
        let shapes = BTreeMap::from([
            (
                "base_model.model.module.projection.lora_A.weight".into(),
                [2, 3],
            ),
            (
                "base_model.model.module.projection.lora_B.weight".into(),
                [5, 2],
            ),
        ]);
        let governor = LedgerGovernor::new(LeaseLedger::new(0, 4 << 20, 0));
        let found =
            discover_fixture(config.as_object().unwrap(), &artifact, &shapes, &governor).unwrap();
        let pair = &found.entries[0];
        assert_eq!(pair.source_parameter.as_ref(), "module.projection.weight");
        assert_eq!(
            (
                pair.rank,
                pair.alpha,
                pair.input_features,
                pair.output_features
            ),
            (2, -4.0, 3, 5)
        );
        drop(found);
        assert_eq!(governor.used(nxrt_memory_api::Tier::Host), 0);
    }
    #[test]
    fn peft_source_inspection_reads_only_admitted_header_of_large_sparse_container() {
        let root = tempfile::tempdir().unwrap();
        let (config, artifact, mut shapes) = fixture();
        std::fs::write(
            root.path().join("adapter_config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        let output = 1usize << 20;
        shapes.insert(
            "base_model.model.模块.投影.lora_B.weight".into(),
            [output, 1],
        );
        let file = File::create(root.path().join("adapter.safetensors")).unwrap();
        let header = write_factors(&file, &shapes).unwrap();
        drop(file);
        // The payload alone exceeds this actual Host budget. Successful source
        // inspection therefore cannot be the old full-container staging path.
        let governor = LedgerGovernor::new(LeaseLedger::new(0, 64 * 1024, 0));
        let facts = inspect_source(root.path(), &weight(), &artifact, &governor).unwrap();
        assert_eq!(facts.factors.entries[0].output_features, output);
        assert_eq!(
            facts.configuration_digest,
            super::super::super::content_digest(
                &std::fs::read(root.path().join("adapter_config.json")).unwrap()
            )
        );
        assert_eq!(
            facts.header_digest,
            super::super::super::content_digest(&header)
        );
        assert!(governor.used(nxrt_memory_api::Tier::Host) < 64 * 1024);
        drop(facts);
        assert_eq!(governor.used(nxrt_memory_api::Tier::Host), 0);
    }

    #[test]
    fn peft_discovery_refuses_outside_factor_source_then_accepts_package_owned_file() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let (config, artifact, shapes) = fixture();
        let mut weight = weight();
        let original = root.path().join(&weight.location);
        let foreign = outside.path().join(&weight.location);
        std::fs::write(
            root.path().join("adapter_config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        write_factors(&File::create(&foreign).unwrap(), &shapes).unwrap();
        weight.location = foreign.to_str().unwrap().into();
        let governor = LedgerGovernor::new(LeaseLedger::new(0, 64 * 1024, 0));
        let error = inspect_source(root.path(), &weight, &artifact, &governor)
            .err()
            .unwrap();
        assert!(
            format!("{error:#}").contains("resolves outside package root"),
            "{error:#}"
        );
        assert_eq!(governor.used(nxrt_memory_api::Tier::Host), 0);
        std::fs::copy(&foreign, original).unwrap();
        weight.location = "adapter.safetensors".into();
        let inventory = inspect_source(root.path(), &weight, &artifact, &governor).unwrap();
        assert_eq!(inventory.factors.entries.len(), 1);
    }

    #[test]
    fn peft_discovery_refuses_quota_and_unpaired_or_non_linear_source_metadata() {
        let (config, artifact, mut index) = fixture();
        let tiny = LedgerGovernor::new(LeaseLedger::new(0, 0, 0));
        let error = discover_fixture(&config, &artifact, &index, &tiny)
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("admit PEFT source descriptors"),
            "{error:#}"
        );
        assert_eq!(tiny.used(nxrt_memory_api::Tier::Host), 0);
        let governor = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
        let b = index
            .get_mut("base_model.model.模块.投影.lora_B.weight")
            .unwrap();
        *b = [5, 2];
        let error = discover_fixture(&config, &artifact, &index, &governor)
            .err()
            .unwrap();
        assert!(error.to_string().contains("configured rank 1"), "{error:#}");
        assert_eq!(governor.used(nxrt_memory_api::Tier::Host), 0);
        index.remove("base_model.model.模块.投影.lora_B.weight");
        let error = discover_fixture(&config, &artifact, &index, &governor)
            .err()
            .unwrap();
        assert!(error.to_string().contains("has no paired"), "{error:#}");
        assert_eq!(governor.used(nxrt_memory_api::Tier::Host), 0);
    }
    #[test]
    fn peft_discovery_rejects_canonical_wrapper_collisions_and_refunds_before_retry() {
        let (config, artifact, mut index) = fixture();
        for suffix in ["A", "B"] {
            let shape = index[&format!("base_model.model.模块.投影.lora_{suffix}.weight")];
            index.insert(format!("模块.投影.lora_{suffix}.weight"), shape);
        }
        let governor = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
        let error = discover_fixture(&config, &artifact, &index, &governor)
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
        assert_eq!(governor.used(nxrt_memory_api::Tier::Host), 0);
        index.remove("模块.投影.lora_A.weight");
        index.remove("模块.投影.lora_B.weight");
        let restored = discover_fixture(&config, &artifact, &index, &governor).unwrap();
        assert_eq!(restored.entries.len(), 1);
        assert_eq!(
            restored.entries[0].source_parameter.as_ref(),
            "模块.投影.weight"
        );
        drop(restored);
        assert_eq!(governor.used(nxrt_memory_api::Tier::Host), 0);
    }

    #[test]
    fn peft_discovery_preserves_raw_header_order_for_distinct_canonical_parameters() {
        let (mut config, artifact, mut index) = fixture();
        config.insert(
            "target_modules".into(),
            json!(["投影", "other", "other.child"]),
        );
        for module in ["other", "other.child"] {
            for (suffix, shape) in [("A", [1, 3]), ("B", [5, 1])] {
                index.insert(format!("{module}.lora_{suffix}.weight"), shape);
            }
        }
        let expected = index
            .keys()
            .filter_map(|name| name.strip_suffix(".lora_A.weight"))
            .collect::<Vec<_>>();
        let governor = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
        let found = discover_fixture(&config, &artifact, &index, &governor).unwrap();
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
        assert_eq!(governor.used(nxrt_memory_api::Tier::Host), 0);
    }
}
