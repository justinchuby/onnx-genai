//! Explicit startup files authorize a source root, never a model target.
use super::header_source::HeaderSource;
use super::*;
use onnx_genai_metadata::{
    AdapterCacheContract, AdapterPlanningContract, AdapterSelectionContract,
    AdapterSourceParameterIdentity, AdapterSourceParameterStorage, AdapterTargetRequest,
};
use onnx_runtime_loader::GgufMetadataValue;
use std::fmt::Write as _;
use std::path::PathBuf;

pub(crate) struct StartupSources {
    service: Arc<AdapterServiceContract>,
    // Standard authored metadata maps retain their existing opaque-container
    // boundary. This vector and its string/path payload are separately admitted.
    roots: Vec<(String, PathBuf)>,
    pub(crate) aliases: Vec<String>,
    pub(super) default_selection: AdapterSelection,
    // Retained descriptor backing drops before its admission.
    leases: Vec<MemoryLease>,
}
impl std::ops::Deref for StartupSources {
    type Target = AdapterServiceContract;
    fn deref(&self) -> &Self::Target {
        &self.service
    }
}
impl StartupSources {
    pub(super) fn has_startup_files(&self) -> bool {
        !self.aliases.is_empty()
    }
    pub(super) fn authored(service: Arc<AdapterServiceContract>) -> Self {
        Self {
            service,
            roots: Vec::new(),
            aliases: Vec::new(),
            default_selection: AdapterSelection::default(),
            leases: Vec::new(),
        }
    }

    pub(super) fn root<'a>(&'a self, alias: &str, package: &'a Path) -> &'a Path {
        self.roots
            .iter()
            .find(|(key, _)| key == alias)
            .map_or(package, |(_, root)| root.as_path())
    }
}

pub(crate) fn declaration(
    metadata: &onnx_genai_metadata::InferenceMetadata,
    count: usize,
) -> anyhow::Result<AdapterServiceContract> {
    if let Some(service) = &metadata.adapters {
        anyhow::ensure!(
            matches!(service.targets, AdapterTargetRequest::Discover { .. }),
            "--lora requires a proved ordinary Native Discover target service; the declared explicit workflow mapping needs its own supported startup executor"
        );
        return Ok(service.clone());
    }
    let component = metadata.pipeline.as_ref().and_then(|pipeline| onnx_genai_metadata::classify_workflow(&pipeline.workflow).contracted_single_decoder()).context("--lora needs exactly one contracted decoder graph; publish the decoder role and exact source-parameter provenance rather than guessing a model family")?;
    Ok(AdapterServiceContract {
        targets: AdapterTargetRequest::Discover {
            component: component.to_owned(),
            source_identity: AdapterSourceParameterIdentity::ExactInitializerNames,
            source_storage: AdapterSourceParameterStorage::GraphUses,
        },
        selection: AdapterSelectionContract::Request {
            max_adapters: count,
        },
        application_capability: onnx_genai_metadata::extensions::ADAPTERS_V1.wire_name(),
        portable_fallback: false,
        artifacts: Default::default(),
        cache: AdapterCacheContract {
            max_entries: count,
            ..Default::default()
        },
        planning: AdapterPlanningContract::default(),
    })
}

pub(crate) fn register(
    service: AdapterServiceContract,
    adapters: &[crate::StartupLoraAdapter],
    authority: &dyn MemoryGovernor,
    without_apply: bool,
) -> anyhow::Result<StartupSources> {
    let per_file = std::mem::size_of::<String>()
        + std::mem::size_of::<AdapterActivation>()
        + std::mem::size_of::<(String, PathBuf)>()
        + std::mem::size_of::<MemoryLease>();
    let descriptors = adapters
        .len()
        .checked_mul(per_file)
        .and_then(|bytes| bytes.checked_add(std::mem::size_of::<MemoryLease>()))
        .and_then(|bytes| bytes.checked_add(std::mem::size_of::<StartupSources>()))
        .and_then(|bytes| bytes.checked_add(std::mem::size_of::<Vec<AdapterActivation>>()))
        .context("startup source catalogue admission overflow")?;
    let descriptors = authority
        .reserve(
            onnx_runtime_memory_api::Tier::Host,
            u64::try_from(descriptors)?,
            Holder::CpuDerivedWeights.role(),
            Holder::CpuDerivedWeights.id(),
        )
        .context("admit startup catalogue vectors before allocation")?;
    let mut leases = Vec::new();
    leases.try_reserve_exact(
        adapters
            .len()
            .checked_add(1)
            .context("startup lease count overflow")?,
    )?;
    leases.push(descriptors);
    let mut aliases = Vec::new();
    aliases.try_reserve_exact(adapters.len())?;
    let mut row = Vec::new();
    row.try_reserve_exact(adapters.len())?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(1)?;
    rows.push(row);
    let mut roots = Vec::new();
    roots.try_reserve_exact(adapters.len())?;
    let mut sources = StartupSources {
        service: Arc::new(service),
        roots,
        aliases,
        default_selection: AdapterSelection { rows },
        leases,
    };
    anyhow::ensure!(
        adapters.len() <= sources.service.cache.max_entries,
        "--lora registers {} files but adapters.cache.max_entries={}; increase the declared retention capacity so all startup adapters can remain loaded",
        adapters.len(),
        sources.service.cache.max_entries
    );
    for (ordinal, adapter) in adapters.iter().enumerate() {
        anyhow::ensure!(
            adapter.scale.is_finite(),
            "--lora adapter {} scale {} must be finite",
            adapter.path.display(),
            adapter.scale
        );
        let path = adapter.path.canonicalize().with_context(|| {
            format!(
                "resolve --lora source {}; supply an existing GGUF LoRA file",
                adapter.path.display()
            )
        })?;
        let root = path
            .parent()
            .context("--lora source has no parent directory")?;
        let location = path.to_str().context(
            "--lora canonical source path must be UTF-8 for the typed artifact contract",
        )?;
        let file = fs::File::open(&path)
            .with_context(|| format!("open --lora source {}", path.display()))?;
        let mut header = HeaderSource::new(file, authority)
            .context("admit --lora GGUF header before source inspection")?;
        onnx_runtime_loader::scan_gguf_header(&mut header).with_context(|| format!("read --lora GGUF header {}; provide a supported GGUF adapter, not a PEFT directory or JSON file", path.display()))?;
        let bytes = header
            .bytes()
            .len()
            .checked_mul(16)
            .context("startup GGUF index admission overflow")?;
        let _index = authority
            .reserve(
                onnx_runtime_memory_api::Tier::Host,
                u64::try_from(bytes)?,
                Holder::CpuDerivedWeights.role(),
                Holder::CpuDerivedWeights.id(),
            )
            .context("admit startup GGUF index before parsing metadata/tensor descriptors")?;
        let index = onnx_runtime_loader::gguf_index(header.bytes(), header.file_len())
            .with_context(|| {
                format!(
                    "validate --lora GGUF header and actual file ranges {}",
                    path.display()
                )
            })?;
        let alpha = match index.metadata.get("adapter.lora.alpha") {
            Some(GgufMetadataValue::Float32(value)) if value.is_finite() && *value != 0.0 => {
                Some(f64::from(*value))
            }
            None | Some(GgufMetadataValue::Float32(0.0)) => None,
            value => anyhow::bail!(
                "--lora source {} adapter.lora.alpha={value:?} requires a finite FLOAT32 value; repair the saved GGUF metadata",
                path.display()
            ),
        };
        let rank = index.tensors.iter().find(|(name, _)| name.ends_with(".lora_a")).and_then(|(_, tensor)| tensor.decoded_shape.as_deref().unwrap_or(&tensor.storage.shape).first()).copied().context("--lora GGUF contains no ordinary .lora_a factor; export complete exact named low-rank factor pairs")?;
        let mut digits = 1usize;
        let mut remaining = ordinal;
        while remaining >= 10 {
            remaining /= 10;
            digits += 1;
        }
        let alias_bytes = "startup-lora-"
            .len()
            .checked_add(digits)
            .context("startup catalog key length overflow")?;
        let id = sources
            .service
            .artifacts
            .values()
            .map(|artifact| artifact.index)
            .max()
            .map_or(Some(0), |id| id.checked_add(1))
            .context("startup adapter wire ID overflow")?;
        // Known entry fields and payloads are charged once. The authored
        // metadata table's allocator/node slack remains the documented opaque
        // configuration boundary, rather than an invented whole-BTree bound.
        let retained = path
            .as_os_str()
            .len()
            .checked_add(root.as_os_str().len())
            .and_then(|bytes| bytes.checked_add(alias_bytes.checked_mul(5)?))
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<AdapterArtifact>()))
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<String>()))
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<AdapterWeightArtifact>()))
            .and_then(|bytes| bytes.checked_add("float32onnx-genai.adapters.gguf@11".len()))
            .context("startup source descriptor admission overflow")?;
        sources.leases.push(
            authority
                .reserve(
                    onnx_runtime_memory_api::Tier::Host,
                    u64::try_from(retained)?,
                    Holder::CpuDerivedWeights.role(),
                    Holder::CpuDerivedWeights.id(),
                )
                .context("admit startup source root and artifact descriptors before ownership")?,
        );
        let mut alias = String::new();
        alias
            .try_reserve_exact(alias_bytes)
            .context("allocate admitted startup catalog key")?;
        write!(&mut alias, "startup-lora-{ordinal}")
            .context("format admitted startup catalog key")?;
        anyhow::ensure!(
            !sources.service.artifacts.contains_key(&alias),
            "--lora generated catalog key {alias:?} conflicts with an authored artifact; rename the authored catalog key"
        );
        let artifact = AdapterArtifact {
            index: id,
            identity: alias.clone(),
            version: "1".into(),
            rank,
            alpha: alpha.unwrap_or(1.0),
            dtype: "float32".into(),
            weights: vec![AdapterWeightArtifact {
                location: location.into(),
                loader_capability: "onnx-genai.adapters.gguf@1".into(),
                config_location: None,
                scale_encoding: if alpha.is_some() {
                    AdapterScaleEncoding::AlphaOverRank
                } else {
                    AdapterScaleEncoding::Baked
                },
                format: AdapterWeightFormat::Gguf,
            }],
            bindings: Vec::new(),
            provenance: None,
        };
        super::gguf::validate_metadata(&index.metadata, &artifact, &artifact.weights[0])?;
        sources.roots.push((alias.clone(), root.to_owned()));
        sources.aliases.push(alias.clone());
        sources.default_selection.rows[0].push(AdapterActivation::new(
            alias.clone(),
            if without_apply { 0.0 } else { adapter.scale },
        ));
        Arc::get_mut(&mut sources.service).context("startup adapter service unexpectedly acquired a foreign owner before registration completed; discard this unpublished declaration")?.artifacts.insert(alias, artifact);
    }
    Ok(sources)
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};
    mod wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../onnx-genai-mobius/tests/support/build_gguf_lora.rs"
        ));
    }
    fn service() -> AdapterServiceContract {
        AdapterServiceContract {
            targets: AdapterTargetRequest::Discover {
                component: "model".into(),
                source_identity: AdapterSourceParameterIdentity::ExactInitializerNames,
                source_storage: AdapterSourceParameterStorage::GraphUses,
            },
            selection: AdapterSelectionContract::Request { max_adapters: 2 },
            application_capability: onnx_genai_metadata::extensions::ADAPTERS_V1.wire_name(),
            portable_fallback: false,
            artifacts: Default::default(),
            cache: AdapterCacheContract {
                max_entries: 2,
                ..Default::default()
            },
            planning: Default::default(),
        }
    }
    #[test]
    fn startup_registration_real_header_budget_and_late_error_release_owned_catalogue_then_retry() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("real.gguf");
        let bytes = wire::container(
            &[
                ("general.type".into(), 8, wire::string("adapter")),
                ("adapter.type".into(), 8, wire::string("lora")),
                (
                    "adapter.lora.alpha".into(),
                    6,
                    (-2f32).to_le_bytes().to_vec(),
                ),
            ],
            &[
                (
                    "exact.parameter.lora_a".into(),
                    0,
                    vec![1, 2],
                    [1f32, 2.].into_iter().flat_map(f32::to_le_bytes).collect(),
                ),
                (
                    "exact.parameter.lora_b".into(),
                    0,
                    vec![3, 1],
                    [1f32, 2., 3.]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                ),
            ],
        );
        fs::write(&path, bytes).unwrap();
        let adapters = [crate::StartupLoraAdapter { path, scale: -0.5 }];
        let ledger = LeaseLedger::new(0, 1024, 0);
        let books = LedgerGovernor::new(ledger.clone());
        let error = register(service(), &adapters, &books, false)
            .err()
            .expect("real header staging must require more than the admitted descriptor budget");
        assert!(
            error.chain().any(|cause| cause
                .downcast_ref::<onnx_runtime_memory_api::MemoryError>()
                .is_some()),
            "{error:#}"
        );
        assert_eq!(ledger.used(Tier::Host), 0);
        ledger.set_limit(Tier::Host, 1 << 20);
        let mut invalid = adapters.to_vec();
        invalid.push(crate::StartupLoraAdapter {
            path: root.path().join("missing.gguf"),
            scale: 1.0,
        });
        let error = register(service(), &invalid, &books, false)
            .err()
            .expect("second registration must reject the unpublished first artifact too");
        assert!(format!("{error:#}").contains("missing.gguf"));
        assert_eq!(ledger.used(Tier::Host), 0);
        let owned = register(service(), &adapters, &books, false).unwrap();
        assert_eq!(owned.default_selection.rows[0][0].scale, -0.5);
        assert_eq!(owned.artifacts["startup-lora-0"].alpha, -2.0);
        assert!(ledger.used(Tier::Host) > 0);
        drop(owned);
        assert_eq!(ledger.used(Tier::Host), 0);
    }
}
