//! Source facts and an owner-bound executable catalogue are different states.
//! No authored target manifest is synthesized to cross that boundary.
use super::binding_view::ResolvedAdapterBinding;
use super::*;
use onnx_genai_metadata::{AdapterSourceParameterIdentity, AdapterTargetRequest};
use onnx_runtime_ir::parameter_overlay::ParameterSource;

struct SourceTarget {
    identity: Arc<str>,
    input_features: usize,
    output_features: usize,
}
pub(super) struct SourceArtifact {
    pub(super) bindings: Vec<ResolvedAdapterBinding>,
    weight_index: usize,
    inventory: super::source_inventory::SourceInventory,
}

/// Header inspection can request lowering, but cannot authorize execution.
pub(crate) struct NativeAdapterPlan {
    service: super::startup::StartupSources,
    root: std::path::PathBuf,
    component: Arc<str>,
    targets: Vec<SourceTarget>,
    sources: Vec<ParameterSource>,
    artifacts: HashMap<String, SourceArtifact>,
    // All derived descriptors/strings precede their funding owner on Drop.
    _leases: Vec<MemoryLease>,
}

pub(crate) struct NativeAdapterCatalogue {
    pub(super) geometry: Vec<AdapterTargetGeometry>,
    physical_targets: Vec<crate::native_decode::NativeParameterTarget>,
    plan: NativeAdapterPlan,
    _physical_names: MemoryLease,
}

impl NativeAdapterCatalogue {
    pub(super) fn source_root(&self, alias: &str) -> &Path {
        self.plan.service.root(alias, &self.plan.root)
    }

    pub(super) fn weight(&self, alias: &str) -> anyhow::Result<&AdapterWeightArtifact> {
        let source = self.artifacts(alias)?;
        self.plan.service.artifacts.get(alias).and_then(|artifact| artifact.weights.get(source.weight_index)).with_context(|| format!("Native adapter {alias:?} selected source is absent from its immutable authored service; reload the catalogue"))
    }
    pub(super) fn artifacts(&self, alias: &str) -> anyhow::Result<&SourceArtifact> {
        self.plan.artifacts.get(alias).with_context(|| format!("automatic Native adapter {alias:?} is absent from the admitted source catalogue; reload the package before selecting a new artifact"))
    }

    pub(super) fn verify_source(&self, alias: &str, loaded: &LoadedAdapter) -> anyhow::Result<()> {
        self.artifacts(alias)?.inventory.verify(alias, loaded)
    }
}

/// A worker owns its mutable factor cache and physical target capabilities.
/// Only source metadata is shareable; a target from another worker cannot be
/// passed to the Native binder as though it belonged to this participant.
pub(crate) struct NativeAdapterRuntime {
    cache: AdapterCache,
    catalogue: Rc<NativeAdapterCatalogue>,
    startup_fingerprint: Option<[u8; 32]>,
}
impl NativeAdapterRuntime {
    pub(crate) fn new(
        catalogue: NativeAdapterCatalogue,
        authority: Rc<dyn MemoryGovernor>,
    ) -> Self {
        let catalogue = Rc::new(catalogue);
        let mut cache = AdapterCache::new(authority);
        cache.catalogue = Some(Rc::clone(&catalogue));
        Self {
            cache,
            catalogue,
            startup_fingerprint: None,
        }
    }

    pub(crate) fn with_max_entries(mut self, max_entries: usize) -> Self {
        self.cache = self.cache.with_max_entries(max_entries);
        self
    }

    pub(crate) fn max_entries(&self) -> usize {
        self.cache.max_entries()
    }

    pub(crate) fn diagnostic(&self) -> AdapterLifecycleDiagnostic {
        self.cache.diagnostic()
    }

    pub(crate) fn preload_startup(&mut self) -> anyhow::Result<()> {
        if self.catalogue.plan.service.has_startup_files() {
            let startup = &self.catalogue.plan.service;
            let active = startup.default_selection.rows[0]
                .iter()
                .filter(|activation| activation.scale != 0.0)
                .count();
            anyhow::ensure!(
                active <= startup.selection.max_adapters(),
                "startup LoRA selects {active} active adapters, exceeding adapters.selection.max_adapters={}; select --lora-init-without-apply or explicitly increase the authored composition capacity",
                startup.selection.max_adapters()
            );
            anyhow::ensure!(
                active <= self.cache.max_entries(),
                "startup LoRA selects {active} active adapters, exceeding runtime adapter_cache_max_entries={}; select --lora-init-without-apply or raise EngineConfig::adapter_cache_max_entries",
                self.cache.max_entries()
            );
            let mut digest = Sha256::new();
            digest.update(b"nxrt.startup-lora.v1");
            for alias in &startup.aliases {
                let artifact = &self.catalogue.plan.service.artifacts[alias];
                self.cache.ensure_loaded(&self.catalogue.plan.root, &self.catalogue.plan.service, alias, artifact)
                    .with_context(|| format!("load startup LoRA {alias:?} before publishing the Engine; no default activation has been committed"))?;
                // Hash each verified startup container immediately while resident so
                // an LRU eviction under a smaller cache still preserves the verified
                // startup fingerprint for parallel worker construction.
                let loaded = self.cache.entries.get(alias).with_context(|| {
                    format!("startup LoRA {alias:?} was not retained after loading")
                })?;
                let AdapterSourceIdentity::GgufContainer(identity) = loaded.source_identity else {
                    anyhow::bail!(
                        "startup LoRA {alias:?} has no complete loaded GGUF container identity; reload using the admitted GGUF startup loader"
                    );
                };
                digest.update(u64::try_from(alias.len())?.to_le_bytes());
                digest.update(alias.as_bytes());
                digest.update(u64::try_from(artifact.index)?.to_le_bytes());
                digest.update(identity.digest);
                digest.update(identity.bytes.to_le_bytes());
            }
            self.startup_fingerprint = Some(digest.finalize().into());
        }
        Ok(())
    }

    pub(crate) fn startup_fingerprint(&self) -> anyhow::Result<Option<[u8; 32]>> {
        if !self.catalogue.plan.service.has_startup_files() {
            return Ok(None);
        }
        if let Some(fingerprint) = self.startup_fingerprint {
            return Ok(Some(fingerprint));
        }
        let mut digest = Sha256::new();
        digest.update(b"nxrt.startup-lora.v1");
        for alias in &self.catalogue.plan.service.aliases {
            let loaded = self.cache.entries.get(alias).with_context(|| format!("startup LoRA {alias:?} is no longer retained in the primary owner's factor cache; restore the source and reload the model before constructing more workers"))?;
            let AdapterSourceIdentity::GgufContainer(identity) = loaded.source_identity else {
                anyhow::bail!(
                    "startup LoRA {alias:?} has no complete loaded GGUF container identity; reload using the admitted GGUF startup loader"
                );
            };
            digest.update(u64::try_from(alias.len())?.to_le_bytes());
            digest.update(alias.as_bytes());
            digest.update(
                u64::try_from(self.catalogue.plan.service.artifacts[alias].index)?.to_le_bytes(),
            );
            digest.update(identity.digest);
            digest.update(identity.bytes.to_le_bytes());
        }
        Ok(Some(digest.finalize().into()))
    }

    pub(crate) fn startup_selection(&self) -> Option<&AdapterSelection> {
        self.catalogue
            .plan
            .service
            .has_startup_files()
            .then_some(&self.catalogue.plan.service.default_selection)
    }

    pub(crate) fn service(&self) -> &AdapterServiceContract {
        &self.catalogue.plan.service
    }

    pub(crate) fn bind(
        &mut self,
        selection: Option<&AdapterSelection>,
        native: &crate::native_decode::NativeDecodeSession,
    ) -> anyhow::Result<Option<crate::native_decode::NativeRequestBindings>> {
        let catalogue = Rc::clone(&self.catalogue);
        let empty;
        let selection = match selection.or_else(|| {
            catalogue
                .plan
                .service
                .has_startup_files()
                .then_some(&catalogue.plan.service.default_selection)
        }) {
            Some(selection) => selection,
            None => {
                empty = AdapterSelection::default().with_row([]);
                &empty
            }
        };
        // The current factory ports represent one matrix, not an implicitly
        // guessed physical batch axis. Reject before reading any factors.
        anyhow::ensure!(
            selection.rows.len() == 1,
            "ordinary Native adapter selection requires exactly one physical request row, received {}; row-varying low-rank ports need a declared batched lowering capability",
            selection.rows.len()
        );
        let active_count = selection.rows[0]
            .iter()
            .filter(|activation| activation.scale != 0.0)
            .count();
        anyhow::ensure!(
            active_count <= self.service().selection.max_adapters(),
            "Native adapter row selects {} active adapters, exceeding adapters.selection.max_adapters={}; reduce the composition or increase the declared capacity",
            active_count,
            self.service().selection.max_adapters()
        );
        let context = self.cache.prepare(
            &self.catalogue.plan.root,
            &self.catalogue.plan.service,
            selection,
            &[true],
        )?;
        if context.rows[0].is_empty() {
            return Ok(None);
        }
        let factor_count = |geometry: &AdapterTargetGeometry| -> anyhow::Result<usize> {
            context.rows[0]
                .iter()
                .try_fold(0usize, |count, (alias, _)| {
                    count
                        .checked_add(
                            self.cache
                                .targets(alias, &geometry.component, &geometry.initializer)?
                                .len(),
                        )
                        .context("Native adapter factor reference count overflow")
                })
        };
        let slots = self
            .catalogue
            .geometry
            .iter()
            .try_fold(0usize, |count, geometry| {
                count
                    .checked_add(factor_count(geometry)?)
                    .context("Native adapter factor reference count overflow")
            })?;
        let bytes = slots
            .checked_mul(std::mem::size_of::<
                crate::native_decode::NativeLowRankFactors<'_>,
            >())
            .and_then(|n| {
                self.catalogue
                    .geometry
                    .len()
                    .checked_mul(std::mem::size_of::<(
                        crate::native_decode::NativeParameterTarget,
                        Vec<crate::native_decode::NativeLowRankFactors<'_>>,
                    )>())
                    .and_then(|descriptors| n.checked_add(descriptors))
            })
            .context("Native adapter request descriptor size overflow")?;
        let _reference_lease = self
            .cache
            .reserve(u64::try_from(bytes)?, Holder::Activations)
            .context(
                "admit temporary Native adapter references before packing request-owned factors",
            )?;
        let mut selected = vector(
            self.catalogue.geometry.len(),
            "Native adapter target references",
        )?;
        for (geometry, physical) in self
            .catalogue
            .geometry
            .iter()
            .zip(&self.catalogue.physical_targets)
        {
            let planned_factors = factor_count(geometry)?;
            let mut factors = vector(planned_factors, "Native adapter factor references")?;
            for (alias, scale) in &context.rows[0] {
                for factor in
                    self.cache
                        .targets(alias, &geometry.component, &geometry.initializer)?
                {
                    anyhow::ensure!(
                        factor.output_offset == 0
                            && factor.output_width == geometry.output_features,
                        "automatic Native target {:?} cache contains sliced factors; reload an ordinary full-matrix source instead of applying composite geometry",
                        geometry.id
                    );
                    anyhow::ensure!(
                        factors.len() < planned_factors,
                        "Native adapter cached factor count changed after reference admission; reload the immutable source catalogue before binding"
                    );
                    factors.push(crate::native_decode::NativeLowRankFactors {
                        rank: factor.rank,
                        a: &factor.a,
                        b: &factor.b,
                        scale: f64::from(factor.factor) * f64::from(*scale),
                    });
                }
            }
            anyhow::ensure!(
                factors.len() == planned_factors,
                "Native adapter cached factor count changed after reference admission; reload its immutable source catalogue"
            );
            if !factors.is_empty() {
                selected.push((physical.clone(), factors));
            }
        }
        native.bind_parameter_factors(&selected)
    }
}

impl NativeAdapterPlan {
    pub(crate) fn inspect(
        root: &Path,
        service: Arc<AdapterServiceContract>,
        authority: &dyn MemoryGovernor,
        startup: Option<super::startup::StartupSources>,
    ) -> anyhow::Result<Self> {
        let service = startup.unwrap_or_else(|| super::startup::StartupSources::authored(service));
        let AdapterTargetRequest::Discover {
            component,
            source_identity,
            ..
        } = &service.targets
        else {
            anyhow::bail!(
                "ordinary Native adapter discovery requires targets.kind: discover; keep explicit workflow mappings on their admitted workflow executor"
            );
        };
        let property_bytes = match source_identity {
            AdapterSourceParameterIdentity::OriginalParameterNames { metadata_property } => {
                metadata_property.len() + 2 * std::mem::size_of::<usize>()
            }
            _ => 0,
        };
        let component_bytes = component
            .len()
            .checked_add(root.as_os_str().len())
            .context("Native adapter root path budget overflow")?
            .checked_add(property_bytes)
            .and_then(|n| n.checked_add(2 * std::mem::size_of::<usize>()))
            .context("Native adapter component owner size overflow")?;
        let lease = reserve(authority, component_bytes)?;
        let component = Arc::from(component.as_str());
        let property = match source_identity {
            AdapterSourceParameterIdentity::ExactInitializerNames => None,
            AdapterSourceParameterIdentity::OriginalParameterNames { metadata_property } => {
                Some(Arc::<str>::from(metadata_property.as_str()))
            }
        };
        let mut leases = vec![lease];
        let mut targets: Vec<SourceTarget> = Vec::new();
        let mut sources = Vec::new();
        let mut artifacts = HashMap::new();
        let mut identities = HashMap::<Arc<str>, usize>::new();
        for (alias, artifact) in &service.artifacts {
            let weight = select_portable_adapter_source(artifact)?;
            // This borrowed result belongs to this exact retained Vec. Pointer
            // equality locates its slot only; no address becomes a semantic
            // identity/cache key or survives the live metadata owner.
            let weight_index = artifact
                .weights
                .iter()
                .position(|candidate| std::ptr::eq(candidate, weight))
                .context(
                    "selected portable adapter source is absent from its retained declaration",
                )?;
            let source_root = service.root(alias, root);
            let inventory = super::source_inventory::SourceInventory::inspect(source_root, weight, artifact, authority)
                .with_context(|| format!("inspect automatic adapter {alias:?} saved source {:?}; no executable target is admitted yet", weight.location))?;
            let bytes = inventory
                .factors
                .entries
                .iter()
                .try_fold(
                    alias.len() + std::mem::size_of::<SourceArtifact>(),
                    |bytes, factor| {
                        bytes
                            .checked_add(factor.source_parameter.len())
                            .and_then(|n| {
                                n.checked_add(
                                    2 * (std::mem::size_of::<SourceTarget>()
                                        + std::mem::size_of::<ParameterSource>()
                                        + std::mem::size_of::<ResolvedAdapterBinding>())
                                        + 8 * std::mem::size_of::<usize>(),
                                )
                            })
                    },
                )
                .context("Native adapter catalogue descriptor size overflow")?;
            leases.push(reserve(authority, bytes)?);
            let mut bindings = vector(
                inventory.factors.entries.len(),
                "resolved adapter source bindings",
            )?;
            for factor in &inventory.factors.entries {
                let identity = match identities.get(factor.source_parameter.as_ref()).copied() {
                    Some(index) => {
                        let existing = &targets[index];
                        anyhow::ensure!(
                            existing.input_features == factor.input_features
                                && existing.output_features == factor.output_features,
                            "automatic adapter {alias:?} source {:?} has logical geometry [{},{}], disagreeing with another saved adapter [{},{}]; use consistent source weights rather than selecting axes from dimensions",
                            factor.source_parameter,
                            factor.input_features,
                            factor.output_features,
                            existing.input_features,
                            existing.output_features
                        );
                        Arc::clone(&existing.identity)
                    }
                    None => {
                        let identity = Arc::clone(&factor.source_parameter);
                        let source = match &property {
                            Some(property) => ParameterSource::OriginalName {
                                property: Arc::clone(property),
                                name: identity.to_string(),
                            },
                            None => ParameterSource::InitializerName(identity.to_string()),
                        };
                        identities.insert(Arc::clone(&identity), targets.len());
                        targets.push(SourceTarget {
                            identity: Arc::clone(&identity),
                            input_features: factor.input_features,
                            output_features: factor.output_features,
                        });
                        sources.push(source);
                        identity
                    }
                };
                bindings.push(ResolvedAdapterBinding {
                    target: identity,
                    weight_key: Arc::clone(&factor.prefix),
                    factor_storage: factor.factor_storage,
                    rank: factor.rank,
                    alpha: factor.alpha,
                });
            }
            artifacts.insert(
                alias.clone(),
                SourceArtifact {
                    inventory,
                    bindings,
                    weight_index,
                },
            );
        }
        Ok(Self {
            service,
            root: root.to_path_buf(),
            component,
            targets,
            sources,
            artifacts,
            _leases: leases,
        })
    }

    pub(crate) fn sources(&self) -> &[ParameterSource] {
        &self.sources
    }

    /// The exact lowered session must prove each target again on its actual
    /// worker. Source names alone cannot mint a physical-owner capability.
    pub(crate) fn resolve(
        self,
        native: &crate::native_decode::NativeDecodeSession,
        authority: &dyn MemoryGovernor,
    ) -> anyhow::Result<NativeAdapterCatalogue> {
        let AdapterTargetRequest::Discover {
            source_storage,
            source_identity,
            ..
        } = &self.service.targets
        else {
            unreachable!("plan constructor requires discovery")
        };
        let resolver: crate::native_decode::NativeParameterResolver<'_> =
            native.parameter_resolver(source_identity, authority)?;
        let mut bytes = self
            .targets
            .len()
            .checked_mul(
                std::mem::size_of::<AdapterTargetGeometry>()
                    + std::mem::size_of::<crate::native_decode::NativeParameterTarget>(),
            )
            .context("Native resolved target descriptor overflow")?;
        // First pass borrows all physical names; no name backing is allocated
        // before the exact closed factory has proved the complete catalogue.
        for (source, target) in self.sources.iter().zip(&self.targets) {
            let (name, _) = resolver.resolve(
                source,
                source_storage,
                target.input_features,
                target.output_features,
            )?;
            bytes = bytes
                .checked_add(name.len() + 2 * std::mem::size_of::<usize>())
                .context("Native physical target name budget overflow")?;
        }
        let lease = reserve(authority, bytes)?;
        let mut geometry = vector(self.targets.len(), "resolved Native adapter geometry")?;
        let mut physical_targets =
            vector(self.targets.len(), "physical Native adapter target proofs")?;
        for (source, target) in self.sources.iter().zip(&self.targets) {
            let (name, physical) = resolver.resolve(
                source,
                source_storage,
                target.input_features,
                target.output_features,
            )?;
            geometry.push(AdapterTargetGeometry {
                id: Arc::clone(&target.identity),
                component: Arc::clone(&self.component),
                initializer: Arc::from(name),
                input_features: target.input_features,
                output_features: target.output_features,
                output_slice: None,
            });
            physical_targets.push(physical);
        }
        drop(resolver);
        Ok(NativeAdapterCatalogue {
            plan: self,
            geometry,
            physical_targets,
            _physical_names: lease,
        })
    }
}

fn reserve(authority: &dyn MemoryGovernor, bytes: usize) -> anyhow::Result<MemoryLease> {
    authority.reserve(onnx_runtime_memory_api::Tier::Host, u64::try_from(bytes)?, Holder::CpuDerivedWeights.role(), Holder::CpuDerivedWeights.id())
        .context("admit Native automatic adapter catalogue metadata before allocating derived source/target descriptors; release Host owners or increase the Host budget")
}

fn vector<T>(capacity: usize, owner: &str) -> anyhow::Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .with_context(|| format!("allocate admitted {owner}; release Host owners and retry"))?;
    Ok(values)
}

#[cfg(test)]
mod packed_admission_tests;
