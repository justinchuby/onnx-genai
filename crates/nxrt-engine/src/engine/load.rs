//! `Engine` construction: ORT and native model directory constructors.

use super::*;
use crate::engine::memory_plan::Holder;
use crate::memory_authority::{
    DeviceCompatibilityDomain, EngineMemoryGovernor, MemoryAuthorityProvider,
    SharedMemoryAuthorityProvider,
};
use crate::model_f32_weights::F32WeightAllocator;

#[allow(
    clippy::field_reassign_with_default,
    reason = "CUDA SessionOptions has private fields; initialize its defaults across feature sets"
)]
fn session_options_with_load_limits(limits: nxrt_loader::OnnxLoadLimits) -> SessionOptions {
    let mut options = SessionOptions::default();
    options.onnx_load_limits = limits;
    options
}

#[cfg(feature = "native-backend")]
struct NativeLoadAuthority<'a> {
    provider: Option<&'a SharedMemoryAuthorityProvider>,
    domain: &'a DeviceCompatibilityDomain,
    shared_cpu_derived_weights: Option<&'a nxrt_ep_cpu::CpuMemoryResources>,
    shared_decoder_source: Option<crate::native_model_source::NativeModelSource>,
}

/// Typed refusal for an ORT session-worker configuration the loaded engine
/// cannot execute safely.
#[derive(Debug, thiserror::Error)]
pub enum OrtSessionWorkerLoadError {
    #[error(
        "ORT session workers require the ORT decode backend, but this model resolved to \
         {backend:?}; set --backend ort or use --parallel 1"
    )]
    Backend { backend: EngineDecodeBackend },
    #[error(
        "ORT session workers currently support only a contracted single-decoder workflow; \
         this package requires interpreted composite execution. Use --parallel 1."
    )]
    CompositeWorkflow,
    #[error(
        "ORT session workers do not yet support speculative, draft, MTP, or EAGLE execution; \
         remove the speculative configuration or use --parallel 1"
    )]
    Speculative,
    #[error(
        "ORT session workers do not yet support an external KV connector because connector \
         runtime state is worker-local; use the null connector or --parallel 1"
    )]
    ExternalKvConnector,
    #[error(
        "ORT session workers cannot share the loaded decoder session safely: {reason} \
         Re-launch with --parallel 1 or select a provider/configuration that \
         reports concurrent Run support."
    )]
    ConcurrentRunUnsupported { reason: String },
    #[error("ORT session workers require the loaded decoder session, but this ORT engine has none")]
    MissingSession,
    #[error("ORT session workers require the loaded model tokenizer, but this engine has none")]
    MissingTokenizer,
    #[error(
        "ORT session workers require the ORT environment that owns the shared session, but this \
         engine has none"
    )]
    MissingEnvironment,
}

/// An independently loaded Native executor. Each engine is constructed,
/// used, and dropped on its owner thread. Siblings may share placement
/// measurements and immutable programs. Each owns its own session and KV.
/// All allocations use the same server-supplied accounting authority.
pub struct NativeCpuEngineWorkerFactory {
    profile: NativeCpuWorkerProfile,
    allow_fixed_plugin: bool,
    prepared: Option<Arc<PreparedModel>>,
    startup_sources: Option<[u8; 32]>,
    path: std::path::PathBuf,
    config: EngineConfig,
    authorities: SharedMemoryAuthorityProvider,
    #[cfg(feature = "native-backend")]
    shared_cpu_derived_weights: nxrt_ep_cpu::CpuMemoryResources,
    #[cfg(feature = "native-backend")]
    shared_decoder_source: Option<crate::native_model_source::NativeModelSource>,
}

#[derive(PartialEq, Eq)]
enum NativeCpuWorkerProfile {
    #[cfg(feature = "native-backend")]
    Decoder,
    #[cfg(feature = "native-backend")]
    PreparedPair([u8; 32]),
    #[cfg(feature = "native-backend")]
    FixedPlugin([u8; 32]),
    #[cfg(feature = "native-backend")]
    PortableWorkflow([u8; 32]),
}

impl NativeCpuEngineWorkerFactory {
    pub fn build_worker(&self) -> anyhow::Result<Engine> {
        let engine = match &self.prepared {
            Some(prepared) => Engine::from_prepared_impl(
                Arc::clone(prepared),
                self.config.clone(),
                SessionOptions::default(),
                false,
                Some(Arc::clone(&self.authorities)),
                #[cfg(feature = "native-backend")]
                Some(&self.shared_cpu_derived_weights),
                #[cfg(feature = "native-backend")]
                self.shared_decoder_source.clone(),
            )
            .map(|engine| *engine),
            None => Engine::from_dir_with_memory_authority_provider(
                &self.path,
                self.config.clone(),
                Arc::clone(&self.authorities),
            ),
        }
        .context("load an independently owned Native worker from its shared prepared source")?;
        anyhow::ensure!(
            engine.native_worker_profile(self.allow_fixed_plugin)? == self.profile,
            "Native worker loaded a different execution profile, prepared source identity or portable workflow package identity; restore the original immutable model sources before starting parallel serving"
        );
        let actual = engine.startup_source_fingerprint()?;
        anyhow::ensure!(
            actual == self.startup_sources,
            "Native worker startup LoRA source identity changed after the primary owner loaded {:?}; restore the same immutable adapter files or reload the model before serving requests (expected {:?}, loaded {:?})",
            self.config.startup_lora,
            self.startup_sources,
            actual
        );
        Ok(engine)
    }
}

impl Engine {
    fn startup_source_fingerprint(&self) -> anyhow::Result<Option<[u8; 32]>> {
        #[cfg(feature = "native-backend")]
        if let Some(adapters) = &self.native_adapters {
            return adapters.startup_fingerprint();
        }
        Ok(None)
    }

    fn native_worker_profile(
        &self,
        _allow_fixed_plugin: bool,
    ) -> anyhow::Result<NativeCpuWorkerProfile> {
        #[cfg(feature = "native-backend")]
        if let Some((imported, workflow)) = self
            ._prepared_model
            .as_ref()
            .and_then(|prepared| prepared.import())
            .and_then(|imported| {
                imported
                    .paired_workflow
                    .as_ref()
                    .map(|workflow| (imported, workflow))
            })
        {
            anyhow::ensure!(
                self.decode_backend == EngineDecodeBackend::Native
                    && imported.device == crate::NativeDecodeDevice::Cpu
                    && (!workflow.uses_hosted_decoder() || self.holds_decode_core())
                    && self.workflow.native_component_run_count().is_some(),
                "parallel prepared GGUF owners require their sealed Native CPU component sessions; reload the same admitted paired source with CPU execution"
            );
            return Ok(NativeCpuWorkerProfile::PreparedPair(imported.identity));
        }
        #[cfg(feature = "native-backend")]
        if !self.holds_decode_core() {
            return self
                .workflow_file_identity()
                .map(NativeCpuWorkerProfile::PortableWorkflow)
                .context("parallel interpreted Native workers require a portable Native CPU workflow; enable exact workflow state files or use --parallel 1");
        }
        anyhow::ensure!(
            self.decode_backend == EngineDecodeBackend::Native && self.holds_decode_core(),
            "parallel Native workers require a contracted single-decoder Native engine; use --parallel 1 or a supported decoder package"
        );
        #[cfg(feature = "native-backend")]
        {
            let native = self.native_session.as_ref().context(
                "parallel Native workers require a loaded Native decoder; use --parallel 1",
            )?;
            if _allow_fixed_plugin
                && native.native_decode_batch() == 1
                && let Some(id) = native.fixed_prefix_identity
                && let Some(model) = self._prepared_model.as_ref().and_then(|m| m.import())
                && let crate::NativeDecodeDevice::Plugin {
                    require_full_graph: true,
                    dimension_overrides,
                    plugin_host_resources: Some(crate::NativePluginHostResources::MappedWeights),
                    ..
                } = &model.device
                && dimension_overrides.is_empty()
            {
                return Ok(NativeCpuWorkerProfile::FixedPlugin(id));
            }
            anyhow::ensure!(
                native.is_cpu_executor() && native.native_decode_batch() == 1,
                "parallel Native workers require a CPU single-sequence executor; device/plugin multi-worker execution is not admitted; use --parallel 1 or select Native CPU"
            );
            Ok(NativeCpuWorkerProfile::Decoder)
        }
        #[cfg(not(feature = "native-backend"))]
        anyhow::bail!("parallel Native workers require the native-backend build feature")
    }

    pub fn native_cpu_worker_factory(
        &self,
        path: std::path::PathBuf,
        config: EngineConfig,
        authorities: Arc<dyn MemoryAuthorityProvider>,
    ) -> anyhow::Result<NativeCpuEngineWorkerFactory> {
        self.native_worker_factory(path, config, authorities, false)
    }

    /// Explicit worker counts may admit isolated strict mapped plugin sessions.
    /// The automatic CPU policy never multiplies plugin memory implicitly.
    pub fn native_worker_factory(
        &self,
        path: std::path::PathBuf,
        mut config: EngineConfig,
        authorities: Arc<dyn MemoryAuthorityProvider>,
        allow_fixed_plugin: bool,
    ) -> anyhow::Result<NativeCpuEngineWorkerFactory> {
        let profile = self.native_worker_profile(allow_fixed_plugin)?;
        anyhow::ensure!(
            matches!(config.kv_connector.backend, KvConnectorBackend::Null),
            "parallel Native workers do not admit shared external KV connectors; select the null connector or --parallel 1"
        );
        // Freeze resolved placement: a later worker cannot change backend/device
        // because an environment override changed during startup.
        config.decode_backend = EngineDecodeBackend::Native;
        config.native_device = Some(crate::NativeDecodeDevice::Cpu);
        #[cfg(feature = "native-backend")]
        {
            if matches!(profile, NativeCpuWorkerProfile::FixedPlugin(_)) {
                config.host_prefill = self
                    .native_session
                    .as_ref()
                    .context("missing fixed plugin decoder")?
                    .sibling_prefill_policy()?;
                config.native_device = Some(
                    self._prepared_model
                        .as_ref()
                        .and_then(|p| p.import())
                        .context("missing fixed plugin import")?
                        .device
                        .clone(),
                );
                config.fixed_pipeline = self
                    .native_session
                    .as_ref()
                    .and_then(|n| n.fixed_pipeline.as_ref())
                    .map(|p| p.sibling());
            }
            config.host_placement = self
                .native_session
                .as_ref()
                .and_then(|s| s.placement_run.as_ref())
                .map(|run| run.worker_policy());
        }
        // Share the already-loaded ordinary ONNX `(graph, Arc<WeightStore>)`
        // across sibling CPU workers when the store carries no domain-bound
        // external mapping grants, so inline-weight workers reuse immutable
        // initializer addresses and share derived `MatMulNBits` packs while
        // governed external-weight workers admit mappings under their own domain.
        #[cfg(feature = "native-backend")]
        let shared_decoder_source = if config.startup_lora.is_empty()
            && self
                ._prepared_model
                .as_ref()
                .is_some_and(|p| !p.is_imported() && p.hosted_workflow().is_none())
        {
            self.native_session
                .as_ref()
                .and_then(crate::native_decode::NativeDecodeSession::shareable_bound_model_source)
        } else {
            None
        };
        Ok(NativeCpuEngineWorkerFactory {
            profile,
            allow_fixed_plugin,
            prepared: self._prepared_model.clone(),
            startup_sources: self.startup_source_fingerprint()?,
            path,
            config,
            authorities,
            #[cfg(feature = "native-backend")]
            shared_cpu_derived_weights: self
                .governor
                .cpu_memory_resources(nxrt_ep_cpu::CpuCacheRetention::default())
                .clone_derived_weight_caches(),
            #[cfg(feature = "native-backend")]
            shared_decoder_source,
        })
    }
}

struct SessionEnvironment<S, E> {
    session: S,
    // Rust drops fields in declaration order. The environment must therefore
    // remain last so every session reference is released before its owner.
    environment: E,
}

/// Immutable, `Send + Sync` construction plan for additional ORT engine
/// workers. Every call to [`build_worker`](Self::build_worker) creates fresh
/// mutable KV, scheduler, workflow, sampler, binding, and diagnostic state on
/// the calling thread. It shares immutable `Arc`-owned runtime resources plus
/// model-wide device/host/disk accounting authorities; no worker-local
/// mutable execution state is reachable through the factory.
pub struct OrtEngineWorkerFactory {
    config: EngineConfig,
    metadata: InferenceMetadata,
    metadata_hints: MetadataHints,
    kv_model: Option<KvModelInfo>,
    decode_path: ModelDecodePath,
    memory_strategy_plan: MemoryStrategyPlan,
    workflow: crate::pipeline::HostedWorkflowWorkerFactory,
    tokenizer: Arc<Tokenizer>,
    memory_authority: EngineMemoryGovernor,
    process_memory_manager: nxrt_memory_governor::ProcessMemoryManager,
    #[cfg(feature = "native-backend")]
    host_sources: super::fixed_weights::NativeHostSources,
    shared_memory_plan: Arc<std::sync::Mutex<crate::engine::memory_plan::ModelMemoryPlan>>,
    fim_config: Option<FimConfig>,
    num_speculative_tokens: usize,
    // Final resource field; its own final field is the environment.
    session_environment: SessionEnvironment<Arc<Session>, Arc<Environment>>,
}

impl OrtEngineWorkerFactory {
    /// Construct one worker-local engine on the calling thread.
    pub fn build_worker(&self) -> anyhow::Result<Engine> {
        let governor = Arc::new(build_worker_governor(
            &self.config,
            self.kv_model.as_ref(),
            &self.decode_path,
            self.memory_authority.clone(),
            self.process_memory_manager.clone(),
            #[cfg(feature = "native-backend")]
            self.host_sources.clone(),
        )?);
        let kv_cache = allocate_kv_cache(&self.config, self.kv_model.as_ref(), &governor)?;
        let scheduler = build_worker_scheduler(
            &self.config,
            self.kv_model.as_ref(),
            &self.decode_path,
            &governor,
        )?;
        Ok(Engine {
            context_limit: self.config.context_limit,
            session_fork_origin: SessionForkOrigin::new(),
            workflow: Box::new(self.workflow.build()),
            decode_backend: EngineDecodeBackend::Ort,
            metadata: self.metadata.clone(),
            metadata_hints: self.metadata_hints.clone(),
            kv_cache,
            prefix_cache: PrefixCache::new(),
            kv_model: self.kv_model.clone(),
            decode_path: self.decode_path.clone(),
            scheduler,
            governor,
            sessions: HashMap::new(),
            workflow_sessions: HashMap::new(),
            // Local ids intentionally begin at one in every worker.
            // SessionPlacement supplies the worker-qualified public identity.
            workflow_session_ids: SharedSessionIds::new(),
            session: Some(Arc::clone(&self.session_environment.session)),
            #[cfg(feature = "native-backend")]
            native_session: None,
            #[cfg(feature = "native-backend")]
            resident_decoder_state: Default::default(),
            #[cfg(feature = "native-backend")]
            native_adapters: None,
            #[cfg(feature = "native-backend")]
            weight_placement: None,
            memory_strategy_plan: self.memory_strategy_plan.clone(),
            #[cfg(feature = "native-backend")]
            native_sessions: HashMap::new(),
            #[cfg(feature = "native-backend")]
            native_active_session: None,
            #[cfg(feature = "native-backend")]
            native_session_ids: SharedSessionIds::new(),
            #[cfg(feature = "native-backend")]
            native_access_counter: 0,
            #[cfg(feature = "native-backend")]
            native_default_session: None,
            #[cfg(feature = "native-backend")]
            native_max_sessions: 0,
            #[cfg(feature = "native-backend")]
            native_recurrent_prefix_stats: RecurrentPrefixCacheStats::default(),
            #[cfg(feature = "native-backend")]
            tiered_prefix_store: None,
            #[cfg(feature = "native-backend")]
            tiered_prefix_model_hint: Vec::new(),
            draft: None,
            ort_mtp: None,
            #[cfg(feature = "native-backend")]
            native_proposer: None,
            proposer_pool: Arc::new(std::sync::Mutex::new(
                crate::speculative::pool::ProposerPool::new(),
            )),
            #[cfg(feature = "native-backend")]
            sidecar_load_context: None,
            eagle3: None,
            tokenizer: Some(Arc::clone(&self.tokenizer)),
            fim_config: self.fim_config.clone(),
            num_speculative_tokens: self.num_speculative_tokens,
            speculative_mode: SpeculativeMode::None,
            #[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
            native_stream_test_gate: None,
            #[cfg(feature = "workflow-test-support")]
            workflow_selection_test_gate: None,
            last_speculative_stats: SpeculativeStats::default(),
            connector: ConnectorBridge::null(),
            _shared_memory_plan: Some(Arc::clone(&self.shared_memory_plan)),
            #[cfg(feature = "native-backend")]
            external_kv_request: None,
            _prepared_model: None,
            _environment: Some(Arc::clone(&self.session_environment.environment)),
        })
    }
}

#[cfg(test)]
mod worker_factory_drop_order_tests {
    use std::sync::{Arc, Mutex};

    use super::SessionEnvironment;

    struct DropProbe {
        name: &'static str,
        order: Arc<Mutex<Vec<&'static str>>>,
    }

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.order.lock().unwrap().push(self.name);
        }
    }

    #[test]
    fn session_environment_releases_session_before_environment() {
        let order = Arc::new(Mutex::new(Vec::new()));
        let resources = SessionEnvironment {
            session: DropProbe {
                name: "session",
                order: Arc::clone(&order),
            },
            environment: DropProbe {
                name: "environment",
                order: Arc::clone(&order),
            },
        };

        drop(resources);

        assert_eq!(*order.lock().unwrap(), ["session", "environment"]);
    }
}

impl Engine {
    /// Whether the decode core can execute every graph step this package
    /// declares.
    ///
    /// This is a question about *executors*, not about package kinds. The
    /// decode core is the registered executor for
    /// `onnx-genai.autoregressive-decode`: one fused session that owns paged
    /// KV, the device sampling fast paths and a captured graph. It can stand in
    /// for a declared decode step only when that step is the package's whole
    /// workflow graph. A canonical MTP proposer is excluded from that count
    /// because the speculative driver, not the workflow interpreter, executes
    /// it.
    ///
    /// It does not re-derive that shape. `contracted_single_decoder` is layer 2
    /// of the one classification in `nxrt-metadata`: layer 1 (this
    /// workflow executes exactly one ONNX graph and that graph's declared roles
    /// make it a decoder) *plus* the contract naming the step. Asking the same
    /// helper the metadata, CLI and server layers ask is what makes "the loader
    /// routed a package the metadata layer does not call a single decoder"
    /// unrepresentable rather than merely unobserved.
    ///
    /// A package it cannot cover loses nothing: the same interpreter executes
    /// the same declared workflow, invoking each component from the artifact
    /// the package names. There is no second generation path either way — only
    /// a faster executor for one declared step, when that step is one this
    /// runtime registered an executor for.
    pub(super) fn decode_core_covers(
        workflow: &nxrt_metadata::WorkflowSpec,
        speculative: Option<&nxrt_metadata::SpeculativeContract>,
    ) -> bool {
        if nxrt_metadata::classify_workflow(workflow)
            .contracted_single_decoder()
            .is_some()
        {
            return true;
        }
        let Some(speculative) = speculative else {
            return false;
        };
        if !matches!(
            speculative.proposal_execution,
            nxrt_metadata::SpeculativeProposalExecution::Mtp { .. }
        ) {
            return false;
        }

        let mut target_workflow = workflow.clone();
        if target_workflow
            .components
            .remove(&speculative.proposer)
            .is_none()
        {
            return false;
        }
        nxrt_metadata::classify_workflow(&target_workflow).contracted_single_decoder()
            == Some(speculative.target.as_str())
    }

    /// Freeze the immutable resources needed by additional ORT workers.
    ///
    /// The engine remains on its owner thread. The returned factory contains
    /// only `Arc`-owned immutable ORT resources plus cloned configuration and
    /// metadata, and constructs all mutable state on the worker that will own it.
    pub fn ort_worker_factory(
        &self,
        model_directory: ModelDirectory,
        config: EngineConfig,
    ) -> Result<OrtEngineWorkerFactory, OrtSessionWorkerLoadError> {
        if self.decode_backend != EngineDecodeBackend::Ort {
            return Err(OrtSessionWorkerLoadError::Backend {
                backend: self.decode_backend,
            });
        }
        if !self.holds_decode_core() {
            return Err(OrtSessionWorkerLoadError::CompositeWorkflow);
        }
        if self.draft.is_some()
            || self.ort_mtp.is_some()
            || self.eagle3.is_some()
            || !matches!(self.speculative_mode, SpeculativeMode::None)
            || self.speculative_contract().is_some()
            || config.draft_model.is_some()
            || !matches!(config.speculative_mode, SpeculativeMode::None)
        {
            return Err(OrtSessionWorkerLoadError::Speculative);
        }
        if !matches!(&config.kv_connector.backend, KvConnectorBackend::Null) {
            return Err(OrtSessionWorkerLoadError::ExternalKvConnector);
        }
        let session = self
            .session
            .as_ref()
            .ok_or(OrtSessionWorkerLoadError::MissingSession)?;
        if let Some(reason) = session.concurrent_run_support().reason() {
            return Err(OrtSessionWorkerLoadError::ConcurrentRunUnsupported {
                reason: reason.to_string(),
            });
        }
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or(OrtSessionWorkerLoadError::MissingTokenizer)?;
        let environment = self
            ._environment
            .as_ref()
            .ok_or(OrtSessionWorkerLoadError::MissingEnvironment)?;
        let workflow = self
            .metadata
            .pipeline
            .as_ref()
            .map(|pipeline| pipeline.workflow.clone())
            .expect("a loaded decode core has a declared workflow");
        let hosted_directory = nxrt_model_io::PipelineModelDirectory {
            root: model_directory.root.clone(),
            metadata_path: model_directory.metadata_path.clone(),
            spec: nxrt_metadata::PipelineSpec {
                additional_workflows: self
                    .metadata
                    .pipeline
                    .as_ref()
                    .expect("declared pipeline")
                    .additional_workflows
                    .clone(),
                workflow,
            },
            adapters: None,
            metadata: Some(self.metadata.clone()),
            preprocessing: None,
            model_paths: std::collections::BTreeMap::from([(
                nxrt_metadata::decoder_workflow::DECODER_COMPONENT.to_string(),
                model_directory.model_path.clone(),
            )]),
            tokenizer_assets: nxrt_model_io::PipelineTokenizerAssets {
                shared: Some(model_directory.tokenizer_asset),
                per_component: std::collections::BTreeMap::new(),
            },
        };
        Ok(OrtEngineWorkerFactory {
            config,
            metadata: self.metadata.clone(),
            metadata_hints: self.metadata_hints.clone(),
            kv_model: self.kv_model.clone(),
            decode_path: self.decode_path.clone(),
            memory_strategy_plan: self.memory_strategy_plan.clone(),
            workflow: self.workflow.hosted_worker_factory(hosted_directory),
            tokenizer: Arc::clone(tokenizer),
            memory_authority: self.governor.memory().clone(),
            process_memory_manager: self.governor.process_memory_manager(),
            #[cfg(feature = "native-backend")]
            host_sources: self.governor.host_sources(),
            shared_memory_plan: self.governor.plan_keepalive(),
            fim_config: self.fim_config.clone(),
            num_speculative_tokens: self.num_speculative_tokens,
            session_environment: SessionEnvironment {
                session: Arc::clone(session),
                environment: Arc::clone(environment),
            },
        })
    }

    /// Whether the decode core covers the workflow the package declares.
    ///
    /// Nothing is synthesized: a package from before the workflow existed is
    /// refused rather than repaired, because inventing one at load would mean
    /// the package on disk says one thing and the runtime executes another.
    pub(crate) fn decode_core_covers_declared_workflow(
        model_dir: &Path,
        backend: EngineDecodeBackend,
        selection: &nxrt_ort::ModelPackageSelection,
        limits: &nxrt_loader::OnnxLoadLimits,
    ) -> anyhow::Result<bool> {
        // File framing/recipe admission belongs to the shared preparation
        // front door, before ordinary package/workflow discovery.
        if model_dir.is_file() {
            return Ok(true);
        }
        let selected = ModelDirectory::package_metadata(model_dir, selection)
            .context("resolve selected package metadata before workflow admission")?;
        // Package workflow metadata is authoritative; loading never synthesizes
        // a workflow or imports a foreign configuration.
        if selected
            .as_ref()
            .is_some_and(|directory| directory.metadata_path.is_some())
            || nxrt_metadata::find_metadata_path(model_dir).is_some()
        {
            let mut capability_error = None;
            let directory =
                match nxrt_model_io::PipelineModelDirectory::load_with_metadata_preflight_and_selection(
                    model_dir, selection,
                    |metadata| {
                        crate::pipeline::WorkflowExecutionAdmission::from_metadata(
                            metadata, backend,
                        )
                        .require_supported()
                        .map_err(|error| {
                            capability_error = Some(error.clone());
                            nxrt_model_io::ModelIoError::InvalidArgument(error.to_string())
                        })
                    },
                limits) {
                    Ok(directory) => directory,
                    Err(_) if capability_error.is_some() => {
                        return Err(capability_error.expect("guarded by is_some").into());
                    }
                    Err(error) => return Err(anyhow::anyhow!("{error}")),
                };
            let workflow = directory.spec.workflow;
            let decode_core_covers = Self::decode_core_covers(
                &workflow,
                directory
                    .metadata
                    .as_ref()
                    .and_then(|metadata| metadata.speculative.as_ref()),
            );
            return Ok(decode_core_covers);
        }
        anyhow::bail!(
            "model package '{}' has no native inference metadata; provide inference_metadata.yaml, .yml or .json declaring the actual pipeline.workflow before loading the Engine",
            model_dir.display()
        )
    }

    /// Adopt the package's declared workflow as the one this runtime executes.
    ///
    /// Nothing is synthesized and nothing is written back: this is the document
    /// the package ships, and it is what the interpreter walks. The runtime
    /// built here holds no ORT session for the decoder — the decode core beside
    /// it already owns that graph, its paged KV and its device fast paths, and
    /// supplies it as the executor registered for the decode contract.
    pub(crate) fn hosted_workflow_runtime(
        model_directory: &ModelDirectory,
        metadata: &InferenceMetadata,
        decode_backend: EngineDecodeBackend,
        memory_strategy_plan: &MemoryStrategyPlan,
        governor: &EngineResourceGovernor,
        limits: &nxrt_loader::OnnxLoadLimits,
    ) -> anyhow::Result<Box<crate::pipeline::WorkflowRuntime>> {
        let workflow = metadata
            .pipeline
            .as_ref()
            .map(|pipeline| pipeline.workflow.clone())
            .context(
                "this package declares no pipeline.workflow, so there is no workflow to execute",
            )?;
        crate::pipeline::validate_generation_workflow(&workflow)?;
        let spec = nxrt_metadata::PipelineSpec {
            additional_workflows: metadata
                .pipeline
                .as_ref()
                .expect("declared pipeline")
                .additional_workflows
                .clone(),
            workflow: workflow.clone(),
        };
        let directory = nxrt_model_io::PipelineModelDirectory {
            root: model_directory.root.clone(),
            metadata_path: model_directory.metadata_path.clone(),
            spec,
            adapters: None,
            metadata: Some(metadata.clone()),
            preprocessing: None,
            model_paths: std::collections::BTreeMap::from([(
                nxrt_metadata::decoder_workflow::DECODER_COMPONENT.to_string(),
                model_directory.model_path.clone(),
            )]),
            tokenizer_assets: nxrt_model_io::PipelineTokenizerAssets {
                shared: Some(model_directory.tokenizer_asset.clone()),
                per_component: std::collections::BTreeMap::new(),
            },
        };
        // The decode core owns the package's tokenizer; handing this runtime a
        // second copy would decode the same ids through a different object.
        let session_options = session_options_with_load_limits(*limits);
        let models = nxrt_ort::PipelineModels::hosted(directory, session_options, None);
        Ok(Box::new(crate::pipeline::WorkflowRuntime::hosted(
            model_directory.root.clone(),
            workflow,
            decode_backend,
            memory_strategy_plan.clone(),
            models,
            metadata.speculative.clone(),
            crate::ProcessorAllocationScope::external_host(
                std::sync::Arc::new(governor.memory().clone()),
                &governor.process_memory_manager(),
            )?,
        )?))
    }

    /// Load a package from a directory.
    ///
    /// One entry point, one representation. Every package declares
    /// `pipeline.workflow` and every package executes it through the
    /// interpreter; what this decides is only whether the decode core is the
    /// executor for the package's declared decode step, which is a question
    /// about the contract that step names.
    pub fn from_dir(model_dir: &Path, config: EngineConfig) -> anyhow::Result<Self> {
        Self::from_directory_entry(model_dir, config, SessionOptions::default(), false, None)
    }
    pub fn from_dir_with_memory_authority_provider(
        model_dir: &Path,
        config: EngineConfig,
        provider: Arc<dyn MemoryAuthorityProvider>,
    ) -> anyhow::Result<Self> {
        Self::from_directory_entry(
            model_dir,
            config,
            SessionOptions::default(),
            false,
            Some(provider),
        )
    }
    pub fn from_dir_with_session_options(
        model_dir: &Path,
        config: EngineConfig,
        session_options: SessionOptions,
    ) -> anyhow::Result<Self> {
        Self::from_directory_entry(model_dir, config, session_options, true, None)
    }
    /// Decide whole-core, component-hosted and interpreted routes once for every
    /// directory front door. Composite remains Composite throughout.
    fn from_directory_entry(
        model_dir: &Path,
        config: EngineConfig,
        session_options: SessionOptions,
        programmatic: bool,
        provider: Option<SharedMemoryAuthorityProvider>,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !model_dir.is_dir() || !config.gguf_import.has_source_configs(),
            "model directory {} has no GGUF source configuration consumer; remove --hf-config/--gguf-source-config or select an original GGUF instead of an authored package",
            model_dir.display()
        );
        let config = admit_startup_lora_backend(admit_native_only_device_backend(config)?)?;
        let selection = package_selection_from_session_options(
            &session_options,
            config.package_variant.as_deref(),
        );
        #[cfg(feature = "native-backend")]
        if model_dir.is_dir()
            && let Some(product) = crate::pipeline::PreparedFileWorkflow::resolve(
                model_dir,
                &config,
                &session_options,
                &selection,
            )?
        {
            let prepared = PreparedModel::from_file_workflow(
                model_dir,
                product,
                provider.as_ref(),
                crate::ModelLoadControl::uncancelled(),
            )?;
            return Self::from_prepared_impl(
                prepared,
                config,
                session_options,
                programmatic,
                provider,
                #[cfg(feature = "native-backend")]
                None,
                #[cfg(feature = "native-backend")]
                None,
            )
            .map(|engine| *engine);
        }
        if !Self::decode_core_covers_declared_workflow(
            model_dir,
            config.decode_backend,
            &selection,
            &config.onnx_load_limits,
        )? {
            return Self::from_interpreted_dir(model_dir, config, session_options, provider)
                .map(|engine| *engine);
        }
        Self::from_dir_impl(model_dir, config, session_options, programmatic, provider)
    }

    /// Load a package whose every declared component the interpreter invokes
    /// from its own artifact.
    #[inline(never)]
    fn from_interpreted_dir(
        model_dir: &Path,
        config: EngineConfig,
        session_options: SessionOptions,
        provider: Option<Arc<dyn MemoryAuthorityProvider>>,
    ) -> anyhow::Result<Box<Self>> {
        #[cfg(feature = "native-backend")]
        anyhow::ensure!(
            config.native_shared_kv_axes.is_none(),
            "shared KV package load requires a workflow with a hosted native decoder step"
        );
        #[cfg(feature = "native-backend")]
        anyhow::ensure!(
            config.host_placement.is_none()
                && config.host_prefill.is_none()
                && config.fixed_pipeline.is_none(),
            "Host placement requires a Native decoder. Disable the placement for interpreted workflows"
        );
        let mut session_options = session_options;
        session_options.onnx_load_limits = config.onnx_load_limits;
        admit_stateful_ngram_backend(&config.speculative_mode, false)?;
        anyhow::ensure!(
            config.native_state_files != crate::NativeStateFilePolicy::Required
                || config.decode_backend != EngineDecodeBackend::Ort,
            "native_state_files=Required needs complete Native CPU workflow participants; select backend=native rather than the ORT testing reference"
        );

        #[cfg(feature = "workflow-test-support")]
        let workflow_selection_test_gate = config.__test_hooks.workflow_selection_test_gate.clone();
        let context_limit = config.context_limit;
        let (runtime, governor) = match provider {
            Some(provider) => {
                crate::pipeline::WorkflowRuntime::from_dir_with_session_options_and_memory_authority_provider(
                    model_dir,
                    config,
                    session_options,
                    provider,
                )?
            }
            None => crate::pipeline::WorkflowRuntime::from_dir_with_session_options(
                model_dir,
                config,
                session_options,
            )?,
        };
        let engine = Self::from_workflow(runtime, governor, context_limit)?;
        #[cfg(feature = "workflow-test-support")]
        let engine = {
            let mut engine = engine;
            engine.workflow_selection_test_gate = workflow_selection_test_gate;
            engine
        };
        Ok(engine)
    }

    /// Prepare once against the final Host/process authority. Returned opaque
    /// capabilities can be shared by Server owner threads and worker factories.
    pub fn prepare_model_source(
        source: &Path,
        config: &EngineConfig,
        provider: Option<SharedMemoryAuthorityProvider>,
        control: crate::ModelLoadControl,
    ) -> anyhow::Result<Arc<PreparedModel>> {
        let session_options = session_options_with_load_limits(config.onnx_load_limits);
        let selection = package_selection_from_session_options(
            &session_options,
            config.package_variant.as_deref(),
        );
        PreparedModel::resolve(
            source,
            config,
            &session_options,
            &selection,
            provider.as_ref(),
            control,
        )
    }

    /// Prepare an explicit complete GGUF role. No alternate model path is accepted.
    pub fn prepare_gguf_source(
        source: &nxrt_model_io::gguf_source::GgufSourceSelection,
        config: &EngineConfig,
        provider: Option<SharedMemoryAuthorityProvider>,
        control: crate::ModelLoadControl,
    ) -> anyhow::Result<Arc<PreparedModel>> {
        let options = session_options_with_load_limits(config.onnx_load_limits);
        PreparedModel::resolve_gguf(source, config, &options, provider.as_ref(), control)
    }

    pub fn from_prepared(
        prepared: Arc<PreparedModel>,
        config: EngineConfig,
    ) -> anyhow::Result<Self> {
        Self::from_prepared_impl(
            prepared,
            config,
            SessionOptions::default(),
            false,
            None,
            #[cfg(feature = "native-backend")]
            None,
            #[cfg(feature = "native-backend")]
            None,
        )
        .map(|engine| *engine)
    }

    pub fn from_prepared_with_memory_authority_provider(
        prepared: Arc<PreparedModel>,
        config: EngineConfig,
        provider: SharedMemoryAuthorityProvider,
    ) -> anyhow::Result<Self> {
        Self::from_prepared_impl(
            prepared,
            config,
            SessionOptions::default(),
            false,
            Some(provider),
            #[cfg(feature = "native-backend")]
            None,
            #[cfg(feature = "native-backend")]
            None,
        )
        .map(|engine| *engine)
    }

    fn from_dir_impl(
        model_dir: &Path,
        config: EngineConfig,
        session_options: SessionOptions,
        session_options_are_programmatic: bool,
        authority_provider: Option<SharedMemoryAuthorityProvider>,
    ) -> anyhow::Result<Self> {
        let selection = package_selection_from_session_options(
            &session_options,
            config.package_variant.as_deref(),
        );
        let prepared = PreparedModel::resolve(
            model_dir,
            &config,
            &session_options,
            &selection,
            authority_provider.as_ref(),
            crate::ModelLoadControl::uncancelled(),
        )?;
        Self::from_prepared_impl(
            prepared,
            config,
            session_options,
            session_options_are_programmatic,
            authority_provider,
            #[cfg(feature = "native-backend")]
            None,
            #[cfg(feature = "native-backend")]
            None,
        )
        .map(|engine| *engine)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn from_prepared_impl(
        prepared: Arc<PreparedModel>,
        config: EngineConfig,
        session_options: SessionOptions,
        session_options_are_programmatic: bool,
        authority_provider: Option<SharedMemoryAuthorityProvider>,
        #[cfg(feature = "native-backend")] shared_cpu_derived_weights: Option<
            &nxrt_ep_cpu::CpuMemoryResources,
        >,
        #[cfg(feature = "native-backend")] shared_decoder_source: Option<
            crate::native_model_source::NativeModelSource,
        >,
    ) -> anyhow::Result<Box<Self>> {
        let config = admit_native_only_device_backend(config)?;
        prepared.validate_authority(&config, authority_provider.as_ref())?;
        #[cfg(feature = "native-backend")]
        let (config, shared_kv) = {
            let mut config = config;
            if let Some(imported) = prepared.import() {
                config.native_device = Some(imported.device.clone());
            }
            let shared_kv = if let Some(axes) = config.native_shared_kv_axes.take() {
                anyhow::ensure!(
                    !axes.is_empty()
                        && !prepared.is_imported()
                        && config.decode_backend != EngineDecodeBackend::Ort,
                    "shared KV package load requires nonempty varying axes and a file-backed Native decoder"
                );
                anyhow::ensure!(
                    config.native_decode_batch.unwrap_or(1) == 1,
                    "shared KV package load currently requires native_decode_batch=1"
                );
                config.native_decode_batch = Some(1);
                let device =
                    resolve_native_decode_device(config.native_device.clone(), &session_options)?;
                device.require_retained_state_support()?;
                let mut initial_device = device.clone();
                let crate::NativeDecodeDevice::Plugin {
                    require_full_graph: true,
                    dimension_overrides,
                    ..
                } = &mut initial_device
                else {
                    anyhow::bail!(
                        "shared KV package load requires a native plugin with require_full_graph=true"
                    );
                };
                // The initial executor validates one empty-prefix profile. All
                // generation requests obtain their own exact runtime profiles.
                dimension_overrides.retain(|(port, axis, _)| {
                    !axes
                        .iter()
                        .any(|(varying, index, _)| port == varying && axis == index)
                });
                dimension_overrides
                    .extend(axes.iter().map(|(port, axis, extent)| {
                        (port.clone(), *axis, extent.resolve(1, 0, 1))
                    }));
                config.native_device = Some(initial_device);
                config.decode_backend = EngineDecodeBackend::Native;
                Some((device, axes, config.native_shared_kv_profile_cache))
            } else {
                None
            };
            (config, shared_kv)
        };
        prepared.checkpoint(crate::ModelLoadPhase::LoadSession)?;
        #[cfg(feature = "native-backend")]
        if let Some((imported, product)) = prepared.import().and_then(|imported| {
            imported
                .paired_workflow
                .as_ref()
                .filter(|product| !product.uses_hosted_decoder())
                .map(|product| (imported, product))
        }) {
            let (workflow, governor) = crate::pipeline::WorkflowRuntime::interpreted_prepared(
                product,
                &config,
                imported.device.clone(),
                authority_provider.as_ref(),
                imported.planning.clone(),
            )?;
            let mut engine = Self::from_workflow(workflow, governor, config.context_limit)?;
            #[cfg(feature = "workflow-test-support")]
            {
                engine.workflow_selection_test_gate =
                    config.__test_hooks.workflow_selection_test_gate;
            }
            engine._prepared_model = Some(Arc::clone(&prepared));
            prepared.checkpoint(crate::ModelLoadPhase::PublishModel)?;
            return Ok(engine);
        }
        let selection = package_selection_from_session_options(
            &session_options,
            config.package_variant.as_deref(),
        );
        #[cfg(feature = "native-backend")]
        if let Some(product) = prepared.hosted_workflow() {
            product.hosted_decoder()?;
            anyhow::ensure!(
                prepared
                    .inference_metadata()
                    .and_then(|metadata| metadata.decoder_io())
                    .is_some(),
                "prepared hosted decoder has no resolved role-derived ABI; declare its sequence/logits/state ports before loading the Native executor"
            );
        }
        let component_hosted = {
            #[cfg(feature = "native-backend")]
            {
                prepared.hosted_workflow().is_some()
            }
            #[cfg(not(feature = "native-backend"))]
            {
                false
            }
        };
        let interpreted = if prepared.is_imported() || component_hosted {
            false
        } else {
            !Self::decode_core_covers_declared_workflow(
                prepared.original_source(),
                config.decode_backend,
                &selection,
                &config.onnx_load_limits,
            )?
        };
        #[cfg(feature = "native-backend")]
        anyhow::ensure!(
            !interpreted || shared_kv.is_none(),
            "shared KV package load requires a workflow with a hosted native decoder step"
        );
        // Keep the Engine boxed across internal construction frames so debug
        // and coverage builds do not retain multiple unboxed Engine return
        // slots on the stack during Native session construction.
        let result = if interpreted {
            Self::from_interpreted_dir(
                prepared.original_source(),
                config,
                session_options,
                authority_provider,
            )
        } else {
            Self::from_prepared_inner(
                Arc::clone(&prepared),
                config,
                session_options,
                session_options_are_programmatic,
                authority_provider,
                #[cfg(feature = "native-backend")]
                shared_cpu_derived_weights,
                #[cfg(feature = "native-backend")]
                shared_decoder_source,
            )
        };
        match result {
            Ok(mut engine) => {
                engine._prepared_model = Some(Arc::clone(&prepared));
                #[cfg(feature = "native-backend")]
                if let Some((device, axes, cache)) = shared_kv {
                    let abi = engine.metadata.decoder_io().cloned().context(
                        "shared KV package load needs the workflow's declared decoder ports and KV state roles",
                    )?;
                    engine
                        .configure_plugin_shared_kv(device, abi, axes, cache)
                        .context("configure shared KV for the loaded native decoder")?;
                }
                if let Err(cause) = prepared.checkpoint(crate::ModelLoadPhase::PublishModel) {
                    // Session consumers must retire before the final source /
                    // cache owner can report a failed cleanup or release Disk.
                    drop(engine);
                    return Err(cause);
                }
                Ok(engine)
            }
            Err(cause) => Err(cause),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn from_prepared_inner(
        prepared: Arc<PreparedModel>,
        mut config: EngineConfig,
        mut session_options: SessionOptions,
        session_options_are_programmatic: bool,
        authority_provider: Option<SharedMemoryAuthorityProvider>,
        #[cfg(feature = "native-backend")] shared_cpu_derived_weights: Option<
            &nxrt_ep_cpu::CpuMemoryResources,
        >,
        #[cfg(feature = "native-backend")] shared_decoder_source: Option<
            crate::native_model_source::NativeModelSource,
        >,
    ) -> anyhow::Result<Box<Self>> {
        session_options.onnx_load_limits = config.onnx_load_limits;
        let model_directory = prepared.model_directory().clone();
        let operator_vram_limit = config.limits.vram_limit;
        let metadata_hints = prepared.metadata_hints(&config.onnx_load_limits)?;
        report_metadata_hint_warnings(&metadata_hints);
        if metadata_hints.has_errors() {
            anyhow::bail!(
                "ONNX model metadata contains conflicting forced placement hints; remove one of the contradictory onnx_runtime.device declarations"
            );
        }
        apply_model_memory_hints(&mut config, &metadata_hints)?;
        // A shared production authority is process policy. Model metadata may
        // advise placement inside that policy, but must never establish or
        // lower the device ceiling (especially when the operator selected
        // Auto). Standalone engines keep the historical metadata behavior.
        if authority_provider.is_some() {
            config.limits.vram_limit = operator_vram_limit;
        }
        apply_model_placement_hints(
            &mut session_options,
            &metadata_hints,
            session_options_are_programmatic,
        )?;
        let metadata = {
            #[cfg(feature = "native-backend")]
            if let Some(metadata) = prepared.inference_metadata() {
                metadata.clone()
            } else {
                load_inference_metadata(&model_directory)?
            }
            #[cfg(not(feature = "native-backend"))]
            {
                load_inference_metadata(&model_directory)?
            }
        };
        let decode_backend = {
            let _span = nxrt_ort::prof_span!("engine.resolve_decode_backend");
            if prepared.is_imported() {
                EngineDecodeBackend::Native
            } else {
                resolve_decode_backend(
                    &model_directory.model_path,
                    config.decode_backend,
                    !metadata.graph_weights.is_empty(),
                    &config.onnx_load_limits,
                )?
            }
        };
        anyhow::ensure!(
            config.startup_lora.is_empty() || decode_backend == EngineDecodeBackend::Native,
            "--lora/--lora-scaled startup registration requires the Native CPU low-rank target capability; explicitly select backend=native and device=cpu rather than silently using ORT"
        );
        admit_stateful_ngram_backend(
            &config.speculative_mode,
            decode_backend == EngineDecodeBackend::Native,
        )?;
        #[cfg(feature = "native-backend")]
        if config.host_placement.is_some()
            || config.host_prefill.is_some()
            || config.fixed_pipeline.is_some()
        {
            anyhow::ensure!(
                decode_backend == EngineDecodeBackend::Native
                    && config.native_state_files == crate::NativeStateFilePolicy::Disabled,
                "Host placement requires the Native backend with state files disabled to isolate mixed-precision KV"
            );
        }
        let requests_gguf_sidecar_pool = matches!(
            config.speculative_mode,
            SpeculativeMode::GgufMtp { .. }
                | SpeculativeMode::DFlash2 { .. }
                | SpeculativeMode::Dmtp { .. }
                | SpeculativeMode::GgufEagle3 { .. }
        ) || config.speculative_pool.mtp_sidecar.is_some()
            || config.speculative_pool.dflash_sidecar.is_some()
            || config.speculative_pool.eagle3_sidecar.is_some();
        anyhow::ensure!(
            !requests_gguf_sidecar_pool || decode_backend == EngineDecodeBackend::Native,
            "GGUF speculative sidecars (mtp/dflash2/dmtp/eagle3) require the Native backend; select backend=native rather than ORT"
        );
        anyhow::ensure!(
            config.native_state_files != crate::NativeStateFilePolicy::Required
                || decode_backend == EngineDecodeBackend::Native,
            "native_state_files=Required requires backend=native; disable state files for the ORT reference/testing backend"
        );
        if decode_backend == EngineDecodeBackend::Native {
            #[cfg(feature = "native-backend")]
            {
                let native_device =
                    resolve_native_decode_device(config.native_device.clone(), &session_options)?;
                // An imported GGUF retains original keyed mappings under its
                // admitted Host authority for unscoped plugins, while devices
                // with dedicated Device-tier VRAM authority retain that domain
                // (`planning.local` still governs Host-side mapped bytes).
                let domain = if prepared.is_imported() {
                    imported_native_device_domain(&native_device)
                } else {
                    native_device_domain(&native_device)
                };
                validate_shared_authority_limit(
                    authority_provider.as_ref(),
                    &domain,
                    config.limits.vram_limit,
                )?;
                let startup_lora = !config.startup_lora.is_empty();
                let result = Self::from_native_model_directory(
                    model_directory,
                    config,
                    metadata_hints,
                    metadata,
                    native_device,
                    NativeLoadAuthority {
                        provider: authority_provider.as_ref(),
                        domain: &domain,
                        shared_cpu_derived_weights,
                        shared_decoder_source,
                    },
                    &prepared,
                );
                return if startup_lora {
                    result.context("load explicit startup LoRA files on the proved Native CPU decoder; repair the named source/target or memory policy before retrying")
                } else if prepared.is_imported() {
                    result.context("load the admitted direct GGUF product on its selected Native placement; repair the named graph contract, source tensor or Native resource limit rather than selecting ORT, which does not execute this product")
                } else {
                    augment_backend_error(result, EngineDecodeBackend::Native)
                };
            }
            #[cfg(not(feature = "native-backend"))]
            {
                return augment_backend_error(
                    Self::from_native_model_directory(
                        model_directory,
                        config,
                        metadata_hints,
                        metadata,
                    ),
                    EngineDecodeBackend::Native,
                );
            }
        }
        Self::from_ort_model_directory(
            model_directory,
            config,
            session_options,
            metadata_hints,
            metadata,
            authority_provider,
        )
    }

    // Backend-specific construction lives in separate frames: Native owners
    // must not reserve ORT session/Engine temporaries for a branch never run.
    #[inline(never)]
    fn from_ort_model_directory(
        model_directory: ModelDirectory,
        config: EngineConfig,
        mut session_options: SessionOptions,
        metadata_hints: MetadataHints,
        metadata: InferenceMetadata,
        authority_provider: Option<SharedMemoryAuthorityProvider>,
    ) -> anyhow::Result<Box<Self>> {
        // Required package semantics are known without loading an executor.
        // Reject unsupported contracts before inspecting graph resources or
        // initializing ORT, so a missing runtime cannot mask this refusal.
        admit_inference_metadata(&metadata)?;
        let decode_backend = EngineDecodeBackend::Ort;
        let domain = session_device_domain(&session_options)?;
        validate_shared_authority_limit(
            authority_provider.as_ref(),
            &domain,
            config.limits.vram_limit,
        )?;
        let decoder_abi = metadata.decoder_io();
        let kv_inputs = decoder_abi
            .and_then(|abi| abi.kv_inputs.clone())
            .unwrap_or_default();
        let kv_outputs = decoder_abi
            .and_then(|abi| abi.kv_outputs.clone())
            .unwrap_or_default();
        let graph_io = nxrt_model_io::graph_io_from_model_path_for_kv_pairs(
            &model_directory.model_path,
            &kv_inputs,
            &kv_outputs,
            &config.onnx_load_limits,
        )
        .map_err(|e| anyhow::anyhow!("Failed to read decoder graph I/O for KV geometry: {e}"))?;
        let kv_model = infer_kv_model_info(
            &graph_io,
            decoder_abi,
            config.page_size,
            config.kv_cache_dtype,
        )?;
        let plan_kv_config = match kv_model.as_ref() {
            Some(kv_model) => governor_kv_config(Some(kv_model), &config)?,
            None if decoder_abi_declares_only_fixed_state(decoder_abi) => {
                governor_no_paged_kv_config(&config)?
            }
            None => governor_kv_config(None, &config)?,
        };
        let model_weight_bytes =
            device_weight_package_bytes(&model_directory.model_path, &config.onnx_load_limits)?;
        // ORT backend manages its own device memory (advisory-only governor),
        // so it has no native CUDA ordinal to resolve the VRAM fraction against.
        // The device (VRAM) capacity stays honestly `None` when it cannot be
        // measured (#947): it is reported verbatim as `resolved_device_budget`
        // and never borrows the host tier. The residency verdict is a separate
        // fact, sized against the physical hot tier the weights actually occupy
        // -- the measured VRAM budget when a device is queryable, else the
        // measured host-RAM ceiling -- so a fitting model reads `FullResident`
        // instead of `Unknown` without fabricating a device number.
        let resolved_vram_bytes = resolve_vram_limit_bytes(&config.limits, None)?;
        let residency_ceiling_bytes = resolve_memory_strategy_hot_tier_bytes(&config.limits, None)?;
        let graph_memory =
            analyze_model_memory(&model_directory.model_path, &config.onnx_load_limits)?;
        let minimum_useful_weight_budget_bytes = graph_memory
            .per_layer_weight_bytes
            .iter()
            .map(|layer| layer.bytes)
            .max()
            .unwrap_or(0);
        let memory_strategy_plan = build_memory_strategy_plan(MemoryStrategyPlanInput {
            config: &config,
            resolved_vram_bytes,
            residency_ceiling_bytes,
            model_weight_bytes,
            // ORT backend uses its own kernels, not the CPU EP MatMulNBits f32
            // decode cache, so there is no #971 expansion to account for here.
            resident_f32_cache_bytes: 0,
            kv_config: plan_kv_config,
            graph: graph_memory,
            required_device_non_weight_bytes: 0,
            minimum_useful_weight_budget_bytes,
            default_dynamic_device_budget_bytes: None,
            // ORT backend: managed no-spill VMM is not available here, so the
            // plan stays keyed on an explicit byte limit as before #755.
            inferred_policy_enabled: matches!(config.limits.vram_limit, ResourceLimit::Bytes(_)),
            managed_vmm: matches!(config.limits.vram_limit, ResourceLimit::Bytes(_)),
            overrides: MemoryStrategyOverrides::default(),
            advisory_only: true,
            // ORT backend: no managed offload happens here (advisory only), but
            // keep the platform signal consistent with the native path.
            shared_memory_weight_fallback: cfg!(windows),
            force_managed_weight_streaming: force_managed_weight_streaming_enabled(),
        });
        log_memory_strategy_plan(&memory_strategy_plan, "single_model_ort");
        fail_explicit_vram_limit_without_offload(
            &memory_strategy_plan,
            session_options
                .execution_providers
                .iter()
                .any(|provider| !provider.caps.is_host()),
        )?;

        // ORT CUDA graph capture is opt-in via ONNX_GENAI_CUDA_GRAPH (default
        // off, resolved per-EP as `ResolvedEp::graph_capture_env`): it fails with
        // unconstructed OrtValue outputs on some Foundry exports. Note that
        // requesting it is not sufficient — the decode session only captures on
        // `DecodeKvMode::SharedBuffer`, so a model on the zero-copy-rebind path
        // runs uncaptured regardless. Native whole-step capture is separate.
        configure_ort_cuda_graph(
            &mut session_options,
            &model_directory.model_path,
            &config.onnx_load_limits,
        )?;

        let environment = Arc::new({
            let _span = nxrt_ort::prof_span!("engine.ort_environment");
            Environment::new("nxrt-engine")
                .map_err(|e| anyhow::anyhow!("Failed to create ORT environment: {e}"))?
        });
        let session = Arc::new({
            let _span = nxrt_ort::prof_span!("engine.ort_session_load");
            augment_backend_error(
                Session::new(
                    &environment,
                    &model_directory.model_path,
                    session_options.clone(),
                )
                .map_err(|e| anyhow::anyhow!("Failed to load ORT session: {e}")),
                EngineDecodeBackend::Ort,
            )?
        });

        // Stage: metadata and decode-path resolution.
        let shared_kv = shared_kv_offer(
            &session,
            &metadata,
            &model_directory.model_path,
            &config.onnx_load_limits,
        )?;
        let MetadataResolution {
            metadata,
            decode_path,
        } = resolve_metadata_and_decode_path(metadata, shared_kv, session.graph_capture())?;

        let tokenizer = {
            let _span = nxrt_ort::prof_span!("engine.tokenizer_load");
            model_directory
                .tokenizer_asset
                .load()
                .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?
        };
        let fim_config =
            load_fim_config_from_model_dir(&model_directory.root, &metadata, &tokenizer)?;
        // Stage: resource governor and batch scheduler.
        let (governor, scheduler) = build_governor_and_scheduler(
            &config,
            &model_directory,
            kv_model.as_ref(),
            &decode_path,
            authority_provider.as_ref(),
            &domain,
        )?;
        // Stage: draft-model loading. Kept before KV-cache allocation to preserve
        // the original constructor's fallible-step ordering.
        let draft = load_draft_model(&config, &environment, &session_options, &governor)?;

        // Stage: runtime KV-cache allocation, granted by the governor built above.
        let kv_cache = allocate_kv_cache(&config, kv_model.as_ref(), &governor)?;

        // Stage: speculative-assistant loading. The configuration selects
        // whether an MTP optimization is wanted; every MTP graph/state/weight
        // fact comes from the package's canonical contract.
        let canonical_mtp = metadata.speculative.as_ref().is_some_and(|contract| {
            matches!(
                contract.proposal_execution,
                nxrt_metadata::SpeculativeProposalExecution::Mtp { .. }
            )
        });
        let mtp_requested = matches!(&config.speculative_mode, SpeculativeMode::Mtp(_));
        let mtp_auto_enabled = config.auto_enable_mtp
            && matches!(&config.speculative_mode, SpeculativeMode::None)
            && metadata
                .speculative
                .as_ref()
                .is_some_and(|contract| contract.distribution_preserving);
        if mtp_requested && !canonical_mtp {
            anyhow::bail!(
                "MTP was requested through runtime configuration, but this package declares no \
                 canonical MTP proposal contract. Runtime configuration controls enablement and \
                 width only; re-export `inference_metadata` with \
                 speculative.proposal_execution.kind: mtp."
            );
        }
        let (speculative_mode, resolved_mtp_config) =
            if canonical_mtp && (mtp_requested || mtp_auto_enabled) {
                let vocab_size = metadata
                    .model
                    .as_ref()
                    .and_then(|model| model.vocab_size)
                    .filter(|&value| value > 0)
                    .context(
                        "canonical MTP speculation requires model.vocab_size; declare the target \
                     vocabulary in package metadata",
                    )?;
                let resolved = ResolvedMtpConfig::from_canonical_metadata(
                    &metadata,
                    &model_directory.root,
                    vocab_size,
                    config.num_speculative_tokens,
                )?;
                (
                    SpeculativeMode::Mtp(resolved.public_config.clone()),
                    Some(resolved),
                )
            } else {
                resolve_speculative_mode(config.speculative_mode.clone(), draft.is_some())?
            };
        let mtp = load_mtp_model(
            resolved_mtp_config,
            &session,
            &environment,
            &session_options,
            &model_directory,
        )?;
        let eagle3 =
            load_eagle3_model(&speculative_mode, &session, &environment, &session_options)?;

        let connector = {
            let _span = nxrt_ort::prof_span!("engine.connector_bridge");
            build_connector_bridge(&config.kv_connector, &model_directory, kv_model.as_ref())?
        };

        // The interpreter that executes this package's declared workflow, with
        // the decode core above it as the executor for the declared decode
        // step. Built after the core so a package this runtime cannot execute
        // as declared is refused before it is handed back as loaded.
        let workflow = Self::hosted_workflow_runtime(
            &model_directory,
            &metadata,
            decode_backend,
            &memory_strategy_plan,
            &governor,
            &config.onnx_load_limits,
        )?;
        workflow.admit_named_programs()?;
        Ok(Box::new(Self {
            context_limit: config.context_limit,
            session_fork_origin: SessionForkOrigin::new(),
            workflow,
            decode_backend,
            metadata,
            metadata_hints,
            kv_cache,
            prefix_cache: PrefixCache::new(),
            kv_model,
            decode_path,
            scheduler,
            governor,
            sessions: HashMap::new(),
            workflow_sessions: HashMap::new(),
            workflow_session_ids: SharedSessionIds::new(),
            #[cfg(feature = "native-backend")]
            external_kv_request: None,
            _prepared_model: None,
            _environment: Some(environment),
            session: Some(session),
            #[cfg(feature = "native-backend")]
            native_session: None,
            #[cfg(feature = "native-backend")]
            resident_decoder_state: Default::default(),
            #[cfg(feature = "native-backend")]
            native_adapters: None,
            #[cfg(feature = "native-backend")]
            weight_placement: None,
            memory_strategy_plan,
            #[cfg(feature = "native-backend")]
            native_sessions: HashMap::new(),
            #[cfg(feature = "native-backend")]
            native_active_session: None,
            #[cfg(feature = "native-backend")]
            native_session_ids: SharedSessionIds::new(),
            #[cfg(feature = "native-backend")]
            native_access_counter: 0,
            #[cfg(feature = "native-backend")]
            native_default_session: None,
            #[cfg(feature = "native-backend")]
            native_max_sessions: config.native_max_sessions,
            #[cfg(feature = "native-backend")]
            native_recurrent_prefix_stats: RecurrentPrefixCacheStats::default(),
            #[cfg(feature = "native-backend")]
            tiered_prefix_store: None,
            #[cfg(feature = "native-backend")]
            tiered_prefix_model_hint: Vec::new(),
            draft,
            ort_mtp: mtp,
            #[cfg(feature = "native-backend")]
            native_proposer: None,
            proposer_pool: Arc::new(std::sync::Mutex::new(
                crate::speculative::pool::ProposerPool::new(),
            )),
            #[cfg(feature = "native-backend")]
            sidecar_load_context: None,
            eagle3,
            tokenizer: Some(Arc::new(tokenizer)),
            fim_config,
            num_speculative_tokens: config.num_speculative_tokens.max(1),
            speculative_mode,
            #[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
            native_stream_test_gate: config.__test_hooks.native_stream_test_gate.clone(),
            #[cfg(feature = "workflow-test-support")]
            workflow_selection_test_gate: config.__test_hooks.workflow_selection_test_gate.clone(),
            last_speculative_stats: SpeculativeStats::default(),
            connector,
            _shared_memory_plan: None,
        }))
    }

    #[cfg(feature = "native-backend")]
    #[inline(never)]
    fn from_native_model_directory(
        model_directory: ModelDirectory,
        config: EngineConfig,
        metadata_hints: MetadataHints,
        mut metadata: InferenceMetadata,
        native_device: crate::native_decode::NativeDecodeDevice,
        authority: NativeLoadAuthority<'_>,
        prepared: &Arc<PreparedModel>,
    ) -> anyhow::Result<Box<Self>> {
        if matches!(
            prepared.hosted_workflow(),
            Some(crate::pipeline::HostedWorkflowSource::Files(_))
        ) {
            anyhow::ensure!(
                native_device == crate::NativeDecodeDevice::Cpu,
                "original hosted workflow was prepared for Native CPU, but actual load selected {native_device:?}; retain CPU placement or prepare another supported source"
            );
        }
        let NativeLoadAuthority {
            provider: authority_provider,
            domain: authority_domain,
            shared_cpu_derived_weights,
            shared_decoder_source,
        } = authority;
        anyhow::ensure!(
            !matches!(config.speculative_mode, SpeculativeMode::DraftModel)
                || config.draft_model.is_some(),
            "Native DraftModel requires draft_model to name an independent decoder package; configure its actual model directory before requesting Draft speculation"
        );
        anyhow::ensure!(
            config.draft_model.is_none()
                || !matches!(
                    config.speculative_mode,
                    SpeculativeMode::Mtp(_) | SpeculativeMode::Eagle3(_)
                ),
            "Native configuration selects both an independent draft_model and MTP; choose one actual proposer model for this Engine"
        );
        if !matches!(&config.kv_connector.backend, KvConnectorBackend::Null) {
            anyhow::bail!("native decoder backend does not yet support external KV connectors");
        }
        // Auto-derive the decoder `io` port contract from the ONNX graph when the
        // package's `inference_metadata.yaml` declares none. This engages ONLY
        // for hybrid linear-attention decoders — graphs that expose recurrent
        // `conv_state`/`recurrent_state` state pairs alongside sparse dense KV
        // (qwen3.5/3.6). Their thin sidecars declare only `grouped_query_attention`
        // and no `io` block, so the KV-geometry / Resource-Governor sizing below
        // (and the native decode step driver) have no port contract and the load
        // fails `per-layer KV page geometry is unknown`. The derivation is
        // attribute/shape-driven (via `derive_decoder_io_from_graph`), never
        // model-name-gated, and mirrors the native decode driver's own
        // `derive_fallback_io`: a declared `io` block always wins, and pure-dense
        // decoders (no recurrent state pairs) yield no derived spec and keep their
        // existing load path unchanged. See #384 and the qwen3.5-27B enablement.
        if !prepared.is_imported() {
            maybe_fill_hybrid_io_from_graph(
                &mut metadata,
                &model_directory.model_path,
                &config.onnx_load_limits,
            )?;
        }
        anyhow::ensure!(
            config.startup_lora.is_empty()
                || native_device == crate::native_decode::NativeDecodeDevice::Cpu,
            "--lora/--lora-scaled startup registration requires Native CPU, received device {native_device:?}; explicitly select --device cpu instead of an implicit device fallback"
        );
        let native_adapter_service = match prepared.hosted_workflow() {
            Some(product) => {
                // The full hosted interpreter owns every auxiliary semantic
                // extension. The core consumes only its selected graph ABI.
                let io = product.admit_hosted_decoder_io()?;
                metadata.set_derived_decoder_io(io);
                None
            }
            None => admit_native_adapter_discovery(&metadata, &native_device)?,
        };
        let scoped_startup = prepared.startup_adapter_product(config.startup_lora.len())?;
        let native_adapter_service = if config.startup_lora.is_empty() {
            native_adapter_service
        } else if let Some(product) = scoped_startup {
            Some(Arc::new(product.declaration().clone()))
        } else {
            // Unregistered files are intent, not authored/executable metadata.
            // Keep the package valid while its independent source catalogue is staged.
            Some(Arc::new(crate::pipeline::startup_lora_declaration(
                &metadata,
                config.startup_lora.len(),
            )?))
        };
        // Native MTP self-speculation seeds its draft head from a target hidden
        // output. The native decode session only records that hidden state when
        // the decode ABI names it, but the seed is declared by the MTP sidecar
        // rather than by the target's own graph contract, so it has to be
        // carried across. Install it as a *derived* ABI: the package keeps one
        // serialized representation and gains no second writable statement of
        // its own ports. An ABI that already names a hidden output wins, and a
        // directory that declares no MTP sidecar is left exactly as it was.
        if let Some(seeded) = mtp_seeded_decoder_io(&metadata) {
            metadata.set_derived_decoder_io(seeded);
        }
        let tokenizer = prepared
            .tokenizer()
            .context("load the shared prepared Native tokenizer")?;
        let fim_config = if prepared.is_imported() {
            crate::processors::fim_config_from_metadata(&metadata, &tokenizer)?
        } else {
            load_fim_config_from_model_dir(&model_directory.root, &metadata, &tokenizer)?
        };
        let kv_model = {
            let _span = nxrt_ort::prof_span!("engine.native_kv_model_info");
            let decoder_abi = metadata.decoder_io();
            let kv_inputs = decoder_abi
                .and_then(|io| io.kv_inputs.clone())
                .unwrap_or_default();
            let kv_outputs = decoder_abi
                .and_then(|io| io.kv_outputs.clone())
                .unwrap_or_default();
            let graph_io = prepared
                .native_graph_io(&kv_inputs, &kv_outputs, &config.onnx_load_limits)
                .map_err(|e| {
                    anyhow::anyhow!("Failed to read native decoder graph I/O for KV geometry: {e}")
                })?;
            infer_kv_model_info(
                &graph_io,
                decoder_abi,
                config.page_size,
                config.kv_cache_dtype,
            )
            .context("failed to infer native decoder KV geometry from model graph I/O")?
        };
        let decoder_abi = metadata.decoder_io();
        let governor_kv_config = match kv_model.as_ref() {
            Some(kv_model) => governor_native_kv_config(Some(kv_model), &config)?,
            None if decoder_abi_declares_only_fixed_state(decoder_abi) => {
                governor_no_paged_kv_config(&config)?
            }
            None => governor_kv_config(None, &config)?,
        };
        let graph_weights = match prepared.import() {
            Some(imported) => crate::keyed_weights::GraphWeightFiles::from_prepared(imported)?,
            None => {
                crate::keyed_weights::GraphWeightFiles::resolve(&model_directory.root, &metadata)?
            }
        };
        let graph_files = graph_weights.for_graph(&model_directory.model_path)?;
        let keyed_weight_files = graph_files.map_or(&[][..], |files| files.containers.as_slice());
        // CPU and explicitly scoped plugins admit original external decoder
        // backing before planning under their final Engine Host domain.
        let host_planning = if let Some(imported) = prepared.import() {
            Some(imported.planning.clone())
        } else if matches!(
            native_device,
            crate::native_decode::NativeDecodeDevice::Cpu
                | crate::native_decode::NativeDecodeDevice::HybridExperts { .. }
                | crate::native_decode::NativeDecodeDevice::Plugin {
                    plugin_host_resources: Some(_),
                    ..
                }
        ) {
            Some(
                super::governor::HostPlanningDomain::resolve(
                    &config.limits,
                    native_device.cuda_index(),
                    authority_provider,
                )
                .context("resolve Native Host domain before decoder weight planning")?,
            )
        } else {
            None
        };
        let fixed_mapping_admission = match prepared.import() {
            Some(imported) => Some(Arc::clone(&imported.mapping)),
            None => host_planning
                .as_ref()
                .map(|planning| planning.mapping_admission()),
        };
        let model_weight_bytes = match prepared.import() {
            // The original admitted file already includes every keyed region.
            // The ordinary ONNX estimator adds declared external lengths, so
            // adding that estimate would count GGUF payload storage twice.
            Some(imported) => match &imported.paired_workflow {
                Some(workflow) => workflow.source_bytes,
                None => imported.sources.iter().try_fold(0u64, |total, source| {
                    total
                        .checked_add(source.source().length())
                        .context("original GGUF source group length overflows")
                })?,
            },
            None => match prepared.hosted_workflow() {
                Some(product) => product.memory_profile(&config.onnx_load_limits)?.0,
                None => device_weight_package_bytes(
                    &model_directory.model_path,
                    &config.onnx_load_limits,
                )?,
            },
        };
        let cpu_planning = fixed_mapping_admission
            .as_ref()
            .map(|admission| {
                match prepared.import() {
                    Some(imported) => super::fixed_weights::CpuPlanningGraph::from_keyed_graph(
                        imported.graph.clone(),
                        keyed_weight_files,
                        Arc::clone(admission),
                        &config.onnx_load_limits,
                    ),
                    None => super::fixed_weights::CpuPlanningGraph::load(
                        &model_directory.model_path,
                        keyed_weight_files,
                        Arc::clone(admission),
                        &config.onnx_load_limits,
                    ),
                }
                .context("load Native CPU planning graph with pre-admitted external Host backing")
            })
            .transpose()?;
        let mut graph_memory = match &cpu_planning {
            Some(planning) => match planning.graph() {
                Ok(graph) => analyze_graph_memory(graph),
                Err(error) => GraphMemoryEvidence {
                    access_pattern: WeightAccessPattern::Unknown,
                    per_layer_weight_bytes: Vec::new(),
                    reason: format!("ONNX graph/keyed-weight analysis was unavailable: {error}"),
                },
            },
            None => analyze_model_memory_with_keyed_weights(
                &model_directory.model_path,
                keyed_weight_files,
                &config.onnx_load_limits,
            )?,
        };
        if let Some(product) = prepared.hosted_workflow() {
            graph_memory = product.memory_profile(&config.onnx_load_limits)?.1;
        }
        let minimum_useful_weight_budget_bytes = graph_memory
            .per_layer_weight_bytes
            .iter()
            .map(|layer| layer.bytes)
            .max()
            .unwrap_or(0);
        // The device (VRAM) capacity stays honestly `None` when it cannot be
        // measured (#947): it is reported verbatim as `resolved_device_budget`
        // and never borrows the host tier. The residency verdict is a separate,
        // still-knowable fact, sized against the physical hot tier the weights
        // will really occupy: the measured VRAM budget when the native load
        // targets a queryable CUDA device, else the measured host-RAM ceiling
        // the CPU-native weights actually live in. A model that plainly fits the
        // host RAM it will occupy must read `FullResident`, not `Unknown`, and no
        // device number is fabricated to make it so (an explicit `--vram-limit`
        // still resolves to `Some`; if host RAM itself is unmeasurable, the
        // residency ceiling stays `None`).
        let resolved_vram_bytes =
            resolve_vram_limit_bytes(&config.limits, native_device.cuda_index())?;
        let residency_ceiling_bytes =
            resolve_memory_strategy_hot_tier_bytes(&config.limits, native_device.cuda_index())?;
        #[cfg(feature = "native-cuda")]
        let required_device_non_weight_bytes = if matches!(
            native_device,
            crate::native_decode::NativeDecodeDevice::Cuda { .. }
        ) {
            let metadata_max_len = metadata
                .model
                .as_ref()
                .and_then(|model| model.max_sequence_length);
            let max_context = crate::native_decode::configured_cuda_kv_max_len()?
                .map(|limit| metadata_max_len.map_or(limit, |metadata| limit.min(metadata)))
                .or(metadata_max_len);
            let kv_bytes = governor_kv_config
                .bytes_per_token()
                .zip(max_context)
                .map_or(0, |(bytes, max_context)| {
                    bytes.saturating_mul(max_context as u64)
                });
            let recurrent_bytes = if let Some(imported) = prepared.import() {
                crate::native_decode::recurrent_state_bytes_from_graph(
                    &imported.graph,
                    decoder_abi,
                )?
            } else {
                let graph =
                    nxrt_loader::load_model(&model_directory.model_path, &config.onnx_load_limits)
                        .context("loading native graph for recurrent-state memory planning")?;
                crate::native_decode::recurrent_state_bytes_from_graph(&graph, decoder_abi)?
            };
            kv_bytes.saturating_add(recurrent_bytes)
        } else {
            0
        };
        #[cfg(not(feature = "native-cuda"))]
        let required_device_non_weight_bytes = 0;
        #[cfg(feature = "native-cuda")]
        let cuda_env_policy = nxrt_ep_api::offload::DeviceOffloadPolicy::from_env();
        #[cfg(feature = "native-cuda")]
        let memory_strategy_overrides = memory_strategy_overrides_from_cuda_env(cuda_env_policy);
        #[cfg(not(feature = "native-cuda"))]
        let memory_strategy_overrides = MemoryStrategyOverrides::default();
        let native_cuda_load = matches!(
            native_device,
            crate::native_decode::NativeDecodeDevice::Cuda { .. }
        );
        // #971: on the native CPU path the MatMulNBits kernel builds a resident
        // dequantised f32 weight cache for models whose quantisation takes the
        // f32 decode path. That cache is held for the whole session, so the plan
        // must account for it as real resident weight bytes. We ask the CPU EP
        // (which owns the kernel dispatch) how many extra bytes the cache costs,
        // rather than re-deriving the rule here where it would drift from the
        // kernel (#947). CUDA decode uses different kernels, so it never applies.
        //
        // #1056: the weight-transpose cache is the third such buffer. It holds
        // one full `K x N` f32/f16 copy per transposed constant weight for the
        // session (populated on all platforms by `Gemm` with `transB`, and on
        // Apple also by `MatMul`). We ask the CPU EP to predict its bytes from
        // the same graph and fold them into the resident total, so the single
        // admission verdict below governs it alongside the other two.
        let retained_bytes = cpu_weight_cache_predicted_bytes;
        let mut resident_f32_cache_bytes = if native_cuda_load {
            0
        } else if let Some(planning) = &cpu_planning {
            planning.graph().map_or(0, retained_bytes)
        } else {
            // Preserve the existing plugin/non-CPU best-effort boundary.
            match nxrt_loader::load_model(&model_directory.model_path, &config.onnx_load_limits) {
                Ok(graph) => retained_bytes(&graph),
                Err(error @ nxrt_loader::LoaderError::LoadLimit { .. }) => {
                    return Err(error.into());
                }
                Err(_) => 0,
            }
        };
        if !native_cuda_load && let Some(product) = prepared.hosted_workflow() {
            let decoder = product.hosted_decoder()?;
            match product {
                crate::pipeline::HostedWorkflowSource::Keyed(product) => {
                    for (name, model) in &product.graphs {
                        if name != decoder {
                            resident_f32_cache_bytes = resident_f32_cache_bytes
                                .checked_add(retained_bytes(&model.graph))
                                .context("prepared auxiliary cache planning overflows")?;
                        }
                    }
                }
                crate::pipeline::HostedWorkflowSource::Files(product) => {
                    // Every structured component executor has independent mutable
                    // caches, including the bound decoder sibling. Its immutable
                    // initializer store is shared with the core, never charged twice.
                    for path in product.directory.model_paths.values() {
                        let files = product.weights.for_graph(path)?;
                        let planning = super::fixed_weights::CpuPlanningGraph::load(
                            path,
                            files.map_or(&[][..], |files| files.containers.as_slice()),
                            fixed_mapping_admission
                                .as_ref()
                                .context(
                                    "CPU hosted workflow has no real source mapping admission",
                                )?
                                .clone(),
                            &config.onnx_load_limits,
                        )?;
                        let graph = planning.graph().map_err(|error|anyhow::anyhow!("plan original hosted mutable cache for '{}': {error}; correct that component source before loading",path.display()))?;
                        resident_f32_cache_bytes = resident_f32_cache_bytes
                            .checked_add(retained_bytes(graph))
                            .context("original hosted mutable cache planning overflows")?;
                    }
                }
            }
        }

        // These borrowed descriptors are planning-only. Release their actual
        // backing before final SessionBuilder opens its own admitted store.
        drop(cpu_planning);
        let explicit_vram_bytes = matches!(config.limits.vram_limit, ResourceLimit::Bytes(_));
        // Native CUDA enables the managed no-spill default with dynamic lending.
        // Other backends keep the explicit byte-limit policy.
        #[cfg(feature = "native-cuda")]
        let managed_vmm = if native_cuda_load {
            dynamic_lending_enabled()
        } else {
            explicit_vram_bytes
        };
        #[cfg(not(feature = "native-cuda"))]
        let managed_vmm = explicit_vram_bytes;
        let memory_strategy_plan = build_memory_strategy_plan(MemoryStrategyPlanInput {
            config: &config,
            resolved_vram_bytes,
            residency_ceiling_bytes,
            model_weight_bytes,
            resident_f32_cache_bytes,
            kv_config: governor_kv_config,
            graph: graph_memory,
            required_device_non_weight_bytes,
            minimum_useful_weight_budget_bytes,
            #[cfg(feature = "native-cuda")]
            default_dynamic_device_budget_bytes: Some(
                nxrt_ep_api::offload::DEFAULT_DEVICE_OFFLOAD_BUDGET_BYTES,
            ),
            #[cfg(not(feature = "native-cuda"))]
            default_dynamic_device_budget_bytes: None,
            inferred_policy_enabled: managed_vmm || explicit_vram_bytes,
            managed_vmm,
            overrides: memory_strategy_overrides,
            advisory_only: !native_cuda_load,
            // #864: on Windows/WDDM the OS shared-memory fallback pages over-budget
            // weights from host RAM over PCIe, ~30x faster than managed streaming
            // for the single-touch decode pattern. Gate the auto-disable on that
            // platform property (cfg!(windows)); on Linux there is no such fallback
            // so managed streaming stays the only over-budget path (#783).
            shared_memory_weight_fallback: cfg!(windows),
            force_managed_weight_streaming: force_managed_weight_streaming_enabled(),
        });
        log_memory_strategy_plan(&memory_strategy_plan, "single_model_native");
        // Capture the plan once for every CPU cache family it predicts, including
        // providers used by plugin/CUDA fallback. Loading a second model cannot
        // mutate this verdict; shared process byte ceilings remain shared.
        let cache_retention =
            nxrt_ep_cpu::CpuCacheRetention::new(memory_strategy_plan.f32_weight_cache_admitted);
        #[cfg(feature = "native-cuda")]
        let cuda_offload_resolution =
            cuda_offload_resolution_from_plan(&native_device, &memory_strategy_plan);
        #[cfg(feature = "native-cuda")]
        let cuda_offload_policy = cuda_offload_resolution.map(|resolution| resolution.policy);
        #[cfg(feature = "native-cuda")]
        let governed_physical_pool = uses_governed_physical_pool(
            cuda_offload_resolution,
            dynamic_lending_enabled(),
            nxrt_cuda_memory::vmm_allocator::production_physical_pool_enabled(),
        );
        #[cfg(feature = "native-cuda")]
        let weight_reservation_bytes = cuda_weight_startup_reservation(
            model_weight_bytes,
            cuda_offload_resolution,
            governed_physical_pool,
            governor_kv_config.page_size_bytes,
        );
        #[cfg(feature = "native-cuda")]
        tracing::info!(
            // The device actually resolved, not the compiled-in feature. This
            // line used to say "CUDA" on every run of a CUDA-enabled build,
            // including ones that resolved to the CPU because the model declared
            // no execution provider -- which reads as confirmation that you are
            // on the GPU when you are not (#1064).
            device = ?native_device,
            managed_no_spill = cuda_offload_resolution
                .is_some_and(|resolution| resolution.policy.managed_no_spill),
            dynamic_lending = dynamic_lending_enabled(),
            governed_physical_pool,
            weight_reservation_bytes,
            "resolved device-memory strategy before governor creation"
        );
        #[cfg(not(feature = "native-cuda"))]
        let weight_reservation_bytes = device_weight_reservation_for(
            model_weight_bytes,
            None,
            governor_kv_config.page_size_bytes,
        );
        let governor = Arc::new({
            let _span = nxrt_ort::prof_span!("engine.resource_governor");
            EngineResourceGovernor::new_with_shared_cpu_derived_weights(
                config.limits.clone(),
                config.allow_runtime_override,
                governor_kv_config,
                model_weight_bytes,
                weight_reservation_bytes,
                native_device.cuda_index(),
                authority_provider,
                Some(authority_domain),
                host_planning,
                shared_cpu_derived_weights,
            )
            .context("initialize Native Resource Governor/process admission; release Host owners or increase the configured memory budget")?
        });
        let startup_sources = if config.startup_lora.is_empty() {
            None
        } else {
            let service = native_adapter_service
                .as_deref()
                .context("startup LoRA target service was not admitted")?
                .clone();
            let cache_max_entries = config.adapter_cache_max_entries.map_or(
                crate::pipeline::DEFAULT_ADAPTER_CACHE_ENTRIES,
                std::num::NonZeroUsize::get,
            );
            let sources = crate::pipeline::register_startup_lora(
                service,
                &config.startup_lora,
                governor.memory(),
                config.startup_lora_init_without_apply,
                cache_max_entries,
            )?;
            Some(sources)
        };
        if scoped_startup.is_some() {
            // Package metadata remains a portable, package-relative document.
            // StartupSources owns canonical external files and their real roots;
            // its runtime catalogue is published by NativeAdapterRuntime below,
            // exactly as for ordinary ONNX startup registrations. Never copy
            // those external locations into the package adapters namespace.
            nxrt_metadata::validate_metadata(&metadata).map_err(|errors| {
                anyhow::anyhow!("original-source package metadata is invalid before runtime adapter publication: {}",errors.join("; "))
            })?;
        }
        let native_adapter_plan = native_adapter_service
            .map(|service| {
                crate::pipeline::NativeAdapterPlan::inspect(
                    &model_directory.root,
                    service,
                    governor.memory(),
                    startup_sources,
                )
            })
            .transpose()?;
        if let Some(plan) = &native_adapter_plan
            && let Some(imported) = prepared.import()
            && let Some(product) = &imported.adapter_product
        {
            product.validate_requested(plan.sources())?;
        }
        let mut scheduler_config = config.scheduler.clone();
        // The native pool carries no per-layer geometry, so it holds only
        // bookkeeping. Its size is a fixed bound rather than a budget
        // derivation: the table pre-creates one `Page` per slot, so deriving
        // the count from a memory budget would build hundreds of millions of
        // empty structs for storage that is never allocated.
        let native_kv_pages = BOOKKEEPING_POOL_PAGES;
        populate_scheduler_bytes_per_token(&mut scheduler_config, governor_kv_config)?;
        let connector = {
            let _span = nxrt_ort::prof_span!("engine.connector_bridge");
            build_connector_bridge(&config.kv_connector, &model_directory, kv_model.as_ref())?
        };
        let startup_trace = nxrt_ort::profile::tracing_enabled()
            .then(crate::runtime_trace::context)
            .flatten();
        let resolved_native_proposer =
            resolve_native_mtp_proposer_config(&metadata, &model_directory, &config)?;
        let requires_history_replay = resolved_native_proposer
            .as_ref()
            .is_some_and(ResolvedMtpConfig::needs_target_history_replay);
        let named_private_host = metadata.pipeline.as_ref().is_some_and(|pipeline| {
            pipeline.additional_workflows.values().any(|program| {
                program.storage_policy == nxrt_metadata::WorkflowStoragePolicy::PrivateHost
            })
        });
        if config.host_prefill.is_some() || config.fixed_pipeline.is_some() {
            anyhow::ensure!(
                config.host_prefill.is_none() || config.fixed_pipeline.is_none(),
                "select either phase placement or layer placement"
            );
            anyhow::ensure!(
                config.host_placement.is_none()
                    && config.gguf_import.fixed_attention
                    && prepared.import().is_some()
                    && matches!(&native_device, crate::NativeDecodeDevice::Plugin {
                        require_full_graph: true, dimension_overrides, ..
                    } if dimension_overrides.is_empty())
                    && native_adapter_plan.is_none()
                    && matches!(config.speculative_mode, SpeculativeMode::None)
                    && crate::config::resolve_native_decode_batch(config.native_decode_batch)? == 1,
                "split execution requires a fixed-attention import and a single strict plugin decoder without speculative decoding, dimension overrides, adapters or a second placement"
            );
        }
        let target_cpu_resources = if config.host_placement.is_some()
            || requires_history_replay
            || named_private_host
            || matches!(
                prepared.hosted_workflow(),
                Some(crate::pipeline::HostedWorkflowSource::Files(_))
            ) {
            governor.managed_cpu_memory_resources(cache_retention.clone())
                .context("bind original Host payload ownership required by host placement, historical replay, a declared private program, or hosted structured execution before loading the target")?
        } else {
            governor.cpu_memory_resources(cache_retention.clone())
        };
        let windowed_cuda = config
            .gguf_import
            .windowed_cuda_image_max_peak_kv_bytes
            .is_some();
        let (native_session, prefill_session, pipeline) = {
            let _span = nxrt_ort::prof_span!("engine.native_session_load");
            let decoder_source = shared_decoder_source.unwrap_or_else(|| prepared.native_source());
            let options = crate::native_decode::NativeDecodeLoadOptions {
                onnx_load_limits: &config.onnx_load_limits,
                state_scope: crate::ProcessorAllocationScope::external_host(
                    Arc::new(governor.memory().clone()),
                    &governor.process_memory_manager(),
                )?,
                parameter_overlay_sources: native_adapter_plan
                    .as_ref()
                    .map_or(&[], |plan| plan.sources()),
                keyed_weight_files,
                external_mapping_admission: fixed_mapping_admission.clone(),
                cpu_resources: target_cpu_resources,
                #[cfg(feature = "native-cuda")]
                cuda_offload_policy,
                #[cfg(feature = "native-cuda")]
                cuda_memory_governor: std::sync::Arc::new(governor.memory().clone()),
                #[cfg(feature = "native-cuda")]
                process_memory_manager: governor.process_memory_manager(),
                io: metadata.decoder_io(),
                metadata_max_len: metadata
                    .model
                    .as_ref()
                    .and_then(|model| model.max_sequence_length),
                key_sequence_lengths_policy: crate::decode::key_sequence_lengths_policy(&metadata),
                decode_precision: config.decode_precision,
                decode_batch: config.native_decode_batch,
            };
            let prefill = if let Some(policy) = config.host_prefill.as_ref() {
                let mut prefill_options = options.clone();
                prefill_options.cpu_resources = governor
                    .managed_cpu_memory_resources(cache_retention.clone())
                    .context("fund Host prefill from the decoder memory authority")?;
                let worker = crate::native_decode::NativeDecodeSession::load_placed(
                    decoder_source.clone(),
                    crate::NativeDecodeDevice::Cpu,
                    prefill_options,
                    Some(policy.placement.as_ref()),
                )
                .context("load the Host prefill executor")?;
                Some((worker, policy))
            } else {
                None
            };
            let pipeline = config
                .fixed_pipeline
                .as_ref()
                .map(|policy| {
                    prepared.online_pipeline(
                        policy,
                        native_device.clone(),
                        governor.managed_cpu_memory_resources(cache_retention.clone())?,
                        options.state_scope.clone(),
                    )
                })
                .transpose()?;
            let target = if windowed_cuda {
                crate::native_decode::NativeDecodeSession::load_strict_eager_cuda(
                    decoder_source,
                    native_device.clone(),
                    options,
                )
            } else {
                crate::native_decode::NativeDecodeSession::load_placed(
                    decoder_source,
                    native_device.clone(),
                    options,
                    config.host_placement.as_deref(),
                )
            }
            .context("Failed to load native decoder session")?;
            if windowed_cuda {
                anyhow::ensure!(
                    target.commits_on_demand(),
                    "disposable windowed CUDA image generation requires the governed on-demand Device allocator; enable managed CUDA memory or select the Native CPU worker"
                );
            }
            (target, prefill, pipeline)
        };
        let native_adapters = native_adapter_plan
            .map(|plan| {
                let catalogue = plan.resolve(&native_session, governor.memory())?;
                let mut runtime = crate::pipeline::NativeAdapterRuntime::new(
                    catalogue,
                    std::rc::Rc::new(governor.memory().clone()),
                );
                if let Some(max_entries) = config.adapter_cache_max_entries {
                    runtime = runtime.with_max_entries(max_entries.get());
                }
                runtime.preload_startup()?;
                Ok::<_, anyhow::Error>(runtime)
            })
            .transpose()?;
        let mut native_session = native_session;
        if config.gguf_import.fixed_attention && native_adapters.is_none() {
            native_session.fixed_prefix_identity = prepared.import().map(|import| import.identity);
        }
        native_session.fixed_pipeline = pipeline;
        native_session.prefill_load = config.prefill_load.clone();
        if let Some((mut worker, policy)) = prefill_session {
            worker.fixed_prefix_identity = native_session.fixed_prefix_identity;
            native_session.install_host_prefill(worker, policy)?;
        }
        native_session.declare_target_verification(
            metadata
                .model
                .as_ref()
                .map_or(nxrt_metadata::TargetVerification::Sequential, |model| {
                    model.target_verification
                }),
        )?;
        #[cfg(target_os = "macos")]
        native_session.configure_retained_host_kv_allocator(|| {
            governor.managed_cpu_memory_resources(cache_retention.clone())
        })?;
        if config.native_state_files != crate::NativeStateFilePolicy::Disabled {
            anyhow::ensure!(
                config.native_state_files != crate::NativeStateFilePolicy::Required
                    || native_session.supports_past_snapshots(),
                "native_state_files requires host-owned decoder state; select a host-state executor or disable Native state files"
            );
            if native_session.supports_past_snapshots() {
                native_session.state_identity = Some(
                    crate::state_identity::decoder_identity(
                        &model_directory,
                        &metadata,
                        &tokenizer,
                        config.decode_precision,
                        native_session.inference_session().graph(),
                        &graph_weights,
                        &config.onnx_load_limits,
                    )
                    .context("resolve Native state file identity at model load")?,
                );
            }
        }
        // #1362: a prefill forward's activations scale with the tokens in it, so
        // an unchunked prompt makes peak device memory a function of prompt
        // On Native CPU, default to 1024-token prefill chunks (overridable via
        // `ONNX_GENAI_CPU_PREFILL_CHUNK_SIZE`, `0` disables) so long-context
        // prompts keep intermediate activations bounded while amortizing
        // weight-streaming and per-chunk overhead.
        let effective_chunk = if native_session.inference_session().device_id().device_type
            == nxrt_ir::DeviceType::Cpu
            && !native_session.has_plugin_fused()
        {
            match std::env::var("ONNX_GENAI_CPU_PREFILL_CHUNK_SIZE") {
                Ok(raw) => raw.trim().parse::<usize>().ok().filter(|&n| n > 0),
                Err(_) => Some(1024),
            }
        } else {
            None
        };
        native_session.set_prefill_chunk_size(effective_chunk);
        #[cfg(feature = "native-cuda")]
        let cuda_offload_policy = reconcile_cuda_offload_budget_after_native_load(
            &native_session,
            metadata
                .model
                .as_ref()
                .and_then(|model| model.max_sequence_length),
            // Native CUDA load always has a measured device capacity, so the
            // resolved VRAM budget is `Some`. `unwrap_or(0)` only guards the
            // impossible unknown-device-on-CUDA case.
            governor.snapshot().resolved_limits.vram_bytes.unwrap_or(0),
            model_weight_bytes,
            cuda_offload_resolution,
        )?;
        // End the second budget.
        //
        // The execution provider is built before this governor exists, so a
        // standing pool it keeps -- the CUDA weight-residency cache -- sized
        // itself from an operator figure or a default that answered to nobody.
        // Grant the KV pool most of a card, let residency default to a fraction
        // of it, and both are individually satisfied while the device is
        // oversubscribed.
        //
        // This is only correct because the ledger's device tier is now the
        // device rather than the KV sub-budget. Charging a weights pool to a
        // tier that meant "bytes KV may have" would have taken the room out of
        // KV's allowance and counted weights twice.
        //
        // A refusal here is the point: it says the model does not fit while
        // there is still a load to fail, rather than at an allocation somewhere
        // unrelated later.
        // End the allocator double count.
        //
        // The fixed reservation covers weights *and* activations *and* runtime
        // overhead, taken before any session existed because nothing else
        // accounted for them. An allocator that commits on demand accounts for
        // the weights itself, granule by granule, as they are actually
        // allocated -- so holding a reservation for them too charges the same
        // memory twice and the tier reads high by the weight size.
        //
        // Only the weight portion is released. Activations and ONNX Runtime's
        // internal overhead do not flow through our allocator, so nothing else
        // is accounting for those and the reservation is still the only thing
        // that knows about them.
        if native_session.commits_on_demand() {
            let weights = governor.snapshot().breakdown.model_weights_bytes;
            let released = governor
                .plan()
                .release(Holder::FixedDeviceReservation, weights);
            if released > 0 {
                tracing::debug!(
                    "released {released} bytes of the fixed device reservation: the allocator \
                     commits on demand and charges the ledger for the model's weights as it \
                     maps them, so reserving for them as well counted the same memory twice"
                );
            }
        }
        // End the residency double count.
        //
        // With CUDA weight offload and the VMM arena off, the "model weights"
        // portion of the fixed reservation is the residency budget: the device
        // will hold at most that much of the package at once. The CUDA EP then
        // adopts the same budget as the residency cache lease it owns. Leaving
        // the fixed claim live while adoption calls `reserve` asks the ledger
        // for the exact bytes it already charged, producing the #704 refusal.
        //
        // Release the startup placeholder only on the CUDA offload path, where
        // the provider is about to take over the same device claim. Non-CUDA
        // providers do not hold this residency cache, and VMM has already
        // released the weight portion above because its allocator records real
        // commits instead of a standing weight budget.
        #[cfg(feature = "native-cuda")]
        if matches!(
            native_device,
            crate::native_decode::NativeDecodeDevice::Cuda { .. }
        ) && cuda_offload_policy.is_some_and(|policy| policy.enabled)
            && !native_session.commits_on_demand()
        {
            let weights = governor.snapshot().breakdown.model_weights_bytes;
            let released = governor
                .plan()
                .release_fixed_device_reservation_for_provider_pool(weights);
            if released > 0 {
                tracing::debug!(
                    "released {released} bytes of the fixed device reservation: CUDA weight \
                     offload will adopt the same bytes as the residency cache lease, so keeping \
                     both claims would double-count the cache budget"
                );
            }
        }
        let governed_pool_bytes = governor
            .plan()
            .adopt_provider_pool(&native_session, Holder::WeightResidency)
            .context(
                "the native execution provider holds a standing device pool the governor cannot \
                 grant alongside the model's other claims; lower \
                 ONNX_GENAI_WEIGHT_OFFLOAD_DEVICE_BYTES or raise the device limit",
            )?;

        if governed_pool_bytes > 0 {
            tracing::debug!(
                bytes = governed_pool_bytes,
                "native execution provider pool is now governed"
            );
        }
        let weight_placement = plan_static_weight_placement(
            native_session.inference_session(),
            config.device_policy,
            governed_pool_bytes,
        )?;
        if let Some(report) = &weight_placement {
            tracing::info!(
                device_bytes = report.device_bytes,
                host_bytes = report.host_bytes,
                "computed static weight placement plan; enforcement is not wired yet"
            );
        }
        // Charge the fixed-size recurrent state a hybrid decoder keeps --
        // `conv_state` and `recurrent_state` for the linear-attention layers.
        //
        // Unlike KV it cannot be rewound, recomputed or shared, so a sequence
        // either keeps it or ends. It was allocated and charged to nothing.
        //
        // One instance, not one per concurrent sequence: native decode runs a
        // single serialized session, and other sequences retain tokens and are
        // re-prefilled rather than each holding a live state tensor. Multiplying
        // by the scheduler's batch size would reserve up to 32x memory that is
        // never allocated, and refuse models that fit.
        //
        // The tier comes from the session, because it is a fact about the
        // running system rather than about the holder: CPU state is host memory,
        // a CUDA session's fixed-state bindings are on the device.
        //
        // Zero for a decoder with no recurrent layers, which is most of them,
        // and takes no lease.
        let (recurrent_bytes, recurrent_tier) = native_session
            .recurrent_state_reservation()
            .context("sizing the decoder's fixed recurrent state")?;
        governor
            .plan()
            .reserve_on(Holder::RecurrentState, recurrent_tier, recurrent_bytes)
            .map_err(|error| {
                anyhow::anyhow!(
                    "cannot reserve {recurrent_bytes} bytes of recurrent state on \
                     {recurrent_tier:?}: {error}; raise the limit for that tier"
                )
            })?;
        // The KV the native path actually uses. Its page table carries no
        // storage, so unlike the ONNX Runtime path nothing else leases this.
        // Sized at full context because a lease is a reservation: charging the
        // current length would admit a sequence the device cannot carry to its
        // limit and discover that mid-generation.
        let native_kv_capacity = native_session
            .cuda_kv_debug_stats()
            .map(|stats| (stats.hard_max_len, stats.max_len_source));
        let native_kv_max_context = native_kv_reservation_max_context(
            native_kv_capacity,
            metadata
                .model
                .as_ref()
                .and_then(|model| model.max_sequence_length),
        );
        match native_kv_max_context {
            Some((max_context, max_context_source)) => {
                let (native_kv_bytes, native_kv_tier) = native_session
                    .kv_reservation(max_context)
                    .context("sizing the decoder's KV tensors")?;
                if native_session.commits_on_demand() {
                    // The allocator maps physical memory as the sequence grows
                    // and charges the ledger for each granule, so the worst
                    // case is a ceiling to check rather than a claim to hold.
                    //
                    // Holding it would refuse models a short conversation never
                    // grows into -- 768 MiB per sequence on a 32K-context 0.5B
                    // model -- which on a small machine is the difference
                    // between running and not.
                    let headroom = governor.plan().available_on(native_kv_tier);
                    if native_kv_bytes > headroom {
                        tracing::warn!(
                            "one sequence at {max_context} tokens of context needs \
                             {native_kv_bytes} bytes of KV on {native_kv_tier:?} but only \
                             {headroom} bytes are free; the allocator commits on demand so this \
                             loads, and a conversation that grows into the full context will be \
                             refused a page at a time rather than at load"
                        );
                    }
                } else {
                    governor
                        .plan()
                        .reserve_on(Holder::NativeKvCache, native_kv_tier, native_kv_bytes)
                        .map_err(|error| {
                            anyhow::anyhow!(
                                "cannot reserve {native_kv_bytes} bytes of KV for one sequence at \
                                 {max_context} tokens of context on {native_kv_tier:?}: {error}; \
                                 KV max length source: {max_context_source}; raise the limit for \
                                 that tier, set ONNX_GENAI_CUDA_KV_MAX_LEN lower when supported, \
                                 or re-export the model with a shorter declared context"
                            )
                        })?;
                }
            }
            // Refusing to load would be the strict reading, but the model runs
            // fine and the only loss is that this holder is missing from the
            // ledger -- which is where it was before this existed. Warn rather
            // than reserve a guessed figure, which would be worse than a known
            // gap because it would look accounted for.
            None => tracing::warn!(
                "inference metadata declares no max_sequence_length, so the decoder's KV \
                 tensors cannot be sized and are not charged to the memory ledger; tier \
                 totals will understate device use by one sequence's KV"
            ),
        }
        #[cfg(feature = "native-cuda")]
        if native_session.supports_independent_cuda_owner() {
            native_session.attach_cuda_owner_leases(governor.plan().take_cuda_owner_leases());
        }
        // Join the runtime and its execution providers to the engine's timeline.
        // Without this their spans are recorded into a disabled context and
        // `native.session_run` exports as one opaque block.
        let trace = startup_trace.or_else(crate::runtime_trace::context);
        if let Some(trace) = trace {
            native_session.set_trace_context(trace);
        }
        // Pure Host proposal policies need no model holder. Independent Draft
        // and MTP use one typed physical owner, resolved before publication.
        let shared_kv_mode = match &config.speculative_mode {
            SpeculativeMode::PromptLookup { .. }
            | SpeculativeMode::NgramSimple(_)
            | SpeculativeMode::NgramMap(_)
            | SpeculativeMode::NgramMod(_) => config.speculative_mode.clone(),
            _ => SpeculativeMode::None,
        };
        // The declared MTP head executes through the same selected Native
        // component backend as ordinary workflow graphs.
        let mtp = load_native_mtp_proposer(
            NativeMtpPackage {
                onnx_load_limits: &config.onnx_load_limits,
                directory: &model_directory,
                graph_weights: &graph_weights,
                portable_files: native_session.state_identity.is_some(),
                file_policy: config.native_state_files,
                target: &native_session,
                mapping_admission: fixed_mapping_admission,
                target_initializers: Arc::clone(
                    native_session.inference_session().initializer_store(),
                ),
            },
            &native_device,
            || {
                Ok(crate::speculative::DraftProjection {
                    device: match native_device.cuda_index() {
                        Some(index) => crate::speculative::DraftProjectionDevice::Cuda { index },
                        None => crate::speculative::DraftProjectionDevice::Cpu,
                    },
                    cpu_resources: governor
                        .managed_cpu_memory_resources(cache_retention.clone())?,
                })
            },
            resolved_native_proposer,
        )?;
        if config.native_state_files == crate::NativeStateFilePolicy::Required
            && let Some(model) = &mtp
        {
            model
                .require_native_execution_state()
                .context("native_state_files=Required needs an admitted Native MTP provider")?;
        }
        let draft = config
            .draft_model
            .as_ref()
            .map(|path| -> anyhow::Result<_> {
                let directory = ModelDirectory::load(path).with_context(|| {
                    format!(
                        "resolve independent Native Draft package {}",
                        path.display()
                    )
                })?;
                let vocabulary = super::native_proposer::NativeDraftVocabulary::graph_size(
                    &native_session,
                    metadata.model.as_ref().and_then(|model| model.vocab_size),
                    "target",
                )?;
                let scope = crate::ProcessorAllocationScope::external_host(
                    Arc::new(governor.memory().clone()),
                    &governor.process_memory_manager(),
                )?;
                let model = super::native_proposer::NativeDraftExecutor::load_package(
                    &directory,
                    &native_session,
                    &tokenizer,
                    vocabulary,
                    &config,
                    super::native_proposer::NativeDraftLoadResources {
                        onnx_load_limits: config.onnx_load_limits,
                        cpu: governor.managed_cpu_memory_resources(cache_retention.clone())?,
                        mapping: Some(governor.mapping_admission()),
                        scope,
                        #[cfg(feature = "native-cuda")]
                        governor: Arc::new(governor.memory().clone()),
                        #[cfg(feature = "native-cuda")]
                        process: governor.process_memory_manager(),
                    },
                )?;
                Ok(Arc::new(model))
            })
            .transpose()?;
        let eagle = if let SpeculativeMode::Eagle3(eagle) = &config.speculative_mode {
            let target_output_vocabulary =
                super::native_proposer::NativeDraftVocabulary::graph_size(
                    &native_session,
                    metadata.model.as_ref().and_then(|model| model.vocab_size),
                    "EAGLE target",
                )?;
            Some(std::rc::Rc::new(
                super::native_eagle::NativeEagleExecutor::load_package(
                    eagle,
                    &mut native_session,
                    &graph_weights,
                    super::native_eagle::NativeEagleLoadResources {
                        onnx_load_limits: config.onnx_load_limits,
                        portable_files: config.native_state_files
                            != crate::NativeStateFilePolicy::Disabled,
                        target_output_vocabulary,
                        cpu: governor.managed_cpu_memory_resources(cache_retention.clone())?,
                        mapping: Some(governor.mapping_admission()),
                        scope: crate::ProcessorAllocationScope::external_host(
                            Arc::new(governor.memory().clone()),
                            &governor.process_memory_manager(),
                        )?,
                    },
                )?,
            ))
        } else {
            None
        };
        let native_proposer = match (mtp, draft, eagle) {
            (Some(model), None, None) => Some(NativeProposerModel::Mtp(Box::new(model))),
            (None, Some(model), None) => Some(NativeProposerModel::Draft(model)),
            (None, None, Some(model)) => Some(NativeProposerModel::Eagle(model)),
            (None, None, None) => None,
            _ => anyhow::bail!(
                "Native configuration resolves multiple independent proposer owners; select exactly one Draft, MTP or EAGLE model"
            ),
        };
        if config.native_state_files == crate::NativeStateFilePolicy::Required {
            super::native_proposer_state::NativeProposerState::require_portable_supported(native_proposer.as_ref()).context("native_state_files=Required needs every loaded independent proposer complete portable codec")?;
        }
        let model_mode = match &native_proposer {
            Some(NativeProposerModel::Eagle(_)) => config.speculative_mode.clone(),
            Some(NativeProposerModel::Mtp(model)) => SpeculativeMode::Mtp(model.config.clone()),
            Some(NativeProposerModel::Draft(_))
                if matches!(
                    config.speculative_mode,
                    SpeculativeMode::None | SpeculativeMode::DraftModel
                ) =>
            {
                SpeculativeMode::DraftModel
            }
            _ => SpeculativeMode::None,
        };
        let speculative_mode = match (&shared_kv_mode, &model_mode, &config.speculative_mode) {
            (
                SpeculativeMode::None,
                SpeculativeMode::None,
                mode @ (SpeculativeMode::GgufMtp { .. }
                | SpeculativeMode::DFlash2 { .. }
                | SpeculativeMode::Dmtp { .. }
                | SpeculativeMode::GgufEagle3 { .. }),
            ) => mode.clone(),
            (SpeculativeMode::None, mode, _) => mode.clone(),
            (mode, SpeculativeMode::None, _) => mode.clone(),
            _ => anyhow::bail!(
                "Native metadata resolves conflicting shared-KV and model proposal policies; select one active speculative policy"
            ),
        };
        // Native CUDA can replace its conservative startup weight reservation
        // with the provider's smaller governed residency pool during load.
        // Size the scheduler only after that handoff so its static maximum does
        // not remain pinned to the single KV page deliberately left at startup.
        let scheduler =
            Scheduler::with_byte_budget(scheduler_config, governor.byte_budget_after_native_load());

        let workflow = match prepared.hosted_workflow() {
            Some(product) => Box::new(crate::pipeline::WorkflowRuntime::hosted_prepared(
                product,
                if windowed_cuda {
                    // The CPU projector and its embedding/position producer
                    // feed the eager decoder's explicit Host input bridge.
                    crate::NativeDecodeDevice::Cpu
                } else {
                    native_device.clone()
                },
                &memory_strategy_plan,
                &governor,
                &config,
            )?),
            None => Self::hosted_workflow_runtime(
                &model_directory,
                &metadata,
                EngineDecodeBackend::Native,
                &memory_strategy_plan,
                &governor,
                &config.onnx_load_limits,
            )?,
        };
        if matches!(
            prepared.hosted_workflow(),
            Some(crate::pipeline::HostedWorkflowSource::Files(_))
        ) {
            workflow.install_structured_decoder_sibling(&native_session)?;
        }
        let trunk_gguf_sources = prepared
            .import()
            .map(|imp| imp.sources.clone())
            .unwrap_or_default();
        let trunk_supports_mtp = native_session
            .gguf_mtp_target_is_admitted()
            .context("resolve Native target verification capability for GGUF MTP")?;
        let trunk_supports_dflash2 =
            native_session.has_hidden_tap_output() && native_session.has_verify_trace_outputs();
        let trunk_tap_layers = if trunk_supports_dflash2 {
            prepared
                .import()
                .map(|imp| imp.exported_tap_layers.clone())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| super::prepared_import::QWEN4_DFLASH2_DEFAULT_TAPS.to_vec())
        } else {
            Vec::new()
        };
        // Sidecars mirror the trunk's resolved graph KV storage.
        let trunk_kv_storage = prepared
            .import()
            .map(|imported| imported.kv_storage)
            .or(config.gguf_import.kv_storage)
            .unwrap_or(super::ImportedKvStorage::Float32);
        let sidecar_load_context = Some(super::model::SidecarLoadContext {
            device: native_device.clone(),
            context_limit: config.context_limit,
            kv_storage: trunk_kv_storage,
            gguf_import: config.gguf_import.clone(),
            onnx_load_limits: config.onnx_load_limits,
            trunk_gguf_sources: trunk_gguf_sources.clone(),
            trunk_tap_layers: trunk_tap_layers.clone(),
            trunk_supports_mtp,
        });
        let proposer_pool = build_sidecar_proposer_pool(
            &config,
            &native_device,
            &trunk_gguf_sources,
            &trunk_tap_layers,
            trunk_supports_mtp,
            trunk_supports_dflash2,
            trunk_kv_storage,
            &governor,
        )?;
        let tiered_prefix_store = config.open_tiered_prefix_store()?;
        let tiered_prefix_model_hint = compute_model_artifact_fingerprint(
            &model_directory.model_path,
            metadata
                .model
                .as_ref()
                .and_then(|m| m.vocab_size)
                .unwrap_or(0) as u64,
        );
        if let Some(ref store) = tiered_prefix_store {
            let s = store.stats();
            tracing::info!(
                block_tokens = store.block_tokens(),
                ssd_blocks = s.ssd_blocks,
                ssd_bytes = s.ssd_bytes,
                "tiered RAM+SSD prefix block cache enabled"
            );
        }
        workflow.install_hosted_program_sources(&native_session)?;
        workflow.admit_named_programs()?;
        Ok(Box::new(Self {
            context_limit: config.context_limit,
            session_fork_origin: SessionForkOrigin::new(),
            workflow,
            decode_backend: EngineDecodeBackend::Native,
            metadata,
            metadata_hints,
            kv_cache: PagedKvCache::new(config.page_size, native_kv_pages),
            prefix_cache: PrefixCache::new(),
            kv_model,
            decode_path: ModelDecodePath::Generic,
            scheduler,
            governor,
            sessions: HashMap::new(),
            workflow_sessions: HashMap::new(),
            workflow_session_ids: SharedSessionIds::new(),
            session: None,
            native_session: Some(native_session),
            resident_decoder_state: Default::default(),
            native_adapters,
            weight_placement,
            memory_strategy_plan,
            native_sessions: HashMap::new(),
            native_active_session: None,
            native_session_ids: SharedSessionIds::new(),
            native_access_counter: 0,
            native_default_session: None,
            native_max_sessions: config.native_max_sessions,
            native_recurrent_prefix_stats: RecurrentPrefixCacheStats::default(),
            tiered_prefix_store,
            tiered_prefix_model_hint,
            draft: None,
            ort_mtp: None,
            native_proposer,
            proposer_pool,
            sidecar_load_context,
            eagle3: None,
            tokenizer: Some(Arc::new(tokenizer)),
            fim_config,
            num_speculative_tokens: config.num_speculative_tokens.max(1),
            speculative_mode,
            #[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
            native_stream_test_gate: config.__test_hooks.native_stream_test_gate.clone(),
            #[cfg(feature = "workflow-test-support")]
            workflow_selection_test_gate: config.__test_hooks.workflow_selection_test_gate.clone(),
            last_speculative_stats: SpeculativeStats::default(),
            connector,
            _shared_memory_plan: None,
            #[cfg(feature = "native-backend")]
            external_kv_request: None,
            _prepared_model: None,
            _environment: None,
        }))
    }

    #[cfg(not(feature = "native-backend"))]
    fn from_native_model_directory(
        _model_directory: ModelDirectory,
        _config: EngineConfig,
        _metadata_hints: MetadataHints,
        _metadata: InferenceMetadata,
    ) -> anyhow::Result<Box<Self>> {
        anyhow::bail!(
            "native decoder backend requires building nxrt-engine with the 'native-backend' feature"
        )
    }
}

#[cfg(feature = "native-backend")]
#[inline(never)]
// Each argument is an independent fact about the loaded trunk that a sidecar must match.
#[allow(clippy::too_many_arguments)]
fn build_sidecar_proposer_pool(
    config: &EngineConfig,
    native_device: &crate::native_decode::NativeDecodeDevice,
    trunk_gguf_sources: &[nxrt_loader::AdmittedWeightSource],
    trunk_tap_layers: &[usize],
    trunk_supports_mtp: bool,
    trunk_supports_dflash2: bool,
    trunk_kv_storage: super::ImportedKvStorage,
    governor: &Arc<EngineResourceGovernor>,
) -> anyhow::Result<Arc<std::sync::Mutex<crate::speculative::pool::ProposerPool>>> {
    let mut pool = crate::speculative::pool::ProposerPool::new();
    if let Some(mtp_path) = &config.speculative_pool.mtp_sidecar {
        if !trunk_supports_mtp {
            anyhow::bail!(
                "cannot load --mtp-model '{}': target must export mtp_hidden_state and support prefix-equivalent verification with restorable state; load a compatible Native target",
                mtp_path.display()
            );
        }
        let runner = crate::native_speculative::gguf_mtp::GgufMtpRunner::load_from_gguf(
            mtp_path,
            trunk_gguf_sources,
            native_device.clone(),
            config.context_limit,
            trunk_kv_storage,
            &config.gguf_import,
            &config.onnx_load_limits,
            governor,
        )?;
        pool.install_mtp(runner);
    }
    if let Some(dflash_path) = &config.speculative_pool.dflash_sidecar {
        if !trunk_supports_dflash2 {
            anyhow::bail!(
                "cannot load --dflash-model '{}': trunk does not export hidden_tap_features and verify trajectories (requires a Plugin/Metal Qwen4Exp GGUF trunk)",
                dflash_path.display()
            );
        }
        let runner = crate::native_speculative::dflash2::DFlash2Runner::load_from_gguf(
            dflash_path,
            trunk_gguf_sources,
            native_device.clone(),
            trunk_kv_storage,
            &config.gguf_import,
            &config.onnx_load_limits,
            governor,
        )?;
        anyhow::ensure!(
            runner.metadata().target_layers == trunk_tap_layers,
            "cannot load --dflash-model '{}': sidecar expects target_layers {:?}, but loaded trunk exports {:?}",
            dflash_path.display(),
            runner.metadata().target_layers,
            trunk_tap_layers
        );
        pool.install_dflash2(runner);
    }
    if let Some(eagle3_path) = &config.speculative_pool.eagle3_sidecar {
        if !trunk_supports_dflash2 {
            anyhow::bail!(
                "cannot load --eagle3-model '{}': trunk does not export hidden_tap_features and verify trajectories",
                eagle3_path.display()
            );
        }
        let runner = crate::native_speculative::eagle3::GgufEagle3Runner::load_from_gguf(
            eagle3_path,
            trunk_gguf_sources,
            trunk_tap_layers,
            native_device.clone(),
            config.context_limit,
            trunk_kv_storage,
            &config.gguf_import,
            &config.onnx_load_limits,
            governor,
        )?;
        pool.install_eagle3(runner);
    }
    pool.validate_mode(
        &config.speculative_mode,
        trunk_supports_mtp,
        trunk_supports_dflash2,
    )?;
    Ok(Arc::new(std::sync::Mutex::new(pool)))
}

/// Content-backed fingerprint of the model artifact (size + mtime + SHA-256 of
/// head and tail 64 KiB) so replacing weights in place at the same filesystem
/// path never collides with stale SSD checkpoints. Uses a heap-allocated 64 KiB
/// read buffer to keep `Engine::from_native_model_directory`'s stack frame small.
#[cfg(feature = "native-backend")]
#[inline(never)]
fn compute_model_artifact_fingerprint(model_path: &Path, vocab_size: u64) -> Vec<u8> {
    use sha2::Digest as _;
    use std::io::{Read as _, Seek as _, SeekFrom};
    let mut h = sha2::Sha256::new();
    h.update(b"nxrt-model-artifact-fp-v1");
    h.update(model_path.to_string_lossy().as_bytes());
    h.update(vocab_size.to_le_bytes());
    if let Ok(mut f) = std::fs::File::open(model_path)
        && let Ok(meta) = f.metadata()
    {
        let len = meta.len();
        h.update(len.to_le_bytes());
        if let Ok(mtime) = meta.modified()
            && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
        {
            h.update(dur.as_secs().to_le_bytes());
            h.update(dur.subsec_nanos().to_le_bytes());
        }
        let mut buf = vec![0u8; 65536];
        if let Ok(n) = f.read(&mut buf) {
            h.update(&buf[..n]);
        }
        if len > buf.len() as u64
            && f.seek(SeekFrom::End(-(buf.len() as i64))).is_ok()
            && let Ok(n) = f.read(&mut buf)
        {
            h.update(&buf[..n]);
        }
    }
    h.finalize().to_vec()
}

/// Fill the resolved decode ABI from the ONNX graph's declared ports when the
/// package's sidecar declares no `io` block AND the graph is a hybrid
/// linear-attention decoder (exposes recurrent `conv_state`/`recurrent_state`
/// state pairs).
///
/// Hybrid SSM/attention decoders (qwen3.5/3.6) ship a thin
/// `inference_metadata.yaml` that names only `grouped_query_attention` and no
/// `io` port contract. Without that contract the Resource Governor cannot derive
/// the per-layer KV page byte geometry (only the periodic full-attention layers
/// hold dense KV) and native load fails with `per-layer KV page geometry is
/// unknown`. The graph itself already encodes the exact topology, so this
/// derives the sparse dense `kv_inputs`/`kv_outputs` and the fixed recurrent
/// `state_pairs` directly from the port inventory via
/// `nxrt_model_io::interop::derive_decoder_abi_from_graph`.
///
/// This is deliberately attribute/shape-driven, never model-name-gated, and
/// engages only for the recurrent-hybrid case (the safety gate is a non-empty
/// derived `state_pairs`, mirroring the native decode driver's
/// `derive_fallback_io`). An already-resolved ABI always wins; pure-dense
/// decoders (no state pairs) are left untouched and keep their existing load
/// path. The result is installed as a *derived* ABI rather than written into
/// the deprecated serialized block, so it stays one representation.
#[cfg(feature = "native-backend")]
pub(super) fn maybe_fill_hybrid_io_from_graph(
    metadata: &mut InferenceMetadata,
    model_path: &Path,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> anyhow::Result<()> {
    // A workflow-recognized or legacy-declared ABI is always authoritative.
    if metadata.decoder_io().is_some() {
        return Ok(());
    }
    let Some(graph_info) = crate::engine::decoder_graph_info_from_model_path(model_path, limits)?
    else {
        return Ok(());
    };
    let Some(io) = nxrt_model_io::interop::derive_decoder_abi_from_graph(&graph_info) else {
        return Ok(());
    };
    metadata.set_derived_decoder_io(io);
    Ok(())
}

/// The resolved decode ABI with an MTP sidecar's target hidden output filled in.
///
/// `None` unless the package resolves an ABI that names no hidden output *and*
/// the model directory declares an MTP sidecar that names one, so every other
/// model keeps exactly the ABI it resolved.
#[cfg(feature = "native-backend")]
fn mtp_seeded_decoder_io(metadata: &InferenceMetadata) -> Option<nxrt_metadata::DecoderAbi> {
    let io = metadata.decoder_io()?;
    let speculative = metadata.speculative.as_ref()?;
    let nxrt_metadata::SpeculativeProposalExecution::Mtp { target_hidden, .. } =
        &speculative.proposal_execution
    else {
        return None;
    };
    decoder_io_seeded_with(io, &target_hidden.output)
}

/// Name `target_hidden_output` as the ABI's hidden output, or decline.
///
/// Declines when the ABI already names one -- a declared port is authoritative
/// and a sidecar must not redirect the target's own contract -- and when the
/// sidecar names nothing, which would otherwise install an empty port name that
/// reads as "declared" everywhere downstream.
#[cfg(feature = "native-backend")]
fn decoder_io_seeded_with(
    io: &nxrt_metadata::DecoderAbi,
    target_hidden_output: &str,
) -> Option<nxrt_metadata::DecoderAbi> {
    if !io.hidden_output.as_deref().unwrap_or_default().is_empty() {
        return None;
    }
    if target_hidden_output.is_empty() {
        return None;
    }
    let mut seeded = io.clone();
    seeded.hidden_output = Some(target_hidden_output.to_string());
    Some(seeded)
}

fn package_selection_from_session_options(
    session_options: &SessionOptions,
    variant: Option<&str>,
) -> nxrt_ort::ModelPackageSelection {
    let execution_provider = session_options.execution_providers.first().map(|provider| {
        match provider.selection.name.as_str() {
            "cpu" => "CPUExecutionProvider".to_string(),
            "cuda" => "CUDAExecutionProvider".to_string(),
            "coreml" | "core-ml" | "core_ml" => "CoreMLExecutionProvider".to_string(),
            "webgpu" | "web-gpu" | "web_gpu" => "WebGpuExecutionProvider".to_string(),
            "metal" => "MlxExecutionProvider".to_string(),
            name if name.ends_with("ExecutionProvider") => name.to_string(),
            name => format!("{name}ExecutionProvider"),
        }
    });
    nxrt_ort::ModelPackageSelection {
        variant: variant.map(str::to_owned),
        execution_provider,
        ..Default::default()
    }
}

/// Resolved model inference metadata plus the decode-path derived from it.
/// Produced by [`resolve_metadata_and_decode_path`] as the first construction stage.
struct MetadataResolution {
    metadata: InferenceMetadata,
    decode_path: ModelDecodePath,
}

pub(super) fn load_inference_metadata(
    model_directory: &ModelDirectory,
) -> anyhow::Result<InferenceMetadata> {
    let _span = nxrt_ort::prof_span!("engine.metadata_load");
    if let Some(metadata_path) = &model_directory.metadata_path {
        return nxrt_metadata::load_metadata(metadata_path)
            .map_err(|e| anyhow::anyhow!("Failed to load metadata: {e}"));
    }
    anyhow::bail!(
        "model package '{}' has no native inference metadata; provide inference_metadata.yaml, .yml or .json declaring the actual pipeline.workflow before loading the Engine",
        model_directory.root.display()
    )
}

/// Admit metadata for the bare-decoder decode path.
///
/// Schema-version conformance is validated directly. A bare decoder may not
/// silently skip a separately declared adapter component or adapter service:
/// either would produce base-model output rather than the package semantics.
/// The extension identity/version comes from the owning typed declaration, not
/// from a second capability list.
#[cfg(feature = "native-backend")]
fn admit_native_adapter_discovery(
    metadata: &InferenceMetadata,
    device: &crate::native_decode::NativeDecodeDevice,
) -> anyhow::Result<Option<Arc<nxrt_metadata::AdapterServiceContract>>> {
    let Some(service) = &metadata.adapters else {
        admit_inference_metadata(metadata)?;
        return Ok(None);
    };
    let nxrt_metadata::AdapterTargetRequest::Discover { component, .. } = &service.targets else {
        admit_inference_metadata(metadata)?;
        unreachable!("explicit bare adapter service is rejected by semantic admission")
    };
    nxrt_metadata::validate_metadata(metadata)
        .map_err(|errors| anyhow::anyhow!("Invalid inference metadata: {errors:?}"))?;
    anyhow::ensure!(
        device == &crate::native_decode::NativeDecodeDevice::Cpu,
        "automatic ordinary adapter discovery requires Native CPU's proved low-rank parameter input capability; select Native CPU or an executor implementing this provider contract"
    );
    let decoder = metadata.pipeline.as_ref().and_then(|pipeline| nxrt_metadata::classify_workflow(&pipeline.workflow).contracted_single_decoder()).context("automatic Native adapter discovery requires exactly one contracted decoder graph; use an admitted composite adapter executor for other topology")?;
    anyhow::ensure!(
        component == decoder,
        "automatic Native adapter component {component:?} is not the admitted ordinary decoder component {decoder:?}; select that exact authored graph or use an adapter-aware composite workflow"
    );
    anyhow::ensure!(
        nxrt_metadata::extensions::ADAPTERS_V1.matches_wire_name(&service.application_capability),
        "Native ordinary adapter executor does not implement required capability {:?}; use the declared capability's executor",
        service.application_capability
    );
    if let Some(pipeline) = &metadata.pipeline {
        for (name, component) in &pipeline.workflow.components {
            anyhow::ensure!(
                !matches!(
                    &component.implementation,
                    nxrt_metadata::ComponentImplementation::Adapter { .. }
                ),
                "ordinary Native adapter discovery cannot skip separately declared adapter component {name:?}; select its admitted workflow executor"
            );
        }
    }
    Ok(Some(Arc::new(service.clone())))
}

pub(super) fn admit_inference_metadata(metadata: &InferenceMetadata) -> anyhow::Result<()> {
    nxrt_metadata::validate_metadata(metadata)
        .map_err(|errors| anyhow::anyhow!("Invalid inference metadata: {errors:?}"))?;

    let extension = metadata
        .adapters
        .as_ref()
        .map(|service| {
            service.application_capability.split_once('@').map_or_else(
                || service.application_capability.clone(),
                |(identity, version)| format!("{identity}@{version}"),
            )
        })
        .or_else(|| {
            metadata.pipeline.as_ref().and_then(|pipeline| {
                pipeline.workflow.components.values().find_map(|component| {
                    let nxrt_metadata::ComponentImplementation::Adapter { abi, version, .. } =
                        &component.implementation
                    else {
                        return None;
                    };
                    Some(format!("{abi}@{version}"))
                })
            })
        });

    if let Some(extension) = extension {
        anyhow::bail!(
            "the bare decoder cannot execute required semantic extension {extension}; \
             decoding would silently emit base-model output instead of the package semantics. \
             Use the workflow runtime that admits this exact extension."
        );
    }
    Ok(())
}

fn resolve_metadata_and_decode_path(
    metadata: InferenceMetadata,
    shared_kv: crate::decode::SharedKvOffer,
    capture_requested: bool,
) -> anyhow::Result<MetadataResolution> {
    // Canonical metadata is the sole execution contract. Core conformance and
    // required semantic extensions are admitted before decode-path selection.
    admit_inference_metadata(&metadata)?;

    let sliding_window = crate::decode::sliding_window_from_metadata(&metadata)?;
    let sink_tokens = crate::decode::sink_tokens_from_metadata(&metadata);
    let decode_path = {
        let _span = nxrt_ort::prof_span!("engine.detect_decode_path");
        detect_model_decode_path(
            metadata.decoder_io(),
            sliding_window,
            sink_tokens,
            shared_kv,
        )?
    };
    // Report the resolved decode path together with whether the session even
    // asked for CUDA-graph capture. Both matter and neither was visible before:
    // ORT capture requires `DecodeKvMode::SharedBuffer` (see
    // `will_sample_on_device`), so a model that lands on zero-copy-rebind runs
    // uncaptured no matter what `enable_cuda_graph` says. A benchmark can
    // therefore compare two backends on two different KV strategies and read
    // like a backend comparison. Emitting this once at load makes it visible in
    // every CLI, server and benchmark run.
    tracing::info!(
        decode_path = %decode_path.summary(),
        graph_capture_requested = capture_requested,
        "resolved decode path"
    );
    eprintln!(
        "decode_path: {} graph_capture_requested={capture_requested}",
        decode_path.summary()
    );
    Ok(MetadataResolution {
        metadata,
        decode_path,
    })
}

/// Resolve what this deployment can offer for an aliased KV buffer.
///
/// A shared buffer is a fixed reservation, so it needs a capacity, and the only
/// capacity known at load time is the one the package declares as its context
/// window. Without that bound the runtime declines to reserve rather than
/// guessing a size.
fn shared_kv_offer(
    session: &Session,
    metadata: &InferenceMetadata,
    model_path: &Path,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> anyhow::Result<crate::decode::SharedKvOffer> {
    let max_len = metadata
        .model
        .as_ref()
        .and_then(|model| model.max_sequence_length);
    // The EP capability is necessary but not sufficient. Whether a
    // capacity-padded past is legal is a property of the attention *operator*:
    // the standard opset `Attention` derives `total_sequence_length` from the
    // past tensor's own extent and cross-checks it against the mask, so a
    // capacity-sized past makes the two disagree and ORT refuses to run. Ask the
    // graph before offering a shared buffer, so such a model falls back to the
    // exact-length rebind path instead of failing at the first decode step.
    //
    // Best-effort and short-circuited: the graph is only read when a shared
    // buffer is otherwise on the table, and a graph that cannot be read leaves
    // the offer as the session alone described it.
    let ep_supports = session.supports_fixed_capacity_present_binding();
    let present_binding_supported = ep_supports
        && (max_len.is_none()
            || match nxrt_loader::load_model(model_path, limits) {
                Ok(graph) => {
                    let accepts = crate::decode::graph_accepts_padded_past(&graph);
                    let explicit_kv_length =
                        crate::decode::graph_uses_explicit_kv_length_attention(&graph);
                    if !accepts {
                        tracing::debug!(
                            "decoder graph uses the standard opset Attention op, which \
                             cross-checks the attention mask against the past KV extent; \
                             declining the shared KV buffer for this deployment"
                        );
                    } else if explicit_kv_length {
                        tracing::debug!(
                            "decoder graph uses attention with an explicit valid KV length; \
                             fixed-capacity present binding is graph-compatible"
                        );
                    }
                    accepts
                }
                Err(error @ nxrt_loader::LoaderError::LoadLimit { .. }) => {
                    return Err(error.into());
                }
                Err(_) => true,
            });
    Ok(crate::decode::SharedKvOffer {
        present_binding_supported,
        max_len,
    })
}

fn build_governor_and_scheduler(
    config: &EngineConfig,
    model_directory: &ModelDirectory,
    kv_model: Option<&KvModelInfo>,
    decode_path: &ModelDecodePath,
    authority_provider: Option<&SharedMemoryAuthorityProvider>,
    authority_domain: &DeviceCompatibilityDomain,
) -> anyhow::Result<(Arc<EngineResourceGovernor>, Scheduler)> {
    let governor_kv_config = match (kv_model, decode_path) {
        (None, ModelDecodePath::StaticCache { .. } | ModelDecodePath::Generic) => {
            governor_no_paged_kv_config(config)?
        }
        _ => governor_kv_config(kv_model, config)?,
    };
    let governor = Arc::new({
        let _span = nxrt_ort::prof_span!("engine.resource_governor");
        EngineResourceGovernor::new_with_authority(
            config.limits.clone(),
            config.allow_runtime_override,
            governor_kv_config,
            device_weight_package_bytes(&model_directory.model_path, &config.onnx_load_limits)?,
            None,
            authority_provider,
            Some(authority_domain),
        )
        .map_err(|error| anyhow::anyhow!("Failed to initialize Resource Governor: {error}"))?
    });
    let scheduler = build_worker_scheduler(config, kv_model, decode_path, &governor)?;
    Ok((governor, scheduler))
}

fn build_worker_governor(
    config: &EngineConfig,
    kv_model: Option<&KvModelInfo>,
    decode_path: &ModelDecodePath,
    memory_authority: EngineMemoryGovernor,
    process_memory_manager: nxrt_memory_governor::ProcessMemoryManager,
    #[cfg(feature = "native-backend")] host_sources: super::fixed_weights::NativeHostSources,
) -> anyhow::Result<EngineResourceGovernor> {
    let governor_kv_config = match (kv_model, decode_path) {
        (None, ModelDecodePath::StaticCache { .. } | ModelDecodePath::Generic) => {
            governor_no_paged_kv_config(config)?
        }
        _ => governor_kv_config(kv_model, config)?,
    };
    EngineResourceGovernor::new_worker_with_shared_memory(
        config.limits.clone(),
        config.allow_runtime_override,
        governor_kv_config,
        None,
        memory_authority,
        process_memory_manager,
        #[cfg(feature = "native-backend")]
        host_sources,
    )
    .map_err(|error| anyhow::anyhow!("Failed to initialize worker Resource Governor: {error}"))
}

fn build_worker_scheduler(
    config: &EngineConfig,
    kv_model: Option<&KvModelInfo>,
    decode_path: &ModelDecodePath,
    governor: &EngineResourceGovernor,
) -> anyhow::Result<Scheduler> {
    let governor_kv_config = match (kv_model, decode_path) {
        (None, ModelDecodePath::StaticCache { .. } | ModelDecodePath::Generic) => {
            governor_no_paged_kv_config(config)?
        }
        _ => governor_kv_config(kv_model, config)?,
    };
    let mut scheduler_config = config.scheduler.clone();
    if scheduler_config.bytes_per_token.is_none() {
        scheduler_config.bytes_per_token = match governor_kv_config.bytes_per_token() {
            Some(bytes_per_token) => Some(bytes_per_token),
            None if governor_kv_config.page_geometry_required => {
                required_bytes_per_token_from_kv_config(governor_kv_config)?
            }
            None => None,
        };
    }

    Ok(Scheduler::with_byte_budget(
        scheduler_config,
        governor.byte_budget(),
    ))
}

pub(crate) fn validate_shared_authority_limit(
    provider: Option<&SharedMemoryAuthorityProvider>,
    domain: &DeviceCompatibilityDomain,
    limit: ResourceLimit,
) -> anyhow::Result<()> {
    if let Some(provider) = provider {
        provider.validate_limit(domain, limit)?;
    }
    Ok(())
}

pub(crate) fn session_device_domain(
    session_options: &SessionOptions,
) -> anyhow::Result<DeviceCompatibilityDomain> {
    let Some(provider) = session_options
        .execution_providers
        .iter()
        .find(|provider| !provider.caps.is_host())
    else {
        return Ok(DeviceCompatibilityDomain::Host);
    };
    let index = provider.caps.device_id().unwrap_or(0);
    let index = u32::try_from(index).map_err(|_| {
        anyhow::anyhow!(
            "execution provider {} has negative device id {index}",
            provider.caps.name
        )
    })?;
    if provider.caps.is_nvidia() {
        Ok(DeviceCompatibilityDomain::Cuda(index))
    } else {
        Ok(DeviceCompatibilityDomain::Accelerator {
            backend: provider.caps.name.to_ascii_lowercase(),
            index,
        })
    }
}

#[cfg(feature = "native-backend")]
fn native_device_domain(
    device: &crate::native_decode::NativeDecodeDevice,
) -> DeviceCompatibilityDomain {
    match device {
        crate::native_decode::NativeDecodeDevice::Cpu
        | crate::native_decode::NativeDecodeDevice::TrustedDevicePlugin(_)
        | crate::native_decode::NativeDecodeDevice::HybridExperts { .. }
        | crate::native_decode::NativeDecodeDevice::Plugin {
            plugin_host_resources: Some(_),
            ..
        } => {
            // Scoped plugin inputs and fallback tensors retain original Host
            // backing. The plugin's native scopes govern its device work;
            // source admission must keep the actual Host authority/domain.
            DeviceCompatibilityDomain::Host
        }
        crate::native_decode::NativeDecodeDevice::Cuda { index } => {
            DeviceCompatibilityDomain::Cuda(index.unwrap_or(0))
        }
        crate::native_decode::NativeDecodeDevice::Plugin { provider_name, .. } => {
            DeviceCompatibilityDomain::Accelerator {
                backend: provider_name.to_ascii_lowercase(),
                index: 0,
            }
        }
    }
}

#[cfg(feature = "native-backend")]
fn imported_native_device_domain(
    device: &crate::native_decode::NativeDecodeDevice,
) -> DeviceCompatibilityDomain {
    match device {
        crate::native_decode::NativeDecodeDevice::Plugin {
            plugin_host_resources: None,
            ..
        } => DeviceCompatibilityDomain::Host,
        _ => native_device_domain(device),
    }
}

fn required_bytes_per_token_from_kv_config(
    kv_config: ModelKvConfig,
) -> anyhow::Result<Option<u64>> {
    kv_config.bytes_per_token().map(Some).with_context(|| {
        format!(
            "cannot derive scheduler bytes_per_token because KV page byte geometry is unknown \
             for {} token(s) per page; fix by declaring kv_inputs and \
             kv_outputs so admission uses real KV memory costs",
            kv_config.tokens_per_page
        )
    })
}

#[cfg(feature = "native-backend")]
fn populate_scheduler_bytes_per_token(
    scheduler: &mut nxrt_scheduler::SchedulerConfig,
    kv_config: ModelKvConfig,
) -> anyhow::Result<()> {
    if scheduler.bytes_per_token.is_none() {
        scheduler.bytes_per_token = match kv_config.bytes_per_token() {
            Some(bytes_per_token) => Some(bytes_per_token),
            None if kv_config.page_geometry_required => {
                required_bytes_per_token_from_kv_config(kv_config)?
            }
            None => None,
        };
    }
    Ok(())
}

fn load_draft_model(
    config: &EngineConfig,
    environment: &Environment,
    session_options: &SessionOptions,
    governor: &EngineResourceGovernor,
) -> anyhow::Result<Option<DraftModel>> {
    let draft = if let Some(draft_model_path) = &config.draft_model {
        let draft_directory = ModelDirectory::load(draft_model_path)
            .map_err(|e| anyhow::anyhow!("Failed to resolve draft model directory: {e}"))?;
        let draft_io = draft_directory
            .metadata_path
            .as_deref()
            .map(nxrt_metadata::load_metadata)
            .transpose()?
            .and_then(|metadata| metadata.decoder_io().cloned());
        let draft_session = Arc::new(
            Session::new(
                environment,
                &draft_directory.model_path,
                session_options.clone(),
            )
            .map_err(|e| anyhow::anyhow!("Failed to load draft ORT session: {e}"))?,
        );
        let draft_decode_path =
            // Draft models are loaded with sliding_window=None and sink_tokens=0:
            // draft architectures are typically distinct from the target (e.g. a
            // smaller model with a full KV cache) and declare their own attention
            // constraints through their own inference metadata. Even if the target
            // uses SWA + attention sinks (sink_tokens > 0), propagating the
            // target's sink_tokens to the draft would be a silent no-op — all
            // sink/window management is gated on `sliding_window.is_some()`, which
            // is None here — and it would mask a future bug if a windowed draft
            // path were introduced without explicitly loading draft metadata.
            // If a draft model needs its own SWA + sinks, load its
            // inference_metadata.yaml and pass the values from there.
            detect_model_decode_path(None, None, 0, crate::decode::SharedKvOffer::default())?;
        let draft_kv_model = infer_kv_model_info(
            draft_session.as_ref(),
            draft_io.as_ref(),
            config.page_size,
            nxrt_kv::KvDType::F32,
        )?;
        let draft_kv_cache =
            if let Some(kv_model) = &draft_kv_model {
                let draft_pages = kv_pages_for_budget(
                    governor.snapshot().derived_budget.kv_bytes,
                    governor.snapshot().resolved_limits.host_ram_bytes,
                    config.scheduler.max_total_tokens,
                    kv_model.tensor_config.page_size,
                    kv_model.tensor_config.dtype,
                    &kv_model.layer_configs,
                );
                governor.plan().kv_pool(
                Holder::DraftKvPool,
                kv_model.tensor_config.page_size,
                kv_model.tensor_config.dtype,
                kv_model.layer_configs.clone(),
                draft_pages,
            )
            .context(
                "cannot allocate the draft model's KV page pool within the device KV budget; a \
                 draft model needs its own pages alongside the target model's",
            )?
            } else {
                PagedKvCache::new(config.page_size, BOOKKEEPING_POOL_PAGES)
            };
        Some(DraftModel {
            session: draft_session,
            decode_path: draft_decode_path,
            io: draft_io,
            kv_model: draft_kv_model,
            kv_cache: draft_kv_cache,
        })
    } else {
        None
    };
    Ok(draft)
}

/// Pages retained by a pool that holds no KV data.
///
/// Without per-layer geometry a page carries no storage, so this bounds only
/// the page-table bookkeeping. It still needs a bound: the table pre-creates
/// one `Page` per slot, so a count derived from a memory budget would build
/// hundreds of millions of empty structs and exhaust the machine before any KV
/// existed.
const BOOKKEEPING_POOL_PAGES: usize = 1024;

/// How many pages of real KV storage fit in the governor's KV budget.
///
/// Deliberately **not** `derived_budget.total_pages`. That figure divides the
/// budget by an unavailable or stale page-size estimate — on a machine with 8
/// GiB of device memory, a token-count placeholder would resolve to hundreds of
/// millions of pages, and the pool would try to allocate a `Page` for every one
/// of them. The page count has to come from the geometry the pages will
/// actually have.
pub(crate) fn kv_pages_for_budget(
    kv_budget_bytes: u64,
    host_ram_bytes: u64,
    working_set_tokens: usize,
    page_size: usize,
    dtype: nxrt_kv::KvDType,
    layer_configs: &[nxrt_kv::LayerTensorConfig],
) -> usize {
    let quant = nxrt_kv::KvQuantConfig::homogeneous(dtype, layer_configs.len());
    let per_page =
        nxrt_kv::PageTable::planned_pool_bytes(page_size, 1, layer_configs, Some(&quant));
    if per_page == 0 {
        return BOOKKEEPING_POOL_PAGES;
    }
    // Two ceilings, both binding: the KV budget is policy, host RAM is physics.
    // A page is a `Vec<f32>`, so a pool that fits the KV budget but not host
    // memory still cannot be allocated.
    let ceiling =
        usize::try_from(kv_budget_bytes.min(host_ram_bytes) / per_page).unwrap_or(usize::MAX);
    let wanted = working_set_tokens.div_ceil(page_size.max(1));
    // At least one page, or the pool cannot hold a single token and the failure
    // surfaces later as a decode that mysteriously caches nothing.
    //
    // Note what this does *not* promise: when a ceiling is the binding term the
    // pool still eagerly allocates up to it. The working set bounds the pool
    // only while it is the smallest of the three.
    wanted.min(ceiling).max(1)
}

/// Build the KV page pool, sized and granted by the governor.
///
/// The page count comes from `derived_budget.total_pages`, which the governor
/// already computes from the device ceiling minus the fixed reservation. It
/// used to come from `EngineConfig::num_gpu_pages` as well, and two sources of
/// truth for one quantity is how a budget ends up describing memory nobody
/// allocated.
///
/// Only the configured path holds storage worth leasing. Without per-layer
/// geometry a pool is pure bookkeeping and occupies nothing, so it is built
/// ungoverned rather than taking a lease of zero that implies otherwise.
/// Device bytes to reserve for model weights.
///
/// The whole package, normally: with every weight resident, that is what the
/// device holds.
///
/// **Not** the whole package when weight offload is on. Offload exists because
/// the weights do not fit, and it keeps only a bounded residency cache on the
/// device while the rest stays on the host. Reserving the full package *and*
/// letting that cache hold a slice of it counts the same bytes twice: on an
/// 8 GiB card a 6 GiB model reserves 6 GiB, leaving 2 GiB for KV, while the
/// residency cache separately holds up to its own budget of the same weights.
///
/// So with offload on, the reservation is what the device will actually hold --
/// the residency budget -- capped at the package size, because a budget larger
/// than the model cannot be filled.
///
/// For native CUDA, an explicit VRAM limit can derive the offload budget before
/// the provider exists; other paths still reserve the whole package.
fn device_weight_package_bytes(
    model_path: &std::path::Path,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> anyhow::Result<u64> {
    Ok(nxrt_model_io::model_weight_bytes(model_path, limits)?)
}

#[cfg(feature = "native-backend")]
fn native_kv_reservation_max_context(
    native_capacity: Option<(usize, String)>,
    metadata_max_len: Option<usize>,
) -> Option<(usize, String)> {
    native_capacity
        .filter(|(max_len, _)| *max_len != usize::MAX)
        .or_else(|| {
            metadata_max_len.map(|max_len| (max_len, "model.max_sequence_length".to_owned()))
        })
}

/// The temporary startup reservation, given the package size and offload budget.
///
/// Native CUDA offload replaces this placeholder with the provider-owned
/// residency lease after session load. Leaving one KV page unreserved prevents
/// the governor from taking the "reservation does not fit; drop it" warning path
/// that hid #712 while preserving the later ledger-enforced admission point.
#[cfg(any(feature = "native-backend", test))]
fn device_weight_reservation_for(
    package_bytes: u64,
    offload_budget: Option<u64>,
    kv_page_size_bytes: Option<u64>,
) -> u64 {
    match offload_budget {
        // A budget larger than the model cannot be filled, so the device still
        // holds at most the package.
        Some(budget) => {
            let reservation = budget.min(package_bytes);
            reservation.saturating_sub(kv_page_size_bytes.unwrap_or(0).min(reservation))
        }
        None => package_bytes,
    }
}

#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy, Debug)]
struct CudaOffloadResolution {
    policy: nxrt_ep_api::offload::DeviceOffloadPolicy,
    device_budget_is_override: bool,
    auto_enabled_from_vram_limit: bool,
}

#[cfg(feature = "native-cuda")]
fn dynamic_lending_enabled() -> bool {
    nxrt_runtime_config::runtime_config().dynamic_kv_weight_lending
}

/// Whether `ONNX_GENAI_MANAGED_WEIGHT_STREAMING` forces the managed
/// weight-streaming path even where the WDDM shared-memory fallback would
/// otherwise be auto-preferred (#864). Unconditional: read on every native load
/// (any backend) so the operator override is honored regardless of features.
pub(crate) fn force_managed_weight_streaming_enabled() -> bool {
    force_managed_weight_streaming_from_env_value(
        std::env::var(MANAGED_WEIGHT_STREAMING_ENV).ok().as_deref(),
    )
}

#[cfg(feature = "native-cuda")]
fn uses_governed_physical_pool(
    resolution: Option<CudaOffloadResolution>,
    lending_enabled: bool,
    configured_pool_enabled: bool,
) -> bool {
    resolution.is_some_and(|resolution| {
        (resolution.policy.enabled && configured_pool_enabled)
            || (resolution.policy.managed_no_spill && lending_enabled)
    })
}

#[cfg(feature = "native-cuda")]
fn cuda_weight_startup_reservation(
    model_weight_bytes: u64,
    resolution: Option<CudaOffloadResolution>,
    governed_physical_pool: bool,
    kv_page_size_bytes: Option<u64>,
) -> u64 {
    if governed_physical_pool {
        // The physical pool charges each handle to this authority, including
        // resident weights when managed VMM does not need weight offload.
        // Reserving package bytes here would charge the same weights twice.
        return 0;
    }
    device_weight_reservation_for(
        model_weight_bytes,
        resolution.and_then(|resolution| {
            resolution.policy.enabled.then(|| {
                resolution
                    .policy
                    .device_budget_bytes
                    .unwrap_or(nxrt_ep_api::offload::DEFAULT_DEVICE_OFFLOAD_BUDGET_BYTES)
            })
        }),
        kv_page_size_bytes,
    )
}

#[cfg(feature = "native-cuda")]
fn cuda_offload_resolution_from_plan(
    native_device: &crate::native_decode::NativeDecodeDevice,
    plan: &MemoryStrategyPlan,
) -> Option<CudaOffloadResolution> {
    if !matches!(
        native_device,
        crate::native_decode::NativeDecodeDevice::Cuda { .. }
    ) {
        return None;
    }
    let application = plan.runtime_application();
    if !application.weight_offload_enabled
        && !application.managed_no_spill
        && application.device_budget_bytes.is_none()
    {
        return None;
    }
    Some(CudaOffloadResolution {
        policy: cuda_policy_from_memory_strategy_plan(plan),
        device_budget_is_override: application.device_budget_is_override,
        auto_enabled_from_vram_limit: application.auto_enabled_from_vram_limit,
    })
}
/// The device-tier KV bytes to withhold from the elastic weight budget: the
/// KV context length to keep statically reserved under the elastic weight
/// budget: the initial KV bucket the engine commits at load, capped at the
/// declared max context.
///
/// This is the KV a sequence can always commit without reclaiming a weight page
/// (prefill and the first decode step), so it is the safe floor to reserve
/// while everything above it is lent to weights and reclaimed on demand as the
/// sequence grows (issue #857).
#[cfg(feature = "native-cuda")]
fn elastic_kv_floor_context(max_context: usize) -> usize {
    // The engine commits KV in power-of-two buckets whose smallest value is the
    // configured minimum bucket; `kv_capacity_bucket(1, ..)` is that first
    // bucket, which is what load commits before any decode step runs.
    nxrt_kv::kv_capacity_bucket(1, max_context).min(max_context)
}

/// The elastic weight-offload budget: the elastic device availability (resolved
/// VRAM minus the KV floor and recurrent state) less a headroom margin, but
/// never below what the static full-context reservation would have granted, so
/// elastic lending is never a regression versus baseline (issue #857).
#[cfg(feature = "native-cuda")]
fn elastic_weight_budget_bytes(
    elastic_available_bytes: u64,
    static_baseline_budget_bytes: u64,
    headroom_bytes: u64,
) -> u64 {
    elastic_available_bytes
        .saturating_sub(headroom_bytes)
        .max(static_baseline_budget_bytes)
}

/// Environment override for the elastic-lending device headroom (issue #857).
#[cfg(feature = "native-cuda")]
const ELASTIC_LENDING_HEADROOM_BYTES_ENV: &str = "ONNX_GENAI_ELASTIC_LENDING_HEADROOM_BYTES";

/// Default device bytes kept *unlent* below the managed no-spill limit under
/// elastic weight lending (issue #857).
///
/// The memory governor's ledger guarantees no oversubscription of the resolved
/// device budget, but on WDDM a device pushed close to full can have its
/// physical granules paged out to host RAM by the OS under demand — a spill
/// that is invisible to our ledger, so `oversubscribed_bytes` would read 0
/// while the device is in fact spilling. It is not yet established whether our
/// VMM-mapped granules (`cuMemCreate`/`cuMemMap`) are subject to that eviction
/// or only ordinary `cuMemAlloc` allocations. Until that is settled, elastic
/// lending deliberately leaves a headroom margin rather than lending to the
/// last byte, so the OS has slack before it must evict anything of ours.
///
/// This is a conservative default, tunable via
/// [`ELASTIC_LENDING_HEADROOM_BYTES_ENV`]: once the WDDM question is answered in
/// our favour it is a cheap follow-up to lower it (or set it to 0) and lend more
/// aggressively; the reverse mistake — a hidden host-spill regression that only
/// shows up as wall-clock variance — is not cheap.
#[cfg(feature = "native-cuda")]
const DEFAULT_ELASTIC_LENDING_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// The device headroom to keep unlent below the managed no-spill limit under
/// elastic weight lending (issue #857), honouring the environment override.
#[cfg(feature = "native-cuda")]
fn elastic_lending_headroom_bytes() -> u64 {
    std::env::var(ELASTIC_LENDING_HEADROOM_BYTES_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_ELASTIC_LENDING_HEADROOM_BYTES)
}

/// Whether the weight budget may lend the unused full-context KV reservation to
/// weights (issue #857).
///
/// True only when the dynamic KV/weight reclaim path is guaranteed active: the
/// same three conditions that register the weight-residency cache as a
/// reclaimable mapped holder in `CudaExecutionProvider::adopt_memory_governor`.
/// Without that path the static full-context reservation is the only thing that
/// guarantees a sequence can reach its declared max context, so lending is
/// refused.
#[cfg(feature = "native-cuda")]
fn elastic_weight_lending_active(
    managed_no_spill: bool,
    commits_on_demand: bool,
    lending_enabled: bool,
) -> bool {
    managed_no_spill && commits_on_demand && lending_enabled
}

/// The device-tier KV bytes to withhold from the elastic weight budget.
///
/// Host-tier KV (a host-accessible EP) contributes nothing to the device weight
/// budget and returns zero.
#[cfg(feature = "native-cuda")]
fn elastic_kv_floor_device_bytes(
    native_session: &crate::native_decode::NativeDecodeSession,
    max_context: Option<usize>,
) -> anyhow::Result<u64> {
    let Some(max_context) = max_context else {
        return Ok(0);
    };
    let floor_context = elastic_kv_floor_context(max_context);
    let (bytes, tier) = native_session
        .kv_reservation(floor_context)
        .context("sizing the elastic native CUDA KV floor")?;
    Ok(if tier == nxrt_memory_api::Tier::Device {
        bytes
    } else {
        0
    })
}

#[cfg(feature = "native-cuda")]
fn reconcile_cuda_offload_budget_after_native_load(
    native_session: &crate::native_decode::NativeDecodeSession,
    max_context: Option<usize>,
    resolved_vram_bytes: u64,
    model_weight_bytes: u64,
    resolution: Option<CudaOffloadResolution>,
) -> anyhow::Result<Option<nxrt_ep_api::offload::DeviceOffloadPolicy>> {
    let Some(mut resolution) = resolution else {
        return Ok(None);
    };
    if !resolution.policy.enabled {
        return Ok(Some(resolution.policy));
    }

    let (native_kv_bytes, native_kv_tier) = match max_context {
        Some(max_context) => native_session
            .kv_reservation(max_context)
            .context("sizing native CUDA KV before deriving the weight-offload budget")?,
        None => (0, nxrt_memory_api::Tier::Device),
    };
    let native_kv_full_context_device_bytes = if native_kv_tier == nxrt_memory_api::Tier::Device {
        native_kv_bytes
    } else {
        0
    };
    // Elastic weight budget (#857). The weight residency budget was historically
    // derived by subtracting the *full declared-max-context* KV reservation from
    // the device budget, once, at load, and never revisited. On a not-fit model
    // that permanently withholds `kv_bytes_per_token × max_context` from weights
    // (1.611 GB on qwen14b-zp) even for a short request that commits a fraction
    // of it, so weights stream bytes that would have fit in the idle reservation.
    //
    // When the dynamic KV/weight reclaim path is guaranteed active — managed
    // no-spill, an on-demand-committing arena, and lending enabled, which is
    // exactly the condition that registers the weight cache as a reclaimable
    // mapped holder in `CudaExecutionProvider::adopt_memory_governor` — hold back
    // only an initial KV *floor* instead. The bytes above the floor are lent to
    // the weight cache; the registered holder gives them back to KV as the
    // sequence grows, one bucket at a time, through the transactional
    // `MappedGrowthAuthority` reclaim (KV growth reclaims from the weight zone).
    // A sequence can therefore still reach its declared max context: KV reclaims
    // the lent budget rather than finding it statically reserved.
    //
    // Without that reclaim path the static full-context reservation is the only
    // thing that guarantees max context, so keep it unchanged.
    let elastic_lending = elastic_weight_lending_active(
        resolution.policy.managed_no_spill,
        native_session.commits_on_demand(),
        resolution.policy.dynamic_kv_weight_lending,
    );
    let native_kv_device_bytes = if elastic_lending {
        let floor = elastic_kv_floor_device_bytes(native_session, max_context)?
            .min(native_kv_full_context_device_bytes);
        tracing::info!(
            native_kv_full_context_device_bytes,
            native_kv_floor_device_bytes = floor,
            lent_to_weights_bytes = native_kv_full_context_device_bytes.saturating_sub(floor),
            "elastic weight budget: lending the unused full-context KV reservation to weights; \
             KV reclaims it on demand as the sequence grows (issue #857)"
        );
        floor
    } else {
        native_kv_full_context_device_bytes
    };
    let (recurrent_state_bytes, recurrent_tier) = native_session
        .recurrent_state_reservation()
        .context("sizing native CUDA recurrent state before deriving the weight-offload budget")?;
    let recurrent_device_bytes = if recurrent_tier == nxrt_memory_api::Tier::Device {
        recurrent_state_bytes
    } else {
        0
    };
    let required_device_non_weight_bytes =
        native_kv_device_bytes.saturating_add(recurrent_device_bytes);
    let available_weight_offload_budget_bytes =
        resolved_vram_bytes.saturating_sub(required_device_non_weight_bytes);
    let minimum_useful_weight_budget_bytes = native_session.max_lazy_weight_working_set_bytes();
    let requested_weight_offload_budget_bytes = resolution
        .policy
        .device_budget_bytes
        .unwrap_or(nxrt_ep_api::offload::DEFAULT_DEVICE_OFFLOAD_BUDGET_BYTES);

    if available_weight_offload_budget_bytes == 0
        || available_weight_offload_budget_bytes < minimum_useful_weight_budget_bytes
        || requested_weight_offload_budget_bytes < minimum_useful_weight_budget_bytes
        || (resolution.device_budget_is_override
            && requested_weight_offload_budget_bytes > available_weight_offload_budget_bytes)
    {
        anyhow::bail!(
            "explicit VRAM limit cannot fit native CUDA weights plus required device state: \
             model_weight_bytes={model_weight_bytes} resolved_vram_bytes={resolved_vram_bytes} \
             required_device_non_weight_bytes={required_device_non_weight_bytes} \
             native_kv_bytes={native_kv_device_bytes} recurrent_state_bytes={recurrent_device_bytes} \
             activations_bytes=unknown runtime_overhead_bytes=unknown \
             minimum_useful_weight_budget_bytes={minimum_useful_weight_budget_bytes} \
             available_weight_offload_budget_bytes={available_weight_offload_budget_bytes} \
             requested_weight_offload_budget_bytes={requested_weight_offload_budget_bytes}"
        );
    }

    let offload_device_budget_bytes = if resolution.device_budget_is_override {
        requested_weight_offload_budget_bytes
    } else if elastic_lending {
        // The auto budget in `resolution.policy.device_budget_bytes` was derived
        // by `build_memory_strategy_plan` by subtracting the *full declared-max-
        // context* KV reservation from the resolved VRAM. Under elastic lending
        // we withhold only the KV floor, so that plan-time `requested` value is a
        // stale, too-low cap: `requested.min(available)` would clamp the budget
        // straight back to the non-elastic value and lend nothing. The correct
        // auto budget is the elastic `available` (resolved VRAM minus the floor
        // and recurrent state); the bytes above the floor are lent to weights and
        // reclaimed by KV growth on demand (issue #857).
        //
        // But do not lend to the last byte: keep a device headroom margin unlent
        // as a high-water mark below the managed no-spill limit, because on WDDM
        // a device pushed near full may have physical granules paged to host RAM
        // by the OS — a spill our ledger cannot see. The margin never drops the
        // budget below what the static full-context reservation would have
        // granted, so elastic lending is never a regression versus baseline.
        let headroom = elastic_lending_headroom_bytes();
        let static_baseline_budget_bytes = resolved_vram_bytes.saturating_sub(
            native_kv_full_context_device_bytes.saturating_add(recurrent_device_bytes),
        );
        elastic_weight_budget_bytes(
            available_weight_offload_budget_bytes,
            static_baseline_budget_bytes,
            headroom,
        )
    } else {
        requested_weight_offload_budget_bytes.min(available_weight_offload_budget_bytes)
    };
    let adopted = native_session
        .set_weight_residency_budget(offload_device_budget_bytes)
        .context("setting native CUDA weight-offload budget after reserving room for KV")?
        .unwrap_or(offload_device_budget_bytes);
    resolution.policy.device_budget_bytes = Some(adopted);

    if resolution.auto_enabled_from_vram_limit {
        tracing::info!(
            model_weight_bytes,
            resolved_vram_bytes,
            required_device_non_weight_bytes,
            native_kv_bytes = native_kv_device_bytes,
            recurrent_state_bytes = recurrent_device_bytes,
            minimum_useful_weight_budget_bytes,
            elastic_lending,
            elastic_lending_headroom_bytes = if elastic_lending {
                elastic_lending_headroom_bytes()
            } else {
                0
            },
            offload_device_budget_bytes = adopted,
            "enabled CUDA weight offload because model weights exceed the resolved device budget"
        );
    }

    Ok(Some(resolution.policy))
}

fn fail_explicit_vram_limit_without_offload(
    plan: &MemoryStrategyPlan,
    device_weights_are_selected: bool,
) -> anyhow::Result<()> {
    if !device_weights_are_selected {
        return Ok(());
    }
    if !plan.runtime_application().weight_offload_enabled {
        return Ok(());
    }
    let resolved_vram_bytes = plan.resolved_device_budget_bytes.unwrap_or(0);
    let package_bytes = plan.total_weight_bytes;
    anyhow::bail!(
        "model weights require {package_bytes} bytes of device memory, but --vram-limit / \
         serving.memory.limits.vram_limit allows {resolved_vram_bytes} bytes and this backend \
         cannot automatically offload weights; select the native CUDA backend for automatic \
         weight offload or raise the VRAM limit"
    );
}

fn allocate_kv_cache(
    config: &EngineConfig,
    kv_model: Option<&KvModelInfo>,
    governor: &EngineResourceGovernor,
) -> anyhow::Result<PagedKvCache> {
    let budget = governor.snapshot().derived_budget;
    if let Some(kv_model) = kv_model {
        let num_pages = kv_pages_for_budget(
            budget.kv_bytes,
            governor.snapshot().resolved_limits.host_ram_bytes,
            config.scheduler.max_total_tokens,
            kv_model.tensor_config.page_size,
            kv_model.tensor_config.dtype,
            &kv_model.layer_configs,
        );
        let mut span = nxrt_ort::prof_span!("engine.kv_cache_alloc");
        span.set_arg("page_size", kv_model.tensor_config.page_size as u64);
        span.set_arg("num_gpu_pages", num_pages as u64);
        span.set_arg("kv_budget_bytes", budget.kv_bytes);
        span.set_arg("layers", kv_model.layer_configs.len() as u64);
        // The paged tensor layout is derived from present-KV outputs: each
        // layer has key/value tensors shaped like [batch, kv_heads, seq, head_dim].
        // Per-layer geometry (heterogeneous head_dim across layers, e.g. the
        // Gemma-4 sliding/full split) is fed from the model's own KV output
        // shapes so mixed-geometry models page correctly.
        governor.plan().kv_pool(
            Holder::KvPool,
            kv_model.tensor_config.page_size,
            kv_model.tensor_config.dtype,
            kv_model.layer_configs.clone(),
            num_pages,
        )
        .with_context(|| {
            format!(
                "cannot allocate the KV page pool: {num_pages} page(s) of {} token(s) across {} \
                 layer(s) do not fit the {} byte KV budget; lower the context length, raise the \
                 device limit, or use a smaller KV precision",
                kv_model.tensor_config.page_size,
                kv_model.layer_configs.len(),
                budget.kv_bytes,
            )
        })
    } else {
        let mut span = nxrt_ort::prof_span!("engine.kv_cache_alloc");
        span.set_arg("page_size", config.page_size as u64);
        span.set_arg("num_gpu_pages", BOOKKEEPING_POOL_PAGES as u64);
        Ok(PagedKvCache::new(config.page_size, BOOKKEEPING_POOL_PAGES))
    }
}

fn resolve_speculative_mode(
    requested_mode: SpeculativeMode,
    draft_present: bool,
) -> anyhow::Result<(SpeculativeMode, Option<ResolvedMtpConfig>)> {
    let (speculative_mode, resolved_mtp_config) = match requested_mode {
        SpeculativeMode::None if draft_present => (SpeculativeMode::DraftModel, None),
        SpeculativeMode::None => (SpeculativeMode::None, None),
        SpeculativeMode::Mtp(config) => (
            SpeculativeMode::Mtp(config.clone()),
            Some(ResolvedMtpConfig::from_manual(config)),
        ),
        mode => (mode, None),
    };
    if let SpeculativeMode::PromptLookup { ngram, max_tokens } = &speculative_mode
        && (*ngram == 0 || *max_tokens == 0)
    {
        anyhow::bail!("prompt-lookup ngram and max_tokens must be greater than zero");
    }
    Ok((speculative_mode, resolved_mtp_config))
}

fn load_mtp_model(
    resolved_mtp_config: Option<ResolvedMtpConfig>,
    session: &Session,
    environment: &Environment,
    session_options: &SessionOptions,
    model_directory: &ModelDirectory,
) -> anyhow::Result<Option<MtpModel>> {
    let mtp = if let Some(mtp_config) = resolved_mtp_config {
        validate_resolved_mtp_config(&mtp_config)?;
        if mtp_config.cache_scope() == MtpCacheScope::AcceptedPrefix
            || mtp_config.kernel_state_lifetime
                == nxrt_metadata::MtpKernelStateLifetime::AcceptedPrefix
        {
            anyhow::bail!(
                "MTP kv_mode accepted_prefix remains gated: this Engine backend has not admitted the complete target-history, KV/cursor, cancellation, correction-input replay and portable participant; preserve the declared contract and select a profile with complete validated alignment support"
            );
        }
        let hidden_output = session
            .outputs()
            .iter()
            .find(|output| output.name == mtp_config.public_config.target_hidden_output)
            .with_context(|| {
                format!(
                    "MTP target model must expose hidden-state output '{}'",
                    mtp_config.public_config.target_hidden_output
                )
            })?;
        if !matches!(
            hidden_output.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            anyhow::bail!(
                "MTP target hidden-state output '{}' must be Float32, Float16, or BFloat16, got {:?}",
                hidden_output.name,
                hidden_output.dtype
            );
        }
        match mtp_config.target_hidden_layout {
            MtpHiddenLayout::Bsh
                if hidden_output.shape.len() == 3
                    && hidden_output.shape.last().copied().filter(|dim| *dim > 0)
                        == Some(mtp_config.public_config.hidden_size as i64) => {}
            MtpHiddenLayout::Bshc
                if hidden_output.shape.len() == 4
                    && hidden_output.shape[2] == mtp_config.hc_mult as i64
                    && hidden_output.shape[3] == mtp_config.public_config.hidden_size as i64 => {}
            _ => anyhow::bail!(
                "MTP target hidden-state output '{}' shape {:?} does not match configured {:?} with hc_mult {} and hidden size {}",
                hidden_output.name,
                hidden_output.shape,
                mtp_config.target_hidden_layout,
                mtp_config.hc_mult,
                mtp_config.public_config.hidden_size
            ),
        }
        let head = MtpHeadModel::Ort(Arc::new(
            Session::new(
                environment,
                &mtp_config.public_config.head_model,
                session_options.clone(),
            )
            .context("load the selected ORT reference MTP head")?,
        ));
        Some(build_mtp_model_from_resolved(
            mtp_config,
            head,
            // The ORT target path has no native projection device; a quantised
            // shared LM-head therefore still fails fast in the adapter loader,
            // preserving the existing ORT-backend behaviour exactly.
            None,
            || {
                nxrt_loader::load_model_with_weights(
                    &model_directory.model_path,
                    &session_options.onnx_load_limits,
                )
                .map(|(_, store)| store)
                .with_context(|| {
                    format!(
                        "load original ORT-reference MTP target initializer source '{}'",
                        model_directory.model_path.display()
                    )
                })
            },
            F32WeightAllocator::standalone(),
            #[cfg(feature = "native-backend")]
            None,
        )?)
    } else {
        None
    };
    Ok(mtp)
}

/// Build shared embedding/projection and validate the resolved head executor.
/// Target hidden metadata is validated by the caller for its selected backend.
/// Resolve the original source only if the declared weights need it, after
/// existing head/configuration validation. Native supplies its already-loaded
/// canonical store; the reference backend performs one canonical cold load.
fn build_mtp_model_from_resolved(
    mtp_config: ResolvedMtpConfig,
    head_session: MtpHeadModel,
    draft_projection: Option<crate::speculative::DraftProjection>,
    target_initializers: impl FnOnce() -> anyhow::Result<Arc<nxrt_loader::WeightStore>>,
    weight_allocator: F32WeightAllocator,
    #[cfg(feature = "native-backend")] native_target: Option<
        &crate::native_decode::NativeDecodeSession,
    >,
) -> anyhow::Result<MtpModel> {
    if (mtp_config.cache_scope() == MtpCacheScope::AcceptedPrefix
        || mtp_config.kernel_state_lifetime
            == nxrt_metadata::MtpKernelStateLifetime::AcceptedPrefix)
        && matches!(&head_session, MtpHeadModel::Ort(_))
    {
        anyhow::bail!(
            "Reference MTP kv_mode accepted_prefix remains gated: this backend has not admitted the complete target-history, KV/cursor, cancellation, correction-input replay and portable participant; preserve the declared contract and select a profile with complete validated alignment support"
        );
    }
    let decode_options = nxrt_ort::MtpDecodeOptions {
        kv_mode: mtp_config.public_config.kv_mode,
        batch_size: 1,
        hc_mult: mtp_config.hc_mult,
        hidden_state_rank4: mtp_config.target_hidden_layout == MtpHiddenLayout::Bshc,
        embedding_input: mtp_config.mtp_embedding_input.clone(),
        hidden_input: mtp_config.mtp_hidden_input.clone(),
        hidden_output: mtp_config.mtp_hidden_output.clone(),
        state_output: mtp_config.mtp_state_output.clone(),
    };
    let head_signature = head_session
        .decode_with_config(decode_options, &mtp_config)
        .context("inspect the selected MTP head metadata")?
        .signature()
        .clone();
    if head_signature.hidden_size != mtp_config.public_config.hidden_size {
        anyhow::bail!(
            "MTP head hidden size {} does not match configured target hidden size {}",
            head_signature.hidden_size,
            mtp_config.public_config.hidden_size
        );
    }
    let (embedder, lm_head) = match (&mtp_config.embedding_weights, &mtp_config.lm_head_weights) {
        (MtpWeightSource::File(embedding), MtpWeightSource::File(lm_head)) => (
            MtpEmbedder::Linear(
                LinearEmbedder::from_weights(
                    weight_allocator.read_matrix(
                        embedding,
                        mtp_config.public_config.vocab_size,
                        mtp_config.public_config.hidden_size,
                    )?,
                    mtp_config.public_config.vocab_size,
                    mtp_config.public_config.hidden_size,
                )
                .map_err(|error| anyhow::anyhow!("Invalid MTP embedding weights: {error}"))?,
            ),
            MtpLmHead::Linear(
                LinearLmHead::from_weights(
                    weight_allocator.read_matrix(
                        lm_head,
                        mtp_config.public_config.hidden_size,
                        mtp_config.public_config.vocab_size,
                    )?,
                    mtp_config.public_config.hidden_size,
                    mtp_config.public_config.vocab_size,
                )
                .map_err(|error| anyhow::anyhow!("Invalid MTP LM-head weights: {error}"))?,
            ),
        ),
        (
            MtpWeightSource::TargetInitializer(embedding),
            MtpWeightSource::TargetInitializer(lm_head),
        ) => {
            let (embedder, lm_head, vocab_size) = load_target_initializer_adapters(
                target_initializers()?,
                embedding,
                lm_head,
                mtp_config.public_config.hidden_size,
                draft_projection,
            )?;
            if vocab_size != mtp_config.public_config.vocab_size {
                anyhow::bail!(
                    "MTP target initializer vocabulary {vocab_size} does not match configured vocabulary {}",
                    mtp_config.public_config.vocab_size
                );
            }
            (embedder, lm_head)
        }
        _ => anyhow::bail!(
            "MTP embedding_weights and lm_head_weights must both use files or both use target initializers"
        ),
    };
    #[cfg(feature = "native-backend")]
    let native_portable_binding=match &head_session {
        MtpHeadModel::Native(head)=>head.portable_artifact_identity().map(|identity|crate::speculative::mtp_execution_identity(&embedder,&lm_head,&mtp_config,identity)).transpose()
            .context("fix complete Native MTP graph/projection/port/cell initialization identity from its actual immutable loaded owners")?,
        MtpHeadModel::Ort(_)=>None,
    };
    #[cfg(feature = "native-backend")]
    let native_owner = MtpModel::prepare_native_owner(
        &head_session,
        &mtp_config,
        &embedder,
        &lm_head,
        native_target,
    )?;
    Ok(MtpModel {
        #[cfg(feature = "native-backend")]
        native_portable_binding,
        #[cfg(feature = "native-backend")]
        native_owner,
        config: mtp_config.public_config.clone(),
        runtime_config: mtp_config.clone(),
        session: head_session,
        embedder,
        lm_head,
        hidden_output: mtp_config.public_config.target_hidden_output.clone(),
        kv_mode: mtp_config.public_config.kv_mode,
        num_speculative_tokens: mtp_config.public_config.num_speculative_tokens,
    })
}

/// Resolve an enabled declared head on the selected Native executor, without
/// creating an ORT environment or reference session.
#[cfg(feature = "native-backend")]
struct NativeMtpPackage<'a> {
    onnx_load_limits: &'a nxrt_loader::OnnxLoadLimits,
    target_initializers: Arc<nxrt_loader::WeightStore>,
    mapping_admission: Option<Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>>,
    directory: &'a ModelDirectory,
    graph_weights: &'a crate::keyed_weights::GraphWeightFiles,
    portable_files: bool,
    file_policy: crate::NativeStateFilePolicy,
    target: &'a crate::native_decode::NativeDecodeSession,
}

#[cfg(feature = "native-backend")]
fn resolve_native_mtp_proposer_config(
    metadata: &InferenceMetadata,
    directory: &ModelDirectory,
    config: &EngineConfig,
) -> anyhow::Result<Option<ResolvedMtpConfig>> {
    let explicitly_selected = matches!(&config.speculative_mode, SpeculativeMode::Mtp(_));
    let selected = explicitly_selected
        || (config.auto_enable_mtp
            && config.draft_model.is_none()
            && matches!(&config.speculative_mode, SpeculativeMode::None)
            && metadata
                .speculative
                .as_ref()
                .is_some_and(|contract| contract.distribution_preserving));
    if !selected {
        return Ok(None);
    }
    let contract = metadata.speculative.as_ref().filter(|contract| {
        matches!(
            contract.proposal_execution,
            nxrt_metadata::SpeculativeProposalExecution::Mtp { .. }
        )
    });
    if contract.is_none() {
        anyhow::ensure!(
            !explicitly_selected,
            "MTP was requested but this package declares no canonical MTP proposal contract; declare speculative.proposal_execution.kind: mtp before selecting it"
        );
        return Ok(None);
    }
    let vocab = metadata.model.as_ref().and_then(|model| model.vocab_size).filter(|&value| value > 0).context("selected Native MTP contract needs its actual target vocabulary; declare model.vocab_size")?;
    let resolved = ResolvedMtpConfig::from_canonical_metadata(
        metadata,
        &directory.root,
        vocab,
        config.num_speculative_tokens,
    )?;
    validate_resolved_mtp_config(&resolved)?;
    Ok(Some(resolved))
}

#[cfg(feature = "native-backend")]
fn load_native_mtp_proposer(
    package: NativeMtpPackage<'_>,
    device: &crate::native_decode::NativeDecodeDevice,
    draft_projection: impl FnOnce() -> anyhow::Result<crate::speculative::DraftProjection>,
    resolved: Option<ResolvedMtpConfig>,
) -> anyhow::Result<Option<MtpModel>> {
    let NativeMtpPackage {
        onnx_load_limits,
        target_initializers,
        mapping_admission,
        directory: model_directory,
        graph_weights,
        portable_files,
        file_policy,
        target,
    } = package;
    let Some(resolved) = resolved else {
        return Ok(None);
    };
    resolved.require_native_target_replay(target).context(
        "admit the actual Native target undo/replay authority before loading its MTP participant",
    )?;
    let state_scope = target.semantic_payload_scope()?;
    validate_native_mtp_hidden_output(&model_directory.model_path, &resolved, onnx_load_limits)?;
    let portable_files = if portable_files {
        match file_policy {
            crate::NativeStateFilePolicy::Required => {
                resolved.require_native_state_contract().context(
                    "native_state_files=Required needs the complete loaded MTP state participant",
                )?;
                true
            }
            crate::NativeStateFilePolicy::WhenSupported => {
                resolved.require_native_state_contract().is_ok()
            }
            crate::NativeStateFilePolicy::Disabled => false,
        }
    } else {
        false
    };

    // Resolve managed auxiliary resources only after the metadata has enabled
    // and validated this proposer. Plain Native loads need no auxiliary domain.
    let draft_projection = draft_projection()?;
    // Only an actually enabled independent head opts into managed ordinary
    // buffers. Reuse its real auxiliary authority/process owner; plain Native
    // target loads retain their configured allocation policy.
    let resources = draft_projection.cpu_resources.clone();
    let weight_allocator = F32WeightAllocator::from_cpu_resources(&draft_projection.cpu_resources);
    let head = MtpHeadModel::Native(
        crate::pipeline::NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
            onnx_load_limits,
            component_name: "mtp_head",
            path: &resolved.public_config.head_model,
            package_root: &model_directory.root,
            graph_weights,
            device,
            resources,
            mapping_admission,
            portable_files,
        })
        .context("load the metadata-declared Native MTP head")?,
    );
    if let MtpHeadModel::Native(head) = &head {
        head.bind_semantic_payload_scope(state_scope.clone())
            .context("bind the target's actual Host/process scope before preparing the original Native MTP participant")?;
    }
    let model = build_mtp_model_from_resolved(
        resolved,
        head,
        Some(draft_projection),
        || Ok(target_initializers),
        weight_allocator,
        Some(target),
    )?;
    Ok(Some(model))
}

/// Validate the target decoder's hidden-state seed output against the target
/// ONNX graph for the native MTP path — the analogue of [`load_mtp_model`]'s
/// ORT-`Session` validation, but reading only the declared hidden port from the
/// graph so the 17GB target is never loaded into ORT just to be inspected.
#[cfg(feature = "native-backend")]
fn validate_native_mtp_hidden_output(
    model_path: &Path,
    mtp_config: &ResolvedMtpConfig,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> anyhow::Result<()> {
    let hidden_name = mtp_config.public_config.target_hidden_output.clone();
    use nxrt_model_io::GraphIo as _;
    let graph_io = nxrt_model_io::graph_io_from_model_path_for_names(
        model_path,
        &[],
        std::slice::from_ref(&hidden_name),
        limits,
    )
    .map_err(|error| {
        anyhow::anyhow!("read native MTP target hidden output '{hidden_name}': {error}")
    })?;
    let hidden_output = graph_io
        .outputs()
        .iter()
        .find(|output| output.name == hidden_name)
        .with_context(|| {
            format!("native MTP target model must expose hidden-state output '{hidden_name}'")
        })?;
    if !matches!(
        hidden_output.dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        anyhow::bail!(
            "native MTP target hidden-state output '{hidden_name}' must be Float32, Float16, or BFloat16, got {:?}",
            hidden_output.dtype
        );
    }
    let hidden_size = mtp_config.public_config.hidden_size as i64;
    let matches_layout = match mtp_config.target_hidden_layout {
        MtpHiddenLayout::Bsh => {
            hidden_output.shape.len() == 3
                && hidden_output.shape.last().copied().filter(|dim| *dim > 0) == Some(hidden_size)
        }
        MtpHiddenLayout::Bshc => {
            hidden_output.shape.len() == 4
                && hidden_output.shape[2] == mtp_config.hc_mult as i64
                && hidden_output.shape[3] == hidden_size
        }
    };
    if !matches_layout {
        anyhow::bail!(
            "native MTP target hidden-state output '{hidden_name}' shape {:?} does not match configured {:?} with hc_mult {} and hidden size {}",
            hidden_output.shape,
            mtp_config.target_hidden_layout,
            mtp_config.hc_mult,
            mtp_config.public_config.hidden_size
        );
    }
    Ok(())
}

fn load_eagle3_model(
    speculative_mode: &SpeculativeMode,
    session: &Session,
    environment: &Environment,
    session_options: &SessionOptions,
) -> anyhow::Result<Option<Eagle3Model>> {
    let eagle3 = if let SpeculativeMode::Eagle3(eagle_config) = speculative_mode {
        crate::config::validate_eagle3_config(eagle_config)?;
        let mut target_activation_dtype = None;
        for output_name in &eagle_config.target_hidden_outputs {
            let hidden_output = session
                .outputs()
                .iter()
                .find(|output| output.name == *output_name)
                .with_context(|| {
                    format!("EAGLE-3 target model must expose hidden-state output '{output_name}'")
                })?;
            if !matches!(
                hidden_output.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            ) {
                anyhow::bail!(
                    "chained proposer target context '{}' must be Float32, Float16, or BFloat16, got {:?}",
                    hidden_output.name,
                    hidden_output.dtype
                );
            }
            if let Some(dtype) = target_activation_dtype {
                if hidden_output.dtype != dtype {
                    anyhow::bail!(
                        "chained proposer target context outputs must share one dtype; '{}' is {:?}, expected {:?}",
                        hidden_output.name,
                        hidden_output.dtype,
                        dtype
                    );
                }
            } else {
                target_activation_dtype = Some(hidden_output.dtype);
            }
            if hidden_output.shape.last().copied().filter(|dim| *dim > 0)
                != Some(eagle_config.hidden_size as i64)
            {
                anyhow::bail!(
                    "EAGLE-3 target hidden-state output '{}' shape {:?} does not end in configured hidden size {}",
                    hidden_output.name,
                    hidden_output.shape,
                    eagle_config.hidden_size
                );
            }
        }
        let head_session = Arc::new(
            Session::new(
                environment,
                &eagle_config.head_model,
                session_options.clone(),
            )
            .map_err(|error| anyhow::anyhow!("Failed to load EAGLE-3 head: {error}"))?,
        );
        let head_signature = Eagle3DecodeSession::detect(head_session.as_ref())
            .map_err(|error| anyhow::anyhow!("Failed to inspect EAGLE-3 head: {error}"))?
            .context("configured EAGLE-3 head model does not expose EAGLE-3 head I/O")?;
        if head_signature.hidden_size != eagle_config.hidden_size {
            anyhow::bail!(
                "EAGLE-3 head hidden size {} does not match configured target hidden size {}",
                head_signature.hidden_size,
                eagle_config.hidden_size
            );
        }
        if Some(head_signature.activation_dtype) != target_activation_dtype {
            anyhow::bail!(
                "chained proposer activation dtype {:?} does not match target context dtype {:?}",
                head_signature.activation_dtype,
                target_activation_dtype
            );
        }
        let expected_fused=eagle_config.hidden_size.checked_mul(eagle_config.target_hidden_outputs.len()).context("EAGLE configured feature count/hidden width overflows; reduce the declared input geometry")?;
        if head_signature.fused_hidden_size != expected_fused {
            anyhow::bail!(
                "EAGLE-3 head fused hidden size {} does not match the declared target feature inventory totaling {}",
                head_signature.fused_hidden_size,
                expected_fused
            );
        }
        if head_signature.draft_vocab_size > eagle_config.vocab_size {
            anyhow::bail!(
                "EAGLE-3 draft vocabulary {} exceeds target embedding vocabulary {}",
                head_signature.draft_vocab_size,
                eagle_config.vocab_size
            );
        }
        let embedding = F32WeightAllocator::standalone().read_matrix(
            &eagle_config.embedding_weights,
            eagle_config.vocab_size,
            eagle_config.hidden_size,
        )?;
        let token_map = eagle_config
            .token_map
            .as_ref()
            .map(|path| {
                let bytes = std::fs::read(path).with_context(|| {
                    format!("Failed to read proposer vocabulary map '{}'", path.display())
                })?;
                if bytes.len() % std::mem::size_of::<i64>() != 0 {
                    anyhow::bail!(
                        "proposer vocabulary map '{}' has byte length {}, which is not divisible by 8",
                        path.display(),
                        bytes.len()
                    );
                }
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|bytes| {
                        let token = i64::from_le_bytes(*bytes);
                        TokenId::try_from(token).with_context(|| {
                            format!("mapped proposer token id {token} is outside the target range")
                        })
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
            })
            .transpose()?;
        if token_map
            .as_ref()
            .is_some_and(|map| map.len() < head_signature.draft_vocab_size)
        {
            anyhow::bail!("proposer vocabulary map has fewer entries than the draft vocabulary");
        }
        Some(Eagle3Model {
            config: eagle_config.clone(),
            session: head_session,
            embedder: LinearEmbedder::from_weights(
                embedding,
                eagle_config.vocab_size,
                eagle_config.hidden_size,
            )
            .map_err(|error| anyhow::anyhow!("Invalid EAGLE-3 embedding weights: {error}"))?,
            token_map,
            hidden_outputs: eagle_config.target_hidden_outputs.clone(),
            kv_mode: eagle_config.kv_mode,
            num_speculative_tokens: eagle_config.num_speculative_tokens,
        })
    } else {
        None
    };
    Ok(eagle3)
}

#[cfg(test)]
mod metadata_admission_tests {
    use super::*;

    #[test]
    fn candidate_tree_contract_is_refused_before_model_or_session_loading() {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/unsupported-candidate-tree");

        let Err(error) = Engine::from_dir(&fixture, EngineConfig::default()) else {
            panic!("a declared candidate tree must never fall through to plain generation");
        };
        let message = format!("{error:#}");
        assert!(
            message.contains("candidate-tree") && message.contains("onnx-genai.speculative@1"),
            "the refusal must identify the exact canonical declaration: {message}"
        );
        assert!(
            message.contains("cannot execute the declared candidate-tree variant")
                && message.contains("silently running plain, MTP, or DFlash generation"),
            "the refusal must explain why no model/session was loaded: {message}"
        );
        assert!(
            !message.contains("model.onnx"),
            "the candidate-tree admission guard must run before this fixture's intentionally \
             absent model artifact is inspected: {message}"
        );
    }

    #[test]
    fn structural_defect_still_fails_closed() {
        let metadata: InferenceMetadata = serde_yaml::from_str(
            r#"
schema_version: v1
pipeline:
  workflow:
    manifest: {}
    components:
      decoder:
        implementation: { kind: binding }
        ports: {}
    steps:
      - kind: invoke
        component: absent_component
"#,
        )
        .expect("metadata parses");

        let error = admit_inference_metadata(&metadata)
            .expect_err("a document that does not describe a runnable model must fail closed")
            .to_string();
        assert!(error.contains("Invalid inference metadata"), "{error}");
        assert!(
            error.contains("absent_component"),
            "the specific unknown-component defect must be named: {error}"
        );
    }

    #[test]
    fn declared_adapters_fail_closed_because_this_path_cannot_apply_them() {
        // The adapter service is a required semantic extension. This path
        // cannot execute it, so decoding as the base model is forbidden.
        let metadata: InferenceMetadata = serde_yaml::from_str(
            r#"
schema_version: v1
adapters:
  targets:
    kind: explicit
    manifest:
      targets:
        - id: projection
          component: model
          initializer: projection.weight
          layer_index: 0
          node_name: projection
          output_name: projection.output
          activation_dtype: float32
          input_features: 2
          output_features: 2
          rank: 2
          alpha: 4.0
  selection:
    kind: workflow_ports
    segments: request.lora_segments
    adapter_counts: request.lora_counts
    scales: request.lora_scales
    max_adapters: 2
  application_capability: onnx-genai.adapters@1
  artifacts:
    demo:
      index: 0
      identity: demo.peft
      version: "1"
      rank: 2
      alpha: 4.0
      dtype: float32
      weights:
        - location: adapters/demo/adapter_model.safetensors
          loader_capability: onnx-genai.adapters.hf-peft@1
          config_location: adapters/demo/adapter_config.json
          scale_encoding: alpha_over_rank
          format: hf_peft
      bindings: [{ target: projection, weight_key: projection }]
"#,
        )
        .expect("metadata parses");

        assert!(
            metadata.adapters.is_some(),
            "fixture must actually declare an adapter service"
        );

        let error = admit_inference_metadata(&metadata)
            .expect_err("an adapter package must not silently decode as the base model")
            .to_string();
        assert!(
            !error.contains("Invalid inference metadata"),
            "the fixture must be structurally valid so the adapter guard is what rejects it: \
             {error}"
        );
        assert!(
            error.contains("required semantic extension onnx-genai.adapters@1")
                && error.contains("base-model output"),
            "{error}"
        );
    }

    #[test]
    fn workflow_declared_parameter_overlay_also_fails_closed_without_an_adapter_service() {
        // A component adapter carries its own exact ABI/version. It remains a
        // required semantic extension even when no top-level adapter service is
        // present, so this bare path cannot pass it through as base-model work.
        let metadata: InferenceMetadata = serde_yaml::from_str(
            r#"
schema_version: v1
pipeline:
  workflow:
    manifest:
      adapter_abis:
        onnx-genai.parameter-overlay: "1"
    components:
      overlay:
        implementation:
          kind: adapter
          abi: onnx-genai.parameter-overlay
          version: "1"
        ports: {}
    steps:
      - kind: invoke
        component: overlay
"#,
        )
        .expect("metadata parses");

        assert!(
            metadata.adapters.is_none(),
            "this fixture must exercise the workflow-derived path, not the adapter service"
        );

        let error = admit_inference_metadata(&metadata)
            .expect_err("a workflow-declared parameter overlay must not decode as the base model")
            .to_string();
        assert!(
            !error.contains("Invalid inference metadata"),
            "the fixture must be structurally valid so the overlay guard is what rejects it: \
             {error}"
        );
        assert!(
            error.contains("required semantic extension onnx-genai.parameter-overlay@1")
                && error.contains("base-model output"),
            "{error}"
        );
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod mtp_seed_tests {
    use super::*;

    fn io_with_hidden_output(hidden_output: Option<&str>) -> nxrt_metadata::DecoderAbi {
        let mut value = serde_json::json!({});
        if let Some(name) = hidden_output {
            value["hidden_output"] = serde_json::json!(name);
        }
        serde_json::from_value(value).expect("model io spec parses")
    }

    /// The seed the sidecar names has to reach the ABI, or the native session
    /// never records the hidden state the draft head is supposed to consume.
    #[test]
    fn a_sidecar_seed_names_the_hidden_output_an_abi_left_unset() {
        let io = io_with_hidden_output(None);

        let seeded = decoder_io_seeded_with(&io, "hidden_states").expect("seed applies");

        assert_eq!(seeded.hidden_output.as_deref(), Some("hidden_states"));
    }

    /// A declared port is authoritative: a sidecar must not redirect the
    /// target's own contract at load time.
    #[test]
    fn a_declared_hidden_output_outranks_the_sidecar_seed() {
        let io = io_with_hidden_output(Some("last_hidden_state"));

        assert!(decoder_io_seeded_with(&io, "hidden_states").is_none());
    }

    /// An empty seed must decline rather than install `""`, which would read as
    /// a declared port everywhere downstream.
    #[test]
    fn an_unnamed_seed_declines_instead_of_declaring_an_empty_port() {
        let io = io_with_hidden_output(None);

        assert!(decoder_io_seeded_with(&io, "").is_none());
    }
}

#[cfg(test)]
mod decode_core_coverage_tests {
    use super::*;

    /// Every workflow this repository maintains, read from disk.
    ///
    /// The same corpus `decoder_recognizer_agreement.rs` walks, including the
    /// crate-local fixture directories, so the loader is checked against every
    /// package the metadata layer classifies rather than a subset of them.
    fn maintained_workflows() -> Vec<(String, nxrt_metadata::WorkflowSpec)> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut workflows = Vec::new();
        collect(&root, &root, &mut workflows);
        assert!(
            workflows.len() > 50,
            "the corpus walk found only {} workflows, so it is not walking the fixtures",
            workflows.len()
        );
        workflows
    }

    fn collect(
        directory: &Path,
        root: &Path,
        out: &mut Vec<(String, nxrt_metadata::WorkflowSpec)>,
    ) {
        const SKIPPED: &[&str] = &["target", ".git", ".github", "node_modules", "wiki"];

        let Ok(entries) = std::fs::read_dir(directory) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if path.is_dir() {
                if !SKIPPED.contains(&name.as_str()) {
                    collect(&path, root, out);
                }
                continue;
            }
            let recognized_extension = path.extension().is_some_and(|extension| {
                matches!(
                    extension.to_string_lossy().as_ref(),
                    "yaml" | "yml" | "json"
                )
            });
            let location = path.to_string_lossy().replace('\\', "/");
            let maintained_fixture = name.starts_with("inference_metadata")
                || location.contains("/tests/fixtures/")
                || location.contains("/examples/inference_metadata/");
            if !recognized_extension || !maintained_fixture {
                continue;
            }
            if let Some(pipeline) = nxrt_metadata::load_metadata(&path)
                .ok()
                .and_then(|metadata| metadata.pipeline)
            {
                let relative = path.strip_prefix(root).unwrap_or(&path);
                out.push((relative.display().to_string(), pipeline.workflow));
            }
        }
    }

    #[cfg(feature = "native-backend")]
    mod hosted_pcm_source {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_streaming_pcm.rs"
        ));
    }
    #[cfg(feature = "native-backend")]
    fn hosted_pcm_config() -> EngineConfig {
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        }
    }
    #[cfg(feature = "native-backend")]
    fn hosted_pcm_request() -> crate::GenerateRequest {
        let mut request = crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![0]));
        request.options.max_new_tokens = 2;
        request.options.stop_on_eos = false;
        request.options.greedy = true;
        request.options.temperature = 0.;
        request
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn original_hosted_decoder_keeps_composite_and_loaded_weights_for_structured_execution()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        hosted_pcm_source::build(
            root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            hosted_pcm_source::Options::default(),
        );
        let path = root.path().join("inference_metadata.yaml");
        let mut metadata: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
        let components = metadata["pipeline"]["workflow"]["components"]
            .as_mapping_mut()
            .unwrap();
        let mut decoder = components
            .remove(serde_yaml::Value::String("decoder".into()))
            .unwrap();
        decoder["implementation"]["artifact"] =
            serde_yaml::Value::String("actual-target.onnx.textproto".into());
        components.insert(serde_yaml::Value::String("actual_target".into()), decoder);
        std::fs::rename(
            root.path().join("model.onnx.textproto"),
            root.path().join("actual-target.onnx.textproto"),
        )?;
        for node in metadata["pipeline"]["workflow"]["steps"][0]["steps"]
            .as_sequence_mut()
            .unwrap()
        {
            if node["component"].as_str() == Some("decoder") {
                node["component"] = serde_yaml::Value::String("actual_target".into());
            }
        }
        // State-service component aliases are original ABI facts too.
        if let Some(groups) =
            metadata["pipeline"]["workflow"]["serving"]["state_service"]["groups"].as_mapping_mut()
        {
            for (_, group) in groups {
                if let Some(ports) = group["ports"].as_mapping_mut()
                    && let Some(value) = ports.remove(serde_yaml::Value::String("decoder".into()))
                {
                    ports.insert(serde_yaml::Value::String("actual_target".into()), value);
                }
            }
        }
        std::fs::write(&path, serde_yaml::to_string(&metadata)?)?;
        let metadata = nxrt_metadata::load_metadata(&path)?;
        let workflow = &metadata.pipeline.as_ref().unwrap().workflow;
        assert!(!nxrt_metadata::is_single_decoder_workflow(workflow));
        assert!(!Engine::decode_core_covers(workflow, None));
        assert_eq!(
            nxrt_metadata::classify_workflow(workflow).decoder_component(),
            Some("actual_target")
        );
        let mut engine = Engine::from_dir(root.path(), hosted_pcm_config())?;
        let native = engine
            .native_session
            .as_ref()
            .context("actual original hosted Native decoder was not bound")?;
        assert!(
            engine
                .workflow
                .structured_decoder_shares_loaded_weights(native)?
        );
        assert!(
            engine
                ._prepared_model
                .as_ref()
                .unwrap()
                .model_directory()
                .model_path
                .ends_with("actual-target.onnx.textproto")
        );
        assert!(!engine._prepared_model.as_ref().unwrap().is_imported());
        let before = engine.native_component_run_count().context(
            "actual hosted Native component counter is absent before structured execution",
        )?;
        let output = engine.run_generation_outputs(
            crate::pipeline::PipelineGenerateRequest::new(hosted_pcm_request()),
        )?;
        let audio = engine.encode_audio_output(
            &output,
            "audio",
            crate::pipeline::AudioOutputFormat::PcmF32Le,
        )?;
        let actual = audio
            .bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(actual, hosted_pcm_source::expected_f32(1, 2));
        assert_eq!(
            engine.native_component_run_count().context(
                "actual hosted Native component counter is absent after structured execution"
            )? - before,
            7,
            "one real empty-state initialization plus sequence inputs, structured decoder and waveform must execute in both iterations"
        );
        Ok(())
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn original_hosted_source_preserves_interpreted_route_outside_serving_loop_coverage()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        hosted_pcm_source::build(
            root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            hosted_pcm_source::Options::default(),
        );
        let path = root.path().join("inference_metadata.yaml");
        let mut metadata: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
        let body = metadata["pipeline"]["workflow"]["steps"][0]["steps"].clone();
        metadata["pipeline"]["workflow"]["steps"][0]["steps"] =
            serde_yaml::to_value(serde_json::json!([{"kind":"sequence","steps":body}]))?;
        std::fs::write(&path, serde_yaml::to_string(&metadata)?)?;
        assert!(
            crate::pipeline::PreparedFileWorkflow::resolve(
                root.path(),
                &hosted_pcm_config(),
                &SessionOptions::default(),
                &nxrt_ort::ModelPackageSelection::default()
            )?
            .is_none()
        );
        Ok(())
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn original_hosted_source_rejects_invalid_decoder_io_and_does_not_choose_two_decoders()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        hosted_pcm_source::build(
            root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            hosted_pcm_source::Options::default(),
        );
        let path = root.path().join("inference_metadata.yaml");
        let original = std::fs::read_to_string(&path)?;
        let mut metadata: serde_yaml::Value = serde_yaml::from_str(&original)?;
        let decoder = metadata["pipeline"]["workflow"]["components"]["decoder"].clone();
        metadata["pipeline"]["workflow"]["components"]["other_target"] = decoder;
        std::fs::write(&path, serde_yaml::to_string(&metadata)?)?;
        assert!(
            crate::pipeline::PreparedFileWorkflow::resolve(
                root.path(),
                &hosted_pcm_config(),
                &SessionOptions::default(),
                &nxrt_ort::ModelPackageSelection::default()
            )?
            .is_none()
        );
        let mut metadata: serde_yaml::Value = serde_yaml::from_str(&original)?;
        metadata["pipeline"]["workflow"]["components"]["decoder"]["ports"]["roles"]["nonexistent_logits"] =
            serde_yaml::Value::String("logits".into());
        std::fs::write(&path, serde_yaml::to_string(&metadata)?)?;
        let error = match crate::pipeline::PreparedFileWorkflow::resolve(
            root.path(),
            &hosted_pcm_config(),
            &SessionOptions::default(),
            &nxrt_ort::ModelPackageSelection::default(),
        ) {
            Err(error) => error,
            Ok(_) => anyhow::bail!("invalid original decoder roles were admitted"),
        };
        assert!(
            format!("{error:#}").contains("nonexistent_logits"),
            "{error:#}"
        );
        std::fs::write(&path, original)?;
        assert!(
            crate::pipeline::PreparedFileWorkflow::resolve(
                root.path(),
                &hosted_pcm_config(),
                &SessionOptions::default(),
                &nxrt_ort::ModelPackageSelection::default()
            )?
            .is_some()
        );
        Ok(())
    }

    /// The smallest complete single decoder: one ONNX graph, one runtime policy.
    fn single_decoder_workflow() -> nxrt_metadata::WorkflowSpec {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/inference_metadata.yaml");
        nxrt_metadata::load_metadata(&path)
            .expect("the tiny-llm fixture must load")
            .pipeline
            .expect("the tiny-llm fixture declares a workflow")
            .workflow
    }

    /// The loader never routes a package the metadata layer calls composite.
    ///
    /// The two adversarial shapes beneath it distinguish graph declarations
    /// that superficially resemble a supported single-decoder workflow.
    ///
    /// * *a decode contract with no roles* is the shape on which the loader's
    ///   own previous scan disagreed with the metadata layer, so restoring that
    ///   scan fails this assertion — verified by doing exactly that.
    /// * *a binding wearing the decoder's roles* is the shape on which
    ///   `origin/main`'s **pair** disagreed: the contract-only cover check said
    ///   "the decode core has this" while role recognition, which counted
    ///   bindings as candidates, called the package composite. It is carried
    ///   here so the loader is exercised on it too;
    ///   `decoder_recognizer_agreement.rs` pins the recognition half.
    #[test]
    fn nothing_the_decode_core_covers_is_composite_elsewhere() {
        let mut corpus = maintained_workflows();

        // A `binding` wearing the decoder's roles. The old recognizer counted
        // every component as a decoder candidate, so two candidates made
        // `sole_decoder_component` yield `None` and `is_single_decoder_workflow`
        // therefore say "not a single decoder" — not because the graph count
        // rose, but because the decoder had become ambiguous. The contract-only
        // cover check meanwhile still said "the decode core has this".
        let mut binding_decoy = single_decoder_workflow();
        let decoder_roles = binding_decoy.components["decoder"].ports.roles.clone();
        binding_decoy
            .components
            .get_mut("token_policy")
            .expect("the fixture declares a token policy")
            .ports
            .roles = decoder_roles;
        corpus.push((
            "a token policy wearing the decoder's roles".into(),
            binding_decoy,
        ));

        // A decode contract with no roles to drive it. The old cover check read
        // only the contract id, so it handed this to an executor that resolves
        // its ABI from the roles and would have found none.
        let mut contract_without_roles = single_decoder_workflow();
        contract_without_roles
            .components
            .get_mut("decoder")
            .expect("the fixture declares a decoder")
            .ports
            .roles = std::collections::BTreeMap::new();
        corpus.push((
            "a decoder declaring the contract but no roles".into(),
            contract_without_roles,
        ));

        for (name, workflow) in corpus {
            if Engine::decode_core_covers(&workflow, None) {
                assert!(
                    nxrt_metadata::is_single_decoder_workflow(&workflow),
                    "{name}: the loader chose the fused executor for a package the metadata, CLI \
                     and server layers do not call a single decoder",
                );
            }
        }
    }

    /// The loader declines a decode contract that has no roles behind it.
    ///
    /// Stated separately from the containment above because it is the stronger
    /// claim: not merely that the two layers agree, but that this shape is
    /// refused rather than routed to an executor with no ABI to drive it.
    #[test]
    fn the_loader_declines_a_decode_contract_with_no_roles() {
        let mut workflow = single_decoder_workflow();
        assert!(
            Engine::decode_core_covers(&workflow, None),
            "the unmodified fixture is exactly what the decode core covers",
        );
        workflow
            .components
            .get_mut("decoder")
            .expect("the fixture declares a decoder")
            .ports
            .roles = std::collections::BTreeMap::new();
        assert!(
            !Engine::decode_core_covers(&workflow, None),
            "a component naming the decode step without the roles that resolve its ABI must not \
             be handed to the fused executor",
        );
    }
}

#[cfg(test)]
mod pool_sizing_tests {
    use super::*;

    #[cfg(feature = "native-cuda")]
    fn cuda_plan(
        strategy: MemoryStrategy,
        total_weight_bytes: u64,
        resolved_device_budget_bytes: u64,
        application: MemoryPolicyApplication,
    ) -> MemoryStrategyPlan {
        let mut plan =
            MemoryStrategyPlan::unknown(total_weight_bytes, None, "CUDA policy test plan");
        plan.strategy = strategy;
        plan.inferred_strategy = strategy;
        plan.resolved_device_budget_bytes = Some(resolved_device_budget_bytes);
        plan.fits_resolved_device_budget = Some(total_weight_bytes <= resolved_device_budget_bytes);
        plan.application = application;
        plan
    }

    fn geometry(layers: usize) -> Vec<nxrt_kv::LayerTensorConfig> {
        (0..layers)
            .map(|_| nxrt_kv::LayerTensorConfig {
                num_kv_heads: 8,
                head_dim: 128,
            })
            .collect()
    }

    fn tiny_llm_model_path() -> anyhow::Result<std::path::PathBuf> {
        Ok(Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/model.onnx.textproto")
            .canonicalize()?)
    }

    fn tiny_llm_io() -> anyhow::Result<nxrt_metadata::DecoderAbi> {
        let metadata_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/inference_metadata.yaml")
            .canonicalize()?;
        let metadata = nxrt_metadata::load_metadata(&metadata_path)?;
        metadata
            .decoder_io()
            .cloned()
            .context("tiny-llm fixture must declare a decode ABI")
    }

    fn profile_json(name: &str) -> anyhow::Result<serde_json::Value> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/profiles")
            .join(name);
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read profile {}", path.display()))?;
        serde_json::from_str(&text)
            .with_context(|| format!("failed to parse profile {}", path.display()))
    }

    fn profile_u64(profile: &serde_json::Value, pointer: &str) -> anyhow::Result<u64> {
        profile
            .pointer(pointer)
            .and_then(serde_json::Value::as_u64)
            .with_context(|| format!("profile field {pointer} must be a u64"))
    }

    #[test]
    fn native_graph_io_kv_page_cost_matches_ort_session_for_same_model() -> anyhow::Result<()> {
        let model_path = tiny_llm_model_path()?;
        let io = tiny_llm_io()?;
        let config = EngineConfig::default();

        let environment = Environment::new("onnx-genai-engine-native-kv-geometry-test")
            .map_err(|e| anyhow::anyhow!("Failed to create ORT environment: {e}"))?;
        let session = Session::new(&environment, &model_path, SessionOptions::default())
            .map_err(|e| anyhow::anyhow!("Failed to load ORT fixture session: {e}"))?;
        let ort_kv_model =
            infer_kv_model_info(&session, Some(&io), config.page_size, config.kv_cache_dtype)?
                .context("ORT fixture session should expose KV geometry")?;

        let native_graph_io = nxrt_model_io::graph_io_from_model_path(
            &model_path,
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .map_err(|e| anyhow::anyhow!("Failed to read native fixture graph I/O metadata: {e}"))?;
        let native_kv_model = infer_kv_model_info(
            &native_graph_io,
            Some(&io),
            config.page_size,
            config.kv_cache_dtype,
        )?
        .context("native graph I/O should expose KV geometry")?;

        let ort_config = governor_kv_config(Some(&ort_kv_model), &config)?;
        let native_config = governor_native_kv_config(Some(&native_kv_model), &config)?;

        assert_eq!(native_config.page_size_bytes, ort_config.page_size_bytes);
        assert_eq!(
            native_config.bytes_per_token(),
            ort_config.bytes_per_token()
        );
        assert_ne!(
            native_config.page_size_bytes,
            Some(config.page_size as u64),
            "KV page byte size must not be the token count"
        );
        assert!(
            native_config
                .bytes_per_token()
                .is_some_and(|bytes| bytes > 1),
            "KV bytes/token must come from real geometry, not the old 1 B/token fallback"
        );
        Ok(())
    }

    #[test]
    fn committed_native_profiles_use_ort_kv_page_geometry() -> anyhow::Result<()> {
        for (ort_name, native_name) in [
            ("qwen2.5-0.5b-cpu.json", "qwen2.5-0.5b-native.json"),
            ("qwen2.5-0.5b-metal.json", "qwen2.5-0.5b-native-mlx.json"),
            ("qwen2.5-0.5b-f16-cpu.json", "qwen2.5-0.5b-f16-native.json"),
        ] {
            let ort = profile_json(ort_name)?;
            let native = profile_json(native_name)?;
            let native_page_bytes = profile_u64(&native, "/device_memory_breakdown/kv_page_bytes")?;
            let native_tokens = profile_u64(&native, "/kv_cache_max_tokens")?;

            assert_eq!(
                native_page_bytes,
                profile_u64(&ort, "/device_memory_breakdown/kv_page_bytes")?,
                "{native_name} must report the same KV page byte geometry as {ort_name}"
            );
            assert_eq!(
                profile_u64(&native, "/device_memory_breakdown/kv_pages")?,
                profile_u64(&ort, "/device_memory_breakdown/kv_pages")?,
                "{native_name} must report the same derived KV page count as {ort_name}"
            );
            assert_eq!(
                native_tokens,
                profile_u64(&ort, "/kv_cache_max_tokens")?,
                "{native_name} must report the same derived KV token budget as {ort_name}"
            );
            assert_ne!(
                native_page_bytes, 16,
                "{native_name} must not store a token count in kv_page_bytes"
            );
            assert!(
                native_page_bytes.div_ceil(16) > 1,
                "{native_name} must not imply 1 B/token admission"
            );
        }
        Ok(())
    }

    /// The pool must never be sized by a budget divided by the wrong page size.
    ///
    /// `derived_budget.total_pages` divides the KV budget by the governor's
    /// page byte size. If that byte size ever came from a token-count
    /// placeholder, an 8 GiB device would resolve to ~483 million pages, and
    /// because the table pre-creates one `Page` per slot, building that pool
    /// exhausts the machine before any KV exists -- which is exactly how this
    /// was found, as a CI runner dying with SIGTERM mid-test.
    ///
    /// So the count has to come from the geometry the pages will really have,
    /// and the resulting pool has to fit the budget it was derived from.
    #[test]
    fn pages_derived_from_a_budget_produce_a_pool_that_fits_that_budget() {
        let configs = geometry(32);
        let dtype = nxrt_kv::KvDType::F32;
        for budget in [
            64 * 1024 * 1024u64,
            1024 * 1024 * 1024,
            8 * 1024 * 1024 * 1024,
        ] {
            let pages = kv_pages_for_budget(budget, u64::MAX, 1 << 20, 16, dtype, &configs);
            let quant = nxrt_kv::KvQuantConfig::homogeneous(dtype, configs.len());
            let planned = nxrt_kv::PageTable::planned_pool_bytes(16, pages, &configs, Some(&quant));
            assert!(
                planned <= budget,
                "a {budget} byte budget produced {pages} pages needing {planned} bytes"
            );
            assert!(pages >= 1, "a usable budget produced a pool with no pages");
        }
    }

    /// A budget too small for even one page still yields a usable pool.
    ///
    /// Returning zero pages would defer the failure to the first decode, which
    /// would simply cache nothing and look like a mysterious slowdown.
    #[test]
    fn a_budget_below_one_page_still_yields_one_page() {
        assert_eq!(
            kv_pages_for_budget(1, u64::MAX, 65536, 16, nxrt_kv::KvDType::F32, &geometry(32)),
            1
        );
    }

    /// Without geometry the pool is bookkeeping only and takes a fixed bound.
    #[test]
    fn a_pool_without_geometry_is_bounded_rather_than_derived() {
        assert_eq!(
            kv_pages_for_budget(
                8 * 1024 * 1024 * 1024,
                u64::MAX,
                65536,
                16,
                nxrt_kv::KvDType::F32,
                &[]
            ),
            BOOKKEEPING_POOL_PAGES
        );
    }
    /// A large budget must not become a large eager allocation.
    ///
    /// The page table materialises every page at construction, so sizing the
    /// pool by the *ceiling* claims the whole KV budget before a token is
    /// generated -- 8 GiB on an 8 GiB device. The budget is a limit, not a
    /// target; the scheduler's working set is the target. This caught a second
    /// bug after the first fix: engine tests went from ~2s to 872s because
    /// every engine built a pool sized to the entire device.
    #[test]
    fn a_huge_budget_does_not_produce_a_huge_pool() {
        let configs = geometry(32);
        let dtype = nxrt_kv::KvDType::F32;
        let working_set = 65_536;
        let pages = kv_pages_for_budget(
            64 * 1024 * 1024 * 1024,
            u64::MAX,
            working_set,
            16,
            dtype,
            &configs,
        );

        assert_eq!(
            pages,
            working_set / 16,
            "the pool should hold the scheduler's working set, not the whole budget"
        );

        let quant = nxrt_kv::KvQuantConfig::homogeneous(dtype, configs.len());
        let planned = nxrt_kv::PageTable::planned_pool_bytes(16, pages, &configs, Some(&quant));
        assert!(
            planned < 64 * 1024 * 1024 * 1024,
            "a 64 GiB budget produced a {planned} byte pool"
        );
    }

    /// A budget smaller than the working set still caps the pool.
    #[test]
    fn the_budget_still_caps_a_working_set_that_does_not_fit() {
        let configs = geometry(32);
        let dtype = nxrt_kv::KvDType::F32;
        let quant = nxrt_kv::KvQuantConfig::homogeneous(dtype, configs.len());
        let per_page = nxrt_kv::PageTable::planned_pool_bytes(16, 1, &configs, Some(&quant));
        let budget = per_page * 4;

        let pages = kv_pages_for_budget(budget, u64::MAX, 1 << 20, 16, dtype, &configs);
        assert_eq!(pages, 4, "the budget must cap a working set it cannot hold");
    }
    /// Host RAM caps the pool even when the KV budget would allow more.
    ///
    /// A page is a `Vec<f32>`, so a pool that fits the KV policy budget but not
    /// physical host memory still cannot be allocated. Charging only the KV
    /// budget would let a CPU deployment OOM while every counter reported
    /// headroom.
    #[test]
    fn host_memory_caps_the_pool_even_when_the_kv_budget_would_allow_more() {
        let configs = geometry(32);
        let dtype = nxrt_kv::KvDType::F32;
        let quant = nxrt_kv::KvQuantConfig::homogeneous(dtype, configs.len());
        let per_page = nxrt_kv::PageTable::planned_pool_bytes(16, 1, &configs, Some(&quant));

        let pages = kv_pages_for_budget(
            u64::MAX,     // KV policy budget: unlimited
            per_page * 3, // host RAM: three pages
            1 << 20,      // working set: far more than three pages
            16,
            dtype,
            &configs,
        );
        assert_eq!(pages, 3, "host memory did not cap the pool");
    }

    /// The working set bounds the pool only while it is the smallest term.
    ///
    /// Stated explicitly because the sibling test's name invites the opposite
    /// reading: when a ceiling binds, the pool still eagerly allocates up to
    /// that ceiling. That is the intended behaviour for a pre-allocated pool,
    /// but it is not the unconditional bound the phrase "does not produce a
    /// huge pool" suggests, so it is pinned rather than left to the reader.
    #[test]
    fn a_binding_ceiling_is_still_allocated_eagerly() {
        let configs = geometry(32);
        let dtype = nxrt_kv::KvDType::F32;
        let quant = nxrt_kv::KvQuantConfig::homogeneous(dtype, configs.len());
        let per_page = nxrt_kv::PageTable::planned_pool_bytes(16, 1, &configs, Some(&quant));

        let pages = kv_pages_for_budget(per_page * 64, u64::MAX, 1 << 30, 16, dtype, &configs);
        assert_eq!(
            pages, 64,
            "a binding budget should be taken in full, not reduced further"
        );
    }

    /// With offload off, the device holds the whole package.
    ///
    /// With it on, it does not -- that is what offload is for -- so reserving
    /// the package *and* letting the residency cache hold a slice of it counts
    /// the same bytes twice. On an 8 GiB card a 6 GiB model would reserve 6 GiB,
    /// leaving 2 GiB for KV, while the residency cache separately held up to
    /// its own budget of the same weights.
    #[test]
    fn offload_reserves_what_the_device_holds_not_the_whole_package() {
        let package = 6u64 << 30;

        assert_eq!(
            device_weight_reservation_for(package, None, None),
            package,
            "with offload off every weight is resident"
        );
        assert_eq!(
            device_weight_reservation_for(package, Some(2 << 30), None),
            2 << 30,
            "with offload on the device holds the residency budget, not the package"
        );
    }

    /// A budget larger than the model cannot be filled.
    ///
    /// The default is 4 GiB, so any model smaller than that would otherwise
    /// reserve more than it could possibly occupy -- and the reservation comes
    /// straight out of what KV is offered.
    #[test]
    fn a_budget_larger_than_the_model_reserves_only_the_model() {
        let package = 1u64 << 30;
        assert_eq!(
            device_weight_reservation_for(package, Some(4 << 30), None),
            package
        );
    }

    #[test]
    fn offload_startup_reservation_leaves_one_kv_page_unwarned() {
        assert_eq!(
            device_weight_reservation_for(10_000, Some(6_000), Some(128)),
            5_872,
            "the temporary startup claim must leave the governor a one-page KV floor; \
             the CUDA provider later adopts the full offload budget as the real claim"
        );
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_kv_reservation_uses_runtime_capacity_before_metadata() {
        let (max_len, source) = native_kv_reservation_max_context(
            Some((4096, "ONNX_GENAI_CUDA_KV_MAX_LEN".into())),
            Some(131_072),
        )
        .expect("runtime capacity should be available");

        assert_eq!(max_len, 4096);
        assert_eq!(source, "ONNX_GENAI_CUDA_KV_MAX_LEN");
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_kv_reservation_falls_back_to_metadata() {
        let (max_len, source) = native_kv_reservation_max_context(None, Some(131_072))
            .expect("metadata capacity should be available");

        assert_eq!(max_len, 131_072);
        assert_eq!(source, "model.max_sequence_length");
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_kv_reservation_ignores_unbounded_runtime_capacity_without_metadata() {
        assert_eq!(
            native_kv_reservation_max_context(Some((usize::MAX, "unbounded".into())), None),
            None
        );
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_kv_reservation_uses_metadata_after_unbounded_runtime_capacity() {
        let (max_len, source) = native_kv_reservation_max_context(
            Some((usize::MAX, "unbounded".into())),
            Some(131_072),
        )
        .expect("metadata capacity should be available");

        assert_eq!(max_len, 131_072);
        assert_eq!(source, "model.max_sequence_length");
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn elastic_lending_requires_reclaim_path_to_be_guaranteed() {
        // Elastic lending is only safe when the reclaim path exists, which is
        // exactly managed no-spill + an on-demand-committing arena + lending on.
        assert!(elastic_weight_lending_active(true, true, true));
        // Any missing precondition falls back to the static full-context
        // reservation that guarantees max context on its own.
        assert!(!elastic_weight_lending_active(false, true, true));
        assert!(!elastic_weight_lending_active(true, false, true));
        assert!(!elastic_weight_lending_active(true, true, false));
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn elastic_kv_floor_is_the_first_bucket_and_never_exceeds_max_context() {
        // The floor is exactly the engine's first KV bucket, capped at the
        // declared maximum, so the two stay single-sourced.
        let expected_large = nxrt_kv::kv_capacity_bucket(1, 8192).min(8192);
        assert_eq!(elastic_kv_floor_context(8192), expected_large);
        assert!(
            elastic_kv_floor_context(8192) < 8192,
            "a large context must lend most of its reservation"
        );
        // A context at or below the first bucket cannot be lent below itself.
        assert_eq!(elastic_kv_floor_context(64), 64);
        // The floor never exceeds the declared maximum.
        for max in [1usize, 100, 256, 1024, 8192, 131_072] {
            assert!(elastic_kv_floor_context(max) <= max, "max={max}");
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn elastic_weight_budget_leaves_headroom_and_never_regresses_below_baseline() {
        // resolved_vram=100, full-context KV reservation=40, floor=4.
        // elastic available = 100 - 4 = 96; static baseline = 100 - 40 = 60.
        let elastic_available = 96u64;
        let baseline = 60u64;

        // With a 10-byte headroom we lend up to the high-water mark, not the last
        // byte: 96 - 10 = 86, comfortably above the baseline and below available.
        let budget = elastic_weight_budget_bytes(elastic_available, baseline, 10);
        assert_eq!(budget, 86);
        assert!(budget < elastic_available, "headroom is kept unlent");
        assert!(
            budget > baseline,
            "still lends more than the static reservation"
        );

        // A headroom so large it would push below the static reservation is
        // clamped: elastic lending is never a regression versus baseline.
        let clamped = elastic_weight_budget_bytes(elastic_available, baseline, 90);
        assert_eq!(clamped, baseline);
        assert!(clamped >= baseline);

        // Zero headroom lends everything above the floor (opt-in maximal lending).
        assert_eq!(
            elastic_weight_budget_bytes(elastic_available, baseline, 0),
            elastic_available
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn elastic_lending_headroom_defaults_to_a_conservative_nonzero_margin() {
        // The default must be non-zero so we never lend to the last byte while
        // the WDDM granule-eviction question is open.
        const {
            assert!(DEFAULT_ELASTIC_LENDING_HEADROOM_BYTES > 0);
        }
        // The helper returns the default when the override is absent or
        // unparseable; in an unset environment that is the conservative default.
        if std::env::var_os(ELASTIC_LENDING_HEADROOM_BYTES_ENV).is_none() {
            assert_eq!(
                elastic_lending_headroom_bytes(),
                DEFAULT_ELASTIC_LENDING_HEADROOM_BYTES
            );
        }
    }

    #[test]
    fn explicit_vram_limit_fails_without_an_offload_capable_backend() {
        let mut plan = MemoryStrategyPlan::unknown(10_000, None, "test plan");
        plan.strategy = MemoryStrategy::DynamicWeightResidency;
        plan.resolved_device_budget_bytes = Some(6_000);
        let error = fail_explicit_vram_limit_without_offload(&plan, true)
            .unwrap_err()
            .to_string();

        assert!(error.contains("require 10000 bytes"), "{error}");
        assert!(error.contains("allows 6000 bytes"), "{error}");
        assert!(error.contains("automatically offload weights"), "{error}");
    }

    #[test]
    fn explicit_vram_limit_does_not_reject_host_only_execution() {
        let mut plan = MemoryStrategyPlan::unknown(10_000, None, "test plan");
        plan.strategy = MemoryStrategy::DynamicWeightResidency;
        plan.resolved_device_budget_bytes = Some(6_000);
        fail_explicit_vram_limit_without_offload(&plan, false)
            .expect("a VRAM limit should not reject a host-only execution provider");
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn explicit_vram_limit_auto_enables_cuda_weight_offload() {
        let plan = cuda_plan(
            MemoryStrategy::DynamicWeightResidency,
            10_000,
            6_000,
            MemoryPolicyApplication {
                weight_offload_enabled: true,
                device_budget_bytes: Some(6_000),
                scan_resistant_dense: true,
                managed_no_spill: true,
                managed_limit_bytes: Some(6_000),
                device_budget_is_override: false,
                auto_enabled_from_vram_limit: true,
            },
        );
        let policy = cuda_offload_resolution_from_plan(
            &crate::native_decode::NativeDecodeDevice::Cuda { index: Some(0) },
            &plan,
        )
        .expect("weights above an explicit CUDA VRAM limit should enable offload");

        assert!(policy.policy.enabled);
        assert!(policy.policy.managed_no_spill);
        assert_eq!(policy.policy.managed_limit_bytes, Some(6_000));
        assert_eq!(policy.policy.device_budget_bytes, Some(6_000));
        assert!(!policy.policy.async_pagein, "prefetch remains disabled");
        assert!(policy.auto_enabled_from_vram_limit);
        assert!(uses_governed_physical_pool(Some(policy), true, false));
        assert_eq!(
            cuda_weight_startup_reservation(10_000, Some(policy), true, None),
            0
        );
        assert!(
            !uses_governed_physical_pool(Some(policy), false, false),
            "the lending opt-out must preserve the compatibility reservation path"
        );
        assert_eq!(
            cuda_weight_startup_reservation(10_000, Some(policy), false, None),
            6_000,
            "the non-pool offload path keeps its existing device-budget reservation"
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn explicit_weight_offload_device_bytes_overrides_vram_limit_derivation() {
        let plan = cuda_plan(
            MemoryStrategy::DynamicWeightResidency,
            10_000,
            6_000,
            MemoryPolicyApplication {
                weight_offload_enabled: true,
                device_budget_bytes: Some(4_000),
                scan_resistant_dense: true,
                managed_no_spill: true,
                managed_limit_bytes: Some(6_000),
                device_budget_is_override: true,
                auto_enabled_from_vram_limit: false,
            },
        );
        let policy = cuda_offload_resolution_from_plan(
            &crate::native_decode::NativeDecodeDevice::Cuda { index: Some(0) },
            &plan,
        )
        .expect("the explicit limit still triggers offload");

        assert_eq!(policy.policy.device_budget_bytes, Some(4_000));
        assert_eq!(policy.policy.managed_limit_bytes, Some(6_000));
        assert!(policy.device_budget_is_override);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn explicit_vram_limit_selects_managed_mode_even_when_weights_fit() {
        let plan = cuda_plan(
            MemoryStrategy::FullResident,
            10_000,
            12_000,
            MemoryPolicyApplication {
                weight_offload_enabled: false,
                device_budget_bytes: None,
                scan_resistant_dense: true,
                managed_no_spill: true,
                managed_limit_bytes: Some(12_000),
                device_budget_is_override: false,
                auto_enabled_from_vram_limit: false,
            },
        );
        let policy = cuda_offload_resolution_from_plan(
            &crate::native_decode::NativeDecodeDevice::Cuda { index: Some(0) },
            &plan,
        )
        .expect("explicit byte limit selects managed allocation");
        assert!(!policy.policy.enabled);
        assert!(policy.policy.managed_no_spill);
        assert!(
            uses_governed_physical_pool(Some(policy), true, false),
            "managed VMM owns physical weight handles even when offload is unnecessary"
        );
        assert_eq!(
            cuda_weight_startup_reservation(10_000, Some(policy), true, Some(256)),
            0,
            "pool-owned resident weights must not also reserve package bytes"
        );
        assert!(
            !uses_governed_physical_pool(Some(policy), false, false),
            "lending opt-out keeps the resident package-reservation path"
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn resident_non_vmm_weights_keep_package_reservation() {
        let resolution = CudaOffloadResolution {
            policy: nxrt_ep_api::offload::DeviceOffloadPolicy {
                enabled: false,
                managed_no_spill: false,
                ..nxrt_ep_api::offload::DeviceOffloadPolicy::default()
            },
            device_budget_is_override: false,
            auto_enabled_from_vram_limit: false,
        };

        assert_eq!(
            cuda_weight_startup_reservation(10_000, Some(resolution), false, Some(256)),
            10_000
        );
    }

    #[test]
    #[cfg(feature = "native-backend")]
    fn native_state_only_scheduler_does_not_require_kv_geometry() {
        let mut scheduler = nxrt_scheduler::SchedulerConfig::default();
        let kv_config =
            governor_no_paged_kv_config(&EngineConfig::default()).expect("state-only KV config");

        populate_scheduler_bytes_per_token(&mut scheduler, kv_config)
            .expect("state-only native load keeps absent KV geometry valid");

        assert!(!kv_config.page_geometry_required);
        assert_eq!(scheduler.bytes_per_token, None);
    }
}

#[cfg(all(test, feature = "native-backend"))]
#[test]
fn scoped_plugin_source_domain_is_host_and_unscoped_domain_is_accelerator() {
    let mut device = crate::NativeDecodeDevice::Plugin {
        library: "not-loaded.dylib".into(),
        registration_name: None,
        session_options: Default::default(),
        provider_name: "SelectedPlugin".into(),
        require_full_graph: false,
        dimension_overrides: vec![],
        plugin_host_resources: Some(crate::NativePluginHostResources::Arenas(
            crate::NativePluginHostArenaCapacities {
                weights: nxrt_ep_api::CapacityRange::exact(1024),
                session_workspace: nxrt_ep_api::CapacityRange::exact(1024),
                step_workspace: nxrt_ep_api::CapacityRange::exact(1024),
            },
        )),
    };
    assert_eq!(
        native_device_domain(&device),
        DeviceCompatibilityDomain::Host
    );
    let crate::NativeDecodeDevice::Plugin {
        plugin_host_resources,
        ..
    } = &mut device
    else {
        unreachable!()
    };
    *plugin_host_resources = None;
    assert_eq!(
        native_device_domain(&device),
        DeviceCompatibilityDomain::Accelerator {
            backend: "selectedplugin".into(),
            index: 0,
        }
    );
}
