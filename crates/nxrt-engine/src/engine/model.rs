//! Core `Engine` struct and speculative model holder structs.

use super::*;

/// Error message used when the ORT decode backend is unexpectedly missing its
/// decoder session. Shared by [`Engine::ort_session`] and the few call sites
/// that must borrow the session field disjointly from other mutable fields.
pub(crate) const MISSING_ORT_SESSION: &str = "ORT backend must own a decoder session";

#[cfg(feature = "native-backend")]
pub(crate) type ExternalKvRequest = dyn Fn(
        &mut Engine,
        GenerateRequest,
        Option<&crate::pipeline::GenerationControl>,
        Option<&mut dyn FnMut()>,
        Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult>
    + Send
    + Sync;

/// The one generation runtime.
///
/// Every package declares `pipeline.workflow`, and every package executes it
/// through the interpreter held in [`Self::workflow`]. What differs between a
/// bare decoder and a composite pipeline is not *which runtime* executes it but
/// *which executor implements a declared step*: a component naming a contract
/// this runtime registered — `onnx-genai.autoregressive-decode`, above all — is
/// run by the fused decode session in the fields below, which owns paged KV,
/// the device sampling fast paths and the captured CUDA graph. A component
/// naming none is invoked generically from its artifact.
///
/// Callers (server, CLI, C ABI, benchmarks) hold one handle and never branch on
/// which kind of package they loaded, which is what the old
/// `Engine` / `PipelineEngine` split forced them to do.
pub struct Engine {
    pub(crate) context_limit: Option<std::num::NonZeroUsize>,
    #[cfg(feature = "workflow-test-support")]
    pub(crate) workflow_selection_test_gate: Option<crate::config::WorkflowSelectionTestGate>,
    #[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
    pub(crate) native_stream_test_gate: Option<crate::config::NativeStreamTestGate>,

    /// Runtime-only authority that binds prepared session forks to this engine.
    pub(crate) session_fork_origin: SessionForkOrigin,
    /// The interpreter that executes this package's declared workflow.
    ///
    /// Not optional: a package that declares no workflow does not load, so
    /// there is no state in which a request could reach a path that no longer
    /// exists.
    pub(crate) workflow: Box<crate::pipeline::WorkflowRuntime>,
    /// Resolved decoder execution backend.
    pub(crate) decode_backend: EngineDecodeBackend,
    /// Model inference metadata.
    pub(crate) metadata: InferenceMetadata,
    /// Validated execution hints embedded in the ONNX graph.
    pub(crate) metadata_hints: MetadataHints,
    /// KV cache manager.
    pub(crate) kv_cache: PagedKvCache,
    /// Shared-prefix cache for reusing paged KV across sessions.
    pub(crate) prefix_cache: PrefixCache,
    /// Token-only prefix index used by ORT-owned decode sessions until page import/export lands.
    /// KV tensor layout inferred from model present/past TensorInfo.
    pub(crate) kv_model: Option<KvModelInfo>,
    /// ORT decode path selected by model I/O introspection.
    pub(crate) decode_path: ModelDecodePath,
    /// Batch scheduler.
    pub(crate) scheduler: Scheduler,
    /// Per-device resource ceilings and shared scheduler byte budget.
    ///
    /// Exactly one exists per runtime — a second would double-count every
    /// reservation — which is why the workflow interpreter beside it holds
    /// none and this is not an `Option`.
    pub(crate) governor: Arc<EngineResourceGovernor>,
    /// Persistent multi-turn session state, keyed by session id.
    pub(crate) sessions: HashMap<SessionId, EngineSession>,
    /// Conversations continued through the interpreter's session-scoped state.
    ///
    /// A package whose components the interpreter invokes has no decode core to
    /// hold a paged KV sequence, but it still has sessions: its workflow may
    /// declare `scope: session` state, and the runtime keys that state by the
    /// id handed out here. The value is the logical token count so far, which
    /// is what a caller asking about a session wants to know.
    pub(crate) workflow_sessions: HashMap<SessionId, usize>,
    /// Mints worker-local interpreter session ids. The server qualifies these
    /// with `WorkerId`, so different workers may intentionally mint the same
    /// local id without aliasing conversations.
    pub(crate) workflow_session_ids: SharedSessionIds,
    /// Immutable ORT decoder model resource.
    ///
    /// Workers may clone this `Arc` without cloning mutable KV, bindings,
    /// allocators, device values, or graph-capture state.
    pub(crate) session: Option<Arc<Session>>,
    /// Native decoder session. Native execution is single-request and serialized
    /// by the server's fallback driver in this first milestone.
    #[cfg(feature = "native-backend")]
    pub(crate) native_session: Option<crate::native_decode::NativeDecodeSession>,
    #[cfg(feature = "native-backend")]
    pub(crate) resident_decoder_state: crate::native_decode::resident::ResidentState,
    #[cfg(feature = "native-backend")]
    pub(crate) native_adapters: Option<crate::pipeline::NativeAdapterRuntime>,
    /// Load-time static device/host placement plan for pageable weight layers.
    #[cfg(feature = "native-backend")]
    pub(crate) weight_placement: Option<WeightPlacementReport>,
    /// Memory strategy inferred at load before applying any strategy-specific policy.
    pub(crate) memory_strategy_plan: MemoryStrategyPlan,
    /// Multi-session native state: per-session token history keyed by session id.
    /// The active session (whose KV is loaded in `native_session`) is tracked by
    /// `native_active_session`. When switching, the engine re-prefills from the
    /// target session's token history.
    #[cfg(feature = "native-backend")]
    pub(crate) native_sessions: HashMap<SessionId, NativeSessionState>,
    /// Which native session currently has its KV state loaded in `native_session`.
    #[cfg(feature = "native-backend")]
    pub(crate) native_active_session: Option<SessionId>,
    /// Mints native session ids, in their own shared namespace.
    #[cfg(feature = "native-backend")]
    pub(crate) native_session_ids: SharedSessionIds,
    /// Monotonic counter for LRU access stamps. Kept separate from the id
    /// counter so that touching a session does not consume session ids.
    #[cfg(feature = "native-backend")]
    pub(crate) native_access_counter: u64,
    /// Implicit "default" native session used by the stateless `generate()` path
    /// for transparent KV reuse.
    #[cfg(feature = "native-backend")]
    pub(crate) native_default_session: Option<SessionId>,
    /// Maximum retained native session token histories before LRU eviction.
    #[cfg(feature = "native-backend")]
    pub(crate) native_max_sessions: usize,
    /// Native shared-KV proposer loaded from the same metadata contract.
    #[cfg(feature = "native-backend")]
    /// Native recurrent/past snapshots keyed by semantic token prefixes.
    #[cfg(feature = "native-backend")]
    pub(crate) native_recurrent_prefix_stats: RecurrentPrefixCacheStats,
    /// Optional two-tier RAM + SSD block-chained prefix & recurrent-sidecar
    /// cache store (active-trimmed KV + exact-boundary GDN/Conv/PLE sidecars).
    #[cfg(feature = "native-backend")]
    pub(crate) tiered_prefix_store: Option<Arc<nxrt_kv::TieredPrefixStore>>,
    /// Stable model source hint used to namespace tiered prefix blocks when
    /// `state_identity` is not computed.
    #[cfg(feature = "native-backend")]
    pub(crate) tiered_prefix_model_hint: Vec<u8>,
    /// Optional draft model used by the speculative decoding path.
    pub(crate) draft: Option<DraftModel>,
    /// Optional MTP head and target-side projections.
    pub(crate) ort_mtp: Option<MtpModel>,
    /// Exactly one separately mutable Native proposer is loaded at a time.
    #[cfg(feature = "native-backend")]
    pub(crate) native_proposer: Option<NativeProposerModel>,
    /// Zero-reload hot-switchable speculative proposer pool (MTP, DFlash2, EAGLE-3).
    pub(crate) proposer_pool: Arc<std::sync::Mutex<crate::speculative::pool::ProposerPool>>,
    /// Retained target device & GGUF import policy for hot-attaching sidecars
    /// onto an already-loaded Engine without reloading the trunk.
    #[cfg(feature = "native-backend")]
    pub(crate) sidecar_load_context: Option<SidecarLoadContext>,
    /// Optional EAGLE-3 head and target-side embedding.
    pub(crate) eagle3: Option<Eagle3Model>,
    /// Optional shared-KV draft proposer.
    /// Tokenizer loaded from the model directory.
    ///
    /// Absent for a workflow package that ships none (an image-generation
    /// pipeline, for instance): such a package never reaches the token decode
    /// path, and inventing an empty tokenizer would make that a runtime
    /// surprise instead of a load-time fact.
    pub(crate) tokenizer: Option<Arc<Tokenizer>>,
    /// Auto-detected fill-in-the-middle token configuration.
    pub(crate) fim_config: Option<FimConfig>,
    /// Default speculative draft width K.
    pub(crate) num_speculative_tokens: usize,
    /// Default speculative candidate source.
    pub(crate) speculative_mode: SpeculativeMode,
    /// Diagnostics from the most recent generation call.
    pub(crate) last_speculative_stats: SpeculativeStats,
    /// Optional distributed KV connector bridge (DESIGN §38, K3). Inert when
    /// configured as `Null` (the default), preserving in-process-only behavior.
    pub(crate) connector: ConnectorBridge,
    /// Keeps the one fixed-weight memory reservation alive until every engine
    /// sharing the immutable ORT session has dropped.
    pub(crate) _shared_memory_plan:
        Option<Arc<std::sync::Mutex<crate::engine::memory_plan::ModelMemoryPlan>>>,
    #[cfg(feature = "native-backend")]
    pub(crate) external_kv_request: Option<Arc<ExternalKvRequest>>,
    /// ORT environment — MUST be the LAST field so it (and the plugin EP factory it owns via
    /// RegisterExecutionProviderLibrary) drops AFTER every Session/draft/mtp/eagle3 field above.
    /// Rust drops struct fields in declaration order; if the env dropped first, ORT would tear down
    /// the plugin EP factory before the sessions, causing a teardown use-after-free (segfault) in
    /// the Metal/MLX plugin EP's allocator/data-transfer/context release path.
    ///
    /// Tests that exercise pre-session validation may set this to `None` so they
    /// stay model-free and do not touch the local ORT library.
    pub(crate) _prepared_model: Option<Arc<PreparedModel>>,
    pub(crate) _environment: Option<Arc<Environment>>,
}

impl Engine {
    /// Build the one runtime around an already-constructed workflow interpreter.
    ///
    /// The decode-core fields below it are inert for a workflow package: it owns
    /// no paged KV, no decoder session, and no scheduler of its own — its
    /// components own their caches and the interpreter drives them. They are
    /// real (not `Option`) values so the decode core needs no null checks on a
    /// path it never runs; the governor, memory plan, and backend are read back
    /// from the workflow so a caller sees one authoritative answer.
    pub(crate) fn from_workflow(
        workflow: crate::pipeline::WorkflowRuntime,
        governor: EngineResourceGovernor,
        context_limit: Option<std::num::NonZeroUsize>,
    ) -> anyhow::Result<Box<Self>> {
        let decode_backend = workflow.decode_backend();
        let memory_strategy_plan = workflow.memory_strategy_plan().clone();
        let metadata = workflow
            .models()
            .directory
            .metadata
            .clone()
            .unwrap_or_default();
        // The package's tokenizer stays owned by `PipelineModels`; text
        // tokenization for a workflow package is served from there rather than
        // duplicated into the decode core.
        Ok(Box::new(Engine {
            context_limit,
            #[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
            native_stream_test_gate: None,
            #[cfg(feature = "workflow-test-support")]
            workflow_selection_test_gate: None,
            session_fork_origin: SessionForkOrigin::new(),
            workflow: Box::new(workflow),
            decode_backend,
            metadata,
            metadata_hints: MetadataHints::default(),
            kv_cache: PagedKvCache::new(1, 1),
            prefix_cache: PrefixCache::new(),
            kv_model: None,
            decode_path: ModelDecodePath::Generic,
            scheduler: Scheduler::new(nxrt_scheduler::SchedulerConfig::default()),
            governor: Arc::new(governor),
            sessions: HashMap::new(),
            workflow_sessions: HashMap::new(),
            workflow_session_ids: SharedSessionIds::new(),
            session: None,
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
            tokenizer: None,
            fim_config: None,
            num_speculative_tokens: 1,
            speculative_mode: SpeculativeMode::None,
            last_speculative_stats: SpeculativeStats::default(),
            connector: ConnectorBridge::null(),
            _shared_memory_plan: None,
            #[cfg(feature = "native-backend")]
            external_kv_request: None,
            _prepared_model: None,
            _environment: None,
        }))
    }
}

#[cfg(feature = "native-backend")]
pub(crate) struct NativePrefixSnapshot {
    pub(crate) snapshot: crate::native_decode::NativePastSnapshot,
    pub(crate) loaded_identity: Option<[u8; 32]>,
    pub(crate) origin: std::sync::Arc<()>,
    pub(crate) _lease: nxrt_memory_governor::MemoryLease,
}

/// Per-conversation state for native session-persistent KV reuse.
/// The authoritative token history lives here; the `NativeDecodeSession`'s
/// `current_len` represents the *KV-materialized* position.
#[cfg(feature = "native-backend")]
pub(crate) struct NativeSessionState {
    /// Advances on every committed physical boundary, including no-emission turns.
    pub(crate) commit_version: NativeSessionCommitVersion,
    /// A dormant logical owner's complete boundary. Token replay is insufficient
    /// when a graph has mutable semantic kernels (for example a seeded stream).
    pub(crate) retained_execution: Option<NativeRetainedExecution>,
    #[cfg(feature = "native-cuda")]
    pub(crate) parked_cuda_owner: Option<Box<crate::native_decode::NativeDecodeSession>>,
    /// Full token history of this session (prompt + generated tokens from all turns).
    pub(crate) tokens: TokenIds,
    /// A verified immutable Host proposer cache, never provisional feedback.
    pub(crate) ngram_checkpoint:
        Option<crate::speculative::ngram_checkpoint::CommittedNgramCheckpoint>,
    /// Monotonically increasing access stamp, used to pick an LRU victim.
    pub(crate) last_access: u64,
    /// Reset advances this generation while retaining the public session id.
    pub(crate) generation: u64,
    /// A failed atomic rollback poisons only this exact logical generation.
    pub(crate) poison: Option<String>,
}

#[cfg(feature = "native-backend")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NativeSessionCommitVersion(u64);
#[cfg(feature = "native-backend")]
impl NativeSessionCommitVersion {
    pub(crate) const fn initial() -> Self {
        Self(0)
    }
    pub(crate) fn next(self) -> anyhow::Result<Self> {
        self.0.checked_add(1).map(Self).context("Native semantic commit version exhausted; close this conversation and create a new one before another physical commit")
    }
}

/// One immutable executable boundary and its complete funding lifetime. Sharing
/// this owner never shares mutable decoder state: restore copies into live state.
#[cfg(feature = "native-backend")]
#[derive(Clone)]
pub(crate) struct NativeRetainedExecution(std::rc::Rc<NativeFundedBoundary>);
#[cfg(feature = "native-backend")]
struct NativeFundedBoundary {
    snapshot: crate::native_decode::NativePastSnapshot,
    proposer: super::native_proposer_state::NativeProposerState,
    physical_origin: std::sync::Arc<()>,
}
#[cfg(feature = "native-backend")]
impl NativeRetainedExecution {
    pub(crate) fn new(
        mut snapshot: crate::native_decode::NativePastSnapshot,
        proposer: super::native_proposer_state::NativeProposerState,
        lease: Option<nxrt_memory_governor::MemoryLease>,
        physical_origin: std::sync::Arc<()>,
    ) -> Self {
        if let Some(lease) = lease {
            snapshot.retain_snapshot_lease(lease);
        }
        Self(std::rc::Rc::new(NativeFundedBoundary {
            snapshot,
            proposer,
            physical_origin,
        }))
    }
    pub(crate) fn snapshot(&self) -> &crate::native_decode::NativePastSnapshot {
        &self.0.snapshot
    }
    pub(crate) fn proposer(&self) -> &super::native_proposer_state::NativeProposerState {
        &self.0.proposer
    }
    pub(crate) fn prepare_host_cut(
        &self,
        native: &mut crate::native_decode::NativeDecodeSession,
        logical_len: usize,
    ) -> anyhow::Result<()> {
        self.ensure_origin(native.physical_output_origin())?;
        anyhow::ensure!(
            self.snapshot().len() <= logical_len,
            "physical cursor exceeds logical history; reset or restore a consistent complete boundary"
        );
        crate::native_decode::sequence_state::SequenceState::validate_retained_host_cut(
            native,
            self.snapshot(),
            logical_len,
        )
    }
    pub(crate) fn restore_exact(
        &self,
        native: &mut crate::native_decode::NativeDecodeSession,
    ) -> anyhow::Result<()> {
        native.restore_affine_host_snapshot(self.snapshot(), &self.0.physical_origin)
    }
    pub(crate) fn ensure_origin(&self, origin: &std::sync::Arc<()>) -> anyhow::Result<()> {
        anyhow::ensure!(
            std::sync::Arc::ptr_eq(&self.0.physical_origin, origin),
            "retained Native executable state belongs to a different decoder/provider instance; restore a boundary on the actual owning decoder instead of replaying its tokens"
        );
        Ok(())
    }
}

#[cfg(feature = "native-backend")]
pub(crate) enum NativeProposerModel {
    Mtp(Box<MtpModel>),
    Draft(Arc<super::native_proposer::NativeDraftExecutor>),
    Eagle(std::rc::Rc<super::native_eagle::NativeEagleExecutor>),
}
#[cfg(feature = "native-backend")]
impl NativeProposerModel {
    pub(crate) fn as_eagle(
        &self,
    ) -> Option<&std::rc::Rc<super::native_eagle::NativeEagleExecutor>> {
        match self {
            Self::Eagle(model) => Some(model),
            Self::Mtp(_) | Self::Draft(_) => None,
        }
    }
    pub(crate) fn as_mtp(&self) -> Option<&MtpModel> {
        match self {
            Self::Mtp(model) => Some(model),
            Self::Draft(_) | Self::Eagle(_) => None,
        }
    }
    pub(crate) fn as_draft(&self) -> Option<&Arc<super::native_proposer::NativeDraftExecutor>> {
        match self {
            Self::Draft(model) => Some(model),
            Self::Mtp(_) | Self::Eagle(_) => None,
        }
    }
}

pub(crate) enum MtpHeadModel {
    Ort(Arc<Session>),
    #[cfg(feature = "native-backend")]
    Native(Arc<crate::pipeline::NativeProposerGraph>),
}
impl MtpHeadModel {
    pub(crate) fn decode_with_config(
        &self,
        options: nxrt_ort::MtpDecodeOptions,
        config: &ResolvedMtpConfig,
    ) -> anyhow::Result<nxrt_ort::MtpDecodeSession<'static>> {
        let bindings = config.indexed_state_bindings();
        if bindings.is_empty() {
            return self.decode(options);
        }
        match self {
            #[cfg(feature = "native-backend")]
            Self::Native(head) => Ok(
                nxrt_ort::MtpDecodeSession::from_executor_with_state_bindings(
                    head.executor(),
                    options,
                    &bindings,
                )?,
            ),
            Self::Ort(_) => anyhow::bail!(
                "Reference MTP does not own indexed AcceptedPrefix; select the declared Native CPU participant instead of inferring append KV"
            ),
        }
    }
    pub(crate) fn decode(
        &self,
        options: nxrt_ort::MtpDecodeOptions,
    ) -> anyhow::Result<nxrt_ort::MtpDecodeSession<'static>> {
        Ok(match self {
            Self::Ort(session) => {
                nxrt_ort::MtpDecodeSession::new_owned(Arc::clone(session), options)?
            }
            #[cfg(feature = "native-backend")]
            Self::Native(head) => {
                nxrt_ort::MtpDecodeSession::from_executor(head.executor(), options)?
            }
        })
    }
}

/// Sealed evidence from the actual target, not a metadata promise or a token
/// counter. Cloning only shares existing authority/origin owners; no execution
/// or allocation is performed while creating an execution driver/import proof.
#[cfg(feature = "native-backend")]
#[derive(Clone)]
pub(crate) struct ValidatedNativeMtpTarget {
    origin: Arc<()>,
    identity: Option<[u8; 32]>,
    scope: crate::ProcessorAllocationScope,
}
#[cfg(feature = "native-backend")]
impl ValidatedNativeMtpTarget {
    pub(crate) fn admit(
        target: &crate::native_decode::NativeDecodeSession,
        config: &ResolvedMtpConfig,
    ) -> anyhow::Result<Self> {
        config.require_native_state_contract()?;
        config.require_native_target_replay(target)?;
        Ok(Self {
            origin: Arc::clone(target.physical_output_origin()),
            identity: target.state_identity,
            scope: target.semantic_payload_scope()?.clone(),
        })
    }
    pub(crate) fn validate(
        &self,
        target: &crate::native_decode::NativeDecodeSession,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(&self.origin, target.physical_output_origin())
                && self.identity == target.state_identity
                && self.scope.same_scope(target.semantic_payload_scope()?),
            "Native MTP participant belongs to another loaded target or Host/process scope; use the original Engine participant rather than rebinding a driver or portable proof"
        );
        Ok(())
    }
}

/// A Prepared owner is published only after actual target admission, complete
/// loaded-head inventory validation and successful funded physical construction.
#[cfg(feature = "native-backend")]
pub(crate) enum NativeMtpModelOwner {
    ReferenceBackend,
    Prepared {
        owner: crate::native_speculative::NativeScopedMtpProposer,
        target: ValidatedNativeMtpTarget,
    },
}

pub(crate) struct MtpModel {
    #[cfg(feature = "native-backend")]
    pub(crate) native_portable_binding: Option<[u8; 32]>,
    #[cfg(feature = "native-backend")]
    pub(crate) native_owner: NativeMtpModelOwner,
    pub(crate) config: MtpConfig,
    pub(crate) runtime_config: ResolvedMtpConfig,
    pub(crate) session: MtpHeadModel,
    pub(crate) embedder: MtpEmbedder,
    pub(crate) lm_head: MtpLmHead,
    pub(crate) hidden_output: String,
    pub(crate) kv_mode: nxrt_ort::MtpDraftKvMode,
    pub(crate) num_speculative_tokens: usize,
}

impl MtpModel {
    #[cfg(feature = "native-backend")]
    pub(crate) fn hidden_width(&self) -> anyhow::Result<usize> {
        self.runtime_config.hc_mult.checked_mul(self.config.hidden_size)
            .filter(|&width| width > 0)
            .context("Native MTP target hidden width is zero or overflows usize; correct the declared hidden size and channel multiplier")
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn portable_binding_identity(&self) -> anyhow::Result<[u8; 32]> {
        self.native_portable_binding.context("Native MTP portable state needs its complete head/projection/state-binding identity fixed at load; enable native_state_files when loading the original package")
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn native_graph(&self) -> anyhow::Result<&crate::pipeline::NativeProposerGraph> {
        super::native_proposer_state::mtp_head(self)
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn prepare_native_owner(
        session: &MtpHeadModel,
        config: &ResolvedMtpConfig,
        embedder: &MtpEmbedder,
        lm_head: &MtpLmHead,
        target: Option<&crate::native_decode::NativeDecodeSession>,
    ) -> anyhow::Result<NativeMtpModelOwner> {
        match session {
            MtpHeadModel::Ort(_) => Ok(NativeMtpModelOwner::ReferenceBackend),
            MtpHeadModel::Native(head) => {
                let target = ValidatedNativeMtpTarget::admit(
                    target.context("Native MTP publication requires its actual loaded target; the reference constructor cannot mint a Native participant")?, config,
                )?;
                anyhow::ensure!(
                    target.scope.same_scope(&head.semantic_allocation_scope()?),
                    "Native MTP head and actual target have different Host/process scopes; bind the original target scope before publishing the participant"
                );
                let mut proposer = Self::proposer_from_parts(
                    session,
                    config,
                    config.public_config.kv_mode,
                    embedder.clone(),
                    lm_head.clone(),
                )?;
                proposer.with_native_decode(|session, _, _| {
                    config.require_native_head_contract(session)
                }).context("admit every loaded Native MTP head input before publishing its original participant")?;
                Ok(NativeMtpModelOwner::Prepared {
                    owner: crate::native_speculative::NativeScopedMtpProposer::new(
                        proposer, Arc::clone(head), config,
                    ).context("prepare the funded original complete Native MTP participant before Model publication; no head forward or target seed is executed")?,
                    target,
                })
            }
        }
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn native_physical_owner(
        &self,
    ) -> anyhow::Result<crate::native_speculative::NativeScopedMtpProposer> {
        match &self.native_owner {
            NativeMtpModelOwner::Prepared { owner, .. } => Ok(owner.clone()),
            NativeMtpModelOwner::ReferenceBackend => anyhow::bail!(
                "Native MTP state requires its funded original Native participant prepared before Model publication; reload through the Native backend instead of initializing an owner during import"
            ),
        }
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn native_target_contract(&self) -> anyhow::Result<ValidatedNativeMtpTarget> {
        match &self.native_owner {
            NativeMtpModelOwner::Prepared { target, .. } => Ok(target.clone()),
            NativeMtpModelOwner::ReferenceBackend => anyhow::bail!(
                "Reference MTP has no validated Native target participant; select the Native backend"
            ),
        }
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn capture_native_state(
        &self,
    ) -> anyhow::Result<crate::native_speculative::NativeMtpState> {
        self.native_physical_owner()?.capture_state()
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn validate_native_state(
        &self,
        state: &crate::native_speculative::NativeMtpState,
    ) -> anyhow::Result<()> {
        let owner = self.native_physical_owner()?;
        state.validate(super::native_proposer_state::mtp_head(self)?, &owner)
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn restore_native_state(
        &self,
        state: &crate::native_speculative::NativeMtpState,
    ) -> anyhow::Result<()> {
        let owner = self.native_physical_owner()?;
        state.restore(super::native_proposer_state::mtp_head(self)?, &owner)
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn require_native_execution_state(&self) -> anyhow::Result<()> {
        self.native_physical_owner()?;
        self.native_target_contract()?;
        let head = super::native_proposer_state::mtp_head(self)?;
        anyhow::ensure!(
            head.supports_execution_state(),
            "Native MTP proposer has no complete admitted Host snapshot participant; select a supported provider before named generation, streaming or session fork"
        );
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn native_execution(
        &self,
        width: usize,
    ) -> anyhow::Result<crate::native_speculative::NativeSpeculativeExecution> {
        self.require_native_execution_state()?;
        crate::native_speculative::NativeSpeculativeExecution::mtp(
            self.native_physical_owner()?,
            self.native_target_contract()?,
            self.hidden_width()?,
            width,
        )
    }

    pub(crate) fn proposer(
        &self,
    ) -> anyhow::Result<crate::speculative::MtpProposer<'static, MtpEmbedder, MtpLmHead>> {
        Self::proposer_from_parts(
            &self.session,
            &self.runtime_config,
            self.kv_mode,
            self.embedder.clone(),
            self.lm_head.clone(),
        )
    }
    fn proposer_from_parts(
        session: &MtpHeadModel,
        config: &ResolvedMtpConfig,
        kv_mode: nxrt_ort::MtpDraftKvMode,
        embedder: MtpEmbedder,
        lm_head: MtpLmHead,
    ) -> anyhow::Result<crate::speculative::MtpProposer<'static, MtpEmbedder, MtpLmHead>> {
        crate::speculative::MtpProposer::from_decode_session(
            session.decode_with_config(
                nxrt_ort::MtpDecodeOptions {
                    kv_mode,
                    batch_size: 1,
                    hc_mult: config.hc_mult,
                    hidden_state_rank4: config.target_hidden_layout == MtpHiddenLayout::Bshc,
                    embedding_input: config.mtp_embedding_input.clone(),
                    hidden_input: config.mtp_hidden_input.clone(),
                    hidden_output: config.mtp_hidden_output.clone(),
                    state_output: config.mtp_state_output.clone(),
                },
                config,
            )?,
            embedder,
            lm_head,
            config.cache_scope(),
        )
    }
}

pub(crate) struct Eagle3Model {
    pub(crate) config: Eagle3Config,
    pub(crate) session: Arc<Session>,
    pub(crate) embedder: LinearEmbedder,
    pub(crate) token_map: Option<Vec<TokenId>>,
    pub(crate) hidden_outputs: Vec<String>,
    pub(crate) kv_mode: nxrt_ort::Eagle3DraftKvMode,
    pub(crate) num_speculative_tokens: usize,
}

#[cfg(feature = "native-backend")]
#[derive(Clone)]
pub(crate) struct SidecarLoadContext {
    pub(crate) trunk_supports_mtp: bool,
    pub(crate) device: crate::NativeDecodeDevice,
    pub(crate) context_limit: Option<std::num::NonZeroUsize>,
    pub(crate) kv_storage: super::ImportedKvStorage,
    pub(crate) gguf_import: super::GgufImportPolicy,
    pub(crate) onnx_load_limits: nxrt_loader::OnnxLoadLimits,
    /// Admitted trunk GGUF sources for sidecars (such as DFlash2) that share
    /// `token_embd.weight` and `output.weight` zero-copy with the trunk.
    pub(crate) trunk_gguf_sources: Vec<nxrt_loader::AdmittedWeightSource>,
    /// Ordered layer indices exported in the trunk's `hidden_tap_features` port.
    pub(crate) trunk_tap_layers: Vec<usize>,
}

impl Engine {
    pub(crate) fn trunk_supports_gguf_mtp(&self) -> bool {
        #[cfg(feature = "native-backend")]
        {
            self.sidecar_load_context
                .as_ref()
                .is_some_and(|ctx| ctx.trunk_supports_mtp)
        }
        #[cfg(not(feature = "native-backend"))]
        {
            false
        }
    }

    pub(crate) fn trunk_supports_dflash2(&self) -> bool {
        #[cfg(feature = "native-backend")]
        {
            self.native_session
                .as_ref()
                .is_some_and(|s| s.has_hidden_tap_output() && s.has_verify_trace_outputs())
        }
        #[cfg(not(feature = "native-backend"))]
        {
            false
        }
    }

    /// Return a live snapshot of the Engine's hot-switchable speculative
    /// proposer pool, loaded sidecars, active mode, and acceptance telemetry.
    pub fn speculative_pool_status(&self) -> crate::SpeculativePoolStatus {
        let hot_switch_ready = {
            #[cfg(feature = "native-backend")]
            {
                self.native_session
                    .as_ref()
                    .is_some_and(|s| s.has_verify_trajectories())
                    || self.trunk_supports_gguf_mtp()
            }
            #[cfg(not(feature = "native-backend"))]
            {
                false
            }
        };
        let trunk_supports_mtp = self.trunk_supports_gguf_mtp();
        let trunk_supports_dflash2 = self.trunk_supports_dflash2();
        let pool = self
            .proposer_pool
            .lock()
            .expect("proposer pool lock poisoned");
        pool.status(
            &self.speculative_mode,
            self.num_speculative_tokens,
            hot_switch_ready,
            trunk_supports_mtp,
            trunk_supports_dflash2,
        )
    }

    /// Pre-compile plugin/Metal pipelines (single-token decode, device
    /// `SampleLogits`, common interactive prefill buckets, and active
    /// speculative verify/sidecar shapes) at startup so the first user request
    /// avoids `MTLCompilerService` runtime JIT stalls and desktop UI hitches.
    ///
    /// Individual warmup probe failures are logged as warnings, while final
    /// post-warmup state reset errors are returned so callers never publish an
    /// engine with dirty KV/recurrent state.
    ///
    /// No-op for CPU/ORT/CUDA engines or when `ONNX_GENAI_SKIP_WARMUP=1`.
    pub fn warmup_plugin_pipelines(&mut self) -> anyhow::Result<()> {
        if std::env::var_os("ONNX_GENAI_SKIP_WARMUP").as_deref() == Some(std::ffi::OsStr::new("1"))
        {
            return Ok(());
        }
        #[cfg(feature = "native-backend")]
        {
            let started = std::time::Instant::now();
            let Some(native) = self.native_session.as_mut() else {
                return Ok(());
            };
            if !native.has_plugin_fused() {
                return Ok(());
            }
            // Bound interactive plugin/Metal prefill chunks to 512 tokens by
            // default (matching llama.cpp's `-ub 512`) unless overridden via
            // `ONNX_GENAI_PREFILL_CHUNK_SIZE`: keeps each Metal submission
            // short so macOS WindowServer stays responsive, streams smooth
            // per-chunk `prompt_progress`, and caps Metal prefill scratch at
            // `S=512` (never compiling cold `S=1024`/`S=2048` shapes).
            let interactive_chunk = std::env::var("ONNX_GENAI_PREFILL_CHUNK_SIZE")
                .ok()
                .and_then(|v| v.parse::<usize>().ok());
            match interactive_chunk {
                Some(0) => native.set_interactive_prefill_chunk_cap(None),
                Some(explicit) => native.set_interactive_prefill_chunk_cap(Some(explicit)),
                None => native.set_interactive_prefill_chunk_cap(Some(512)),
            }
            tracing::info!("warming plugin/Metal decode, sampler, and prefill pipelines");
            let max_ctx = self
                .context_limit
                .map_or(usize::MAX, std::num::NonZeroUsize::get);
            let vocab_bound = self
                .tokenizer
                .as_ref()
                .map_or(1024, |t| t.contiguous_token_id_prefix_len())
                .max(1);
            // Use diverse token IDs across the vocabulary so MoE routers touch
            // a broad set of experts during startup warmup, prefaulting mmapped
            // expert weights before HTTP binds instead of triggering a cold
            // demand-paging stall on the first interactive user prompt.
            let diverse_tokens = |len: usize| -> Vec<crate::TokenId> {
                (0..len)
                    .map(|i| {
                        ((i.wrapping_mul(997).wrapping_add(17)) % vocab_bound) as crate::TokenId
                    })
                    .collect()
            };
            // 1. Warm S=1 decode (greedy + stochastic device SampleLogits).
            native.reset()?;
            if let Err(err) = crate::decode::DecodeBackend::decode_argmax(
                native,
                &[(17 % vocab_bound) as crate::TokenId],
                0,
            ) {
                tracing::warn!(error = %err, "startup plugin warmup S=1 greedy failed");
            } else if max_ctx >= 2 {
                let sample_params = nxrt_ort::DeviceSampleParams {
                    temperature: 0.8,
                    top_k: 40,
                    top_p: 0.95,
                    min_p: 0.05,
                    greedy: false,
                    rng_value: 0.5,
                    temperature_last: true,
                };
                if let Err(err) = native.decode_single_sampled(
                    (41 % vocab_bound) as crate::TokenId,
                    1,
                    &sample_params,
                ) {
                    tracing::warn!(error = %err, "startup plugin warmup S=1 device sampler failed");
                }
            }
            // 2. Warm common interactive padded prefill buckets (`32`, `64`, `128`).
            if native.supports_padded_prefill_buckets() {
                for &bucket in &[32usize, 64, 128] {
                    if bucket > max_ctx {
                        continue;
                    }
                    native.reset()?;
                    let tokens = diverse_tokens(bucket);
                    if let Err(err) = native.decode_next_logits(&tokens, 0) {
                        tracing::warn!(
                            bucket,
                            error = %err,
                            "startup plugin warmup prefill bucket failed"
                        );
                    }
                }
            }
            // 3. Warm trunk verify batch + MTP/DFlash2 sidecar shapes whenever
            // either an active speculative mode is configured OR sidecars are
            // loaded in the hot-switchable proposer pool (`--speculative-aliases`).
            let active_verify_k = match &self.speculative_mode {
                SpeculativeMode::GgufMtp { draft_max }
                | SpeculativeMode::DFlash2 { draft_max }
                | SpeculativeMode::Dmtp { draft_max }
                | SpeculativeMode::GgufEagle3 { draft_max } => Some(*draft_max),
                _ => None,
            };
            let (pool_mtp, pool_dflash2) = self
                .proposer_pool
                .lock()
                .ok()
                .map(|pool| (pool.mtp(), pool.dflash2()))
                .unwrap_or((None, None));
            let mut verify_k_candidates: Vec<usize> = active_verify_k.into_iter().collect();
            if pool_mtp.is_some() && !verify_k_candidates.contains(&3) {
                verify_k_candidates.push(3);
            }
            if let Some(ref dflash2) = pool_dflash2
                && let Ok(guard) = dflash2.lock()
            {
                let df_cap = guard.metadata().block_size.saturating_sub(1).max(1);
                // Warm both the default `@dflash2` alias limit (`7`, clamped to
                // sidecar capacity) and the sidecar's full capacity when larger.
                for df_k in [df_cap.min(7), df_cap] {
                    if !verify_k_candidates.contains(&df_k) {
                        verify_k_candidates.push(df_k);
                    }
                }
            }
            if !verify_k_candidates.is_empty() && native.has_verify_trajectories() {
                let max_verify_rows = (nxrt_mobius::gguf::MAX_VERIFY_TRAJECTORY_STEPS as usize)
                    .min(max_ctx.saturating_sub(32));
                if max_verify_rows >= 2 {
                    let mut verify_widths = Vec::new();
                    for k in &verify_k_candidates {
                        for vw in crate::native_speculative::dynamic_k::DynamicDraftWidth::warmup_verify_widths(
                            *k,
                            max_verify_rows,
                        ) {
                            if !verify_widths.contains(&vw) {
                                verify_widths.push(vw);
                            }
                        }
                    }
                    for vw in verify_widths {
                        native.reset()?;
                        let seed_prefill = diverse_tokens(28);
                        if native.decode_next_logits(&seed_prefill, 0).is_ok() {
                            let past = native.current_len();
                            let verify_tokens = diverse_tokens(vw);
                            if let Err(err) = native.decode_verify(&verify_tokens, past) {
                                tracing::warn!(
                                    verify_width = vw,
                                    error = %err,
                                    "startup plugin warmup verify width failed"
                                );
                            }
                        }
                    }
                }
            }
            native
                .reset()
                .context("reset trunk decoder state after startup plugin warmup")?;
            native.warmup_prefill_routes(diverse_tokens)?;
            if let Some(mtp) = pool_mtp
                && let Ok(mut guard) = mtp.lock()
            {
                let k = active_verify_k.unwrap_or(3);
                guard
                    .warmup_pipelines(k, vocab_bound, max_ctx)
                    .context("reset/warmup MTP sidecar state during startup warmup")?;
            }
            if let Some(dflash2) = pool_dflash2
                && let Ok(mut guard) = dflash2.lock()
            {
                guard
                    .warmup_pipelines(vocab_bound)
                    .context("reset/warmup DFlash2 sidecar state during startup warmup")?;
            }
            tracing::info!(
                elapsed_ms = started.elapsed().as_millis() as u64,
                "plugin/Metal pipeline warmup complete"
            );
        }
        Ok(())
    }

    /// Telemetry snapshot for the two-tier RAM+SSD prefix block cache, if enabled.
    pub fn tiered_prefix_cache_stats(&self) -> Option<nxrt_kv::TieredPrefixStats> {
        #[cfg(feature = "native-backend")]
        {
            self.tiered_prefix_store.as_ref().map(|s| s.stats())
        }
        #[cfg(not(feature = "native-backend"))]
        {
            None
        }
    }

    /// Wait for any pending background SSD prefix block writes to complete.
    pub fn flush_tiered_prefix_cache(&self) {
        #[cfg(feature = "native-backend")]
        if let Some(store) = &self.tiered_prefix_store {
            store.flush();
        }
    }

    /// Hot-switch the Engine's default speculative strategy without reloading
    /// the trunk weights (< 1 ms).
    pub fn set_active_speculative_mode(
        &mut self,
        mode: SpeculativeMode,
    ) -> anyhow::Result<crate::SpeculativePoolStatus> {
        let trunk_supports_mtp = self.trunk_supports_gguf_mtp();
        let trunk_supports_dflash2 = self.trunk_supports_dflash2();
        {
            let pool = self
                .proposer_pool
                .lock()
                .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
            pool.validate_mode(&mode, trunk_supports_mtp, trunk_supports_dflash2)?;
        }
        self.speculative_mode = mode;
        Ok(self.speculative_pool_status())
    }

    /// Hot-attach a speculative sidecar GGUF (e.g. GGUF MTP or DFlash2) into
    /// the Engine's proposer pool without reloading the trunk.
    pub fn attach_speculative_sidecar(
        &mut self,
        kind: crate::SpeculativeSidecarKind,
        path: &std::path::Path,
    ) -> anyhow::Result<crate::SpeculativePoolStatus> {
        self.attach_speculative_sidecar_and_activate(kind, path, None)
    }

    /// Atomically hot-attach a speculative sidecar and optionally activate a
    /// speculative strategy in one operation.
    pub fn attach_speculative_sidecar_and_activate(
        &mut self,
        kind: crate::SpeculativeSidecarKind,
        path: &std::path::Path,
        activate: Option<SpeculativeMode>,
    ) -> anyhow::Result<crate::SpeculativePoolStatus> {
        crate::speculative::pool::validate_sidecar_path(path)?;
        #[cfg(feature = "native-backend")]
        {
            let ctx = self.sidecar_load_context.as_ref().context(
                "hot-attaching GGUF speculative sidecars requires a loaded Native decoder engine",
            )?;
            let trunk_supports_mtp = self.trunk_supports_gguf_mtp();
            let trunk_supports_dflash2 = self.trunk_supports_dflash2();
            // Pre-validate requested activation mode before mutating the live pool
            // so a bad `activate` parameter never replaces an already-loaded sidecar.
            if let Some(mode) = &activate {
                match (kind, mode) {
                    (
                        crate::SpeculativeSidecarKind::Mtp,
                        SpeculativeMode::GgufMtp { draft_max },
                    ) if *draft_max > 0 && trunk_supports_mtp => {}
                    (
                        crate::SpeculativeSidecarKind::Dflash2,
                        SpeculativeMode::DFlash2 { draft_max },
                    ) if *draft_max > 0 && trunk_supports_dflash2 => {}
                    (
                        crate::SpeculativeSidecarKind::Eagle3,
                        SpeculativeMode::GgufEagle3 { draft_max },
                    ) if *draft_max > 0 && trunk_supports_dflash2 => {}
                    (crate::SpeculativeSidecarKind::Mtp, SpeculativeMode::Dmtp { draft_max })
                        if *draft_max >= 2 && trunk_supports_mtp && trunk_supports_dflash2 =>
                    {
                        let pool = self
                            .proposer_pool
                            .lock()
                            .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                        anyhow::ensure!(
                            pool.dflash2().is_some(),
                            "cannot activate DMTP while attaching MTP: DFlash2 sidecar is not loaded"
                        );
                    }
                    (
                        crate::SpeculativeSidecarKind::Dflash2,
                        SpeculativeMode::Dmtp { draft_max },
                    ) if *draft_max >= 2 && trunk_supports_mtp && trunk_supports_dflash2 => {
                        let pool = self
                            .proposer_pool
                            .lock()
                            .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                        anyhow::ensure!(
                            pool.mtp().is_some(),
                            "cannot activate DMTP while attaching DFlash2: MTP sidecar is not loaded"
                        );
                    }
                    _ => {
                        let pool = self
                            .proposer_pool
                            .lock()
                            .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                        pool.validate_mode(mode, trunk_supports_mtp, trunk_supports_dflash2)?;
                    }
                }
            }
            match kind {
                crate::SpeculativeSidecarKind::Mtp => {
                    if !trunk_supports_mtp {
                        anyhow::bail!(
                            "cannot attach GGUF MTP sidecar: target must export mtp_hidden_state and support prefix-equivalent verification with restorable state; load a compatible Native target"
                        );
                    }
                    let runner =
                        crate::native_speculative::gguf_mtp::GgufMtpRunner::load_from_gguf(
                            path,
                            &ctx.trunk_gguf_sources,
                            ctx.device.clone(),
                            ctx.context_limit,
                            ctx.kv_storage,
                            &ctx.gguf_import,
                            &ctx.onnx_load_limits,
                            &self.governor,
                        )?;
                    let mut pool = self
                        .proposer_pool
                        .lock()
                        .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                    pool.install_mtp(runner);
                    if let Some(mode) = activate {
                        self.speculative_mode = mode;
                    }
                }
                crate::SpeculativeSidecarKind::Dflash2 => {
                    if !trunk_supports_dflash2 {
                        anyhow::bail!(
                            "cannot attach DFlash2 sidecar: loaded trunk does not export hidden_tap_features and verify trajectories (requires a Plugin/Metal Qwen4Exp GGUF trunk)"
                        );
                    }
                    let runner = crate::native_speculative::dflash2::DFlash2Runner::load_from_gguf(
                        path,
                        &ctx.trunk_gguf_sources,
                        ctx.device.clone(),
                        ctx.kv_storage,
                        &ctx.gguf_import,
                        &ctx.onnx_load_limits,
                        &self.governor,
                    )?;
                    anyhow::ensure!(
                        runner.metadata().target_layers == ctx.trunk_tap_layers,
                        "cannot attach DFlash2 sidecar '{}': sidecar expects target_layers {:?}, but loaded trunk exports {:?}",
                        path.display(),
                        runner.metadata().target_layers,
                        ctx.trunk_tap_layers
                    );
                    let mut pool = self
                        .proposer_pool
                        .lock()
                        .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                    pool.install_dflash2(runner);
                    if let Some(mode) = activate {
                        self.speculative_mode = mode;
                    }
                }
                crate::SpeculativeSidecarKind::Eagle3 => {
                    if !trunk_supports_dflash2 {
                        anyhow::bail!(
                            "cannot attach GGUF EAGLE-3 sidecar: loaded trunk does not export hidden_tap_features and verify trajectories"
                        );
                    }
                    let runner =
                        crate::native_speculative::eagle3::GgufEagle3Runner::load_from_gguf(
                            path,
                            &ctx.trunk_gguf_sources,
                            &ctx.trunk_tap_layers,
                            ctx.device.clone(),
                            ctx.context_limit,
                            ctx.kv_storage,
                            &ctx.gguf_import,
                            &ctx.onnx_load_limits,
                            &self.governor,
                        )?;
                    let mut pool = self
                        .proposer_pool
                        .lock()
                        .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                    pool.install_eagle3(runner);
                    if let Some(mode) = activate {
                        self.speculative_mode = mode;
                    }
                }
            }
            Ok(self.speculative_pool_status())
        }
        #[cfg(not(feature = "native-backend"))]
        {
            let _ = (kind, activate);
            anyhow::bail!("speculative sidecar pool requires native-backend feature")
        }
    }

    /// Detach a speculative sidecar from the Engine's proposer pool. If the
    /// current default strategy depends on that sidecar, falls back to plain.
    pub fn detach_speculative_sidecar(
        &mut self,
        kind: crate::SpeculativeSidecarKind,
    ) -> anyhow::Result<crate::SpeculativePoolStatus> {
        {
            let mut pool = self
                .proposer_pool
                .lock()
                .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
            pool.detach(kind);
        }
        let fallback_needed = matches!(
            (&self.speculative_mode, kind),
            (
                SpeculativeMode::GgufMtp { .. },
                crate::SpeculativeSidecarKind::Mtp
            ) | (
                SpeculativeMode::DFlash2 { .. },
                crate::SpeculativeSidecarKind::Dflash2
            ) | (
                SpeculativeMode::Dmtp { .. },
                crate::SpeculativeSidecarKind::Mtp | crate::SpeculativeSidecarKind::Dflash2
            ) | (
                SpeculativeMode::GgufEagle3 { .. },
                crate::SpeculativeSidecarKind::Eagle3
            )
        );
        if fallback_needed {
            self.speculative_mode = SpeculativeMode::None;
        }
        Ok(self.speculative_pool_status())
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn resolve_native_speculation_options(&self, options: &mut GenerateOptions) {
        if options.speculative_mode.is_none() {
            options.speculative_mode = Some(self.speculative_mode.clone());
        }
        if matches!(options.speculative_mode, Some(SpeculativeMode::DraftModel))
            && options.num_speculative_tokens.is_none()
        {
            options.num_speculative_tokens = Some(self.num_speculative_tokens);
        }
    }
    pub(crate) fn mtp_model(&self) -> Option<&MtpModel> {
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            return self
                .native_proposer
                .as_ref()
                .and_then(NativeProposerModel::as_mtp);
        }
        self.ort_mtp.as_ref()
    }
}

#[cfg(test)]
mod ownership_tests {
    use super::*;

    fn assert_arc_session(_: &Arc<Session>) {}

    fn assert_engine_session_holders(
        engine: &Engine,
        draft: &DraftModel,
        mtp: &MtpModel,
        eagle3: &Eagle3Model,
    ) {
        if let Some(session) = &engine.session {
            assert_arc_session(session);
        }
        assert_arc_session(&draft.session);
        match &mtp.session {
            MtpHeadModel::Ort(session) => assert_arc_session(session),
            #[cfg(feature = "native-backend")]
            MtpHeadModel::Native(_) => {}
        }
        assert_arc_session(&eagle3.session);
    }

    #[test]
    fn primary_and_speculative_ort_session_holders_are_arc_owned() {
        let _ = assert_engine_session_holders as fn(&Engine, &DraftModel, &MtpModel, &Eagle3Model);
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod native_commit_version_tests {
    use super::NativeSessionCommitVersion;

    #[test]
    fn native_semantic_commit_counter_refuses_exhaustion() {
        assert_eq!(
            NativeSessionCommitVersion::initial().next().unwrap(),
            NativeSessionCommitVersion(1)
        );
        let error = NativeSessionCommitVersion(u64::MAX).next().unwrap_err();
        assert!(error.to_string().contains("close this conversation"));
    }
    #[test]
    fn native_core_fork_exhausted_version_refuses_before_any_physical_forward() -> anyhow::Result<()>
    {
        use crate::{
            Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest,
            SessionPosition, ToolCallPolicy,
        };
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let mut engine = Engine::from_dir(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-native-random-state"),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
        )?;
        fn request(tokens: &[u32]) -> GenerateRequest {
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens.to_vec()));
            request.options.session_prompt_mode = crate::SessionPromptMode::Full;
            request.options.max_new_tokens = 2;
            request.options.temperature = 0.0;
            request.options.stop_on_eos = false;
            request
        }
        let source = engine.create_session()?;
        engine.generate_in_session(source, request(&[0]))?;
        let tokens = engine.native_sessions[&source].tokens.clone();
        engine
            .native_sessions
            .get_mut(&source)
            .unwrap()
            .commit_version = NativeSessionCommitVersion(u64::MAX);
        let plan = engine.prepare_session_fork(source, SessionPosition::new(tokens.len()))?;
        let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let forwards = Arc::new(AtomicUsize::new(0));
        for streaming in [false, true] {
            let observed = forwards.clone();
            let control = crate::GenerationControl::new().with_checkpoint(move |boundary| {
                if boundary == crate::pipeline::GenerationBoundary::AfterDecoderForward {
                    observed.fetch_add(1, Ordering::SeqCst);
                }
                Ok(())
            });
            let error = if streaming {
                engine
                    .generate_committed_stream_with_tool_policy_callbacks(
                        Some(source),
                        request(&tokens),
                        ToolCallPolicy::Disabled,
                        control.into_streaming()?,
                        None,
                        None,
                    )
                    .unwrap_err()
            } else {
                engine
                    .generate_in_session_with_tool_policy_callbacks(
                        source,
                        request(&tokens),
                        ToolCallPolicy::Disabled,
                        Some(control),
                        None,
                        None,
                    )
                    .unwrap_err()
            };
            assert!(format!("{error:#}").contains("semantic commit version exhausted"));
            assert_eq!(
                forwards.load(Ordering::SeqCst),
                0,
                "version exhaustion must refuse before a real Native forward, not execute and then roll back"
            );
            assert_eq!(
                engine.native_sessions[&source].tokens.as_slice(),
                tokens.as_slice()
            );
            assert_eq!(
                engine.native_sessions[&source].commit_version,
                NativeSessionCommitVersion(u64::MAX)
            );
            let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(actual.host_contents(), baseline.host_contents());
            assert_eq!(actual.semantic_contents(), baseline.semantic_contents());
        }
        // The rejected operations did not advance the actual captured stream.
        let child = engine.fork_session(plan)?;
        assert_eq!(
            engine
                .generate_in_session(child, request(&tokens))?
                .token_ids
                .as_slice(),
            &[0, 1]
        );
        Ok(())
    }
}
