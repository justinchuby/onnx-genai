use super::*;

/// Empty `Vec` allocation parked on `Executor` between node dispatches so
/// lifetime-parameterized view buffers (`TensorView`, `TensorMut`) reuse heap
/// capacity across tokens without ever retaining borrowed pointers or breaking
/// `Executor: Send`.
pub(super) struct ParkedViewVec<T>(Vec<T>);

impl<T> Default for ParkedViewVec<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

// SAFETY: Every `ParkedViewVec<T>` is guaranteed empty (`len() == 0`) whenever
// stored, so it owns only raw heap capacity and no live `T` values or pointers.
unsafe impl<T> Send for ParkedViewVec<T> {}

impl<T> ParkedViewVec<T> {
    pub(super) fn take_for<U>(&mut self) -> Vec<U> {
        const {
            assert!(std::mem::size_of::<T>() == std::mem::size_of::<U>());
            assert!(std::mem::align_of::<T>() == std::mem::align_of::<U>());
        }
        let mut vec = std::mem::take(&mut self.0);
        vec.clear();
        vec.into_iter().map(|_| unreachable!()).collect()
    }

    pub(super) fn park<U>(&mut self, mut vec: Vec<U>) {
        const {
            assert!(std::mem::size_of::<T>() == std::mem::size_of::<U>());
            assert!(std::mem::align_of::<T>() == std::mem::align_of::<U>());
        }
        vec.clear();
        self.0 = vec.into_iter().map(|_| unreachable!()).collect();
    }

    #[cfg(test)]
    pub(super) fn capacity(&self) -> usize {
        self.0.capacity()
    }
}

#[derive(Clone)]
pub(super) struct ProviderArtifactRequirement {
    config: ExecutorArtifactConfig,
    state: Arc<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactRequirementState>,
}

impl std::fmt::Debug for ProviderArtifactRequirement {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProviderArtifactRequirement")
            .field("provider", &self.config.provider().get())
            .field("executor", &self.config.executor().get())
            .field("generation", &self.config.generation().get())
            .finish_non_exhaustive()
    }
}

impl ProviderArtifactRequirement {
    pub(super) fn new(
        config: ExecutorArtifactConfig,
        state: Arc<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactRequirementState>,
    ) -> Self {
        Self { config, state }
    }

    pub(super) fn acquire_use(
        &self,
        config: ExecutorArtifactConfig,
    ) -> Result<Box<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactUseGuard>> {
        if self.config != config {
            return Err(SessionError::Internal(format!(
                "baked provider-artifact requirement names provider {} executor {} generation {}, \
                 but the active private session scope is provider {} executor {} generation {}",
                self.config.provider().get(),
                self.config.executor().get(),
                self.config.generation().get(),
                config.provider().get(),
                config.executor().get(),
                config.generation().get(),
            )));
        }
        self.state.acquire_use().map_err(Into::into)
    }
}

#[derive(Clone, Debug, Default)]
pub(super) enum CapturedProviderArtifactRequirement {
    #[default]
    Uncaptured,
    NeverInstalled,
    Required(ProviderArtifactRequirement),
}

/// Host-side captured-graph bookkeeping for ONE [`DeviceGraphSlot`]. The
/// executor holds one of these per slot (see [`Executor::slot_capture`]) so the
/// M=1 `Primary` decode graph and the M=k+1 `Verify` speculative-verify graph
/// can be captured, seeded, and replayed independently on the same EP/stream
/// without either step overwriting the other's signature/schedule/warm-shape
/// state — the fix for the `replays=0` MTP verify blocker (a single shared set
/// of these fields let the M=1 decode clobber the Verify slot between its
/// capture and replay). `Primary` maps to index 0, so a greedy decode (which
/// only ever drives `Primary`) sees byte-identical bookkeeping to the historical
/// single-field layout.
#[derive(Default)]
pub(crate) struct SlotCaptureState {
    /// Exact provider installation token for this executor/slot.
    pub(super) device_graph_token: Option<DeviceGraphToken>,
    /// Exact provider-artifact requirement captured with this graph.
    pub(super) provider_artifact_requirement: CapturedProviderArtifactRequirement,
    /// Binding signature (I/O name + dtype + physical shape + device ptr) the
    /// installed graph for this slot was captured under; a replay whose bindings
    /// differ retires the graph. `None` when no device graph is installed.
    pub(super) device_graph_signature: Option<Vec<DeviceBindingSignature>>,
    /// The captured-segment schedule from the most recent successful capture,
    /// reused to interleave segment replays with eager seam nodes on each
    /// subsequent step. `None` when no device graph is installed.
    pub(super) capture_schedule: Option<CaptureSchedule>,
    /// Structured segment-boundary reasons from the most recent capture, retained
    /// for diagnostics after `capture_schedule` is taken for replay.
    pub(super) capture_segmentation: Vec<CaptureDecline>,
    /// Concrete control-flow output shapes the most recent capture assumed (a
    /// snapshot of the seeded shapes from [`Executor::control_flow_output_values`]).
    /// On replay the control-flow seam re-executes eagerly; if it now produces a
    /// different shape (a branch flip, e.g. LongRoPE short↔long at the context
    /// threshold) the installed graph's baked device pointers are stale, so the
    /// step falls back to eager and the graph is retired for re-capture.
    pub(super) capture_cf_shapes: FastMap<ValueId, Vec<usize>>,
    /// Persistent-binding signature the most recent eager warmup ran under (see
    /// [`ExternalBindings::capture_signature`]). Capture-mode shape seeding only
    /// trusts the warm just-in-time shapes recorded in [`Executor::buffer_shapes`]
    /// when a later step presents this exact signature, so any changed pointer
    /// or capacity withholds the seed instead of baking a stale shape.
    pub(super) capture_warm_signature: Option<Vec<ExternalCaptureSig>>,
    /// Every value's concrete just-in-time shape as resolved by the most recent
    /// eager warmup. The data-dependent decode shapes we seed for capture are
    /// JIT-sized on the compute path (which populates `buffers` but not
    /// [`Executor::buffer_shapes`]), so the authoritative warm geometry is
    /// snapshotted from the eager run's fully-resolved shape map, not the buffer
    /// bookkeeping.
    pub(super) capture_warm_shapes: FastMap<ValueId, Vec<usize>>,
    /// The warm decode shapes actually seeded into the most recent capture. After
    /// the capture pass re-resolves each node's true shape, a divergence here
    /// means the warm seed was stale for this step, so the graph is retired and
    /// the caller re-warms/re-captures rather than replaying a stale shape.
    pub(super) capture_warm_seeded: FastMap<ValueId, Vec<usize>>,
    /// `(domain, op_type)` pairs whose kernel aborted device-graph *recording*
    /// during a capture pass (e.g. it declared `CaptureSupport::Supported` but
    /// issued a stream synchronize, which CUDA rejects mid-capture). Warm-decode
    /// shape seeding can admit such a node once its output shape is known; if the
    /// resulting capture fails, the offending op-type is quarantined here and
    /// [`Executor::node_capture_reason`] then forces every node of that op-type
    /// to a forced eager seam, so the capture is re-planned and the remaining
    /// genuinely-capturable ops still fold. Grows monotonically within an
    /// executor: a kernel that breaks recording once breaks it every time.
    pub(super) capture_quarantine_ops: HashSet<(String, String)>,
}

#[derive(Clone, Debug)]
enum ProviderArtifactOutcome {
    Unfinalized,
    Pending(ExecutorArtifactPending),
    Failed(String),
    Complete {
        route_residency: ExecutorRouteResidency,
        requirement: Option<ProviderArtifactRequirement>,
    },
}

/// Session-owned resolved route behavior. No provider or external crate can
/// construct this value or publish a `Complete` lifecycle state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum ExecutorRouteResidency {
    #[default]
    Disabled,
    Declined,
    Required {
        owner: ExecutorInstanceId,
    },
}

impl ExecutorRouteResidency {
    pub(super) fn owner(self) -> Option<ExecutorInstanceId> {
        match self {
            Self::Required { owner } => Some(owner),
            Self::Disabled | Self::Declined => None,
        }
    }

    pub(super) fn is_required(self) -> bool {
        self.owner().is_some()
    }
}

/// The executor's sole authority for whether provider-owned artifacts may be
/// used by eager execution, capture, or replay.
#[derive(Clone, Debug)]
pub(super) struct ProviderArtifactReadiness {
    epoch: ExecutorArtifactReadinessEpoch,
    outcome: ProviderArtifactOutcome,
}

impl Default for ProviderArtifactReadiness {
    fn default() -> Self {
        Self {
            epoch: ExecutorArtifactReadinessEpoch::INITIAL,
            outcome: ProviderArtifactOutcome::Unfinalized,
        }
    }
}

impl ProviderArtifactReadiness {
    /// No execution has acquired an artifact epoch at this initial boundary.
    /// Typed Pending/Failed and every later epoch must keep the normal gate.
    pub(super) fn is_initial_unfinalized(&self) -> bool {
        self.epoch == ExecutorArtifactReadinessEpoch::INITIAL
            && matches!(self.outcome, ProviderArtifactOutcome::Unfinalized)
    }

    pub(super) fn checked_next_epoch(&self) -> Result<ExecutorArtifactReadinessEpoch> {
        self.epoch
            .get()
            .checked_add(1)
            .map(ExecutorArtifactReadinessEpoch::new)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "executor artifact readiness epoch space exhausted; refusing to wrap and \
                     authorize an ABA-stale provider artifact"
                        .to_string(),
                )
                .into()
            })
    }

    pub(super) fn advance_to(&mut self, epoch: ExecutorArtifactReadinessEpoch) {
        if epoch > self.epoch {
            self.epoch = epoch;
            self.outcome = ProviderArtifactOutcome::Unfinalized;
        }
    }

    #[cfg(test)]
    pub(super) fn at_epoch_for_test(epoch: u64) -> Self {
        Self {
            epoch: ExecutorArtifactReadinessEpoch::new(epoch),
            outcome: ProviderArtifactOutcome::Unfinalized,
        }
    }

    pub(super) fn needs_finalization(&self) -> bool {
        matches!(self.outcome, ProviderArtifactOutcome::Unfinalized)
    }

    /// Finalize the current specialization exactly once, then require its
    /// outcome before any eager execution, capture, or replay.
    pub(super) fn finalize_if_needed(
        &mut self,
        ep: &dyn ExecutionProvider,
        config: ExecutorArtifactConfig,
        graph: &Graph,
        finalized_banks: &[FinalizedExpertBank],
    ) -> Result<()> {
        let executor = config.executor();
        if self.needs_finalization() {
            match ep.inspect_executor_artifacts(
                config.provider(),
                config.executor(),
                config.generation(),
                self.epoch,
                graph,
                finalized_banks,
            ) {
                Ok(report) => {
                    if report.provider() != config.provider()
                        || report.executor() != config.executor()
                        || report.generation() != config.generation()
                        || report.readiness() != self.epoch
                    {
                        self.outcome = ProviderArtifactOutcome::Failed(format!(
                            "provider artifact report mismatch: returned provider {} executor {} \
                             generation {} epoch {}, expected provider {} executor {} generation {} \
                             epoch {}",
                            report.provider().get(),
                            report.executor().get(),
                            report.generation().get(),
                            report.readiness().get(),
                            config.provider().get(),
                            config.executor().get(),
                            config.generation().get(),
                            self.epoch.get(),
                        ));
                    } else {
                        self.outcome = match (config.route_residency(), report.into_state()) {
                            (
                                ExecutorRouteResidencyConfig::Disabled,
                                ExecutorArtifactState::Disabled,
                            ) => ProviderArtifactOutcome::Complete {
                                route_residency: ExecutorRouteResidency::Disabled,
                                requirement: None,
                            },
                            (
                                ExecutorRouteResidencyConfig::Enabled,
                                ExecutorArtifactState::Declined,
                            ) => ProviderArtifactOutcome::Complete {
                                route_residency: ExecutorRouteResidency::Declined,
                                requirement: None,
                            },
                            (
                                ExecutorRouteResidencyConfig::Enabled,
                                ExecutorArtifactState::Required,
                            ) => match ep.executor_artifact_requirement(
                                config.provider(),
                                config.executor(),
                                config.generation(),
                            ) {
                                Ok(Some(state)) => ProviderArtifactOutcome::Complete {
                                    route_residency: ExecutorRouteResidency::Required {
                                        owner: executor,
                                    },
                                    requirement: Some(ProviderArtifactRequirement::new(
                                        config, state,
                                    )),
                                },
                                Ok(None) => ProviderArtifactOutcome::Failed(format!(
                                    "{} reported required artifacts for executor {} generation {}, \
                                     but retained no exact use requirement",
                                    ep.name(),
                                    config.executor().get(),
                                    config.generation().get(),
                                )),
                                Err(error) => ProviderArtifactOutcome::Failed(error.to_string()),
                            },
                            (
                                ExecutorRouteResidencyConfig::Enabled,
                                ExecutorArtifactState::Pending(pending),
                            ) => ProviderArtifactOutcome::Pending(pending),
                            (policy, state) => ProviderArtifactOutcome::Failed(format!(
                                "provider artifact state {state:?} is incompatible with immutable \
                                 route-residency policy {policy:?}",
                            )),
                        };
                    }
                }
                Err(error) => {
                    self.outcome = ProviderArtifactOutcome::Failed(error.to_string());
                }
            }
        }
        self.require_complete(ep.name(), executor)
    }

    /// Acquire the exact provider-owned use lease selected by private session
    /// finalization or baked into a captured graph.
    pub(super) fn acquire_use(
        &self,
        ep: &dyn ExecutionProvider,
        config: ExecutorArtifactConfig,
        exact_requirement: Option<&CapturedProviderArtifactRequirement>,
    ) -> Result<Option<Box<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactUseGuard>>> {
        self.require_complete(ep.name(), config.executor())?;
        let current = match &self.outcome {
            ProviderArtifactOutcome::Complete { requirement, .. } => requirement.as_ref(),
            _ => None,
        };
        let requirement = match exact_requirement {
            None => current,
            Some(CapturedProviderArtifactRequirement::NeverInstalled) => None,
            Some(CapturedProviderArtifactRequirement::Required(requirement)) => Some(requirement),
            Some(CapturedProviderArtifactRequirement::Uncaptured) => {
                return Err(SessionError::Internal(
                    "device graph has no captured provider-artifact requirement".into(),
                ));
            }
        };
        requirement
            .map(|requirement| requirement.acquire_use(config))
            .transpose()
    }

    fn requirement(&self) -> Option<&ProviderArtifactRequirement> {
        match &self.outcome {
            ProviderArtifactOutcome::Complete { requirement, .. } => requirement.as_ref(),
            _ => None,
        }
    }

    pub(super) fn captured_requirement(&self) -> CapturedProviderArtifactRequirement {
        match self.requirement() {
            Some(requirement) => CapturedProviderArtifactRequirement::Required(requirement.clone()),
            None => CapturedProviderArtifactRequirement::NeverInstalled,
        }
    }

    pub(super) fn require_complete(
        &self,
        provider: &str,
        executor: ExecutorInstanceId,
    ) -> Result<()> {
        match &self.outcome {
            ProviderArtifactOutcome::Complete { .. } => Ok(()),
            ProviderArtifactOutcome::Unfinalized => {
                Err(SessionError::ExecutionProviderArtifactsPending {
                    provider: provider.to_string(),
                    executor: executor.get(),
                    readiness_epoch: self.epoch.get(),
                    reason: "provider artifact finalization has not reached a terminal outcome"
                        .to_string(),
                })
            }
            ProviderArtifactOutcome::Pending(pending) => {
                Err(SessionError::ExecutionProviderArtifactsPending {
                    provider: provider.to_string(),
                    executor: executor.get(),
                    readiness_epoch: self.epoch.get(),
                    reason: pending.reason(),
                })
            }
            ProviderArtifactOutcome::Failed(reason) => {
                Err(SessionError::ExecutionProviderArtifactFinalizationFailed {
                    provider: provider.to_string(),
                    executor: executor.get(),
                    readiness_epoch: self.epoch.get(),
                    reason: reason.clone(),
                })
            }
        }
    }

    pub(super) fn route_residency(
        &self,
        provider: &str,
        executor: ExecutorInstanceId,
    ) -> Result<ExecutorRouteResidency> {
        self.require_complete(provider, executor)?;
        match self.outcome {
            ProviderArtifactOutcome::Complete {
                route_residency, ..
            } => Ok(route_residency),
            _ => unreachable!("require_complete accepted only a complete outcome"),
        }
    }
}

/// Precomputed static shape-exposure policy for one graph input binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct InputBindingShapePolicy {
    pub(super) uses_physical_capacity: bool,
    pub(super) requires_physical_capacity: bool,
    pub(super) uses_padded_capacity: bool,
    pub(super) decode_freeze_safe_mask: bool,
}

/// The compiled, runnable graph: buffers + plan + kernel cache. Owned by the
/// public [`InferenceSession`](crate::InferenceSession).
pub(crate) struct Executor {
    pub(super) load_limits: nxrt_loader::OnnxLoadLimits,
    pub(super) runtime_policy: crate::SessionRuntimePolicy,
    pub(super) temporary_host_arena: Option<super::host_arena::HostArenaOwner>,
    pub(super) execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    /// Process-unique ownership scope for provider artifacts published while
    /// this executor compiles kernels.
    pub(super) instance_id: ExecutorInstanceId,
    /// Immutable session-issued configuration bound once to this provider,
    /// device, executor, and generation and required by every artifact
    /// publication/finalization call.
    pub(super) artifact_config: ExecutorArtifactConfig,
    /// Unique artifact cleanup authority, including failed-build quarantine.
    pub(super) artifact_ownership: ExecutorArtifactOwnership,
    pub(super) graph: Graph,
    /// Kept alive so external-weight memory maps outlive buffer population —
    /// **and**, since the weight-streaming change, so borrowed initializer
    /// buffers that alias this store's mmap bytes stay valid for the executor's
    /// whole lifetime. `weights` MUST outlive every live use of `buffers`: a
    /// borrowed `DeviceBuffer` in `buffers` points into `weights`' mmap/inline
    /// storage. Teardown is safe because `Executor::drop` **drains and
    /// deallocates `buffers` first** (a borrowed deallocate is a no-op free), so
    /// no buffer still aliases `weights` when the `Arc<WeightStore>` field is
    /// dropped afterwards — no use-after-free regardless of field drop order.
    pub(super) weights: Arc<WeightStore>,
    pub(super) ep: Arc<dyn ExecutionProvider>,
    pub(super) fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    pub(super) child_compiler: ChildCompiler,
    /// Opt-in mixed-provider coordinator. When present, ordinary tensor runs
    /// dispatch through its per-provider child executors; the legacy fields
    /// remain an inert empty scaffold so default single-EP behavior is unchanged.
    pub(super) heterogeneous: Option<Box<crate::hetero::HeterogeneousExecutor>>,
    /// Which of the EP's captured-graph slots this executor drives. Every
    /// executor gets its own independent CUDA-graph slot on the shared EP: the
    /// main/inline decode executors default to [`DeviceGraphSlot::Primary`]
    /// (byte-identical to the historical single-slot behaviour), while a
    /// verify-dedicated sibling drives [`DeviceGraphSlot::Verify`] so a fixed
    /// M=k+1 speculative verify graph can be captured and replayed without
    /// invalidating the M=1 decode graph every step (option-c). All EP graph
    /// calls this executor makes route through this slot; defaulting to Primary
    /// keeps the field inert unless a caller explicitly retargets it.
    pub(super) graph_slot: DeviceGraphSlot,
    /// Immutable namespace identity for every captured graph owned by this
    /// executor. Sibling sessions sharing one provider receive distinct owners.
    pub(super) graph_owner: DeviceGraphOwner,
    /// Setup-time owner slot. Warming borrows this proof directly instead of
    /// looking up an owner or cloning a shared handle.
    pub(super) validation_registration: Option<DeviceValidationRegistration>,
    /// Most recent submitted generation in this executor's registered
    /// owner-scoped validation slot.
    pub(super) pending_device_validation: Option<DeviceValidationToken>,
    /// Lazy external initializers available only at the nxrt fused-MoE boundary.
    /// Stock EPs ignore this map and keep receiving the resident buffers below.
    pub(super) weight_handles: HashMap<ValueId, WeightHandle>,
    /// Per-expert region candidates for `com.microsoft::QMoE` expert-bank
    /// initializers, keyed by the same [`ValueId`] as [`Self::weight_handles`].
    ///
    /// This is purely additive bookkeeping for a future pluggable residency
    /// policy (see issue #82): it records *where each expert's bytes would
    /// live* inside an already-fully-resident lazy weight, but nothing reads it
    /// to change binding, allocation, or paging behavior today. A value present
    /// here is classified [`nxrt_ir::weight_layout::Pageability::Pageable`]; a
    /// value classified `NonPageable` records its rejection reason for
    /// diagnostics instead, so no entry silently vanishes — either the
    /// candidate is a validated partition of the expert bank, or the exact
    /// reason it isn't is recorded.
    ///
    /// Read only under `#[cfg(test)]` via [`Executor::expert_region_candidates`]
    /// today; production consumers land in a follow-up slice per issue #82.
    #[allow(dead_code)]
    pub(super) expert_region_candidates:
        HashMap<ValueId, nxrt_ir::weight_layout::WeightRegionCatalog>,
    /// Exact loader-finalized routed banks supplied to the provider only by
    /// the authoritative post-kernel finalization transition. Empty unless the
    /// provider opted in during build.
    pub(super) finalized_expert_banks: Vec<FinalizedExpertBank>,
    /// The validated [`nxrt_ep_api::ResidencyPlan`] derived from
    /// `expert_region_candidates` using [`nxrt_ep_api::WholeBankResidentPolicy`]
    /// (the only shipped policy today). Pure bookkeeping: it does not own
    /// allocation, copying, or synchronization, and no production dispatch
    /// path reads it yet. Read only under `#[cfg(test)]` via
    /// [`Executor::residency_plan`].
    #[allow(dead_code)]
    pub(super) residency_plan: nxrt_ep_api::ResidencyPlan,
    pub(super) prefetch_issue_nodes: std::sync::Mutex<HashMap<ValueId, usize>>,
    pub(super) prefetch_lookahead_nodes: usize,
    /// One device buffer per backed value. Static values are allocated once at
    /// build; dynamic (symbol-shaped) values are allocated per run and cached
    /// here so a run whose resolved shape is unchanged reuses the allocation.
    pub(super) buffers: FastMap<ValueId, DeviceBuffer>,
    pub(super) string_initializers: HashMap<ValueId, Tensor>,
    pub(super) string_values: HashMap<ValueId, Tensor>,
    /// The concrete shape each live buffer in [`Self::buffers`] is currently
    /// sized for — the reuse key for run-scoped buffers.
    pub(super) buffer_shapes: FastMap<ValueId, Vec<usize>>,
    /// Logical initialized byte length for bucketed internal host buffers whose
    /// backing allocation exceeds the tensor's logical size. Absent means the
    /// backing `DeviceBuffer::len()` is the exact logical byte length.
    pub(super) buffer_logical_lens: FastMap<ValueId, usize>,
    /// Owned input buffers parked for the duration of one run while
    /// [`Self::buffers`] instead holds a read-only *borrowed* handle over the
    /// caller's host tensor (see `prepare_run_buffers`). Always drained back into
    /// `buffers` before `run_scoped_mode` returns, so it is empty between runs
    /// and no borrowed handle ever outlives the `&Tensor` it aliases.
    pub(super) parked_input_buffers: Vec<(ValueId, DeviceBuffer)>,
    /// Stale output buffers whose owner became a zero-copy view while a device
    /// graph was being recorded. Freeing a buffer mid-capture is illegal (the
    /// pooled-memory unmap synchronizes the copy stream, which CUDA rejects
    /// during stream capture), so `install_view_outputs` parks the orphaned
    /// allocation here and [`Self::run_plan_segmented`] flushes it (a normal
    /// `deallocate`) once `end_device_graph_capture` has closed the capture.
    /// Empty outside an in-progress capture pass.
    pub(super) capture_deferred_frees: Vec<DeviceBuffer>,
    /// Loader-produced (possibly symbolic) shape of every value.
    pub(super) value_shapes: HashMap<ValueId, Option<Shape>>,
    /// Shape substitution cannot prove runtime ranks for these graphs.
    pub(super) has_unknown_rank: bool,
    /// Element type of every value.
    pub(super) value_dtypes: HashMap<ValueId, DataType>,
    /// Topologically ordered execution plan (structure only; shapes per run).
    pub(super) plan: Vec<NodePlan>,
    /// Name → value id for caller-bindable required and defaulted graph inputs.
    pub(super) input_index: HashMap<String, ValueId>,
    /// Name → value id for graph outputs (first occurrence in `graph.outputs`).
    pub(super) output_index: HashMap<String, ValueId>,
    /// Canonical host input IDs for the current successful validation pass.
    pub(super) supplied_host_inputs: super::input_presence::SuppliedHostInputs,
    /// Value ids the caller must supply at `run` (graph inputs minus initializers).
    pub(super) required_inputs: Vec<ValueId>,
    /// Modern optional inputs whose immutable source supplies omitted values.
    pub(super) overridable_inputs: super::initializer_defaults::OverridableInputs,
    /// Whether any value in the graph carries a symbolic dim. A fully-static
    /// graph is materialized eagerly at build; a symbolic graph defers buffer
    /// allocation and kernel compilation to the first `run` that fixes shapes.
    pub(super) has_symbols: bool,
    pub(super) cache: KernelCache,
    pub(super) node_state_scope: Arc<NodeStateScope>,
    /// name → value id for every named value in this graph (inputs, outputs,
    /// initializers and interior SSA values). Used to resolve outer-scope
    /// captures referenced by name from a nested control-flow subgraph body.
    pub(super) name_index: HashMap<String, ValueId>,
    /// Reusable child executors for this graph's control-flow subgraph bodies,
    /// keyed by `(control-flow node, subgraph attr key)`. Built lazily on first
    /// execution (once concrete input shapes are known) and **reused across
    /// Loop/Scan iterations** — the whole point of the efficiency directive: a
    /// body's topo-sort, buffer sizing and kernel compilation happen once, then
    /// every iteration is just a re-bind + dispatch. Rebuilt only if a later
    /// invocation's external input shapes differ from the ones it was compiled
    /// for (a shape-varying loop body — rare).
    pub(super) subgraph_execs: HashMap<(NodeId, nxrt_ir::GraphAttribute), ChildExecutor>,
    pub(super) control_flow_stats: ControlFlowStats,
    /// Per-`If` memo of the last observed branch predicate. During steady decode
    /// a loop-invariant `If` (e.g. the LongRoPE cos/sin cache selector) keeps the
    /// same predicate every step, so its branch outputs are already resident in
    /// their persistent buffers. The predicate is still read each step (the
    /// correctness guard); only the redundant branch re-execution — here two
    /// `Constant` materializations plus their host→device cache copies — is
    /// skipped. A predicate flip re-runs the branch (and, on an output-shape
    /// change, retires the captured graph via the existing seam invalidation).
    pub(super) if_last_predicate: HashMap<NodeId, bool>,
    /// Per-slot host-side captured-graph bookkeeping, indexed by
    /// [`Self::graph_slot`]'s [`DeviceGraphSlot::index`]. Splitting these fields
    /// off per slot lets the M=1 `Primary` decode graph and the M=k+1 `Verify`
    /// speculative-verify graph coexist on one executor without clobbering each
    /// other's captured signature/schedule/warm state every step (the `replays=0`
    /// MTP blocker). Greedy only ever drives `Primary` (index 0), so its
    /// bookkeeping stays byte-identical to the historical single-field layout.
    pub(super) slot_capture: [SlotCaptureState; DeviceGraphSlot::COUNT],
    /// Output value ids of every control-flow (`If`/`Loop`/`Scan`) node. ONNX
    /// shape inference cannot statically resolve a control-flow output whose
    /// branches declare different shapes (e.g. LongRoPE's `If` selecting a short
    /// vs. long RoPE cos/sin cache), so such outputs stay symbolic and any
    /// downstream capturable kernel that reads one would form a per-consumer
    /// eager seam. Within a decode generation the selected branch is stable, so
    /// [`Self::seed_control_flow_capture_shapes`] seeds each output's concrete
    /// shape from the prior run for capture planning, folding those consumers
    /// back into captured segments. Computed once at build.
    pub(super) control_flow_output_values: HashSet<ValueId>,
    /// Build-time set of GROWING symbols: the KV/past/total-sequence-length
    /// symbols on the sequence axis of attention `present`/`past` KV caches (GQA,
    /// default `Attention`, `IndexShare`, `CompressedSparseAttention` — incl. the
    /// ratio-4 `selections` axis), unioned with a generic scan of the model's
    /// declared `past…`/`present…` rank-4 KV I/O, and then CLOSED under shape
    /// inference's broadcast symbol unification. Computed once at build (see
    /// [`compute_capture_growing_symbols`](super::kernel_cache::compute_capture_growing_symbols)).
    /// The shared pointwise/elementwise/bitwise/prelu capture gate rejects an op
    /// whose INPUT **or** OUTPUT references any of these symbols — a denylist on
    /// both edges. The OUTPUT check keeps eager any op sized by a growing length;
    /// the INPUT check plus the class closure keep eager both a first-hop alias
    /// and any DOWNSTREAM consumer that only ever sees the pinned-looking
    /// representative (finding 1). A benign FRESH symbol (warm-decode seeded,
    /// non-growing, not unified with a growing one) is absent from this set, so
    /// ops carrying it stay capturable — preserving the 154→34 collapse.
    pub(super) capture_growing_symbols: HashSet<SymbolId>,
    /// Independent positive growth evidence, refreshed with capacity pinning.
    pub(super) kernel_shape_facts: Vec<KernelShapeFacts>,
    /// KV sequence-axis symbols pinned CONSTANT to their bound physical capacity
    /// by [`Self::pin_fixed_capacity_kv_capture_symbols`] once the engine has
    /// bound fixed-capacity, device-valid-length KV (see
    /// [`super::kernel_cache::collect_capacity_pinned_kv_symbols`]). Empty until
    /// the engine calls the pin; recorded for diagnostics/tests and to document
    /// which symbols were removed from `capture_growing_symbols`.
    pub(super) capacity_pinned_kv_symbols: HashSet<SymbolId>,
    /// Node whose kernel returned an error while recording a captured segment,
    /// set transiently by [`Self::run_plan_segmented`] so the capture retry loop
    /// can quarantine its op-type. `None` outside a failed capture pass.
    pub(super) last_capture_failed_node: Option<NodeId>,
    /// Run-scoped zero-copy **view** metadata (§5.4). A value id present here is
    /// a strided view aliasing another value's buffer (a layout/movement-op
    /// output such as `Slice`) rather than an owner in [`Self::buffers`]. Built
    /// during the run loop and cleared at the start of every run.
    pub(super) views: FastMap<ValueId, ValueView>,
    /// Run-scoped set of buffer-owning value ids that have ≥1 live view alias.
    /// A pinned buffer must not be reused or deallocated for the remainder of
    /// the run (conservative liveness: a source buffer outlives every view that
    /// aliases it, guaranteeing no use-after-free). Cleared each run.
    pub(super) pinned: FastSet<ValueId>,
    /// Value ids whose runtime value is a **sequence of tensors** rather than a
    /// single tensor (produced by `SequenceEmpty`/`SequenceConstruct`/
    /// `SequenceInsert`/`SequenceErase`/`SplitToSequence`). Computed once at
    /// build; these values own no [`DeviceBuffer`] and are skipped by buffer
    /// sizing — their storage lives in [`Self::sequences`] at run time.
    pub(super) sequence_values: HashSet<ValueId>,
    pub(super) optional_values: HashMap<ValueId, super::optional_ops::PayloadKind>,
    pub(super) optionals: HashMap<ValueId, Option<super::optional_ops::OptionalPayload>>,
    /// Most recent activation-memory planner result from a measured top-level
    /// eager run once shapes and view aliases are concrete. Stage-2 replay and
    /// nested runs skip re-planning and leave this as the last measured top-level
    /// result. Observational only: the executor still owns one buffer per value
    /// until issue #514's allocator surgery lands.
    pub(super) activation_memory_plan: Option<ActivationMemoryPlanStats>,
    /// Allocation owners promoted into ref-counted storage when a tensor enters
    /// an ONNX Sequence. `buffers` retains a non-owning dispatch alias, while
    /// sequence elements clone the owner Arc. At the next run boundary, after
    /// all sequence handles are cleared, the unique owner is restored to
    /// `buffers` before any input/output can be mutated.
    pub(super) shared_buffers: FastMap<ValueId, Arc<TensorBackingOwner>>,
    /// Run-scoped storage for sequence values: `value id → SequenceValue`. A
    /// [`SequenceValue`] holds its elements as `Arc`-shared immutable tensors,
    /// so a sequence op that inserts/erases/etc. shares element `Arc`s with the
    /// source rather than deep-copying bytes (see [`crate::sequence`] for the
    /// no-copy + no-race invariants). Cleared each run.
    pub(super) sequences: HashMap<ValueId, SequenceValue>,
    /// Run-scoped **zero-copy** backing for a *tensor* value whose bytes are a
    /// shared sequence element (the output of `SequenceAt`): the tensor aliases
    /// the element's `Arc` instead of owning a `DeviceBuffer`, so no bytes are
    /// copied out of the sequence. A downstream kernel reads it through a
    /// [`TensorView`] over the `Arc`'s bytes; it is materialized to owned bytes
    /// only at the graph-output/control-flow boundary. Cleared each run.
    pub(super) seq_elem_values: HashMap<ValueId, SeqTensor>,
    pub(super) execution_provider_fallback_report: Option<ExecutionProviderFallbackReport>,
    /// Shared runtime trace context. Defaults to a disabled [`TraceContext::noop`]
    /// so an untraced run pays only a single relaxed atomic load per op when
    /// deciding whether to open a span. When enabled, the executor opens one
    /// span per executed op so kernels can attach kernel-variant and
    /// capture-rejection reasons via [`annotate_current_span_with`].
    pub(super) trace: TraceContext,
    /// Reusable scratch for the resolved input shapes of the node currently
    /// being dispatched by [`Self::exec_kernel_node`]. Refilled (truncate +
    /// refill, retaining inner `Vec` capacity) once per node via
    /// [`Self::refill_input_shapes`], so a steady-state decode step performs no
    /// per-node `Vec<Vec<usize>>` allocation for shape lookup. Reuse invariant:
    /// it is fully rewritten at the top of each `exec_kernel_node` call and only
    /// read within that same call — never aliased or carried across nodes.
    pub(super) scratch_input_shapes: Vec<Vec<usize>>,
    /// Bounded per-executor dispatch metadata reused by fixed-shape runs.
    pub(super) scratch_input_infos: Vec<InInfo>,
    pub(super) scratch_input_views: ParkedViewVec<TensorView<'static>>,
    pub(super) scratch_output_views: ParkedViewVec<TensorMut<'static>>,
    pub(super) scratch_output_shapes: Vec<Vec<usize>>,
    pub(super) scratch_output_strides: Vec<SmallVec<[i64; 6]>>,
    pub(super) scratch_materialized_inputs: Vec<Option<(Vec<u8>, Vec<i64>)>>,
    /// Persistent run metadata reused by device-bound eager execution.
    pub(super) scratch_external_bindings: ExternalBindings<'static>,
    pub(super) scratch_resolved_shapes: FastMap<ValueId, Vec<usize>>,
    /// Non-immutable-initializer, non-container value traversal order prepared
    /// once with the executor for per-run buffer sizing.
    pub(super) buffer_candidate_ids: Vec<ValueId>,
    /// O(1) membership set for `graph.outputs` (avoids O(outputs) linear scans
    /// in per-node in-place aliasing and input borrowing checks).
    pub(super) graph_output_set: FastSet<ValueId>,
    /// Precomputed `(original_ptr, original_len, ExternalMmapRegion)` for
    /// immutable external-mmap initializers so hot-path input binding verifies
    /// borrowed provenance in O(1) without hashing shard paths.
    pub(super) immutable_mmap_provenance: FastMap<ValueId, (usize, usize, ExternalMmapRegion)>,
    /// Precomputed per-input binding shape policies derived once from the
    /// immutable `(graph, plan)` at executor construction so per-step external
    /// and in-place KV alias bindings resolve in O(1) without graph walks.
    pub(super) input_binding_shape_policies: FastMap<ValueId, InputBindingShapePolicy>,
    /// F5 Stage 1 — master switch for the steady-state decode-plan memo. Default
    /// ON; disabled by `ONNX_GENAI_DECODE_MEMO=0`. Consulted on the top-level CPU
    /// eager decode path — including the normal persistent-KV-binding case.
    pub(super) decode_memo_enabled: bool,
    /// When set (`ONNX_GENAI_DECODE_MEMO_VERIFY=1`, or always under
    /// `debug_assertions`), every memo replay is asserted equal to a fresh
    /// `resolve_soft` — the R1 verifiable safety net. Off in release by default.
    pub(super) decode_memo_verify: bool,
    /// The active decode-plan memo, primed after two consecutive plan-matching
    /// eager steps and rebuilt on any signature change.
    pub(super) decode_memo: Option<DecodePlanMemo>,
    /// Bindings of the previous memo-eligible eager step, diffed against the
    /// current step to derive the varying-symbol set (R1 two-real-step rule).
    pub(super) decode_memo_prev_bindings: Option<HashMap<SymbolId, usize>>,
    /// Diagnostic: what the memo did on the most recent memo-eligible eager
    /// step. Exposed to the guard tests.
    pub(super) decode_memo_last_action: DecodeMemoAction,
    /// F5 Stage 1 — persistent working shape map reused across decode steps.
    /// On a replay step it is taken in place (no allocation): its previous
    /// just-in-time entries are stripped, the length-invariant partition is left
    /// untouched (byte-identical by construction), and only the variant tail is
    /// re-substituted into its existing `Vec`s. The run loop then refills the
    /// small data-dependent tail. This is what makes replay genuinely
    /// allocation-amortized (Stage 1's whole purpose) rather than a per-token
    /// `HashMap`/`Vec` rebuild.
    pub(super) decode_memo_resolved: FastMap<ValueId, Vec<usize>>,
    /// Diagnostic counters (proof the memo actually fires on the real path, so a
    /// gate that silently excludes it is never shipped again). Incremented per
    /// memo-eligible eager step; a summary is emitted on drop when
    /// `ONNX_GENAI_DECODE_MEMO_STATS=1`.
    pub(super) decode_memo_primed_count: u64,
    pub(super) decode_memo_rebuilt_count: u64,
    pub(super) decode_memo_replayed_count: u64,
    /// Steps that routed through the memo path but were structurally ineligible
    /// (memo OFF, CUDA, nested, or non-eager) — counted only when the master
    /// switch is on, to make an over-restrictive gate observable.
    pub(super) decode_memo_ineligible_count: u64,
    /// F5 Stage 2 — cached invariant buffer/view plan. Present only after a
    /// successful memo rebuild that found ≥1 fully-invariant pure-view node; it
    /// records the zero-copy view aliases to reinstate and the pure-view plan
    /// nodes to elide on a matching replay, guarded by a per-source buffer
    /// identity signature. Invalidated on every non-replay step (mirrors the
    /// Stage-1 Chew defense-in-depth) so a stale plan from a retired/errored
    /// step can never serve a future replay. Default ON (shares the Stage-1
    /// `ONNX_GENAI_DECODE_MEMO` gate; set =0 to disable).
    pub(super) decode_view_plan: Option<DecodeViewPlan>,
    /// F5 Stage 2 counters. `views_reused` = zero-copy view aliases reinstated
    /// without rebuild; `dispatch_elided` = pure-view plan nodes whose re-dispatch
    /// was skipped. Both prove non-vacuous firing on the real decode path.
    pub(super) decode_views_reused_count: u64,
    pub(super) decode_dispatch_elided_count: u64,
    /// F5 Stage 2 defense-in-depth: consecutive replay steps whose buffer-identity
    /// signature failed to match (a source buffer moved/resized under a plan that
    /// classified it invariant). After [`STAGE2_SIG_MISMATCH_LIMIT`] such steps the
    /// view plan is disabled for the rest of the session — an invariant-buffer
    /// assumption that keeps breaking must never keep serving cached views.
    pub(super) decode_view_plan_sig_mismatch_streak: u32,
    /// Latched off after repeated signature mismatches (see above).
    pub(super) decode_view_plan_disabled: bool,
    /// Master switch for graph-level compute-in-place aliasing.
    pub(super) compute_in_place_enabled: bool,
    /// Release an intermediate value's buffer once its last consumer has run.
    ///
    /// Opt-in per session, and default OFF, because freeing lets a later run
    /// place the same value at a different address. A session that records a
    /// device graph needs its buffer addresses to stay put between the recording
    /// run and every replay, so capture-eligible sessions (the decoder) leave
    /// this alone. Prompt-phase component graphs never capture and are where the
    /// resident set actually hurts, so they turn it on.
    pub(super) release_dead_values_enabled: bool,
    /// Active only during a single large-footprint eager run (e.g. multi-token
    /// prefill) whose estimated intermediate activations exceed the transient
    /// streaming threshold. Skips upfront pre-allocation of internal node
    /// outputs, recycles dead intermediate buffers within the same stream-
    /// ordered run via `streaming_free_pool`, tracks exact view-source
    /// refcounts so view roots are reclaimed as soon as their last viewer dies,
    /// and sweeps any residual internal prefill buffers before returning to
    /// steady decode.
    pub(super) streaming_transient_run: bool,
    pub(super) streaming_view_refcounts: FastMap<ValueId, usize>,
    pub(super) streaming_dead_view_roots: FastSet<ValueId>,
    pub(super) streaming_free_pool: Vec<DeviceBuffer>,
    /// Successful dead-input buffer aliases, retained for parity/safety tests.
    pub(super) compute_in_place_alias_count: u64,
    /// Opt-in (default OFF) master switch for the single-trip `Scan` inline
    /// dual-path (`ONNX_GENAI_SCAN_INLINE_SINGLE_TRIP`). When ON, a `Scan` whose
    /// runtime scan-axis length is exactly 1 (a single decode step) runs its body
    /// once straight-line instead of the generic `exec_scan` loop; any other
    /// trip count — including prefill at `prompt_len > 1` — keeps the unchanged
    /// loop. The selection is at RUNTIME, keyed on the observed trip count, never
    /// baked into the graph: prefill and decode share one executor/plan, so a
    /// static single-trip rewrite would corrupt prefill. Flag OFF ⇒ every trip
    /// count uses the loop (zero behavior change). Slice 1a is host-execution
    /// only; it does not interact with device-graph capture.
    pub(super) scan_inline_single_trip_enabled: bool,
    /// Diagnostic: how many times the single-trip `Scan` inline path actually
    /// engaged over this executor's lifetime. `> 0` after a decode run proves the
    /// dual-path is non-vacuously firing (an on-model A/B and the CUDA-gated
    /// regression test read it to reject a silently-gated-out pass); it stays 0
    /// whenever the flag is OFF or every `Scan` runs at `trip_count != 1`.
    pub(super) scan_inline_single_trip_count: u64,
    /// Per-plan-node kernel pre-binding (Stage 3). Each slot stores the
    /// [`KernelKey`] from the most recent successful kernel lookup for that plan
    /// node. On subsequent dispatch, if the current input shapes match the stored
    /// key's shapes, the kernel is retrieved via `get_prebound` — a single
    /// `HashMap::get` with no allocation (the key is already owned). This
    /// eliminates the 2.15 µs/op dispatch tax (shape-vec allocation + hash) in
    /// steady-state decode.
    ///
    /// Populated lazily: `None` until the first successful dispatch of that node.
    /// Invalidated (replaced) when shapes change (prefill→decode transition).
    /// Control-flow and sequence nodes always have `None` (they don't use the
    /// kernel cache).
    pub(super) kernel_bindings: Vec<Option<KernelKey>>,
    /// Single readiness authority for this executor's provider-owned artifacts.
    /// Its epoch advances with concrete kernel specializations; every execute,
    /// capture, and replay path must observe `Complete` before enqueuing work.
    pub(super) provider_artifact_readiness: ProviderArtifactReadiness,
    pub(super) workspaces: WorkspaceLane,
    pub(super) persistent_workspace_upgrades: nxrt_ep_api::WorkspaceUpgradeAttempts,
    pub(super) step_workspace_upgrades: nxrt_ep_api::WorkspaceUpgradeAttempts,
    pub(super) workspace_completion: WorkspaceCompletion,
    /// When set, [`Executor::release_workspaces`] retains both lifetime peaks
    /// across runs. A captured graph bakes physical scratch addresses; if that
    /// backing is freed and re-reserved
    /// between the capture and a later replay (as happens once a larger M=K
    /// speculative verify forward reserves a bigger scratch than the M=1 decode),
    /// the replay reads a stale pointer and produces non-finite logits (#1647).
    /// Pinning the workspace at the M=K peak keeps the pointer stable across
    /// replays. Ordinary completed scratch instead enters reclaimable idle
    /// storage when the provider exposes its physical pressure registry.
    pub(super) pin_workspace_lane: bool,
    /// Present only during a scoped loan of the enclosing executor's actual
    /// workspace owners. This carries growth/capture policy, never raw addresses.
    pub(super) parent_workspace_policy: Option<ParentWorkspacePolicy>,
    /// Build-time gate: graphs without root metadata sites keep the context-free fast path.
    pub(super) has_workspace_metadata: bool,
    pub(super) workspace_collection_memo: Option<Arc<WorkspaceCollectionMemo>>,
    pub(super) workspace_refresh: WorkspaceRefreshFrontier,
    pub(super) workspace_node_locations: Vec<String>,
    /// One real Metadata-site witness per unclaimed direct child boundary.
    /// Used only as an unresolved marker, never a shape or retirement proof.
    pub(super) workspace_child_boundaries: Vec<WorkspaceSite>,
}

/// Structural identity is independent of diagnostic wording and distinguishes
/// repeated node IDs in nested graphs. This is cold metadata, not storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct WorkspaceSite {
    pub(super) scope: Vec<(NodeId, nxrt_ir::GraphAttribute)>,
    pub(super) node: NodeId,
}

/// Dense identity within one cold collection, including nested scopes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct WorkspaceSiteId(usize);
impl WorkspaceSiteId {
    pub(super) fn index(self) -> usize {
        self.0
    }
}

pub(super) enum WorkspaceSiteRegistration<'a> {
    Root {
        plan_index: usize,
        node: NodeId,
    },
    Nested {
        scope: &'a [(NodeId, nxrt_ir::GraphAttribute)],
        node: NodeId,
    },
}
struct WorkspaceIndexedSite {
    identity: WorkspaceSite,
    plan_index: Option<usize>,
    symbols: SmallVec<[SymbolId; 4]>,
}

struct WorkspaceSymbolDependency {
    binding: Option<usize>,
    sites: SmallVec<[WorkspaceSiteId; 2]>,
}

#[derive(Default)]
pub(super) struct WorkspaceDependencyIndex {
    sites: Vec<WorkspaceIndexedSite>,
    symbols: HashMap<SymbolId, WorkspaceSymbolDependency>,
}
impl WorkspaceDependencyIndex {
    pub(super) fn matches(&self, symbols: &HashMap<SymbolId, usize>) -> bool {
        self.symbols
            .iter()
            .all(|(symbol, saved)| symbols.get(symbol).copied() == saved.binding)
    }

    pub(super) fn changed_sites(
        &self,
        symbols: &HashMap<SymbolId, usize>,
        output: &mut Vec<WorkspaceSiteId>,
    ) {
        output.clear();
        for (symbol, saved) in &self.symbols {
            if symbols.get(symbol).copied() != saved.binding {
                output.extend_from_slice(&saved.sites);
            }
        }
        output.sort_unstable();
        output.dedup();
    }

    pub(super) fn site(&self, id: WorkspaceSiteId) -> &WorkspaceSite {
        &self.sites[id.index()].identity
    }
    pub(super) fn root_plan_index(&self, id: WorkspaceSiteId) -> Option<usize> {
        self.sites[id.index()].plan_index
    }
    fn apply_patch(
        &mut self,
        updates: &[WorkspaceSiteUpdate],
        additions: WorkspaceDependencyIndex,
    ) {
        let mut affected_symbols = SmallVec::<[SymbolId; 8]>::new();
        for update in updates {
            affected_symbols.extend(std::mem::take(
                &mut self.sites[update.original.index()].symbols,
            ));
        }
        affected_symbols.sort_unstable_by_key(|symbol| symbol.0);
        affected_symbols.dedup();
        // A shared symbol is filtered once, not once per changed consumer.
        for symbol in affected_symbols {
            let mut entry = match self.symbols.entry(symbol) {
                std::collections::hash_map::Entry::Occupied(entry) => entry,
                std::collections::hash_map::Entry::Vacant(_) => {
                    unreachable!("forward workspace edge has a reverse dependency")
                }
            };
            let saved = entry.get_mut();
            saved.sites.retain(|site| {
                updates
                    .binary_search_by_key(site, |update| update.original)
                    .is_err()
            });
            if saved.sites.is_empty() {
                entry.remove();
            }
        }
        for (local, site) in additions.sites.into_iter().enumerate() {
            self.sites[updates[local].original.index()].symbols = site.symbols;
        }
        for (symbol, mut addition) in additions.symbols {
            for local in &mut addition.sites {
                *local = updates[local.index()].original;
            }
            match self.symbols.entry(symbol) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(addition);
                }
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    let saved = entry.get_mut();
                    saved.binding = addition.binding;
                    saved.sites.extend(addition.sites);
                    saved.sites.sort_unstable();
                    saved.sites.dedup();
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn binding(&self, symbol: SymbolId) -> Option<Option<usize>> {
        self.symbols
            .get(&symbol)
            .map(|dependency| dependency.binding)
    }
    #[cfg(test)]
    pub(super) fn bindings(&self) -> HashMap<SymbolId, Option<usize>> {
        self.symbols
            .iter()
            .map(|(symbol, saved)| (*symbol, saved.binding))
            .collect()
    }
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.symbols.is_empty()
    }
}

#[derive(Default)]
pub(super) struct WorkspaceDependencyRecorder {
    index: WorkspaceDependencyIndex,
}
impl WorkspaceDependencyRecorder {
    pub(super) fn begin_site(
        &mut self,
        registration: WorkspaceSiteRegistration<'_>,
    ) -> WorkspaceSiteId {
        let (identity, plan_index) = match registration {
            WorkspaceSiteRegistration::Root { plan_index, node } => (
                WorkspaceSite {
                    scope: Vec::new(),
                    node,
                },
                Some(plan_index),
            ),
            WorkspaceSiteRegistration::Nested { scope, node } => (
                WorkspaceSite {
                    scope: scope.to_vec(),
                    node,
                },
                None,
            ),
        };
        let id = WorkspaceSiteId(self.index.sites.len());
        self.index.sites.push(WorkspaceIndexedSite {
            identity,
            plan_index,
            symbols: SmallVec::new(),
        });
        id
    }
    pub(super) fn record(
        &mut self,
        site: WorkspaceSiteId,
        symbol: SymbolId,
        binding: Option<usize>,
    ) {
        let saved = self
            .index
            .symbols
            .entry(symbol)
            .or_insert_with(|| WorkspaceSymbolDependency {
                binding,
                sites: SmallVec::new(),
            });
        debug_assert_eq!(
            saved.binding, binding,
            "one collection reads immutable symbol bindings"
        );
        // Serial reads hit the final consumer immediately. Keep the list sorted
        // and unique even if a caller interleaves two site-bound readers.
        if saved.sites.last() != Some(&site)
            && let Err(index) = saved.sites.binary_search(&site)
        {
            saved.sites.insert(index, site);
            self.index.sites[site.index()].symbols.push(symbol);
        }
    }
    pub(super) fn finish(self) -> WorkspaceDependencyIndex {
        self.index
    }
    #[cfg(test)]
    pub(super) fn bindings(&self) -> HashMap<SymbolId, Option<usize>> {
        self.index.bindings()
    }
}

/// Reusable invalidation frontier; a warm Run only compares watched bindings.
/// Structural/context invalidation requires a cold rebuild, while symbol changes
/// name the exact affected sites without walking graph nodes or allocating paths.
pub(super) struct WorkspaceRefreshFrontier {
    rebuild: bool,
    dirty: Vec<WorkspaceSiteId>,
}
impl Default for WorkspaceRefreshFrontier {
    fn default() -> Self {
        Self {
            rebuild: true,
            dirty: Vec::new(),
        }
    }
}
impl WorkspaceRefreshFrontier {
    pub(super) fn invalidate(&mut self) {
        self.rebuild = true;
        self.dirty.clear();
    }
    pub(super) fn refresh(
        &mut self,
        dependencies: &WorkspaceDependencyIndex,
        symbols: &HashMap<SymbolId, usize>,
    ) {
        dependencies.changed_sites(symbols, &mut self.dirty);
        self.rebuild = false;
    }
    pub(super) fn is_current(&self) -> bool {
        !self.rebuild && self.dirty.is_empty()
    }
    pub(super) fn take_dirty_buffer(&mut self) -> Vec<WorkspaceSiteId> {
        // A staged candidate is not yet a current execution certificate.
        self.rebuild = true;
        std::mem::take(&mut self.dirty)
    }
    pub(super) fn restore_dirty_buffer(&mut self, dirty: Vec<WorkspaceSiteId>) {
        self.dirty = dirty;
    }
    pub(super) fn mark_current(&mut self) {
        self.rebuild = false;
        self.dirty.clear();
    }
    #[cfg(test)]
    pub(super) fn matched_for_test() -> Self {
        Self {
            rebuild: false,
            dirty: Vec::new(),
        }
    }
    #[cfg(test)]
    pub(super) fn dirty_sites<'a>(
        &self,
        dependencies: &'a WorkspaceDependencyIndex,
    ) -> Vec<&'a WorkspaceSite> {
        self.dirty.iter().map(|id| dependencies.site(*id)).collect()
    }
}

pub(super) enum WorkspacePendingReason {
    InputShape(String),
    Node(String),
}
pub(super) struct PendingWorkspaceSite {
    pub(super) site: WorkspaceSite,
    pub(super) reason: WorkspacePendingReason,
}
impl PendingWorkspaceSite {
    pub(super) fn input_shape(
        scope: &[(NodeId, nxrt_ir::GraphAttribute)],
        node: NodeId,
        reason: String,
    ) -> Self {
        Self {
            site: WorkspaceSite {
                scope: scope.to_vec(),
                node,
            },
            reason: WorkspacePendingReason::InputShape(reason),
        }
    }
    pub(super) fn node(
        scope: &[(NodeId, nxrt_ir::GraphAttribute)],
        node: NodeId,
        reason: String,
    ) -> Self {
        Self {
            site: WorkspaceSite {
                scope: scope.to_vec(),
                node,
            },
            reason: WorkspacePendingReason::Node(reason),
        }
    }
    pub(super) fn describe(&self) -> String {
        let scope = self
            .site
            .scope
            .iter()
            .map(|(owner, attribute)| format!("node#{}/{attribute}/", owner.0))
            .collect::<String>();
        match &self.reason {
            WorkspacePendingReason::InputShape(reason) if scope.is_empty() => reason.clone(),
            WorkspacePendingReason::InputShape(reason) => format!("{scope}{reason}"),
            WorkspacePendingReason::Node(reason) => {
                format!("{scope}node #{} {reason}", self.site.node.0)
            }
        }
    }
}

/// Exact-metadata bounds that can justify retiring a shared lane. Reservation
/// bounds from a different (bounded) shape are deliberately not certificates.
#[derive(Clone, Copy)]
pub(super) struct WorkspaceRetirementPlan {
    persistent: WorkspaceRequirement,
    step: WorkspaceRequirement,
    uncertainty: RetirementUncertainty,
}

#[derive(Clone, Copy, Default)]
enum RetirementUncertainty {
    #[default]
    AllKnown,
    OnlyRoot(NodeId),
    Other,
}

impl Default for WorkspaceRetirementPlan {
    fn default() -> Self {
        Self {
            persistent: WorkspaceRequirement::NONE,
            step: WorkspaceRequirement::NONE,
            uncertainty: RetirementUncertainty::default(),
        }
    }
}

impl WorkspaceRetirementPlan {
    pub(super) fn record(
        &mut self,
        scope: &[(NodeId, nxrt_ir::GraphAttribute)],
        node: NodeId,
        bound: Option<WorkspaceRequirement>,
    ) {
        if let Some(bound) = bound {
            let peak = match bound.lifetime {
                WorkspaceLifetime::SessionPersistent => &mut self.persistent,
                WorkspaceLifetime::StepScoped => &mut self.step,
            };
            // Only minima authorize retirement; preferred capacity is optional.
            super::bindings::merge_workspace_peak(peak, workspace_minimum(bound));
        } else {
            self.uncertainty = match (&self.uncertainty, scope.is_empty()) {
                (RetirementUncertainty::AllKnown, true) => RetirementUncertainty::OnlyRoot(node),
                (RetirementUncertainty::OnlyRoot(existing), true) if *existing == node => {
                    RetirementUncertainty::OnlyRoot(node)
                }
                _ => RetirementUncertainty::Other,
            };
        }
    }

    pub(super) fn floor_for_root(
        &self,
        node: NodeId,
        lifetime: WorkspaceLifetime,
    ) -> nxrt_ep_api::WorkspaceTightFloor {
        self.floor(Some(node), lifetime)
    }

    pub(super) fn floor(
        &self,
        current: Option<NodeId>,
        lifetime: WorkspaceLifetime,
    ) -> nxrt_ep_api::WorkspaceTightFloor {
        let mut floor = match lifetime {
            WorkspaceLifetime::SessionPersistent => self.persistent,
            WorkspaceLifetime::StepScoped => self.step,
        };
        floor.lifetime = lifetime;
        match self.uncertainty {
            RetirementUncertainty::AllKnown => nxrt_ep_api::WorkspaceTightFloor::Known(floor),
            RetirementUncertainty::OnlyRoot(node) if current == Some(node) => {
                nxrt_ep_api::WorkspaceTightFloor::Known(floor)
            }
            _ => nxrt_ep_api::WorkspaceTightFloor::Retained(floor),
        }
    }
}

fn workspace_minimum(mut requirement: WorkspaceRequirement) -> WorkspaceRequirement {
    requirement.capacity = nxrt_ep_api::CapacityRange::exact(requirement.capacity.minimum());
    requirement
}

/// Provenance determines whether a reservation estimate is also an exact
/// shared-lane retirement certificate. A temporary instance never supplies one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WorkspaceBoundEvidence {
    Exact,
    Bounded,
    Temporary,
}

/// Canonical facts for one registered metadata site. Deferred reasons belong
/// here once; reports and scope summaries borrow them rather than copying them.
pub(super) enum WorkspaceSitePreparation {
    Ready {
        requirement: WorkspaceRequirement,
        evidence: WorkspaceBoundEvidence,
    },
    Deferred(Vec<PendingWorkspaceSite>),
}

#[derive(Clone, Copy)]
struct WorkspaceSiteContribution {
    reservation: Option<WorkspaceRequirement>,
    retirement: Option<WorkspaceRequirement>,
    uncertain: bool,
    deferred: bool,
}
impl WorkspaceSitePreparation {
    fn contribution(
        &self,
        site: &WorkspaceSite,
        has_membership: bool,
    ) -> Result<WorkspaceSiteContribution> {
        match self {
            Self::Deferred(_) => Ok(WorkspaceSiteContribution {
                reservation: None,
                retirement: None,
                uncertain: true,
                deferred: true,
            }),
            Self::Ready {
                requirement,
                evidence,
            } => {
                if *evidence == WorkspaceBoundEvidence::Temporary {
                    if site.scope.is_empty() {
                        return Err(SessionError::Internal(format!(
                            "workspace site #{} uses a temporary-instance estimate outside a nested scope; collect root metadata through its retained compiled entry",
                            site.node.0
                        )));
                    }
                } else if !has_membership {
                    return Err(SessionError::Internal(format!(
                        "workspace site #{} in scope {:?} has no compiled-instance membership for its metadata result; collect through its retained compiled entry before publishing the summary",
                        site.node.0, site.scope
                    )));
                }
                Ok(WorkspaceSiteContribution {
                    reservation: (!requirement.capacity.is_empty()).then_some(*requirement),
                    retirement: (*evidence != WorkspaceBoundEvidence::Bounded)
                        .then(|| workspace_minimum(*requirement)),
                    uncertain: *evidence != WorkspaceBoundEvidence::Exact,
                    deferred: false,
                })
            }
        }
    }
}

/// Reservation planning may use declared bounds; execution must not compile
/// speculative specializations for unknown intermediate runtime dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WorkspaceCollectionPolicy {
    ReservationBounds,
    ExecutionExact,
}

impl WorkspaceCollectionPolicy {
    fn check_preparation(self, node: NodeId, preparation: &WorkspaceSitePreparation) -> Result<()> {
        if self == Self::ExecutionExact
            && matches!(
                preparation,
                WorkspaceSitePreparation::Ready {
                    evidence: WorkspaceBoundEvidence::Bounded,
                    ..
                }
            )
        {
            return Err(SessionError::Internal(format!(
                "execution-exact workspace collection cannot install a bounded estimate for node #{}; defer this site until its actual metadata is available",
                node.0
            )));
        }
        Ok(())
    }
}

/// Per-site facts plus derived summaries, without backing or admission ownership.
pub(super) struct CollectedWorkspaceRequirements {
    pub(super) policy: WorkspaceCollectionPolicy,
    pub(super) dependencies: WorkspaceDependencyIndex,
    pub(super) validity: WorkspaceCollectionValidity,
    pub(super) persistent: WorkspaceRequirement,
    pub(super) step: WorkspaceRequirement,
    pub(super) retirement: WorkspaceRetirementPlan,
    site_results: Vec<WorkspaceSitePreparation>,
    pending_sites: Vec<WorkspaceSiteId>,
}
impl CollectedWorkspaceRequirements {
    pub(super) fn from_sites(
        dependencies: WorkspaceDependencyIndex,
        validity: WorkspaceCollectionValidity,
        site_results: Vec<WorkspaceSitePreparation>,
        policy: WorkspaceCollectionPolicy,
    ) -> Result<Self> {
        if dependencies.sites.len() != site_results.len() {
            return Err(SessionError::Internal(format!(
                "workspace metadata collection registered {} sites but produced {} results; every registered workspace site must produce exactly one result before publication",
                dependencies.sites.len(),
                site_results.len()
            )));
        }
        for (site, preparation) in dependencies.sites.iter().zip(&site_results) {
            policy.check_preparation(site.identity.node, preparation)?;
        }
        if !validity.is_current() {
            return Err(SessionError::Internal("workspace collection was invalidated before summary construction; retry preparation with stable compiled bindings".into()));
        }
        let summary = WorkspaceCollectionSummary::from_views(
            &dependencies.sites,
            site_results
                .iter()
                .enumerate()
                .map(|(index, result)| (result, validity.covers_site(WorkspaceSiteId(index)))),
        )?;
        Ok(Self {
            policy,
            dependencies,
            validity,
            persistent: summary.persistent,
            step: summary.step,
            retirement: summary.retirement,
            site_results,
            pending_sites: summary
                .pending_sites
                .expect("cold summary owns its pending index"),
        })
    }

    pub(super) fn commit_patch(
        &mut self,
        updates: Vec<WorkspaceSiteUpdate>,
        dependencies: WorkspaceDependencyIndex,
        summary: WorkspaceCollectionSummary,
        memberships: WorkspaceMembershipPatch,
    ) {
        self.dependencies.apply_patch(&updates, dependencies);
        for update in updates {
            self.site_results[update.original.index()] = update.preparation;
        }
        self.persistent = summary.persistent;
        self.step = summary.step;
        self.retirement = summary.retirement;
        if let Some(pending) = summary.pending_sites {
            self.pending_sites = pending;
        }
        self.validity.commit_patch(memberships);
    }

    pub(super) fn current_retirement(&self) -> Option<&WorkspaceRetirementPlan> {
        self.validity.is_current().then_some(&self.retirement)
    }

    pub(super) fn site_preparation(
        &self,
        site: WorkspaceSiteId,
    ) -> Option<&WorkspaceSitePreparation> {
        self.site_results.get(site.index())
    }

    pub(super) fn pending(&self) -> impl Iterator<Item = &PendingWorkspaceSite> {
        self.pending_sites.iter().flat_map(|site| {
            match self
                .site_preparation(*site)
                .expect("pending sites belong to this collection")
            {
                WorkspaceSitePreparation::Deferred(reasons) => reasons.as_slice(),
                WorkspaceSitePreparation::Ready { .. } => {
                    unreachable!("pending index only names Deferred results")
                }
            }
        })
    }

    pub(super) fn report(&self) -> WorkspacePreparationReport {
        let known = WorkspaceBounds::from_requirements([self.persistent, self.step]);
        if self.pending_sites.is_empty() {
            WorkspacePreparationReport::Complete(known)
        } else {
            WorkspacePreparationReport::Deferred {
                known,
                pending: self.pending().map(PendingWorkspaceSite::describe).collect(),
            }
        }
    }
}

/// Derived values for a staged metadata transaction; no ownership promise.
pub(super) struct WorkspaceCollectionSummary {
    pub(super) persistent: WorkspaceRequirement,
    pub(super) step: WorkspaceRequirement,
    retirement: WorkspaceRetirementPlan,
    pending_sites: Option<Vec<WorkspaceSiteId>>,
}
impl WorkspaceCollectionSummary {
    fn from_views<'a>(
        sites: &[WorkspaceIndexedSite],
        results: impl IntoIterator<Item = (&'a WorkspaceSitePreparation, bool)>,
    ) -> Result<Self> {
        let mut results = results.into_iter();
        let mut persistent = WorkspaceRequirement::NONE;
        let mut step = WorkspaceRequirement::NONE;
        let mut retirement = WorkspaceRetirementPlan::default();
        let mut pending_sites = Vec::new();
        for (index, indexed) in sites.iter().enumerate() {
            let site = &indexed.identity;
            let (result, has_membership) = results.next().ok_or_else(|| {
                SessionError::Internal(
                    "workspace summary is missing a registered site result".into(),
                )
            })?;
            #[cfg(test)]
            WORKSPACE_SUMMARY_VISITS.with(|count| count.set(count.get() + 1));
            let contribution = result.contribution(site, has_membership)?;
            if contribution.uncertain {
                retirement.record(&site.scope, site.node, None);
            }
            if let Some(requirement) = contribution.retirement {
                retirement.record(&site.scope, site.node, Some(requirement));
            }
            if let Some(requirement) = contribution.reservation {
                let peak = match requirement.lifetime {
                    WorkspaceLifetime::SessionPersistent => &mut persistent,
                    WorkspaceLifetime::StepScoped => &mut step,
                };
                super::bindings::merge_workspace_peak(peak, requirement);
            }
            if contribution.deferred {
                pending_sites.push(WorkspaceSiteId(index));
            }
        }
        if results.next().is_some() {
            return Err(SessionError::Internal(
                "workspace summary has results without registered sites".into(),
            ));
        }
        Ok(Self {
            persistent,
            step,
            retirement,
            pending_sites: Some(pending_sites),
        })
    }
    fn try_patch(
        base: &CollectedWorkspaceRequirements,
        updates: &[WorkspaceSiteUpdate],
        validity: &WorkspaceCollectionValidity,
    ) -> Result<Option<Self>> {
        let head = Self {
            persistent: base.persistent,
            step: base.step,
            retirement: base.retirement,
            pending_sites: None,
        };
        head.try_changes(updates.iter().map(|update| {
            let site = base.dependencies.site(update.original);
            let old = base.site_results[update.original.index()].contribution(site, true)?;
            let new = update
                .preparation
                .contribution(site, validity.covers_site(update.candidate))?;
            Ok((old, new))
        }))
    }

    fn try_changes(
        &self,
        changes: impl IntoIterator<
            Item = Result<(WorkspaceSiteContribution, WorkspaceSiteContribution)>,
        >,
    ) -> Result<Option<Self>> {
        let mut reservation = [
            WorkspacePeakChange::new(WorkspaceLifetime::SessionPersistent, self.persistent),
            WorkspacePeakChange::new(WorkspaceLifetime::StepScoped, self.step),
        ];
        let mut retirement = [
            WorkspacePeakChange::new(
                WorkspaceLifetime::SessionPersistent,
                self.retirement.persistent,
            ),
            WorkspacePeakChange::new(WorkspaceLifetime::StepScoped, self.retirement.step),
        ];
        for change in changes {
            let (old, new) = change?;
            if old.uncertain != new.uncertain || old.deferred != new.deferred {
                return Ok(None);
            }
            for change in &mut reservation {
                change.record(old.reservation, new.reservation);
            }
            for change in &mut retirement {
                change.record(old.retirement, new.retirement);
            }
        }
        if reservation
            .iter()
            .chain(&retirement)
            .any(WorkspacePeakChange::may_fall)
        {
            return Ok(None);
        }
        let [persistent, step] = reservation.map(WorkspacePeakChange::finish);
        let [retained_persistent, retained_step] = retirement.map(WorkspacePeakChange::finish);
        Ok(Some(Self {
            persistent,
            step,
            retirement: WorkspaceRetirementPlan {
                persistent: retained_persistent,
                step: retained_step,
                uncertainty: self.retirement.uncertainty,
            },
            pending_sites: None,
        }))
    }
}

/// Removal is safe without a full fold only when every touched old maximum
/// is covered by a new contribution in the same lifetime and peak category.
struct WorkspacePeakChange {
    lifetime: WorkspaceLifetime,
    base: WorkspaceRequirement,
    additions: Option<WorkspaceRequirement>,
    minimum_removed: bool,
    preferred_removed: bool,
    alignment_removed: bool,
}
impl WorkspacePeakChange {
    fn new(lifetime: WorkspaceLifetime, base: WorkspaceRequirement) -> Self {
        Self {
            lifetime,
            base,
            additions: None,
            minimum_removed: false,
            preferred_removed: false,
            alignment_removed: false,
        }
    }
    fn record(&mut self, old: Option<WorkspaceRequirement>, new: Option<WorkspaceRequirement>) {
        if let Some(old) = old.filter(|requirement| requirement.lifetime == self.lifetime) {
            self.minimum_removed |= old.capacity.minimum() > 0
                && old.capacity.minimum() == self.base.capacity.minimum();
            self.preferred_removed |= old.capacity.preferred() > 0
                && old.capacity.preferred() == self.base.capacity.preferred();
            self.alignment_removed |= old.alignment > 1 && old.alignment == self.base.alignment;
        }
        if let Some(new) = new.filter(|requirement| requirement.lifetime == self.lifetime) {
            if let Some(peak) = &mut self.additions {
                super::bindings::merge_workspace_peak(peak, new);
            } else {
                self.additions = Some(new);
            }
        }
    }
    fn may_fall(&self) -> bool {
        let coverage = self.additions.unwrap_or(WorkspaceRequirement::NONE);
        (self.minimum_removed && coverage.capacity.minimum() < self.base.capacity.minimum())
            || (self.preferred_removed
                && coverage.capacity.preferred() < self.base.capacity.preferred())
            || (self.alignment_removed && coverage.alignment < self.base.alignment)
    }
    fn finish(mut self) -> WorkspaceRequirement {
        if let Some(additions) = self.additions {
            super::bindings::merge_workspace_peak(&mut self.base, additions);
        }
        self.base
    }
}

#[cfg(test)]
std::thread_local! { static WORKSPACE_SUMMARY_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
#[cfg(test)]
pub(super) fn workspace_summary_visits_for_test() -> usize {
    WORKSPACE_SUMMARY_VISITS.with(std::cell::Cell::get)
}

pub(super) struct WorkspaceSiteUpdate {
    pub(super) original: WorkspaceSiteId,
    pub(super) candidate: WorkspaceSiteId,
    pub(super) preparation: WorkspaceSitePreparation,
    pub(super) key: Option<KernelKey>,
}
pub(super) struct WorkspaceCollectionPatch {
    pub(super) base: Arc<WorkspaceCollectionMemo>,
    pub(super) updates: Vec<WorkspaceSiteUpdate>,
    pub(super) dependencies: WorkspaceDependencyIndex,
    pub(super) validity: WorkspaceCollectionValidity,
    pub(super) summary: WorkspaceCollectionSummary,
}
impl WorkspaceCollectionPatch {
    pub(super) fn new(
        base: Arc<WorkspaceCollectionMemo>,
        updates: Vec<WorkspaceSiteUpdate>,
        dependencies: WorkspaceDependencyIndex,
        validity: WorkspaceCollectionValidity,
    ) -> Result<Self> {
        if !validity.is_current()
            || updates.len() != dependencies.sites.len()
            || updates
                .windows(2)
                .any(|pair| pair[0].original >= pair[1].original)
            || updates.iter().enumerate().any(|(index, update)| {
                update.candidate.index() != index
                    || update.key.is_some() != validity.covers_site(update.candidate)
                    || update.original.index() >= base.collected.site_results.len()
                    || base.collected.dependencies.site(update.original)
                        != dependencies.site(update.candidate)
                    || base.collected.dependencies.root_plan_index(update.original)
                        != dependencies.root_plan_index(update.candidate)
            })
        {
            return Err(SessionError::Internal("workspace patch has invalid instances or non-unique site identities; rebuild preparation before committing metadata".into()));
        }
        for update in &updates {
            base.collected.policy.check_preparation(
                dependencies.site(update.candidate).node,
                &update.preparation,
            )?;
        }
        base.collected.validity.validate_unchanged(&updates)?;
        let summary = if let Some(summary) =
            WorkspaceCollectionSummary::try_patch(&base.collected, &updates, &validity)?
        {
            summary
        } else {
            let mut pending = updates.iter().peekable();
            let views = base
                .collected
                .site_results
                .iter()
                .enumerate()
                .map(|(index, old)| {
                    if pending
                        .peek()
                        .is_some_and(|update| update.original.index() == index)
                    {
                        let update = pending.next().unwrap();
                        (&update.preparation, validity.covers_site(update.candidate))
                    } else {
                        (
                            old,
                            base.collected.validity.covers_site(WorkspaceSiteId(index)),
                        )
                    }
                });
            WorkspaceCollectionSummary::from_views(&base.collected.dependencies.sites, views)?
        };
        Ok(Self {
            base,
            updates,
            dependencies,
            validity,
            summary,
        })
    }
}
pub(super) enum WorkspaceCollectionCandidate {
    Full(CollectedWorkspaceRequirements),
    Patch(WorkspaceCollectionPatch),
}
impl WorkspaceCollectionCandidate {
    pub(super) fn bounds(&self) -> (WorkspaceRequirement, WorkspaceRequirement) {
        match self {
            Self::Full(collected) => (collected.persistent, collected.step),
            Self::Patch(patch) => (patch.summary.persistent, patch.summary.step),
        }
    }
}

/// Successful metadata collection, including unresolved sites. This is not
/// ownership, funding, or a claim that preparation is complete.
/// Bounds also depend on the provider execution context. Shapes are derived
/// from graph/weight metadata and these symbols;
/// growing-symbol classification supplies the remaining capacity-bound input.
/// Store peaks, never borrowed addresses or admission/ownership proofs.
pub(super) struct WorkspaceCollectionMemo {
    pub(super) context: nxrt_ep_api::WorkspaceContextKey,
    pub(super) output_bindings: WorkspaceOutputBindings,
    pub(super) growing_symbols: HashSet<SymbolId>,
    pub(super) artifacts: ExecutorArtifactConfig,
    pub(super) collected: CollectedWorkspaceRequirements,
}

impl WorkspaceCollectionMemo {
    pub(super) fn current_retirement(
        &self,
        context: nxrt_ep_api::WorkspaceContextKey,
    ) -> Option<&WorkspaceRetirementPlan> {
        if self.context != context {
            return None;
        }
        self.collected.current_retirement()
    }
}

#[derive(Default)]
pub(super) struct WorkspaceOutputBindings(Vec<WorkspaceOutputBinding>);

struct WorkspaceOutputBinding {
    value: ValueId,
    dtype: DataType,
    shape: Vec<usize>,
    accepts_subshape: bool,
    strides: Option<Vec<i64>>,
    fixed_stride_shape: Option<Vec<usize>>,
}

impl WorkspaceOutputBindings {
    pub(super) fn from_external(external: &ExternalBindings<'_>) -> Self {
        let mut outputs = external
            .outputs
            .iter()
            .map(|(&value, bound)| WorkspaceOutputBinding {
                value,
                dtype: bound.dtype,
                shape: bound.shape.clone(),
                accepts_subshape: bound.accepts_subshape,
                strides: bound.strides.clone(),
                fixed_stride_shape: bound.fixed_stride_shape.clone(),
            })
            .collect::<Vec<_>>();
        outputs.sort_unstable_by_key(|output| output.value.0);
        Self(outputs)
    }

    pub(super) fn matches(&self, external: &ExternalBindings<'_>) -> bool {
        self.0.len() == external.outputs.len()
            && self.0.iter().all(|output| {
                external.outputs.get(&output.value).is_some_and(|bound| {
                    output.dtype == bound.dtype
                        && output.shape == bound.shape
                        && output.accepts_subshape == bound.accepts_subshape
                        && output.strides == bound.strides
                        && output.fixed_stride_shape == bound.fixed_stride_shape
                })
            })
    }
}

#[derive(Clone, Copy)]
pub(super) struct WorkspaceScopeFloors {
    persistent: nxrt_ep_api::WorkspaceTightFloor,
    step: nxrt_ep_api::WorkspaceTightFloor,
}
impl Default for WorkspaceScopeFloors {
    fn default() -> Self {
        Self {
            persistent: nxrt_ep_api::WorkspaceTightFloor::Unresolved,
            step: nxrt_ep_api::WorkspaceTightFloor::Unresolved,
        }
    }
}
impl WorkspaceScopeFloors {
    pub(super) fn for_lifetime(
        self,
        lifetime: WorkspaceLifetime,
    ) -> nxrt_ep_api::WorkspaceTightFloor {
        match lifetime {
            WorkspaceLifetime::SessionPersistent => self.persistent,
            WorkspaceLifetime::StepScoped => self.step,
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct ParentWorkspacePolicy {
    pub(super) replacement: WorkspaceReplacement,
    pub(super) floors: WorkspaceScopeFloors,
}
impl Executor {
    pub(super) fn workspace_floors_for_children(&self) -> Result<WorkspaceScopeFloors> {
        let local = |lifetime| {
            self.workspace_collection_memo
                .as_ref()
                .filter(|_| self.workspace_refresh.is_current())
                .map_or(nxrt_ep_api::WorkspaceTightFloor::Unresolved, |memo| {
                    memo.current_retirement(self.ep.workspace_preparation_context().read())
                        .map_or(nxrt_ep_api::WorkspaceTightFloor::Unresolved, |plan| {
                            plan.floor(None, lifetime)
                        })
                })
        };
        let inherit = |lifetime| -> Result<_> {
            let local = local(lifetime);
            Ok(if let Some(parent) = self.parent_workspace_policy {
                local.within_borrowed_scope(parent.floors.for_lifetime(lifetime))?
            } else {
                local.without_retirement()
            })
        };
        Ok(WorkspaceScopeFloors {
            persistent: inherit(WorkspaceLifetime::SessionPersistent)?,
            step: inherit(WorkspaceLifetime::StepScoped)?,
        })
    }
}

/// An exclusive, run-scoped loan of the enclosing executor's actual lanes.
/// The enclosing execution is paused until both final owners are returned.
pub(crate) struct ParentWorkspaces<'a> {
    pub(super) persistent: &'a mut Option<PreparedWorkspace>,
    pub(super) step: &'a mut Option<PreparedWorkspace>,
    pub(super) completion: &'a mut WorkspaceCompletion,
    pub(super) replacement: WorkspaceReplacement,
    pub(super) floors: WorkspaceScopeFloors,
    pub(super) provider: &'a Arc<dyn ExecutionProvider>,
}

/// Holds the only executor that may use the borrowed owners until Drop restores
/// them. No callback, allocation or retirement is performed by Drop.
pub(super) struct ChildWorkspaceLoan<'a> {
    pub(super) executor: &'a mut Executor,
    pub(super) parent: ParentWorkspaces<'a>,
}

pub(super) struct PreparedWorkspace {
    pub(super) buffer: WorkspaceAllocation,
    pub(super) bytes: usize,
    pub(super) alignment: usize,
}

impl PreparedWorkspace {
    pub(super) fn from_buffer(buffer: WorkspaceAllocation) -> Self {
        Self {
            bytes: buffer.len(),
            alignment: buffer.alignment(),
            buffer,
        }
    }
}

/// After this many consecutive buffer-identity signature mismatches, F5 Stage 2
/// view reuse is latched off for the session (Chew defense-in-depth).
pub(super) const STAGE2_SIG_MISMATCH_LIMIT: u32 = 2;

/// Run-scoped metadata for a zero-copy view value: it owns no buffer but
/// borrows `source`'s buffer with the given (real, possibly non-contiguous or
/// negative-strided) geometry. `strides`/`byte_offset` are expressed relative
/// to `source`'s allocation base, so a view-of-a-view is flattened to a single
/// hop whose `source` is always a real buffer owner (never itself a view).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ValueView {
    pub(super) source: ValueId,
    pub(super) shape: Vec<usize>,
    pub(super) strides: Vec<i64>,
    pub(super) byte_offset: usize,
}

/// F5 Stage 1 — steady-state decode-plan memo.
///
/// [`Executor::resolve_soft`] is a **pure function of the current symbol
/// `bindings`** (see [`substitute`]): a value's resolved shape depends only on
/// its interned [`Shape`] and the bindings, and [`Executor::bind_symbols`]
/// derives bindings purely from the input *shapes*. During steady-state
/// single-token (M=1) decode only a small set of length symbols changes each
/// step, so every value whose shape references no such symbol resolves to a
/// byte-identical shape every step. This memo caches that length-invariant
/// partition and, on a plan-matching step, re-substitutes only the small
/// length-varying tail — avoiding a full ~600-entry map rebuild per token.
///
/// **Soundness (why a wrong shape can never be replayed).** A step may replay
/// the invariant partition iff every symbol the memo did *not* classify as
/// varying has the same binding it was built under and the bound-symbol set is
/// identical ([`DecodePlanMemo::matches`]). Because each invariant shape
/// references only static dims and non-varying symbols, an unchanged
/// non-varying binding set guarantees it re-substitutes to the identical value —
/// so the replayed map is byte-identical to a fresh `resolve_soft`. Crucially,
/// if a symbol that *actually* varies were mis-classified invariant, its next
/// change is a change to a **non-varying** binding ⇒ `matches` fails ⇒ the memo
/// rebuilds; a stale shape is therefore never emitted, regardless of how
/// `decode_varying` was derived. The variant tail is always re-substituted from
/// the fresh bindings, never replayed. A debug/opt-in full re-resolve
/// ([`Executor::decode_memo_verify`]) asserts equality every replay (R1 net).
pub(super) struct DecodePlanMemo {
    /// Bindings the invariant partition was built under — the replay guard.
    pub(super) reference_bindings: HashMap<SymbolId, usize>,
    /// Symbols observed to change value between two consecutive real eager
    /// steps (R1: derived by diffing, never guessed).
    pub(super) decode_varying: HashSet<SymbolId>,
    /// Resolved shape of every value whose [`Shape`] references no varying
    /// symbol — replayed verbatim.
    pub(super) invariant_shapes: FastMap<ValueId, Vec<usize>>,
    /// Values whose [`Shape`] references ≥1 varying symbol — re-substituted from
    /// the fresh bindings on every replay step.
    pub(super) variant_values: Vec<ValueId>,
    /// All value ids the memo owns (`invariant_shapes` keys ∪ `variant_values`) —
    /// i.e. exactly the keys `resolve_soft` produces for this regime. Used to
    /// strip the previous step's just-in-time (data-dependent) entries from the
    /// persistent working map before replay, so the run loop recomputes them.
    pub(super) canonical: HashSet<ValueId>,
    /// L-abstracted structural fingerprint of the persistent device-I/O binding
    /// set the memo was built under. Pure-L KV growth leaves this unchanged (so
    /// the step replays); a binding appearing/disappearing, a role flip, or a
    /// dtype change alters it and forces a rebuild. See [`DecodeBindingSig`].
    pub(super) reference_external_sig: Vec<DecodeBindingSig>,
}

/// L-abstracted structural fingerprint of one persistent (device-bound) I/O
/// binding, for the decode-plan memo replay guard.
///
/// Unlike [`ExternalCaptureSig`] — which is pointer/capacity- and concrete-shape-
/// exact for CUDA capture seeding — this abstracts the growing length symbol `L`
/// to its symbolic identity by fingerprinting the binding's *declared* (symbolic)
/// shape (`value_shapes[vid]`, which is graph-static). Two decode steps that
/// differ only by KV length therefore compare **equal** and replay, while a
/// structural change (a binding added/removed, an input/output role flip, or a
/// dtype change) compares unequal and forces a rebuild. Pointer and byte capacity
/// are deliberately **excluded**: Stage 1 memoizes shape resolution only (buffers
/// are re-sized every step outside the memo), so a KV-cache realloc must not
/// invalidate the plan — including `ptr`/`len` here would force a rebuild on every
/// growth-driven reallocation and leave the memo perpetually dead on the real
/// decode path.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct DecodeBindingSig {
    pub(super) vid: ValueId,
    pub(super) is_input: bool,
    pub(super) dtype: DataType,
    pub(super) decl_shape: Option<Shape>,
}

impl DecodePlanMemo {
    /// A step is a plan-match (may replay) iff it binds exactly the same symbol
    /// set as the reference and agrees with it on every non-varying symbol (only
    /// the varying length / past-length symbols may differ) **and** presents the
    /// same L-abstracted persistent-binding signature.
    pub(super) fn matches(
        &self,
        bindings: &HashMap<SymbolId, usize>,
        external_sig: &[DecodeBindingSig],
    ) -> bool {
        if external_sig != self.reference_external_sig {
            return false;
        }
        if bindings.len() != self.reference_bindings.len() {
            return false;
        }
        bindings.iter().all(|(sym, &val)| {
            match self.reference_bindings.get(sym) {
                Some(&ref_val) => val == ref_val || self.decode_varying.contains(sym),
                // A symbol the reference did not bind: the plan shape differs.
                None => false,
            }
        })
    }
}

/// F5 Stage 2 — cached invariant buffer/view plan.
///
/// Stage 1 proved that during steady single-token decode a large partition of
/// values resolve to a byte-identical shape every step (the memo's
/// `invariant_shapes`). Empirically, on real decoders the ~113 pure layout ops
/// (`Reshape`/`Squeeze`/`Unsqueeze`/no-op views) produce a **byte-identical
/// zero-copy [`ValueView`] every step** — yet Stage 1 still re-cleared and
/// re-dispatched every one per token. This plan caches those view aliases and the
/// nodes that produce them so a matching replay step can:
///   1. reinstate the invariant view aliases instead of clearing+rebuilding them,
///   2. exclude the invariant partition from per-step buffer sizing, and
///   3. elide re-dispatch of the pure-view nodes entirely.
///
/// **Membership (why an elided view is never geometrically stale).** A node is a
/// *candidate* iff every output's shape is in the memo's proven-invariant partition
/// (`invariant_shapes`) — so Stage 1 already guarantees the output shape is
/// byte-identical every replay step and the replayed `resolved` map always carries
/// it. A candidate is *promoted* to the active elision set only after its produced
/// view is observed **byte-identical across a second real decode step**
/// ([`Executor::validate_decode_view_plan`]) — the same two-real-step confirmation
/// Stage 1 uses to derive its varying set. Contiguous-view strides are a pure
/// function of the (invariant) output shape, and any per-step `byte_offset` drift
/// (e.g. a position-indexed slice into a fixed-capacity KV buffer) would differ
/// across the two observed steps and so is rejected before it can ever be elided.
///
/// **Soundness — the buffer-identity obligation.** Stage 1 could exclude
/// pointer/capacity from its replay key because it cached *shapes only* and every
/// kernel re-read fresh bytes each step. Stage 2 caches actual **buffers/views**, so
/// a realloc or pointer move of a cached view's source would leave the reinstated
/// alias pointing at a stale/dangling region. Therefore this plan records
/// `source_buffer_sig` = `(source, base_ptr, capacity)` for every buffer a retained
/// view aliases, and a replay step reinstates the plan **iff** every signature still
/// matches ([`Executor::stage2_buffer_sig_matches`]); any mismatch forces a full
/// rebuild. (A retained [`ValueView`] references its source by [`ValueId`], so a
/// consumer already re-reads the *current* base pointer — but the byte offset and
/// capacity assumptions are exactly what the pointer+capacity guard protects.)
///
/// The plan is only ever *built* at the successful end of a memo Rebuilt step,
/// *validated* on the following replay, and *used* on a memo Replayed step whose
/// bindings, external signature (Stage 1) and buffer identity (Stage 2) all match;
/// it is invalidated on every non-replay step so an errored/retired step can never
/// serve a stale alias. Under `decode_memo_verify` every reinstated view is also
/// asserted equal to a freshly built one in-flight (the R1 safety net).
pub(super) struct DecodeViewPlan {
    /// Plan-node indices (into [`Executor::plan`]) whose every output shape is in
    /// the memo's invariant partition — candidates until validated, then the active
    /// elision set (re-dispatch skipped on a matching replay).
    pub(super) elided_nodes: HashSet<usize>,
    /// The zero-copy view aliases to reinstate each replay step (`vid` → its
    /// invariant [`ValueView`]), verbatim from the reference step.
    pub(super) retained_views: Vec<(ValueId, ValueView)>,
    /// Distinct buffer-owning source value ids to re-pin (conservative liveness:
    /// a source with a live view is never reused/freed within the run).
    pub(super) pinned_sources: Vec<ValueId>,
    /// Buffer-identity signature `(source, base_ptr as usize, capacity)` for every
    /// retained view's source buffer. The Stage-2 replay guard.
    pub(super) source_buffer_sig: Vec<(ValueId, usize, usize)>,
    /// `false` for a freshly built candidate; set `true` once every retained view
    /// has been confirmed byte-identical on a second real decode step. Only a
    /// validated plan is ever used to elide dispatch.
    pub(super) validated: bool,
}

/// Outcome of the most recent memo-eligible eager resolve, exposed for the F5
/// guard tests to distinguish a rebuild from a replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecodeMemoAction {
    /// The memo was disabled, or the step was not memo-eligible.
    Disabled,
    /// First observation of a regime: bindings recorded, no memo built yet
    /// (the two-real-step derivation needs a second matching step).
    Primed,
    /// A full resolve whose result (re)built the memo by diffing this step with
    /// the previous eligible step.
    Rebuilt,
    /// The invariant partition was replayed and only the variant tail
    /// re-substituted.
    Replayed,
}

/// True iff two binding maps bind exactly the same symbol set.
pub(super) fn same_symbol_keys(a: &HashMap<SymbolId, usize>, b: &HashMap<SymbolId, usize>) -> bool {
    a.len() == b.len() && a.keys().all(|k| b.contains_key(k))
}

/// M==1 single-token-decode gate (residual #3): admit a memo (re)build only for
/// a steady autoregressive-decode transition, where sequence/KV length symbols
/// only ever *grow*. `prev`→`cur` qualifies iff both bind the same symbol set,
/// at least one symbol increased, and **no** symbol decreased. This excludes the
/// prefill→decode transition (the query-length symbol drops from the prompt
/// length P to 1) and any non-decode reshape, so the memo activates only on
/// single-token decode — not prefill — tightening the blast radius. Soundness
/// does not rely on this gate (the `matches` guard is the correctness invariant);
/// it only decides *when* the memo is worth building.
pub(super) fn is_decode_growth_transition(
    prev: &HashMap<SymbolId, usize>,
    cur: &HashMap<SymbolId, usize>,
) -> bool {
    if !same_symbol_keys(prev, cur) {
        return false;
    }
    let mut any_grew = false;
    for (sym, &c) in cur {
        let p = prev[sym];
        if c > p {
            any_grew = true;
        } else if c < p {
            return false; // a shrinking extent is not steady decode (e.g. prefill→decode)
        }
    }
    any_grew
}

/// True iff `shape` references any symbol in `symbols`.
pub(super) fn shape_references_any(shape: &[Dim], symbols: &HashSet<SymbolId>) -> bool {
    shape
        .iter()
        .any(|d| matches!(d, Dim::Symbolic(s) if symbols.contains(s)))
}

/// Whether the opt-in per-step replay verification (`ONNX_GENAI_DECODE_MEMO_VERIFY`)
/// is set. Always on under `debug_assertions`.
pub(super) fn decode_memo_verify_env_enabled() -> bool {
    matches!(
        std::env::var("ONNX_GENAI_DECODE_MEMO_VERIFY")
            .ok()
            .as_deref(),
        Some("1") | Some("true") | Some("on")
    )
}

/// Whether the single-trip `Scan` inline dual-path is enabled
/// (`ONNX_GENAI_SCAN_INLINE_SINGLE_TRIP`). Default OFF: this is an opt-in
/// correctness-foundation path, so it engages only on an explicit ON value
/// (`1`/`true`/`on`, case-insensitive, whitespace-trimmed). Every other state —
/// unset, empty, `0`, or unrecognized — leaves it OFF, so the executor keeps
/// running the unchanged `exec_scan` loop for every trip count.
pub(super) fn scan_inline_single_trip_env_enabled() -> bool {
    matches!(
        std::env::var("ONNX_GENAI_SCAN_INLINE_SINGLE_TRIP")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1") | Some("true") | Some("on")
    )
}

/// Per-input geometry the run loop resolves once per node: the raw base pointer
/// of the backing (root) buffer plus the real view (shape, element strides —
/// possibly non-contiguous or negative — and byte offset) to read it through.
/// A plain owned value yields contiguous strides at offset 0; a view value
/// yields its recorded strides/offset over its source buffer. `present` is false
/// for an omitted optional input (an absent placeholder).
pub(super) struct InInfo {
    pub(super) backing_source_value: Option<ValueId>,
    pub(super) present: bool,
    pub(super) dtype: DataType,
    pub(super) shape: Vec<usize>,
    pub(super) strides: Vec<i64>,
    pub(super) byte_offset: usize,
    pub(super) base_ptr: usize,
    pub(super) device: nxrt_ir::DeviceId,
    pub(super) backing: TensorBacking,
    /// Length in bytes of the backing (root) allocation, for the bounds gate.
    pub(super) root_len: usize,
    /// True for a lazy weight the EP declined to page into device memory (offload
    /// disabled or no residency); such inputs stay absent and are routed to the
    /// kernel as a lazy `KernelInput::Weight` instead of a bound view.
    pub(super) lazy_unresolved: bool,
    /// True when the ordinary initializer buffer was deliberately omitted
    /// because the provider promised an immutable prepared override.
    pub(super) prepared_unresolved: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum RunBackingSource {
    DeviceBinding(usize),
    HostInput(usize),
    ParentValue(ValueId),
}

#[derive(Clone)]
pub(super) struct ExternalValue {
    pub(super) backing_source: Option<RunBackingSource>,
    pub(super) dtype: DataType,
    pub(super) shape: Vec<usize>,
    pub(super) accepts_subshape: bool,
    pub(super) strides: Option<Vec<i64>>,
    /// Physical shape that remains capture-stable while `shape` exposes a
    /// shorter logical prefix through fixed row strides.
    pub(super) fixed_stride_shape: Option<Vec<usize>>,
    pub(super) ptr: usize,
    pub(super) len: usize,
    pub(super) alignment: usize,
    pub(super) device: nxrt_ir::DeviceId,
}

impl ExternalValue {
    pub(super) fn accepts_output(&self, dtype: DataType, shape: &[usize], bytes: usize) -> bool {
        self.dtype == dtype
            && self.len >= bytes
            && if self.accepts_subshape {
                shape.len() == self.shape.len()
                    && shape
                        .iter()
                        .zip(&self.shape)
                        .all(|(&required, &capacity)| required <= capacity)
            } else {
                self.shape == shape
            }
    }

    pub(super) fn writable_buffer(&self) -> Result<DeviceBuffer> {
        // SAFETY: `prepare_external_bindings` obtains this pointer from a live
        // `DeviceIoBinding` exclusively borrowed for the run. The binding owns
        // the allocation, outlives this alias, and is not otherwise accessed
        // until execution returns.
        unsafe {
            DeviceBuffer::from_borrowed_mut_parts(
                self.ptr as *mut std::ffi::c_void,
                self.device,
                self.len,
                self.alignment,
            )
        }
        .ok_or_else(|| SessionError::Internal("external output binding has a null pointer".into()))
    }

    pub(super) fn readable_buffer(&self) -> Result<DeviceBuffer> {
        if self.ptr == 0 {
            return Err(SessionError::Internal(
                "external input binding has a null pointer".into(),
            ));
        }
        // SAFETY: `prepare_external_bindings` obtains this pointer from a live
        // `DeviceIoBinding` borrowed for the complete run. This read-only alias
        // neither owns nor mutates the binding's allocation.
        Ok(unsafe {
            DeviceBuffer::from_borrowed_parts(
                self.ptr as *mut std::ffi::c_void,
                self.device,
                self.len,
                self.alignment,
            )
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum RunBindingLifetime {
    #[default]
    Persistent,
    Scoped,
}

#[derive(Default)]
pub(super) struct ExternalBindings<'input> {
    pub(super) device_bindings: &'input [DeviceIoBinding],
    pub(super) host_inputs: &'input [(&'input str, crate::HostTensorRef<'input>)],
    pub(super) parent_sources: Option<&'input ExternalBindings<'input>>,
    pub(super) lifetime: RunBindingLifetime,
    pub(super) inputs: FastMap<ValueId, ExternalValue>,
    pub(super) outputs: FastMap<ValueId, ExternalValue>,
    pub(super) compact_tail_full_shapes: HashMap<ValueId, [usize; 4]>,
}

/// One persistent (device-bound) I/O binding's identity for capture: its value,
/// role, dtype, kernel-visible shape, backing device pointer and byte capacity.
/// The full set forms the *decode binding signature* under which a warm eager
/// resolution's just-in-time shapes are trusted for capture-mode seeding: a
/// change to any pointer or shape means the warm geometry may be stale, so the
/// seed is withheld (nodes stay eager) rather than baked into a captured graph.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct ExternalCaptureSig {
    pub(super) vid: ValueId,
    pub(super) is_input: bool,
    pub(super) dtype: DataType,
    pub(super) shape: Vec<usize>,
    pub(super) ptr: usize,
    pub(super) len: usize,
}

impl<'input> ExternalBindings<'input> {
    /// Consume the invocation loan. Reuse map/geometry allocations, but never
    /// retain a source handle or an index into an ended invocation.
    pub(super) fn into_scratch(mut self) -> ExternalBindings<'static> {
        for value in self.inputs.values_mut().chain(self.outputs.values_mut()) {
            value.backing_source = None;
            if self.lifetime == RunBindingLifetime::Scoped {
                value.ptr = 0;
            }
        }
        ExternalBindings {
            lifetime: self.lifetime,
            inputs: self.inputs,
            outputs: self.outputs,
            compact_tail_full_shapes: Default::default(),
            device_bindings: &[],
            host_inputs: &[],
            parent_sources: None,
        }
    }

    pub(super) fn input_backing(
        &self,
        value: ValueId,
    ) -> Option<&dyn nxrt_ep_api::RetainedInputBacking> {
        let value = self
            .inputs
            .get(&value)
            .or_else(|| self.outputs.get(&value))?;
        match value.backing_source? {
            RunBackingSource::DeviceBinding(index) => {
                self.device_bindings.get(index)?.borrowed_input_backing()
            }
            RunBackingSource::HostInput(index) => self.host_inputs.get(index)?.1.retained_backing(),
            RunBackingSource::ParentValue(value) => self.parent_sources?.input_backing(value),
        }
    }

    fn capture_shape(value: &ExternalValue) -> &[usize] {
        value.fixed_stride_shape.as_deref().unwrap_or(&value.shape)
    }

    pub(super) fn seed_capture_shapes(&self, resolved: &mut FastMap<ValueId, Vec<usize>>) {
        for (&vid, value) in &self.inputs {
            resolved.entry(vid).or_insert_with(|| value.shape.clone());
        }
        for (&vid, value) in &self.outputs {
            if !value.accepts_subshape {
                resolved.entry(vid).or_insert_with(|| value.shape.clone());
            }
        }
    }

    /// Order-independent signature of every persistent binding (pointer, byte
    /// capacity and kernel-visible shape). Two runs whose signatures compare
    /// equal present pointer- and capacity-stable buffers, which is the exact
    /// precondition for trusting a prior eager run's just-in-time shapes.
    pub(super) fn capture_signature(&self) -> Vec<ExternalCaptureSig> {
        let mut sig: Vec<ExternalCaptureSig> = self
            .inputs
            .iter()
            .map(|(&vid, v)| (vid, true, v))
            .chain(self.outputs.iter().map(|(&vid, v)| (vid, false, v)))
            .map(|(vid, is_input, v)| ExternalCaptureSig {
                vid,
                is_input,
                dtype: v.dtype,
                shape: Self::capture_shape(v).to_vec(),
                ptr: v.ptr,
                len: v.len,
            })
            .collect();
        sig.sort_by_key(|a| (a.vid.0, a.is_input));
        sig
    }

    pub(super) fn refill_capture_signature(&self, sig: &mut Vec<ExternalCaptureSig>) {
        sig.retain(|entry| {
            if entry.is_input {
                self.inputs.contains_key(&entry.vid)
            } else {
                self.outputs.contains_key(&entry.vid)
            }
        });
        for (vid, is_input, value) in self
            .inputs
            .iter()
            .map(|(&vid, value)| (vid, true, value))
            .chain(self.outputs.iter().map(|(&vid, value)| (vid, false, value)))
        {
            if let Some(entry) = sig
                .iter_mut()
                .find(|entry| entry.vid == vid && entry.is_input == is_input)
            {
                entry.dtype = value.dtype;
                entry.shape.clear();
                entry.shape.extend_from_slice(Self::capture_shape(value));
                entry.ptr = value.ptr;
                entry.len = value.len;
            } else {
                sig.push(ExternalCaptureSig {
                    vid,
                    is_input,
                    dtype: value.dtype,
                    shape: Self::capture_shape(value).to_vec(),
                    ptr: value.ptr,
                    len: value.len,
                });
            }
        }
        sig.sort_by_key(|entry| (entry.vid.0, entry.is_input));
    }
}

/// Concrete child plan cached for one external-input dtype/shape signature.
pub(super) struct CompiledChildPlan {
    pub(super) exec: Executor,
    pub(super) signature: Vec<ChildInputSignature>,
}

pub(super) struct ChildBuildRequest {
    pub(super) graph: Graph,
    pub(super) weights: Arc<WeightStore>,
    pub(super) ep: Arc<dyn ExecutionProvider>,
    pub(super) fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    pub(super) node_state_scope: Arc<NodeStateScope>,
    pub(super) execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    pub(super) runtime_policy: crate::SessionRuntimePolicy,
    pub(super) load_limits: nxrt_loader::OnnxLoadLimits,
}

#[derive(Clone, Copy)]
pub(super) struct ChildCompiler {
    pub(super) build: fn(ChildBuildRequest) -> Result<Executor>,
}

/// Control-flow bodies commonly alternate among a handful of stable shapes.
/// Four entries cover those cases without retaining an unbounded set of plans.
pub(super) const CHILD_EXECUTOR_CACHE_CAPACITY: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ChildInputSignature {
    pub(super) dtype: DataType,
    pub(super) shape: Vec<usize>,
}

/// A reusable executor for one nested graph body.
///
/// The body signature and lexical-capture set are resolved once at construction.
/// Concrete [`Executor`]s are compiled lazily and retained in a small,
/// deterministic LRU keyed by external-input dtype/shapes, so alternating
/// Loop/Scan/If signatures reuse prior plans instead of recompiling each switch.
pub(crate) struct ChildExecutor {
    pub(super) load_limits: nxrt_loader::OnnxLoadLimits,
    pub(super) runtime_policy: crate::SessionRuntimePolicy,
    pub(super) compiler: ChildCompiler,
    pub(super) execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    pub(super) name: String,
    pub(super) template: Graph,
    pub(super) inherited_opsets: HashMap<String, u64>,
    pub(super) weights: Arc<WeightStore>,
    pub(super) ep: Arc<dyn ExecutionProvider>,
    pub(super) fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    pub(super) formal_names: Vec<String>,
    pub(super) capture_names: Vec<String>,
    pub(super) input_names: Vec<String>,
    pub(super) node_state_scope: Arc<NodeStateScope>,
    pub(super) compiled: Vec<CompiledChildPlan>,
    pub(super) builds: u64,
    pub(super) runs: u64,
    /// Shared trace context, propagated to every compiled child plan's executor.
    pub(super) trace: TraceContext,
    /// Dead-value release setting, propagated to every compiled child plan's
    /// executor so a Scan/Loop body inherits the parent session's choice.
    pub(super) release_dead_values: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChildExecutorStats {
    pub builds: u64,
    pub runs: u64,
}

/// Invocation-invariant binding metadata for one selected subgraph. Loop/Scan
/// prepare this once outside the iteration loop, including one-time capture
/// materialization, then only rebind the changing formal tensors each step.
pub(super) struct PreparedSubgraph<'scope> {
    pub(super) key: (NodeId, nxrt_ir::GraphAttribute),
    /// Direct captures plus transitive captures needed only by nested bodies.
    pub(super) captures: HashMap<String, Tensor>,
    pub(super) scoped_captures: HashMap<String, ExternalValue>,
    pub(super) source_scope: &'scope ExternalBindings<'scope>,
}

pub(super) struct ChildCaptureScope<'scope> {
    pub(super) owned: &'scope HashMap<String, Tensor>,
    pub(super) scoped: &'scope HashMap<String, ExternalValue>,
    pub(super) source: &'scope ExternalBindings<'scope>,
}

#[cfg(test)]
mod workspace_dependency_patch_tests {
    use super::*;

    #[test]
    fn forward_edges_update_only_the_selected_site_and_preserve_shared_consumers() {
        let [a, b, c, d] = [SymbolId(0), SymbolId(1), SymbolId(2), SymbolId(3)];
        let mut recorder = WorkspaceDependencyRecorder::default();
        let first = recorder.begin_site(WorkspaceSiteRegistration::Root {
            plan_index: 0,
            node: NodeId(0),
        });
        recorder.record(first, a, Some(1));
        recorder.record(first, b, None);
        let second = recorder.begin_site(WorkspaceSiteRegistration::Root {
            plan_index: 3,
            node: NodeId(1),
        });
        recorder.record(second, b, None);
        recorder.record(second, c, Some(9));
        let mut index = recorder.finish();
        for iteration in 0..32 {
            let mut replacement = WorkspaceDependencyRecorder::default();
            let local = replacement.begin_site(WorkspaceSiteRegistration::Root {
                plan_index: 0,
                node: NodeId(0),
            });
            let reads = if iteration % 2 == 0 {
                [(c, Some(9)), (d, Some(4))]
            } else {
                [(a, Some(1)), (b, None)]
            };
            for (symbol, binding) in reads {
                replacement.record(local, symbol, binding);
            }
            let update =
                WorkspaceSiteUpdate {
                    original: first,
                    candidate: local,
                    preparation: WorkspaceSitePreparation::Deferred(vec![
                        PendingWorkspaceSite::node(&[], NodeId(0), "requires a live value".into()),
                    ]),
                    key: None,
                };
            index.apply_patch(&[update], replacement.finish());
            assert_eq!(
                index.sites[first.index()].symbols.as_slice(),
                &reads.map(|(symbol, _)| symbol)
            );
            assert_eq!(index.sites[second.index()].symbols.as_slice(), &[b, c]);
            assert_eq!(index.root_plan_index(second), Some(3));
            assert_eq!(
                index.symbols.len(),
                3,
                "removed reads must not accumulate stale watches"
            );
            for (symbol, dependency) in &index.symbols {
                assert!(dependency.sites.windows(2).all(|pair| pair[0] < pair[1]));
                for site in &dependency.sites {
                    assert!(index.sites[site.index()].symbols.contains(symbol));
                }
            }
            for (position, site) in index.sites.iter().enumerate() {
                for symbol in &site.symbols {
                    assert!(
                        index.symbols[symbol]
                            .sites
                            .contains(&WorkspaceSiteId(position))
                    );
                }
            }
            if iteration % 2 == 0 {
                assert!(
                    index.matches(&HashMap::from([(a, 100), (c, 9), (d, 4)])),
                    "a removed read no longer invalidates metadata"
                );
                let mut dirty = Vec::new();
                index.changed_sites(&HashMap::from([(b, 5), (c, 9), (d, 4)]), &mut dirty);
                assert_eq!(
                    dirty,
                    [second],
                    "the shared missing binding still watches the untouched consumer"
                );
                index.changed_sites(&HashMap::from([(c, 10), (d, 4)]), &mut dirty);
                assert_eq!(dirty, [first, second]);
            }
        }
    }
    #[test]
    fn shared_symbols_merge_multiple_dirty_sites_in_one_batch() {
        let [a, b, control] = [SymbolId(0), SymbolId(1), SymbolId(2)];
        let mut recorder = WorkspaceDependencyRecorder::default();
        let mut sites = Vec::new();
        for index in 0..128 {
            let site = recorder.begin_site(WorkspaceSiteRegistration::Root {
                plan_index: index,
                node: NodeId(index as u32),
            });
            sites.push(site);
            recorder.record(site, a, Some(1));
            if index % 2 == 0 {
                recorder.record(site, control, None);
            } else {
                recorder.record(site, b, Some(2));
            }
        }
        let mut index = recorder.finish();
        let mut dirty = Vec::new();
        index.changed_sites(&HashMap::from([(a, 1), (b, 2), (control, 3)]), &mut dirty);
        assert_eq!(dirty, sites.iter().copied().step_by(2).collect::<Vec<_>>());
        let mut replacement = WorkspaceDependencyRecorder::default();
        let mut updates = Vec::new();
        for original in &dirty {
            let local = replacement.begin_site(WorkspaceSiteRegistration::Root {
                plan_index: original.index(),
                node: NodeId(original.index() as u32),
            });
            replacement.record(local, control, Some(3));
            replacement.record(local, b, Some(2));
            updates.push(WorkspaceSiteUpdate {
                original: *original,
                candidate: local,
                preparation: WorkspaceSitePreparation::Deferred(vec![PendingWorkspaceSite::node(
                    &[],
                    NodeId(original.index() as u32),
                    "requires live values".into(),
                )]),
                key: None,
            });
        }
        index.apply_patch(&updates, replacement.finish());
        assert!(index.matches(&HashMap::from([(a, 1), (b, 2), (control, 3)])));
        assert_eq!(
            index.symbols[&a].sites.as_slice(),
            &sites.iter().copied().skip(1).step_by(2).collect::<Vec<_>>()
        );
        assert_eq!(index.symbols[&b].sites.as_slice(), sites.as_slice());
        assert_eq!(index.symbols[&control].sites.as_slice(), dirty.as_slice());
        for original in &sites {
            let expected = if original.index() % 2 == 0 {
                vec![control, b]
            } else {
                vec![a, b]
            };
            assert_eq!(
                index.sites[original.index()].symbols.as_slice(),
                expected.as_slice()
            );
        }
        index.changed_sites(&HashMap::from([(a, 9), (b, 2), (control, 3)]), &mut dirty);
        assert_eq!(
            dirty,
            sites.iter().copied().skip(1).step_by(2).collect::<Vec<_>>()
        );
    }
    fn ready(
        minimum: u64,
        preferred: u64,
        alignment: usize,
        lifetime: WorkspaceLifetime,
        evidence: WorkspaceBoundEvidence,
    ) -> WorkspaceSitePreparation {
        WorkspaceSitePreparation::Ready {
            requirement: WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::new(minimum, preferred).unwrap(),
                alignment,
                lifetime,
            },
            evidence,
        }
    }
    fn deferred(reason: &str) -> WorkspaceSitePreparation {
        WorkspaceSitePreparation::Deferred(vec![PendingWorkspaceSite::node(
            &[],
            NodeId(0),
            reason.into(),
        )])
    }
    fn check_summary_case(
        old: Vec<WorkspaceSitePreparation>,
        new: Vec<WorkspaceSitePreparation>,
        changed: &[usize],
        expected_fast: bool,
    ) {
        assert_eq!(old.len(), new.len());
        let mut recorder = WorkspaceDependencyRecorder::default();
        for (index, (old, new)) in old.iter().zip(&new).enumerate() {
            let temporary = |result: &WorkspaceSitePreparation| {
                matches!(
                    result,
                    WorkspaceSitePreparation::Ready {
                        evidence: WorkspaceBoundEvidence::Temporary,
                        ..
                    }
                )
            };
            let node = NodeId(index as u32);
            if temporary(old) || temporary(new) {
                recorder.begin_site(WorkspaceSiteRegistration::Nested {
                    scope: &[(NodeId(0), nxrt_ir::GraphAttribute::from("nested"))],
                    node,
                });
            } else {
                recorder.begin_site(WorkspaceSiteRegistration::Root {
                    plan_index: index,
                    node,
                });
            }
        }
        let dependencies = recorder.finish();
        // This is an algebra oracle, not a published certificate or admission.
        let base = WorkspaceCollectionSummary::from_views(
            &dependencies.sites,
            old.iter().map(|result| (result, true)),
        )
        .unwrap();
        let oracle = WorkspaceCollectionSummary::from_views(
            &dependencies.sites,
            new.iter().map(|result| (result, true)),
        )
        .unwrap();
        let fast = base
            .try_changes(changed.iter().map(|index| {
                let site = dependencies.site(WorkspaceSiteId(*index));
                Ok((
                    old[*index].contribution(site, true)?,
                    new[*index].contribution(site, true)?,
                ))
            }))
            .unwrap();
        assert_eq!(fast.is_some(), expected_fast);
        if let Some(fast) = fast {
            assert_eq!(fast.persistent, oracle.persistent);
            assert_eq!(fast.step, oracle.step);
            for lifetime in [
                WorkspaceLifetime::SessionPersistent,
                WorkspaceLifetime::StepScoped,
            ] {
                for node in (0..old.len())
                    .map(|index| Some(NodeId(index as u32)))
                    .chain([None])
                {
                    let normalize = |floor| match floor {
                        nxrt_ep_api::WorkspaceTightFloor::Known(bound) => (true, bound),
                        nxrt_ep_api::WorkspaceTightFloor::Retained(bound) => (false, bound),
                        nxrt_ep_api::WorkspaceTightFloor::Unresolved => {
                            panic!("summary floors retain their known lower bound")
                        }
                    };
                    assert_eq!(
                        normalize(fast.retirement.floor(node, lifetime)),
                        normalize(oracle.retirement.floor(node, lifetime))
                    );
                }
            }
            assert_eq!(
                fast.pending_sites.as_ref().or(base.pending_sites.as_ref()),
                oracle.pending_sites.as_ref()
            );
        }
    }

    #[test]
    fn incremental_summary_matches_full_fold_across_independent_peak_facets() {
        use WorkspaceBoundEvidence::{Bounded, Exact, Temporary};
        use WorkspaceLifetime::{SessionPersistent as P, StepScoped as S};
        check_summary_case(vec![], vec![], &[], true);
        check_summary_case(
            vec![ready(16, 32, 8, S, Exact)],
            vec![ready(24, 64, 16, S, Exact)],
            &[0],
            true,
        );
        check_summary_case(
            vec![ready(64, 128, 64, S, Exact), ready(16, 32, 8, S, Exact)],
            vec![ready(64, 128, 64, S, Exact), ready(8, 16, 4, S, Exact)],
            &[1],
            true,
        );
        check_summary_case(
            vec![ready(64, 128, 64, S, Exact), ready(16, 32, 8, S, Exact)],
            vec![ready(32, 64, 32, S, Exact), ready(16, 32, 8, S, Exact)],
            &[0],
            false,
        );
        check_summary_case(
            vec![ready(64, 128, 64, S, Exact), ready(64, 128, 64, S, Exact)],
            vec![ready(32, 64, 32, S, Exact), ready(64, 128, 64, S, Exact)],
            &[0],
            false,
        );
        check_summary_case(
            vec![ready(64, 128, 16, S, Exact), ready(32, 256, 64, S, Exact)],
            vec![ready(64, 256, 16, S, Exact), ready(16, 32, 64, S, Exact)],
            &[0, 1],
            true,
        );
        check_summary_case(
            vec![ready(64, 128, 8, S, Exact), ready(16, 32, 8, P, Exact)],
            vec![ready(128, 256, 8, P, Exact), ready(16, 32, 8, P, Exact)],
            &[0],
            false,
        );
        check_summary_case(
            vec![
                ready(64, 64, 8, S, Temporary),
                ready(128, 128, 8, S, Bounded),
            ],
            vec![
                ready(256, 256, 8, S, Bounded),
                ready(128, 128, 8, S, Bounded),
            ],
            &[0],
            false,
        );
        check_summary_case(
            vec![ready(64, 64, 8, S, Bounded), ready(32, 32, 8, S, Exact)],
            vec![ready(64, 64, 8, S, Exact), ready(128, 128, 8, S, Bounded)],
            &[0, 1],
            false,
        );
        check_summary_case(
            vec![deferred("old reason"), ready(16, 32, 8, S, Exact)],
            vec![deferred("new reason"), ready(16, 32, 8, S, Exact)],
            &[0],
            true,
        );
        check_summary_case(
            vec![ready(0, 0, 64, S, Exact), ready(8, 8, 8, S, Exact)],
            vec![ready(0, 0, 32, S, Exact), ready(8, 8, 8, S, Exact)],
            &[0],
            false,
        );
        check_summary_case(
            vec![ready(0, 0, 1, P, Exact)],
            vec![ready(0, 0, 1, S, Exact)],
            &[0],
            true,
        );
        check_summary_case(
            vec![ready(8, 128, 8, S, Exact), ready(16, 32, 8, S, Exact)],
            vec![ready(8, 64, 8, S, Exact), ready(16, 32, 8, S, Exact)],
            &[0],
            false,
        );
    }
}

#[cfg(test)]
mod initial_artifact_boundary_tests {
    use super::*;
    #[test]
    fn initial_host_storage_boundary_never_accepts_pending_failed_or_later_epochs() {
        assert!(ProviderArtifactReadiness::default().is_initial_unfinalized());
        assert!(!ProviderArtifactReadiness::at_epoch_for_test(1).is_initial_unfinalized());
        for outcome in [
            ProviderArtifactOutcome::Pending(ExecutorArtifactPending::ProviderReadiness {
                reason: "actual provider readiness is pending".into(),
            }),
            ProviderArtifactOutcome::Failed("actual provider finalization failed".into()),
            ProviderArtifactOutcome::Complete {
                route_residency: ExecutorRouteResidency::Disabled,
                requirement: None,
            },
        ] {
            let state = ProviderArtifactReadiness {
                epoch: ExecutorArtifactReadinessEpoch::INITIAL,
                outcome,
            };
            assert!(!state.is_initial_unfinalized());
        }
    }
}
