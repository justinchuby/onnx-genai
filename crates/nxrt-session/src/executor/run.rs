use super::*;
use smallvec::SmallVec;

struct Stage2RunState {
    plan: Option<DecodeViewPlan>,
    candidate: Option<DecodeViewPlan>,
    excluded: Option<HashSet<ValueId>>,
}

/// Whether to run the activation-memory planner during this run.
///
/// One path for tests and production. It used to be `#[cfg(test)] true`, which
/// meant the production wiring - the part that decides whether a run pays for
/// planning at all - was the one line no unit test could reach, and a test that
/// re-coupled it to phase profiling still passed.
fn activation_memory_planning_enabled() -> bool {
    phase_profile::activation_plan_enabled()
}

/// Own the executor borrow for the entire run so no caller-backed buffer can
/// survive a return or unwind. Successful runs report cleanup errors explicitly;
/// Drop is the final unwind/early-return safety net and never installs storage.
struct RunInputScope<'a> {
    executor: &'a mut Executor,
    returned: bool,
    lifetime: RunBindingLifetime,
}

impl Drop for RunInputScope<'_> {
    fn drop(&mut self) {
        if !self.returned {
            self.executor.workspace_completion = WorkspaceCompletion::Pending;
        }
        // Drain all loans even when provider deallocation reports an error.
        // During unwind the original panic remains the primary failure.
        let _ = self.executor.unbind_borrowed_inputs();
        self.executor.string_values.clear();
        if self.lifetime == RunBindingLifetime::Scoped {
            self.executor.clear_scoped_run_addresses();
        }
    }
}

impl Executor {
    pub(super) fn begin_device_validation_submission(
        &mut self,
    ) -> Result<DeviceValidationSubmission> {
        self.resolve_awaiting_validation()?;
        self.workspace_completion = WorkspaceCompletion::Pending;
        let registration = self
            .validation_registration
            .as_ref()
            .expect("executor validation registration exists until Drop");
        let submission = DeviceValidationSubmission::begin(&self.ep, registration)?;
        submission.activate()?;
        self.pending_device_validation = Some(submission.token());
        Ok(submission)
    }

    pub(super) fn begin_device_validation_submission_for_bindings(
        &mut self,
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceValidationSubmission> {
        for binding in bindings.iter() {
            binding.require_usable()?;
        }
        self.resolve_awaiting_validation()?;
        self.workspace_completion = WorkspaceCompletion::Pending;
        let registration = self
            .validation_registration
            .as_ref()
            .expect("executor validation registration exists until Drop");
        let submission = DeviceValidationSubmission::begin(&self.ep, registration)?;
        for binding in bindings {
            submission.add_recipient(binding)?;
        }
        submission.activate()?;
        self.pending_device_validation = Some(submission.token());
        Ok(submission)
    }

    /// Execute the graph with `inputs` bound by name, plus an `outer_scope` of
    /// enclosing named values a nested control-flow subgraph body may capture.
    /// The top-level session `run` passes an empty scope; a control-flow body's
    /// child executor is invoked with its enclosing graph's live values so a
    /// deeply-nested body can still reach an outer capture (ONNX lexical scope).
    pub(super) fn run_scoped(
        &mut self,
        inputs: &[(&str, &Tensor)],
        outer_scope: &HashMap<String, Tensor>,
        external: &ExternalBindings<'_>,
    ) -> Result<ScopedOutputs> {
        match self.run_scoped_mode(inputs, outer_scope, external, RunMode::Eager, None, None)? {
            ScopedRunResult::Executed(outputs) => Ok(outputs),
            ScopedRunResult::NotCapturable(_) => unreachable!("eager runs are always executed"),
        }
    }

    pub(super) fn run_scoped_mode<I: RunInput>(
        &mut self,
        inputs: &[(&str, I)],
        outer_scope: &HashMap<String, Tensor>,
        external: &ExternalBindings<'_>,
        mode: RunMode,
        validation_submission: Option<DeviceValidationSubmission>,
        artifact_requirement: Option<CapturedProviderArtifactRequirement>,
    ) -> Result<ScopedRunResult> {
        let mut scope = RunInputScope {
            executor: self,
            returned: false,
            lifetime: external.lifetime,
        };
        let result = scope.executor.run_scoped_mode_inner(
            inputs,
            outer_scope,
            external,
            mode,
            validation_submission,
            artifact_requirement,
        );
        scope.returned = true;
        result
    }

    fn run_scoped_mode_inner<I: RunInput>(
        &mut self,
        inputs: &[(&str, I)],
        outer_scope: &HashMap<String, Tensor>,
        external: &ExternalBindings<'_>,
        mode: RunMode,
        validation_submission: Option<DeviceValidationSubmission>,
        artifact_requirement: Option<CapturedProviderArtifactRequirement>,
    ) -> Result<ScopedRunResult> {
        self.ensure_arena_execution_access()?;
        if external.lifetime == RunBindingLifetime::Scoped {
            if mode != RunMode::Eager
                || self.pin_workspace_lane
                || matches!(
                    self.workspace_replacement(),
                    WorkspaceReplacement::CapturePinned
                )
            {
                return Err(SessionError::UnsupportedModel { reason: "run-scoped host input addresses cannot enter capture/replay or a pinned workspace lane; use persistent device bindings for captured execution".into() });
            }
            self.decode_view_plan = None;
            self.cap_mut().capture_warm_signature = None;
        }
        self.resolve_awaiting_validation()?;
        self.workspace_completion = WorkspaceCompletion::Pending;
        // Distinguish the outermost (top-level graph) run from nested
        // control-flow subgraph runs so the phase profiler can attribute
        // overhead to the right layer.
        thread_local! {
            static RUN_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        }
        let depth = RUN_DEPTH.with(|d| {
            let cur = d.get();
            d.set(cur + 1);
            cur
        });
        struct DepthGuard;
        impl Drop for DepthGuard {
            fn drop(&mut self) {
                RUN_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
            }
        }
        let _depth_guard = DepthGuard;
        let nested = depth > 0;
        self.reset_run_state()?;

        // Keep the setup span around shape resolution, Stage-2 restoration,
        // buffer sizing, and host input binding exactly as before.
        let _phase_setup = phase_span!(if nested {
            "run_scoped.setup_total.child"
        } else {
            "run_scoped.setup_total.top"
        });
        let bindings = self.bind_symbols(inputs, external)?;
        self.validate_required_inputs(inputs, external)?;
        // Reject missing/invalid inputs before issuing a default validation
        // receipt: no kernel work exists to validate on this early failure.
        // Binding callers retain their already-issued submission unchanged.
        let mut validation_submission = if nested {
            None
        } else {
            match validation_submission {
                Some(submission) => Some(submission),
                None => Some(self.begin_device_validation_submission()?),
            }
        };
        // Resolve shapes, restore the memoized view plan, then size and populate
        // buffers before any eager, capture, or replay execution begins.
        let decode_memo_eligible = self.decode_memo_eligible(mode, nested)
            && external.lifetime != RunBindingLifetime::Scoped;
        let mut resolved =
            self.prepare_resolved_shapes(&bindings, external, mode, nested, decode_memo_eligible);
        // Unknown rank is runtime metadata, never an empty scalar declaration.
        if self.has_unknown_rank {
            for (name, tensor) in inputs {
                let value = self.input_index[*name];
                if self.value_shapes[&value].is_none() {
                    resolved.insert(value, tensor.shape().to_vec());
                }
            }
            for (&value, binding) in &external.inputs {
                if self.value_shapes[&value].is_none() {
                    resolved.insert(value, binding.shape.clone());
                }
            }
        }
        for vid in self.omitted_initializer_inputs(external) {
            if self.value_shapes[&vid].is_none() {
                resolved.insert(vid, self.graph.initializers()[&vid].dims().to_vec());
            }
        }
        // Static build and every symbolic/dynamic readiness epoch converge on
        // this fail-closed transition: compile every currently-resolved leaf,
        // publish its executor-scoped producers, then require an honest
        // provider terminal outcome. Pending or failed finalization returns
        // before buffers are bound and before eager, capture, or replay work.
        self.ensure_provider_artifacts_ready(&resolved)?;
        // Compilation/finalization can retire a previously witnessed instance.
        // Refresh only after those mutations, before dispatch can consume a floor.
        if mode == RunMode::Eager
            && self.has_workspace_metadata
            && self.overridable_inputs.is_empty()
            && !self.pin_workspace_lane
            && matches!(self.workspace_replacement(), WorkspaceReplacement::Allowed)
            && self.ep.synchronous_host_workspace().is_some()
        {
            if self.refresh_workspace_metadata_for_run(&bindings, external)? {
                // Collection can compile a bounded specialization and register
                // another producer. Finalize it before acquiring artifact use;
                // recompiling actual shapes here would alternate the bindings.
                self.provider_artifact_readiness.finalize_if_needed(
                    self.ep.as_ref(),
                    self.artifact_config,
                    &self.graph,
                    &self.finalized_expert_banks,
                )?;
            }
        } else if self.workspace_collection_memo.is_some() {
            // Preserve existing proof classification for captured/pinned lanes.
            self.update_workspace_refresh_frontier(
                &bindings,
                external,
                self.ep.workspace_preparation_context().read(),
            );
        }
        let route_residency = self
            .provider_artifact_readiness
            .route_residency(self.ep.name(), self.instance_id)?;
        let artifact_use = self.provider_artifact_readiness.acquire_use(
            self.ep.as_ref(),
            self.artifact_config,
            artifact_requirement.as_ref(),
        )?;
        let streaming_transient = self
            .should_stream_transient_buffers(&resolved, external, mode, nested)
            || (self.release_dead_values_enabled
                && !nested
                && mode == RunMode::Eager
                && self.ep.device_id().is_host_accessible());
        let decode_memo_eligible = decode_memo_eligible && !streaming_transient;
        let stage2 = self.restore_stage2_plan(&mut resolved, decode_memo_eligible);
        let measure_activation_plan = !nested
            && mode == RunMode::Eager
            && stage2.plan.is_none()
            && activation_memory_planning_enabled();
        if streaming_transient {
            // Streaming transient runs reclaim and recycle internal executor
            // buffers during execution. Retire any installed device graphs
            // across all slots first so a subsequent replay can never launch
            // against freed or repurposed addresses.
            self.reset_all_device_graphs()?;
            self.streaming_view_refcounts.clear();
            self.streaming_dead_view_roots.clear();
        }
        self.streaming_transient_run = streaming_transient;
        let replay_captured_views = if mode == RunMode::Replay {
            self.cap()
                .capture_schedule
                .as_ref()
                .map(CaptureSchedule::captured_view_values)
                .filter(|views| !views.is_empty())
        } else {
            None
        };
        let buffer_excluded = stage2.excluded.as_ref().or(replay_captured_views.as_ref());
        let prep_result = (|| -> Result<()> {
            self.prepare_run_storage(external, &resolved, buffer_excluded)?;
            self.restore_omitted_initializer_inputs(external)?;
            let stage2_pinned_sources = stage2
                .plan
                .as_ref()
                .map_or(&[][..], |plan| plan.pinned_sources.as_slice());
            self.bind_run_inputs(inputs, stage2_pinned_sources)
        })();
        if let Err(err) = prep_result {
            if streaming_transient {
                self.finish_streaming_transient_run(external);
            }
            return Err(err);
        }
        drop(_phase_setup);

        // From here on a borrowed input handle may be installed in `buffers`;
        // every exit path must go through `unbind_borrowed_inputs` before the
        // caller's tensors can be dropped.
        let outcome = self.execute_and_collect(
            mode,
            nested,
            outer_scope,
            external,
            &mut resolved,
            decode_memo_eligible,
            stage2,
            measure_activation_plan,
        );
        let validation = if nested {
            drop(artifact_use);
            Ok(())
        } else {
            let defer_until_binding_read = !self.graph.outputs().is_empty()
                && mode != RunMode::Capture
                && outcome.is_ok()
                && self
                    .graph
                    .outputs()
                    .iter()
                    .all(|output| external.outputs.contains_key(output))
                && !route_residency.is_required();
            if artifact_use.is_some() {
                let sync = self.ep.sync();
                drop(artifact_use);
                match sync {
                    Ok(()) => self.finish_device_validation_boundary_after_sync(route_residency),
                    Err(error) => Err(error.into()),
                }
            } else {
                drop(artifact_use);
                self.finish_device_validation(defer_until_binding_read, route_residency)
            }
        };
        if let Some(submission) = validation_submission.as_mut() {
            submission.disarm();
        }
        let unbound = self.unbind_borrowed_inputs();
        if streaming_transient {
            self.finish_streaming_transient_run(external);
        }
        self.string_values.clear();
        if !decode_memo_eligible {
            self.scratch_resolved_shapes = resolved;
        }
        if outcome.is_err() || validation.is_err() || unbound.is_err() {
            self.workspace_completion = WorkspaceCompletion::Pending;
        }
        match (outcome, validation, unbound) {
            (_, Err(e), _) => Err(e),
            (Err(e), _, _) => Err(e),
            (Ok(_), Ok(()), Err(e)) => Err(e),
            (Ok(result), Ok(()), Ok(())) => Ok(result),
        }
    }

    fn finish_device_validation(
        &mut self,
        defer_until_binding_read: bool,
        route_residency: ExecutorRouteResidency,
    ) -> Result<()> {
        if defer_until_binding_read && self.ep.defers_device_validation() {
            self.workspace_completion = WorkspaceCompletion::AwaitingValidation;
            return Ok(());
        }
        self.finish_device_validation_boundary_with(route_residency)
    }

    pub(crate) fn finish_device_validation_boundary(&mut self) -> Result<()> {
        if self.supports_synchronous_host_storage()
            && self.provider_artifact_readiness.is_initial_unfinalized()
            && self.pending_device_validation.is_none()
        {
            // No execution acquired an artifact epoch or validation receipt.
            // Complete initializer/Host work without inventing a Pending error
            // that could hide an earlier missing-input failure. Actual runs
            // still finalize their actual-shape artifact epoch before dispatch.
            self.ep.sync()?;
            self.workspace_completion = WorkspaceCompletion::Completed;
            return self.release_workspaces();
        }
        let route_residency = self
            .provider_artifact_readiness
            .route_residency(self.ep.name(), self.instance_id)?;
        self.finish_device_validation_boundary_with(route_residency)?;
        self.release_workspaces()
    }

    fn finish_device_validation_boundary_with(
        &mut self,
        route_residency: ExecutorRouteResidency,
    ) -> Result<()> {
        // This is the one request-level host boundary for deferred eager work
        // and for captured replay. The CUDA EP's explicit sync is unconditional,
        // so the latch read observes every kernel from this request.
        self.workspace_completion = WorkspaceCompletion::Pending;
        self.ep.sync()?;
        self.finish_device_validation_boundary_after_sync(route_residency)
    }

    pub(super) fn finish_device_validation_boundary_after_sync(
        &mut self,
        route_residency: ExecutorRouteResidency,
    ) -> Result<()> {
        self.workspace_completion = WorkspaceCompletion::Pending;
        let flags = match self.pending_device_validation.take() {
            Some(token) => match self.ep.consume_device_validation_error(
                self.validation_registration
                    .as_ref()
                    .expect("executor validation registration exists until Drop"),
                token,
            ) {
                Ok(flags) => flags,
                Err(error) => {
                    self.pending_device_validation = Some(token);
                    return Err(error.into());
                }
            },
            None if route_residency.is_required() => {
                return Err(EpError::KernelFailed(format!(
                    "{}: route-residency boundary for executor {} is missing its \
                     owner-scoped device-validation receipt",
                    self.ep.name(),
                    self.instance_id.get()
                ))
                .into());
            }
            None => 0,
        };
        match flags {
            0 => {
                // The single coarse safe boundary: the request's kernels and any
                // captured replay have completed (the sync above), the stream is
                // no longer capturing, and the device validation latch is clean.
                // Consume any completed route-telemetry window here and nowhere
                // else (issue #1810 Slice 7C). Non-residency EPs use the no-op
                // default and the CUDA EP is gated off by default, so this is
                // byte-identical unless a provider opts in.
                if let Some(owner) = route_residency.owner() {
                    self.ep
                        .consume_route_residency_at_boundary_for_executor(owner)?;
                }
                self.workspace_completion = WorkspaceCompletion::Completed;
                Ok(())
            }
            flags => {
                let detail = self
                    .ep
                    .describe_device_validation_flags(flags)
                    .map(|detail| format!(": {detail}"))
                    .unwrap_or_default();
                Err(EpError::KernelFailed(format!(
                    "{}: device validation failed (flags=0x{flags:x}){detail}",
                    self.ep.name()
                ))
                .into())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_and_collect(
        &mut self,
        mode: RunMode,
        nested: bool,
        outer_scope: &HashMap<String, Tensor>,
        external: &ExternalBindings<'_>,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        decode_memo_eligible: bool,
        stage2: Stage2RunState,
        measure_activation_plan: bool,
    ) -> Result<ScopedRunResult> {
        if let Some(result) = self.execute_run_plan(
            mode,
            nested,
            outer_scope,
            external,
            resolved,
            decode_memo_eligible,
            stage2,
        )? {
            self.finish_activation_memory_plan_measurement(measure_activation_plan, resolved);
            return Ok(result);
        }

        self.finish_activation_memory_plan_measurement(measure_activation_plan, resolved);
        self.collect_run_outputs(external, resolved, nested, decode_memo_eligible)
    }

    pub(crate) fn activation_memory_plan_stats(&self) -> Option<ActivationMemoryPlanStats> {
        self.activation_memory_plan
    }

    fn finish_activation_memory_plan_measurement(
        &mut self,
        measure: bool,
        resolved: &FastMap<ValueId, Vec<usize>>,
    ) {
        if measure {
            self.update_activation_memory_plan_stats(resolved);
        }
    }

    pub(super) fn update_activation_memory_plan_stats(
        &mut self,
        resolved: &FastMap<ValueId, Vec<usize>>,
    ) {
        let mut span = trace_span("session.activation_memory_plan", "session");
        let _phase = phase_span!("run_scoped.activation_memory_plan");
        let view_map =
            ViewMap::from_pairs(self.views.iter().map(|(&view, meta)| (view, meta.source)));
        let options = PlanOptions::new();
        let oracle = |vid: ValueId| {
            let dims = resolved
                .get(&vid)
                .or_else(|| self.buffer_shapes.get(&vid))?;
            let numel = dims
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))?;
            let dtype = *self.value_dtypes.get(&vid)?;
            (dtype != DataType::String)
                .then(|| dtype.checked_storage_bytes(numel))
                .flatten()
        };
        let stats = match plan_activations(&self.graph, &view_map, oracle, &options) {
            Ok(PlanStatus::Complete(plan)) => ActivationMemoryPlanStats {
                complete: true,
                peak_bytes: plan.peak_bytes,
                naive_bytes: plan.naive_bytes,
                savings_ratio: plan.savings_ratio,
                num_slots: plan.num_slots,
                assignments: plan.assignments.len(),
                view_edges: view_map.len(),
                unknown_sizes: 0,
            },
            Ok(PlanStatus::Deferred { unknown_sizes }) => ActivationMemoryPlanStats {
                complete: false,
                peak_bytes: 0,
                naive_bytes: 0,
                savings_ratio: 0.0,
                num_slots: 0,
                assignments: 0,
                view_edges: view_map.len(),
                unknown_sizes: unknown_sizes.len(),
            },
            Err(_) => {
                self.activation_memory_plan = None;
                return;
            }
        };
        if stats.complete {
            phase_profile::record("activation_plan.peak_bytes", stats.peak_bytes as u128);
            phase_profile::record("activation_plan.naive_bytes", stats.naive_bytes as u128);
        }
        if let Some(span) = span.as_mut() {
            span.set_args(
                Args::new()
                    .with("complete", stats.complete)
                    .with("peak_bytes", stats.peak_bytes as u64)
                    .with("naive_bytes", stats.naive_bytes as u64)
                    .with("savings_ratio", stats.savings_ratio)
                    .with("num_slots", stats.num_slots as u64)
                    .with("assignments", stats.assignments as u64)
                    .with("view_edges", stats.view_edges as u64)
                    .with("unknown_sizes", stats.unknown_sizes as u64),
            );
        }
        self.activation_memory_plan = Some(stats);
    }

    fn reset_run_state(&mut self) -> Result<()> {
        self.workspace_refresh.invalidate();
        self.restore_completed_workspaces();
        // Restore any parked handles before reusing storage, including after
        // unwinding out of execution. Input upload failures publish no loans.
        self.unbind_borrowed_inputs()?;
        // Zero-copy view metadata is run-scoped: a value that aliased another's
        // buffer last run must not leak into this one (buffers may be resized).
        self.views.clear();
        self.pinned.clear();
        // Sequence values and their zero-copy element-backed tensors are equally
        // run-scoped (element Arcs from a prior run must not leak in).
        self.sequences.clear();
        self.optionals.clear();
        self.seq_elem_values.clear();
        self.string_values.clear();
        self.restore_shared_buffers()?;
        Ok(())
    }

    pub(super) fn input_is_supplied(
        &self,
        value: ValueId,
        external: &ExternalBindings<'_>,
    ) -> bool {
        self.supplied_host_inputs.contains(value) || external.inputs.contains_key(&value)
    }

    pub(super) fn validate_required_inputs<I>(
        &mut self,
        inputs: &[(&str, I)],
        external: &ExternalBindings<'_>,
    ) -> Result<()> {
        self.supplied_host_inputs
            .validate(inputs, |value| external.inputs.contains_key(&value))?;

        // Every required input must be supplied.
        for &vid in &self.required_inputs {
            if !self.input_is_supplied(vid, external) {
                self.supplied_host_inputs.clear();
                let name = self
                    .graph
                    .value(vid)
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("value#{}", vid.0));
                return Err(SessionError::InputNotFound { name });
            }
        }
        Ok(())
    }

    fn decode_memo_eligible(&self, mode: RunMode, nested: bool) -> bool {
        if self.has_unknown_rank || !self.overridable_inputs.is_empty() {
            return false;
        }

        self.decode_memo_enabled
            && mode == RunMode::Eager
            && !nested
            && self.ep.device_type() != DeviceType::Cuda
    }

    fn prepare_resolved_shapes(
        &mut self,
        bindings: &HashMap<SymbolId, usize>,
        external: &ExternalBindings<'_>,
        mode: RunMode,
        nested: bool,
        decode_memo_eligible: bool,
    ) -> FastMap<ValueId, Vec<usize>> {
        // F5 Stage 1 replays the invariant shape partition only for top-level
        // eager CPU decode. Capture and replay retain their shape-seeding path.
        let _s = phase_span!("run_scoped.resolve_soft");
        if decode_memo_eligible {
            self.resolve_soft_decode_memo(bindings, external)
        } else {
            // Observability: if the master switch is on but this step is
            // structurally ineligible (CUDA, nested, non-eager), count it so
            // an over-restrictive gate silently excluding the real decode path
            // is never shipped again (the F5 regression Ripley caught).
            if self.decode_memo_enabled && !nested {
                self.decode_memo_ineligible_count += 1;
            }
            let scratch = std::mem::take(&mut self.scratch_resolved_shapes);
            let mut resolved = self.resolve_soft_reuse(bindings, scratch);
            if mode != RunMode::Eager {
                // Persistent bindings seed the kernel-visible geometry selected by
                // their input/output contracts. Seed only unresolved values:
                // statically/symbolically resolved shapes remain authoritative.
                external.seed_capture_shapes(&mut resolved);
                // Seed physical capacity shapes for unresolved present-KV
                // external outputs of capacity-form attention nodes whose KV
                // symbols were pinned constant for capture.
                self.seed_capacity_kv_output_shapes(&mut resolved, external);
                // Control-flow outputs (e.g. LongRoPE cos/sin caches) are symbolic to
                // shape inference but stable within a generation: seed their concrete
                // prior-run shape so downstream capturable consumers fold into
                // captured segments instead of forming per-consumer eager seams.
                self.seed_control_flow_capture_shapes(&mut resolved);
                // Steady-state decode ops (Cast/Mul/QMoE/ScatterElements …) whose
                // output shape is data-dependent stay unresolved in `resolve_soft`
                // and would each form an eager seam even though their kernels are
                // already capture-safe. Seed their exact just-in-time shapes from
                // the eager warmup — but only for the identical persistent-binding
                // signature the warmup ran under, so a changed pointer/capacity
                // withholds the seed instead of baking a stale shape.
                self.seed_warm_decode_capture_shapes(&mut resolved, external);
            }
            resolved
        }
    }

    fn restore_stage2_plan(
        &mut self,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        decode_memo_eligible: bool,
    ) -> Stage2RunState {
        // --- F5 Stage 2: reinstate the cached invariant view/buffer plan --------
        // On a memo Replayed step whose per-source buffer identity still matches,
        // reinstate the zero-copy view aliases (lever 1) instead of clearing and
        // rebuilding them, mark the pure-view nodes for dispatch elision (lever 3),
        // and exclude the invariant partition from buffer sizing (lever 2). Taken
        // out of `self` for the duration so an errored step drops it (a stale alias
        // can never be reinstated into a later replay); restored on success.
        let mut stage2_plan: Option<DecodeViewPlan> = None;
        let mut candidate: Option<DecodeViewPlan> = None;
        let mut excluded: Option<HashSet<ValueId>> = None;
        if decode_memo_eligible
            && !self.decode_view_plan_disabled
            && self.decode_memo_last_action == DecodeMemoAction::Replayed
            && let Some(plan) = self.decode_view_plan.take()
        {
            if !plan.validated {
                // Candidate plan built on the preceding Rebuilt step: run this step
                // in full (no reinstate/elide) so every invariant view is freshly
                // built, then confirm two-real-step byte-identity below before it is
                // ever used to elide. This is the second-real-step confirmation.
                candidate = Some(plan);
            } else if self.stage2_buffer_sig_matches(&plan) {
                self.decode_view_plan_sig_mismatch_streak = 0;
                // Lever 1: reinstate the invariant zero-copy view aliases and
                // re-pin their source buffers (conservative liveness). Also
                // restore each elided output's resolved shape to the view's own
                // shape — the value the elided view node would have written into
                // `resolved` (which can differ from the pre-loop `resolve_soft`
                // shape Stage 1 restored, e.g. a Reshape with an inferred dim), so
                // downstream consumers read the identical geometry as a full step.
                for (vid, view) in &plan.retained_views {
                    self.views.insert(*vid, view.clone());
                    resolved.insert(*vid, view.shape.clone());
                }
                for &src in &plan.pinned_sources {
                    self.pinned.insert(src);
                }
                self.decode_views_reused_count += plan.retained_views.len() as u64;
                self.decode_dispatch_elided_count += plan.elided_nodes.len() as u64;
                // Lever 2: exclude the memo's proven-invariant partition from
                // per-step buffer sizing — those buffers were sized under the
                // rebuild and are byte-identical (guarded by the buffer-identity
                // signature above); the compute path still self-heals any output
                // whose length unexpectedly differs.
                if let Some(memo) = self.decode_memo.as_ref() {
                    excluded = Some(memo.invariant_shapes.keys().copied().collect());
                }
                stage2_plan = Some(plan);
            } else {
                // A source buffer moved/resized under a plan that classified it
                // invariant: retire the plan (dropped here) and run the full step.
                // After repeated mismatches the assumption is untrustworthy on this
                // model, so latch Stage 2 off for the session (defense-in-depth).
                self.decode_view_plan_sig_mismatch_streak += 1;
                if self.decode_view_plan_sig_mismatch_streak >= STAGE2_SIG_MISMATCH_LIMIT {
                    self.decode_view_plan_disabled = true;
                }
            }
        }
        Stage2RunState {
            plan: stage2_plan,
            candidate,
            excluded,
        }
    }

    /// Decide whether this eager host run has a large enough transient
    /// intermediate footprint (`> 256 MiB`, e.g. multi-token CPU prefill) to
    /// stream intermediates lazily and reclaim them as they die instead of
    /// pre-allocating every layer up front. Steady single-token decode (~55 MiB)
    /// stays well below the threshold and retains its resident buffer set.
    fn should_stream_transient_buffers(
        &self,
        resolved: &FastMap<ValueId, Vec<usize>>,
        external: &ExternalBindings<'_>,
        mode: RunMode,
        nested: bool,
    ) -> bool {
        let threshold_bytes: usize = if self.ep.device_id().is_host_accessible() {
            256 * 1024 * 1024
        } else {
            128 * 1024 * 1024
        };
        if nested || mode != RunMode::Eager || self.buffer_candidate_ids.is_empty() {
            return false;
        }
        let mut total_bytes = 0usize;
        for &vid in &self.buffer_candidate_ids {
            if external.inputs.contains_key(&vid)
                || external.outputs.contains_key(&vid)
                || self.graph_output_set.contains(&vid)
            {
                continue;
            }
            if !self
                .graph
                .try_value(vid)
                .is_some_and(|value| value.producer().is_some())
            {
                continue;
            }
            let dtype = self.value_dtypes[&vid];
            if dtype == DataType::String {
                continue;
            }
            let Some(dims) = resolved.get(&vid) else {
                continue;
            };
            let elems = dims
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .unwrap_or(usize::MAX);
            let elem_bytes = dtype.byte_size();
            let bytes = elems.saturating_mul(elem_bytes);
            total_bytes = total_bytes.saturating_add(bytes);
            if total_bytes > threshold_bytes {
                return true;
            }
        }
        false
    }

    /// Tear down per-run transient streaming state and free any remaining
    /// owned internal intermediate buffers (e.g. unused outputs of multi-output
    /// ops) so oversized prefill buffers do not remain resident during decode.
    fn finish_streaming_transient_run(&mut self, external: &ExternalBindings<'_>) {
        self.streaming_transient_run = false;
        self.streaming_view_refcounts.clear();
        self.streaming_dead_view_roots.clear();
        for buffer in self.streaming_free_pool.drain(..) {
            let _ = self.ep.deallocate(buffer);
        }
        let to_free: Vec<ValueId> = self
            .buffers
            .iter()
            .filter_map(|(&vid, buf)| {
                if buf.is_borrowed()
                    || external.inputs.contains_key(&vid)
                    || external.outputs.contains_key(&vid)
                    || self.graph_output_set.contains(&vid)
                    || self.shared_buffers.contains_key(&vid)
                    || self.seq_elem_values.contains_key(&vid)
                {
                    return None;
                }
                let producer = self.graph.try_value(vid)?.producer()?;
                if self.if_last_predicate.contains_key(&producer) {
                    return None;
                }
                Some(vid)
            })
            .collect();
        for vid in to_free {
            if let Some(buffer) = self.buffers.remove(&vid) {
                self.buffer_shapes.remove(&vid);
                self.buffer_logical_lens.remove(&vid);
                self.pinned.remove(&vid);
                let _ = self.ep.deallocate(buffer);
            }
        }
    }

    /// Materialize backing only: no input payload upload, borrowed input handle,
    /// runtime-value read or kernel execution occurs in this phase.
    pub(super) fn prepare_run_storage(
        &mut self,
        external: &ExternalBindings<'_>,
        resolved: &FastMap<ValueId, Vec<usize>>,
        stage2_excluded: Option<&HashSet<ValueId>>,
    ) -> Result<()> {
        for &vid in external.inputs.keys() {
            if let Some(old) = self.buffers.remove(&vid) {
                self.ep.deallocate(old)?;
            }
            self.shared_buffers.remove(&vid);
            self.buffer_shapes.remove(&vid);
            self.buffer_logical_lens.remove(&vid);
        }
        for &vid in external.outputs.keys() {
            if external.inputs.contains_key(&vid) {
                continue;
            }
            // A producer-less value bound only as an external *output* (a bare
            // initializer, or a value `ConstantFolding` collapsed to one
            // because it has no *node* consumer — only being a graph output
            // kept it alive) is never visited by node dispatch, so nothing
            // ever refills this buffer once dropped here. Keep it resident —
            // it is immutable for the session's lifetime (see
            // `materialize_initializers`) — so `collect_run_outputs` can still
            // seed the external binding from it after this per-run wipe,
            // instead of leaving the caller's device buffer at its
            // uninitialized allocation state forever.
            //
            // `value.producer.is_none()` is also true for a producer-less
            // graph *input* passed straight through to an output (the other
            // case `Graph::validate`'s rule 5 recognizes). That sub-case has
            // no resident buffer from `materialize_initializers` (which only
            // populates from `graph.initializers`), so it is unaffected by
            // this guard either way — `collect_run_outputs`'s seed-copy below
            // simply no-ops for it, same as before this fix, rather than
            // regressing anything.
            if self
                .graph
                .try_value(vid)
                .is_some_and(|value| value.producer().is_none())
            {
                continue;
            }
            if let Some(old) = self.buffers.remove(&vid) {
                self.ep.deallocate(old)?;
            }
            self.shared_buffers.remove(&vid);
            self.buffer_shapes.remove(&vid);
            self.buffer_logical_lens.remove(&vid);
        }
        {
            let _s = phase_span!("run_scoped.size_buffers");
            match stage2_excluded {
                // Stage 2 (lever 2): size only the values outside the memo's
                // invariant partition (variant/JIT/external) — the invariant
                // buffers are reused untouched from the rebuild step.
                Some(invariant) => {
                    self.size_buffers_filtered(resolved, |vid| {
                        external.inputs.contains_key(&vid)
                            || external.outputs.contains_key(&vid)
                            || invariant.contains(&vid)
                    })?;
                }
                None => {
                    if self.streaming_transient_run || self.release_dead_values_enabled {
                        self.size_boundary_buffers(resolved, external)?;
                    } else {
                        self.size_buffers_filtered(resolved, |vid| {
                            external.inputs.contains_key(&vid)
                                || external.outputs.contains_key(&vid)
                        })?;
                    }
                }
            }
        }

        // An initializer-backed input can also be a graph output. Output-only
        // bindings must not hide its mutable host/default input staging.
        for &value in external.outputs.keys() {
            if self.overridable_inputs.contains(&value)
                && !external.inputs.contains_key(&value)
                && self.value_dtypes[&value] != DataType::String
                && let Some(shape) = resolved.get(&value)
            {
                self.ensure_buffer(value, self.value_dtypes[&value], shape)?;
            }
        }
        Ok(())
    }

    /// Complete every fallible input upload/clone before publishing any handle
    /// borrowing the caller's tensor. A later upload error or panic must not
    /// leave an earlier borrowed input installed past the caller's lifetime.
    fn bind_run_inputs<I: RunInput>(
        &mut self,
        inputs: &[(&str, I)],
        stage2_pinned_sources: &[ValueId],
    ) -> Result<()> {
        // --- Bind input bytes into their (now correctly sized) buffers ------
        // Every graph input reaches its kernel one of two ways. When the EP's
        // device is host-accessible and the value is provably read-only for the
        // run, the buffer is replaced by a *borrowed* handle aliasing the
        // caller's tensor — no copy at all, which is what ORT's CPU EP does when
        // an `OrtValue` is constructed over user memory. Otherwise the bytes are
        // copied host->EP, once per run; for a large activation that copy is the
        // single biggest item in `setup_total`, so it keeps its own phase and
        // byte counter rather than being folded into the setup bucket.
        let _s = phase_span!("run_scoped.bind_inputs");
        // A memoized (Stage-2) view plan retains views whose source is a buffer
        // pointer and asserts that pointer is stable across runs. Keep only the
        // specific inputs referenced by `stage2_pinned_sources` on the copy
        // path; unreferenced inputs (such as large recurrent/KV states) can
        // still be borrowed zero-copy.
        let borrow_align = TensorLayout::contiguous().alignment;
        let mut input_bytes = 0usize;
        let mut borrowed_bytes = 0usize;
        let mut borrowed_inputs: SmallVec<[(ValueId, &[u8]); 8]> = SmallVec::new();
        for (name, tensor) in inputs {
            let vid = self.input_index[*name];
            if let Some(strings) = tensor.strings() {
                self.string_values.insert(vid, strings.try_clone()?);
                continue;
            }
            let bytes = tensor.raw_bytes()?;
            let buf = self
                .buffers
                .get_mut(&vid)
                .expect("input value has a buffer");
            if !stage2_pinned_sources.contains(&vid)
                && !bytes.is_empty()
                && bytes.len() == buf.len()
                // Take the device from the *buffer*, not from `self.ep`: in a
                // heterogeneous session the value's allocation can belong to
                // another provider, and a handle must name the device whose
                // `deallocate` will be asked to release it.
                && buf.device().is_host_accessible()
                && buf.device() == self.ep.device_id()
                && (bytes.as_ptr() as usize).is_multiple_of(borrow_align)
                // A graph output's buffer can be *moved* out to the caller
                // (`try_move_host_output`), which would hand back — and later
                // free — memory this executor does not own.
                && !self.graph_output_set.contains(&vid)
                // Activation-memory planning can alias another value's storage
                // onto this one, and that other value is written.
                && !self.shared_buffers.contains_key(&vid)
            {
                borrowed_bytes += bytes.len();
                borrowed_inputs.push((vid, bytes));
                continue;
            }
            input_bytes += bytes.len();
            self.ep.copy_from_host(bytes, buf).map_err(|cause| {
                SessionError::Internal(format!(
                    "upload host input '{name}' {:?} {:?} ({} bytes) to {:?} failed: {cause}; verify the input storage and provider upload capacity before retrying",
                    tensor.dtype(), tensor.shape(), bytes.len(), buf.device()
                ))
            })?;
        }
        // All fallible operations completed. Installing these read-only loans
        // neither uploads bytes nor invokes provider callbacks.
        for (vid, bytes) in borrowed_inputs {
            let buf = self
                .buffers
                .get_mut(&vid)
                .expect("sized input backing remains installed");
            // SAFETY: the input's backing outlives this run; classification above
            // proved alignment, range and read-only use. RunInputScope restores
            // owned backing on return or unwind before `inputs` can be released.
            let borrowed = unsafe {
                DeviceBuffer::from_borrowed_parts(
                    bytes.as_ptr() as *mut std::ffi::c_void,
                    buf.device(),
                    bytes.len(),
                    borrow_align,
                )
            };
            let owned = std::mem::replace(buf, borrowed);
            self.parked_input_buffers.push((vid, owned));
        }
        phase_profile::record("bind_inputs.host_bytes", input_bytes as u128);
        phase_profile::record("bind_inputs.borrowed_bytes", borrowed_bytes as u128);
        Ok(())
    }

    /// Return every parked owned input buffer to [`Self::buffers`], dropping the
    /// borrowed handle that stood in for it. Must run before `run_scoped_mode`
    /// returns — on the error path too — so that no `DeviceBuffer` aliasing a
    /// caller tensor survives the call that borrowed it.
    ///
    /// Borrowed handles are non-owning, so they are simply dropped rather than
    /// deallocated; `DeviceBuffer` has no `Drop`, and `deallocate` is a no-op
    /// free for borrowed handles anyway.
    pub(super) fn unbind_borrowed_inputs(&mut self) -> Result<()> {
        let mut first_error = None;
        while let Some((vid, owned)) = self.parked_input_buffers.pop() {
            match self.buffers.insert(vid, owned) {
                // The expected case: the borrowed alias is dropped (it owns
                // nothing, and `DeviceBuffer` has no `Drop`).
                Some(installed) if installed.is_borrowed() => {}
                // Something replaced the alias during the run (a sequence op
                // re-roots a value's storage, for example). That replacement is
                // now the live buffer for this value; keep it and free the
                // allocation we parked instead, so neither handle leaks.
                Some(installed) => {
                    let parked = self
                        .buffers
                        .insert(vid, installed)
                        .expect("value was just inserted");
                    if let Err(error) = self.ep.deallocate(parked) {
                        first_error.get_or_insert_with(|| SessionError::Internal(format!(
                            "restore input {:?} (value#{}) after runtime storage replacement: provider '{}' failed to release its parked allocation: {error}; inspect the provider allocator before reusing this executor",
                            self.graph.value(vid).name.as_deref().unwrap_or("<unnamed>"), vid.0, self.ep.name()
                        )));
                    }
                }
                None => {}
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_run_plan(
        &mut self,
        mode: RunMode,
        nested: bool,
        outer_scope: &HashMap<String, Tensor>,
        external: &ExternalBindings<'_>,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        decode_memo_eligible: bool,
        mut stage2: Stage2RunState,
    ) -> Result<Option<ScopedRunResult>> {
        // --- Execute nodes ---------------------------------------------------
        // Iterate by index so a control-flow node can take `&mut self` (it must
        // build/reuse child executors) while an ordinary kernel node uses the
        // disjoint-field borrow split inside `exec_kernel_node`.
        match mode {
            RunMode::Eager => {
                let _s = phase_span!(if nested {
                    "run_scoped.plan_eager.child"
                } else {
                    "run_scoped.plan_eager.top"
                });
                // F5 Stage 2: elide the plan's pure-view nodes only in production.
                // Under `decode_memo_verify` (the R1 safety net) run every node so
                // the invariant views are freshly rebuilt, then assert each equals
                // the reinstated alias (bytes/shape/ptr) — proving reuse is exact.
                let verify_stage2 = self.decode_memo_verify && stage2.plan.is_some();
                let verify_snapshot: Option<Vec<(ValueId, ValueView)>> = if verify_stage2 {
                    stage2.plan.as_ref().map(|p| p.retained_views.clone())
                } else {
                    None
                };
                let elided = if verify_stage2 {
                    None
                } else {
                    stage2.plan.as_ref().map(|p| &p.elided_nodes)
                };
                self.run_plan_eager(resolved, outer_scope, external, elided)?;
                if let (Some(snapshot), Some(plan)) = (&verify_snapshot, &stage2.plan) {
                    for (vid, cached) in snapshot {
                        let fresh = self.views.get(vid).unwrap_or_else(|| {
                            panic!(
                                "F5 Stage 2 verify: elided view value#{} was not rebuilt by a \
                                 full dispatch",
                                vid.0
                            )
                        });
                        assert!(
                            fresh.source == cached.source
                                && fresh.shape == cached.shape
                                && fresh.strides == cached.strides
                                && fresh.byte_offset == cached.byte_offset,
                            "F5 Stage 2 verify: cached view for value#{} ({cached:?}) diverged \
                             from a freshly built one ({fresh:?}) — invariant view reuse is unsound",
                            vid.0
                        );
                    }
                    assert!(
                        self.stage2_buffer_sig_matches(plan),
                        "F5 Stage 2 verify: a cached view source buffer moved during the step"
                    );
                }
                // F5 Stage 2 plan lifecycle: rebuild the cached view plan at the
                // successful end of a memo Rebuilt step (the plan was invalidated
                // at the top of the rebuild path, so a mid-step error leaves it
                // `None`); restore the in-flight plan after a successful replay.
                if decode_memo_eligible {
                    match self.decode_memo_last_action {
                        DecodeMemoAction::Rebuilt => {
                            self.decode_view_plan = self.build_decode_view_plan();
                        }
                        DecodeMemoAction::Replayed => {
                            if let Some(cand) = stage2.candidate.take() {
                                // This replay ran full dispatch as the candidate's
                                // second-real-step confirmation: keep only the nodes
                                // whose view is byte-identical to the built one, and
                                // promote to validated (or drop if none survive).
                                self.decode_view_plan = self.validate_decode_view_plan(cand);
                            } else if let Some(plan) = stage2.plan.take() {
                                self.decode_view_plan = Some(plan);
                            }
                        }
                        _ => {}
                    }
                }
                // Snapshot the exact just-in-time shapes this warm run resolved,
                // together with the persistent-binding signature they were
                // derived under. Capture-mode seeding replays these shapes only
                // when a later step presents this exact signature (pointer- and
                // capacity-stable), so a changed binding forces recapture, never
                // a stale-shape replay. Skipped on the memo-eligible CPU decode
                // path: that path never captures (CPU EP), so cloning the whole
                // ~600-entry resolved map every token would be pure waste and
                // would defeat the memo's allocation amortization.
                if !decode_memo_eligible && external.lifetime != RunBindingLifetime::Scoped {
                    let cap = self.cap_mut();
                    cap.capture_warm_shapes
                        .retain(|vid, _| resolved.contains_key(vid));
                    for (&vid, shape) in resolved.iter() {
                        let stored = cap.capture_warm_shapes.entry(vid).or_default();
                        stored.clear();
                        stored.extend_from_slice(shape);
                    }
                    let signature = cap.capture_warm_signature.get_or_insert_with(Vec::new);
                    external.refill_capture_signature(signature);
                }
            }
            RunMode::Capture => {
                // A fresh capture may have resized/reallocated the `If` output
                // buffers, so force every `If` to actually execute its branch
                // this run (repopulating those buffers) rather than trusting the
                // steady-decode memo. Cleared before segmentation so the branch
                // runs as a normal eager seam during the capture pass.
                self.if_last_predicate.clear();
                // Partition the claimed subgraph into maximal capturable segments
                // separated by non-capturable seam nodes. Only a graph-level hard
                // decline (e.g. no persistent output binding, or nothing
                // capturable at all) falls back to a fully eager run.
                //
                // Warm-decode shape seeding can admit a node whose kernel wrongly
                // advertises capture support but aborts device-graph recording
                // (e.g. a stream synchronize, which CUDA rejects mid-capture).
                // A single such kernel aborts the whole segmented capture. Rather
                // than regress to a fully eager step, quarantine the offending
                // op-type to a forced eager seam and re-plan/re-record: the
                // genuinely-capturable ops still fold while the mislabeled kernel
                // stays eager. Re-recording a fixed-capacity decode step is
                // idempotent (same position/token → same values into the same
                // slots), so retrying is safe. Bounded by the node count.
                let max_capture_attempts = self.plan.len() + 1;
                let schedule = 'capture: loop {
                    let mut schedule = match self.plan_capture_segments(resolved, external) {
                        Ok(schedule) => schedule,
                        Err(report) => return Ok(Some(ScopedRunResult::NotCapturable(report))),
                    };
                    self.last_capture_failed_node = None;
                    match self.run_plan_segmented(
                        &mut schedule,
                        RunMode::Capture,
                        resolved,
                        outer_scope,
                        external,
                    ) {
                        Ok(_) => break 'capture schedule,
                        Err(error) => {
                            let _ = self.reset_device_graph();
                            // Quarantine the op-type that aborted recording and
                            // retry, unless we already quarantined it (no
                            // progress), hit the attempt bound, or cannot
                            // attribute the failure to a node.
                            let quarantined =
                                self.last_capture_failed_node.take().and_then(|node_id| {
                                    let node = self.graph.node(node_id);
                                    let key = (canonical_domain(node), node.op_type.clone());
                                    self.cap_mut()
                                        .capture_quarantine_ops
                                        .insert(key)
                                        .then_some(())
                                });
                            if quarantined.is_some()
                                && self.cap().capture_quarantine_ops.len() < max_capture_attempts
                            {
                                // Re-plan with the offending op-type forced eager.
                                self.if_last_predicate.clear();
                                self.views.clear();
                                self.pinned.clear();
                                continue 'capture;
                            }
                            let cap = self.cap_mut();
                            cap.capture_schedule = None;
                            cap.capture_segmentation.clear();
                            cap.capture_cf_shapes.clear();
                            cap.capture_warm_seeded.clear();
                            return Ok(Some(ScopedRunResult::NotCapturable(
                                CaptureDeclineReport::one(CaptureDecline::graph(format!(
                                    "segmented CUDA graph capture failed: {error}"
                                ))),
                            )));
                        }
                    }
                };
                // A warm-seeded shape that the capture pass re-resolved to a
                // different value means the seed was stale for this step (a
                // genuinely per-step-varying interior extent). The recorded
                // graph would replay that shape unconditionally, so retire it
                // and decline: the caller re-warms and either re-captures (if
                // the shape restabilizes) or keeps this op eager. This upholds
                // "recapture when any shape changes; never replay a stale graph."
                if let Some((vid, seeded)) = self
                    .cap()
                    .capture_warm_seeded
                    .iter()
                    .find(|(vid, seeded)| resolved.get(vid) != Some(*seeded))
                    .map(|(vid, seeded)| (*vid, seeded.clone()))
                {
                    let current = resolved.get(&vid).cloned();
                    let _ = self.reset_device_graph();
                    let cap = self.cap_mut();
                    cap.capture_schedule = None;
                    cap.capture_segmentation.clear();
                    cap.capture_cf_shapes.clear();
                    cap.capture_warm_seeded.clear();
                    return Ok(Some(ScopedRunResult::NotCapturable(
                        CaptureDeclineReport::one(CaptureDecline::graph(format!(
                            "warm decode shape seed for value#{} ({seeded:?}) diverged from the \
                             captured shape ({current:?}); recapturing",
                            vid.0
                        ))),
                    )));
                }
                // Snapshot the concrete control-flow output shapes this capture
                // assumed so a later replay can detect a branch flip that changes
                // them and retire the now-stale installed graph.
                let cf_shapes = self
                    .control_flow_output_values
                    .iter()
                    .filter_map(|vid| resolved.get(vid).map(|shape| (*vid, shape.clone())))
                    .collect();
                let boundaries = schedule.boundaries.clone();
                let logging = capture_segmentation_logging_enabled();
                if logging {
                    log_capture_segmentation(&schedule);
                }
                let cap = self.cap_mut();
                cap.capture_cf_shapes = cf_shapes;
                cap.capture_segmentation = boundaries;
                cap.capture_schedule = Some(schedule);
            }
            RunMode::Replay => {
                // Move the schedule out so the segmented runner can take `&mut
                // self`; restore it afterwards for the next step's replay.
                let Some(mut schedule) = self.cap_mut().capture_schedule.take() else {
                    return Ok(Some(ScopedRunResult::NotCapturable(
                        CaptureDeclineReport::one(CaptureDecline::graph(
                            "segmented device graph replay requested without a capture schedule",
                        )),
                    )));
                };
                match self.run_plan_segmented(
                    &mut schedule,
                    RunMode::Replay,
                    resolved,
                    outer_scope,
                    external,
                ) {
                    Ok(true) => {
                        self.cap_mut().capture_schedule = Some(schedule);
                    }
                    Ok(false) => {
                        // A control-flow branch flip changed a seeded output shape:
                        // the remaining plan already ran eagerly this step (correct
                        // token), but the installed segments are stale. Retire the
                        // device graph so the caller re-warms and re-captures for the
                        // new branch. `capture_schedule` stays `None`.
                        self.reset_device_graph()?;
                    }
                    Err(error) => {
                        // Retire the installed graph on replay failure so the
                        // missing schedule can never leave a stale token active.
                        let _ = self.reset_device_graph();
                        return Err(error);
                    }
                }
            }
        }
        Ok(None)
    }

    fn collect_run_outputs(
        &mut self,
        external: &ExternalBindings<'_>,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        nested: bool,
        decode_memo_eligible: bool,
    ) -> Result<ScopedRunResult> {
        // --- Collect graph outputs into owned tensors -----------------------
        // A view output (a layout op whose result aliases an input buffer) is
        // materialized to contiguous owned bytes here — external consumers and
        // the Python/DLPack boundary expect contiguous tensors.
        let _phase_collect = phase_span!(if nested {
            "run_scoped.collect_outputs.child"
        } else {
            "run_scoped.collect_outputs.top"
        });
        let mut results = ScopedOutputs::new();
        let mut host_output_bytes = 0usize;
        for output_index in 0..self.graph.outputs().len() {
            let vid = self.graph.outputs()[output_index];
            if self.value_dtypes.get(&vid) == Some(&DataType::String) {
                let tensor = self.string_values.remove(&vid).map(Ok).unwrap_or_else(|| {
                    self.string_initializers
                        .get(&vid)
                        .ok_or_else(|| self.missing_host_string(vid))?
                        .try_clone()
                        .map_err(SessionError::from)
                })?;
                results.push(Some(SessionOutput::Tensor(
                    self.mark_private_tensor(tensor),
                )));
                continue;
            }
            if let Some(ext) = external.outputs.get(&vid) {
                // A graph output with no producing node (e.g. a bare
                // initializer, or a value `ConstantFolding` collapsed to one
                // because it has no *node* consumer — only being a graph
                // output kept it alive) is never visited by node dispatch, so
                // nothing ever writes through its externally-bound device
                // pointer. Left alone, a CUDA IO-binding/capture caller reads
                // back that binding's uninitialized allocation. Seed it here,
                // every run, from the resident internal buffer — kept alive
                // for exactly this purpose by `bind_run_inputs` — which is
                // a cheap, byte-identical copy of already-correct data, not a
                // recomputation.
                if self
                    .graph
                    .try_value(vid)
                    .is_some_and(|value| value.producer().is_none())
                {
                    let external_input = external
                        .inputs
                        .get(&vid)
                        .map(ExternalValue::readable_buffer)
                        .transpose()?;
                    if let Some(src) = external_input.as_ref().or_else(|| self.buffers.get(&vid)) {
                        let shape =
                            resolved
                                .get(&vid)
                                .ok_or_else(|| SessionError::UnresolvedShape {
                                    value: format!("output value#{}", vid.0),
                                    op: "<bound output seed>".into(),
                                })?;
                        let size = nxrt_ir::checked_expected_bytes(self.value_dtypes[&vid], shape)
                            .ok_or_else(|| {
                                SessionError::shape_overflow(
                                    format!("output value#{}", vid.0),
                                    shape.clone(),
                                )
                            })?;
                        let mut dst = ext.writable_buffer()?;
                        if size > src.len() || size > dst.len() {
                            return Err(SessionError::Internal(format!(
                                "output value#{} needs {size} bytes, source has {} and destination {}; provide complete input and output backing",
                                vid.0,
                                src.len(),
                                dst.len()
                            )));
                        }
                        if external
                            .inputs
                            .get(&vid)
                            .and_then(|value| value.strides.as_deref())
                            .is_some_and(|strides| !nxrt_ir::is_contiguous(shape, strides))
                        {
                            let tensor = self
                                .mark_private_tensor(self.value_tensor(vid, resolved, external)?);
                            self.ep.copy_from_host(tensor.as_bytes(), &mut dst)?;
                        } else {
                            self.ep.copy(src, &mut dst, size)?;
                        }
                    }
                }
                results.push(None);
                continue;
            }
            if self.sequence_values.contains(&vid) {
                let sequence = self.sequences.get(&vid).cloned().ok_or_else(|| {
                    SessionError::Internal(format!(
                        "sequence graph output value#{} has no live runtime value",
                        vid.0
                    ))
                })?;
                results.push(Some(SessionOutput::Sequence(sequence)));
                continue;
            }

            let dtype = self.value_dtypes[&vid];
            let shape = resolved[&vid].clone();
            // Top-level outputs: hand the produced host buffer to the caller
            // zero-copy when safe (the KV-cache round-trip the decode hot path
            // otherwise pays every step). Child (subgraph) outputs are copied
            // back into the parent scope, so keep them on the copy path.
            if !nested && let Some(tensor) = self.try_move_host_output(vid, &shape, dtype)? {
                results.push(Some(SessionOutput::Tensor(
                    self.mark_private_tensor(tensor),
                )));
                continue;
            }
            let root = self.root_of(vid);
            let (tensor, bytes) =
                if external.inputs.contains_key(&root) || external.outputs.contains_key(&root) {
                    let tensor = self.value_tensor(vid, resolved, external)?;
                    let bytes = tensor.as_bytes().len();
                    (tensor, bytes)
                } else {
                    self.contiguous_output_tensor(vid, &shape, dtype)?
                };
            host_output_bytes += bytes;
            results.push(Some(SessionOutput::Tensor(
                self.mark_private_tensor(tensor),
            )));
        }
        // Attribution aid: at the top level, the number of graph-output bytes
        // materialized to host each run is the per-step cost of *not* keeping
        // outputs (e.g. a growing KV cache) in persistent device/host bindings.
        // Recorded as a counter (bytes as the "nanos" field) so the phase table
        // exposes total and per-call host-output traffic without extra logging.
        if !nested {
            phase_profile::record("collect_outputs.top_host_bytes", host_output_bytes as u128);
        }
        // F5 Stage 1: hand the just-used shape map (now including this step's
        // data-dependent JIT tail) back to the persistent working buffer so the
        // next replay step can take it in place — retaining every invariant
        // `Vec`'s allocation — rather than allocating a fresh map/`Vec`s per
        // token. Only on the memo-eligible CPU decode path; otherwise the buffer
        // stays untouched (and empty).
        if decode_memo_eligible {
            self.decode_memo_resolved = std::mem::take(resolved);
        }
        Ok(ScopedRunResult::Executed(results))
    }
}
