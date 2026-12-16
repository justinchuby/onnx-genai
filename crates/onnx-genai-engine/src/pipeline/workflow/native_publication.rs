use super::*;

/// The parts of a declared loop, borrowed from the compiled graph.
///
/// Named so the loop's phases can be driven by two callers without either
/// restating what a loop *is*: the interpreter runs them back to back, and the
/// scheduler's per-token drive runs one iteration per call, resuming where the
/// last one stopped. A second statement of the semantics is exactly the thing
/// that could disagree with this one.
pub(crate) struct WorkflowLoopPlan<'n> {
    pub(crate) setup: &'n WorkflowNode,
    pub(crate) body: &'n WorkflowNode,
    pub(crate) continue_when: &'n str,
    pub(crate) max_iterations: &'n str,
    pub(crate) termination: &'n onnx_genai_metadata::WorkflowLoopTermination,
    pub(crate) iteration: &'n Option<Box<onnx_genai_metadata::WorkflowLoopIteration>>,
    pub(crate) carried: &'n [onnx_genai_metadata::WorkflowLoopCarry],
}

/// Whether this loop body publishes the package's token stream.
///
/// The question is answered from the workflow: a loop is the generation loop
/// when it emits into an output the package declares with `role: tokens`. A
/// package with several loops has exactly one such loop, and a package with
/// none — an image pipeline — has no generation stop to report.
pub(super) fn loop_emits_generation_tokens(body: &WorkflowNode, workflow: &WorkflowSpec) -> bool {
    workflow_emitted_outputs(body).iter().any(|output| {
        workflow
            .outputs
            .get(output)
            .is_some_and(|declared| declared.role == WorkflowOutputRole::Tokens)
    })
}

/// Release the loop's induction value once no iteration can read it.
pub(crate) fn end_workflow_loop(plan: &WorkflowLoopPlan<'_>, values: &mut PipelineTensors) {
    if let Some(iteration) = plan.iteration {
        values.remove(&iteration.value);
    }
}

impl WorkflowRuntime {
    /// Run a loop's setup and seed its carried state, returning the declared
    /// iteration bound.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_workflow_loop(
        &self,
        plan: &WorkflowLoopPlan<'_>,
        workflow: &WorkflowSpec,
        values: &mut PipelineTensors,
        symbols: &mut HashMap<String, i64>,
        dynamic_symbols: &std::collections::HashSet<String>,
        workflow_request_count: usize,
        emit_counts: &mut HashMap<String, usize>,
        final_state_refs: &mut HashMap<String, String>,
        component_overrides: &HashMap<String, String>,
        publication_journal: &mut Option<OutputPublicationJournal>,
        telemetry: &mut WorkflowRunTelemetry,
        host: &mut Option<&mut dyn WorkflowNodeHost>,
    ) -> anyhow::Result<usize> {
        let WorkflowLoopPlan {
            setup,
            max_iterations,
            iteration,
            carried,
            ..
        } = plan;
        let carried = *carried;
        self.run_workflow_node(
            setup,
            workflow,
            values,
            symbols,
            dynamic_symbols,
            workflow_request_count,
            emit_counts,
            final_state_refs,
            component_overrides,
            publication_journal,
            telemetry,
            host,
        )?;
        self.materialize_workflow_value(values, max_iterations)?;
        for carry in carried {
            let state = workflow.state.get(&carry.cell).with_context(|| {
                format!("workflow loop carries undeclared state '{}'", carry.cell)
            })?;
            let restored_name = session_state_value_name(&carry.cell);
            let restored = values.get(&restored_name);
            let current = values.get(&carry.current);
            let setup_value = values.get(&carry.body_input);
            let seeded = match carry.current_source {
                onnx_genai_metadata::WorkflowLoopCarrySource::PriorState => current.or(setup_value),
                onnx_genai_metadata::WorkflowLoopCarrySource::Initializer
                | onnx_genai_metadata::WorkflowLoopCarrySource::Explicit => {
                    restored.or(current).or(setup_value)
                }
            };
            // A state whose resolved readers include a component port is
            // supplied by the service at that port when it has no materialized
            // source.  Storage policy is irrelevant: the binding plan is the
            // only authority for this decision.
            if seeded.is_none()
                && self
                    .plan
                    .compiled_workflow
                    .state_plan()
                    .cell(&carry.cell)
                    .is_some_and(|cell| {
                        cell.readers.iter().any(|reader| {
                            matches!(
                                reader,
                                onnx_genai_metadata::state_plan::StateReader::ComponentPort { .. }
                            )
                        })
                    })
            {
                final_state_refs.insert(carry.cell.clone(), carry.next.clone());
                continue;
            }
            let initializer = seeded.with_context(|| {
                format!(
                    "workflow state '{}' loop initializer '{}' is unavailable after setup",
                    carry.cell, carry.current
                )
            })?;
            validate_workflow_value(
                &carry.current,
                initializer,
                &state.contract,
                symbols,
                dynamic_symbols,
            )?;
            let initial_value = clone_value(initializer)?;
            let source = if !matches!(
                carry.current_source,
                onnx_genai_metadata::WorkflowLoopCarrySource::PriorState
            ) && restored.is_some()
            {
                restored_name.as_str()
            } else if current.is_some() {
                carry.current.as_str()
            } else {
                carry.body_input.as_str()
            };
            telemetry.execution.alias(source, &carry.next);
            values.insert(carry.next.clone(), initial_value);
            final_state_refs.insert(carry.cell.clone(), carry.next.clone());
        }
        let limit = workflow_scalar_usize(values, max_iterations)?;
        if let Some(iteration) = iteration
            && values.contains_key(&iteration.value)
        {
            anyhow::bail!(
                "workflow loop iteration value '{}' shadows an existing SSA value",
                iteration.value
            );
        }
        Ok(limit)
    }

    /// Advance a loop by one iteration.
    ///
    /// Returns `false` when the liveness predicate ended it, which is the only
    /// stop the loop itself decides; exhausting the declared bound is the
    /// caller's business.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance_workflow_loop(
        &self,
        plan: &WorkflowLoopPlan<'_>,
        workflow: &WorkflowSpec,
        index: usize,
        values: &mut PipelineTensors,
        symbols: &mut HashMap<String, i64>,
        dynamic_symbols: &std::collections::HashSet<String>,
        workflow_request_count: usize,
        emit_counts: &mut HashMap<String, usize>,
        final_state_refs: &mut HashMap<String, String>,
        component_overrides: &HashMap<String, String>,
        publication_journal: &mut Option<OutputPublicationJournal>,
        telemetry: &mut WorkflowRunTelemetry,
        host: &mut Option<&mut dyn WorkflowNodeHost>,
    ) -> anyhow::Result<bool> {
        let WorkflowLoopPlan {
            body,
            continue_when,
            termination,
            iteration,
            carried,
            ..
        } = plan;
        let carried = *carried;
        let emits_generation_tokens = loop_emits_generation_tokens(body, workflow);
        if host.as_deref_mut().is_some_and(|host| {
            !matches!(host.loop_host_outcome(), WorkflowLoopHostOutcome::Continue)
        }) {
            return Ok(false);
        }
        // Skipping the liveness read is an optimization for a predicate the
        // caller said it does not care about: with `stop_on_eos` off, an
        // in-graph EOS predicate cannot end the loop, so reading it every step
        // costs a device→host sync for an answer that is always true.
        //
        // A predicate a *runtime executor* writes is a different thing. It is
        // already on the host, and it carries more than EOS — the context
        // bound, stop strings, a constraint reaching its end. Skipping it there
        // would ignore stops the caller did ask for, so the optimization does
        // not apply when a host implements a node in this body.
        let max_iterations_only = telemetry.max_iterations_only
            && host.is_none()
            && **termination == onnx_genai_metadata::WorkflowLoopTermination::GenerationEos;
        let active_rows = if max_iterations_only {
            workflow_active_rows_without_inspection(values, continue_when)?
        } else {
            self.materialize_workflow_value(values, continue_when)?;
            workflow_bool_rows(values, continue_when)?
        };
        if !active_rows.iter().any(|active| *active) {
            // The loop stopped because the model said it was done, not because
            // it ran out of budget. Recording which is the only way a caller
            // can report the real reason.
            //
            // Recorded only for the loop that emits the token stream. A
            // workflow may declare several — a denoise loop beside a generation
            // loop, or an inner loop within one — and any of them ending by its
            // own predicate would otherwise latch this and make a generation
            // that exhausted its budget report EOS.
            if emits_generation_tokens {
                telemetry.loop_ended_by_predicate = true;
            }
            return Ok(false);
        }
        telemetry.loop_iterations += 1;
        if let Some(iteration) = iteration {
            values.insert(
                iteration.value.clone(),
                workflow_iteration_value(index, &iteration.contract, symbols)?,
            );
        }
        let all_active = active_rows.iter().all(|active| *active);
        let mut body_uses: HashMap<String, usize> = HashMap::new();
        let mut body_defines = std::collections::HashSet::new();
        let mut outside_uses = std::collections::HashSet::new();
        let mut has_opaque_island = false;
        let mut next_counts: HashMap<&str, usize> = HashMap::new();
        let mut input_counts: HashMap<&str, usize> = HashMap::new();
        let mut output_counts: HashMap<&str, usize> = HashMap::new();
        if !carried.is_empty() {
            collect_workflow_value_uses(body, &mut body_uses);
            collect_workflow_always_defined(body, &mut body_defines, &mut has_opaque_island);
            collect_workflow_uses_outside_body(
                self.plan.compiled_workflow.graph(),
                workflow,
                body,
                &mut outside_uses,
                &mut has_opaque_island,
            );
            for carry in carried {
                *next_counts.entry(carry.next.as_str()).or_default() += 1;
                *input_counts.entry(carry.body_input.as_str()).or_default() += 1;
                *output_counts.entry(carry.body_output.as_str()).or_default() += 1;
            }
        }

        // Hold zero-copy external aliases across `body` whenever destructive
        // in-place KV reuse on a carried input would be observable to another
        // reader in `body`, an outer reader, or post-body `merge_inactive_rows`.
        let mut pinned_inputs: Vec<Value> = Vec::new();
        let mut prior_meta: Vec<Option<(DataType, Vec<i64>)>> = Vec::with_capacity(carried.len());
        for carry in carried {
            let state = workflow.state.get(&carry.cell);
            let needs_inactive_merge = !all_active
                && active_rows.len() > 1
                && state.is_none_or(|s| s.service_group.is_none());
            let meta = values
                .get(&carry.next)
                .map(|v| (v.dtype(), v.shape().to_vec()));
            prior_meta.push(meta);
            let unique_next = all_active
                && !has_opaque_island
                && next_counts.get(carry.next.as_str()).copied() == Some(1)
                && !body_uses.contains_key(carry.next.as_str())
                && !outside_uses.contains(carry.next.as_str());
            if carry.body_input != carry.next {
                if unique_next {
                    // Transfer ownership directly into `body_input` without
                    // cloning multi-hundred-MB KV tensors; `carry.next` will be
                    // replaced at the end of this all-active iteration.
                    let current = values.remove(&carry.next).with_context(|| {
                        format!("workflow loop value '{}' is unavailable", carry.next)
                    })?;
                    values.insert(carry.body_input.clone(), current);
                } else {
                    let current = values.get(&carry.next).with_context(|| {
                        format!("workflow loop value '{}' is unavailable", carry.next)
                    })?;
                    values.insert(carry.body_input.clone(), clone_value(current)?);
                }
                telemetry.execution.alias(&carry.next, &carry.body_input);
            }
            let input_reads = body_uses
                .get(carry.body_input.as_str())
                .copied()
                .unwrap_or(0);
            let input_shared_in_body = has_opaque_island
                || input_reads > 1
                || input_counts.get(carry.body_input.as_str()).copied() != Some(1)
                || (carry.body_input != carry.next && body_uses.contains_key(carry.next.as_str()));
            if (needs_inactive_merge || input_shared_in_body)
                && let Some(val) = values.get(&carry.body_input)
                && let Some(alias) = val.try_alias_clone()
            {
                pinned_inputs.push(alias?);
            }
            // Drop any stale previous-iteration `body_output` only when `body`
            // is proven to unconditionally redefine it, so in-place KV consumers
            // observe exclusive ownership on `body_input` without deleting
            // pass-through/setup-defined successors.
            if all_active
                && !has_opaque_island
                && body_defines.contains(carry.body_output.as_str())
                && carry.body_output != carry.body_input
                && carry.body_output != carry.next
                && output_counts.get(carry.body_output.as_str()).copied() == Some(1)
                && !body_uses.contains_key(carry.body_output.as_str())
                && !outside_uses.contains(carry.body_output.as_str())
            {
                values.remove(&carry.body_output);
            }
        }
        let body_result = self.run_workflow_node(
            body,
            workflow,
            values,
            symbols,
            dynamic_symbols,
            workflow_request_count,
            emit_counts,
            final_state_refs,
            component_overrides,
            publication_journal,
            telemetry,
            host,
        );
        drop(pinned_inputs);
        body_result?;
        for (carry, saved_meta) in carried.iter().zip(prior_meta) {
            let state = workflow.state.get(&carry.cell).with_context(|| {
                format!("workflow loop carries undeclared state '{}'", carry.cell)
            })?;
            match &state.recurrence {
                onnx_genai_metadata::ShapeRecurrence::Growing { increment, max, .. } => {
                    self.materialize_workflow_value(values, increment)?;
                    self.materialize_workflow_value(values, max)?;
                }
                onnx_genai_metadata::ShapeRecurrence::Bounded { max, .. } => {
                    self.materialize_workflow_value(values, max)?;
                }
                onnx_genai_metadata::ShapeRecurrence::Invariant => {}
            }
            if active_rows.len() > 1
                && active_rows.iter().any(|active| !*active)
                && state.service_group.is_none()
            {
                self.materialize_workflow_value(values, &carry.next)?;
                self.materialize_workflow_value(values, &carry.body_output)?;
            }
            if state.service_group.is_some() && !values.contains_key(&carry.body_output) {
                final_state_refs.insert(carry.cell.clone(), carry.next.clone());
                continue;
            }
            {
                let (current_dtype, current_shape) = if let Some(current) = values.get(&carry.next)
                {
                    (current.dtype(), current.shape().to_vec())
                } else {
                    saved_meta.with_context(|| {
                        format!("workflow loop value '{}' is unavailable", carry.next)
                    })?
                };
                let next = values.get(&carry.body_output).with_context(|| {
                    format!("workflow loop body did not produce '{}'", carry.body_output)
                })?;
                validate_state_recurrence_meta(
                    &carry.cell,
                    current_dtype,
                    &current_shape,
                    next,
                    state,
                    values,
                )?;
            }
            let next_value = if all_active || state.service_group.is_some() {
                let can_move_output = all_active
                    && !has_opaque_island
                    && body_defines.contains(carry.body_output.as_str())
                    && output_counts.get(carry.body_output.as_str()).copied() == Some(1)
                    && !outside_uses.contains(carry.body_output.as_str());
                if can_move_output {
                    if carry.body_input != carry.next
                        && carry.body_input != carry.body_output
                        && input_counts.get(carry.body_input.as_str()).copied() == Some(1)
                        && !outside_uses.contains(carry.body_input.as_str())
                    {
                        values.remove(&carry.body_input);
                    }
                    values.remove(&carry.body_output).with_context(|| {
                        format!("workflow loop body did not produce '{}'", carry.body_output)
                    })?
                } else {
                    // Service-managed state preserves inactive rows
                    // through its logical lengths. Retain the device
                    // value directly instead of materializing it on the
                    // host merely to clone the same tensor.
                    share_workflow_value(values, &carry.body_output)?
                }
            } else {
                let current = values.get(&carry.next).with_context(|| {
                    format!("workflow loop value '{}' is unavailable", carry.next)
                })?;
                let next = values.get(&carry.body_output).with_context(|| {
                    format!("workflow loop body did not produce '{}'", carry.body_output)
                })?;
                merge_inactive_rows(current, next, &active_rows, state).with_context(|| {
                    format!(
                        "workflow loop carry '{}' cannot preserve inactive rows",
                        carry.cell
                    )
                })?
            };
            if active_rows.iter().all(|active| !*active) {
                // An inactive lane retains the actual old row even when a
                // runtime service supplies the backing of the new value.
                telemetry.execution.alias(&carry.body_input, &carry.next);
            } else if all_active || state.service_group.is_some() {
                telemetry.execution.alias(&carry.body_output, &carry.next);
            } else {
                // Merging old/new rows cannot be represented by one scalar
                // history receipt. Do not choose a row or map iteration order.
                telemetry.execution.invalidate([carry.next.as_str()]);
            }
            values.insert(carry.next.clone(), next_value);
            final_state_refs.insert(carry.cell.clone(), carry.next.clone());
        }
        Ok(true)
    }
}

/// Collect every workflow value name referenced anywhere in `workflow` outside
/// the exact loop `body` node (including declared workflow outputs and sibling
/// or post-loop nodes). Used to prove that moving a loop-internal carry value
/// cannot remove a name observed outside the loop.
fn collect_workflow_always_defined(
    node: &WorkflowNode,
    defined: &mut std::collections::HashSet<String>,
    has_opaque_island: &mut bool,
) {
    match node {
        WorkflowNode::Sequence { nodes } => {
            for step in nodes {
                collect_workflow_always_defined(step, defined, has_opaque_island);
            }
        }
        WorkflowNode::Invoke { outputs, .. } => {
            for value in outputs.values() {
                defined.insert(value.clone());
            }
        }
        WorkflowNode::Branch { outputs, .. } => {
            for value in outputs.keys() {
                defined.insert(value.clone());
            }
        }
        WorkflowNode::Transfer { output, .. } => {
            defined.insert(output.clone());
        }
        WorkflowNode::Loop { setup, .. } => {
            collect_workflow_always_defined(setup, defined, has_opaque_island);
        }
        WorkflowNode::Emit { .. } => {}
        WorkflowNode::ExecutionIsland { .. } => {
            *has_opaque_island = true;
        }
    }
}

fn collect_workflow_uses_outside_body(
    root: &WorkflowNode,
    workflow: &WorkflowSpec,
    body: &WorkflowNode,
    uses: &mut std::collections::HashSet<String>,
    has_opaque_island: &mut bool,
) {
    fn walk(
        node: &WorkflowNode,
        skip: *const WorkflowNode,
        uses: &mut std::collections::HashSet<String>,
        has_opaque_island: &mut bool,
    ) {
        if std::ptr::eq(node, skip) {
            return;
        }
        match node {
            WorkflowNode::Sequence { nodes } => {
                for step in nodes {
                    walk(step, skip, uses, has_opaque_island);
                }
            }
            WorkflowNode::Invoke { inputs, .. } => {
                for value in inputs.values() {
                    uses.insert(value.clone());
                }
            }
            WorkflowNode::Emit {
                value,
                when,
                valid_length,
                ..
            } => {
                uses.insert(value.clone());
                if let Some(when) = when {
                    uses.insert(when.clone());
                }
                if let Some(valid_length) = valid_length {
                    uses.insert(valid_length.clone());
                }
            }
            WorkflowNode::Loop {
                setup,
                body: inner_body,
                continue_when,
                max_iterations,
                carried,
                ..
            } => {
                uses.insert(continue_when.clone());
                uses.insert(max_iterations.clone());
                if !std::ptr::eq(inner_body.as_ref(), skip) {
                    for carry in carried {
                        uses.insert(carry.current.clone());
                        uses.insert(carry.body_output.clone());
                    }
                }
                walk(setup, skip, uses, has_opaque_island);
                walk(inner_body, skip, uses, has_opaque_island);
            }
            WorkflowNode::Branch {
                predicate,
                cases,
                default,
                outputs,
                ..
            } => {
                uses.insert(predicate.clone());
                for phi in outputs.values() {
                    for value in phi.cases.values() {
                        uses.insert(value.clone());
                    }
                    if let Some(default) = &phi.default {
                        uses.insert(default.clone());
                    }
                }
                for branch in cases.values() {
                    walk(branch, skip, uses, has_opaque_island);
                }
                if let Some(default) = default {
                    walk(default, skip, uses, has_opaque_island);
                }
            }
            WorkflowNode::Transfer { input, .. } => {
                uses.insert(input.clone());
            }
            WorkflowNode::ExecutionIsland { .. } => {
                *has_opaque_island = true;
            }
        }
    }

    for output in workflow.outputs.keys() {
        uses.insert(output.clone());
    }
    walk(root, body as *const WorkflowNode, uses, has_opaque_island);
}

/// A declared generation loop, driven one iteration at a time.
///
/// The scheduler's prioritized drive interleaves several requests, advancing
/// each by one token before moving on. It therefore cannot call a function that
/// runs a loop to completion — but it must still run *the same loop*, or a
/// prioritized request would obey different declared semantics than a
/// standalone one.
///
/// This owns exactly the state an in-flight interpretation holds between
/// iterations and drives it through [`WorkflowRuntime::advance_workflow_loop`],
/// the same method the run-to-completion path uses. Nothing about the loop is
/// restated here: the bound, the liveness predicate, the carries and the emits
/// all come from the compiled graph.
pub(crate) struct WorkflowGenerationCursor {
    values: PipelineTensors,
    symbols: HashMap<String, i64>,
    dynamic_symbols: std::collections::HashSet<String>,
    request_count: usize,
    emit_counts: HashMap<String, usize>,
    final_state_refs: HashMap<String, String>,
    component_overrides: HashMap<String, String>,
    publication_journal: Option<OutputPublicationJournal>,
    #[cfg(feature = "native-backend")]
    publication_turn: Option<NativeResponsePublicationTurn>,
    telemetry: WorkflowRunTelemetry,
    limit: usize,
    index: usize,
}

/// Precommit capability binding a source worker to its own queue, or to the
/// Engine worker that authored this iteration variant. No arbitrary worker can
/// receive another response's finality.
#[cfg(feature = "native-backend")]
pub(super) struct NativePublicationDestination {
    pub(super) queue: Rc<std::cell::RefCell<Vec<WorkflowOutputPublication>>>,
}
#[cfg(feature = "native-backend")]
impl NativePublicationDestination {
    pub(super) fn prepare(
        source: &WorkflowRuntime,
        destination: &WorkflowRuntime,
    ) -> anyhow::Result<Self> {
        let same_worker = Rc::ptr_eq(
            &source.worker.publication_origin,
            &destination.worker.publication_origin,
        );
        let authored_variant =
            destination
                .worker
                .iteration_runtimes
                .borrow()
                .values()
                .any(|variant| {
                    Rc::ptr_eq(
                        &source.worker.publication_origin,
                        &variant.worker.publication_origin,
                    )
                });
        anyhow::ensure!(
            same_worker || authored_variant,
            "Native publication destination did not author this workflow variant; retain the Engine worker and its declared iteration runtime together before admission"
        );
        Ok(Self {
            queue: Rc::clone(&destination.worker.last_output_publications),
        })
    }
}

/// Canonical selected-output continuation, owned by exactly one Native response.
#[cfg(feature = "native-backend")]
pub(crate) struct NativePcmPublicationState {
    output: super::audio::StreamingPcmOutput,
    states: BTreeMap<(String, OutputStreamId), super::turn_transaction::CommittedOutputState>,
}
#[cfg(feature = "native-backend")]
impl NativePcmPublicationState {
    pub(crate) fn new(output: super::audio::StreamingPcmOutput) -> Self {
        Self {
            output,
            states: BTreeMap::new(),
        }
    }
    pub(crate) fn begin(
        &self,
        cursor: &mut WorkflowGenerationCursor,
        runtime: &WorkflowRuntime,
    ) -> anyhow::Result<NativePcmPublicationTurn> {
        let response = cursor
            .publication_turn
            .as_ref()
            .context("selected PCM has no owning Native response transaction")?;
        anyhow::ensure!(
            Rc::ptr_eq(&response.origin, &runtime.worker.publication_origin),
            "selected PCM cursor belongs to another workflow worker; retain the original Native response owner"
        );
        let baselines = self
            .states
            .iter()
            .map(|(key, state)| {
                Ok((
                    key.clone(),
                    super::turn_transaction::clone_output_state_as_baseline(
                        state,
                        &runtime.worker.session_allocation_scope,
                    )?,
                ))
            })
            .collect::<anyhow::Result<BTreeMap<_, _>>>()?;
        let transaction =
            TurnTransaction::admit_runtime_participant(runtime.next_turn_transaction_id());
        let journal = OutputPublicationJournal::new_with_publication_mode(
            transaction.id(),
            &runtime.plan.workflow,
            baselines,
            TurnPublicationMode::CommitOnly,
            &runtime.worker.session_allocation_scope,
            super::output::OutputSelection::Only(&self.output.name),
        )?;
        cursor
            .publication_journal
            .as_mut()
            .context("selected PCM lost its response journal")?
            .attach_partition(journal)?;
        Ok(NativePcmPublicationTurn {
            transaction: Some(transaction),
            origin: Rc::clone(&runtime.worker.publication_origin),
            output: self.output.clone(),
        })
    }
}
#[cfg(feature = "native-backend")]
pub(crate) struct NativePcmPublicationTurn {
    transaction: Option<TurnTransaction>,
    origin: Rc<()>,
    output: super::audio::StreamingPcmOutput,
}
#[cfg(feature = "native-backend")]
impl Drop for NativePcmPublicationTurn {
    fn drop(&mut self) {
        if let Some(turn) = &mut self.transaction {
            let _ = turn.abort(TurnAbortReason::ExecutionFailure);
        }
    }
}
#[cfg(feature = "native-backend")]
impl NativePcmPublicationTurn {
    pub(crate) fn prepare(
        self,
        cursor: &mut WorkflowGenerationCursor,
        runtime: &WorkflowRuntime,
    ) -> anyhow::Result<PreparedNativePcm> {
        anyhow::ensure!(
            Rc::ptr_eq(&self.origin, &runtime.worker.publication_origin),
            "selected PCM preparation belongs to another worker; materialize through its original runtime"
        );
        let mut journal = cursor
            .publication_journal
            .as_mut()
            .context("selected PCM lost its response journal")?
            .detach_partition()
            .context("selected PCM quantum has no attached canonical journal")?;
        journal.materialize_payloads(|value| runtime.materialize_workflow_value_copy(value))?;
        journal.finalize_on_commit()?;
        let states = journal.committed_states()?;
        let chunks = journal
            .prepare_append_payloads(&self.output.name, |value| self.output.encode(value))?;
        let next = NativePcmPublicationState {
            output: self.output.clone(),
            states,
        };
        Ok(PreparedNativePcm {
            turn: self,
            journal,
            next,
            chunks,
        })
    }
}
/// Prepared before physical commit; released only by the enclosing matching Native quantum.
#[cfg(feature = "native-backend")]
pub(crate) struct PreparedNativePcm {
    turn: NativePcmPublicationTurn,
    journal: OutputPublicationJournal,
    next: NativePcmPublicationState,
    chunks: Vec<super::audio::EncodedAudio>,
}
#[cfg(feature = "native-backend")]
impl PreparedNativePcm {
    /// The caller must first validate the same response/quantum and physical receipt.
    pub(crate) fn commit(
        mut self,
    ) -> anyhow::Result<(NativePcmPublicationState, super::audio::CommittedPcmBatch)> {
        let outcome = self
            .turn
            .transaction
            .as_mut()
            .context("selected PCM participant was already consumed")?
            .commit_runtime_participant()?;
        self.journal.record_commit(&outcome)?;
        self.turn.transaction.take();
        Ok((self.next, super::audio::CommittedPcmBatch::new(self.chunks)))
    }
}

/// The actual canonical output transaction for one stateless Native response.
/// It is separate from token quanta: CommitOnly output finality belongs to the
/// completed response. Dropping an unpublished response resolves this private
/// transaction as aborted without exposing final frames.
#[cfg(feature = "native-backend")]
pub(super) struct NativeResponsePublicationTurn {
    transaction: TurnTransaction,
    origin: Rc<()>,
    destination: NativePublicationDestination,
    resolved: bool,
}
#[cfg(feature = "native-backend")]
impl Drop for NativeResponsePublicationTurn {
    fn drop(&mut self) {
        if !self.resolved {
            let _ = self.transaction.abort(TurnAbortReason::ExecutionFailure);
        }
    }
}

#[cfg(feature = "native-backend")]
pub(crate) struct PreparedNativePublications {
    journal: OutputPublicationJournal,
    turn: NativeResponsePublicationTurn,
}
#[cfg(feature = "native-backend")]
impl PreparedNativePublications {
    /// Only a Native terminal owner holding both its final quantum receipt and
    /// response-success proof may call this. All materialization/staging was
    /// completed before that quantum's physical commit. This real stateless
    /// canonical transaction has no session map writes or post-proof allocation.
    pub(crate) fn publish(mut self, runtime: &WorkflowRuntime) -> anyhow::Result<()> {
        anyhow::ensure!(
            Rc::ptr_eq(&self.turn.origin, &runtime.worker.publication_origin),
            "Native response output transaction belongs to another workflow worker; retain the original runtime until publication"
        );
        let outcome = self.turn.transaction.commit(
            &mut runtime.worker.session_state.borrow_mut(),
            &mut runtime.worker.session_effects.borrow_mut(),
            &mut runtime.worker.session_outputs.borrow_mut(),
            super::session_tables::StagedSessionWrites::new(
                &runtime.worker.session_allocation_scope,
            ),
        )?;
        self.turn.resolved = true;
        self.journal.record_commit(&outcome)?;
        *self.turn.destination.queue.borrow_mut() = self.journal.take();
        Ok(())
    }
}

#[cfg(feature = "native-backend")]
impl WorkflowRuntime {
    /// Begin a new Native streaming response even if admission subsequently
    /// rejects it. A previous direct Engine invocation's final frames must not
    /// be mistaken for publications of this response.
    pub(crate) fn discard_committed_output_publications(&self) {
        self.worker.last_output_publications.borrow_mut().clear();
        for variant in self.worker.iteration_runtimes.borrow().values() {
            variant.worker.last_output_publications.borrow_mut().clear();
        }
    }
}

/// A valid workflow that cannot use the optimized suspend-after-one-token
/// cursor. This is distinct from an invalid package: callers execute it with
/// the complete generic workflow interpreter instead.
#[derive(Debug, thiserror::Error)]
#[error(
    "the prioritized per-token cursor is ineligible: {reason}; execute the package through \
     the generic workflow path"
)]
pub(crate) struct PerTokenCursorIneligible {
    reason: &'static str,
}

impl PerTokenCursorIneligible {
    pub(crate) fn new(reason: &'static str) -> Self {
        Self { reason }
    }
}

impl WorkflowGenerationCursor {
    /// A stateless response output participant cannot silently take ownership
    /// of generic session baselines, effects or typed revision transactions.
    #[cfg(feature = "native-backend")]
    pub(crate) fn validate_native_publications(
        runtime: &WorkflowRuntime,
    ) -> Result<(), PerTokenCursorIneligible> {
        Self::validate_per_token_capability(runtime)?;
        if runtime.plan.workflow.publication_mode
            != onnx_genai_metadata::WorkflowPublicationMode::CommitOnly
        {
            return Err(PerTokenCursorIneligible::new(
                "Native committed token streaming requires response-level commit_only output publication",
            ));
        }
        if runtime
            .plan
            .compiled_workflow
            .state_plan()
            .session_cells()
            .next()
            .is_some()
        {
            return Err(PerTokenCursorIneligible::new(
                "Native response output publication has no generic workflow session-state baseline",
            ));
        }
        Self::validate_native_external_effects(&runtime.plan.workflow)
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn validate_selected_pcm(
        runtime: &WorkflowRuntime,
        output: &super::audio::StreamingPcmOutput,
    ) -> anyhow::Result<()> {
        Self::validate_native_publications(runtime)?;
        // A delivery-only append may discard its aggregate only when no authored
        // computation reads that output slot. Reuse the existing SSA-use walk,
        // including loop carries, guards and branch merges, across the whole graph.
        let mut uses = HashMap::new();
        collect_workflow_value_uses(runtime.plan.compiled_workflow.graph(), &mut uses);
        // The VM's ragged append path writes canonical output.row.N slots.
        // Treat exactly those generated slots as aliases, not arbitrary prefixes.
        let row_prefix = format!("{}.row.", output.name);
        let is_output_slot = |name: &str| {
            name == output.name
                || name.strip_prefix(&row_prefix).is_some_and(|row| {
                    row.parse::<usize>()
                        .is_ok_and(|index| row == index.to_string())
                })
        };
        let state_reads = runtime.plan.workflow.state.values().any(|state| {
            is_output_slot(&state.initializer)
                || match &state.recurrence {
                    onnx_genai_metadata::ShapeRecurrence::Invariant => false,
                    onnx_genai_metadata::ShapeRecurrence::Growing { increment, max, .. } => {
                        is_output_slot(increment) || is_output_slot(max)
                    }
                    onnx_genai_metadata::ShapeRecurrence::Bounded { max, .. } => {
                        is_output_slot(max)
                    }
                }
        });
        anyhow::ensure!(
            !uses.keys().any(|name| is_output_slot(name)) && !state_reads,
            "selected streaming PCM output '{}' is read by the workflow; delivery-only streaming cannot discard its aggregate. Read the producer SSA chunk instead or use buffered execution",
            output.name
        );
        super::token_policy::validate_streaming_media_edges(&runtime.plan.workflow, &output.name)?;
        let WorkflowNode::Loop { setup, body, .. } =
            sole_generation_loop(runtime.plan.compiled_workflow.graph())?
        else {
            unreachable!("sole_generation_loop proved loop")
        };
        anyhow::ensure!(
            !workflow_emitted_outputs(setup).contains(&output.name),
            "selected streaming PCM output '{}' is emitted in generation setup; produce actual waveform appends inside each suspendable loop iteration",
            output.name
        );
        let WorkflowNode::Sequence { nodes } = body.as_ref() else {
            unreachable!("native suspend validator proved a flat body")
        };
        let mut emits = 0;
        for node in nodes {
            if let WorkflowNode::Emit {
                output: name,
                mode,
                stream,
                axis,
                ..
            } = node
                && name == &output.name
            {
                anyhow::ensure!(
                    *mode == WorkflowEmitMode::Append
                        && stream
                            .as_deref()
                            .is_none_or(|stream| stream == name.as_str())
                        && axis.is_none_or(|axis| axis == 2),
                    "selected streaming PCM output '{name}' requires append on its own planar sample axis 2; actual mode {mode:?}, stream {stream:?}, axis {axis:?}"
                );
                emits += 1;
            }
        }
        anyhow::ensure!(
            emits > 0,
            "selected streaming PCM output '{}' has no actual append inside the suspendable generation loop; an output declaration or completed waveform cannot provide incremental PCM",
            output.name
        );
        Ok(())
    }

    /// Compiled initial effects also include local SSA ordering for state and
    /// output emits. Only authored external domains require an additional
    /// whole-pass participant; local state/output ownership is handled by the
    /// Native quantum and response output transactions respectively.
    #[cfg(feature = "native-backend")]
    pub(crate) fn validate_native_external_effects(
        workflow: &WorkflowSpec,
    ) -> Result<(), PerTokenCursorIneligible> {
        if !workflow.effects.is_empty()
            || workflow
                .components
                .values()
                .any(|component| !component.effects.is_empty())
        {
            return Err(PerTokenCursorIneligible::new(
                "Native response output publication has no whole-pass external effect participant",
            ));
        }
        Ok(())
    }

    /// Check the structural restrictions of the optimized cursor before an
    /// engine mutates a session for prefill. A decline is safe to reroute.
    pub(crate) fn validate_per_token_capability(
        runtime: &WorkflowRuntime,
    ) -> Result<(), PerTokenCursorIneligible> {
        if runtime.plan.adapter_service.is_some() {
            return Err(PerTokenCursorIneligible::new(
                "adapter selection is prepared once for a complete pass",
            ));
        }
        if !runtime.backend.execution_islands.is_empty() {
            return Err(PerTokenCursorIneligible::new(
                "fused execution islands establish whole-pass bindings",
            ));
        }
        if runtime
            .plan
            .workflow
            .state
            .values()
            .any(|cell| cell.scope == onnx_genai_metadata::WorkflowStateScope::Session)
        {
            return Err(PerTokenCursorIneligible::new(
                "session-scoped workflow state is published when a pass completes",
            ));
        }
        if runtime.plan.workflow.outputs.values().any(|output| {
            matches!(
                output.family,
                onnx_genai_metadata::WorkflowOutputFamily::Revisions { .. }
            )
        }) {
            return Err(PerTokenCursorIneligible::new(
                "typed revision output publication needs the generic turn transaction",
            ));
        }
        let loop_node = sole_generation_loop(runtime.plan.compiled_workflow.graph())
            .map_err(|_| PerTokenCursorIneligible::new("the root is not one generation loop"))?;
        validate_per_token_suspend_boundaries(loop_node, &runtime.plan.workflow)?;
        Ok(())
    }

    /// Bind a request and run the loop's authored setup exactly once, stopping
    /// before its first iteration.
    pub(crate) fn start(
        runtime: &WorkflowRuntime,
        request: PipelineGenerateRequest,
        hosted: &[&str],
        host: &mut Option<&mut dyn WorkflowNodeHost>,
    ) -> anyhow::Result<Self> {
        Self::start_with_journal(runtime, request, hosted, host, None)
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn start_native_publications(
        runtime: &WorkflowRuntime,
        request: PipelineGenerateRequest,
        hosted: &[&str],
        host: &mut Option<&mut dyn WorkflowNodeHost>,
        publication_destination: &WorkflowRuntime,
        selected_pcm: Option<&str>,
    ) -> anyhow::Result<Self> {
        let destination = NativePublicationDestination::prepare(runtime, publication_destination)?;
        runtime.discard_committed_output_publications();
        publication_destination.discard_committed_output_publications();
        Self::validate_native_publications(runtime)?;
        anyhow::ensure!(
            request.session_id.is_none(),
            "Native response output publication requires a stateless workflow binding; named Native history is owned by the decoder participant, not a guessed generic output session baseline"
        );
        let transaction = TurnTransaction::admit(
            runtime.next_turn_transaction_id(),
            None,
            runtime.plan.compiled_workflow.state_plan(),
            runtime
                .plan
                .compiled_workflow
                .initial_effects()
                .keys()
                .cloned(),
            runtime
                .plan
                .workflow
                .outputs
                .keys()
                .filter(|name| selected_pcm != Some(name.as_str()))
                .cloned(),
            &runtime.worker.session_state.borrow(),
            &runtime.worker.session_effects.borrow(),
            &runtime.worker.session_outputs.borrow(),
            TurnPublicationMode::CommitOnly,
            &runtime.worker.session_allocation_scope,
        )?;
        let journal = OutputPublicationJournal::new_with_publication_mode(
            transaction.id(),
            &runtime.plan.workflow,
            transaction.output_baselines()?,
            transaction.publication_mode(),
            &runtime.worker.session_allocation_scope,
            selected_pcm.map_or(
                super::output::OutputSelection::All,
                super::output::OutputSelection::Except,
            ),
        )?;
        let turn = NativeResponsePublicationTurn {
            transaction,
            origin: Rc::clone(&runtime.worker.publication_origin),
            destination,
            resolved: false,
        };
        let mut cursor = Self::start_with_journal(runtime, request, hosted, host, Some(journal))?;
        cursor.publication_turn = Some(turn);
        Ok(cursor)
    }

    fn start_with_journal(
        runtime: &WorkflowRuntime,
        request: PipelineGenerateRequest,
        hosted: &[&str],
        host: &mut Option<&mut dyn WorkflowNodeHost>,
        mut publication_journal: Option<OutputPublicationJournal>,
    ) -> anyhow::Result<Self> {
        Self::validate_per_token_capability(runtime)?;
        let loop_node = sole_generation_loop(runtime.plan.compiled_workflow.graph())?;
        let mut plan = WorkflowExecutionPlan::new_hosted(runtime, request, hosted)?;
        let mut telemetry = WorkflowRunTelemetry::started(plan.max_iterations_only);
        let mut values = std::mem::take(&mut plan.values);
        let mut symbols = plan.initial_symbols.clone();
        let dynamic_symbols = plan.dynamic_symbols.clone();
        let request_count = plan.request_count;
        let component_overrides = plan.component_overrides.clone();
        let mut emit_counts = HashMap::new();
        let mut final_state_refs = HashMap::new();
        let plan_parts = loop_plan(loop_node)?;
        let limit = runtime.begin_workflow_loop(
            &plan_parts,
            &runtime.plan.workflow,
            &mut values,
            &mut symbols,
            &dynamic_symbols,
            request_count,
            &mut emit_counts,
            &mut final_state_refs,
            &component_overrides,
            &mut publication_journal,
            &mut telemetry,
            host,
        )?;
        Ok(Self {
            values,
            symbols,
            dynamic_symbols,
            request_count,
            emit_counts,
            final_state_refs,
            component_overrides,
            publication_journal,
            #[cfg(feature = "native-backend")]
            publication_turn: None,
            telemetry,
            limit,
            index: 0,
        })
    }

    /// Run one iteration. `false` means the loop ended, by predicate or bound.
    pub(crate) fn advance(
        &mut self,
        runtime: &WorkflowRuntime,
        host: &mut Option<&mut dyn WorkflowNodeHost>,
    ) -> anyhow::Result<bool> {
        if self.index >= self.limit {
            return Ok(false);
        }
        let loop_node = sole_generation_loop(runtime.plan.compiled_workflow.graph())?;
        let plan_parts = loop_plan(loop_node)?;
        let ran = runtime.advance_workflow_loop(
            &plan_parts,
            &runtime.plan.workflow,
            self.index,
            &mut self.values,
            &mut self.symbols,
            &self.dynamic_symbols,
            self.request_count,
            &mut self.emit_counts,
            &mut self.final_state_refs,
            &self.component_overrides,
            &mut self.publication_journal,
            &mut self.telemetry,
            host,
        )?;
        if !ran {
            self.index = self.limit;
            return Ok(false);
        }
        self.index += 1;
        Ok(true)
    }

    /// Release the loop's induction value and report the emitted token stream.
    pub(crate) fn finish(
        mut self,
        runtime: &WorkflowRuntime,
    ) -> anyhow::Result<(PipelineTensors, bool)> {
        let loop_node = sole_generation_loop(runtime.plan.compiled_workflow.graph())?;
        end_workflow_loop(&loop_plan(loop_node)?, &mut self.values);
        runtime.publish_workflow_telemetry(self.telemetry);
        let ended_by_predicate = runtime.last_generation_ended_by_predicate();
        Ok((self.values, ended_by_predicate))
    }

    /// Finalize response-level output while its final Native quantum remains
    /// provisional. Normal ORT prioritized cursors retain their existing finish
    /// path and never acquire this response output participant.
    #[cfg(feature = "native-backend")]
    pub(crate) fn finish_native_publications(
        mut self,
        runtime: &WorkflowRuntime,
    ) -> anyhow::Result<PreparedNativePublications> {
        let turn = self.publication_turn.take().context("Native workflow cursor has no admitted response output transaction; start it through the Native publication entry")?;
        anyhow::ensure!(
            Rc::ptr_eq(&turn.origin, &runtime.worker.publication_origin),
            "Native workflow cursor belongs to another output worker"
        );
        let loop_node = sole_generation_loop(runtime.plan.compiled_workflow.graph())?;
        end_workflow_loop(&loop_plan(loop_node)?, &mut self.values);
        for output in workflow_emitted_outputs(runtime.plan.compiled_workflow.graph()) {
            let names = self
                .values
                .keys()
                .filter(|name| {
                    *name == &output
                        || name.starts_with(&format!("{output}.row."))
                        || (name.starts_with(&format!("{output}."))
                            && name[output.len() + 1..]
                                .chars()
                                .all(|character| character.is_ascii_digit()))
                })
                .cloned()
                .collect::<Vec<_>>();
            for name in names {
                runtime.materialize_workflow_value(&mut self.values, &name)?;
            }
            if let Some(value) = self.values.get(&output) {
                validate_workflow_value(
                    &output,
                    value,
                    &runtime
                        .plan
                        .workflow
                        .outputs
                        .get(&output)
                        .context("Native workflow emitted an undeclared output")?
                        .contract,
                    &mut self.symbols,
                    &self.dynamic_symbols,
                )?;
            }
        }
        let mut journal = self
            .publication_journal
            .take()
            .context("Native response lost its admitted output publication journal")?;
        journal.materialize_payloads(|value| runtime.materialize_workflow_value_copy(value))?;
        journal.finalize_on_commit()?;
        let mut turn = turn;
        turn.transaction
            .stage_outputs(journal.committed_states()?)?;
        runtime.publish_workflow_telemetry(self.telemetry);
        Ok(PreparedNativePublications { journal, turn })
    }

    /// The token stream this interpretation has emitted so far.
    ///
    /// Read through the package's declared outputs, exactly as a completed pass
    /// is: an emit into a row-wise output lands on its rows, and reading the
    /// bare name would find nothing and call that "emitted nothing".
    pub(crate) fn emitted_tokens(&self, runtime: &WorkflowRuntime) -> anyhow::Result<Vec<i64>> {
        let workflow = &runtime.plan.workflow;
        let Some((output, declaration)) = workflow
            .outputs
            .iter()
            .find(|(_, output)| output.role == onnx_genai_metadata::WorkflowOutputRole::Tokens)
        else {
            return Ok(Vec::new());
        };
        let mut generation =
            GenerationTokenOutput::new(output, &declaration.contract, workflow.serving.is_none())?;
        let values = clone_pipeline_tensors(&self.values)?;
        let outputs =
            runtime.package_outputs(values, self.telemetry.row_outputs.clone(), Vec::new());
        let rows = outputs.rows(output);
        anyhow::ensure!(
            rows.len() <= 1,
            "generation cannot flatten multi-row ragged output '{output}'; consume semantic row \
             streams with the tensor workflow API instead"
        );
        let Some(value) = outputs
            .aggregate(output)
            .or_else(|| rows.first().map(|(_, value)| *value))
        else {
            return Ok(Vec::new());
        };
        generation.validate_chunk(None, value, None, &WorkflowEmitMode::Replace, None)?;
        value.to_vec_i64().map_err(Into::into)
    }

    /// Tokens the loop emitted, per request-aligned row.
    ///
    /// A row-major body's emit writes one accumulator per row and no aggregate,
    /// so reading the aggregate — or falling back to row 0 — would report one
    /// row's stream as the whole batch's. This says what each row published, so
    /// a caller can hold the declared emit against what its executor committed
    /// *per row*, which is the only comparison that catches a row whose tokens
    /// stopped reaching the stream.
    pub(crate) fn emitted_token_rows(
        &self,
        runtime: &WorkflowRuntime,
    ) -> anyhow::Result<Vec<Vec<i64>>> {
        let Some(output) = runtime
            .plan
            .workflow
            .outputs
            .iter()
            .find(|(_, output)| output.role == onnx_genai_metadata::WorkflowOutputRole::Tokens)
            .map(|(name, _)| name.clone())
        else {
            return Ok(Vec::new());
        };
        let values = clone_pipeline_tensors(&self.values)?;
        let outputs =
            runtime.package_outputs(values, self.telemetry.row_outputs.clone(), Vec::new());
        let rows = outputs.rows(&output);
        if rows.is_empty() {
            return Ok(outputs
                .aggregate(&output)
                .map(|value| value.to_vec_i64())
                .transpose()?
                .into_iter()
                .collect());
        }
        let mut emitted = vec![Vec::new(); rows.iter().map(|(row, _)| row + 1).max().unwrap_or(0)];
        for (row, value) in rows {
            emitted[row] = value.to_vec_i64()?;
        }
        Ok(emitted)
    }

    /// Restore one row's staged token output to the committed head captured
    /// when that row was admitted. The continuous-batch host calls this only
    /// after the current interpreter iteration returns, so the host never
    /// reaches into a cursor while that cursor is executing.
    pub(crate) fn restore_emitted_token_row(
        &mut self,
        runtime: &WorkflowRuntime,
        row: usize,
        committed_head: usize,
    ) -> anyhow::Result<()> {
        let output = runtime
            .plan
            .workflow
            .outputs
            .iter()
            .find(|(_, output)| output.role == onnx_genai_metadata::WorkflowOutputRole::Tokens)
            .map(|(name, _)| name)
            .context("continuous-batch rollback requires one tokens workflow output")?;
        let Some(row_output) = self
            .telemetry
            .row_outputs
            .get(output)
            .and_then(|rows| rows.get(row))
            .cloned()
        else {
            anyhow::ensure!(
                committed_head == 0,
                "cannot restore continuous output row {row} to committed head {committed_head}: \
                 the authored output has no row journal"
            );
            return Ok(());
        };
        if committed_head == 0 {
            self.values.remove(&row_output);
            return Ok(());
        }
        let mut tokens = self
            .values
            .get(&row_output)
            .with_context(|| {
                format!(
                    "cannot restore continuous output row {row}: journal value '{row_output}' \
                     is missing"
                )
            })?
            .to_vec_i64()
            .with_context(|| {
                format!(
                    "cannot restore continuous output row {row}: journal value '{row_output}' \
                     is not host int64"
                )
            })?;
        anyhow::ensure!(
            committed_head <= tokens.len(),
            "cannot restore continuous output row {row} to committed head {committed_head}: \
             journal contains only {} tokens",
            tokens.len()
        );
        tokens.truncate(committed_head);
        let committed_head = i64::try_from(committed_head)
            .context("continuous output committed head exceeds int64")?;
        self.values.insert(
            row_output,
            Value::from_slice_i64(&tokens, &[committed_head])?,
        );
        Ok(())
    }
}

/// A cursor gives the scheduler control only between complete decode-policy
/// pairs. Check that boundary structurally before setup can issue a decoder
/// forward pass, rather than discovering an unsuspendable host mid-turn.
pub(super) fn validate_per_token_suspend_boundaries(
    loop_node: &WorkflowNode,
    workflow: &onnx_genai_metadata::WorkflowSpec,
) -> Result<(), PerTokenCursorIneligible> {
    let WorkflowNode::Loop { setup, body, .. } = loop_node else {
        return Err(PerTokenCursorIneligible::new(
            "the root is not one generation loop",
        ));
    };
    if contains_decode_core_contract(setup, workflow) {
        return Err(PerTokenCursorIneligible::new(
            "loop setup contains a decode or token-policy step and cannot suspend before its first iteration",
        ));
    }
    let WorkflowNode::Sequence { nodes } = body.as_ref() else {
        return Err(PerTokenCursorIneligible::new(
            "the generation-loop body is not a flat decode-policy sequence",
        ));
    };

    let mut decoder_pending = false;
    for node in nodes {
        match node {
            WorkflowNode::Invoke { component, .. } => {
                let contract = workflow
                    .components
                    .get(component)
                    .and_then(|component| component.contract.as_ref())
                    .map(|contract| contract.id.as_str());
                match contract {
                    Some(onnx_genai_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT) => {
                        if decoder_pending {
                            return Err(PerTokenCursorIneligible::new(
                                "the generation loop issues another decoder step before its token policy",
                            ));
                        }
                        decoder_pending = true;
                    }
                    Some(onnx_genai_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT) => {
                        if !decoder_pending {
                            return Err(PerTokenCursorIneligible::new(
                                "the generation loop applies a token policy without a preceding decoder step",
                            ));
                        }
                        decoder_pending = false;
                    }
                    _ => {}
                }
            }
            WorkflowNode::Emit { .. } | WorkflowNode::Transfer { .. } => {}
            WorkflowNode::Sequence { .. }
            | WorkflowNode::Loop { .. }
            | WorkflowNode::Branch { .. }
            | WorkflowNode::ExecutionIsland { .. } => {
                return Err(PerTokenCursorIneligible::new(
                    "the generation-loop body has nested control flow between scheduler boundaries",
                ));
            }
        }
    }
    if decoder_pending {
        return Err(PerTokenCursorIneligible::new(
            "the generation-loop body ends with a decoder step whose token policy is deferred",
        ));
    }
    Ok(())
}

pub(super) fn contains_decode_core_contract(
    node: &WorkflowNode,
    workflow: &onnx_genai_metadata::WorkflowSpec,
) -> bool {
    match node {
        WorkflowNode::Sequence { nodes } => nodes
            .iter()
            .any(|node| contains_decode_core_contract(node, workflow)),
        WorkflowNode::Invoke { component, .. } => workflow
            .components
            .get(component)
            .and_then(|component| component.contract.as_ref())
            .is_some_and(|contract| {
                matches!(
                    contract.id.as_str(),
                    onnx_genai_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT
                        | onnx_genai_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT
                )
            }),
        WorkflowNode::Loop { setup, body, .. } => {
            contains_decode_core_contract(setup, workflow)
                || contains_decode_core_contract(body, workflow)
        }
        WorkflowNode::Branch { cases, default, .. } => {
            cases
                .values()
                .any(|case| contains_decode_core_contract(case, workflow))
                || default
                    .as_deref()
                    .is_some_and(|node| contains_decode_core_contract(node, workflow))
        }
        WorkflowNode::Emit { .. }
        | WorkflowNode::Transfer { .. }
        | WorkflowNode::ExecutionIsland { .. } => false,
    }
}

/// The one generation loop a compiled graph declares.
///
/// A package the per-token drive can advance is a generation loop and nothing
/// else: any node beside it would run once per pass, and a drive that advances
/// one iteration at a time has no pass to run it in. Saying so is what keeps
/// the prioritized path from quietly skipping a declared step.
pub(super) fn sole_generation_loop(graph: &WorkflowNode) -> anyhow::Result<&WorkflowNode> {
    match graph {
        WorkflowNode::Loop { .. } => Ok(graph),
        WorkflowNode::Sequence { nodes } => {
            let [only] = nodes.as_slice() else {
                anyhow::bail!(
                    "the per-token drive requires a workflow that is one generation loop; this \
                     one declares {} top-level steps, which a per-iteration drive has no pass to \
                     run",
                    nodes.len()
                )
            };
            sole_generation_loop(only)
        }
        other => anyhow::bail!(
            "the per-token drive requires a workflow that is one generation loop; found \
             {other:?}"
        ),
    }
}

pub(super) fn loop_plan(node: &WorkflowNode) -> anyhow::Result<WorkflowLoopPlan<'_>> {
    let WorkflowNode::Loop {
        setup,
        body,
        continue_when,
        max_iterations,
        termination,
        iteration,
        carried,
        ..
    } = node
    else {
        anyhow::bail!("expected a loop node");
    };
    Ok(WorkflowLoopPlan {
        setup,
        body,
        continue_when,
        max_iterations,
        termination,
        iteration,
        carried,
    })
}
