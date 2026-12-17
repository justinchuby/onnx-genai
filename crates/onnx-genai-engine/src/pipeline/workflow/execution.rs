//! Workflow node interpreter, controlled host, and transaction publication/abort helpers.

use super::*;

/// Adds request cancellation without taking execution or publication authority
/// away from an existing node host. The generic transaction remains the sole
/// owner of the commit/abort outcome.
pub(super) struct ControlledWorkflowHost<'a, 'b> {
    pub(super) inner: &'a mut Option<&'b mut dyn WorkflowNodeHost>,
    pub(super) control: &'a GenerationControl,
}

impl WorkflowNodeHost for ControlledWorkflowHost<'_, '_> {
    fn logprobs(&self) -> Option<Vec<crate::TokenLogprob>> {
        self.inner.as_deref().and_then(WorkflowNodeHost::logprobs)
    }

    fn generation_execution_coverage(&self) -> GenerationExecutionCoverage {
        self.inner.as_deref().map_or(
            GenerationExecutionCoverage::Unknown,
            WorkflowNodeHost::generation_execution_coverage,
        )
    }

    fn hosted_contracts(&self) -> &'static [&'static str] {
        self.inner
            .as_deref()
            .map_or(&[], WorkflowNodeHost::hosted_contracts)
    }

    fn hosts_invocation(
        &self,
        component: &str,
        inputs: &BTreeMap<String, String>,
        outputs: &BTreeMap<String, String>,
    ) -> bool {
        self.inner
            .as_deref()
            .is_some_and(|host| host.hosts_invocation(component, inputs, outputs))
    }

    fn validate_generation_tokens(
        &self,
        output: &str,
        tokens: &[crate::TokenId],
    ) -> anyhow::Result<()> {
        self.inner.as_deref().map_or(Ok(()), |host| {
            host.validate_generation_tokens(output, tokens)
        })
    }

    fn begin_turn(&mut self, turn: &TurnTransaction) -> anyhow::Result<()> {
        self.observe_boundary(GenerationBoundary::BeforeWorkflowNode)?;
        if let Some(host) = self.inner.as_deref_mut() {
            host.begin_turn(turn)?;
        }
        Ok(())
    }

    fn observe_boundary(&mut self, boundary: GenerationBoundary) -> anyhow::Result<()> {
        self.control.check(boundary)?;
        if let Some(host) = self.inner.as_deref_mut() {
            host.observe_boundary(boundary)?;
        }
        Ok(())
    }

    fn generation_finish_reason(&self) -> Option<crate::FinishReason> {
        self.inner
            .as_deref()
            .and_then(WorkflowNodeHost::generation_finish_reason)
    }
    fn set_generation_finish_reason(&mut self, reason: crate::FinishReason) {
        if let Some(host) = self.inner.as_deref_mut() {
            host.set_generation_finish_reason(reason);
        }
    }
    fn committed_tool_calls(&self) -> Vec<onnx_genai_metadata::ToolCall> {
        self.inner
            .as_deref()
            .map_or_else(Vec::new, WorkflowNodeHost::committed_tool_calls)
    }
    fn before_turn_commit(&mut self, turn: &TurnTransaction) -> anyhow::Result<()> {
        if let Some(host) = self.inner.as_deref_mut() {
            host.before_turn_commit(turn)?;
        }
        self.control.require_commit()
    }

    fn supports_provisional_output_publications(&self) -> bool {
        self.inner
            .as_deref()
            .is_some_and(WorkflowNodeHost::supports_provisional_output_publications)
    }

    fn publish_provisional_output_publications(
        &mut self,
        publications: &[WorkflowOutputPublication],
    ) -> anyhow::Result<()> {
        self.inner
            .as_deref_mut()
            .context("provisional workflow output requires its declared transport host")?
            .publish_provisional_output_publications(publications)
    }

    fn publish_transaction_outcome(
        &mut self,
        publication: &WorkflowOutputPublication,
    ) -> anyhow::Result<()> {
        if let Some(host) = self.inner.as_deref_mut() {
            host.publish_transaction_outcome(publication)?;
        }
        Ok(())
    }

    fn turn_committed(&mut self, outcome: TurnTransactionOutcome) {
        self.control.finish_commit();
        if let Some(host) = self.inner.as_deref_mut() {
            host.turn_committed(outcome);
        }
    }

    fn turn_aborted(&mut self, outcome: TurnTransactionOutcome) {
        self.control.abort_commit();
        if let Some(host) = self.inner.as_deref_mut() {
            host.turn_aborted(outcome);
        }
    }

    fn loop_host_outcome(&self) -> WorkflowLoopHostOutcome {
        self.inner.as_deref().map_or(
            WorkflowLoopHostOutcome::Continue,
            WorkflowNodeHost::loop_host_outcome,
        )
    }

    fn observe_staged_generation_tokens(
        &mut self,
        tokens: &[crate::TokenId],
    ) -> anyhow::Result<()> {
        if let Some(host) = self.inner.as_deref_mut() {
            host.observe_staged_generation_tokens(tokens)?;
        }
        Ok(())
    }

    fn execute_contract_node(&mut self, request: WorkflowNodeRequest<'_>) -> anyhow::Result<bool> {
        match self.inner.as_deref_mut() {
            Some(host) => host.execute_contract_node(request),
            None => Ok(false),
        }
    }
}

/// Move a journal's newly created provisional envelopes across a host boundary
/// without making the host a second output authority.
pub(super) fn publish_pending_provisional_publications(
    journal: &mut Option<OutputPublicationJournal>,
    host: &mut Option<&mut dyn WorkflowNodeHost>,
) -> anyhow::Result<()> {
    let Some(host) = host.as_deref_mut() else {
        return Ok(());
    };
    let Some(journal) = journal.as_mut() else {
        return Ok(());
    };
    let publications = journal.take_pending_provisionals()?;
    if publications.is_empty() {
        return Ok(());
    }
    host.publish_provisional_output_publications(&publications)
}

pub(super) fn abort_workflow_turn(
    journal: &mut Option<OutputPublicationJournal>,
    transaction: &mut TurnTransaction,
    reason: TurnAbortReason,
) -> anyhow::Result<TurnTransactionOutcome> {
    match journal.as_mut() {
        Some(journal) => journal.abort_outcome(transaction, reason),
        None => Ok(transaction.abort(reason)?),
    }
}

/// A terminal delivery failure cannot change the transaction decision already
/// made. Keep it diagnostic-only rather than accidentally reporting rollback.
pub(super) fn publish_terminal_transaction_outcome(
    host: &mut Option<&mut dyn WorkflowNodeHost>,
    outcome: &TurnTransactionOutcome,
) {
    let Some(host) = host.as_deref_mut() else {
        return;
    };
    publish_terminal_transaction_outcome_to_host(host, outcome);
}

pub(super) fn publish_terminal_transaction_outcome_to_host(
    host: &mut dyn WorkflowNodeHost,
    outcome: &TurnTransactionOutcome,
) {
    let publication = WorkflowOutputPublication::from_transaction_outcome(outcome);
    if let Err(error) = host.publish_transaction_outcome(&publication) {
        tracing::warn!(
            error = %error,
            "workflow transaction outcome delivery failed after its semantic decision"
        );
    }
}

/// Everything a host needs to advance one declared node.
///
/// `dead_code` is allowed only until the engine-side executors land: this
/// checkpoint defines the seam and the interpreter's dispatch, and the first
/// non-test implementor is the autoregressive-decode host in the next commit.
/// The allowance is scoped to this struct so it cannot hide anything else.
#[allow(dead_code)]
pub(crate) struct WorkflowNodeRequest<'a> {
    /// Contract id the component declares.
    pub(crate) contract: &'a str,
    /// Component name, for diagnostics only — never for dispatch.
    pub(crate) component: &'a str,
    /// Port name to SSA value, as the invocation bound them.
    pub(crate) inputs: &'a BTreeMap<String, String>,
    /// Port name to SSA value the host must define.
    pub(crate) outputs: &'a BTreeMap<String, String>,
    /// The invocation's value environment.
    pub(crate) values: &'a mut PipelineTensors,
    /// The ordinary S4 journal owned by the enclosing generic turn.
    pub(crate) execution: &'a mut super::execution_observation::WorkflowExecutionObservation,
    pub(crate) publication_journal: &'a mut Option<OutputPublicationJournal>,
}

impl WorkflowRuntime {
    // Recursive execution threads the explicit interpreter stores and telemetry.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_workflow_node(
        &self,
        node: &WorkflowNode,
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
    ) -> anyhow::Result<()> {
        if let Some(host) = host.as_deref_mut() {
            host.observe_boundary(GenerationBoundary::BeforeWorkflowNode)?;
        }
        match node {
            WorkflowNode::Sequence { nodes } => {
                for node in nodes {
                    self.run_workflow_node(
                        node,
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
                }
            }
            WorkflowNode::Invoke {
                component,
                inputs,
                outputs,
                ..
            } => {
                let stage_started = std::time::Instant::now();
                let mut component_span = onnx_genai_ort::profile::Span::new("workflow.component");
                if component_span.is_tracing() {
                    component_span.set_arg("component", component.clone());
                }
                telemetry.component_invocations += 1;
                let declaration = workflow
                    .components
                    .get(component)
                    .with_context(|| format!("workflow component '{component}' is undeclared"))?;
                match &declaration.implementation {
                    ComponentImplementation::Onnx { .. } | ComponentImplementation::Graph => {
                        // A component may declare *what step it is* alongside
                        // the graph that implements it. When this runtime holds
                        // a registered executor for that contract — a fused
                        // decode session owning paged KV and a captured graph,
                        // above all — it runs the declared step instead of
                        // invoking the artifact generically. Both run the same
                        // node; which executor does is answered by the
                        // contract, never by inspecting the package.
                        //
                        // The hosted executor is selected before generic ONNX
                        // resolution, but admission still validates every
                        // invocation-bound input before the executor can run.
                        let contract = declaration
                            .contract
                            .as_ref()
                            .map(|contract| contract.id.as_str());
                        let hosted_by_invocation = host
                            .as_deref()
                            .is_some_and(|host| host.hosts_invocation(component, inputs, outputs));
                        let hosted_by_contract = contract.is_some_and(|contract| {
                            host.as_deref()
                                .is_some_and(|host| host.hosted_contracts().contains(&contract))
                        });
                        if hosted_by_invocation || hosted_by_contract {
                            let host = host
                                .as_deref_mut()
                                .expect("a hosted invocation has a workflow host");
                            let prepared = prepare_hosted_component_batch_inputs(
                                component,
                                declaration,
                                inputs,
                                values,
                                workflow_request_count,
                            )?;
                            let mut component_symbols = prepared.symbols;
                            let request_count = prepared.request_count;
                            drop(prepared.resolved);
                            let handled = match host.execute_contract_node(WorkflowNodeRequest {
                                execution: &mut telemetry.execution,
                                contract: contract.unwrap_or(""),
                                component,
                                inputs,
                                outputs,
                                values,
                                publication_journal,
                            }) {
                                Ok(handled) => handled,
                                Err(error) => {
                                    clear_bound_component_outputs(outputs, values);
                                    return Err(error);
                                }
                            };
                            if !handled {
                                clear_bound_component_outputs(outputs, values);
                                let contract = contract.unwrap_or("<typed invocation>");
                                anyhow::bail!(
                                    "workflow component '{component}' declares contract \
                                     '{contract}', which the running host lists as implemented but \
                                     then declined to execute"
                                );
                            }
                            let produced =
                                take_bound_component_outputs(component, outputs, values, true)?;
                            let dynamic_output_axes = self
                                .plan
                                .fast_index
                                .component(component)
                                .map(|meta| &meta.dynamic_output_axes);
                            validate_and_publish_component_outputs(
                                component,
                                declaration,
                                inputs,
                                outputs,
                                produced,
                                values,
                                &mut component_symbols,
                                &EMPTY_SYMBOL_SET,
                                dynamic_output_axes,
                                request_count,
                            )?;
                            if let Some(contract) = contract {
                                self.record_contract_execution(contract);
                            }
                            telemetry
                                .record_stage_ref(component, stage_started.elapsed().as_nanos());
                            return Ok(());
                        }
                        let (
                            selected_component,
                            selected_declaration,
                            selected_inputs,
                            selected_outputs,
                        ) = resolve_component_invocation(
                            workflow,
                            component,
                            declaration,
                            inputs,
                            outputs,
                            component_overrides,
                        )?;
                        // Fixed-capacity groups scatter to positions carried in
                        // data. Bounds-check them here, while an illegal write
                        // is still a diagnosable error rather than corruption.
                        if self
                            .plan
                            .fast_index
                            .component_has_indexed_scatter(selected_component)
                        {
                            self.enforce_fixed_capacity_writes(
                                workflow,
                                selected_component,
                                &selected_inputs,
                                values,
                            )?;
                        }
                        // Component dimensions are invocation-local. A decoder, for example, may
                        // bind `sequence` to the prompt length in setup and to one in the loop.
                        // Inputs and ordinary outputs unify strictly within the invocation; only
                        // the specific `(port, axis)` pairs carrying `Growing`/`Bounded` state
                        // recurrence (`dynamic_output_axes`) may advance across the component
                        // boundary while still unifying with sibling successor outputs.
                        let component_dynamic_symbols = &*EMPTY_SYMBOL_SET;
                        let component_meta = self.plan.fast_index.component(selected_component);
                        let dynamic_output_axes =
                            component_meta.map(|meta| &meta.dynamic_output_axes);
                        let prepared = prepare_component_batch_inputs(
                            selected_component,
                            selected_declaration,
                            &selected_inputs,
                            values,
                            workflow_request_count,
                        )?;
                        let resolved = prepared.resolved;
                        let mut component_symbols = prepared.symbols;
                        let request_count = prepared.request_count;
                        // Concrete output shapes known from the bound input
                        // symbols, so the native CUDA seam can keep resolvable
                        // outputs (a recurring/state tensor in particular)
                        // device-resident. The ORT path ignores this, so skip
                        // allocating the map when not on the native backend.
                        let component_output_shapes =
                            if matches!(self.plan.decode_backend, EngineDecodeBackend::Native) {
                                let precomputed_companions =
                                    component_meta.map(|meta| &meta.output_ownership_companions);
                                resolve_component_output_shapes(
                                    selected_declaration,
                                    &selected_outputs,
                                    &component_symbols,
                                    component_dynamic_symbols,
                                    precomputed_companions,
                                    dynamic_output_axes,
                                )
                            } else {
                                std::collections::BTreeMap::new()
                            };
                        let observation = telemetry.execution.provider(
                            workflow,
                            (component, selected_component),
                            selected_declaration,
                            &resolved,
                            &selected_inputs,
                            values,
                        );
                        telemetry
                            .execution
                            .invalidate(selected_outputs.values().map(String::as_str));
                        let produced = self.invoke_onnx_component(
                            workflow,
                            component,
                            selected_component,
                            selected_declaration,
                            &component_symbols,
                            &resolved,
                            &selected_outputs,
                            &component_output_shapes,
                            Some(&observation),
                            telemetry.private_host_workspace,
                        )?;
                        telemetry.execution.publish_provider_outputs(
                            &observation,
                            selected_declaration,
                            &selected_outputs,
                            workflow,
                            selected_component,
                        );
                        drop(resolved);
                        validate_and_publish_component_outputs(
                            selected_component,
                            selected_declaration,
                            &selected_inputs,
                            &selected_outputs,
                            produced,
                            values,
                            &mut component_symbols,
                            component_dynamic_symbols,
                            dynamic_output_axes,
                            request_count,
                        )?;
                    }
                    ComponentImplementation::Binding => {
                        // A binding says "a step happens here and the runtime
                        // implements it". When it names a contract, the host is
                        // the implementation; the interpreter still owns the
                        // loop around it.
                        let prepared = if declaration.contract.is_some() && host.is_some() {
                            prepare_hosted_component_batch_inputs(
                                component,
                                declaration,
                                inputs,
                                values,
                                workflow_request_count,
                            )?
                        } else {
                            prepare_component_batch_inputs(
                                component,
                                declaration,
                                inputs,
                                values,
                                workflow_request_count,
                            )?
                        };
                        let mut component_symbols = prepared.symbols;
                        let request_count = prepared.request_count;
                        drop(prepared.resolved);
                        let contract = declaration.contract.as_ref().map(|c| c.id.as_str());
                        let handled = match (contract, host.as_deref_mut()) {
                            (Some(contract), Some(host)) => {
                                let handled =
                                    match host.execute_contract_node(WorkflowNodeRequest {
                                        execution: &mut telemetry.execution,
                                        contract,
                                        component,
                                        inputs,
                                        outputs,
                                        values,
                                        publication_journal,
                                    }) {
                                        Ok(handled) => handled,
                                        Err(error) => {
                                            clear_bound_component_outputs(outputs, values);
                                            return Err(error);
                                        }
                                    };
                                if handled {
                                    self.record_contract_execution(contract);
                                }
                                handled
                            }
                            _ => false,
                        };
                        if !handled {
                            // A contract nobody implements must fail, not fall
                            // through to a port copy that would define the
                            // outputs with the wrong tensors and let a declared
                            // step silently not happen.
                            if let Some(contract) = contract {
                                clear_bound_component_outputs(outputs, values);
                                // Two different problems, and an operator can act
                                // on only one of them: a contract this build has
                                // no executor for is a package/runtime version
                                // mismatch, while a registered contract that went
                                // unhandled means the host reached this step
                                // without the resources to run it.
                                if runtime_contract_registry().contains(contract) {
                                    anyhow::bail!(
                                        "workflow component '{component}' declares contract \
                                         '{contract}', which this runtime implements but no \
                                         executor was available for this request"
                                    );
                                }
                                anyhow::bail!(
                                    "workflow component '{component}' declares contract \
                                     '{contract}', which no runtime executor implements"
                                );
                            }
                            let mut produced = Vec::with_capacity(outputs.len());
                            for port in outputs.keys() {
                                let source = inputs.get(port).with_context(|| {
                                    format!(
                                        "binding component '{component}' output '{port}' requires \
                                         an input with the same port name"
                                    )
                                })?;
                                let tensor = values.get(source).with_context(|| {
                                    format!("binding source value '{source}' is unavailable")
                                })?;
                                produced.push((port.clone(), clone_value(tensor)?));
                                if let Some(destination) = outputs.get(port) {
                                    telemetry.execution.alias(source, destination);
                                }
                            }
                            validate_and_publish_component_outputs(
                                component,
                                declaration,
                                inputs,
                                outputs,
                                produced,
                                values,
                                &mut component_symbols,
                                &EMPTY_SYMBOL_SET,
                                None,
                                request_count,
                            )?;
                        } else {
                            let produced =
                                take_bound_component_outputs(component, outputs, values, true)?;
                            let dynamic_output_axes = self
                                .plan
                                .fast_index
                                .component(component)
                                .map(|meta| &meta.dynamic_output_axes);
                            validate_and_publish_component_outputs(
                                component,
                                declaration,
                                inputs,
                                outputs,
                                produced,
                                values,
                                &mut component_symbols,
                                &EMPTY_SYMBOL_SET,
                                dynamic_output_axes,
                                request_count,
                            )?;
                        }
                    }
                    ComponentImplementation::Adapter { abi, version, .. } => {
                        for value in inputs.values() {
                            self.materialize_workflow_value(values, value)?;
                        }
                        let prepared = prepare_component_batch_inputs(
                            component,
                            declaration,
                            inputs,
                            values,
                            workflow_request_count,
                        )?;
                        let mut component_symbols = prepared.symbols;
                        let request_count = prepared.request_count;
                        drop(prepared.resolved);
                        if let Some(execute) =
                            workflow_adapter_registry().get(&(abi.as_str(), version.as_str()))
                        {
                            if let Err(error) = execute(
                                self,
                                component,
                                inputs,
                                outputs,
                                declaration,
                                values,
                                symbols,
                                &mut component_symbols,
                            ) {
                                clear_bound_component_outputs(outputs, values);
                                return Err(error);
                            }
                            let produced =
                                take_bound_component_outputs(component, outputs, values, false)?;
                            validate_and_publish_component_outputs(
                                component,
                                declaration,
                                inputs,
                                outputs,
                                produced,
                                values,
                                &mut component_symbols,
                                &EMPTY_SYMBOL_SET,
                                None,
                                request_count,
                            )?;
                        } else {
                            anyhow::bail!(
                                "workflow adapter '{component}' requires unsupported ABI \
                                 {abi}@{version}"
                            );
                        }
                    }
                }
                let elapsed = stage_started.elapsed().as_nanos();
                if let Some(meta) = self.plan.fast_index.component(component) {
                    telemetry.record_stage_ref(&meta.stage_key, elapsed);
                } else {
                    telemetry.record_stage(format!("component:{component}"), elapsed);
                }
            }
            WorkflowNode::Loop {
                setup,
                body,
                continue_when,
                max_iterations,
                termination,
                iteration,
                carried,
                effects: _,
            } => {
                let plan = WorkflowLoopPlan {
                    setup,
                    body,
                    continue_when,
                    max_iterations,
                    termination,
                    iteration,
                    carried,
                };
                let limit = self.begin_workflow_loop(
                    &plan,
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
                if let Some(host) = host.as_deref_mut() {
                    host.observe_boundary(GenerationBoundary::AfterLoopSetup)?;
                }
                for index in 0..limit {
                    if !self.advance_workflow_loop(
                        &plan,
                        workflow,
                        index,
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
                    )? {
                        break;
                    }
                }
                end_workflow_loop(&plan, values);
            }
            WorkflowNode::Branch {
                predicate,
                cases,
                default,
                outputs,
                effects: _,
            } => {
                self.materialize_workflow_value(values, predicate)?;
                let key = workflow_scalar_key(values, predicate)?;
                let (selected, is_default) = if let Some(case) = cases.get(&key) {
                    (case, false)
                } else if let Some(default) = default {
                    (default.as_ref(), true)
                } else {
                    anyhow::bail!("workflow branch has no case '{key}' and no default");
                };
                // Fast path: a no-op branch arm (for example the false side of a
                // streaming-window trigger) needs zero device->host transfers and
                // zero full-map KV-cache clones, while still observing the
                // branch-join checkpoint.
                if matches!(selected, WorkflowNode::Sequence { nodes } if nodes.is_empty()) {
                    if !outputs.is_empty() {
                        let mut updates = Vec::with_capacity(outputs.len());
                        for (output, phi) in outputs {
                            let source = if is_default {
                                phi.default.as_deref()
                            } else {
                                phi.cases.get(&key).map(String::as_str)
                            }
                            .with_context(|| {
                                format!(
                                    "workflow branch output '{output}' has no binding for case '{key}'"
                                )
                            })?;
                            let tensor = values.get(source).with_context(|| {
                                format!(
                                    "workflow branch output '{output}' source '{source}' is unavailable"
                                )
                            })?;
                            updates.push((output, source, clone_value(tensor)?));
                        }
                        for (output, source, tensor) in updates {
                            telemetry.execution.alias(source, output);
                            upsert_tensor_value(values, output, tensor);
                        }
                    }
                    if let Some(host) = host.as_deref_mut() {
                        host.observe_boundary(GenerationBoundary::AfterBranch)?;
                    }
                    return Ok(());
                }
                let mut branch_values = if host.is_none()
                    || !branch_contains_hosted_invoke(selected, workflow)
                {
                    let mut live_ins = std::collections::HashSet::new();
                    collect_node_live_ins(selected, workflow, component_overrides, &mut live_ins);
                    for output in workflow_emitted_outputs(selected) {
                        if let Some(rows) = telemetry.row_outputs.get(&output) {
                            for row_output in rows {
                                live_ins.insert(row_output.clone());
                            }
                        }
                        live_ins.insert(output);
                    }
                    for phi in outputs.values() {
                        let source = if is_default {
                            phi.default.as_deref()
                        } else {
                            phi.cases.get(&key).map(String::as_str)
                        };
                        if let Some(source) = source {
                            live_ins.insert(source.to_string());
                        }
                    }
                    let mut device_values = Vec::new();
                    for name in &live_ins {
                        if let Some(value) = values.get(name)
                            && !value.is_host_resident()?
                        {
                            device_values.push(name.clone());
                        }
                    }
                    for name in device_values {
                        self.materialize_workflow_value(values, &name)?;
                    }
                    let mut scoped = PipelineTensors::with_capacity(live_ins.len());
                    for name in live_ins {
                        if let Some(value) = values.get(&name) {
                            scoped.insert(name, clone_value(value)?);
                        }
                    }
                    scoped
                } else {
                    let mut device_values = Vec::new();
                    for (name, value) in values.iter() {
                        if !value.is_host_resident()? {
                            device_values.push(name.clone());
                        }
                    }
                    for name in device_values {
                        self.materialize_workflow_value(values, &name)?;
                    }
                    clone_pipeline_tensors(values)?
                };
                let mut branch_state_refs = final_state_refs.clone();
                let emit_counts_before = emit_counts.clone();
                self.run_workflow_node(
                    selected,
                    workflow,
                    &mut branch_values,
                    symbols,
                    dynamic_symbols,
                    workflow_request_count,
                    emit_counts,
                    &mut branch_state_refs,
                    component_overrides,
                    publication_journal,
                    telemetry,
                    host,
                )?;

                // Emits are explicit side effects at the package boundary, so selected-branch
                // output values and event records survive even though ordinary case SSA does not.
                for output in workflow_emitted_outputs(selected) {
                    if let Some(value) = branch_values.get(&output) {
                        values.insert(output.clone(), clone_value(value)?);
                    }
                    if let Some(rows) = telemetry.row_outputs.get(&output) {
                        for row_output in rows {
                            if let Some(value) = branch_values.get(row_output) {
                                values.insert(row_output.clone(), clone_value(value)?);
                            }
                            let start = emit_counts_before
                                .get(row_output)
                                .copied()
                                .unwrap_or_default();
                            let end = emit_counts.get(row_output).copied().unwrap_or_default();
                            for index in start..end {
                                let event = format!("{row_output}.{index}");
                                if let Some(value) = branch_values.get(&event) {
                                    values.insert(event, clone_value(value)?);
                                }
                            }
                        }
                    }
                    let start = emit_counts_before.get(&output).copied().unwrap_or_default();
                    let end = emit_counts.get(&output).copied().unwrap_or_default();
                    for index in start..end {
                        let event = format!("{output}.{index}");
                        if let Some(value) = branch_values.get(&event) {
                            values.insert(event, clone_value(value)?);
                        }
                    }
                }

                let mut phi_sources: Vec<(&String, &str)> = Vec::with_capacity(outputs.len());
                let mut source_uses: HashMap<&str, usize> = HashMap::with_capacity(outputs.len());
                for (output, phi) in outputs {
                    let source = if is_default {
                        phi.default.as_deref().with_context(|| {
                            format!("workflow branch output '{output}' has no default value")
                        })?
                    } else {
                        phi.cases.get(&key).map(String::as_str).with_context(|| {
                            format!(
                                "workflow branch output '{output}' has no value for case '{key}'"
                            )
                        })?
                    };
                    *source_uses.entry(source).or_default() += 1;
                    phi_sources.push((output, source));
                }
                for (output, source) in phi_sources {
                    let remaining = source_uses.get_mut(source).expect("counted above");
                    *remaining -= 1;
                    let moved = if *remaining == 0 {
                        branch_values.remove(source).with_context(|| {
                            format!(
                                "workflow branch output '{output}' selected unavailable value \
                                 '{source}'"
                            )
                        })?
                    } else {
                        let value = branch_values.get(source).with_context(|| {
                            format!(
                                "workflow branch output '{output}' selected unavailable value \
                                 '{source}'"
                            )
                        })?;
                        clone_value(value)?
                    };
                    values.insert(output.clone(), moved);
                    telemetry.execution.alias(source, output);
                    for (cell, state_ref) in &branch_state_refs {
                        if state_ref == source {
                            final_state_refs.insert(cell.clone(), output.clone());
                        }
                    }
                }
                if let Some(host) = host.as_deref_mut() {
                    host.observe_boundary(GenerationBoundary::AfterBranch)?;
                }
            }
            WorkflowNode::Emit {
                value,
                when,
                valid_length,
                output,
                stream,
                mode,
                axis,
                ..
            } => {
                let emit_started = std::time::Instant::now();
                if let Some(journal) = publication_journal.as_ref() {
                    journal
                        .validate_emit(output, stream.as_deref(), mode)
                        .with_context(|| {
                            format!(
                                "workflow emit {mode:?} at output '{output}' cannot enter its \
                             declared output protocol"
                            )
                        })?;
                }
                if matches!(mode, WorkflowEmitMode::Retract | WorkflowEmitMode::Finalize) {
                    anyhow::ensure!(
                        value.is_empty(),
                        "workflow emit {mode:?} at output '{output}' stream '{}' names value \
                         '{value}', but this operation is payloadless; remove the value before \
                         execution",
                        stream.as_deref().unwrap_or(output)
                    );
                    if let Some(journal) = publication_journal.as_mut() {
                        journal
                            .publish(output, stream.as_deref(), mode, None)
                            .with_context(|| {
                                format!(
                                    "workflow emit {mode:?} at output '{output}' cannot publish \
                                     its typed revision envelope"
                                )
                            })?;
                    }
                    publish_pending_provisional_publications(publication_journal, host)?;
                    telemetry.emit_events += 1;
                    telemetry.record_output_publication(output);
                    telemetry.record_stage("emit", emit_started.elapsed().as_nanos());
                    return Ok(());
                }
                if let Some(when) = when {
                    self.materialize_workflow_value(values, when)?;
                }
                if let Some(valid_length) = valid_length {
                    self.materialize_workflow_value(values, valid_length)?;
                }
                let tensor = {
                    let source = values
                        .get(value)
                        .with_context(|| format!("workflow emit value '{value}' is unavailable"))?;
                    let is_final_state_writer = self.plan.fast_index.is_final_state_writer(value);
                    if source.is_host_resident()?
                        && self.plan.movable_emit_values.contains(value)
                        && !is_final_state_writer
                    {
                        values.remove(value).with_context(|| {
                            format!("workflow emit value '{value}' is unavailable")
                        })?
                    } else {
                        self.materialize_workflow_value_copy(source)?
                    }
                };
                let output_contract = workflow.outputs.get(output).with_context(|| {
                    format!("workflow emit references undeclared output '{output}'")
                })?;
                let observe_generation_tokens = output_contract.role == WorkflowOutputRole::Tokens
                    && telemetry
                        .generation_output
                        .as_ref()
                        .is_none_or(|generation| generation.name == *output);
                let guards = when
                    .as_deref()
                    .map(|guard| workflow_bool_rows(values, guard))
                    .transpose()?;
                let lengths = valid_length
                    .as_deref()
                    .map(|length| workflow_usize_rows(values, length))
                    .transpose()?;
                // Row-wise emission is derived from structure, never from
                // serialized row identities: an output is row-wise when some
                // emit into it is ragged, and the declared request axis says
                // which axis the rows lie on. A dense request-aligned output
                // with no ragged emit is still emitted as one tensor.
                if self.plan.row_wise_outputs.contains(output)
                    && output_contract
                        .contract
                        .batch_layout
                        .request_axis()
                        .is_some()
                {
                    let staged_generation_tokens = emit_workflow_rows_with_publications(
                        values,
                        &tensor,
                        value,
                        output,
                        &output_contract.contract,
                        mode,
                        guards.as_deref(),
                        lengths.as_deref(),
                        *axis,
                        emit_counts,
                        stream.as_deref(),
                        publication_journal,
                        telemetry,
                        symbols,
                        dynamic_symbols,
                        observe_generation_tokens,
                    )?;
                    publish_pending_provisional_publications(publication_journal, host)?;
                    if let Some(host) = host.as_deref_mut() {
                        for tokens in staged_generation_tokens {
                            host.observe_staged_generation_tokens(&tokens)?;
                        }
                    }
                    telemetry.record_stage("emit", emit_started.elapsed().as_nanos());
                    return Ok(());
                }
                if guards
                    .as_ref()
                    .is_some_and(|guards| !guards.first().copied().unwrap_or(false))
                {
                    telemetry.record_stage("emit", emit_started.elapsed().as_nanos());
                    return Ok(());
                }
                let emitted = if let Some(valid_length) = valid_length {
                    let length = lengths
                        .as_ref()
                        .and_then(|lengths| lengths.first())
                        .copied()
                        .with_context(|| {
                            format!("workflow emit valid_length '{valid_length}' is invalid")
                        })?;
                    slice_workflow_prefix(&tensor, length, *axis)?
                } else {
                    tensor
                };
                if let Some(started) = telemetry.started {
                    let emitted_at = started.elapsed().as_nanos();
                    telemetry.first_emit_ns.get_or_insert(emitted_at);
                    telemetry.emit_timestamps_ns.push(emitted_at);
                }
                telemetry.emit_events += 1;
                telemetry.emitted_elements += emitted.numel() as u64;
                telemetry.record_output_publication(output);
                let validation_contract =
                    if valid_length.is_some() || matches!(mode, WorkflowEmitMode::Append) {
                        emit_chunk_contract(&output_contract.contract, &emitted, *axis)?
                    } else {
                        output_contract.contract.clone()
                    };
                validate_workflow_value(
                    value,
                    &emitted,
                    &validation_contract,
                    symbols,
                    dynamic_symbols,
                )?;
                if let Some(generation) = telemetry
                    .generation_output
                    .as_mut()
                    .filter(|generation| generation.name == *output)
                {
                    generation.validate_chunk(None, &emitted, values.get(output), mode, *axis)?;
                }
                if let Some(journal) = publication_journal.as_mut() {
                    journal
                        .publish(
                            output,
                            stream.as_deref(),
                            mode,
                            Some(clone_value(&emitted)?),
                        )
                        .with_context(|| {
                            format!(
                                "workflow emit {mode:?} at output '{output}' cannot publish its \
                                 output envelope"
                            )
                        })?;
                }
                publish_pending_provisional_publications(publication_journal, host)?;
                let staged_generation_tokens = observe_generation_tokens
                    .then(|| {
                        emitted
                            .to_vec_i64()?
                            .into_iter()
                            .map(|token| {
                                u32::try_from(token)
                                    .context("the workflow emitted a token outside uint32")
                            })
                            .collect::<anyhow::Result<Vec<_>>>()
                    })
                    .transpose()?;
                match mode {
                    WorkflowEmitMode::Replace => {
                        values.insert(output.clone(), emitted);
                    }
                    WorkflowEmitMode::Append => {
                        let appended = retain_append_value(
                            values.get(output),
                            emitted,
                            *axis,
                            publication_journal
                                .as_ref()
                                .is_some_and(|journal| journal.is_partition_output(output)),
                        )?;
                        values.insert(output.clone(), appended);
                    }
                    WorkflowEmitMode::Event => {
                        let index = emit_counts.entry(output.clone()).or_default();
                        values.insert(format!("{output}.{index}"), clone_value(&emitted)?);
                        *index += 1;
                        values.insert(output.clone(), emitted);
                    }
                    WorkflowEmitMode::Retract | WorkflowEmitMode::Finalize => {
                        unreachable!("control publication returned before reading a payload")
                    }
                }
                if let Some(tokens) = staged_generation_tokens
                    && let Some(host) = host.as_deref_mut()
                {
                    host.observe_staged_generation_tokens(&tokens)?;
                }
                telemetry.record_stage("emit", emit_started.elapsed().as_nanos());
            }
            WorkflowNode::Transfer {
                input,
                output,
                device,
            } => {
                if *device != DeviceKind::Cpu {
                    anyhow::bail!(
                        "workflow transfer to {device:?} requires a device allocator contract"
                    );
                }
                let tensor = values
                    .get(input)
                    .with_context(|| format!("workflow transfer value '{input}' is unavailable"))?;
                values.insert(output.clone(), clone_value(tensor)?);
                telemetry.execution.alias(input, output);
            }
            WorkflowNode::ExecutionIsland { id } => {
                let stage_started = std::time::Instant::now();
                let island = self.backend.execution_islands.get(*id).with_context(|| {
                    format!("workflow references unknown execution island {id}")
                })?;
                if island.uses_override(component_overrides) {
                    self.run_workflow_node(
                        island.fallback(),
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
                    return Ok(());
                }
                // Fusing components into one session does not make their writes
                // safe. The island's fallback still carries the original
                // bindings, so the same bounds check applies to the fused form.
                if self.plan.fast_index.has_indexed_scatter() {
                    let fused = island.fallback();
                    for (component, inputs) in invoke_bindings(fused) {
                        if self
                            .plan
                            .fast_index
                            .component_has_indexed_scatter(component)
                        {
                            self.enforce_fixed_capacity_writes(
                                workflow, component, inputs, values,
                            )?;
                        }
                    }
                }
                telemetry.component_invocations += island.component_count() as u64;
                tracing::debug!(
                    island = id,
                    components = island.component_count(),
                    "workflow execution island has no proved decoder observation ABI; metrics remain uncovered"
                );
                telemetry.execution.clear_provenance();
                let active = super::execution_observation::ProviderObservation::Unknown.start();
                island.run(values, component_overrides)?;
                active.completed();
                telemetry.record_stage(format!("island:{id}"), stage_started.elapsed().as_nanos());
            }
        }
        Ok(())
    }

    /// Enforce a fixed-capacity state group's write contract before the graph runs.
    ///
    /// An `indexed_scatter` group writes to positions carried in data, so the
    /// graph itself cannot be trusted to stay inside its buffer: an out-of-range
    /// destination is a silent out-of-bounds write on most execution providers,
    /// not an error. The declaration exists precisely so the runtime can check
    /// the writes it is about to perform, and it must do so before the invoke,
    /// not after.
    ///
    /// This does not allocate, place, or size anything. Capacity is read from
    /// the graph-visible value the package declared; the buffers are whatever
    /// the caller already bound.
    fn enforce_fixed_capacity_writes(
        &self,
        workflow: &WorkflowSpec,
        component: &str,
        inputs: &BTreeMap<String, String>,
        values: &mut PipelineTensors,
    ) -> anyhow::Result<()> {
        let Some(serving) = workflow.serving.as_ref() else {
            return Ok(());
        };
        for (group_name, group) in &serving.state_service.groups {
            let Some(onnx_genai_metadata::StateUpdate::IndexedScatter {
                capacity,
                write_indices_ports,
                ..
            }) = &group.update
            else {
                continue;
            };
            let Some(port) = write_indices_ports.get(component) else {
                continue;
            };
            let Some(destinations) = inputs.get(port) else {
                continue;
            };

            self.materialize_workflow_value(values, capacity)?;
            let capacity_rows = workflow_scalar_usize(values, capacity).with_context(|| {
                format!("state service group '{group_name}' capacity '{capacity}'")
            })?;
            anyhow::ensure!(
                capacity_rows > 0,
                "state service group '{group_name}' declares capacity '{capacity}' = 0, so no \
                 write destination is legal"
            );
            let axis = group.sequence_axis.with_context(|| {
                format!(
                    "state service group '{group_name}' uses indexed_scatter without a \
                     sequence_axis"
                )
            })?;

            // The buffers must actually be the size the destinations were
            // computed against. A capacity that disagrees with the bound tensor
            // means either the declaration or the caller is wrong, and guessing
            // which would turn a detectable mismatch into a memory error.
            for (cell_name, alias) in group.ports.get(component).into_iter().flatten() {
                let Some(value_name) = inputs.get(&alias.input) else {
                    continue;
                };
                let Some(tensor) = values.get(value_name) else {
                    continue;
                };
                let shape = tensor.shape();
                let Some(extent) = shape
                    .get(axis)
                    .and_then(|extent| usize::try_from(*extent).ok())
                else {
                    anyhow::bail!(
                        "state service group '{group_name}' declares sequence_axis {axis} but \
                         state '{cell_name}' value '{value_name}' has shape {shape:?}"
                    );
                };
                anyhow::ensure!(
                    extent == capacity_rows,
                    "state service group '{group_name}' state '{cell_name}' value '{value_name}' \
                     has extent {extent} along sequence_axis {axis}, but the group declares a \
                     fixed capacity of {capacity_rows}"
                );
            }

            self.materialize_workflow_value(values, destinations)?;
            let destination_rows = values
                .get(destinations)
                .with_context(|| {
                    format!(
                        "state service group '{group_name}' write destinations '{destinations}' \
                         are unavailable"
                    )
                })?
                .to_vec_i64()
                .with_context(|| {
                    format!(
                        "state service group '{group_name}' write destinations '{destinations}' \
                         must be an integer vector"
                    )
                })?;
            for (row, destination) in destination_rows.iter().enumerate() {
                anyhow::ensure!(
                    *destination >= 0 && (*destination as u128) < capacity_rows as u128,
                    "state service group '{group_name}' would write row {row} to position \
                     {destination}, outside its capacity of {capacity_rows}"
                );
            }

            // The valid prefix is what downstream reads mask against, so a
            // length past the buffer exposes uninitialized slots as if they
            // were history.
            if let Some(lengths) = group
                .logical_lengths
                .as_deref()
                .filter(|lengths| values.contains_key(*lengths))
            {
                self.materialize_workflow_value(values, lengths)?;
                let logical = values
                    .get(lengths)
                    .with_context(|| {
                        format!(
                            "state service group '{group_name}' logical_lengths '{lengths}' \
                             are unavailable"
                        )
                    })?
                    .to_vec_i64()
                    .with_context(|| {
                        format!(
                            "state service group '{group_name}' logical_lengths '{lengths}' \
                             must be an integer vector"
                        )
                    })?;
                for (row, length) in logical.iter().enumerate() {
                    anyhow::ensure!(
                        *length >= 0 && (*length as u128) <= capacity_rows as u128,
                        "state service group '{group_name}' declares row {row} valid to \
                         length {length}, beyond its capacity of {capacity_rows}"
                    );
                }
                anyhow::ensure!(
                    logical.len() == destination_rows.len(),
                    "state service group '{group_name}' has {} logical lengths but {} write \
                     destinations; every row writes on every step",
                    logical.len(),
                    destination_rows.len()
                );
            }
        }
        Ok(())
    }

    /// Invoke one declared ONNX component with caller-supplied port values.
    ///
    /// This is the same execution seam a `WorkflowNode::Invoke` uses — port
    /// contract validation, symbol binding, resolvable output shapes, and
    /// [`Self::invoke_onnx_component`] — exposed for interpreter constructs
    /// that drive a component outside the SSA step list, such as the chained
    /// speculative proposal loop (`pipeline::speculative`). Keeping them on one
    /// seam is what makes those constructs backend-neutral: ORT and native both
    /// run through the identical path, with no second "invoke a component"
    /// implementation to keep in sync.
    ///
    /// `symbol_hints` binds shape symbols the caller has already proven for
    /// this component but that none of the inputs it is binding carry — a
    /// vocabulary an output declares and no input mentions, above all. Without
    /// them such an output has no resolvable shape, so no device buffer can be
    /// sized for it and the run has to hand it back through host memory: a
    /// per-invocation download of the very tensor the caller then wants scored
    /// on the device.
    ///
    /// A hint only ever *adds* resolution; it cannot change a shape the inputs
    /// already determine, because a symbol an input carries is re-bound from
    /// that input's actual extent and a disagreement is a validation error.
    /// And a hint that is simply wrong fails closed rather than corrupting
    /// data: an output binding is sized from the resolved shape and the session
    /// requires it to equal the kernel's own output shape exactly, so a
    /// mis-sized buffer is a run error naming both shapes, never a short read.
    pub(crate) fn invoke_component_values(
        &self,
        component: &str,
        inputs: &[(&str, &Value)],
        outputs: &std::collections::BTreeMap<String, String>,
        symbol_hints: &HashMap<String, i64>,
        expected_requests: usize,
    ) -> anyhow::Result<Vec<(String, Value)>> {
        let workflow = &self.plan.workflow;
        let declaration = workflow
            .components
            .get(component)
            .with_context(|| format!("workflow component '{component}' is undeclared"))?;
        anyhow::ensure!(
            matches!(
                declaration.implementation,
                ComponentImplementation::Onnx { .. } | ComponentImplementation::Graph
            ),
            "workflow component '{component}' is not an ONNX component"
        );
        let mut component_symbols = symbol_hints.clone();
        let component_dynamic_symbols = &*EMPTY_SYMBOL_SET;
        for (port, value) in inputs {
            if let Some(contract) = declaration.ports.inputs.get(*port) {
                validate_workflow_value(
                    port,
                    value,
                    contract,
                    &mut component_symbols,
                    component_dynamic_symbols,
                )?;
            }
        }
        let request_count = super::batching::validate_workflow_component_batch_before_enqueue(
            component,
            declaration,
            inputs,
            &component_symbols,
            expected_requests,
            false,
        )?;
        let output_shapes = if matches!(self.plan.decode_backend, EngineDecodeBackend::Native) {
            let component_meta = self.plan.fast_index.component(component);
            let precomputed_companions =
                component_meta.map(|meta| &meta.output_ownership_companions);
            let dynamic_output_axes = component_meta.map(|meta| &meta.dynamic_output_axes);
            resolve_component_output_shapes(
                declaration,
                outputs,
                &component_symbols,
                component_dynamic_symbols,
                precomputed_companions,
                dynamic_output_axes,
            )
        } else {
            std::collections::BTreeMap::new()
        };
        let produced = self.invoke_onnx_component(
            workflow,
            component,
            component,
            declaration,
            &component_symbols,
            inputs,
            outputs,
            &output_shapes,
            None,
            false,
        )?;
        for (port, tensor) in &produced {
            if let Some(contract) = declaration.ports.outputs.get(port) {
                validate_workflow_value(
                    port,
                    tensor,
                    contract,
                    &mut component_symbols,
                    component_dynamic_symbols,
                )?;
            }
        }
        let output_values = produced
            .iter()
            .map(|(port, value)| (port.as_str(), value))
            .collect::<Vec<_>>();
        super::batching::validate_component_outputs_before_publish(
            component,
            declaration,
            inputs,
            &output_values,
            request_count,
        )?;
        Ok(produced)
    }

    /// Backend-neutral execution seam for a declared ONNX component.
    ///
    /// The interpreter is universal over workflows; this is the one place it is
    /// universal over *backends*. It threads `onnx_genai_model_io::Value` either way
    /// — the ORT branch runs the loaded `Session` (preserving the CUDA-graph /
    /// `IoBinding` stable-island fast path), and the native branch runs the
    /// pure-Rust `InferenceSession` through the `Value ⇄ Tensor` bridge. No
    /// silent fallback: a Native request that reaches here is honored natively
    /// or fails with an actionable error (Rule 4). See
    /// `docs/architecture/NATIVE_WORKFLOW_BACKEND.md`.
    #[allow(clippy::too_many_arguments)]
    fn invoke_onnx_component(
        &self,
        workflow: &WorkflowSpec,
        component: &str,
        selected_component: &str,
        selected_declaration: &onnx_genai_metadata::WorkflowComponent,
        component_symbols: &HashMap<String, i64>,
        resolved: &[(&str, &Value)],
        selected_outputs: &std::collections::BTreeMap<String, String>,
        output_shapes: &std::collections::BTreeMap<String, Vec<usize>>,
        observation: Option<&super::execution_observation::ProviderObservation>,
        private_host_workspace: bool,
    ) -> anyhow::Result<Vec<(String, Value)>> {
        #[cfg(not(feature = "native-backend"))]
        let _ = private_host_workspace;
        match self.plan.decode_backend {
            EngineDecodeBackend::Native => {
                #[cfg(feature = "native-backend")]
                {
                    let _ = (workflow, component, selected_declaration, component_symbols);
                    let set = self.backend.native_components.as_ref().with_context(|| {
                        format!(
                            "native workflow backend selected but ONNX component \
                             '{selected_component}' has no native session"
                        )
                    })?;
                    set.borrow_mut().run_component(
                        selected_component,
                        resolved,
                        selected_outputs,
                        output_shapes,
                        observation,
                        if private_host_workspace {
                            super::native_component::NativeHostInvocationStorage::PrivateScratch
                        } else {
                            super::native_component::NativeHostInvocationStorage::CompletedReusable
                        },
                    )
                }
                #[cfg(not(feature = "native-backend"))]
                {
                    let _ = (
                        workflow,
                        component,
                        selected_component,
                        selected_declaration,
                        component_symbols,
                        resolved,
                        selected_outputs,
                        output_shapes,
                        observation,
                    );
                    unreachable!(
                        "validate_pipeline_backend_request rejects Native without the \
                         native-backend feature"
                    )
                }
            }
            EngineDecodeBackend::Ort | EngineDecodeBackend::Auto => {
                let _ = output_shapes;
                let session = self.backend.models.sessions.get(selected_component).with_context(|| {
                    format!(
                        "workflow ONNX component '{selected_component}' selected for '{component}' \
                         was not loaded"
                    )
                })?;
                let stable_eligible = session.cuda_device_id().is_some()
                    && self
                        .plan
                        .device_bridge_components
                        .contains(selected_component);
                if stable_eligible {
                    self.run_stable_component(
                        workflow,
                        selected_component,
                        selected_declaration,
                        component_symbols,
                        session,
                        resolved,
                        selected_outputs,
                    )
                } else {
                    let active =
                        observation.map(super::execution_observation::ProviderObservation::start);
                    let produced = session.run(resolved)?;
                    if let Some(active) = active {
                        active.completed();
                    }
                    Ok(session
                        .output_names()
                        .iter()
                        .cloned()
                        .zip(produced)
                        .collect())
                }
            }
        }
    }

    // The stable-binding cache hands out `Arc<Value>` because that is the owner
    // type `Value::alias_from_shared_owner` requires. ORT values and allocators
    // are `!Send`/`!Sync` raw handles, and this cache lives behind a `RefCell`
    // on a single-threaded pipeline, so the refcount is never contended.
    #[allow(clippy::arc_with_non_send_sync)]
    #[allow(clippy::too_many_arguments)]
    fn run_stable_component(
        &self,
        workflow: &WorkflowSpec,
        component: &str,
        declaration: &onnx_genai_metadata::WorkflowComponent,
        component_symbols: &HashMap<String, i64>,
        session: &Arc<Session>,
        resolved: &[(&str, &Value)],
        selected_outputs: &std::collections::BTreeMap<String, String>,
    ) -> anyhow::Result<Vec<(String, Value)>> {
        let device_id = session
            .cuda_device_id()
            .context("stable component execution requires a CUDA session")?;
        let key = (
            component.to_string(),
            resolved
                .iter()
                .map(|(name, value)| ((*name).to_string(), value.shape().to_vec()))
                .collect(),
        );
        // Shape-changing policy components (for example an append recurrence)
        // intentionally expose an output symbol that is not bound by their
        // inputs. Similarly, a shared multi-pass component whose ports are
        // claimed by multiple independent state cells cannot reuse one fixed
        // output buffer across passes without clobbering still-live state from
        // an earlier pass. Run those invocations directly so ORT allocates
        // fresh independent outputs.
        if self
            .plan
            .fast_index
            .component(component)
            .is_some_and(|meta| meta.has_multi_cell_ports)
            || selected_outputs.keys().any(|output| {
                declaration
                    .ports
                    .outputs
                    .get(output)
                    .is_some_and(|contract| {
                        resolve_workflow_shape(contract, component_symbols).is_err()
                    })
            })
        {
            let active = super::execution_observation::ProviderObservation::Unknown.start();
            let produced = session.run(resolved)?;
            active.completed();
            let mut values = session
                .output_names()
                .iter()
                .cloned()
                .zip(produced)
                .collect::<HashMap<_, _>>();
            return selected_outputs
                .keys()
                .map(|output| {
                    values
                        .remove(output)
                        .map(|value| (output.clone(), value))
                        .with_context(|| {
                            format!(
                                "dynamic component '{component}' did not return selected output \
                                 '{output}'"
                            )
                        })
                })
                .collect();
        }
        let fallback_shared_ports;
        let fallback_shared_inputs;
        let (shared, shared_inputs) = if let Some(meta) = self.plan.fast_index.component(component)
        {
            (&meta.shared_aliased_ports, &meta.shared_aliased_inputs)
        } else {
            fallback_shared_ports = workflow
                .serving
                .as_ref()
                .map(|serving| {
                    serving
                        .state_service
                        .groups
                        .values()
                        .filter(|group| group.aliasing != StateAliasing::Forbidden)
                        .filter_map(|group| group.ports.get(component))
                        .flat_map(|aliases| aliases.values())
                        .filter(|alias| alias.access == StatePortAccess::ReadWrite)
                        .filter_map(|alias| Some((alias.output.clone()?, alias.input.clone())))
                        .collect::<HashMap<_, _>>()
                })
                .unwrap_or_default();
            fallback_shared_inputs = fallback_shared_ports.values().cloned().collect();
            (&fallback_shared_ports, &fallback_shared_inputs)
        };
        let generation = self.worker.current_pass();
        let mut bindings = self.worker.component_bindings.borrow_mut();
        if let Some(stable) = bindings.get_mut(&key) {
            let reset_services = stable.service_generation != generation;
            for (name, source) in resolved {
                let (_, destination) = stable
                    .inputs
                    .iter()
                    .find(|(input, _)| input == name)
                    .with_context(|| {
                        format!("stable component '{component}' lost input '{name}'")
                    })?;
                let shared_input = shared_inputs.contains(*name);
                if shared_input && !reset_services {
                    continue;
                }
                if source.numel() == 0 {
                    continue;
                }
                if source.data_ptr_addr()? == destination.data_ptr_addr()? {
                    continue;
                }
                if !source.is_host_resident()? {
                    anyhow::ensure!(
                        source.device_id()? == device_id,
                        "stable component '{component}' input '{name}' is on CUDA device {}, \
                         expected {device_id}",
                        source.device_id()?
                    );
                }
                destination.copy_from_cuda(source, device_id)?;
            }
            stable.service_generation = generation;
            if session.graph_capture() {
                if !stable.captured {
                    session.synchronize_device()?;
                }
                let active = super::execution_observation::ProviderObservation::Unknown.start();
                session.run_with_binding_graph(&stable.binding, stable.graph_id.get())?;
                active.completed();
                stable.captured = true;
            } else {
                let active = super::execution_observation::ProviderObservation::Unknown.start();
                session.run_with_binding(&stable.binding)?;
                active.completed();
            }
            return stable_component_outputs(stable);
        }

        let allocator = if let Some(allocator) = self
            .worker
            .component_allocators
            .borrow()
            .get(component)
            .cloned()
        {
            allocator
        } else {
            let allocator = Arc::new(
                Session::shared_device_allocator(session)?
                    .context("stable component execution requires a CUDA allocator")?,
            );
            self.worker
                .component_allocators
                .borrow_mut()
                .insert(component.to_string(), Arc::clone(&allocator));
            allocator
        };
        let discovered = if selected_outputs.keys().any(|output| {
            declaration
                .ports
                .outputs
                .get(output)
                .is_none_or(|contract| resolve_workflow_shape(contract, component_symbols).is_err())
        }) {
            let mut values = session
                .output_names()
                .iter()
                .cloned()
                .zip(session.run(resolved)?)
                .collect::<HashMap<_, _>>();
            if selected_outputs
                .keys()
                .any(|output| values.get(output).is_some_and(|value| value.numel() == 0))
            {
                return session
                    .output_names()
                    .iter()
                    .filter(|output| selected_outputs.contains_key(*output))
                    .map(|output| {
                        values
                            .remove(output)
                            .map(|value| (output.clone(), value))
                            .with_context(|| {
                                format!(
                                    "component '{component}' shape discovery did not return \
                                     selected output '{output}'"
                                )
                            })
                    })
                    .collect();
            }
            Some(values)
        } else {
            None
        };
        let mut binding = IoBinding::for_shared_session(Arc::clone(session))?;
        let mut inputs = Vec::with_capacity(resolved.len());
        for (name, source) in resolved {
            let stable = if source.numel() == 0 {
                Arc::new(Value::empty_in(source.shape(), source.dtype(), &allocator)?)
            } else if !source.is_host_resident()?
                && source.device_id()? == device_id
                && let Some(alias) = source.try_alias_clone()
            {
                Arc::new(alias?)
            } else {
                let stable = Arc::new(Value::empty_in(source.shape(), source.dtype(), &allocator)?);
                if source.numel() != 0 {
                    if !source.is_host_resident()? {
                        anyhow::ensure!(
                            source.device_id()? == device_id,
                            "stable component '{component}' input '{name}' is on CUDA device {}, \
                             expected {device_id}",
                            source.device_id()?
                        );
                    }
                    stable.copy_from_cuda(source, device_id)?;
                }
                stable
            };
            binding.bind_input(name, stable.as_ref())?;
            inputs.push(((*name).to_string(), stable));
        }
        let mut shared_outputs = Vec::new();
        let mut outputs = Vec::new();
        for output in session
            .output_names()
            .iter()
            .filter(|output| selected_outputs.contains_key(*output))
        {
            if let Some(input_name) = shared.get(output) {
                let (input_index, (_, input)) = inputs
                    .iter()
                    .enumerate()
                    .find(|(_, (name, _))| name == input_name)
                    .with_context(|| {
                        format!(
                            "stable component '{component}' shared output '{output}' has no input \
                             '{input_name}'"
                        )
                    })?;
                binding.bind_output(output, input.as_ref())?;
                shared_outputs.push((output.clone(), input_index));
            } else {
                let metadata = session
                    .outputs()
                    .iter()
                    .find(|metadata| metadata.name == *output)
                    .with_context(|| {
                        format!("stable component '{component}' output '{output}' has no metadata")
                    })?;
                let shape = if let Some(contract) = declaration.ports.outputs.get(output) {
                    resolve_workflow_shape(contract, component_symbols).or_else(|_| {
                        discovered
                            .as_ref()
                            .and_then(|values| values.get(output))
                            .map(|value| value.shape().to_vec())
                            .with_context(|| {
                                format!(
                                    "stable component '{component}' output '{output}' shape \
                                     discovery did not return that output"
                                )
                            })
                    })?
                } else {
                    discovered
                        .as_ref()
                        .and_then(|values| values.get(output))
                        .with_context(|| {
                            format!(
                                "stable component '{component}' output '{output}' shape discovery \
                                 did not return that output"
                            )
                        })?
                        .shape()
                        .to_vec()
                };
                let output_key = (
                    component.to_string(),
                    output.clone(),
                    shape.clone(),
                    format!("{:?}", metadata.dtype),
                );
                let stable = if let Some(value) = self
                    .worker
                    .component_outputs
                    .borrow()
                    .get(&output_key)
                    .cloned()
                {
                    value
                } else {
                    let value = Arc::new(Value::empty_in(&shape, metadata.dtype, &allocator)?);
                    self.worker
                        .component_outputs
                        .borrow_mut()
                        .insert(output_key, Arc::clone(&value));
                    value
                };
                binding.bind_output(output, stable.as_ref())?;
                outputs.push((output.clone(), stable));
            }
        }
        if session.graph_capture() {
            // Warm the final fixed-address binding without capturing. The next
            // equal-shape invocation owns the non-negative graph id.
            let active = super::execution_observation::ProviderObservation::Unknown.start();
            session.run_with_binding_graph(&binding, GraphCaptureId::UNCAPTURED.get())?;
            active.completed();
        } else {
            let active = super::execution_observation::ProviderObservation::Unknown.start();
            session.run_with_binding(&binding)?;
            active.completed();
        }
        // One id per binding, from the worker's own allocator. It used to be
        // the length of this map, which is the same number only for as long as
        // nothing is ever removed from it.
        let graph_id = self.worker.next_graph_capture_id()?;
        let stable = StableComponentBinding {
            binding,
            inputs,
            outputs,
            shared_outputs,
            output_order: session
                .output_names()
                .iter()
                .filter(|output| selected_outputs.contains_key(*output))
                .cloned()
                .collect(),
            service_generation: generation,
            graph_id,
            captured: false,
            _allocator: allocator,
        };
        let produced = stable_component_outputs(&stable)?;
        bindings.insert(key, stable);
        Ok(produced)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "matches the shared workflow adapter executor ABI"
    )]
    pub(super) fn run_text_assembly_adapter(
        &self,
        component: &str,
        _inputs: &BTreeMap<String, String>,
        _outputs: &BTreeMap<String, String>,
        _declaration: &onnx_genai_metadata::WorkflowComponent,
        _values: &mut PipelineTensors,
        _symbols: &HashMap<String, i64>,
        _component_symbols: &mut HashMap<String, i64>,
    ) -> anyhow::Result<()> {
        anyhow::bail!(
            "text-assembly adapter '{component}' is an API-boundary contract and cannot be \
             invoked inside a tensor workflow"
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "matches the shared workflow adapter executor ABI"
    )]
    pub(super) fn run_parameter_overlay_adapter(
        &self,
        component: &str,
        inputs: &BTreeMap<String, String>,
        outputs: &BTreeMap<String, String>,
        declaration: &onnx_genai_metadata::WorkflowComponent,
        values: &mut PipelineTensors,
        _symbols: &HashMap<String, i64>,
        _component_symbols: &mut HashMap<String, i64>,
    ) -> anyhow::Result<()> {
        let contract = declaration
            .contract
            .as_ref()
            .filter(|contract| contract.id == "onnx-genai.parameter-overlay")
            .context("parameter overlay adapter is missing its versioned contract")?;
        let input_port = workflow_contract_binding(contract, "input")?;
        let base_port = workflow_contract_binding(contract, "base")?;
        let output_port = workflow_contract_binding(contract, "output")?;
        let target_component = workflow_contract_parameter(contract, "component")?;
        let target_parameter = workflow_contract_parameter(contract, "parameter")?;
        let input_name = inputs.get(input_port).with_context(|| {
            format!("parameter overlay '{component}' has no input binding '{input_port}'")
        })?;
        let output_name = outputs.get(output_port).with_context(|| {
            format!("parameter overlay '{component}' has no output binding '{output_port}'")
        })?;
        let input = values
            .get(input_name)
            .with_context(|| format!("parameter overlay input '{input_name}' is unavailable"))?;
        let shape = input.shape();
        if shape.len() != 2 {
            anyhow::bail!(
                "parameter overlay input '{input_name}' must have rank 2 [batch, features], got {shape:?}"
            );
        }
        let batch = usize::try_from(shape[0]).context("adapter batch is negative")?;
        let input_features =
            usize::try_from(shape[1]).context("adapter feature dimension is negative")?;
        let base_name = inputs.get(base_port).with_context(|| {
            format!("parameter overlay '{component}' has no base projection binding '{base_port}'")
        })?;
        let base = values
            .get(base_name)
            .with_context(|| format!("base projection '{base_name}' is unavailable"))?;
        let base_shape = base.shape();
        anyhow::ensure!(
            base_shape.len() == 2 && base_shape[0] == shape[0],
            "parameter overlay base '{base_name}' must have shape [batch, output_features], got {base_shape:?}"
        );
        let output_features = usize::try_from(base_shape[1])
            .context("base projection feature dimension is negative")?;
        let context = self.worker.active_adapter_context.borrow();
        let context = context
            .as_ref()
            .context("parameter overlay executed without a request adapter context")?;
        let cache = self.worker.adapter_cache.borrow();
        let rank = cache.projection_rank(context, target_component, target_parameter)?;
        let source_elements = batch
            .checked_mul(input_features)
            .context("adapter activation shape overflow")?;
        let output_elements = batch
            .checked_mul(output_features)
            .context("adapter base shape overflow")?;
        let staging_bytes = source_elements
            .checked_add(output_elements)
            .and_then(|n| n.checked_add(rank))
            .and_then(|n| n.checked_mul(4))
            .context("adapter projection staging size overflow")?;
        let _staging = cache.reserve(
            u64::try_from(staging_bytes)?,
            crate::engine::memory_plan::Holder::Activations,
        )?;
        let output_bytes = output_elements
            .checked_mul(4)
            .context("adapter projection output size overflow")?;
        let output_lease = std::sync::Arc::new(cache.reserve(
            u64::try_from(output_bytes)?,
            crate::engine::memory_plan::Holder::Activations,
        )?);
        let base_data = base
            .to_vec_f32()
            .context("portable parameter overlay requires host float32 base projection output")?;
        let source = input
            .to_vec_f32()
            .context("portable parameter overlay requires host float32 input")?;
        // The adapter context is already in physical batch-row order, so the
        // overlay indexes it positionally. A scheduler that compacts the batch
        // moves it through the mandatory RowScopedState ABI instead.
        anyhow::ensure!(
            context.rows() == batch,
            "adapter context holds {} rows but the overlay input has batch {batch}",
            context.rows()
        );
        let (result, output_features) = super::adapters::apply_parameter_overlay(
            &cache,
            context,
            target_component,
            target_parameter,
            super::adapters::ProjectionInputs {
                source: &source,
                base: &base_data,
                batch,
                input_features,
                output_features,
            },
        )?;
        values.insert(
            output_name.clone(),
            super::adapters::governed_value(
                Value::from_vec_f32(
                    result,
                    &[i64::try_from(batch)?, i64::try_from(output_features)?],
                )?,
                output_lease,
            )?,
        );
        Ok(())
    }

    // Adapter invocations carry the full component context: its declaration,
    // both port maps, the tensor pool, and the two symbol scopes it resolves
    // shapes against. Bundling them would only rename the same seven facts.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_image_preprocess_adapter(
        &self,
        component: &str,
        inputs: &std::collections::BTreeMap<String, String>,
        outputs: &std::collections::BTreeMap<String, String>,
        declaration: &onnx_genai_metadata::WorkflowComponent,
        values: &mut PipelineTensors,
        package_symbols: &HashMap<String, i64>,
        component_symbols: &mut HashMap<String, i64>,
    ) -> anyhow::Result<()> {
        let output_scope = preprocessing_output_scope(component, declaration)?;
        let program = self
            .plan
            .preprocessing
            .as_ref()
            .and_then(|spec| spec.image.as_ref())
            .with_context(|| {
                format!(
                    "workflow image preprocessing adapter '{component}' requires \
                     preprocessing.image metadata"
                )
            })?;
        let encoded_ref = inputs.get("encoded").with_context(|| {
            format!("workflow image preprocessing adapter '{component}' requires input 'encoded'")
        })?;
        let encoded = values
            .get(encoded_ref)
            .with_context(|| format!("workflow value '{encoded_ref}' is unavailable"))?;
        let encoded_contract = declaration.ports.inputs.get("encoded").with_context(|| {
            format!(
                "workflow image preprocessing adapter '{component}' has no declared input \
                 port 'encoded'"
            )
        })?;
        let component_dynamic_symbols = std::collections::HashSet::new();
        validate_workflow_value(
            encoded_ref,
            encoded,
            encoded_contract,
            component_symbols,
            &component_dynamic_symbols,
        )?;
        if encoded.dtype() != DataType::Uint8 || encoded.shape().len() != 1 {
            anyhow::bail!(
                "workflow image preprocessing adapter '{component}' input 'encoded' must be \
                 uint8 rank 1"
            );
        }
        let pixels = program
            .outputs
            .iter()
            .find(|output| output.content == "pixels")
            .context("preprocessing.image must declare a pixels output")?;
        let pixel_contract = pixels.contract.as_ref().with_context(|| {
            format!(
                "preprocessing.image output '{}' must declare a TensorContract",
                pixels.name
            )
        })?;
        let target_shape = resolve_workflow_adapter_shape(pixel_contract, package_symbols)?;
        let processor =
            onnx_genai_preprocess::image::GroupedVisionPreprocessor::from_input_and_program(
                component,
                &target_shape,
                program,
            )?;
        let encoded_bytes = encoded.as_raw_bytes()?;
        let indexed = matches!(
            &declaration.implementation,
            ComponentImplementation::Adapter { version, .. } if version == "3"
        );
        let encoded_images = if indexed {
            let offsets_ref = inputs.get("offsets").with_context(|| {
                format!("image preprocessing adapter '{component}' version 3 requires its explicit 'offsets' input binding")
            })?;
            let offsets = values.get(offsets_ref).with_context(|| {
                format!("image preprocessing byte-boundary value '{offsets_ref}' is unavailable")
            })?;
            let contract = declaration.ports.inputs.get("offsets").with_context(|| {
                format!("image preprocessing adapter '{component}' must declare its int64 offsets contract")
            })?;
            validate_workflow_value(
                offsets_ref,
                offsets,
                contract,
                component_symbols,
                &component_dynamic_symbols,
            )?;
            anyhow::ensure!(
                offsets.dtype() == DataType::Int64
                    && offsets.is_host_resident()?
                    && matches!(offsets.shape(), [count] if *count >= 2 && usize::try_from(*count).is_ok_and(|count| count <= onnx_genai_preprocess::image::MAX_IMAGE_COUNT + 1)),
                "image preprocessing adapter '{component}' offsets '{offsets_ref}' must be one int64 boundary vector for 1 through {} images; observed {:?} {:?}",
                onnx_genai_preprocess::image::MAX_IMAGE_COUNT,
                offsets.dtype(),
                offsets.shape()
            );
            let boundaries = offsets.to_vec_i64().with_context(|| {
                format!("read image byte boundaries '{offsets_ref}' on their explicitly declared Host input")
            })?;
            onnx_genai_preprocess::image::indexed_encoded_images(encoded_bytes, &boundaries)?
        } else {
            vec![encoded_bytes]
        };
        let mut tensors = processor
            .preprocess_encoded(&[onnx_genai_preprocess::image::MediaRequest::new(
                encoded_images
                    .into_iter()
                    .map(onnx_genai_preprocess::image::MediaItem::single),
            )])?
            .tensors
            .tensors
            .into_iter()
            .map(|tensor| (tensor.name.clone(), tensor))
            .collect::<HashMap<_, _>>();
        for (port, value_ref) in outputs {
            let output_name = output_scope.output_name(port, value_ref);
            let tensor = tensors.remove(output_name).with_context(|| {
                format!("image preprocessing adapter '{component}' did not produce output '{output_name}' for port '{port}' and workflow value '{value_ref}'; align preprocessing.image.outputs with the adapter output bindings")
            })?;
            let contract = declaration.ports.outputs.get(port).with_context(|| {
                format!(
                    "workflow image preprocessing adapter '{component}' has no declared output \
                     port '{port}'"
                )
            })?;
            let value = image_tensor_to_value(tensor)?;
            validate_workflow_value(
                value_ref,
                &value,
                contract,
                component_symbols,
                &component_dynamic_symbols,
            )?;
            values.insert(value_ref.clone(), value);
        }
        if !tensors.is_empty() {
            let mut unbound = tensors.into_keys().collect::<Vec<_>>();
            unbound.sort();
            anyhow::bail!(
                "image preprocessing adapter '{component}' produced outputs without workflow \
                 bindings: {}",
                unbound.join(", ")
            );
        }
        Ok(())
    }

    // Encoded video containers need a decoder/sampler that does not exist yet.
    // Registering the ABI here makes the boundary explicit and typed instead of
    // letting it fall through to an "unknown adapter" or an image reinterpretation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_video_preprocess_adapter(
        &self,
        component: &str,
        inputs: &std::collections::BTreeMap<String, String>,
        _outputs: &std::collections::BTreeMap<String, String>,
        declaration: &onnx_genai_metadata::WorkflowComponent,
        values: &mut PipelineTensors,
        _package_symbols: &HashMap<String, i64>,
        component_symbols: &mut HashMap<String, i64>,
    ) -> anyhow::Result<()> {
        self.plan
            .preprocessing
            .as_ref()
            .and_then(|spec| spec.video.as_ref())
            .with_context(|| {
                format!(
                    "workflow video preprocessing adapter '{component}' requires \
                     preprocessing.video metadata"
                )
            })?;
        let encoded_ref = inputs.get("encoded").with_context(|| {
            format!("workflow video preprocessing adapter '{component}' requires input 'encoded'")
        })?;
        let encoded = values
            .get(encoded_ref)
            .with_context(|| format!("workflow value '{encoded_ref}' is unavailable"))?;
        let encoded_contract = declaration.ports.inputs.get("encoded").with_context(|| {
            format!(
                "workflow video preprocessing adapter '{component}' has no declared input \
                 port 'encoded'"
            )
        })?;
        validate_workflow_value(
            encoded_ref,
            encoded,
            encoded_contract,
            component_symbols,
            &std::collections::HashSet::new(),
        )?;
        if encoded.dtype() != DataType::Uint8 || encoded.shape().len() != 1 {
            anyhow::bail!(
                "workflow video preprocessing adapter '{component}' input 'encoded' must be \
                 uint8 rank 1"
            );
        }
        Err(
            onnx_genai_preprocess::batching::EncoderBatchingError::UnsupportedExecution {
                component: component.to_owned(),
                detail:
                    "encoded video-container decode and temporal sampling are not implemented; \
                         use the grouped frame-sequence preprocessing API with ordered encoded \
                         frames, or provide a supported video decoder adapter"
                        .to_owned(),
            }
            .into(),
        )
    }

    // Same component context as the image adapter above.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_audio_preprocess_adapter(
        &self,
        component: &str,
        inputs: &std::collections::BTreeMap<String, String>,
        outputs: &std::collections::BTreeMap<String, String>,
        declaration: &onnx_genai_metadata::WorkflowComponent,
        values: &mut PipelineTensors,
        _package_symbols: &HashMap<String, i64>,
        component_symbols: &mut HashMap<String, i64>,
    ) -> anyhow::Result<()> {
        let output_scope = preprocessing_output_scope(component, declaration)?;
        let program = self
            .plan
            .preprocessing
            .as_ref()
            .and_then(|spec| spec.audio.as_ref())
            .with_context(|| {
                format!(
                    "workflow audio preprocessing adapter '{component}' requires \
                     preprocessing.audio metadata"
                )
            })?;
        let encoded_ref = inputs.get("encoded").with_context(|| {
            format!("workflow audio preprocessing adapter '{component}' requires input 'encoded'")
        })?;
        let encoded = values
            .get(encoded_ref)
            .with_context(|| format!("workflow value '{encoded_ref}' is unavailable"))?;
        let encoded_contract = declaration.ports.inputs.get("encoded").with_context(|| {
            format!(
                "workflow audio preprocessing adapter '{component}' has no declared input \
                 port 'encoded'"
            )
        })?;
        let component_dynamic_symbols = std::collections::HashSet::new();
        validate_workflow_value(
            encoded_ref,
            encoded,
            encoded_contract,
            component_symbols,
            &component_dynamic_symbols,
        )?;
        if encoded.dtype() != DataType::Uint8 || encoded.shape().len() != 1 {
            anyhow::bail!(
                "workflow audio preprocessing adapter '{component}' input 'encoded' must be \
                 uint8 rank 1"
            );
        }
        let executable = onnx_genai_preprocess::audio::AudioProgram::from_program(program)
            .with_context(|| format!("compile preprocessing.audio for component '{component}'; repair the declared audio transform parameters"))?;
        let encoded_bytes = encoded.as_raw_bytes().with_context(|| format!(
            "read audio component '{component}' input 'encoded' from workflow value '{encoded_ref}'; provide host-readable encoded audio bytes"
        ))?;
        let audio_headroom = self.plan.audio_memory.as_ref().context("audio preprocessing requires a configured host memory authority; construct the workflow with engine resource limits")?.host_snapshot().headroom;
        let decode_limits = self
            .plan
            .audio_decode_limits
            .within_host(audio_headroom)
            .with_context(|| format!("admit decoded audio for component '{component}'"))?;
        let mut tensors = executable
            .run(&[encoded_bytes], decode_limits)
            .with_context(|| format!("preprocess audio component '{component}' input 'encoded' from workflow value '{encoded_ref}'; provide valid supported encoded audio and the declared audio program"))?
            .into_iter()
            .map(|tensor| (tensor.name.clone(), tensor))
            .collect::<HashMap<_, _>>();
        for (port, value_ref) in outputs {
            let output_name = output_scope.output_name(port, value_ref);
            let tensor = tensors.remove(output_name).with_context(|| {
                format!("audio preprocessing adapter '{component}' did not produce output '{output_name}' for port '{port}' and workflow value '{value_ref}'; align preprocessing.audio.outputs with the adapter output bindings")
            })?;
            let contract = declaration.ports.outputs.get(port).with_context(|| {
                format!(
                    "workflow audio preprocessing adapter '{component}' has no declared output \
                     port '{port}'"
                )
            })?;
            let value = audio_tensor_to_value(tensor)?;
            validate_workflow_value(
                value_ref,
                &value,
                contract,
                component_symbols,
                &component_dynamic_symbols,
            )?;
            values.insert(value_ref.clone(), value);
        }
        if !tensors.is_empty() {
            let mut unbound = tensors.into_keys().collect::<Vec<_>>();
            unbound.sort();
            anyhow::bail!(
                "audio preprocessing adapter '{component}' produced outputs without workflow \
                 bindings: {}",
                unbound.join(", ")
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_grammar_guidance_adapter(
        &self,
        component: &str,
        inputs: &std::collections::BTreeMap<String, String>,
        outputs: &std::collections::BTreeMap<String, String>,
        declaration: &onnx_genai_metadata::WorkflowComponent,
        values: &mut PipelineTensors,
        _package_symbols: &HashMap<String, i64>,
        component_symbols: &mut HashMap<String, i64>,
    ) -> anyhow::Result<()> {
        let contract = declaration
            .contract
            .as_ref()
            .filter(|contract| contract.id == "onnx-genai.grammar-guidance")
            .context("grammar guidance adapter is missing its versioned contract")?;
        let action = workflow_contract_parameter(contract, "action")?;
        if !matches!(action, "clone" | "lookahead" | "commit") {
            anyhow::bail!("workflow grammar adapter has unknown action '{action}'");
        }
        let state = workflow_contract_binding(contract, "state")?;
        let tokens = workflow_contract_binding(contract, "tokens")?;
        let valid_length = workflow_contract_binding(contract, "valid_length")?;
        let transition_table = workflow_contract_binding(contract, "transition_table")?;
        let next_state = workflow_contract_binding(contract, "next_state")?;
        let consumed_length = workflow_contract_binding(contract, "consumed_length")?;
        let logits_mask = workflow_contract_binding(contract, "logits_mask")?;
        let forced_tokens = workflow_contract_binding(contract, "forced_tokens")?;
        let forced_length = workflow_contract_binding(contract, "forced_length")?;

        let state_value = workflow_adapter_input(component, state, inputs, values)?;
        let token_value = workflow_adapter_input(component, tokens, inputs, values)?;
        let length_value = workflow_adapter_input(component, valid_length, inputs, values)?;
        let table_value = workflow_adapter_input(component, transition_table, inputs, values)?;
        let states = state_value.to_vec_i64()?;
        let token_data = token_value.to_vec_i64()?;
        let lengths = length_value.to_vec_i64()?;
        let transitions = table_value.to_vec_i64()?;
        let batch = states.len();
        let token_shape = token_value.shape();
        let table_shape = table_value.shape();
        if state_value.shape() != [batch as i64]
            || token_shape.len() != 2
            || token_shape[0] != batch as i64
            || length_value.shape() != [batch as i64]
            || table_shape.len() != 2
        {
            anyhow::bail!(
                "workflow grammar adapter '{component}' received incompatible runtime shapes"
            );
        }
        let token_width = usize::try_from(token_shape[1])?;
        let state_count = usize::try_from(table_shape[0])?;
        let vocabulary = usize::try_from(table_shape[1])?;
        let transition_count = state_count
            .checked_mul(vocabulary)
            .context("workflow grammar transition-table shape overflows usize")?;
        if transitions.len() != transition_count {
            anyhow::bail!(
                "workflow grammar adapter '{component}' transition table size is invalid"
            );
        }

        let mut next_states = Vec::with_capacity(batch);
        let mut consumed = Vec::with_capacity(batch);
        let mut mask = Vec::with_capacity(batch * vocabulary);
        let mut forced = Vec::with_capacity(batch);
        let mut forced_lengths = Vec::with_capacity(batch);
        for row in 0..batch {
            let requested = if action == "clone" {
                0
            } else {
                usize::try_from(lengths[row]).with_context(|| {
                    format!("grammar valid_length for row {row} must be non-negative")
                })?
            };
            if requested > token_width {
                anyhow::bail!(
                    "workflow grammar adapter '{component}' row {row} valid_length {requested} \
                     exceeds token width {token_width}"
                );
            }
            let mut state_index = usize::try_from(states[row])
                .with_context(|| format!("grammar state for row {row} must be non-negative"))?;
            if state_index >= state_count {
                anyhow::bail!(
                    "workflow grammar adapter '{component}' row {row} state {state_index} is \
                     outside {state_count} states"
                );
            }
            let mut accepted = 0usize;
            for column in 0..requested {
                let token = usize::try_from(token_data[row * token_width + column])
                    .with_context(|| format!("grammar token for row {row} must be non-negative"))?;
                let next = token
                    .checked_add(state_index * vocabulary)
                    .filter(|index| *index < transitions.len())
                    .map(|index| transitions[index])
                    .unwrap_or(-1);
                if next < 0 {
                    if action == "commit" {
                        anyhow::bail!(
                            "workflow grammar commit adapter '{component}' rejected token {token} \
                             at row {row}, position {column}"
                        );
                    }
                    break;
                }
                state_index = usize::try_from(next)?;
                if state_index >= state_count {
                    anyhow::bail!(
                        "workflow grammar adapter '{component}' transition produced invalid \
                         state {state_index}"
                    );
                }
                accepted += 1;
            }
            next_states.push(i64::try_from(state_index)?);
            consumed.push(i64::try_from(accepted)?);
            let row_transitions =
                &transitions[state_index * vocabulary..(state_index + 1) * vocabulary];
            let mut only_token = None;
            for (token, next) in row_transitions.iter().enumerate() {
                let allowed = *next >= 0;
                mask.push(u8::from(allowed));
                if allowed {
                    only_token = match only_token {
                        None => Some(token),
                        Some(_) => Some(vocabulary),
                    };
                }
            }
            if let Some(token) = only_token.filter(|token| *token < vocabulary) {
                forced.push(i64::try_from(token)?);
                forced_lengths.push(1);
            } else {
                forced.push(0);
                forced_lengths.push(0);
            }
        }

        let produced = [
            (
                next_state,
                Value::from_slice_i64(&next_states, &[batch as i64])?,
            ),
            (
                consumed_length,
                Value::from_slice_i64(&consumed, &[batch as i64])?,
            ),
            (
                logits_mask,
                Value::from_raw_bytes(mask, &[batch as i64, vocabulary as i64], DataType::Bool)?,
            ),
            (
                forced_tokens,
                Value::from_slice_i64(&forced, &[batch as i64, 1])?,
            ),
            (
                forced_length,
                Value::from_slice_i64(&forced_lengths, &[batch as i64])?,
            ),
        ];
        for (port, value) in produced {
            insert_workflow_adapter_output(
                component,
                port,
                value,
                outputs,
                declaration,
                values,
                component_symbols,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_telemetry_adapter(
        &self,
        component: &str,
        inputs: &std::collections::BTreeMap<String, String>,
        outputs: &std::collections::BTreeMap<String, String>,
        declaration: &onnx_genai_metadata::WorkflowComponent,
        values: &mut PipelineTensors,
        _package_symbols: &HashMap<String, i64>,
        component_symbols: &mut HashMap<String, i64>,
    ) -> anyhow::Result<()> {
        static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let elapsed_ns = || {
            i64::try_from(
                EPOCH
                    .get_or_init(std::time::Instant::now)
                    .elapsed()
                    .as_nanos(),
            )
            .context("workflow telemetry timestamp exceeds int64")
        };
        let contract = declaration
            .contract
            .as_ref()
            .filter(|contract| contract.id == "onnx-genai.telemetry")
            .context("telemetry adapter is missing its versioned contract")?;
        match workflow_contract_parameter(contract, "action")? {
            "start" => {
                let port = workflow_contract_binding(contract, "timestamp")?;
                insert_workflow_adapter_output(
                    component,
                    port,
                    Value::from_slice_i64(&[elapsed_ns()?], &[])?,
                    outputs,
                    declaration,
                    values,
                    component_symbols,
                )
            }
            "elapsed" => {
                let timestamp_port = workflow_contract_binding(contract, "timestamp")?;
                let started = workflow_adapter_input(component, timestamp_port, inputs, values)?
                    .to_vec_i64()?;
                let [started] = started.as_slice() else {
                    anyhow::bail!("workflow telemetry timestamp must contain one value");
                };
                let duration = (elapsed_ns()? - *started).max(0) as f32 / 1_000_000.0;
                let port = workflow_contract_binding(contract, "duration_ms")?;
                insert_workflow_adapter_output(
                    component,
                    port,
                    Value::from_slice_f32(&[duration], &[])?,
                    outputs,
                    declaration,
                    values,
                    component_symbols,
                )
            }
            action => anyhow::bail!("workflow telemetry adapter has unknown action '{action}'"),
        }
    }

    pub(super) fn bind_workflow_inputs(
        &self,
        workflow: &WorkflowSpec,
        request: &GenerateRequest,
        mut provided: PipelineTensors,
        host_supplied: &std::collections::HashSet<String>,
        runtime_managed_seeds: &std::collections::HashSet<String>,
        serving_controls: &std::collections::BTreeMap<String, super::generation::ServingControl>,
    ) -> anyhow::Result<(
        PipelineTensors,
        std::collections::BTreeMap<String, onnx_genai_metadata::LiteralValue>,
    )> {
        if let Some(service) = self.plan.adapter_service.as_ref() {
            let selection = service.selection.workflow_ports().context("workflow input binding requires selection.kind: workflow_ports; do not pass unresolved Native request selection through portable SSA inputs")?;
            let selection_names = [
                Some(selection.segments.as_str()),
                Some(selection.adapter_counts.as_str()),
                Some(selection.scales.as_str()),
                selection.active.as_deref(),
            ];
            let supplied = selection_names
                .into_iter()
                .flatten()
                .any(|name| provided.contains_key(name));
            anyhow::ensure!(
                request.options.adapter_selection.is_none() || !supplied,
                "adapter selection has two sources: GenerateOptions.adapter_selection and explicit workflow selection tensors; provide exactly one"
            );
            if !supplied {
                let rows = match &request.prompt {
                    GeneratePrompt::TokenRows(rows) => rows.len(),
                    _ => 1,
                };
                let base;
                let selection = if let Some(selection) = request.options.adapter_selection.as_ref()
                {
                    selection
                } else {
                    base = super::AdapterSelection {
                        rows: vec![Vec::new(); rows],
                    };
                    &base
                };
                provided
                    .extend(selection.bind_inputs(service, &self.worker.adapter_cache.borrow())?);
            }
        } else if let Some(selection) = &request.options.adapter_selection {
            anyhow::ensure!(
                selection.rows.iter().all(Vec::is_empty),
                "this workflow has no admitted adapter service; select a package declaring adapters and a compatible executor"
            );
        }
        let mut values = HashMap::new();
        // The literal each materialized value was built from, not merely that
        // one was: a literal whose contract has symbolic axes is first
        // materialized at `literal_shape`'s singleton guess and must be rebuilt
        // once the request's own values have bound those symbols. Keeping the
        // literal here is what lets a *derived* seed be rebuilt too — it has no
        // declared default to go back to.
        let mut from_literal = std::collections::BTreeMap::new();
        for (name, input) in &workflow.inputs {
            let supplied = provided.remove(name).or_else(|| match &input.source {
                WorkflowInputSource::Application { name } => provided.remove(name),
                _ => None,
            });
            // The service that owns a runtime-managed cell owns its buffer, and
            // the declared seed for such a cell is not a tensor the interpreter
            // can build: a growing cache declares its rank but not its extent.
            // A caller that supplied one is honoured; nothing is invented for
            // one that did not.
            if supplied.is_none() && runtime_managed_seeds.contains(name) {
                continue;
            }
            let value = if let Some(value) = supplied {
                Some(value)
            } else {
                match &input.source {
                    WorkflowInputSource::Request => match &input.role {
                        onnx_genai_metadata::SemanticInputRole::Runtime { role, .. } => {
                            workflow_request_value(role, request, &input.contract).with_context(
                                || format!("binding workflow request input '{name}'"),
                            )?
                        }
                        onnx_genai_metadata::SemanticInputRole::Opaque => {
                            anyhow::bail!(
                                "workflow request input '{name}' must declare a versioned runtime role"
                            )
                        }
                    },
                    WorkflowInputSource::Literal => {
                        if let Some(literal) = input.default.as_ref() {
                            from_literal.insert(name.clone(), literal.clone());
                        }
                        input
                            .default
                            .as_ref()
                            .map(|value| workflow_literal_value(value, &input.contract))
                            .transpose()?
                    }
                    WorkflowInputSource::Application { .. } => {
                        if let Some(literal) = input.default.as_ref() {
                            from_literal.insert(name.clone(), literal.clone());
                        }
                        input
                            .default
                            .as_ref()
                            .map(|value| workflow_literal_value(value, &input.contract))
                            .transpose()?
                    }
                    WorkflowInputSource::Artifact { path } => {
                        anyhow::bail!(
                            "workflow input '{name}' requires artifact binding '{path}', which \
                             is not a tensor request input"
                        )
                    }
                }
            };
            // The serving service owns its own control signals. If neither the
            // caller nor the package supplied one, seed it from the role the
            // serving contract declared rather than refusing a package whose
            // only "missing" inputs are the runtime's own.
            let value = match (value, serving_controls.get(name)) {
                (None, Some(role)) => {
                    let seed = role.admission_seed();
                    let value =
                        workflow_literal_value(&seed, &input.contract).with_context(|| {
                            format!(
                                "failed to seed serving control '{name}' from its declared \
                                 contract"
                            )
                        })?;
                    from_literal.insert(name.clone(), seed);
                    Some(value)
                }
                (value, _) => value,
            };
            let is_present = value.is_some();
            if let Some(present_as) = &input.present_as {
                values.insert(
                    present_as.clone(),
                    Value::from_raw_bytes(vec![u8::from(is_present)], &[], DataType::Bool)?,
                );
            }
            match value {
                Some(value) => {
                    values.insert(name.clone(), value);
                }
                None if input.required && !host_supplied.contains(name) => {
                    anyhow::bail!("{MISSING_REQUIRED_INPUT}'{name}' was not supplied")
                }
                None => {}
            }
        }
        if !provided.is_empty() {
            anyhow::bail!(
                "workflow request supplied undeclared application inputs: {:?}",
                provided.keys().collect::<Vec<_>>()
            );
        }
        Ok((values, from_literal))
    }
}

fn branch_contains_hosted_invoke(node: &WorkflowNode, workflow: &WorkflowSpec) -> bool {
    match node {
        WorkflowNode::Sequence { nodes } => nodes
            .iter()
            .any(|child| branch_contains_hosted_invoke(child, workflow)),
        WorkflowNode::Invoke { component, .. } => workflow
            .components
            .get(component)
            .is_some_and(|decl| decl.contract.is_some()),
        WorkflowNode::Loop { setup, body, .. } => {
            branch_contains_hosted_invoke(setup, workflow)
                || branch_contains_hosted_invoke(body, workflow)
        }
        WorkflowNode::Branch { cases, default, .. } => {
            cases
                .values()
                .any(|child| branch_contains_hosted_invoke(child, workflow))
                || default
                    .as_deref()
                    .is_some_and(|child| branch_contains_hosted_invoke(child, workflow))
        }
        WorkflowNode::Emit { .. } | WorkflowNode::Transfer { .. } => false,
        WorkflowNode::ExecutionIsland { .. } => true,
    }
}

fn collect_node_live_ins(
    node: &WorkflowNode,
    workflow: &WorkflowSpec,
    component_overrides: &HashMap<String, String>,
    live_ins: &mut std::collections::HashSet<String>,
) {
    match node {
        WorkflowNode::Sequence { nodes } => {
            for child in nodes {
                collect_node_live_ins(child, workflow, component_overrides, live_ins);
            }
        }
        WorkflowNode::Invoke {
            component, inputs, ..
        } => {
            for value in inputs.values() {
                live_ins.insert(value.clone());
            }
            let selected_component = component_overrides
                .get(component)
                .map(String::as_str)
                .unwrap_or(component.as_str());
            if let Some(serving) = workflow.serving.as_ref() {
                for group in serving.state_service.groups.values() {
                    if let Some(onnx_genai_metadata::StateUpdate::IndexedScatter {
                        capacity,
                        write_indices_ports,
                        ..
                    }) = &group.update
                        && write_indices_ports.contains_key(selected_component)
                    {
                        live_ins.insert(capacity.clone());
                        if let Some(lengths) = &group.logical_lengths {
                            live_ins.insert(lengths.clone());
                        }
                    }
                }
            }
        }
        WorkflowNode::Transfer { input, .. } => {
            live_ins.insert(input.clone());
        }
        WorkflowNode::ExecutionIsland { .. } => {}
        WorkflowNode::Loop {
            setup,
            body,
            continue_when,
            max_iterations,
            iteration,
            carried,
            ..
        } => {
            live_ins.insert(continue_when.clone());
            live_ins.insert(max_iterations.clone());
            if let Some(iteration) = iteration {
                live_ins.insert(iteration.value.clone());
            }
            for carry in carried {
                live_ins.insert(carry.current.clone());
                live_ins.insert(carry.body_input.clone());
                live_ins.insert(carry.body_output.clone());
                live_ins.insert(session_state_value_name(&carry.cell));
                if let Some(state) = workflow.state.get(&carry.cell) {
                    match &state.recurrence {
                        onnx_genai_metadata::ShapeRecurrence::Growing {
                            increment, max, ..
                        } => {
                            live_ins.insert(increment.clone());
                            live_ins.insert(max.clone());
                        }
                        onnx_genai_metadata::ShapeRecurrence::Bounded { max, .. } => {
                            live_ins.insert(max.clone());
                        }
                        onnx_genai_metadata::ShapeRecurrence::Invariant => {}
                    }
                }
            }
            collect_node_live_ins(setup, workflow, component_overrides, live_ins);
            collect_node_live_ins(body, workflow, component_overrides, live_ins);
        }
        WorkflowNode::Branch {
            predicate,
            cases,
            default,
            outputs,
            ..
        } => {
            live_ins.insert(predicate.clone());
            for case in cases.values() {
                collect_node_live_ins(case, workflow, component_overrides, live_ins);
            }
            if let Some(default) = default {
                collect_node_live_ins(default, workflow, component_overrides, live_ins);
            }
            for phi in outputs.values() {
                for src in phi.cases.values() {
                    live_ins.insert(src.clone());
                }
                if let Some(src) = &phi.default {
                    live_ins.insert(src.clone());
                }
            }
        }
        WorkflowNode::Emit {
            value,
            when,
            valid_length,
            ..
        } => {
            if !value.is_empty() {
                live_ins.insert(value.clone());
            }
            if let Some(when) = when {
                live_ins.insert(when.clone());
            }
            if let Some(valid_length) = valid_length {
                live_ins.insert(valid_length.clone());
            }
        }
    }
}
