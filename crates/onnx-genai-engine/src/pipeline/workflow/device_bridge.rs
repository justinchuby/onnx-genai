//! Device-bridge compilation, workflow execution plan/telemetry types, and session continuation.

use super::*;

pub(crate) fn compile_device_bridge_components(
    graph: &WorkflowNode,
    island_components: &HashSet<String>,
) -> HashSet<String> {
    fn collect(
        node: &WorkflowNode,
        recurring: bool,
        producers: &mut HashMap<String, String>,
        invocations: &mut Vec<(String, Vec<String>, bool)>,
    ) {
        match node {
            WorkflowNode::Sequence { nodes } => {
                for node in nodes {
                    collect(node, recurring, producers, invocations);
                }
            }
            WorkflowNode::Invoke {
                component,
                inputs,
                outputs,
                ..
            } => {
                for value in outputs.values() {
                    producers.insert(value.clone(), component.clone());
                }
                invocations.push((
                    component.clone(),
                    inputs.values().cloned().collect::<Vec<_>>(),
                    recurring,
                ));
            }
            WorkflowNode::Loop { setup, body, .. } => {
                collect(setup, recurring, producers, invocations);
                collect(body, true, producers, invocations);
            }
            WorkflowNode::Branch { cases, default, .. } => {
                for case in cases.values() {
                    collect(case, recurring, producers, invocations);
                }
                if let Some(default) = default {
                    collect(default, recurring, producers, invocations);
                }
            }
            WorkflowNode::Emit { .. }
            | WorkflowNode::Transfer { .. }
            | WorkflowNode::ExecutionIsland { .. } => {}
        }
    }

    let mut producers = HashMap::new();
    let mut invocations = Vec::new();
    collect(graph, false, &mut producers, &mut invocations);
    let recurring_components = invocations
        .iter()
        .filter_map(|(component, _, recurring)| recurring.then_some(component.clone()))
        .collect::<HashSet<_>>();
    let mut needed = island_components.clone();
    let mut frontier = island_components.clone();
    for _ in 0..2 {
        let mut next = HashSet::new();
        for (index, (component, inputs, _)) in invocations.iter().enumerate() {
            if frontier.contains(component) {
                let mut unresolved = false;
                for input in inputs {
                    if let Some(producer) = producers.get(input) {
                        next.insert(producer.clone());
                    } else {
                        unresolved = true;
                    }
                }
                if unresolved
                    && let Some((previous, _, _)) =
                        index.checked_sub(1).and_then(|i| invocations.get(i))
                {
                    next.insert(previous.clone());
                }
            }
        }
        next.retain(|component| !needed.contains(component));
        if next.is_empty() {
            break;
        }
        needed.extend(next.iter().cloned());
        frontier = next;
    }
    needed.retain(|component| !island_components.contains(component));
    needed.retain(|component| recurring_components.contains(component));
    needed
}

pub(crate) type ComponentBindingKey = (String, Vec<(String, Vec<i64>)>);
pub(crate) type ComponentOutputKey = (String, String, Vec<i64>, String);

pub(crate) struct StableComponentBinding {
    /// Co-owns the component session it was created from: ORT frees the bound
    /// state through that session, so it must not be released first. The
    /// `Arc<Session>` inside the binding is what guarantees it, independently of
    /// where this struct is stored or which field of the owner drops when.
    pub(super) binding: IoBinding<'static>,
    pub(super) inputs: Vec<(String, Arc<Value>)>,
    pub(super) outputs: Vec<(String, Arc<Value>)>,
    pub(super) shared_outputs: Vec<(String, usize)>,
    pub(super) output_order: Vec<String>,
    /// The pass this binding's shared service inputs were last written for.
    /// Compared against the pass now running to decide whether a service-held
    /// input has to be re-seeded.
    pub(super) service_generation: PassId,
    /// The capture id this binding replays under, inside its session's
    /// namespace.
    pub(super) graph_id: GraphCaptureId,
    pub(super) captured: bool,
    /// Kept alive because the stable input/output values were allocated from it
    /// and ORT frees them through it. Like `binding`, it co-owns the session.
    pub(super) _allocator: Arc<onnx_genai_ort::Allocator<'static>>,
}

pub(super) fn stable_component_outputs(
    stable: &StableComponentBinding,
) -> anyhow::Result<Vec<(String, Value)>> {
    stable
        .output_order
        .iter()
        .map(|name| {
            let value = if let Some((_, value)) =
                stable.outputs.iter().find(|(output, _)| output == name)
            {
                value
            } else {
                let input_index = match stable
                    .shared_outputs
                    .iter()
                    .find(|(output, _)| output == name)
                {
                    Some((_, input_index)) => *input_index,
                    None => {
                        return Err(anyhow::anyhow!(
                            "stable component output '{name}' is unavailable"
                        ));
                    }
                };
                &stable.inputs[input_index].1
            };
            Value::alias_from_shared_owner(Arc::clone(value), value.shape())
                .map(|value| (name.clone(), value))
                .map_err(Into::into)
        })
        .collect()
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkflowPerformanceDiagnostic {
    pub runs: u64,
    pub total_elapsed_ns: u128,
    pub last_elapsed_ns: u128,
    pub last_ttft_ns: Option<u128>,
    pub last_emit_timestamps_ns: Vec<u128>,
    pub last_loop_iterations: u64,
    pub last_component_invocations: u64,
    pub last_stage_runs: BTreeMap<String, u64>,
    pub last_stage_elapsed_ns: BTreeMap<String, u128>,
    pub last_emit_events: u64,
    pub last_emitted_elements: u64,
    pub last_steps_per_second: f64,
    pub last_elements_per_second: f64,
    pub islands: Vec<ExecutionIslandDiagnostic>,
}

#[derive(Default)]
pub(crate) struct WorkflowPerformanceCounters {
    pub(super) runs: u64,
    pub(super) total_elapsed_ns: u128,
    pub(super) last_elapsed_ns: u128,
    pub(super) last_ttft_ns: Option<u128>,
    pub(super) last_emit_timestamps_ns: Vec<u128>,
    pub(super) last_loop_iterations: u64,
    pub(super) last_component_invocations: u64,
    pub(super) last_stage_runs: BTreeMap<String, u64>,
    pub(super) last_stage_elapsed_ns: BTreeMap<String, u128>,
    pub(super) last_emit_events: u64,
    pub(super) last_emitted_elements: u64,
    pub(super) last_loop_ended_by_predicate: bool,
}

/// Persistent execution state for repeated runs of one compiled workflow.
///
/// Preparing once caches request/literal binding, input validation, symbol
/// resolution, component override validation, and the input value slots. Each
/// execution retains those inputs while discarding transient SSA and emit values.
pub struct WorkflowExecutionPlan<'a> {
    pub(super) engine: &'a WorkflowRuntime,
    pub(super) generation_control: Option<GenerationControl>,
    pub(super) private_host_workspace: bool,
    pub(super) generation_output: Option<GenerationTokenOutput>,
    pub(super) values: PipelineTensors,
    pub(super) input_aliases: HashMap<String, String>,
    pub(super) initial_symbols: HashMap<String, i64>,
    pub(super) dynamic_symbols: std::collections::HashSet<String>,
    pub(super) request_count: usize,
    pub(super) session_id: Option<String>,
    /// Version of the committed baseline used while binding the continuation.
    /// Execution rejects a stale prepared plan after acquiring its lease.
    pub(super) session_turn_version: Option<super::SessionTurnVersion>,
    pub(super) component_overrides: HashMap<String, String>,
    pub(super) max_iterations_only: bool,
    /// Tokens this pass's prompt input carries, when a declared continuation
    /// made them the conversation rather than just this turn's request.
    ///
    /// Kept because the cell this pass publishes is the whole conversation, and
    /// the emitted stream alone is only its last turn.
    pub(super) continued_prompt: Option<Vec<i64>>,
}

#[derive(Default)]
pub(crate) struct WorkflowRunTelemetry {
    pub(super) private_host_workspace: bool,
    pub(super) execution: super::execution_observation::WorkflowExecutionObservation,
    pub(super) started: Option<std::time::Instant>,
    pub(super) first_emit_ns: Option<u128>,
    pub(super) emit_timestamps_ns: Vec<u128>,
    pub(super) max_iterations_only: bool,
    pub(super) loop_iterations: u64,
    /// Whether the loop that produces the package's token stream ended because
    /// its liveness predicate went false, rather than exhausting its bound.
    ///
    /// This is *why generation stopped*, and it is only knowable here: the loop
    /// is the thing that decided. Without it a caller has to guess, and the
    /// guess that was being made was "always the bound", so a workflow that
    /// stopped at EOS reported `MaxTokens`.
    pub(super) loop_ended_by_predicate: bool,
    pub(super) component_invocations: u64,
    pub(super) emit_events: u64,
    pub(super) emitted_elements: u64,
    pub(super) stage_runs: BTreeMap<String, u64>,
    pub(super) stage_elapsed_ns: BTreeMap<String, u128>,
    pub(super) row_outputs: BTreeMap<String, Vec<String>>,
    pub(super) generation_output: Option<GenerationTokenOutput>,
    /// Publications in the transaction working set, keyed by declared output
    /// identity rather than incidental event/value names.
    pub(super) output_publications: BTreeMap<String, u64>,
}

impl WorkflowRunTelemetry {
    /// Telemetry for a pass that starts now.
    ///
    /// The clock starts here rather than at the caller's convenience: `started`
    /// is what the elapsed and time-to-first-token numbers are measured from,
    /// and three call sites setting it by hand is three chances for one of them
    /// to measure something else.
    pub(crate) fn started(max_iterations_only: bool) -> Self {
        Self {
            started: Some(std::time::Instant::now()),
            max_iterations_only,
            ..Self::default()
        }
    }

    pub(super) fn record_stage(&mut self, name: impl Into<String>, elapsed_ns: u128) {
        let name = name.into();
        self.record_stage_ref(&name, elapsed_ns);
    }

    pub(super) fn record_stage_ref(&mut self, name: &str, elapsed_ns: u128) {
        if let Some(runs) = self.stage_runs.get_mut(name) {
            *runs += 1;
        } else {
            self.stage_runs.insert(name.to_owned(), 1);
        }
        if let Some(total) = self.stage_elapsed_ns.get_mut(name) {
            *total += elapsed_ns;
        } else {
            self.stage_elapsed_ns.insert(name.to_owned(), elapsed_ns);
        }
    }

    pub(super) fn record_output_publication(&mut self, output: &str) {
        if let Some(count) = self.output_publications.get_mut(output) {
            *count += 1;
        } else {
            self.output_publications.insert(output.to_owned(), 1);
        }
    }
}

type WorkflowAdapterExecutor = fn(
    &WorkflowRuntime,
    &str,
    &std::collections::BTreeMap<String, String>,
    &std::collections::BTreeMap<String, String>,
    &onnx_genai_metadata::WorkflowComponent,
    &mut PipelineTensors,
    &HashMap<String, i64>,
    &mut HashMap<String, i64>,
) -> anyhow::Result<()>;

pub(super) fn preprocessing_output_scope(
    component: &str,
    declaration: &onnx_genai_metadata::WorkflowComponent,
) -> anyhow::Result<onnx_genai_metadata::extensions::PreprocessingOutputScope> {
    let ComponentImplementation::Adapter { abi, version, .. } = &declaration.implementation else {
        anyhow::bail!(
            "preprocessing component '{component}' must declare an adapter implementation"
        );
    };
    onnx_genai_metadata::extensions::PreprocessingOutputScope::for_adapter(abi, version)
        .map_err(anyhow::Error::msg)
}

pub(super) fn workflow_adapter_registry()
-> &'static HashMap<(&'static str, &'static str), WorkflowAdapterExecutor> {
    static REGISTRY: std::sync::LazyLock<
        HashMap<(&'static str, &'static str), WorkflowAdapterExecutor>,
    > = std::sync::LazyLock::new(|| {
        HashMap::from([
            (
                ("onnx-genai.streaming-audio", "1"),
                streaming_audio::execute as WorkflowAdapterExecutor,
            ),
            (
                ("onnx-genai.image-preprocess", "1"),
                WorkflowRuntime::run_image_preprocess_adapter as WorkflowAdapterExecutor,
            ),
            (
                ("onnx-genai.image-preprocess", "2"),
                WorkflowRuntime::run_image_preprocess_adapter as WorkflowAdapterExecutor,
            ),
            (
                ("onnx-genai.image-preprocess", "3"),
                WorkflowRuntime::run_image_preprocess_adapter as WorkflowAdapterExecutor,
            ),
            (
                ("onnx-genai.video-preprocess", "1"),
                WorkflowRuntime::run_video_preprocess_adapter as WorkflowAdapterExecutor,
            ),
            (
                ("onnx-genai.audio-preprocess", "1"),
                WorkflowRuntime::run_audio_preprocess_adapter as WorkflowAdapterExecutor,
            ),
            (
                ("onnx-genai.audio-preprocess", "2"),
                WorkflowRuntime::run_audio_preprocess_adapter as WorkflowAdapterExecutor,
            ),
            (
                ("onnx-genai.grammar-guidance", "1"),
                WorkflowRuntime::run_grammar_guidance_adapter as WorkflowAdapterExecutor,
            ),
            (
                ("onnx-genai.telemetry", "1"),
                WorkflowRuntime::run_telemetry_adapter as WorkflowAdapterExecutor,
            ),
            (
                ("onnx-genai.parameter-overlay", "1"),
                WorkflowRuntime::run_parameter_overlay_adapter as WorkflowAdapterExecutor,
            ),
            (
                ("onnx-genai.text-assembly", "1"),
                WorkflowRuntime::run_text_assembly_adapter as WorkflowAdapterExecutor,
            ),
        ])
    });
    &REGISTRY
}

pub(crate) fn supports_workflow_adapter(abi: &str, version: &str) -> bool {
    workflow_adapter_registry().contains_key(&(abi, version))
}

pub(super) fn validate_component_overrides(
    workflow: &WorkflowSpec,
    overrides: &HashMap<String, String>,
) -> anyhow::Result<()> {
    for (target_name, replacement_name) in overrides {
        let target = workflow.components.get(target_name).with_context(|| {
            format!("component override target '{target_name}' is not declared by the package")
        })?;
        if !target.application_overridable {
            anyhow::bail!(
                "workflow component '{target_name}' does not allow application replacement"
            );
        }
        let replacement = workflow.components.get(replacement_name).with_context(|| {
            format!("replacement component '{replacement_name}' is not declared by the package")
        })?;
        if !matches!(
            target.implementation,
            ComponentImplementation::Onnx { .. } | ComponentImplementation::Graph
        ) || !matches!(
            replacement.implementation,
            ComponentImplementation::Onnx { .. } | ComponentImplementation::Graph
        ) {
            anyhow::bail!(
                "component override '{target_name}' -> '{replacement_name}' requires ONNX components"
            );
        }
        let target_contract = target.contract.as_ref().with_context(|| {
            format!("overridable component '{target_name}' has no versioned contract")
        })?;
        let replacement_contract = replacement.contract.as_ref().with_context(|| {
            format!("replacement component '{replacement_name}' has no versioned contract")
        })?;
        if target_contract.id != replacement_contract.id
            || target_contract.version != replacement_contract.version
        {
            anyhow::bail!(
                "replacement component '{replacement_name}' has contract {}@{}, expected {}@{} \
                 for '{target_name}'",
                replacement_contract.id,
                replacement_contract.version,
                target_contract.id,
                target_contract.version
            );
        }
        if target_contract
            .bindings
            .keys()
            .collect::<std::collections::BTreeSet<_>>()
            != replacement_contract
                .bindings
                .keys()
                .collect::<std::collections::BTreeSet<_>>()
        {
            anyhow::bail!(
                "replacement component '{replacement_name}' does not implement the complete \
                 semantic port ABI of '{target_name}'"
            );
        }
        if target.effects != replacement.effects {
            anyhow::bail!(
                "replacement component '{replacement_name}' does not match the effect ABI of \
                 '{target_name}'"
            );
        }
        validate_replacement_port_contracts(target_name, target, replacement_name, replacement)?;
    }
    Ok(())
}

pub(super) fn validate_replacement_port_contracts(
    target_name: &str,
    target: &onnx_genai_metadata::WorkflowComponent,
    replacement_name: &str,
    replacement: &onnx_genai_metadata::WorkflowComponent,
) -> anyhow::Result<()> {
    let target_bindings = &target
        .contract
        .as_ref()
        .with_context(|| format!("overridable component '{target_name}' has no contract"))?
        .bindings;
    let replacement_bindings = &replacement
        .contract
        .as_ref()
        .with_context(|| format!("replacement component '{replacement_name}' has no contract"))?
        .bindings;
    for (role, target_port) in target_bindings {
        let replacement_port = &replacement_bindings[role];
        let target_input = target.ports.inputs.get(target_port);
        let replacement_input = replacement.ports.inputs.get(replacement_port);
        let target_output = target.ports.outputs.get(target_port);
        let replacement_output = replacement.ports.outputs.get(replacement_port);
        if target_input.is_some() != replacement_input.is_some()
            || target_output.is_some() != replacement_output.is_some()
        {
            anyhow::bail!(
                "replacement component '{replacement_name}' semantic port '{role}' has a \
                 different direction from '{target_name}'"
            );
        }
        if let (Some(expected), Some(actual)) = (target_input, replacement_input)
            && expected != actual
        {
            anyhow::bail!(
                "replacement component '{replacement_name}' input '{replacement_port}' is \
                 incompatible with '{target_name}.{target_port}'"
            );
        }
        if let (Some(expected), Some(actual)) = (target_output, replacement_output)
            && expected != actual
        {
            anyhow::bail!(
                "replacement component '{replacement_name}' output '{replacement_port}' is \
                 incompatible with '{target_name}.{target_port}'"
            );
        }
    }
    Ok(())
}

pub(super) fn resolve_component_invocation<'a>(
    workflow: &'a WorkflowSpec,
    component: &'a str,
    declaration: &'a onnx_genai_metadata::WorkflowComponent,
    inputs: &'a std::collections::BTreeMap<String, String>,
    outputs: &'a std::collections::BTreeMap<String, String>,
    overrides: &HashMap<String, String>,
) -> anyhow::Result<ResolvedComponentInvocation<'a>> {
    let Some(replacement_name) = overrides.get(component) else {
        return Ok((
            component,
            declaration,
            std::borrow::Cow::Borrowed(inputs),
            std::borrow::Cow::Borrowed(outputs),
        ));
    };
    let (replacement_name, replacement) = workflow
        .components
        .get_key_value(replacement_name)
        .with_context(|| format!("replacement component '{replacement_name}' is undeclared"))?;
    let target_bindings = &declaration
        .contract
        .as_ref()
        .with_context(|| format!("overridable component '{component}' has no contract"))?
        .bindings;
    let replacement_bindings = &replacement
        .contract
        .as_ref()
        .with_context(|| format!("replacement component '{replacement_name}' has no contract"))?
        .bindings;
    let remap = |ports: &std::collections::BTreeMap<String, String>| {
        ports
            .iter()
            .map(|(port, value)| {
                let role = target_bindings
                    .iter()
                    .find_map(|(role, bound)| (bound == port).then_some(role))
                    .with_context(|| {
                        format!(
                            "overridable component '{component}' invoked port '{port}' is not \
                             covered by its semantic contract ABI"
                        )
                    })?;
                let replacement_port = replacement_bindings.get(role).with_context(|| {
                    format!(
                        "replacement component '{replacement_name}' has no binding for semantic \
                         port '{role}'"
                    )
                })?;
                Ok((replacement_port.clone(), value.clone()))
            })
            .collect::<anyhow::Result<std::collections::BTreeMap<_, _>>>()
    };
    Ok((
        replacement_name.as_str(),
        replacement,
        std::borrow::Cow::Owned(remap(inputs)?),
        std::borrow::Cow::Owned(remap(outputs)?),
    ))
}

pub(super) fn session_state_value_name(cell: &str) -> String {
    format!("__session_state.{cell}")
}

/// The one cell whose lease says a conversation rejoins the next invocation
/// through the prompt binding.
///
/// Validation admits at most one, so this returns the first rather than
/// choosing between two: a package with two conversations was refused before it
/// ever loaded.
pub(crate) fn workflow_prompt_continuation<'a>(
    state_plan: &'a onnx_genai_metadata::state_plan::ResolvedStatePlan,
    workflow: &'a WorkflowSpec,
) -> Option<(
    &'a str,
    &'a str,
    &'a str,
    &'a onnx_genai_metadata::WorkflowStateCell,
)> {
    state_plan.session_cells().find_map(|(cell, state)| {
        let onnx_genai_metadata::state_plan::StateFinalWriter::Continuation {
            prompt_input,
            output,
        } = state.final_writer.as_ref()?
        else {
            return None;
        };
        workflow
            .state
            .get(cell)
            .map(|declaration| (cell, prompt_input.as_str(), output.as_str(), declaration))
    })
}

/// The declared upper bound on a continuation cell's length.
///
/// The validator makes the bound mandatory on a continuation and requires it to
/// name a declared workflow input, so the value is bound before the pass starts
/// and is knowable both when a turn is admitted and when it completes. Reading
/// it here is what makes that statement load-bearing rather than decorative:
/// nothing else checks it, because a continuation is deliberately not
/// loop-carried and so never reaches the carry path's recurrence check.
///
/// A missing value is an error, not a skipped check. Returning "no bound" for a
/// symbol the document named would be the silent version of the failure this
/// exists to prevent.
pub(super) fn continuation_bound(
    cell: &str,
    state: &onnx_genai_metadata::WorkflowStateCell,
    values: &PipelineTensors,
) -> anyhow::Result<usize> {
    let max = match &state.recurrence {
        onnx_genai_metadata::ShapeRecurrence::Growing { max, .. }
        | onnx_genai_metadata::ShapeRecurrence::Bounded { max, .. } => max,
        onnx_genai_metadata::ShapeRecurrence::Invariant => anyhow::bail!(
            "session continuation state '{cell}' declares no growth bound, but a conversation \
             grows with every turn"
        ),
    };
    // Per-row bounds would be several conversations; a session is one, so the
    // narrowest row is the bound the conversation has to keep.
    workflow_usize_rows(values, max)?
        .into_iter()
        .min()
        .with_context(|| {
            format!("session continuation state '{cell}' bound '{max}' carries no value")
        })
}

/// Read the tokens a session-scoped continuation cell holds, as a flat row.
pub(super) fn continuation_tokens(value: &Value) -> anyhow::Result<Vec<i64>> {
    let shape = value.shape();
    let rows = if shape.len() >= 2 { shape[0] } else { 1 };
    anyhow::ensure!(
        rows == 1,
        "a session continues one conversation, but its state holds {rows} batch rows"
    );
    Ok(value.to_vec_i64()?)
}

/// Holds a session's exclusive lease for the length of one pass.
///
/// A lease declared `policy: exclusive` means one writer. Two turns that both
/// read the conversation before either writes it would leave the loser's prompt
/// and generation nowhere, and nothing would report that they were lost. The
/// guard is released on drop, so a pass that fails or panics does not strand the
/// session.
pub(crate) struct SessionLeaseGuard<'a> {
    leases: &'a RefCell<std::collections::HashSet<String>>,
    session: String,
}

impl<'a> SessionLeaseGuard<'a> {
    pub(crate) fn acquire(
        leases: &'a RefCell<std::collections::HashSet<String>>,
        session: &str,
    ) -> anyhow::Result<Self> {
        if !leases.borrow_mut().insert(session.to_string()) {
            return Err(
                crate::engine::PackageExecutionError::ExclusiveLeaseConflict {
                    session: session.to_string(),
                }
                .into(),
            );
        }
        Ok(Self {
            leases,
            session: session.to_string(),
        })
    }
}

impl Drop for SessionLeaseGuard<'_> {
    fn drop(&mut self) {
        self.leases.borrow_mut().remove(&self.session);
    }
}

/// Tokens a pass published to one declared output.
///
/// This is the same selection [`super::PipelineOutputs`] makes and that the
/// generate path reads — the aggregate value when the pass published one,
/// otherwise the single request row. A conversation accumulates what a turn
/// generated, and reading it by a second rule would let the session and the
/// caller disagree about what was said.
///
/// A tokens output published as `mode: event` has no aggregate and no row, and
/// the generate path already refuses such a package; there is nothing to
/// accumulate here that a caller ever received.
pub(super) fn published_conversation_tokens(
    values: &PipelineTensors,
    row_outputs: &BTreeMap<String, Vec<String>>,
    output: &str,
) -> anyhow::Result<Vec<i64>> {
    if let Some(value) = values.get(output) {
        return continuation_tokens(value);
    }
    let rows = row_outputs.get(output).map(Vec::as_slice).unwrap_or(&[]);
    anyhow::ensure!(
        rows.len() <= 1,
        "a session continues one conversation, but this pass published {} request rows to \
         '{output}'",
        rows.len()
    );
    match rows.first().and_then(|name| values.get(name)) {
        Some(value) => continuation_tokens(value),
        None => Ok(Vec::new()),
    }
}

/// Whether this workflow declares semantic state a session can carry.
///
/// Session admission asks the same resolved plan the executor consumes.  It
/// must not recreate a specialized carrier classification, because that could
/// admit a state set different from the set the turn snapshots and commits.
pub fn workflow_carries_session_state(workflow: &WorkflowSpec) -> bool {
    onnx_genai_metadata::state_plan::resolve_state_plan(workflow)
        .session_cells()
        .any(|(_, state)| state.transaction.required)
}
