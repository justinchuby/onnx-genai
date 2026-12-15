//! Universal typed workflow interpreter.
use onnx_genai_ort::OrtValueExt as _;

use std::collections::BTreeMap;

use super::output::OutputPublicationJournal;
use super::runtime_state::{GraphCaptureId, PassId};
use super::turn_transaction::{
    TurnAbortReason, TurnPublicationMode, TurnStateBaseline, TurnTransaction,
};
use super::*;
use crate::decode::clone_value;
use onnx_genai_metadata::{StateAliasing, StatePortAccess};
use onnx_genai_ort::{IoBinding, Session};
#[path = "../streaming_audio.rs"]
mod streaming_audio;

type ResolvedComponentInvocation<'a> = (
    &'a str,
    &'a onnx_genai_metadata::WorkflowComponent,
    std::collections::BTreeMap<String, String>,
    std::collections::BTreeMap<String, String>,
);

struct ActiveAdapterContextGuard<'a>(
    &'a std::cell::RefCell<Option<super::adapters::AdapterRunContext>>,
);

impl Drop for ActiveAdapterContextGuard<'_> {
    fn drop(&mut self) {
        self.0.borrow_mut().take();
    }
}

/// Prefix of the error a workflow raises when a required package input was
/// never supplied.
///
/// A front end turns this into advice about the attachment the caller most
/// likely forgot, so the wording is shared rather than matched by hand: the
/// message and its recognizer cannot drift apart if they name the same
/// constant.
pub const MISSING_REQUIRED_INPUT: &str = "required workflow package input ";

/// True when `error`, or anything it wraps, is a required package input the
/// request never supplied.
pub fn is_missing_required_input(error: &anyhow::Error) -> bool {
    error
        .chain()
        .any(|cause| cause.to_string().starts_with(MISSING_REQUIRED_INPUT))
}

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
    binding: IoBinding<'static>,
    inputs: Vec<(String, Arc<Value>)>,
    outputs: Vec<(String, Arc<Value>)>,
    shared_outputs: Vec<(String, usize)>,
    output_order: Vec<String>,
    /// The pass this binding's shared service inputs were last written for.
    /// Compared against the pass now running to decide whether a service-held
    /// input has to be re-seeded.
    service_generation: PassId,
    /// The capture id this binding replays under, inside its session's
    /// namespace.
    graph_id: GraphCaptureId,
    captured: bool,
    /// Kept alive because the stable input/output values were allocated from it
    /// and ORT frees them through it. Like `binding`, it co-owns the session.
    _allocator: Arc<onnx_genai_ort::Allocator<'static>>,
}

fn stable_component_outputs(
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
    runs: u64,
    total_elapsed_ns: u128,
    last_elapsed_ns: u128,
    last_ttft_ns: Option<u128>,
    last_emit_timestamps_ns: Vec<u128>,
    last_loop_iterations: u64,
    last_component_invocations: u64,
    last_stage_runs: BTreeMap<String, u64>,
    last_stage_elapsed_ns: BTreeMap<String, u128>,
    last_emit_events: u64,
    last_emitted_elements: u64,
    last_loop_ended_by_predicate: bool,
}

/// Persistent execution state for repeated runs of one compiled workflow.
///
/// Preparing once caches request/literal binding, input validation, symbol
/// resolution, component override validation, and the input value slots. Each
/// execution retains those inputs while discarding transient SSA and emit values.
pub struct WorkflowExecutionPlan<'a> {
    engine: &'a WorkflowRuntime,
    generation_control: Option<GenerationControl>,
    private_host_workspace: bool,
    generation_output: Option<GenerationTokenOutput>,
    values: PipelineTensors,
    input_aliases: HashMap<String, String>,
    initial_symbols: HashMap<String, i64>,
    dynamic_symbols: std::collections::HashSet<String>,
    request_count: usize,
    session_id: Option<String>,
    /// Version of the committed baseline used while binding the continuation.
    /// Execution rejects a stale prepared plan after acquiring its lease.
    session_turn_version: Option<super::SessionTurnVersion>,
    component_overrides: HashMap<String, String>,
    max_iterations_only: bool,
    /// Tokens this pass's prompt input carries, when a declared continuation
    /// made them the conversation rather than just this turn's request.
    ///
    /// Kept because the cell this pass publishes is the whole conversation, and
    /// the emitted stream alone is only its last turn.
    continued_prompt: Option<Vec<i64>>,
}

#[derive(Default)]
pub(crate) struct WorkflowRunTelemetry {
    private_host_workspace: bool,
    execution: super::execution_observation::WorkflowExecutionObservation,
    started: Option<std::time::Instant>,
    first_emit_ns: Option<u128>,
    emit_timestamps_ns: Vec<u128>,
    max_iterations_only: bool,
    loop_iterations: u64,
    /// Whether the loop that produces the package's token stream ended because
    /// its liveness predicate went false, rather than exhausting its bound.
    ///
    /// This is *why generation stopped*, and it is only knowable here: the loop
    /// is the thing that decided. Without it a caller has to guess, and the
    /// guess that was being made was "always the bound", so a workflow that
    /// stopped at EOS reported `MaxTokens`.
    loop_ended_by_predicate: bool,
    component_invocations: u64,
    emit_events: u64,
    emitted_elements: u64,
    stage_runs: BTreeMap<String, u64>,
    stage_elapsed_ns: BTreeMap<String, u128>,
    row_outputs: BTreeMap<String, Vec<String>>,
    generation_output: Option<GenerationTokenOutput>,
    /// Publications in the transaction working set, keyed by declared output
    /// identity rather than incidental event/value names.
    output_publications: BTreeMap<String, u64>,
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

    fn record_stage(&mut self, name: impl Into<String>, elapsed_ns: u128) {
        let name = name.into();
        *self.stage_runs.entry(name.clone()).or_default() += 1;
        *self.stage_elapsed_ns.entry(name).or_default() += elapsed_ns;
    }

    fn record_output_publication(&mut self, output: &str) {
        *self
            .output_publications
            .entry(output.to_string())
            .or_default() += 1;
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

fn preprocessing_output_scope(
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

fn workflow_adapter_registry()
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

pub(super) fn supports_workflow_adapter(abi: &str, version: &str) -> bool {
    workflow_adapter_registry().contains_key(&(abi, version))
}

fn validate_component_overrides(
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

fn validate_replacement_port_contracts(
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

fn resolve_component_invocation<'a>(
    workflow: &'a WorkflowSpec,
    component: &'a str,
    declaration: &'a onnx_genai_metadata::WorkflowComponent,
    inputs: &std::collections::BTreeMap<String, String>,
    outputs: &std::collections::BTreeMap<String, String>,
    overrides: &HashMap<String, String>,
) -> anyhow::Result<ResolvedComponentInvocation<'a>> {
    let Some(replacement_name) = overrides.get(component) else {
        return Ok((component, declaration, inputs.clone(), outputs.clone()));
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
        remap(inputs)?,
        remap(outputs)?,
    ))
}

fn session_state_value_name(cell: &str) -> String {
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
fn continuation_bound(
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
fn continuation_tokens(value: &Value) -> anyhow::Result<Vec<i64>> {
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
pub(super) struct SessionLeaseGuard<'a> {
    leases: &'a RefCell<std::collections::HashSet<String>>,
    session: String,
}

impl<'a> SessionLeaseGuard<'a> {
    pub(super) fn acquire(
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
fn published_conversation_tokens(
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

impl WorkflowRuntime {
    fn materialize_workflow_value_copy(&self, value: &Value) -> anyhow::Result<Value> {
        if value.is_host_resident()? {
            return clone_value(value);
        }
        // Every device→host copy this runtime performs goes through here, which
        // is why the count lives here and not at the call sites: a new caller
        // is counted without having to remember to count itself.
        self.worker.counters.host_staging_count.set(
            self.worker
                .counters
                .host_staging_count
                .get()
                .saturating_add(1),
        );
        let device_id = value.device_id()?;
        if let Some(island) = self
            .backend
            .execution_islands
            .iter()
            .find(|island| island.cuda_device_id() == Some(device_id))
        {
            return island.materialize_host(value);
        }
        // Native backend: no execution islands exist, but a native component may
        // still hand back a device-resident value. Materialize it to host with a
        // standalone device→host copy (the interpreter's host-policy boundaries
        // — branch predicates, adapters, emit — need host bytes).
        value
            .to_host_from_cuda(device_id)
            .with_context(|| format!("failed to materialize CUDA device {device_id} value to host"))
    }

    fn materialize_workflow_value(
        &self,
        values: &mut PipelineTensors,
        name: &str,
    ) -> anyhow::Result<()> {
        let value = values
            .get(name)
            .with_context(|| format!("workflow value '{name}' is unavailable"))?;
        if value.is_host_resident()? {
            return Ok(());
        }
        let device_id = value.device_id()?;
        let host = if let Some(island) = self
            .backend
            .execution_islands
            .iter()
            .find(|island| island.cuda_device_id() == Some(device_id))
        {
            island.materialize_host(value)?
        } else {
            // Native backend: no islands; standalone device→host copy.
            value.to_host_from_cuda(device_id).with_context(|| {
                format!("failed to materialize CUDA device {device_id} value '{name}' to host")
            })?
        };
        values.insert(name.to_string(), host);
        Ok(())
    }

    pub(crate) fn package_outputs(
        &self,
        mut values: PipelineTensors,
        row_outputs: BTreeMap<String, Vec<String>>,
        publications: Vec<WorkflowOutputPublication>,
    ) -> PipelineOutputs {
        let mut outputs = PipelineTensors::new();
        for output in self.plan.workflow.outputs.keys() {
            let row_prefix = format!("{output}.row.");
            let event_prefix = format!("{output}.");
            let names = values
                .keys()
                .filter(|name| {
                    *name == output
                        || name.starts_with(&row_prefix)
                        || (name.starts_with(&event_prefix)
                            && name[event_prefix.len()..]
                                .chars()
                                .all(|character| character.is_ascii_digit()))
                })
                .cloned()
                .collect::<Vec<_>>();
            for name in names {
                if let Some(value) = values.remove(&name) {
                    outputs.insert(name, value);
                }
            }
        }
        PipelineOutputs {
            tensors: outputs,
            rows: row_outputs,
            publications,
        }
    }
    /// Why the last generation stopped.
    ///
    /// `true` when the outermost loop's liveness predicate went false — the
    /// model's own stop — and `false` when it exhausted its iteration bound.
    /// Read by the generate path so a composite workflow reports the reason it
    /// actually finished for.
    pub(crate) fn last_generation_ended_by_predicate(&self) -> bool {
        self.worker
            .counters
            .workflow_performance
            .borrow()
            .last_loop_ended_by_predicate
    }

    /// Mint the same transaction identity used by generic workflow turns.
    /// Specialized decoder participants consume this rather than establishing a
    /// parallel transaction namespace.
    pub(crate) fn next_turn_transaction_id(&self) -> TurnTransactionId {
        self.worker.next_turn_transaction_id()
    }

    pub fn workflow_performance_diagnostic(&self) -> WorkflowPerformanceDiagnostic {
        let counters = self.worker.counters.workflow_performance.borrow();
        let elapsed_seconds = counters.last_elapsed_ns as f64 / 1_000_000_000.0;
        WorkflowPerformanceDiagnostic {
            runs: counters.runs,
            total_elapsed_ns: counters.total_elapsed_ns,
            last_elapsed_ns: counters.last_elapsed_ns,
            last_ttft_ns: counters.last_ttft_ns,
            last_emit_timestamps_ns: counters.last_emit_timestamps_ns.clone(),
            last_loop_iterations: counters.last_loop_iterations,
            last_component_invocations: counters.last_component_invocations,
            last_stage_runs: counters.last_stage_runs.clone(),
            last_stage_elapsed_ns: counters.last_stage_elapsed_ns.clone(),
            last_emit_events: counters.last_emit_events,
            last_emitted_elements: counters.last_emitted_elements,
            last_steps_per_second: if elapsed_seconds > 0.0 {
                counters.last_loop_iterations as f64 / elapsed_seconds
            } else {
                0.0
            },
            last_elements_per_second: if elapsed_seconds > 0.0 {
                counters.last_emitted_elements as f64 / elapsed_seconds
            } else {
                0.0
            },
            islands: self.execution_island_diagnostics(),
        }
    }

    pub(crate) fn run_workflow(
        &self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineTensors> {
        WorkflowExecutionPlan::new(self, request)?.execute()
    }

    pub(crate) fn run_workflow_outputs(
        &self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineOutputs> {
        WorkflowExecutionPlan::new(self, request)?.execute_outputs()
    }

    pub(crate) fn validate_private_workflow_capability(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            cfg!(feature = "native-backend")
                && self.plan.decode_backend == EngineDecodeBackend::Native,
            "pipeline.workflow.storage_policy private_host requires the Native synchronous Host backend in this build; select --backend native --device cpu or use a reusable workflow on an explicitly supported backend (ORT private storage is not implemented)"
        );
        anyhow::ensure!(
            self.plan.workflow.storage_policy
                == onnx_genai_metadata::WorkflowStoragePolicy::PrivateHost,
            "private tensor workflow invocation requires pipeline.workflow.storage_policy: private_host; declare its actual storage capability before loading"
        );
        anyhow::ensure!(
            self.plan.workflow.state.is_empty() && self.plan.workflow.effects.is_empty(),
            "private tensor workflow execution requires no state cells or external effects; author a stateless head workflow"
        );
        #[cfg(feature = "native-backend")]
        if self.plan.decode_backend == EngineDecodeBackend::Native {
            fn collect(
                steps: &[onnx_genai_metadata::WorkflowStep],
                names: &mut std::collections::BTreeSet<String>,
            ) {
                use onnx_genai_metadata::WorkflowStep;
                for step in steps {
                    match step {
                        WorkflowStep::Invoke { component, .. } => {
                            names.insert(component.clone());
                        }
                        WorkflowStep::Sequence { steps } => collect(steps, names),
                        WorkflowStep::Loop { setup, steps, .. } => {
                            collect(setup, names);
                            collect(steps, names);
                        }
                        WorkflowStep::Branch { cases, default, .. } => {
                            for case in cases.values() {
                                collect(std::slice::from_ref(case), names);
                            }
                            if let Some(case) = default {
                                collect(std::slice::from_ref(case.as_ref()), names);
                            }
                        }
                        WorkflowStep::Emit { .. } => {}
                    }
                }
            }
            let mut names = std::collections::BTreeSet::new();
            collect(&self.plan.workflow.steps, &mut names);
            if let Some(components) = &self.backend.native_components {
                components
                    .borrow()
                    .validate_private_host_components(&names)?;
            }
        }
        Ok(())
    }

    pub(crate) fn run_workflow_retained(
        &self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineTensors> {
        let mut plan = WorkflowExecutionPlan::new(self, request)?;
        let (mut values, _) = plan.execute_retained()?;
        // The plan retains canonical inputs for replay. A retained run returns
        // the complete execution view, so fold the unchanged source bindings
        // in beside values produced by the pass.
        for (name, value) in std::mem::take(&mut plan.values) {
            values.entry(name).or_insert(value);
        }
        // Declared package outputs were materialized before the transaction
        // committed. Internal SSA values remain where their backend produced
        // them, so a native-CUDA proposal chain keeps its carries and borrowed
        // shared-KV device-resident.
        Ok(values)
    }
}

impl WorkflowRuntime {
    /// Adapter changes are safe when the only retained state is replayed token
    /// history. Every adapter-dependent tensor is then rebuilt for this turn.
    pub(crate) fn supports_adapter_sessions(&self) -> bool {
        let history = workflow_prompt_continuation(
            self.plan.compiled_workflow.state_plan(),
            &self.plan.workflow,
        )
        .map(|(name, _, _, _)| name);
        self.plan
            .compiled_workflow
            .state_plan()
            .session_cells()
            .all(|(name, _)| Some(name) == history)
    }

    /// Rejoin a session's conversation to this turn's prompt.
    ///
    /// Returns the request the pass actually runs and, when a continuation
    /// applies, the token row the prompt input now carries. A request with no
    /// session, or a package declaring no continuation, is returned untouched —
    /// stateless generation is the same execution it always was, and this is
    /// where that is guaranteed rather than in each caller.
    pub(super) fn continue_session_prompt(
        &self,
        request: GenerateRequest,
        session_id: Option<&str>,
    ) -> anyhow::Result<(GenerateRequest, Option<Vec<i64>>)> {
        let Some((cell, _, _, _)) = workflow_prompt_continuation(
            self.plan.compiled_workflow.state_plan(),
            &self.plan.workflow,
        ) else {
            return Ok((request, None));
        };
        let Some(session_id) = session_id else {
            return Ok((request, None));
        };
        let history = match self
            .worker
            .session_state
            .borrow()
            .get_cell(session_id, cell)
        {
            Some(value) => continuation_tokens(value)
                .with_context(|| format!("session state '{cell}' is not a conversation"))?,
            None => Vec::new(),
        };
        let turn: Vec<i64> = match &request.prompt {
            GeneratePrompt::TokenIds(tokens) => {
                tokens.iter().map(|token| i64::from(*token)).collect()
            }
            GeneratePrompt::TokenRows(rows) => {
                anyhow::ensure!(
                    rows.len() == 1,
                    "a session continues one conversation, but this request carries {} prompt \
                     rows; batch several requests instead of several rows in a session",
                    rows.len()
                );
                rows[0].iter().map(|token| i64::from(*token)).collect()
            }
            GeneratePrompt::Text(_) => anyhow::bail!(
                "a session-continued prompt must reach the workflow as token ids; this request \
                 still carries text"
            ),
        };
        let mut conversation: Vec<i64> = history;
        conversation.extend_from_slice(&turn);
        let tokens = conversation
            .iter()
            .map(|token| u32::try_from(*token))
            .collect::<Result<Vec<_>, _>>()
            .context("a conversation token id does not fit the prompt token type")?;
        Ok((
            GenerateRequest {
                prompt: GeneratePrompt::TokenIds(tokens),
                options: request.options,
            },
            Some(conversation),
        ))
    }
}

#[derive(Clone)]
struct GenerationTokenOutput {
    name: String,
    request_axis: Option<usize>,
    selected_row: Option<usize>,
}

impl GenerationTokenOutput {
    fn new(
        name: &str,
        contract: &onnx_genai_metadata::TensorContract,
        servingless: bool,
    ) -> anyhow::Result<Self> {
        let layout = &contract.batch_layout;
        let expansion = layout.request_expansion_factor();
        anyhow::ensure!(
            expansion == 1,
            "generation cannot flatten output '{name}' with request expansion factor \
             {expansion}; reduce to one physical token stream or use the tensor workflow API"
        );
        Ok(Self {
            name: name.to_string(),
            request_axis: layout.request_axis().or_else(|| {
                // Legacy dense token outputs can declare [1, sequence] as shared.
                (servingless && layout.is_shared() && contract.rank() == 2).then_some(0)
            }),
            selected_row: None,
        })
    }

    /// Flattening is only lossless for one publication stream, one row and
    /// one physical lane. Check the accumulated extent before observing a chunk.
    fn validate_chunk(
        &mut self,
        row: Option<usize>,
        chunk: &Value,
        previous: Option<&Value>,
        mode: &WorkflowEmitMode,
        axis: Option<usize>,
    ) -> anyhow::Result<()> {
        let output = &self.name;
        if let Some(request_axis) = self.request_axis {
            let extent = |value: &Value| {
                value.shape().get(request_axis).copied().with_context(|| {
                    format!(
                        "generation output '{output}' request axis {request_axis} is missing \
                         from payload shape {:?}; repair the output contract",
                        value.shape()
                    )
                })
            };
            let chunk_extent = i128::from(extent(chunk)?);
            let accumulated_extent = if let Some(previous) =
                previous.filter(|_| matches!(mode, WorkflowEmitMode::Append))
            {
                let previous_extent = i128::from(extent(previous)?);
                if append_axis(axis, chunk) == request_axis {
                    previous_extent + chunk_extent
                } else {
                    previous_extent
                }
            } else {
                chunk_extent
            };
            anyhow::ensure!(
                chunk_extent == 1 && accumulated_extent == 1,
                "generation cannot flatten output '{output}': request axis {request_axis} has \
                 observed extent {accumulated_extent} (chunk extent {chunk_extent}), expected 1; \
                 append along the token axis, reduce to one physical lane, or use the tensor \
                 workflow API"
            );
        }
        if let Some(row) = row {
            let selected = self.selected_row.get_or_insert(row);
            anyhow::ensure!(
                *selected == row,
                "generation cannot flatten multi-row ragged output '{output}' (rows {selected} \
                 and {row}); consume semantic row streams with the tensor workflow API instead"
            );
        }
        Ok(())
    }

    fn servingless_contract_is_single_lane(
        &self,
        contract: &onnx_genai_metadata::TensorContract,
        symbols: &HashMap<String, i64>,
    ) -> anyhow::Result<bool> {
        let Some(axis) = self.request_axis else {
            return Ok(contract.batch_layout.is_shared() && contract.rank() <= 1);
        };
        let output = &self.name;
        let dimension = contract.shape.get(axis).with_context(|| {
            format!(
                "generation output '{output}' request axis {axis} exceeds rank {}; \
                 repair the workflow output contract",
                contract.rank()
            )
        })?;
        let extent = match dimension {
            TensorDimension::Fixed(extent) => Some(extent),
            TensorDimension::Symbol(symbol) => symbols.get(symbol),
            TensorDimension::Any => None,
        };
        let Some(&extent) = extent else {
            return Ok(false);
        };
        anyhow::ensure!(
            extent >= 0,
            "generation output '{output}' request axis {axis} has negative extent {extent}; \
             repair the workflow output contract"
        );
        Ok(extent == 1)
    }
}

impl<'a> WorkflowExecutionPlan<'a> {
    pub(crate) fn new(
        engine: &'a WorkflowRuntime,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<Self> {
        engine.reject_candidate_tree_raw_execution("WorkflowExecutionPlan::new")?;
        engine.reject_dflash_raw_execution("WorkflowExecutionPlan::new")?;
        Self::new_hosted(engine, request, &[])
    }

    pub(super) fn new_candidate_tree_driver(
        engine: &'a WorkflowRuntime,
        mut request: PipelineGenerateRequest,
    ) -> anyhow::Result<Self> {
        engine.require_execution_admitted()?;
        // The specialized host owns its control's semantic commit race.
        request.generation_control = None;
        let plan = Self::new_hosted(engine, request, &[])?;
        // The specialized driver publishes its typed token stream directly;
        // it does not consume a generic workflow Emit output declaration.
        anyhow::ensure!(
            plan.request_count == 1,
            "specialized generation requires one logical request; use the batch generation API for multiple requests"
        );
        Ok(plan)
    }

    pub(super) fn new_dflash_driver(
        engine: &'a WorkflowRuntime,
        mut request: PipelineGenerateRequest,
    ) -> anyhow::Result<Self> {
        engine.require_execution_admitted()?;
        request.generation_control = None;
        let plan = Self::new_hosted(engine, request, &[])?;
        // The specialized driver publishes its typed token stream directly;
        // it does not consume a generic workflow Emit output declaration.
        anyhow::ensure!(
            plan.request_count == 1,
            "specialized generation requires one logical request; use the batch generation API for multiple requests"
        );
        Ok(plan)
    }

    /// Consume a prepared request before execution and return exactly the
    /// package inputs it resolved.  Runtime-owned execution constructs use
    /// this to run their component sessions directly; exposing a pre-bound
    /// map avoids a first generic pass whose effects would already be
    /// committed before the construct's transaction is admitted.
    pub(crate) fn into_bound_values(
        self,
    ) -> (
        PipelineTensors,
        Option<String>,
        Option<super::SessionTurnVersion>,
    ) {
        (self.values, self.session_id, self.session_turn_version)
    }

    pub(crate) fn ensure_single_stream_generation(&mut self) -> anyhow::Result<()> {
        let workflow = &self.engine.plan.workflow;
        let (output, output_contract) = workflow
            .outputs
            .iter()
            .find(|(_, output)| output.role == WorkflowOutputRole::Tokens)
            .context("generation requires one package output with role: tokens")?;
        let generation_output = GenerationTokenOutput::new(
            output,
            &output_contract.contract,
            workflow.serving.is_none(),
        )?;
        if let Some(serving) = workflow.serving.as_ref() {
            let active = workflow
                .state
                .get(&serving.active)
                .map_or(serving.active.as_str(), |state| state.initializer.as_str());
            let active_rows = workflow_bool_rows(&self.values, active)?;
            let row_plan = workflow_row_plan(workflow, &self.values, self.request_count)?;
            let active_requests = active_generation_request_count(
                &active_rows,
                row_plan.as_ref(),
                self.request_count,
            )?;
            anyhow::ensure!(
                active_requests <= 1,
                "generation cannot flatten multi-row ragged output '{output}'; consume semantic row \
                 streams with the tensor workflow API instead"
            );
        } else {
            anyhow::ensure!(
                self.request_count <= 1,
                "generation has {} logical requests but workflow output '{output}' has no serving \
                 contract to preserve separate token streams; use the tensor workflow API for \
                 batching or author a serving contract",
                self.request_count
            );
            anyhow::ensure!(
                generation_output.servingless_contract_is_single_lane(
                    &output_contract.contract,
                    &self.initial_symbols,
                )?,
                "generation cannot prove that serving-less workflow output '{output}' describes \
                 exactly one token stream from its '{}' batch layout; use the tensor workflow API \
                 or author a single-request output contract",
                output_contract.contract.batch_layout.kind_name()
            );
        }
        // Generate has no stream selector. Resolve the identity before any token
        // observer sees data, not after two streams have shared an accumulator.
        let mut streams = std::collections::BTreeSet::new();
        for_each_workflow_emit(self.engine.plan.compiled_workflow.graph(), &mut |emit| {
            if let WorkflowNode::Emit {
                output: target,
                stream,
                ..
            } = emit
                && target == output
            {
                streams.insert(stream.as_deref().unwrap_or(output.as_str()));
            }
        });
        anyhow::ensure!(
            streams.len() == 1,
            "generation requires exactly one token stream for output '{output}', but the \
             workflow declares {streams:?}; select one stream in the workflow or use the \
             tensor workflow API"
        );
        self.generation_output = Some(generation_output);
        Ok(())
    }

    /// Prepare a pass in which `hosted` contracts are executed by the caller.
    ///
    /// The contract list is the caller's statement about what it can run, and
    /// it is the only thing that makes a declared input optional here: an input
    /// read solely by a step the caller executes is that executor's business,
    /// and demanding it of the request would be asking for a second answer to a
    /// question the executor has already answered. An input any generically
    /// executed component reads stays required.
    pub(crate) fn new_hosted(
        engine: &'a WorkflowRuntime,
        request: PipelineGenerateRequest,
        hosted: &[&str],
    ) -> anyhow::Result<Self> {
        engine.require_execution_admitted()?;
        #[cfg(feature = "native-backend")]
        if let Some(native) = &engine.backend.native_components {
            native
                .borrow()
                .validate_workflow_kv_policy(&engine.plan.workflow)?;
        }
        if engine.plan.workflow.storage_policy
            == onnx_genai_metadata::WorkflowStoragePolicy::PrivateHost
        {
            anyhow::ensure!(
                request.session_id.is_none(),
                "private tensor workflow execution cannot borrow session state; submit a stateless head request"
            );
            engine.validate_private_workflow_capability()?;
        }
        let PipelineGenerateRequest {
            request,
            generation_control,
            inputs,
            session_id,
            component_overrides,
            ..
        } = request;
        let workflow = &engine.plan.workflow;
        anyhow::ensure!(
            session_id.is_none()
                || engine.plan.adapter_service.is_none()
                || engine.supports_adapter_sessions(),
            "adapter requests cannot reuse session-scoped tensors beyond replayed token history; send the full conversation as a stateless request or declare invocation-scoped adapter-dependent state"
        );
        validate_component_overrides(workflow, &component_overrides)?;
        // A conversation the package declares as a prompt prefix rejoins here,
        // before anything is bound: every input derived from the prompt — the
        // token tensor, its length, the mask the initializer builds from it —
        // is then derived from the *whole* conversation, exactly as it would be
        // for a caller who sent it in one request. Rewriting the bound tensors
        // afterwards would leave the derived ones describing only this turn.
        let (request, continued_prompt) =
            engine.continue_session_prompt(request, session_id.as_deref())?;
        let host_supplied = if hosted.is_empty() {
            std::collections::HashSet::new()
        } else {
            super::generation::host_supplied_inputs(workflow, hosted)
        };
        let runtime_managed_seeds = super::generation::runtime_managed_seeds(workflow);
        let serving_controls = super::generation::serving_control_seeds(workflow);
        let (mut values, from_literal) = engine.bind_workflow_inputs(
            workflow,
            &request,
            inputs,
            &host_supplied,
            &runtime_managed_seeds,
            &serving_controls,
        )?;
        let dynamic_symbols = workflow_dynamic_symbols(workflow);
        let mut initial_symbols = HashMap::new();
        // Two passes: caller/request-supplied values bind the workflow's symbolic
        // axes first, then literal-materialized defaults are re-shaped to the
        // extents those bindings imply. `literal_shape` can only guess a
        // singleton for a symbolic axis, so binding literals first would pin a
        // shared symbol such as `batch` to 1 and reject every batched request.
        for (name, input) in &workflow.inputs {
            if from_literal.contains_key(name) {
                continue;
            }
            if let Some(value) = values.get(name) {
                validate_workflow_value(
                    name,
                    value,
                    &input.contract,
                    &mut initial_symbols,
                    &dynamic_symbols,
                )?;
            }
        }
        for (name, input) in &workflow.inputs {
            let Some(literal) = from_literal.get(name) else {
                continue;
            };
            let Some(value) = values.get(name) else {
                continue;
            };
            let resolved = resolve_workflow_shape(&input.contract, &initial_symbols)
                .unwrap_or_else(|_| value.shape().to_vec());
            if resolved != value.shape() {
                let rebuilt =
                    workflow_literal_value_with_shape(literal, &input.contract, &resolved)?;
                values.insert(name.clone(), rebuilt);
            }
            let value = values
                .get(name)
                .expect("literal workflow input was just materialized");
            validate_workflow_value(
                name,
                value,
                &input.contract,
                &mut initial_symbols,
                &dynamic_symbols,
            )?;
        }
        let request_count = super::batching::validate_workflow_batch_inputs(workflow, &values)?;
        validate_workflow_padding_values(workflow, &values)?;
        // The bound the continuation cell declares is the package's own context
        // limit, and this is the only place it can be checked: a continuation is
        // deliberately not loop-carried, so it never reaches the carry path's
        // recurrence check.
        //
        // It is checked against the conversation *and the budget this turn was
        // admitted with*, because a turn refused after it has generated is a
        // turn whose work and whose stream are thrown away. Admission is the
        // last moment at which refusing costs nothing.
        if let Some(conversation) = continued_prompt.as_deref()
            && let Some((cell, _, _, state)) =
                workflow_prompt_continuation(engine.plan.compiled_workflow.state_plan(), workflow)
        {
            let bound = continuation_bound(cell, state, &values)?;
            let budget = request.options.max_new_tokens;
            let requested = conversation.len().saturating_add(budget);
            if requested > bound {
                return Err(
                    crate::engine::PackageExecutionError::ConversationOverBound {
                        cell: cell.to_string(),
                        requested,
                        bound,
                    }
                    .into(),
                );
            }
        }
        let input_aliases = workflow
            .inputs
            .iter()
            .filter_map(|(name, input)| match &input.source {
                WorkflowInputSource::Application { name: alias } => {
                    Some((alias.clone(), name.clone()))
                }
                _ => None,
            })
            .chain(
                workflow
                    .inputs
                    .keys()
                    .map(|name| (name.clone(), name.clone())),
            )
            .collect();
        let session_turn_version = session_id
            .as_deref()
            .map(|session| engine.bind_session_turn_version(session))
            .transpose()?;
        Ok(Self {
            engine,
            generation_control,
            private_host_workspace: engine.plan.workflow.storage_policy
                == onnx_genai_metadata::WorkflowStoragePolicy::PrivateHost,
            generation_output: None,
            values,
            input_aliases,
            initial_symbols,
            dynamic_symbols,
            request_count,
            session_id,
            session_turn_version,
            component_overrides,
            max_iterations_only: !request.options.stop_on_eos,
            continued_prompt,
        })
    }

    /// Replace a prepared package/application input without rebuilding the plan.
    pub fn set_input(&mut self, name: &str, value: Value) -> anyhow::Result<()> {
        let package_name = self
            .input_aliases
            .get(name)
            .with_context(|| format!("workflow execution plan has no input '{name}'"))?;
        let input = self
            .engine
            .plan
            .workflow
            .inputs
            .get(package_name)
            .with_context(|| format!("workflow package input '{package_name}' is undeclared"))?;
        let mut symbols = self.initial_symbols.clone();
        validate_workflow_value(
            package_name,
            &value,
            &input.contract,
            &mut symbols,
            &self.dynamic_symbols,
        )?;
        let previous = self.values.insert(package_name.clone(), value);
        let request_count = match super::batching::validate_workflow_batch_inputs(
            &self.engine.plan.workflow,
            &self.values,
        ) {
            Ok(request_count) => request_count,
            Err(error) => {
                self.values.remove(package_name);
                if let Some(previous) = previous {
                    self.values.insert(package_name.clone(), previous);
                }
                return Err(error.into());
            }
        };
        if request_count != self.request_count {
            self.values.remove(package_name);
            if let Some(previous) = previous {
                self.values.insert(package_name.clone(), previous);
            }
            anyhow::bail!(
                "workflow input '{package_name}' changes request cardinality from {} to \
                 {request_count}; rebuild the execution plan for a different batch",
                self.request_count
            );
        }
        Ok(())
    }

    /// Execute the already-bound workflow and retain its input slots for replay.
    pub fn execute(&mut self) -> anyhow::Result<PipelineTensors> {
        let outputs = self.execute_outputs()?;
        let (tensors, publications) = outputs.into_tensors_and_publications();
        *self.engine.worker.last_output_publications.borrow_mut() = publications;
        Ok(tensors)
    }

    pub fn execute_outputs(&mut self) -> anyhow::Result<PipelineOutputs> {
        let (values, row_outputs) = self.execute_retained()?;
        let publications =
            std::mem::take(&mut *self.engine.worker.last_output_publications.borrow_mut());
        Ok(self
            .engine
            .package_outputs(values, row_outputs, publications))
    }

    /// Execute the workflow and keep every SSA value the pass produced.
    ///
    /// [`Self::execute_outputs`] narrows this to the package's declared outputs.
    /// Interpreter-level constructs that consume a completed pass — the chained
    /// speculative driver reading its `folded_carry_seed` and the proposer's
    /// borrowed shared-KV bindings, above all — need the values the workflow
    /// bound internally, not just what it published.
    pub fn execute_retained(
        &mut self,
    ) -> anyhow::Result<(PipelineTensors, BTreeMap<String, Vec<String>>)> {
        self.execute_retained_with_host(&mut None)
    }

    /// Execute with a host supplying the runtime-implemented nodes.
    ///
    /// A workflow may declare steps the package ships no graph for — an
    /// autoregressive decoder driven by a fused session, or the token policy.
    /// The host implements those; the interpreter still owns the loop, the
    /// carries and the emits, so there is one execution machinery rather than a
    /// second loop beside it.
    pub(crate) fn execute_retained_with_host(
        &mut self,
        host: &mut Option<&mut dyn WorkflowNodeHost>,
    ) -> anyhow::Result<(PipelineTensors, BTreeMap<String, Vec<String>>)> {
        self.execute_retained_with_host_before_commit(host, |_, _, _, _| Ok(()))
    }

    /// Execute a pass and run its fallible consumer validation while its
    /// transaction is still open.  A public surface that needs to inspect or
    /// transform an output uses this rather than discovering a bad output after
    /// the state/effect/output write set has committed.
    pub(crate) fn execute_retained_with_host_before_commit(
        &mut self,
        host: &mut Option<&mut dyn WorkflowNodeHost>,
        before_commit: impl FnOnce(
            &PipelineTensors,
            &BTreeMap<String, Vec<String>>,
            bool,
            Option<&dyn WorkflowNodeHost>,
        ) -> anyhow::Result<()>,
    ) -> anyhow::Result<(PipelineTensors, BTreeMap<String, Vec<String>>)> {
        let control = self.generation_control.clone();
        let _decoded_text_control = crate::decoded_text_control::bind(control.as_ref());
        if let Some(control) = control.as_ref() {
            let mut controlled = ControlledWorkflowHost {
                inner: host,
                control,
            };
            self.execute_controlled_pass(&mut Some(&mut controlled), before_commit)
        } else {
            self.execute_controlled_pass(host, before_commit)
        }
    }

    fn execute_controlled_pass(
        &mut self,
        host: &mut Option<&mut dyn WorkflowNodeHost>,
        before_commit: impl FnOnce(
            &PipelineTensors,
            &BTreeMap<String, Vec<String>>,
            bool,
            Option<&dyn WorkflowNodeHost>,
        ) -> anyhow::Result<()>,
    ) -> anyhow::Result<(PipelineTensors, BTreeMap<String, Vec<String>>)> {
        let _pass_span = onnx_genai_ort::profile::Span::new("workflow.pass");
        #[cfg(not(feature = "native-backend"))]
        {
            self.execute_controlled_pass_inner(host, before_commit)
        }
        #[cfg(feature = "native-backend")]
        {
            let mut component_turn = None;
            let result =
                self.execute_controlled_pass_inner(host, before_commit, &mut component_turn);
            if let Err(error) = result {
                if let Some(turn) = component_turn.as_mut()
                    && let Err(rollback) = turn.abort()
                {
                    return Err(error.context(format!("Native workflow turn failed and component rollback failed: {rollback:#}; reload this worker")));
                }
                return Err(error);
            }
            result
        }
    }

    fn execute_controlled_pass_inner(
        &mut self,
        host: &mut Option<&mut dyn WorkflowNodeHost>,
        before_commit: impl FnOnce(
            &PipelineTensors,
            &BTreeMap<String, Vec<String>>,
            bool,
            Option<&dyn WorkflowNodeHost>,
        ) -> anyhow::Result<()>,
        #[cfg(feature = "native-backend")] component_turn: &mut Option<
            super::native_component::ComponentTurn<'a>,
        >,
    ) -> anyhow::Result<(PipelineTensors, BTreeMap<String, Vec<String>>)> {
        let engine = self.engine;
        engine.worker.last_output_publications.borrow_mut().clear();
        // One named owner for everything this pass alone holds (§3.3): its id
        // and the telemetry it accumulates. Both end with the pass.
        let mut pass = engine.begin_pass(self.max_iterations_only);
        pass.telemetry.private_host_workspace = self.private_host_workspace;
        #[cfg(feature = "workflow-test-support")]
        {
            pass.telemetry.execution.test_observer = engine.plan.provider_test_observer.clone();
        }
        if host.as_deref().is_some_and(|host| {
            host.generation_execution_coverage() == GenerationExecutionCoverage::InterpretedReceipts
        }) {
            pass.telemetry.execution.require_generation_chain();
        }
        pass.telemetry.generation_output = self.generation_output.clone();
        for island in &engine.backend.execution_islands {
            island.begin_execution(pass.id);
        }
        let workflow = &engine.plan.workflow;
        if matches!(
            workflow.publication_mode,
            onnx_genai_metadata::WorkflowPublicationMode::ProvisionalRevisions
        ) && let Some(host) = host.as_deref()
            && !host.supports_provisional_output_publications()
        {
            anyhow::bail!(
                "pipeline.workflow.publication_mode is provisional_revisions, but this execution \
                 host has no typed revision/commit/abort transport; select commit_only or use \
                 a host that preserves transaction lineage before mutation"
            );
        }
        // A prepared plan names its canonical request rows. Selection is an
        // execution-local view over that domain: retaining selected bindings
        // would make a replay apply the same positional plan to an already
        // selected batch.
        let mut values = clone_pipeline_tensors(&self.values)?;
        let row_selection_name = workflow_row_selection_name(workflow);
        let row_plan = workflow_row_plan(workflow, &values, self.request_count)?;
        let execution_request_count = row_plan
            .as_ref()
            .map_or(self.request_count, |plan| plan.selected_rows().len());
        if let Some(plan) = &row_plan {
            let mut replacements = Vec::new();
            for (name, input) in &workflow.inputs {
                if Some(name.as_str()) == row_selection_name || !values.contains_key(name) {
                    continue;
                }
                let selected = super::row_state::gather_value_rows(
                    values
                        .get(name)
                        .expect("the value was checked immediately above"),
                    &input.contract.batch_layout,
                    plan,
                )
                .with_context(|| format!("apply row plan to workflow input '{name}'"))?;
                replacements.push((name.clone(), selected));
            }
            for (name, selected) in replacements {
                values.insert(name, selected);
            }
        }
        let prepare_adapters = (|| -> anyhow::Result<()> {
            if let Some(service) = &engine.plan.adapter_service {
                let selection = service.selection.workflow_ports().context("portable workflow adapters require selection.kind: workflow_ports; resolve request selections on the Native decoder instead")?;
                if !service.portable_fallback {
                    anyhow::bail!(
                        "adapter capability '{}' is unavailable in the portable workflow runtime and portable_fallback is disabled",
                        service.application_capability
                    );
                }
                // Adapter rows are positional: row i of the request-aligned
                // selection tensors belongs to batch row i. The runtime, not
                // the package, associates a batch row with a request.
                let adapter_counts = values
                    .get(&selection.adapter_counts)
                    .with_context(|| {
                        format!(
                            "adapter service counts input '{}' is unavailable",
                            selection.adapter_counts
                        )
                    })?
                    .to_vec_i64()
                    .with_context(|| {
                        format!(
                            "adapter service counts input '{}' must be host int64",
                            selection.adapter_counts
                        )
                    })?;
                let batch_rows = adapter_counts.len();
                let active_rows = if let Some(active) = &selection.active {
                    workflow_bool_rows(&values, active)?
                } else {
                    vec![true; batch_rows]
                };
                let selection =
                    super::adapters::selection_from_inputs(service, &values, batch_rows)?;
                let context = engine.worker.adapter_cache.borrow_mut().prepare(
                    &engine.plan.package_root,
                    service,
                    &selection,
                    &active_rows,
                )?;
                *engine.worker.active_adapter_context.borrow_mut() = Some(context);
            }
            Ok(())
        })();
        prepare_adapters?;
        let _adapter_context_guard =
            ActiveAdapterContextGuard(&engine.worker.active_adapter_context);
        // A package may declare session state and still be asked for a single
        // stateless generation — that is the first turn of every conversation,
        // and it is also what `Engine::generate` is. Without a session there is
        // no lease to read, so each cell starts from the initializer it
        // declares; refusing here would make declaring a conversation cost a
        // package the ability to answer one question.
        let state_plan = engine.plan.compiled_workflow.state_plan();
        let session_state = onnx_genai_metadata::classify_session_state(workflow);
        // Every named turn owns executable component/effect/output facts,
        // even when the package declares no required authored session cells.
        let _session_lease = self
            .session_id
            .as_deref()
            .map(|session| SessionLeaseGuard::acquire(&engine.worker.session_leases, session))
            .transpose()?;
        let mut version_advance = self
            .session_id
            .as_deref()
            .map(|session| {
                engine.prepare_session_version_advance(session, self.session_turn_version.as_ref().context("named workflow plan lost its pre-admitted incarnation; rebuild the plan before execution")?)
            })
            .transpose()?;
        let native_session = self
            .session_id
            .as_deref()
            .filter(|_| engine.plan.decode_backend == EngineDecodeBackend::Native);
        let encoder_producer = native_session
            .map(|_| engine.encoder_producer())
            .transpose()?
            .flatten();
        let mut encoder_sources = native_session
            .map(|session| {
                engine.prepare_encoder_sources(session, &values, row_plan.is_some(), false)
            })
            .transpose()?
            .unwrap_or_default();
        // Admission snapshots the complete canonical plan before any state,
        // effect, or output publication can advance. The lease is deliberately
        // separate: a rejected lease has no transaction to abort.
        let publication_mode = TurnPublicationMode::from(workflow.publication_mode);
        let transaction = {
            let committed_state = engine.worker.session_state.borrow();
            let session_effects = engine.worker.session_effects.borrow();
            let session_outputs = engine.worker.session_outputs.borrow();
            TurnTransaction::admit(
                engine.worker.next_turn_transaction_id(),
                self.session_id.as_deref(),
                state_plan,
                engine
                    .plan
                    .compiled_workflow
                    .initial_effects()
                    .keys()
                    .cloned(),
                workflow.outputs.keys().cloned(),
                &committed_state,
                &session_effects,
                &session_outputs,
                publication_mode,
                &engine.worker.session_allocation_scope,
            )
        };
        let mut transaction = transaction?;
        // Finish preparing carried bindings before opening a component or host turn.
        let mut carried_values = PipelineTensors::new();
        if let Some(session_id) = self.session_id.as_ref() {
            for (cell, carrier) in session_state.carried() {
                let resolved = state_plan.cell(cell).with_context(|| {
                    format!("resolved state plan has no session state '{cell}'")
                })?;
                let value = if resolved.transaction.required {
                    let Some(TurnStateBaseline::Present(value)) = transaction.baseline_state(cell)
                    else {
                        continue;
                    };
                    clone_value(value)?
                } else {
                    let Some(value) = engine
                        .worker
                        .session_state
                        .borrow()
                        .get_cell(session_id, cell)
                        .map(|value| clone_value(value))
                        .transpose()?
                    else {
                        continue;
                    };
                    value
                };
                let value = if let Some(plan) = &row_plan {
                    let state = &workflow.state[cell];
                    super::row_state::gather_value_rows(&value, &state.contract.batch_layout, plan)
                        .with_context(|| format!("apply row plan to session state '{cell}'"))?
                } else {
                    value
                };
                match carrier {
                    onnx_genai_metadata::SessionStateCarrier::LoopCarry => {
                        carried_values.insert(session_state_value_name(cell), value);
                    }
                    onnx_genai_metadata::SessionStateCarrier::StateServiceGroup => {
                        for reader in &resolved.readers {
                            if let onnx_genai_metadata::state_plan::StateReader::ComponentPort {
                                binding,
                                ..
                            } = reader
                            {
                                carried_values.insert(binding.clone(), clone_value(&value)?);
                            }
                        }
                    }
                    onnx_genai_metadata::SessionStateCarrier::PromptContinuation => {}
                }
            }
        }
        if let Some(WorkflowNode::Invoke {
            component, inputs, ..
        }) = encoder_producer
        {
            anyhow::ensure!(
                !self.component_overrides.contains_key(component)
                    && inputs
                        .values()
                        .all(|binding| !carried_values.contains_key(binding)),
                "internal encoder producer cannot use component overrides or overlap carried bindings"
            );
        }
        if encoder_producer.is_none() {
            values.extend(std::mem::take(&mut carried_values));
        }
        #[cfg(feature = "native-backend")]
        if let Some(set) = engine.backend.native_components.as_ref() {
            *component_turn =
                super::native_component::ComponentTurn::begin(set, self.session_id.as_deref())?;
        }

        let output_baselines = transaction.output_baselines()?;
        let mut publication_journal = Some(OutputPublicationJournal::new_with_publication_mode(
            transaction.id(),
            workflow,
            output_baselines,
            transaction.publication_mode(),
            &engine.worker.session_allocation_scope,
            super::output::OutputSelection::All,
        )?);
        let begin_error = host
            .as_deref_mut()
            .and_then(|host| host.begin_turn(&transaction).err());
        if let Some(error) = begin_error {
            let outcome = abort_workflow_turn(
                &mut publication_journal,
                &mut transaction,
                TurnAbortReason::from_error(&error),
            )
            .context("failed to resolve the workflow turn after begin_turn failed")?;
            publish_terminal_transaction_outcome(host, &outcome);
            if let Some(host) = host.as_deref_mut() {
                host.turn_aborted(outcome);
            }
            return Err(error);
        }
        // Request-aligned values now have the selected extent, not the
        // canonical extent recorded during preparation. Rebind symbols from
        // this transient execution view so a shrinking selection cannot keep
        // the source batch size pinned in component/output validation.
        let mut symbols = if row_plan.is_some() {
            let mut symbols = HashMap::new();
            for (name, input) in &workflow.inputs {
                if let Some(value) = values.get(name) {
                    validate_workflow_value(
                        name,
                        value,
                        &input.contract,
                        &mut symbols,
                        &self.dynamic_symbols,
                    )?;
                }
            }
            symbols
        } else {
            self.initial_symbols.clone()
        };
        let mut emit_counts = HashMap::new();
        let mut final_state_refs = HashMap::new();
        let mut producer_outputs = PipelineTensors::new();
        let mut run_node = |node: &WorkflowNode, values: &mut PipelineTensors| {
            engine.run_workflow_node(
                node,
                workflow,
                values,
                &mut symbols,
                &self.dynamic_symbols,
                execution_request_count,
                &mut emit_counts,
                &mut final_state_refs,
                &self.component_overrides,
                &mut publication_journal,
                &mut pass.telemetry,
                host,
            )
        };
        let result = (|| {
            if let (
                Some(session),
                Some(producer @ WorkflowNode::Invoke { outputs, .. }),
                WorkflowNode::Sequence { nodes },
            ) = (
                native_session,
                encoder_producer,
                engine.plan.compiled_workflow.graph(),
            ) {
                run_node(producer, &mut values)?;
                encoder_sources.extend(engine.prepare_encoder_sources(
                    session,
                    &values,
                    row_plan.is_some(),
                    true,
                )?);
                for binding in outputs.values() {
                    if let Some(value) = values.get(binding) {
                        producer_outputs.insert(binding.clone(), clone_value(value)?);
                    }
                }
                values.extend(carried_values);
                for node in &nodes[1..] {
                    run_node(node, &mut values)?;
                }
                Ok(())
            } else {
                run_node(engine.plan.compiled_workflow.graph(), &mut values)
            }
        })();
        if let Err(error) = result {
            let outcome = abort_workflow_turn(
                &mut publication_journal,
                &mut transaction,
                TurnAbortReason::from_error(&error),
            )
            .context("failed to resolve the workflow turn after execution failed")?;
            if let Some(host) = host.as_deref_mut() {
                publish_terminal_transaction_outcome_to_host(host, &outcome);
                host.turn_aborted(outcome);
            }
            return Err(error);
        }
        let staged_commit = (|| -> anyhow::Result<TurnTransactionOutcome> {
            for output in workflow_emitted_outputs(engine.plan.compiled_workflow.graph()) {
                let Some(value) = values.get(&output) else {
                    continue;
                };
                let contract = &workflow
                    .outputs
                    .get(&output)
                    .with_context(|| format!("workflow emitted undeclared output '{output}'"))?
                    .contract;
                validate_workflow_value(
                    &output,
                    value,
                    contract,
                    &mut symbols,
                    &self.dynamic_symbols,
                )?;
            }
            // Materialization is a fallible publication boundary.  Do it in
            // the working set before state/effect/output heads are committed,
            // so a device transfer failure follows the same abort path as an
            // execution failure and cannot strand an advanced session.
            for output in workflow.outputs.keys() {
                let row_prefix = format!("{output}.row.");
                let event_prefix = format!("{output}.");
                let names = values
                    .keys()
                    .filter(|name| {
                        *name == output
                            || name.starts_with(&row_prefix)
                            || (name.starts_with(&event_prefix)
                                && name[event_prefix.len()..]
                                    .chars()
                                    .all(|character| character.is_ascii_digit()))
                    })
                    .cloned()
                    .collect::<Vec<_>>();
                for name in names {
                    engine.materialize_workflow_value(&mut values, &name)?;
                }
            }
            // Resolve generation termination while the host is mutable. The
            // materialization callback remains read-only, and the subsequent
            // semantic commit hook observes the same actual termination reason.
            // Tensor-only workflows do not acquire generation semantics.
            if self.generation_output.is_some()
                && let Some(host) = host.as_deref_mut()
            {
                let finish = host
                    .generation_finish_reason()
                    .or_else(|| match host.loop_host_outcome() {
                        WorkflowLoopHostOutcome::Stop(reason) => Some(reason.finish_reason()),
                        WorkflowLoopHostOutcome::Continue => None,
                    })
                    .unwrap_or(if pass.telemetry.loop_ended_by_predicate {
                        crate::FinishReason::EosToken
                    } else {
                        crate::FinishReason::MaxTokens
                    });
                host.set_generation_finish_reason(finish);
            }
            before_commit(
                &values,
                &pass.telemetry.row_outputs,
                pass.telemetry.loop_ended_by_predicate,
                host.as_deref(),
            )?;
            if let Some(host) = host.as_deref_mut() {
                host.before_turn_commit(&transaction)?;
            }
            // Every semantic session cell in the canonical plan is staged when
            // this pass names a session, including one whose current turn did
            // not change its value. A stateless tensor pass owns no conversation
            // to update.
            for (cell, resolved) in self
                .session_id
                .iter()
                .flat_map(|_| state_plan.session_cells())
                .filter(|(_, state)| state.transaction.required)
            {
                let state = workflow.state.get(cell).with_context(|| {
                    format!("resolved state plan references undeclared session state '{cell}'")
                })?;
                let value = match resolved.final_writer.as_ref().with_context(|| {
                    format!("semantic session state '{cell}' has no resolved final writer")
                })? {
                    onnx_genai_metadata::state_plan::StateFinalWriter::Continuation {
                        output,
                        ..
                    } => {
                        let prompt = self.continued_prompt.as_deref().unwrap_or_default();
                        let mut conversation = prompt.to_vec();
                        conversation.extend(published_conversation_tokens(
                            &values,
                            &pass.telemetry.row_outputs,
                            output,
                        )?);
                        let bound = continuation_bound(cell, state, &values)?;
                        if conversation.len() > bound {
                            return Err(
                                crate::engine::PackageExecutionError::ConversationOverBound {
                                    cell: cell.to_string(),
                                    requested: conversation.len(),
                                    bound,
                                }
                                .into(),
                            );
                        }
                        let length = i64::try_from(conversation.len())
                            .context("conversation length does not fit an int64 state tensor")?;
                        let shape = match state.contract.rank() {
                            1 => vec![length],
                            2 => vec![1, length],
                            rank => anyhow::bail!(
                                "session continuation state '{cell}' must have rank 1 or 2, got {rank}"
                            ),
                        };
                        Value::from_slice_i64(&conversation, &shape)?
                    }
                    onnx_genai_metadata::state_plan::StateFinalWriter::Writer(writer) => {
                        let value_ref = if values.contains_key(&writer.binding) {
                            writer.binding.as_str()
                        } else {
                            final_state_refs
                                .get(cell)
                                .map(String::as_str)
                                .with_context(|| {
                                    format!(
                                        "session-scoped workflow state '{cell}' has no final \
                                         value '{}'",
                                        writer.binding
                                    )
                                })?
                        };
                        clone_value(values.get(value_ref).with_context(|| {
                            format!(
                                "session-scoped workflow state '{cell}' has no final value \
                                 '{value_ref}'"
                            )
                        })?)?
                    }
                };
                if let Some(&source) = encoder_sources.get(cell) {
                    engine.seal_encoder_state(
                        cell,
                        source,
                        &value,
                        &self.values,
                        &producer_outputs,
                    )?;
                    transaction.stage_state_with_source(
                        resolved.identity.clone(),
                        &value,
                        Some(source),
                    )?;
                } else {
                    transaction.stage_state(resolved.identity.clone(), &value)?;
                }
            }
            let mut advisory_updates = super::session_tables::StagedSessionWrites::new(
                &engine.worker.session_allocation_scope,
            );
            if let Some(session_id) = self.session_id.as_ref() {
                for (cell, resolved) in state_plan
                    .session_cells()
                    .filter(|(_, state)| !state.transaction.required)
                {
                    let onnx_genai_metadata::state_plan::StateFinalWriter::Writer(writer) =
                        resolved.final_writer.as_ref().with_context(|| {
                            format!("advisory session state '{cell}' has no resolved final writer")
                        })?
                    else {
                        anyhow::bail!(
                            "advisory session state '{cell}' cannot own prompt continuation"
                        );
                    };
                    let value_ref = if values.contains_key(&writer.binding) {
                        writer.binding.as_str()
                    } else {
                        final_state_refs
                            .get(cell)
                            .map(String::as_str)
                            .with_context(|| {
                                format!(
                                    "advisory session state '{cell}' has no final value '{}'",
                                    writer.binding
                                )
                            })?
                    };
                    let source = values.get(value_ref).with_context(|| {
                        format!("advisory session state '{cell}' has no final value '{value_ref}'")
                    })?;
                    let scope = &engine.worker.session_allocation_scope;
                    advisory_updates.push(
                        super::session_tables::PreparedSessionKey::cell(scope, session_id, cell)?,
                        super::WorkflowStateValue::capture(source, scope)?,
                    )?;
                }
            }
            transaction.stage_effects()?;
            if publication_journal.is_some() {
                let journal = publication_journal
                    .as_mut()
                    .expect("checked the publication journal exists");
                journal.finalize_on_commit()?;
                publish_pending_provisional_publications(&mut publication_journal, host)?;
                let journal = publication_journal
                    .as_ref()
                    .expect("publication delivery keeps the journal");
                transaction.stage_outputs(journal.committed_states()?)?;
            }
            let mut session_state = engine.worker.session_state.borrow_mut();
            let mut session_effects = engine.worker.session_effects.borrow_mut();
            let mut session_outputs = engine.worker.session_outputs.borrow_mut();
            let outcome = transaction.commit(
                &mut session_state,
                &mut session_effects,
                &mut session_outputs,
                advisory_updates,
            )?;
            #[cfg(feature = "native-backend")]
            if let Some(turn) = component_turn.as_mut() {
                turn.commit();
            }
            if let Some(version) = version_advance.take() {
                version.commit();
            }
            Ok(outcome)
        })();
        let commit_outcome = match staged_commit {
            Ok(outcome) => outcome,
            Err(error) => {
                let outcome = abort_workflow_turn(
                    &mut publication_journal,
                    &mut transaction,
                    TurnAbortReason::from_commit_error(&error),
                )
                .context("failed to resolve the workflow turn after commit preparation failed")?;
                if let Some(host) = host.as_deref_mut() {
                    publish_terminal_transaction_outcome_to_host(host, &outcome);
                    host.turn_aborted(outcome);
                }
                return Err(error);
            }
        };
        let row_outputs = std::mem::take(&mut pass.telemetry.row_outputs);
        if let Some(journal) = publication_journal.as_mut() {
            journal.record_commit(&commit_outcome)?;
        }
        publish_terminal_transaction_outcome(host, &commit_outcome);
        *engine.worker.last_output_publications.borrow_mut() = publication_journal
            .map(OutputPublicationJournal::take)
            .unwrap_or_default();
        if let Some(host) = host.as_deref_mut() {
            host.turn_committed(commit_outcome.clone());
        }
        engine.publish_workflow_telemetry(pass.telemetry);
        Ok((values, row_outputs))
    }
}

impl WorkflowRuntime {
    /// Fold one pass's telemetry into this runtime's performance counters.
    ///
    /// One place, so a pass driven a token at a time reports the same counters
    /// as one driven to completion — including `loop_ended_by_predicate`, which
    /// is how a caller learns whether generation stopped at its own EOS or ran
    /// out of budget.
    fn publish_workflow_telemetry(&self, mut telemetry: WorkflowRunTelemetry) {
        telemetry.execution.mark_committed();
        let elapsed_ns = telemetry
            .started
            .map_or(0, |started| started.elapsed().as_nanos());
        let mut counters = self.worker.counters.workflow_performance.borrow_mut();
        counters.runs += 1;
        counters.total_elapsed_ns += elapsed_ns;
        counters.last_elapsed_ns = elapsed_ns;
        counters.last_ttft_ns = telemetry.first_emit_ns;
        counters.last_emit_timestamps_ns = telemetry.emit_timestamps_ns;
        counters.last_loop_iterations = telemetry.loop_iterations;
        counters.last_loop_ended_by_predicate = telemetry.loop_ended_by_predicate;
        counters.last_component_invocations = telemetry.component_invocations;
        counters.last_stage_runs = telemetry.stage_runs;
        counters.last_stage_elapsed_ns = telemetry.stage_elapsed_ns;
        counters.last_emit_events = telemetry.emit_events;
        counters.last_emitted_elements = telemetry.emitted_elements;
    }
}

/// Contracts this runtime supplies an executor for.
///
/// Mirrors [`workflow_adapter_registry`]: a workflow names a contract, and the
/// runtime either has an executor for it or the package declares something this
/// build cannot run. Keeping the set in one place is what makes "which steps can
/// this runtime implement?" a question with a single answer, rather than a
/// property of whichever `match` arm a reader happens to find.
///
/// Membership here is *necessary but not sufficient*: a host still declines a
/// contract it holds no resources for (no decode session, say), and the
/// interpreter reports that as an unimplemented contract rather than silently
/// continuing.
pub(crate) fn runtime_contract_registry() -> &'static std::collections::HashSet<&'static str> {
    static REGISTRY: std::sync::LazyLock<std::collections::HashSet<&'static str>> =
        std::sync::LazyLock::new(|| {
            std::collections::HashSet::from([
                onnx_genai_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT,
                onnx_genai_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT,
                onnx_genai_metadata::decoder_workflow::CONTINUOUS_BATCH_CONTRACT,
                onnx_genai_metadata::decoder_workflow::SPECULATIVE_BLOCK_CONTRACT,
            ])
        });
    &REGISTRY
}

/// The host's contribution to the generic loop's next-iteration decision.
///
/// A host may stop only after it staged the current body normally. The
/// interpreter consumes this before it begins a later body, preserving the
/// authored loop as the sole control-flow authority.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) enum WorkflowLoopHostOutcome {
    #[default]
    Continue,
    Stop(super::GenerationStopReason),
}

/// The generation host's proven accounting boundary, not component presence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GenerationExecutionCoverage {
    Unknown,
    /// Physical provider/selection ownership is held by the decode core.
    ExecutionSide,
    /// The interpreted pass must consume actual causal provider receipts.
    InterpretedReceipts,
}

/// A runtime-supplied executor for a workflow node the package does not ship a
/// graph for.
///
/// A workflow declares *what happens* at each step. Most steps are ONNX graphs
/// the package ships; some are steps the runtime implements — an autoregressive
/// decoder driven by a fused session that owns paged KV on device, or the token
/// policy that scores logits and decides when generation ends. A package states
/// those as `implementation: binding` with a contract id, and the runtime
/// supplies the implementation here.
///
/// This is the seam that lets the interpreter own the loop while a backend owns
/// the step. The interpreter still resolves `continue_when`, `max_iterations`,
/// `carried`, `termination` and the emits; the host only advances one node. A
/// host that owned the loop instead would be a second runtime, which is exactly
/// what this replaces.
pub(crate) trait WorkflowNodeHost {
    /// Read the actual selection records while its semantic turn is still open.
    fn logprobs(&self) -> Option<Vec<crate::TokenLogprob>> {
        None
    }

    /// Contracts this host implements.
    ///
    /// Declared rather than discovered so the interpreter can hand a node to
    /// the host *before* resolving the node's inputs: an executor that supplies
    /// its own mask and positions must not have them demanded of the caller
    /// first. It is also what the execution plan reads to decide which declared
    /// package inputs are the host's business.
    fn hosted_contracts(&self) -> &'static [&'static str];

    /// Select one exact authored invocation independently of a component
    /// contract. Typed workflow constructs use this only after construction
    /// proved the invocation's identity, bindings, and control-flow location.
    fn hosts_invocation(
        &self,
        _component: &str,
        _inputs: &BTreeMap<String, String>,
        _outputs: &BTreeMap<String, String>,
    ) -> bool {
        false
    }

    /// State which owner must prove the complete generation accounting chain.
    fn generation_execution_coverage(&self) -> GenerationExecutionCoverage {
        GenerationExecutionCoverage::Unknown
    }

    /// Observe the admitted generic workflow transaction before execution.
    fn begin_turn(&mut self, _turn: &TurnTransaction) -> anyhow::Result<()> {
        Ok(())
    }

    /// Observe an authored control boundary while the generic transaction is
    /// still provisional.
    fn observe_boundary(&mut self, _boundary: GenerationBoundary) -> anyhow::Result<()> {
        Ok(())
    }

    /// A generation consumer validates its materialized stream before state,
    /// effects or output can commit. Opaque graph-only hosts have no Rust
    /// selection history and retain their ordinary consumer contract.
    fn validate_generation_tokens(
        &self,
        _output: &str,
        _tokens: &[crate::TokenId],
    ) -> anyhow::Result<()> {
        Ok(())
    }

    /// Actual decoder termination, kept separate from protocol completeness.
    fn generation_finish_reason(&self) -> Option<crate::FinishReason> {
        None
    }
    fn set_generation_finish_reason(&mut self, _reason: crate::FinishReason) {}
    fn committed_tool_calls(&self) -> Vec<onnx_genai_metadata::ToolCall> {
        Vec::new()
    }

    /// Final fallible hook before the generic state/effect/output write set is
    /// staged and committed.
    fn before_turn_commit(&mut self, _turn: &TurnTransaction) -> anyhow::Result<()> {
        Ok(())
    }

    /// Whether this host can preserve revision envelopes and typed terminal
    /// transaction outcomes while a turn remains uncommitted.
    fn supports_provisional_output_publications(&self) -> bool {
        false
    }

    /// Publish already validated provisional records in authored order.
    fn publish_provisional_output_publications(
        &mut self,
        _publications: &[WorkflowOutputPublication],
    ) -> anyhow::Result<()> {
        anyhow::bail!(
            "this workflow host has no typed provisional revision transport; use \
             publication_mode: commit_only or install a transaction-aware output transport"
        )
    }

    /// Notify a transport of a durable transaction outcome. Errors here are
    /// delivery-only: the semantic transaction cannot be rolled back.
    fn publish_transaction_outcome(
        &mut self,
        _publication: &WorkflowOutputPublication,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn turn_committed(&mut self, _outcome: TurnTransactionOutcome) {}

    fn turn_aborted(&mut self, _outcome: TurnTransactionOutcome) {}

    /// Report a committed request-level terminal condition before the
    /// interpreter evaluates another authored loop body.
    fn loop_host_outcome(&self) -> WorkflowLoopHostOutcome {
        WorkflowLoopHostOutcome::Continue
    }

    /// Observe newly staged generated token output without publishing it.
    fn observe_staged_generation_tokens(
        &mut self,
        _tokens: &[crate::TokenId],
    ) -> anyhow::Result<()> {
        Ok(())
    }

    /// Execute one node bound to `contract`.
    ///
    /// Returns `Ok(false)` when this host does not implement the contract, so
    /// the interpreter can report an unimplemented contract rather than
    /// silently doing nothing — a declared step that no one runs is the failure
    /// mode this signature exists to prevent.
    fn execute_contract_node(&mut self, request: WorkflowNodeRequest<'_>) -> anyhow::Result<bool>;
}

/// Adds request cancellation without taking execution or publication authority
/// away from an existing node host. The generic transaction remains the sole
/// owner of the commit/abort outcome.
struct ControlledWorkflowHost<'a, 'b> {
    inner: &'a mut Option<&'b mut dyn WorkflowNodeHost>,
    control: &'a GenerationControl,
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
fn publish_pending_provisional_publications(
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

fn abort_workflow_turn(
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
fn publish_terminal_transaction_outcome(
    host: &mut Option<&mut dyn WorkflowNodeHost>,
    outcome: &TurnTransactionOutcome,
) {
    let Some(host) = host.as_deref_mut() else {
        return;
    };
    publish_terminal_transaction_outcome_to_host(host, outcome);
}

fn publish_terminal_transaction_outcome_to_host(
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
    fn run_workflow_node(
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
                            validate_and_publish_component_outputs(
                                component,
                                declaration,
                                inputs,
                                outputs,
                                produced,
                                values,
                                &mut component_symbols,
                                &std::collections::HashSet::new(),
                                request_count,
                            )?;
                            if let Some(contract) = contract {
                                self.record_contract_execution(contract);
                            }
                            telemetry.record_stage(
                                component.clone(),
                                stage_started.elapsed().as_nanos(),
                            );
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
                        self.enforce_fixed_capacity_writes(
                            workflow,
                            selected_component,
                            &selected_inputs,
                            values,
                        )?;
                        // Component dimensions are invocation-local. A decoder, for example, may
                        // bind `sequence` to the prompt length in setup and to one in the loop.
                        // Values crossing the package boundary were already checked there; the
                        // component contract unifies its own ports without conflating equal
                        // spelling in separate contract scopes.
                        let component_dynamic_symbols = std::collections::HashSet::new();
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
                        // device-resident. The ORT path ignores this.
                        let component_output_shapes = resolve_component_output_shapes(
                            selected_declaration,
                            &selected_outputs,
                            &component_symbols,
                            &component_dynamic_symbols,
                        );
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
                            &component_dynamic_symbols,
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
                                &std::collections::HashSet::new(),
                                request_count,
                            )?;
                        } else {
                            let produced =
                                take_bound_component_outputs(component, outputs, values, true)?;
                            validate_and_publish_component_outputs(
                                component,
                                declaration,
                                inputs,
                                outputs,
                                produced,
                                values,
                                &mut component_symbols,
                                &std::collections::HashSet::new(),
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
                                &std::collections::HashSet::new(),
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
                telemetry.record_stage(
                    format!("component:{component}"),
                    stage_started.elapsed().as_nanos(),
                );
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
                let mut device_values = Vec::new();
                for (name, value) in values.iter() {
                    if !value.is_host_resident()? {
                        device_values.push(name.clone());
                    }
                }
                for name in device_values {
                    self.materialize_workflow_value(values, &name)?;
                }
                let mut branch_values = clone_pipeline_tensors(values)?;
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
                    let is_final_state_writer = self
                        .plan
                        .compiled_workflow
                        .state_plan()
                        .cells()
                        .map(|(_, state)| state)
                        .filter_map(|state| state.final_writer.as_ref())
                        .any(|writer| {
                            matches!(
                                writer,
                                onnx_genai_metadata::state_plan::StateFinalWriter::Writer(writer)
                                    if writer.binding == *value
                            )
                        });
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
                let fused = island.fallback().clone();
                for (component, inputs) in invoke_bindings(&fused) {
                    self.enforce_fixed_capacity_writes(workflow, component, inputs, values)?;
                }
                let island = self.backend.execution_islands.get(*id).with_context(|| {
                    format!("workflow references unknown execution island {id}")
                })?;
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
        let component_dynamic_symbols = std::collections::HashSet::new();
        for (port, value) in inputs {
            if let Some(contract) = declaration.ports.inputs.get(*port) {
                validate_workflow_value(
                    port,
                    value,
                    contract,
                    &mut component_symbols,
                    &component_dynamic_symbols,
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
        let output_shapes = resolve_component_output_shapes(
            declaration,
            outputs,
            &component_symbols,
            &component_dynamic_symbols,
        );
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
                    &component_dynamic_symbols,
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
        // inputs. Such outputs cannot use a fixed-address CUDA binding: ORT
        // must allocate the newly discovered shape on each invocation.
        if selected_outputs.keys().any(|output| {
            declaration
                .ports
                .outputs
                .get(output)
                .is_some_and(|contract| {
                    resolve_workflow_shape(contract, component_symbols).is_err()
                })
        }) {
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
        let shared = workflow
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
                let shared_input = shared.values().any(|input| input == name);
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
    fn run_text_assembly_adapter(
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
    fn run_parameter_overlay_adapter(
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
    fn run_image_preprocess_adapter(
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
    fn run_video_preprocess_adapter(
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
    fn run_audio_preprocess_adapter(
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
    fn run_grammar_guidance_adapter(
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
    fn run_telemetry_adapter(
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

    fn bind_workflow_inputs(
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

mod native_publication;
mod values;
#[cfg(all(test, feature = "native-backend"))]
use native_publication::NativePublicationDestination;
#[cfg(feature = "native-backend")]
pub(crate) use native_publication::{
    NativePcmPublicationState, PreparedNativePcm, PreparedNativePublications,
};
pub(crate) use native_publication::{
    PerTokenCursorIneligible, WorkflowGenerationCursor, WorkflowLoopPlan, end_workflow_loop,
};
use values::*;
pub(crate) use values::{
    compile_aliasable_output_values, compile_movable_emit_values, for_each_workflow_emit,
    literal_element_bytes, validate_workflow_value, workflow_dynamic_symbols,
    workflow_literal_value_with_shape, workflow_row_wise_outputs, workflow_value_dtype,
};
#[cfg(feature = "native-backend")]
pub(crate) use values::{emit_chunk_contract_for_shape, validate_workflow_tensor_layout};

#[cfg(test)]
mod tests;
