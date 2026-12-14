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
#[path = "streaming_audio.rs"]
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

#[cfg(test)]
mod missing_input_tests {
    use super::*;

    #[test]
    fn a_missing_required_input_is_recognized_through_the_context_wrapped_around_it() {
        let raw =
            anyhow::anyhow!("{MISSING_REQUIRED_INPUT}'encoder.pixel_values' was not supplied");
        assert!(is_missing_required_input(&raw));
        assert!(is_missing_required_input(
            &raw.context("decoder forward failed")
        ));
    }

    #[test]
    fn an_unrelated_failure_is_not_mistaken_for_a_missing_input() {
        let oom = anyhow::anyhow!("cuda_ep: cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY")
            .context("decoder forward failed");
        assert!(!is_missing_required_input(&oom));

        // An input the request supplied but the workflow never declared is a
        // caller/package mismatch, not a forgotten attachment, so it must not be
        // advised as one.
        let undeclared = anyhow::anyhow!(
            "workflow request supplied undeclared application inputs: [\"encoder.pixel_values\"]"
        );
        assert!(!is_missing_required_input(&undeclared));
    }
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

#[cfg(test)]
mod servingless_generation_tests {
    use super::*;

    fn contract(yaml: &str) -> onnx_genai_metadata::TensorContract {
        serde_yaml::from_str(yaml).expect("test token contract")
    }

    #[test]
    fn servingless_generation_requires_a_provably_single_physical_lane() {
        let is_single_lane = |contract: &onnx_genai_metadata::TensorContract, symbols: &_| {
            GenerationTokenOutput::new("tokens", contract, true).is_ok_and(|output| {
                output
                    .servingless_contract_is_single_lane(contract, symbols)
                    .unwrap()
            })
        };
        let symbols = HashMap::from([("batch".to_string(), 1)]);
        for contract in [
            contract("dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: shared }\n"),
            contract("dtype: int64\nshape: [tokens]\nbatch_layout: { kind: shared }\n"),
            contract(
                "dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
            ),
            contract(
                "dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 1 }\n",
            ),
            contract(
                "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
            ),
            contract(
                "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 1 }\n",
            ),
        ] {
            assert!(is_single_lane(&contract, &symbols));
        }

        let two_requests = HashMap::from([("batch".to_string(), 2)]);
        let unresolved = HashMap::new();
        for (contract, symbols) in [
            (
                contract("dtype: int64\nshape: [2, 1]\nbatch_layout: { kind: shared }\n"),
                &symbols,
            ),
            (
                contract("dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: shared }\n"),
                &two_requests,
            ),
            (
                contract("dtype: int64\nshape: [Any, 1]\nbatch_layout: { kind: shared }\n"),
                &symbols,
            ),
            (
                contract("dtype: int64\nshape: [1, 1, 1]\nbatch_layout: { kind: shared }\n"),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [2, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 2 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [2, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 2 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 2 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 2 }\n",
                ),
                &two_requests,
            ),
            (
                contract(
                    "dtype: int64\nshape: [Any, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
                ),
                &unresolved,
            ),
            (
                contract(
                    "dtype: int64\nshape: [items, 1]\nbatch_layout: { kind: token_packed, axis: 0, levels: [{ offsets: offsets, owner: owner }] }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: runtime_sequence_state }\n",
                ),
                &symbols,
            ),
        ] {
            assert!(!is_single_lane(&contract, symbols));
        }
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
                if error.downcast_ref::<GenerationCancelled>().is_some() {
                    TurnAbortReason::Cancellation
                } else {
                    TurnAbortReason::ExecutionFailure
                },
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
                if error.downcast_ref::<GenerationCancelled>().is_some() {
                    TurnAbortReason::Cancellation
                } else {
                    TurnAbortReason::ExecutionFailure
                },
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
                    if error.downcast_ref::<GenerationCancelled>().is_some() {
                        TurnAbortReason::Cancellation
                    } else {
                        TurnAbortReason::CommitFailure
                    },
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

/// Sampling parameters as the workflow sampler must see them.
///
/// The workflow sampler is a graph: it has no access to `GenerateOptions::greedy`
/// and can only be steered through its declared `sampling_*` runtime roles. Binding
/// the raw request options would therefore run a *stochastic* sampler for a greedy
/// request, because the runtime's own defaults (`top_k = 0`, `temperature = 1.0`)
/// disable truncation entirely. The result is seeded — hence reproducible — but it
/// silently departs from argmax whenever the top-2 logits are close, which is
/// exactly where a greedy contract must not drift.
///
/// Greedy is projected onto the sampler contract as `temperature = 0` *and*
/// `top_k = 1`, with the nucleus filters opened back up so a caller-supplied
/// `top_p`/`min_p` cannot truncate the single surviving candidate. Either knob
/// alone already forces argmax for a conforming sampler; sending both keeps the
/// contract unambiguous for samplers that implement only one of them.
struct EffectiveSampling {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
}

fn effective_sampling(request: &GenerateRequest) -> EffectiveSampling {
    let options = &request.options;
    if options.greedy {
        EffectiveSampling {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
        }
    } else {
        EffectiveSampling {
            temperature: options.temperature,
            top_k: options.top_k,
            top_p: options.top_p,
            min_p: options.min_p,
        }
    }
}

fn workflow_request_value(
    field: &RuntimeInputRole,
    request: &GenerateRequest,
    contract: &TensorContract,
) -> anyhow::Result<Option<Value>> {
    let scalar_i64 = |value: i64| {
        let shape = scalar_or_batch_shape(contract)?;
        Value::from_slice_i64(&vec![value; shape_numel(&shape)], &shape).map_err(Into::into)
    };
    let scalar_f32 = |value: f32| {
        let shape = scalar_or_batch_shape(contract)?;
        Value::from_slice_f32(&vec![value; shape_numel(&shape)], &shape).map_err(Into::into)
    };
    match field {
        RuntimeInputRole::PromptTokens => match &request.prompt {
            GeneratePrompt::TokenIds(tokens) => {
                let data = tokens
                    .iter()
                    .map(|token| i64::from(*token))
                    .collect::<Vec<_>>();
                let shape = match contract.rank() {
                    1 => vec![data.len() as i64],
                    2 => vec![1, data.len() as i64],
                    rank => anyhow::bail!(
                        "prompt token workflow input must have rank 1 or 2, got {rank}"
                    ),
                };
                Ok(Some(Value::from_slice_i64(&data, &shape)?))
            }
            GeneratePrompt::TokenRows(rows) => {
                anyhow::ensure!(
                    contract.rank() == 2,
                    "multi-row prompt token workflow input must have rank 2"
                );
                anyhow::ensure!(!rows.is_empty(), "multi-row prompt must not be empty");
                let columns = rows[0].len();
                anyhow::ensure!(
                    rows.iter().all(|row| row.len() == columns),
                    "multi-row prompt token rows must have equal lengths; padded or ragged prompt \
                     execution requires a rectangular token tensor plus an explicit \
                     padding.valid_lengths companion"
                );
                let data = rows
                    .iter()
                    .flatten()
                    .map(|token| i64::from(*token))
                    .collect::<Vec<_>>();
                Ok(Some(Value::from_slice_i64(
                    &data,
                    &[rows.len() as i64, columns as i64],
                )?))
            }
            GeneratePrompt::Text(_) => anyhow::bail!(
                "prompt_tokens request binding requires token ids; use a tokenizer adapter for text"
            ),
        },
        RuntimeInputRole::PromptText => {
            anyhow::bail!("prompt_text request binding requires a versioned tokenizer adapter")
        }
        RuntimeInputRole::NegativePromptText
        | RuntimeInputRole::NegativePromptTokens
        | RuntimeInputRole::GuidanceScale
        | RuntimeInputRole::Width
        | RuntimeInputRole::Height
        | RuntimeInputRole::DenoisingStrength
        | RuntimeInputRole::NumFrames
        | RuntimeInputRole::Fps
        | RuntimeInputRole::EnableAudio
        | RuntimeInputRole::ActionInput
        | RuntimeInputRole::ActionDomainId
        | RuntimeInputRole::ActionChunkSize
        | RuntimeInputRole::ConditionFrameIndices
        | RuntimeInputRole::VideoMedia => Ok(None),
        RuntimeInputRole::MaxIterations | RuntimeInputRole::MaxOutputTokens => {
            scalar_i64(request.options.max_new_tokens as i64).map(Some)
        }
        RuntimeInputRole::EosTokenIds => {
            let ids = if request.options.eos_token_ids.is_empty() {
                request.options.eos_token_id.into_iter().collect::<Vec<_>>()
            } else {
                request.options.eos_token_ids.clone()
            };
            if ids.is_empty() {
                return Ok(None);
            }
            let rows = match &request.prompt {
                GeneratePrompt::TokenRows(rows) => rows.len(),
                GeneratePrompt::Text(_) | GeneratePrompt::TokenIds(_) => 1,
            };
            let ids = ids.into_iter().map(i64::from).collect::<Vec<_>>();
            match contract.rank() {
                1 => Ok(Some(Value::from_slice_i64(
                    &ids,
                    &[i64::try_from(ids.len())?],
                )?)),
                2 => {
                    let data = (0..rows)
                        .flat_map(|_| ids.iter().copied())
                        .collect::<Vec<_>>();
                    Ok(Some(Value::from_slice_i64(
                        &data,
                        &[i64::try_from(rows)?, i64::try_from(ids.len())?],
                    )?))
                }
                rank => {
                    anyhow::bail!("EOS token-id workflow input must have rank 1 or 2, got {rank}")
                }
            }
        }
        RuntimeInputRole::EosTokenLengths => {
            let count = if !request.options.stop_on_eos {
                0
            } else if request.options.eos_token_ids.is_empty() {
                usize::from(request.options.eos_token_id.is_some())
            } else {
                request.options.eos_token_ids.len()
            };
            let rows = match &request.prompt {
                GeneratePrompt::TokenRows(rows) => rows.len(),
                GeneratePrompt::Text(_) | GeneratePrompt::TokenIds(_) => 1,
            };
            anyhow::ensure!(
                contract.rank() == 1,
                "EOS length workflow input must have rank 1, got {}",
                contract.rank()
            );
            Ok(Some(Value::from_slice_i64(
                &vec![i64::try_from(count)?; rows],
                &[i64::try_from(rows)?],
            )?))
        }
        RuntimeInputRole::Seed => {
            scalar_i64(request.options.seed.unwrap_or_default() as i64).map(Some)
        }
        RuntimeInputRole::SamplingTemperature => {
            scalar_f32(effective_sampling(request).temperature).map(Some)
        }
        RuntimeInputRole::SamplingTopK => {
            scalar_i64(effective_sampling(request).top_k as i64).map(Some)
        }
        RuntimeInputRole::SamplingTopP => scalar_f32(effective_sampling(request).top_p).map(Some),
        RuntimeInputRole::SamplingMinP => scalar_f32(effective_sampling(request).min_p).map(Some),
        RuntimeInputRole::Media
        | RuntimeInputRole::Constraint
        | RuntimeInputRole::SessionId
        | RuntimeInputRole::RowSelection
        | RuntimeInputRole::AdapterSegments
        | RuntimeInputRole::AdapterCounts
        | RuntimeInputRole::AdapterScales
        | RuntimeInputRole::AdapterActive => Ok(None),
    }
}

pub(crate) fn literal_element_bytes(
    scalar: &ScalarValue,
    dtype: &str,
) -> anyhow::Result<(Vec<u8>, DataType)> {
    match scalar {
        ScalarValue::Integer(value) => match dtype {
            "int64" => Ok((value.to_le_bytes().to_vec(), DataType::Int64)),
            "int32" => Ok((
                i32::try_from(*value)
                    .context("integer literal exceeds int32")?
                    .to_le_bytes()
                    .to_vec(),
                DataType::Int32,
            )),
            "int16" => Ok((
                i16::try_from(*value)
                    .context("integer literal exceeds int16")?
                    .to_le_bytes()
                    .to_vec(),
                DataType::Int16,
            )),
            "int8" => Ok((
                vec![i8::try_from(*value).context("integer literal exceeds int8")? as u8],
                DataType::Int8,
            )),
            "uint64" => Ok((
                u64::try_from(*value)
                    .context("integer literal is negative")?
                    .to_le_bytes()
                    .to_vec(),
                DataType::Uint64,
            )),
            "uint32" => Ok((
                u32::try_from(*value)
                    .context("integer literal exceeds uint32")?
                    .to_le_bytes()
                    .to_vec(),
                DataType::Uint32,
            )),
            "uint16" => Ok((
                u16::try_from(*value)
                    .context("integer literal exceeds uint16")?
                    .to_le_bytes()
                    .to_vec(),
                DataType::Uint16,
            )),
            "uint8" => Ok((
                vec![u8::try_from(*value).context("integer literal exceeds uint8")?],
                DataType::Uint8,
            )),
            _ => anyhow::bail!(
                "integer workflow literal is incompatible with declared dtype '{dtype}'"
            ),
        },
        ScalarValue::Float(value) => match dtype {
            "float32" | "fp32" => Ok(((*value as f32).to_le_bytes().to_vec(), DataType::Float32)),
            "float16" | "fp16" => Ok((
                half::f16::from_f64(*value).to_bits().to_le_bytes().to_vec(),
                DataType::Float16,
            )),
            "bfloat16" | "bf16" => Ok((
                half::bf16::from_f64(*value)
                    .to_bits()
                    .to_le_bytes()
                    .to_vec(),
                DataType::BFloat16,
            )),
            "float8_e4m3fn" | "fp8_e4m3fn" | "float8_e4m3" | "fp8_e4m3" => {
                let options = onnx_runtime_ep_api::float8_cast::CastAttributes::defaults(19)
                    .resolve(
                        "Cast",
                        onnx_runtime_ir::DataType::Float32,
                        onnx_runtime_ir::DataType::Float8E4M3FN,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let code = onnx_runtime_ep_api::float8_cast::Float8::E4M3FN.encode(*value, options);
                Ok((vec![code], DataType::Float8E4M3FN))
            }
            _ => anyhow::bail!(
                "floating-point workflow literal is incompatible with declared dtype '{dtype}'"
            ),
        },
        ScalarValue::Bool(value) if dtype == "bool" => Ok((vec![u8::from(*value)], DataType::Bool)),
        ScalarValue::String(_) => {
            anyhow::bail!("string literal workflow inputs require an adapter binding")
        }
        _ => anyhow::bail!("workflow literal is incompatible with declared dtype '{dtype}'"),
    }
}

fn workflow_literal_value(
    literal: &LiteralValue,
    contract: &TensorContract,
) -> anyhow::Result<Value> {
    let shape = literal_shape(literal, contract)?;
    workflow_literal_value_with_shape(literal, contract, &shape)
}

/// Materialize a literal across an explicitly resolved shape.
///
/// Split out from [`workflow_literal_value`] so a literal whose contract has
/// symbolic axes can be re-materialized once request inputs have bound those
/// symbols, instead of being frozen at the singleton `literal_shape` guess.
pub(crate) fn workflow_literal_value_with_shape(
    literal: &LiteralValue,
    contract: &TensorContract,
    shape: &[i64],
) -> anyhow::Result<Value> {
    let shape = shape.to_vec();
    let numel = shape_numel(&shape);
    match literal {
        // One scalar broadcasts to the whole tensor.
        LiteralValue::Scalar(scalar) => {
            let (bytes, dtype) = literal_element_bytes(scalar, contract.dtype.as_str())?;
            Value::from_raw_bytes(bytes.repeat(numel), &shape, dtype).map_err(Into::into)
        }
        // Explicit elements are laid out row-major and must fill the contract.
        LiteralValue::Elements(elements) => {
            if elements.len() != numel {
                anyhow::bail!(
                    "workflow literal declares {} elements but its contract holds {numel}",
                    elements.len()
                );
            }
            let mut bytes = Vec::new();
            let dtype = workflow_value_dtype("literal", contract.dtype.as_str())?;
            for element in elements {
                let (encoded, element_dtype) =
                    literal_element_bytes(element, contract.dtype.as_str())?;
                if element_dtype != dtype {
                    anyhow::bail!("workflow literal mixes element types");
                }
                bytes.extend_from_slice(&encoded);
            }
            Value::from_raw_bytes(bytes, &shape, dtype).map_err(Into::into)
        }
    }
}

fn scalar_or_batch_shape(contract: &TensorContract) -> anyhow::Result<Vec<i64>> {
    match contract.rank() {
        0 => Ok(Vec::new()),
        1 => Ok(vec![1]),
        rank => anyhow::bail!("request scalar binding requires rank 0 or 1, got {rank}"),
    }
}

fn workflow_contract_binding<'a>(
    contract: &'a onnx_genai_metadata::ComponentContract,
    role: &str,
) -> anyhow::Result<&'a str> {
    contract
        .bindings
        .get(role)
        .map(String::as_str)
        .with_context(|| {
            format!(
                "workflow contract '{}' has no '{role}' binding",
                contract.id
            )
        })
}

fn workflow_contract_parameter<'a>(
    contract: &'a onnx_genai_metadata::ComponentContract,
    name: &str,
) -> anyhow::Result<&'a str> {
    match contract.parameters.get(name) {
        Some(ScalarValue::String(value)) => Ok(value),
        _ => anyhow::bail!(
            "workflow contract '{}' requires string parameter '{name}'",
            contract.id
        ),
    }
}

fn workflow_adapter_input<'a>(
    component: &str,
    port: &str,
    inputs: &std::collections::BTreeMap<String, String>,
    values: &'a PipelineTensors,
) -> anyhow::Result<&'a Value> {
    let value_ref = inputs
        .get(port)
        .with_context(|| format!("workflow adapter '{component}' requires input port '{port}'"))?;
    values
        .get(value_ref)
        .with_context(|| format!("workflow adapter input value '{value_ref}' is unavailable"))
}

#[allow(clippy::too_many_arguments)]
fn insert_workflow_adapter_output(
    component: &str,
    port: &str,
    value: Value,
    outputs: &std::collections::BTreeMap<String, String>,
    declaration: &onnx_genai_metadata::WorkflowComponent,
    values: &mut PipelineTensors,
    component_symbols: &mut HashMap<String, i64>,
) -> anyhow::Result<()> {
    let value_ref = outputs.get(port).with_context(|| {
        format!("workflow adapter '{component}' requires output binding for port '{port}'")
    })?;
    let contract = declaration.ports.outputs.get(port).with_context(|| {
        format!("workflow adapter '{component}' has no declared output port '{port}'")
    })?;
    validate_workflow_value(
        value_ref,
        &value,
        contract,
        component_symbols,
        &std::collections::HashSet::new(),
    )?;
    values.insert(value_ref.clone(), value);
    Ok(())
}

fn resolve_workflow_shape(
    contract: &TensorContract,
    symbols: &HashMap<String, i64>,
) -> anyhow::Result<Vec<i64>> {
    contract
        .shape
        .iter()
        .map(|dimension| match dimension {
            TensorDimension::Fixed(value) => Ok(*value),
            TensorDimension::Symbol(symbol) => symbols.get(symbol).copied().with_context(|| {
                format!(
                    "workflow adapter output requires unresolved dimension '{symbol}' for allocation"
                )
            }),
            TensorDimension::Any => anyhow::bail!(
                "workflow adapter output shape contains Any, whose extent is unconstrained; \
                 bind a concrete input-derived symbol or fixed extent before allocation"
            ),
        })
        .collect()
}

fn resolve_workflow_adapter_shape(
    contract: &TensorContract,
    _symbols: &HashMap<String, i64>,
) -> anyhow::Result<Vec<i64>> {
    contract
        .shape
        .iter()
        .map(|dimension| match dimension {
            TensorDimension::Fixed(value) => Ok(*value),
            // Adapter outputs are produced before their concrete dimensions
            // exist. A symbol here is a typed dynamic axis, not permission to
            // borrow an equal-spelled extent from another component artifact
            // (for example a source image and generated latent that both call
            // their private axes "height").
            TensorDimension::Symbol(_) => Ok(-1),
            TensorDimension::Any => Ok(-1),
        })
        .collect()
}

fn workflow_iteration_value(
    index: usize,
    contract: &TensorContract,
    symbols: &HashMap<String, i64>,
) -> anyhow::Result<Value> {
    if contract.dtype != "int64" {
        anyhow::bail!(
            "workflow loop iteration requires dtype int64, got '{}'",
            contract.dtype
        );
    }
    let index = i64::try_from(index).context("workflow loop iteration exceeds int64")?;
    match contract.rank() {
        0 => Value::from_slice_i64(&[index], &[]).map_err(Into::into),
        1 => {
            let shape = resolve_workflow_shape(contract, symbols)?;
            let elements = shape_numel(&shape);
            Value::from_vec_i64(vec![index; elements], &shape).map_err(Into::into)
        }
        rank => anyhow::bail!("workflow loop iteration requires rank 0 or rank 1, got rank {rank}"),
    }
}

fn audio_tensor_to_value(
    tensor: onnx_genai_preprocess::audio::NamedAudioTensor,
) -> anyhow::Result<Value> {
    use onnx_genai_preprocess::audio::AudioTensorData;

    let shape = &tensor.shape;
    match tensor.data {
        AudioTensorData::Fp32(data) => Value::from_vec_f32(data, shape).map_err(Into::into),
        AudioTensorData::Int64(data) => Value::from_vec_i64(data, shape).map_err(Into::into),
    }
}

fn image_tensor_to_value(
    tensor: onnx_genai_preprocess::image::NamedImageTensor,
) -> anyhow::Result<Value> {
    use onnx_genai_preprocess::image::ImageTensorData;

    let shape = &tensor.shape;
    match tensor.data {
        ImageTensorData::Fp32(data) => Value::from_vec_f32(data, shape).map_err(Into::into),
        ImageTensorData::Fp16(data) => Value::from_vec_f16_bits(data, shape).map_err(Into::into),
        ImageTensorData::Bf16(data) => Value::from_vec_bf16_bits(data, shape).map_err(Into::into),
        ImageTensorData::Int64(data) => Value::from_vec_i64(data, shape).map_err(Into::into),
        ImageTensorData::Int32(data) => {
            typed_image_bytes(data, shape, DataType::Int32, i32::to_ne_bytes)
        }
        ImageTensorData::Int8(data) => Value::from_raw_bytes(
            data.into_iter().map(|value| value as u8).collect(),
            shape,
            DataType::Int8,
        )
        .map_err(Into::into),
        ImageTensorData::Uint8(data) => {
            Value::from_raw_bytes(data, shape, DataType::Uint8).map_err(Into::into)
        }
        ImageTensorData::Bool(data) => {
            Value::from_raw_bytes(data, shape, DataType::Bool).map_err(Into::into)
        }
    }
}

fn typed_image_bytes<T, const N: usize>(
    data: Vec<T>,
    shape: &[i64],
    dtype: DataType,
    to_bytes: impl Fn(T) -> [u8; N],
) -> anyhow::Result<Value> {
    let bytes = data.into_iter().flat_map(to_bytes).collect::<Vec<u8>>();
    Value::from_raw_bytes(bytes, shape, dtype).map_err(Into::into)
}

/// Concrete shape for a literal, given what the literal itself says.
///
/// A symbolic axis has no extent until something binds it. For a *scalar*
/// literal nothing does, so the axis starts as a singleton and later
/// request/component values unify the shared symbol.
///
/// An **element list is different: it carries its own extent.** A package that
/// declares `[eos_token_ids]` and lists two ids has stated the axis is 2, and
/// guessing 1 discards the only information available — which is why a
/// multi-EOS package failed with "declares 2 elements but its contract holds 1"
/// against a shape it had described correctly. When exactly one axis is
/// symbolic, the list divides out the fixed axes to size it. With more than one
/// unbound axis the split is genuinely ambiguous, so the singleton guess stands
/// and the caller gets the element-count error, which names the real problem.
fn literal_shape(literal: &LiteralValue, contract: &TensorContract) -> anyhow::Result<Vec<i64>> {
    let shape = &contract.shape;
    let unresolved_axes = shape
        .iter()
        .filter(|dimension| matches!(dimension, TensorDimension::Symbol(_) | TensorDimension::Any))
        .count();
    let fixed_extent: i64 = shape
        .iter()
        .filter_map(|dimension| match dimension {
            TensorDimension::Fixed(value) => Some(*value),
            TensorDimension::Symbol(_) | TensorDimension::Any => None,
        })
        .product();
    let unresolved_extent = match literal {
        LiteralValue::Elements(elements) if unresolved_axes == 1 && fixed_extent > 0 => {
            let elements = elements.len() as i64;
            anyhow::ensure!(
                elements % fixed_extent == 0,
                "workflow literal lists {elements} elements, which does not divide evenly \
                 across the contract's fixed axes ({fixed_extent} elements per symbolic step)"
            );
            elements / fixed_extent
        }
        _ => 1,
    };
    Ok(shape
        .iter()
        .map(|dimension| match dimension {
            TensorDimension::Fixed(value) => *value,
            TensorDimension::Symbol(_) | TensorDimension::Any => unresolved_extent,
        })
        .collect())
}

fn shape_numel(shape: &[i64]) -> usize {
    shape.iter().map(|dimension| *dimension as usize).product()
}

/// Resolve each declared output port's contract shape to concrete dimensions
/// using the invocation's already-bound component symbols.
///
/// Returns only ports whose every dimension is known now (a fixed dim, or a
/// symbol the inputs already bound) — a genuinely dynamic output dimension is
/// omitted, so the native CUDA seam can pre-allocate a device output buffer for
/// the resolvable ones (keeping a recurring/state tensor device-resident) and
/// fall back to host materialization for the rest. Backend-agnostic: the ORT
/// path ignores it.
fn resolve_component_output_shapes(
    declaration: &onnx_genai_metadata::WorkflowComponent,
    selected_outputs: &std::collections::BTreeMap<String, String>,
    symbols: &HashMap<String, i64>,
    dynamic_symbols: &std::collections::HashSet<String>,
) -> std::collections::BTreeMap<String, Vec<usize>> {
    let mut resolved = std::collections::BTreeMap::new();
    let ownership_companions = super::batching::component_output_ownership_companions(declaration);
    for port in selected_outputs.keys() {
        // Native CUDA treats every resolved output shape as permission to bind
        // a device buffer. Ownership metadata is tiny and must be host-readable
        // for validation, so leave only those outputs unbound.
        if ownership_companions.contains(port) {
            continue;
        }
        let Some(contract) = declaration.ports.outputs.get(port) else {
            continue;
        };
        let shape = &contract.shape;
        let mut dims = Vec::with_capacity(shape.len());
        let mut fully_known = true;
        for dim in shape {
            match dim {
                TensorDimension::Fixed(value) if *value >= 0 => dims.push(*value as usize),
                TensorDimension::Symbol(symbol) if !dynamic_symbols.contains(symbol) => {
                    match symbols.get(symbol) {
                        Some(value) if *value >= 0 => dims.push(*value as usize),
                        _ => {
                            fully_known = false;
                            break;
                        }
                    }
                }
                _ => {
                    fully_known = false;
                    break;
                }
            }
        }
        if fully_known {
            resolved.insert(port.clone(), dims);
        }
    }
    resolved
}

pub(super) fn workflow_dynamic_symbols(
    workflow: &WorkflowSpec,
) -> std::collections::HashSet<String> {
    workflow
        .state
        .values()
        .filter_map(|state| match &state.recurrence {
            onnx_genai_metadata::ShapeRecurrence::Growing { axis, .. }
            | onnx_genai_metadata::ShapeRecurrence::Bounded { axis, .. } => state
                .contract
                .shape
                .get(*axis)
                .and_then(|dimension| match dimension {
                    TensorDimension::Symbol(symbol) => Some(symbol.clone()),
                    TensorDimension::Fixed(_) | TensorDimension::Any => None,
                }),
            onnx_genai_metadata::ShapeRecurrence::Invariant => None,
        })
        .collect::<std::collections::HashSet<_>>()
}

pub(super) fn validate_workflow_value(
    name: &str,
    value: &Value,
    contract: &TensorContract,
    symbols: &mut HashMap<String, i64>,
    dynamic_symbols: &std::collections::HashSet<String>,
) -> anyhow::Result<()> {
    validate_workflow_tensor_layout(
        name,
        value.dtype(),
        value.shape(),
        contract,
        symbols,
        dynamic_symbols,
    )
}

/// Resolve the actual numeric Value carrier independently of tensor geometry.
/// Shared by runtime validation and opt-in portable participant admission.
pub(crate) fn workflow_value_dtype(name: &str, dtype: &str) -> anyhow::Result<DataType> {
    Ok(match dtype {
        "float32" | "fp32" => DataType::Float32,
        "float16" | "fp16" => DataType::Float16,
        "bfloat16" | "bf16" => DataType::BFloat16,
        // FP8 state and activations are ordinary 1-byte ORT tensors. Whether a
        // kernel can COMPUTE on them is an execution-provider question answered
        // at binding time; refusing to carry the value here would turn a
        // capability gap into a false schema error.
        "float8_e4m3fn" | "fp8_e4m3fn" | "float8_e4m3" | "fp8_e4m3" => DataType::Float8E4M3FN,
        "float8_e5m2" | "fp8_e5m2" => DataType::Float8E5M2,
        "int64" => DataType::Int64,
        "int32" => DataType::Int32,
        "int16" => DataType::Int16,
        "int8" => DataType::Int8,
        "uint64" => DataType::Uint64,
        "uint32" => DataType::Uint32,
        "uint16" => DataType::Uint16,
        "uint8" => DataType::Uint8,
        "bool" => DataType::Bool,
        dtype => anyhow::bail!(
            "workflow value '{name}' uses unsupported dtype '{dtype}'; use an explicitly supported numeric Value ABI dtype or implement its complete carrier"
        ),
    })
}

/// Validate declared tensor geometry before any portable payload is admitted.
pub(super) fn validate_workflow_tensor_layout(
    name: &str,
    dtype: DataType,
    shape: &[i64],
    contract: &TensorContract,
    symbols: &mut HashMap<String, i64>,
    dynamic_symbols: &std::collections::HashSet<String>,
) -> anyhow::Result<()> {
    let expected_dtype = workflow_value_dtype(name, &contract.dtype)?;
    if dtype != expected_dtype {
        anyhow::bail!(
            "workflow value '{name}' has dtype {:?}, expected {}",
            dtype,
            contract.dtype
        );
    }
    if shape.len() != contract.rank() {
        anyhow::bail!(
            "workflow value '{name}' has rank {}, but required shape {:?} has rank {}",
            shape.len(),
            contract.shape,
            contract.rank()
        );
    }
    for (axis, (declared, actual)) in contract.shape.iter().zip(shape).enumerate() {
        let symbolic_actual = if contract.batch_layout.request_axis() == Some(axis) {
            let factor = i64::try_from(contract.batch_layout.request_expansion_factor())?;
            anyhow::ensure!(
                factor > 0,
                "workflow value '{name}' has a zero request expansion factor"
            );
            if actual % factor != 0 {
                anyhow::bail!(
                    "workflow value '{name}' axis {axis} is {actual}, which is not divisible \
                         by its request expansion factor {factor}"
                );
            }
            actual / factor
        } else {
            *actual
        };
        match declared {
            TensorDimension::Fixed(expected) if expected != actual => anyhow::bail!(
                "workflow value '{name}' axis {axis} is {actual}, expected {expected}"
            ),
            TensorDimension::Symbol(symbol) if dynamic_symbols.contains(symbol) => {}
            TensorDimension::Symbol(symbol) => match symbols.get(symbol) {
                Some(expected) if *expected != symbolic_actual => anyhow::bail!(
                    "workflow value '{name}' axis {axis} binds symbol '{symbol}' to \
                         {symbolic_actual}, but it was already {expected}"
                ),
                Some(_) => {}
                None => {
                    symbols.insert(symbol.clone(), symbolic_actual);
                }
            },
            TensorDimension::Fixed(_) => {}
            TensorDimension::Any => {}
        }
    }
    Ok(())
}

fn validate_workflow_padding_values(
    workflow: &WorkflowSpec,
    values: &PipelineTensors,
) -> anyhow::Result<()> {
    for (name, input) in &workflow.inputs {
        let Some(value) = values.get(name) else {
            continue;
        };
        for padding in &input.contract.padding {
            let axis = input
                .contract
                .shape
                .iter()
                .position(|dimension| {
                    dimension == &TensorDimension::Symbol(padding.dimension.clone())
                })
                .with_context(|| {
                    format!(
                        "workflow input '{name}' padding dimension '{}' is not present in its shape",
                        padding.dimension
                    )
                })?;
            let extent = value.shape()[axis];
            let lengths = values.get(&padding.valid_lengths).with_context(|| {
                format!(
                    "workflow input '{name}' requires padding.valid_lengths companion '{}'",
                    padding.valid_lengths
                )
            })?;
            for (row, length) in lengths.to_vec_i64()?.into_iter().enumerate() {
                anyhow::ensure!(
                    (0..=extent).contains(&length),
                    "workflow input '{name}' padding.valid_lengths companion '{}' row {row} is \
                     {length}, expected an explicit logical extent in 0..={extent} for padded \
                     dimension '{}'",
                    padding.valid_lengths,
                    padding.dimension
                );
            }
        }
    }
    Ok(())
}

struct PreparedComponentInputs<'a> {
    resolved: Vec<(&'a str, &'a Value)>,
    symbols: HashMap<String, i64>,
    request_count: usize,
}

fn prepare_component_batch_inputs<'a>(
    component: &str,
    declaration: &onnx_genai_metadata::WorkflowComponent,
    bindings: &'a BTreeMap<String, String>,
    values: &'a PipelineTensors,
    workflow_request_count: usize,
) -> anyhow::Result<PreparedComponentInputs<'a>> {
    prepare_component_batch_inputs_impl(
        component,
        declaration,
        bindings,
        values,
        workflow_request_count,
        false,
    )
}

fn prepare_hosted_component_batch_inputs<'a>(
    component: &str,
    declaration: &onnx_genai_metadata::WorkflowComponent,
    bindings: &'a BTreeMap<String, String>,
    values: &'a PipelineTensors,
    workflow_request_count: usize,
) -> anyhow::Result<PreparedComponentInputs<'a>> {
    prepare_component_batch_inputs_impl(
        component,
        declaration,
        bindings,
        values,
        workflow_request_count,
        true,
    )
}

fn prepare_component_batch_inputs_impl<'a>(
    component: &str,
    declaration: &onnx_genai_metadata::WorkflowComponent,
    bindings: &'a BTreeMap<String, String>,
    values: &'a PipelineTensors,
    workflow_request_count: usize,
    allow_runtime_owned_inputs: bool,
) -> anyhow::Result<PreparedComponentInputs<'a>> {
    let mut symbols = HashMap::new();
    let dynamic = std::collections::HashSet::new();
    let resolved = bindings
        .iter()
        .filter_map(|(port, value)| {
            let tensor = match values.get(value) {
                Some(tensor) => tensor,
                None if allow_runtime_owned_inputs => return None,
                None => {
                    return Some(Err(anyhow::anyhow!(
                        "workflow component '{component}' input '{port}' references unavailable \
                         value '{value}'"
                    )));
                }
            };
            if let Some(contract) = declaration.ports.inputs.get(port)
                && let Err(error) =
                    validate_workflow_value(value, tensor, contract, &mut symbols, &dynamic)
            {
                return Some(Err(error));
            }
            Some(Ok((port.as_str(), tensor)))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let request_count = super::batching::validate_workflow_component_batch_before_enqueue(
        component,
        declaration,
        &resolved,
        &symbols,
        workflow_request_count,
        allow_runtime_owned_inputs,
    )?;
    Ok(PreparedComponentInputs {
        resolved,
        symbols,
        request_count,
    })
}

fn clear_bound_component_outputs(outputs: &BTreeMap<String, String>, values: &mut PipelineTensors) {
    for value in outputs.values() {
        values.remove(value);
    }
}

fn take_bound_component_outputs(
    component: &str,
    outputs: &BTreeMap<String, String>,
    values: &mut PipelineTensors,
    allow_runtime_owned_outputs: bool,
) -> anyhow::Result<Vec<(String, Value)>> {
    let mut produced = Vec::with_capacity(outputs.len());
    for (port, value_ref) in outputs {
        let Some(value) = values.remove(value_ref) else {
            if allow_runtime_owned_outputs {
                continue;
            }
            clear_bound_component_outputs(outputs, values);
            anyhow::bail!(
                "workflow component '{component}' did not produce bound output port '{port}' \
                 as value '{value_ref}'"
            );
        };
        produced.push((port.clone(), value));
    }
    Ok(produced)
}

#[allow(clippy::too_many_arguments)]
fn validate_and_publish_component_outputs(
    component: &str,
    declaration: &onnx_genai_metadata::WorkflowComponent,
    input_bindings: &BTreeMap<String, String>,
    output_bindings: &BTreeMap<String, String>,
    produced: Vec<(String, Value)>,
    values: &mut PipelineTensors,
    component_symbols: &mut HashMap<String, i64>,
    component_dynamic_symbols: &std::collections::HashSet<String>,
    expected_requests: usize,
) -> anyhow::Result<()> {
    let mut pending = Vec::new();
    for (port, tensor) in produced {
        let Some(value_ref) = output_bindings.get(&port) else {
            continue;
        };
        if let Some(contract) = declaration.ports.outputs.get(&port) {
            validate_workflow_value(
                value_ref,
                &tensor,
                contract,
                component_symbols,
                component_dynamic_symbols,
            )?;
        }
        pending.push((port, value_ref.clone(), tensor));
    }

    let inputs = input_bindings
        .iter()
        .filter_map(|(port, value_ref)| values.get(value_ref).map(|value| (port.as_str(), value)))
        .collect::<Vec<_>>();
    let outputs = pending
        .iter()
        .map(|(port, _, value)| (port.as_str(), value))
        .collect::<Vec<_>>();
    super::batching::validate_component_outputs_before_publish(
        component,
        declaration,
        &inputs,
        &outputs,
        expected_requests,
    )?;

    for (_, value_ref, value) in pending {
        values.insert(value_ref, value);
    }
    Ok(())
}

fn validate_state_recurrence(
    cell: &str,
    current: &Value,
    next: &Value,
    state: &onnx_genai_metadata::WorkflowStateCell,
    values: &PipelineTensors,
) -> anyhow::Result<()> {
    if current.dtype() != next.dtype() || current.shape().len() != next.shape().len() {
        anyhow::bail!("workflow state '{cell}' update must preserve dtype and rank");
    }
    match &state.recurrence {
        onnx_genai_metadata::ShapeRecurrence::Invariant => {
            if current.shape() != next.shape() {
                anyhow::bail!(
                    "workflow state '{cell}' is invariant but changed shape from {:?} to {:?}",
                    current.shape(),
                    next.shape()
                );
            }
        }
        onnx_genai_metadata::ShapeRecurrence::Growing {
            axis,
            increment,
            max,
        } => {
            for (index, (before, after)) in current.shape().iter().zip(next.shape()).enumerate() {
                if index != *axis && before != after {
                    anyhow::bail!(
                        "workflow state '{cell}' changed non-growing axis {index} from {before} \
                         to {after}"
                    );
                }
            }
            let growth = workflow_usize_rows(values, increment)?;
            let limits = workflow_usize_rows(values, max)?;
            let before = *current.shape().get(*axis).with_context(|| {
                format!("workflow state '{cell}' grows outside its tensor rank")
            })?;
            let after = *next.shape().get(*axis).with_context(|| {
                format!("workflow state '{cell}' grows outside its tensor rank")
            })?;
            if growth.len() > 1 || limits.len() > 1 {
                anyhow::ensure!(
                    state.service_group.is_some(),
                    "workflow state '{cell}' uses per-row growth without a KV service group"
                );
                let rows = growth.len().max(limits.len());
                for row in 0..rows {
                    let growth = growth[if growth.len() == 1 { 0 } else { row }];
                    let limit = limits[if limits.len() == 1 { 0 } else { row }];
                    anyhow::ensure!(
                        growth <= limit,
                        "workflow state '{cell}' row {row} growth {growth} exceeds maximum {limit}"
                    );
                }
                let storage_limit = limits.iter().copied().max().unwrap_or_default();
                anyhow::ensure!(
                    usize::try_from(after).is_ok_and(|after| after <= storage_limit),
                    "workflow state '{cell}' dense storage extent {after} exceeds maximum \
                     {storage_limit}"
                );
            } else {
                let growth =
                    i64::try_from(growth[0]).context("workflow state growth exceeds i64")?;
                let limit = i64::try_from(limits[0]).context("workflow state limit exceeds i64")?;
                let expected = before
                    .checked_add(growth)
                    .with_context(|| format!("workflow state '{cell}' shape growth overflowed"))?;
                if after != expected {
                    anyhow::bail!(
                        "workflow state '{cell}' growing axis {axis} changed from {before} to \
                         {after}, expected {expected}"
                    );
                }
                if after > limit {
                    anyhow::bail!(
                        "workflow state '{cell}' growing axis {axis} reached {after}, above maximum \
                         {limit}"
                    );
                }
            }
        }
        onnx_genai_metadata::ShapeRecurrence::Bounded { axis, max } => {
            for (index, (before, after)) in current.shape().iter().zip(next.shape()).enumerate() {
                if index != *axis && before != after {
                    anyhow::bail!(
                        "workflow state '{cell}' changed non-bounded axis {index} from {before} \
                         to {after}"
                    );
                }
            }
            let limit = i64::try_from(workflow_scalar_usize(values, max)?)
                .context("workflow state bounded-axis limit exceeds i64")?;
            let before = *current.shape().get(*axis).with_context(|| {
                format!("workflow state '{cell}' bounded axis is outside its tensor rank")
            })?;
            let after = *next.shape().get(*axis).with_context(|| {
                format!("workflow state '{cell}' bounded axis is outside its tensor rank")
            })?;
            if before > limit || after > limit {
                anyhow::bail!(
                    "workflow state '{cell}' bounded axis {axis} changed from {before} to {after}, \
                     above maximum {limit}"
                );
            }
        }
    }
    Ok(())
}

fn clone_pipeline_tensors(values: &PipelineTensors) -> anyhow::Result<PipelineTensors> {
    values
        .iter()
        .map(|(name, value)| Ok((name.clone(), clone_value(value)?)))
        .collect()
}

pub(super) fn for_each_workflow_emit<'a>(
    node: &'a WorkflowNode,
    visit: &mut impl FnMut(&'a WorkflowNode),
) {
    match node {
        WorkflowNode::Sequence { nodes } => {
            for node in nodes {
                for_each_workflow_emit(node, visit);
            }
        }
        WorkflowNode::Loop { setup, body, .. } => {
            for_each_workflow_emit(setup, visit);
            for_each_workflow_emit(body, visit);
        }
        WorkflowNode::Branch { cases, default, .. } => {
            for case in cases.values() {
                for_each_workflow_emit(case, visit);
            }
            if let Some(default) = default {
                for_each_workflow_emit(default, visit);
            }
        }
        WorkflowNode::Emit { .. } => visit(node),
        WorkflowNode::Invoke { .. }
        | WorkflowNode::Transfer { .. }
        | WorkflowNode::ExecutionIsland { .. } => {}
    }
}

fn workflow_emitted_outputs(node: &WorkflowNode) -> std::collections::HashSet<String> {
    let mut outputs = std::collections::HashSet::new();
    for_each_workflow_emit(node, &mut |emit| {
        if let WorkflowNode::Emit { output, .. } = emit {
            outputs.insert(output.clone());
        }
    });
    outputs
}

/// Outputs the workflow fills one request row at a time.
///
/// This is derived from structure, never from serialized row identities. An
/// emit is ragged when it carries a per-row `valid_length` or a per-row guard:
/// the rows then contribute different amounts and cannot share one dense
/// tensor. Raggedness is a property of the *output*, not of the individual
/// emit, so an output that is ragged anywhere is row-wise everywhere; that is
/// what lets an append loop mix a ragged accept step with a single-token
/// forced step and still produce one row per request.
pub(super) fn workflow_row_wise_outputs(node: &WorkflowNode) -> std::collections::HashSet<String> {
    let mut outputs = std::collections::HashSet::new();
    for_each_workflow_emit(node, &mut |emit| {
        if let WorkflowNode::Emit {
            output,
            valid_length,
            when,
            ..
        } = emit
            && (valid_length.is_some() || when.is_some())
        {
            outputs.insert(output.clone());
        }
    });
    outputs
}

fn collect_workflow_value_uses(node: &WorkflowNode, uses: &mut HashMap<String, usize>) {
    let mut used = |value: &str| *uses.entry(value.to_string()).or_default() += 1;
    match node {
        WorkflowNode::Sequence { nodes } => {
            for node in nodes {
                collect_workflow_value_uses(node, uses);
            }
        }
        WorkflowNode::Invoke { inputs, .. } => {
            for value in inputs.values() {
                used(value);
            }
        }
        WorkflowNode::Loop {
            setup,
            body,
            continue_when,
            max_iterations,
            carried,
            ..
        } => {
            used(continue_when);
            used(max_iterations);
            for carry in carried {
                used(&carry.current);
                used(&carry.body_output);
            }
            collect_workflow_value_uses(setup, uses);
            collect_workflow_value_uses(body, uses);
        }
        WorkflowNode::Branch {
            predicate,
            cases,
            default,
            outputs,
            ..
        } => {
            used(predicate);
            for phi in outputs.values() {
                for value in phi.cases.values() {
                    used(value);
                }
                if let Some(value) = &phi.default {
                    used(value);
                }
            }
            for case in cases.values() {
                collect_workflow_value_uses(case, uses);
            }
            if let Some(default) = default {
                collect_workflow_value_uses(default, uses);
            }
        }
        WorkflowNode::Emit {
            value,
            when,
            valid_length,
            ..
        } => {
            used(value);
            if let Some(value) = when {
                used(value);
            }
            if let Some(value) = valid_length {
                used(value);
            }
        }
        WorkflowNode::Transfer { input, .. } => used(input),
        WorkflowNode::ExecutionIsland { .. } => {}
    }
}

pub(super) fn compile_movable_emit_values(
    node: &WorkflowNode,
    workflow: &WorkflowSpec,
) -> std::collections::HashSet<String> {
    fn collect_emits(node: &WorkflowNode, emits: &mut std::collections::HashSet<String>) {
        match node {
            WorkflowNode::Sequence { nodes } => {
                for node in nodes {
                    collect_emits(node, emits);
                }
            }
            WorkflowNode::Loop { setup, body, .. } => {
                collect_emits(setup, emits);
                collect_emits(body, emits);
            }
            WorkflowNode::Branch { cases, default, .. } => {
                for case in cases.values() {
                    collect_emits(case, emits);
                }
                if let Some(default) = default {
                    collect_emits(default, emits);
                }
            }
            WorkflowNode::Emit {
                value,
                when: None,
                valid_length: None,
                mode: WorkflowEmitMode::Replace,
                ..
            } => {
                emits.insert(value.clone());
            }
            WorkflowNode::Invoke { .. }
            | WorkflowNode::Emit { .. }
            | WorkflowNode::Transfer { .. }
            | WorkflowNode::ExecutionIsland { .. } => {}
        }
    }

    let mut uses = HashMap::new();
    collect_workflow_value_uses(node, &mut uses);
    let mut emits = std::collections::HashSet::new();
    collect_emits(node, &mut emits);
    emits.retain(|value| uses.get(value) == Some(&1) && !workflow.inputs.contains_key(value));
    emits
}

pub(super) fn compile_aliasable_output_values(
    node: &WorkflowNode,
) -> std::collections::HashSet<String> {
    fn collect_single_run_outputs(
        node: &WorkflowNode,
        repeated: bool,
        outputs: &mut std::collections::HashSet<String>,
    ) {
        match node {
            WorkflowNode::Sequence { nodes } => {
                for node in nodes {
                    collect_single_run_outputs(node, repeated, outputs);
                }
            }
            WorkflowNode::Invoke {
                outputs: produced, ..
            } if !repeated => outputs.extend(produced.values().cloned()),
            WorkflowNode::Loop { setup, body, .. } => {
                collect_single_run_outputs(setup, repeated, outputs);
                collect_single_run_outputs(body, true, outputs);
            }
            WorkflowNode::Branch { cases, default, .. } => {
                for case in cases.values() {
                    collect_single_run_outputs(case, repeated, outputs);
                }
                if let Some(default) = default {
                    collect_single_run_outputs(default, repeated, outputs);
                }
            }
            WorkflowNode::Invoke { .. }
            | WorkflowNode::Emit { .. }
            | WorkflowNode::Transfer { .. }
            | WorkflowNode::ExecutionIsland { .. } => {}
        }
    }

    let mut outputs = std::collections::HashSet::new();
    collect_single_run_outputs(node, false, &mut outputs);
    outputs
}

// A cold-proven delivery-only output keeps one current chunk in its VM slot.
// The canonical journal owns committed delivery; ordinary outputs still aggregate.
fn retain_append_value(
    previous: Option<&Value>,
    emitted: Value,
    axis: Option<usize>,
    delivery_only: bool,
) -> anyhow::Result<Value> {
    if !delivery_only && let Some(previous) = previous {
        append_workflow_value(previous, &emitted, append_axis(axis, &emitted))
    } else {
        Ok(emitted)
    }
}

#[cfg(test)]
mod delivery_only_append_tests {
    use super::*;

    #[test]
    fn selected_delivery_slot_retains_one_chunk_while_ordinary_append_keeps_aggregate()
    -> anyhow::Result<()> {
        let mut selected = None;
        let mut ordinary = None;
        for i in 0..64 {
            let chunk = || Value::from_slice_f32(&[i as f32; 6], &[1, 2, 3]);
            selected = Some(retain_append_value(
                selected.as_ref(),
                chunk()?,
                Some(2),
                true,
            )?);
            ordinary = Some(retain_append_value(
                ordinary.as_ref(),
                chunk()?,
                Some(2),
                false,
            )?);
            assert_eq!(selected.as_ref().unwrap().shape(), &[1, 2, 3]);
            assert_eq!(selected.as_ref().unwrap().to_vec_f32()?, vec![i as f32; 6]);
            assert_eq!(ordinary.as_ref().unwrap().shape(), &[1, 2, 3 * (i + 1)]);
        }
        Ok(())
    }
}

fn append_workflow_value(previous: &Value, next: &Value, axis: usize) -> anyhow::Result<Value> {
    if previous.dtype() != next.dtype() || previous.shape().len() != next.shape().len() {
        anyhow::bail!("workflow append emit requires matching dtype and rank");
    }
    let mut shape = previous.shape().to_vec();
    anyhow::ensure!(
        axis < shape.len(),
        "workflow append emit axis {axis} exceeds rank {}",
        shape.len()
    );
    for (index, (left, right)) in previous.shape().iter().zip(next.shape()).enumerate() {
        if index != axis && left != right {
            anyhow::bail!("workflow append emit requires equal non-appended dimensions");
        }
    }
    // Elements per slice of the appended axis, so a non-final axis interleaves
    // correctly instead of concatenating the wrong dimension.
    let inner = shape[axis + 1..]
        .iter()
        .map(|dimension| *dimension as usize)
        .product::<usize>();
    let left_width = shape[axis] as usize * inner;
    let right_width = next.shape()[axis] as usize * inner;
    let outer = shape[..axis]
        .iter()
        .map(|dimension| *dimension as usize)
        .product::<usize>();
    shape[axis] += next.shape()[axis];
    let dtype = previous.dtype();
    let element_size = dtype.byte_size();
    let left = previous.to_raw_bytes()?;
    let right = next.to_raw_bytes()?;
    let mut data = Vec::with_capacity(left.len() + right.len());
    for row in 0..outer {
        data.extend_from_slice(
            &left[row * left_width * element_size..(row + 1) * left_width * element_size],
        );
        data.extend_from_slice(
            &right[row * right_width * element_size..(row + 1) * right_width * element_size],
        );
    }
    Value::from_raw_bytes(data, &shape, dtype).map_err(Into::into)
}

/// Axis an append emit grows along: the declared one, or the final axis.
fn append_axis(axis: Option<usize>, value: &Value) -> usize {
    axis.unwrap_or_else(|| value.shape().len().saturating_sub(1))
}

fn emit_chunk_contract(
    output: &onnx_genai_metadata::TensorContract,
    emitted: &Value,
    axis: Option<usize>,
) -> anyhow::Result<onnx_genai_metadata::TensorContract> {
    emit_chunk_contract_for_shape(output, emitted.shape(), axis)
}

pub(super) fn emit_chunk_contract_for_shape(
    output: &TensorContract,
    emitted_shape: &[i64],
    axis: Option<usize>,
) -> anyhow::Result<TensorContract> {
    let mut contract = output.clone();
    let shape = &mut contract.shape;
    let index = axis.unwrap_or(shape.len().saturating_sub(1));
    anyhow::ensure!(
        index < shape.len() && index < emitted_shape.len(),
        "workflow prefix/append emit axis {index} exceeds the value rank"
    );
    shape[index] = TensorDimension::Fixed(emitted_shape[index]);
    Ok(contract)
}

fn slice_workflow_prefix(
    value: &Value,
    valid_length: usize,
    axis: Option<usize>,
) -> anyhow::Result<Value> {
    let mut shape = value.shape().to_vec();
    let rank = shape.len();
    anyhow::ensure!(
        rank >= 1,
        "workflow emit valid_length requires a value with rank >= 1"
    );
    let index = axis.unwrap_or(rank - 1);
    anyhow::ensure!(
        index < rank,
        "workflow emit valid_length axis {index} exceeds rank {rank}"
    );
    let available =
        usize::try_from(shape[index]).context("workflow emit has a negative growth axis")?;
    if valid_length > available {
        anyhow::bail!(
            "workflow emit valid_length {valid_length} exceeds growth-axis extent {available}"
        );
    }
    let inner = shape[index + 1..]
        .iter()
        .map(|dimension| usize::try_from(*dimension))
        .collect::<Result<Vec<_>, _>>()
        .context("workflow emit has a negative dimension")?
        .into_iter()
        .product::<usize>();
    let outer = shape[..index]
        .iter()
        .map(|dimension| usize::try_from(*dimension))
        .collect::<Result<Vec<_>, _>>()
        .context("workflow emit has a negative dimension")?
        .into_iter()
        .product::<usize>();
    let dtype = value.dtype();
    let element_size = dtype.byte_size();
    let source = value.to_raw_bytes()?;
    let kept = valid_length * inner;
    let stride = available * inner;
    let mut data = Vec::with_capacity(outer * kept * element_size);
    for row in 0..outer {
        let start = row * stride * element_size;
        data.extend_from_slice(&source[start..start + kept * element_size]);
    }
    shape[index] = i64::try_from(valid_length).context("workflow emit valid_length exceeds i64")?;
    Value::from_raw_bytes(data, &shape, dtype).map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn emit_workflow_rows(
    values: &mut PipelineTensors,
    tensor: &Value,
    value_name: &str,
    output: &str,
    output_contract: &onnx_genai_metadata::TensorContract,
    mode: &WorkflowEmitMode,
    guards: Option<&[bool]>,
    lengths: Option<&[usize]>,
    axis: Option<usize>,
    emit_counts: &mut HashMap<String, usize>,
    telemetry: &mut WorkflowRunTelemetry,
    symbols: &HashMap<String, i64>,
    dynamic_symbols: &std::collections::HashSet<String>,
) -> anyhow::Result<()> {
    emit_workflow_rows_with_publications(
        values,
        tensor,
        value_name,
        output,
        output_contract,
        mode,
        guards,
        lengths,
        axis,
        emit_counts,
        None,
        &mut None,
        telemetry,
        symbols,
        dynamic_symbols,
        false,
    )
    .map(|_| ())
}

#[allow(clippy::too_many_arguments)]
fn emit_workflow_rows_with_publications(
    values: &mut PipelineTensors,
    tensor: &Value,
    value_name: &str,
    output: &str,
    output_contract: &onnx_genai_metadata::TensorContract,
    mode: &WorkflowEmitMode,
    guards: Option<&[bool]>,
    lengths: Option<&[usize]>,
    axis: Option<usize>,
    emit_counts: &mut HashMap<String, usize>,
    stream: Option<&str>,
    publication_journal: &mut Option<OutputPublicationJournal>,
    telemetry: &mut WorkflowRunTelemetry,
    symbols: &HashMap<String, i64>,
    dynamic_symbols: &std::collections::HashSet<String>,
    observe_generation_tokens: bool,
) -> anyhow::Result<Vec<Vec<crate::TokenId>>> {
    let rows = tensor
        .shape()
        .first()
        .copied()
        .context("per-row workflow emit requires rank >= 1")?;
    let rows = usize::try_from(rows).context("workflow emit has a negative batch dimension")?;
    for cardinality in [guards.map(<[bool]>::len), lengths.map(<[usize]>::len)]
        .into_iter()
        .flatten()
    {
        anyhow::ensure!(
            cardinality == 1 || cardinality == rows,
            "workflow emit row control has {cardinality} values for batch {rows}"
        );
    }
    let mut row_names = vec![String::new(); rows];
    let mut staged_generation_tokens = Vec::new();
    for row in 0..rows {
        let active = guards.is_none_or(|values| values[if values.len() == 1 { 0 } else { row }]);
        if !active {
            continue;
        }
        let length = lengths.map(|values| values[if values.len() == 1 { 0 } else { row }]);
        let emitted = slice_workflow_row(tensor, row, length, axis)?;
        let validation_contract = if length.is_some() || matches!(mode, WorkflowEmitMode::Append) {
            emit_chunk_contract(output_contract, &emitted, axis)?
        } else {
            output_contract.clone()
        };
        let mut row_symbols = symbols.clone();
        if let Some(TensorDimension::Symbol(batch)) = validation_contract.shape.first() {
            row_symbols.insert(batch.clone(), 1);
        }
        validate_workflow_value(
            value_name,
            &emitted,
            &validation_contract,
            &mut row_symbols,
            dynamic_symbols,
        )?;
        let row_output = format!("{output}.row.{row}");
        if let Some(generation) = telemetry
            .generation_output
            .as_mut()
            .filter(|generation| generation.name == output)
        {
            generation.validate_chunk(Some(row), &emitted, values.get(&row_output), mode, axis)?;
        }
        if observe_generation_tokens {
            staged_generation_tokens.push(
                emitted
                    .to_vec_i64()?
                    .into_iter()
                    .map(|token| {
                        u32::try_from(token).context("the workflow emitted a token outside uint32")
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?,
            );
        }
        if let Some(journal) = publication_journal.as_mut() {
            journal
                .publish(output, stream, mode, Some(clone_value(&emitted)?))
                .with_context(|| {
                    format!(
                        "workflow row {row} emit {mode:?} at output '{output}' cannot publish \
                         its output envelope"
                    )
                })?;
        }
        if telemetry.first_emit_ns.is_none() {
            telemetry.first_emit_ns = telemetry
                .started
                .map(|started| started.elapsed().as_nanos());
        }
        telemetry.emit_events += 1;
        telemetry.emitted_elements += emitted.numel() as u64;
        telemetry.record_output_publication(output);
        row_names[row] = row_output.clone();
        match mode {
            WorkflowEmitMode::Replace => {
                values.insert(row_output, emitted);
            }
            WorkflowEmitMode::Append => {
                let appended = retain_append_value(
                    values.get(&row_output),
                    emitted,
                    axis,
                    publication_journal
                        .as_ref()
                        .is_some_and(|journal| journal.is_partition_output(output)),
                )?;
                values.insert(row_output, appended);
            }
            WorkflowEmitMode::Event => {
                let index = emit_counts.entry(row_output.clone()).or_default();
                values.insert(format!("{row_output}.{index}"), clone_value(&emitted)?);
                *index += 1;
                values.insert(row_output, emitted);
            }
            WorkflowEmitMode::Retract | WorkflowEmitMode::Finalize => {
                unreachable!("control publication does not emit rows")
            }
        }
    }
    // Row names are positional, so an inactive row keeps its slot and the
    // runtime can still map result row i onto its own request table.
    let entry = telemetry
        .row_outputs
        .entry(output.to_string())
        .or_insert_with(|| vec![String::new(); rows]);
    if entry.len() < rows {
        entry.resize(rows, String::new());
    }
    for (row, name) in row_names.into_iter().enumerate() {
        if !name.is_empty() {
            entry[row] = name;
        }
    }
    Ok(staged_generation_tokens)
}

fn slice_workflow_row(
    value: &Value,
    row: usize,
    valid_length: Option<usize>,
    axis: Option<usize>,
) -> anyhow::Result<Value> {
    let mut shape = value.shape().to_vec();
    let rows = usize::try_from(
        *shape
            .first()
            .context("per-row workflow emit requires rank >= 1")?,
    )
    .context("workflow emit has a negative batch dimension")?;
    anyhow::ensure!(row < rows, "workflow emit row {row} exceeds batch {rows}");
    let row_elements = value.numel() / rows;
    let element_size = value.dtype().byte_size();
    let source = value.to_raw_bytes()?;
    let start = row * row_elements * element_size;
    let row_value = Value::from_raw_bytes(
        source[start..start + row_elements * element_size].to_vec(),
        &{
            shape[0] = 1;
            shape
        },
        value.dtype(),
    )?;
    match valid_length {
        Some(length) => slice_workflow_prefix(&row_value, length, axis),
        None => Ok(row_value),
    }
}

fn merge_inactive_rows(
    current: &Value,
    next: &Value,
    active: &[bool],
    state: &onnx_genai_metadata::WorkflowStateCell,
) -> anyhow::Result<Value> {
    if active.len() == 1 || active.iter().all(|active| *active) {
        return clone_value(next);
    }
    anyhow::ensure!(current.dtype() == next.dtype());
    anyhow::ensure!(current.shape().len() == next.shape().len());
    let batch_axis = state
        .contract
        .batch_layout
        .request_axis()
        .context("mixed active row carry must be request-aligned")?;
    let rows = usize::try_from(
        *current
            .shape()
            .get(batch_axis)
            .context("mixed active row carry batch axis exceeds tensor rank")?,
    )?;
    let expansion = state.contract.batch_layout.request_expansion_factor();
    anyhow::ensure!(
        expansion > 0,
        "mixed active row carry has a zero request expansion factor"
    );
    anyhow::ensure!(
        active.len().saturating_mul(expansion) == rows,
        "loop active mask has {} requests with expansion {expansion} for state batch {rows}",
        active.len(),
    );
    anyhow::ensure!(
        next.shape().get(batch_axis) == current.shape().get(batch_axis),
        "mixed active row carry changed its request-aligned axis"
    );
    for (axis, (before, after)) in current.shape().iter().zip(next.shape()).enumerate() {
        if before != after {
            anyhow::ensure!(
                matches!(
                    &state.recurrence,
                    onnx_genai_metadata::ShapeRecurrence::Growing {
                        axis: growing_axis,
                        ..
                    } if *growing_axis == axis && after > before
                ),
                "mixed active rows require equal dense shapes or declared monotonic growth"
            );
        }
    }

    let current_shape = current
        .shape()
        .iter()
        .map(|dimension| usize::try_from(*dimension))
        .collect::<Result<Vec<_>, _>>()?;
    let next_shape = next
        .shape()
        .iter()
        .map(|dimension| usize::try_from(*dimension))
        .collect::<Result<Vec<_>, _>>()?;
    let dense_strides = |shape: &[usize]| -> anyhow::Result<Vec<usize>> {
        let mut strides = vec![1usize; shape.len()];
        for axis in (0..shape.len().saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1]
                .checked_mul(shape[axis + 1])
                .context("workflow carry stride overflowed")?;
        }
        Ok(strides)
    };
    let current_strides = dense_strides(&current_shape)?;
    let next_strides = dense_strides(&next_shape)?;
    let element_size = current.dtype().byte_size();
    let current_bytes = current.to_raw_bytes()?;
    // A dense tensor has one physical extent for the whole batch. Declared
    // growth therefore allocates the new extent for inactive rows too: retain
    // the producer's new suffix, but restore every coordinate that existed in
    // the inactive row's prior semantic state.
    let mut merged = next.to_raw_bytes()?;
    for current_index in 0..current.numel() {
        let row = (current_index / current_strides[batch_axis]) % current_shape[batch_axis];
        if active[row / expansion] {
            continue;
        }
        let mut remainder = current_index;
        let mut next_index = 0usize;
        for axis in 0..current_shape.len() {
            let coordinate = remainder / current_strides[axis];
            remainder %= current_strides[axis];
            next_index = next_index
                .checked_add(
                    coordinate
                        .checked_mul(next_strides[axis])
                        .context("workflow carry index overflowed")?,
                )
                .context("workflow carry index overflowed")?;
        }
        let current_offset = current_index
            .checked_mul(element_size)
            .context("workflow carry byte offset overflowed")?;
        let next_offset = next_index
            .checked_mul(element_size)
            .context("workflow carry byte offset overflowed")?;
        let current_end = current_offset
            .checked_add(element_size)
            .context("workflow carry byte range overflowed")?;
        let next_end = next_offset
            .checked_add(element_size)
            .context("workflow carry byte range overflowed")?;
        merged[next_offset..next_end].copy_from_slice(&current_bytes[current_offset..current_end]);
    }
    Value::from_raw_bytes(merged, next.shape(), next.dtype()).map_err(Into::into)
}

fn share_workflow_value(values: &mut PipelineTensors, name: &str) -> anyhow::Result<Value> {
    if let Some(alias) = values.get(name).and_then(Value::try_alias_clone) {
        return alias.with_context(|| format!("workflow value '{name}' cannot retain its alias"));
    }
    let owner = values
        .remove(name)
        .with_context(|| format!("workflow value '{name}' is unavailable"))?;
    let shape = owner.shape().to_vec();
    let retained = Value::into_alias_with_shape(owner, &shape)?;
    let shared = retained
        .try_alias_clone()
        .context("new workflow value alias must retain its shared owner")??;
    values.insert(name.to_string(), retained);
    Ok(shared)
}

fn workflow_active_rows_without_inspection(
    values: &PipelineTensors,
    name: &str,
) -> anyhow::Result<Vec<bool>> {
    let value = values
        .get(name)
        .with_context(|| format!("workflow predicate value '{name}' is unavailable"))?;
    anyhow::ensure!(
        value.dtype() == DataType::Bool,
        "workflow predicate '{name}' must have bool dtype"
    );
    anyhow::ensure!(
        value.shape().len() <= 1,
        "workflow predicate '{name}' must be a scalar or rank-one row tensor"
    );
    let rows = value
        .shape()
        .first()
        .copied()
        .map(usize::try_from)
        .transpose()?
        .unwrap_or(1);
    anyhow::ensure!(rows > 0, "workflow predicate '{name}' must not be empty");
    Ok(vec![true; rows])
}

fn workflow_bool_rows(values: &PipelineTensors, name: &str) -> anyhow::Result<Vec<bool>> {
    let value = values
        .get(name)
        .with_context(|| format!("workflow predicate value '{name}' is unavailable"))?;
    anyhow::ensure!(
        value.dtype() == DataType::Bool,
        "workflow predicate '{name}' must have bool dtype"
    );
    let data = value.to_raw_bytes()?;
    anyhow::ensure!(
        !data.is_empty() && value.shape().len() <= 1,
        "workflow predicate '{name}' must be a scalar or rank-one row tensor"
    );
    Ok(data.into_iter().map(|value| value != 0).collect())
}

fn workflow_usize_rows(values: &PipelineTensors, name: &str) -> anyhow::Result<Vec<usize>> {
    let value = values
        .get(name)
        .with_context(|| format!("workflow integer control '{name}' is unavailable"))?;
    anyhow::ensure!(
        value.shape().len() <= 1,
        "workflow integer control '{name}' must be scalar or rank one"
    );
    let bytes = value.to_raw_bytes()?;
    let width = value.dtype().byte_size();
    anyhow::ensure!(
        width > 0 && !bytes.is_empty() && bytes.len() % width == 0,
        "workflow integer control '{name}' must contain at least one value"
    );
    (0..bytes.len() / width)
        .map(|index| {
            let start = index * width;
            let mut one = PipelineTensors::new();
            one.insert(
                name.to_string(),
                Value::from_raw_bytes(bytes[start..start + width].to_vec(), &[], value.dtype())?,
            );
            workflow_scalar_usize(&one, name)
        })
        .collect()
}

/// Read the runtime-minted row selection, if the workflow declares one.
///
/// The selection is a gather of source positions within the current batch. It
/// is minted by the runtime scheduler each step and is deliberately opaque:
/// nothing in it identifies a request, a slot, or an epoch.
fn workflow_row_selection(
    workflow: &onnx_genai_metadata::WorkflowSpec,
    values: &PipelineTensors,
) -> anyhow::Result<Option<Vec<usize>>> {
    let Some(name) = workflow_row_selection_name(workflow) else {
        return Ok(None);
    };
    let Some(value) = values.get(name) else {
        return Ok(None);
    };
    let rows = value
        .to_vec_i64()
        .with_context(|| format!("row selection input '{name}' must be host int64"))?;
    rows.into_iter()
        .map(|row| {
            usize::try_from(row).with_context(|| {
                format!("row selection input '{name}' contains negative source row {row}")
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()
        .map(Some)
}

fn workflow_row_plan(
    workflow: &onnx_genai_metadata::WorkflowSpec,
    values: &PipelineTensors,
    request_count: usize,
) -> anyhow::Result<Option<super::RowPlan>> {
    workflow_row_selection(workflow, values)?
        .map(|selection| super::RowPlan::select(request_count, selection))
        .transpose()
}

fn active_generation_request_count(
    active_rows: &[bool],
    row_plan: Option<&super::RowPlan>,
    request_count: usize,
) -> anyhow::Result<usize> {
    let active_rows = match active_rows {
        [active] => vec![*active; request_count],
        rows if rows.len() == request_count => rows.to_vec(),
        rows => anyhow::bail!(
            "workflow serving active control has {} rows for {request_count} logical requests; \
             provide one broadcast value or one value per request",
            rows.len()
        ),
    };
    Ok(match row_plan {
        Some(plan) => plan
            .selected_rows()
            .into_iter()
            .filter(|row| active_rows[*row])
            .count(),
        None => active_rows.into_iter().filter(|active| *active).count(),
    })
}

fn workflow_row_selection_name(workflow: &onnx_genai_metadata::WorkflowSpec) -> Option<&str> {
    workflow
        .inputs
        .iter()
        .find(|(_, input)| {
            matches!(
                &input.role,
                onnx_genai_metadata::SemanticInputRole::Runtime { role, .. }
                    if *role == RuntimeInputRole::RowSelection
            )
        })
        .map(|(name, _)| name.as_str())
}

/// Component invocations reachable from a node, in order.
///
/// An execution island keeps its pre-fusion node as a fallback, which is the
/// only place the original per-component port bindings survive; fusion rewrites
/// them into one flat session signature.
fn invoke_bindings(node: &WorkflowNode) -> Vec<(&str, &BTreeMap<String, String>)> {
    match node {
        WorkflowNode::Invoke {
            component, inputs, ..
        } => vec![(component.as_str(), inputs)],
        WorkflowNode::Sequence { nodes } => nodes.iter().flat_map(invoke_bindings).collect(),
        _ => Vec::new(),
    }
}

fn workflow_scalar_usize(values: &PipelineTensors, name: &str) -> anyhow::Result<usize> {
    let value = values
        .get(name)
        .with_context(|| format!("workflow scalar value '{name}' is unavailable"))?;
    if value.shape().iter().try_fold(1usize, |size, dimension| {
        usize::try_from(*dimension)
            .ok()
            .and_then(|dimension| size.checked_mul(dimension))
    }) != Some(1)
    {
        anyhow::bail!("workflow scalar '{name}' must contain exactly one value");
    }
    let data = value.to_raw_bytes()?;
    let signed = |value: i128| {
        usize::try_from(value)
            .with_context(|| format!("workflow scalar '{name}' must be non-negative"))
    };
    let unsigned = |value: u128| {
        usize::try_from(value).with_context(|| format!("workflow scalar '{name}' exceeds usize"))
    };
    match value.dtype() {
        DataType::Int8 => signed(i8::from_ne_bytes([data[0]]) as i128),
        DataType::Int16 => signed(i16::from_ne_bytes(data[..2].try_into()?) as i128),
        DataType::Int32 => signed(i32::from_ne_bytes(data[..4].try_into()?) as i128),
        DataType::Int64 => signed(i64::from_ne_bytes(data[..8].try_into()?) as i128),
        DataType::Uint8 => unsigned(u8::from_ne_bytes([data[0]]) as u128),
        DataType::Uint16 => unsigned(u16::from_ne_bytes(data[..2].try_into()?) as u128),
        DataType::Uint32 => unsigned(u32::from_ne_bytes(data[..4].try_into()?) as u128),
        DataType::Uint64 => unsigned(u64::from_ne_bytes(data[..8].try_into()?) as u128),
        dtype => {
            anyhow::bail!("workflow scalar '{name}' must have an integer dtype, got {dtype:?}")
        }
    }
}

fn workflow_scalar_bool(values: &PipelineTensors, name: &str) -> anyhow::Result<bool> {
    let value = values
        .get(name)
        .with_context(|| format!("workflow predicate value '{name}' is unavailable"))?;
    match value.dtype() {
        DataType::Bool => {
            let data = value.to_raw_bytes()?;
            let [scalar] = data.as_slice() else {
                anyhow::bail!("workflow bool predicate '{name}' must contain exactly one value");
            };
            Ok(*scalar != 0)
        }
        _ => {
            let data = value.to_vec_i64()?;
            let [scalar] = data.as_slice() else {
                anyhow::bail!("workflow integer predicate '{name}' must contain exactly one value");
            };
            Ok(*scalar != 0)
        }
    }
}

fn workflow_scalar_key(values: &PipelineTensors, name: &str) -> anyhow::Result<String> {
    let value = values
        .get(name)
        .with_context(|| format!("workflow branch value '{name}' is unavailable"))?;
    if value.dtype() == DataType::Bool {
        return Ok(workflow_scalar_bool(values, name)?.to_string());
    }
    let data = value.to_vec_i64()?;
    let [scalar] = data.as_slice() else {
        anyhow::bail!("workflow branch tensor '{name}' must contain exactly one value");
    };
    Ok(scalar.to_string())
}

#[cfg(test)]
mod workflow_scalar_tests {
    use super::*;

    #[test]
    fn scalar_active_control_broadcasts_across_generation_requests() {
        assert_eq!(
            active_generation_request_count(&[true], None, 2).expect("broadcast active rows"),
            2
        );
        assert_eq!(
            active_generation_request_count(&[false], None, 2).expect("broadcast inactive rows"),
            0
        );
    }

    #[test]
    fn generation_activity_applies_row_selection_after_broadcast() {
        let row_plan = RowPlan::select(3, vec![2, 0]).expect("valid row selection");
        assert_eq!(
            active_generation_request_count(&[true], Some(&row_plan), 3)
                .expect("selected broadcast active rows"),
            2
        );
        assert_eq!(
            active_generation_request_count(&[true, false, false], Some(&row_plan), 3)
                .expect("selected per-request active rows"),
            1
        );
    }

    #[test]
    fn generation_activity_rejects_mismatched_cardinality() {
        let error = active_generation_request_count(&[true, false], None, 3)
            .expect_err("mismatched active cardinality must fail");
        assert!(
            error.to_string().contains("2 rows for 3 logical requests"),
            "{error:#}"
        );
    }

    #[test]
    fn text_assembly_is_admitted_as_an_api_boundary_adapter() {
        assert!(supports_workflow_adapter("onnx-genai.text-assembly", "1"));
    }

    #[test]
    fn batched_loop_predicate_preserves_rows() {
        let mut values = PipelineTensors::new();
        values.insert(
            "done".to_string(),
            Value::from_raw_bytes(vec![0, 1], &[2], DataType::Bool).expect("bool tensor"),
        );

        assert_eq!(
            workflow_bool_rows(&values, "done").expect("batched predicate"),
            [false, true]
        );
    }

    #[test]
    fn batched_branch_key_is_not_silently_reduced() {
        let mut values = PipelineTensors::new();
        values.insert(
            "case".to_string(),
            Value::from_slice_i64(&[0, 1], &[2]).expect("integer tensor"),
        );

        let error = workflow_scalar_key(&values, "case").expect_err("batched branch key fails");
        assert!(error.to_string().contains("exactly one value"));
    }

    #[test]
    fn inactive_rows_keep_their_previous_carry() {
        let current = Value::from_slice_i64(&[1, 2, 3, 4], &[2, 2]).expect("current");
        let next = Value::from_slice_i64(&[10, 20, 30, 40], &[2, 2]).expect("next");
        let state: onnx_genai_metadata::WorkflowStateCell = serde_yaml::from_str(
            "contract: { dtype: int64, shape: [batch, 2], batch_layout: { kind: \
             request_aligned, axis: 0 } }\nscope: invocation\ninitializer: initial\nrecurrence: { \
             kind: invariant }",
        )
        .expect("state");
        let merged = merge_inactive_rows(&current, &next, &[true, false], &state)
            .expect("merge active rows");
        assert_eq!(merged.to_vec_i64().expect("merged values"), [10, 20, 3, 4]);
    }

    #[test]
    fn inactive_requests_keep_all_of_their_expanded_guidance_rows() {
        let current = Value::from_slice_i64(&[1, 2, 3, 4, 5, 6, 7, 8], &[4, 2]).expect("current");
        let next = Value::from_slice_i64(&[10, 20, 30, 40, 50, 60, 70, 80], &[4, 2]).expect("next");
        let state: onnx_genai_metadata::WorkflowStateCell = serde_yaml::from_str(
            "contract: { dtype: int64, shape: [guidance_rows, 2], batch_layout: { \
             kind: request_expanded, axis: 0, factor: 2 } }\nscope: invocation\ninitializer: \
             initial\nrecurrence: { kind: invariant }",
        )
        .expect("state");
        let merged = merge_inactive_rows(&current, &next, &[true, false], &state)
            .expect("merge expanded request rows");
        assert_eq!(
            merged.to_vec_i64().expect("merged values"),
            [10, 20, 30, 40, 5, 6, 7, 8]
        );
    }

    #[test]
    fn inactive_rows_keep_their_prefix_when_dense_state_grows() {
        let current = Value::from_slice_i64(&[1, 2, 3, 4], &[2, 2]).expect("current");
        let next = Value::from_slice_i64(&[10, 20, 30, 40, 50, 60], &[2, 3]).expect("next");
        let state: onnx_genai_metadata::WorkflowStateCell = serde_yaml::from_str(
            "contract: { dtype: int64, shape: [batch, context], batch_layout: { kind: \
             request_aligned, axis: 0 } }\nscope: invocation\ninitializer: initial\nrecurrence: { \
             kind: growing, axis: 1, increment: one, max: limit }",
        )
        .expect("state");
        let merged = merge_inactive_rows(&current, &next, &[true, false], &state)
            .expect("merge growing rows");
        assert_eq!(
            merged.to_vec_i64().expect("merged values"),
            [10, 20, 30, 3, 4, 60]
        );
    }

    #[test]
    fn inactive_rows_follow_the_declared_nonleading_batch_axis() {
        let current = Value::from_slice_i64(&[1, 2, 3, 4], &[2, 2]).expect("current");
        let next = Value::from_slice_i64(&[10, 20, 30, 40], &[2, 2]).expect("next");
        let state: onnx_genai_metadata::WorkflowStateCell = serde_yaml::from_str(
            "contract: { dtype: int64, shape: [features, batch], batch_layout: { kind: \
             request_aligned, axis: 1 } }\nscope: invocation\ninitializer: initial\nrecurrence: { \
             kind: invariant }",
        )
        .expect("state");
        let merged = merge_inactive_rows(&current, &next, &[true, false], &state)
            .expect("merge active rows");
        assert_eq!(merged.to_vec_i64().expect("merged values"), [10, 2, 30, 4]);
    }

    #[test]
    fn shared_loop_output_remains_available_for_multiple_carries() {
        let mut values = PipelineTensors::new();
        values.insert(
            "body.output".to_string(),
            Value::from_slice_i64(&[7, 8], &[2]).expect("body output"),
        );

        let first = share_workflow_value(&mut values, "body.output").expect("first carry alias");
        let second = share_workflow_value(&mut values, "body.output").expect("second carry alias");

        assert_eq!(first.to_vec_i64().expect("first values"), [7, 8]);
        assert_eq!(second.to_vec_i64().expect("second values"), [7, 8]);
        assert_eq!(
            values["body.output"]
                .to_vec_i64()
                .expect("retained output values"),
            [7, 8]
        );
    }

    #[test]
    fn row_emit_slices_each_runtime_prefix_and_suppresses_guarded_rows() {
        let tensor = Value::from_slice_i64(&[10, 11, 12, 20, 21, 22], &[2, 3]).expect("row tensor");
        let mut values = PipelineTensors::new();
        let mut counts = HashMap::new();
        let mut telemetry = WorkflowRunTelemetry::default();
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
        emit_workflow_rows(
            &mut values,
            &tensor,
            "token",
            "tokens",
            &contract,
            &WorkflowEmitMode::Replace,
            Some(&[true, false][..]),
            Some(&[2, 1][..]),
            None,
            &mut counts,
            &mut telemetry,
            &HashMap::new(),
            &std::collections::HashSet::new(),
        )
        .expect("row emit");

        assert_eq!(
            values["tokens.row.0"]
                .to_vec_i64()
                .expect("first row values"),
            [10, 11]
        );
        assert!(!values.contains_key("tokens.row.1"));
        assert_eq!(telemetry.emit_events, 1);
    }

    #[test]
    fn single_row_vector_control_still_uses_ragged_output_namespace() {
        let tensor = Value::from_slice_i64(&[10, 11, 12], &[1, 3]).expect("row tensor");
        let mut values = PipelineTensors::new();
        let mut counts = HashMap::new();
        let mut telemetry = WorkflowRunTelemetry::default();
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
        emit_workflow_rows(
            &mut values,
            &tensor,
            "token",
            "tokens",
            &contract,
            &WorkflowEmitMode::Replace,
            None,
            Some(&[2][..]),
            None,
            &mut counts,
            &mut telemetry,
            &HashMap::new(),
            &std::collections::HashSet::new(),
        )
        .expect("row emit");
        assert_eq!(
            values["tokens.row.0"].to_vec_i64().expect("row values"),
            [10, 11]
        );
        assert!(!values.contains_key("tokens"));
    }

    #[test]
    fn row_replace_without_ragged_length_preserves_declared_extent_validation() {
        let tensor = Value::from_slice_i64(&[10, 11, 12], &[1, 3]).expect("row tensor");
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [batch, 4] }").expect("contract");
        let error = emit_workflow_rows(
            &mut PipelineTensors::new(),
            &tensor,
            "token",
            "tokens",
            &contract,
            &WorkflowEmitMode::Replace,
            Some(&[true][..]),
            None,
            None,
            &mut HashMap::new(),
            &mut WorkflowRunTelemetry::default(),
            &HashMap::new(),
            &std::collections::HashSet::new(),
        )
        .expect_err("fixed output extent must be checked");
        let message = error.to_string();
        assert!(message.contains("axis 1 is 3, expected 4"), "{message}");
    }

    #[test]
    fn row_emit_keeps_every_active_row_in_its_own_positional_slot() {
        let tensor = Value::from_slice_i64(&[10, 20], &[2, 1]).expect("row tensor");
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
        let mut values = PipelineTensors::new();
        let mut telemetry = WorkflowRunTelemetry::default();
        emit_workflow_rows(
            &mut values,
            &tensor,
            "token",
            "tokens",
            &contract,
            &WorkflowEmitMode::Append,
            Some(&[true, true]),
            Some(&[1, 1]),
            None,
            &mut HashMap::new(),
            &mut telemetry,
            &HashMap::new(),
            &std::collections::HashSet::new(),
        )
        .expect("row emit");
        // Two rows that would previously have collided on a duplicated identity
        // now occupy distinct positions, so no identity uniqueness check is
        // needed and none can be violated.
        assert_eq!(values["tokens.row.0"].to_vec_i64().expect("row 0"), [10]);
        assert_eq!(values["tokens.row.1"].to_vec_i64().expect("row 1"), [20]);
        assert_eq!(
            telemetry.row_outputs["tokens"],
            vec!["tokens.row.0".to_string(), "tokens.row.1".to_string()]
        );
    }

    #[test]
    fn true_zero_length_row_emits_an_empty_value() {
        let tensor = Value::from_slice_i64(&[10], &[1, 1]).expect("row tensor");
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
        let mut values = PipelineTensors::new();
        let mut telemetry = WorkflowRunTelemetry::default();
        emit_workflow_rows(
            &mut values,
            &tensor,
            "token",
            "tokens",
            &contract,
            &WorkflowEmitMode::Append,
            Some(&[true]),
            Some(&[0]),
            None,
            &mut HashMap::new(),
            &mut telemetry,
            &HashMap::new(),
            &std::collections::HashSet::new(),
        )
        .expect("zero-length emit");
        assert_eq!(values["tokens.row.0"].shape(), [1, 0]);
        assert_eq!(
            telemetry.row_outputs["tokens"].first().map(String::as_str),
            Some("tokens.row.0")
        );
    }

    #[test]
    fn growing_state_uses_recurrence_instead_of_freezing_its_symbol() {
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
        let mut symbols = HashMap::new();
        let dynamic_symbols = std::collections::HashSet::from(["sequence".to_string()]);
        let current = Value::from_slice_i64(&[1, 2], &[1, 2]).expect("current");
        let next = Value::from_slice_i64(&[1, 2, 3], &[1, 3]).expect("next");
        validate_workflow_value(
            "current",
            &current,
            &contract,
            &mut symbols,
            &dynamic_symbols,
        )
        .expect("current contract");
        validate_workflow_value("next", &next, &contract, &mut symbols, &dynamic_symbols)
            .expect("growing symbol remains dynamic");

        let state: onnx_genai_metadata::WorkflowStateCell = serde_yaml::from_str(
            r#"
contract: { dtype: int64, shape: [batch, sequence] }
scope: invocation
initializer: initial
recurrence: { kind: growing, axis: 1, increment: accepted, max: max_context }
"#,
        )
        .expect("state");
        let mut values = PipelineTensors::new();
        values.insert(
            "accepted".to_string(),
            Value::from_slice_i64(&[1], &[]).expect("increment"),
        );
        values.insert(
            "max_context".to_string(),
            Value::from_slice_i64(&[4], &[]).expect("limit"),
        );
        validate_state_recurrence("tokens", &current, &next, &state, &values)
            .expect("bounded growth validates");

        let invalid = Value::from_slice_i64(&[1, 2, 3, 4], &[1, 4]).expect("invalid next");
        let error = validate_state_recurrence("tokens", &current, &invalid, &state, &values)
            .expect_err("wrong increment fails");
        assert!(error.to_string().contains("expected 3"));
    }

    #[test]
    fn kv_service_accepts_per_row_growth_controls() {
        let state: onnx_genai_metadata::WorkflowStateCell = serde_yaml::from_str(
            r#"
contract: { dtype: int64, shape: [batch, sequence] }
scope: invocation
initializer: initial
recurrence: { kind: growing, axis: 1, increment: accepted, max: max_context }
service_group: decoder_cache
"#,
        )
        .expect("state");
        let current = Value::from_slice_i64(&[1, 2, 3, 4], &[2, 2]).expect("current");
        let next = Value::from_slice_i64(&[1, 2, 9, 3, 4, 0], &[2, 3]).expect("next");
        let mut values = PipelineTensors::new();
        values.insert(
            "accepted".to_string(),
            Value::from_slice_i64(&[1, 0], &[2]).expect("per-row growth"),
        );
        values.insert(
            "max_context".to_string(),
            Value::from_slice_i64(&[4], &[]).expect("limit"),
        );
        validate_state_recurrence("cache", &current, &next, &state, &values)
            .expect("KV service owns per-row logical lengths");
    }

    #[test]
    fn literals_and_append_support_declared_runtime_dtypes() {
        let int_contract: TensorContract =
            serde_yaml::from_str("{ dtype: int16, shape: [2] }").expect("contract");
        let integer = workflow_literal_value(
            &LiteralValue::Scalar(ScalarValue::Integer(7)),
            &int_contract,
        )
        .expect("int16 literal");
        assert_eq!(integer.dtype(), DataType::Int16);

        let half_contract: TensorContract =
            serde_yaml::from_str("{ dtype: float16, shape: [2] }").expect("contract");
        let left = workflow_literal_value(
            &LiteralValue::Scalar(ScalarValue::Float(1.0)),
            &half_contract,
        )
        .expect("half literal");
        let right = workflow_literal_value(
            &LiteralValue::Scalar(ScalarValue::Float(2.0)),
            &half_contract,
        )
        .expect("half literal");
        let appended = append_workflow_value(&left, &right, 0).expect("half append");
        assert_eq!(appended.dtype(), DataType::Float16);
        assert_eq!(appended.shape(), &[4]);
    }

    #[test]
    fn empty_element_literals_preserve_declared_dtype_and_zero_extent() {
        for (name, dtype) in [
            ("float16", DataType::Float16),
            ("int64", DataType::Int64),
            ("bool", DataType::Bool),
        ] {
            let contract: TensorContract =
                serde_yaml::from_str(&format!("{{ dtype: {name}, shape: [1, 1, 0, 2] }}")).unwrap();
            let literal = LiteralValue::Elements(Vec::new());
            let value = workflow_literal_value(&literal, &contract).unwrap();
            assert_eq!(value.dtype(), dtype);
            assert_eq!(value.shape(), &[1, 1, 0, 2]);
            let nonempty: TensorContract =
                serde_yaml::from_str(&format!("{{ dtype: {name}, shape: [1] }}")).unwrap();
            let Err(error) = workflow_literal_value(&literal, &nonempty) else {
                panic!("empty elements must refuse a nonempty contract");
            };
            assert!(error.to_string().contains("contract holds 1"));
        }
    }

    #[test]
    fn element_literals_carry_per_position_constants() {
        // Interleaved full-duplex models publish a per-stream delay pattern; it
        // is a tensor constant, not a broadcast scalar.
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [5] }").expect("contract");
        let delays = LiteralValue::Elements(vec![
            ScalarValue::Integer(0),
            ScalarValue::Integer(0),
            ScalarValue::Integer(1),
            ScalarValue::Integer(1),
            ScalarValue::Integer(1),
        ]);
        let value = workflow_literal_value(&delays, &contract).expect("delay literal");
        assert_eq!(value.dtype(), DataType::Int64);
        assert_eq!(value.shape(), &[5]);
        assert_eq!(value.to_vec_i64().expect("elements"), vec![0, 0, 1, 1, 1]);

        let short = LiteralValue::Elements(vec![ScalarValue::Integer(0)]);
        let Err(error) = workflow_literal_value(&short, &contract) else {
            panic!("element count must be checked against the contract");
        };
        assert!(error.to_string().contains("elements"), "{error}");
    }

    #[test]
    fn append_interleaves_along_a_non_final_axis() {
        // Video frames grow along axis 2 of [batch, channels, frames, height],
        // so appending must interleave per (batch, channel) slice instead of
        // concatenating at the end of the buffer like a token sequence does.
        let previous =
            Value::from_slice_i64(&[1, 2, 3, 4], &[1, 2, 1, 2]).expect("published frames");
        let next = Value::from_slice_i64(&[5, 6, 7, 8], &[1, 2, 1, 2]).expect("next chunk");

        let appended = append_workflow_value(&previous, &next, 2).expect("temporal append");

        assert_eq!(appended.shape(), &[1, 2, 2, 2]);
        assert_eq!(
            appended.to_vec_i64().expect("appended frames"),
            // channel 0 keeps [1, 2] then [5, 6]; channel 1 keeps [3, 4] then [7, 8]
            [1, 2, 5, 6, 3, 4, 7, 8]
        );

        let last_axis = append_workflow_value(&previous, &next, 3).expect("trailing append");
        assert_eq!(last_axis.shape(), &[1, 2, 1, 4]);
        assert_eq!(
            last_axis.to_vec_i64().expect("appended row"),
            [1, 2, 5, 6, 3, 4, 7, 8]
        );

        assert!(
            append_workflow_value(&previous, &next, 4).is_err(),
            "axis must be within rank"
        );
    }
}

#[cfg(test)]
mod workflow_sampling_binding_tests {
    use super::*;
    use crate::{GenerateOptions, GeneratePrompt, GenerateRequest};
    use onnx_genai_metadata::BatchLayout;

    fn request(configure: impl FnOnce(&mut GenerateOptions)) -> GenerateRequest {
        let mut request = GenerateRequest::new("hello");
        configure(&mut request.options);
        request
    }

    #[test]
    fn greedy_requests_bind_argmax_forcing_sampler_parameters() {
        // The runtime's own defaults leave truncation disabled, so a greedy
        // request must not be forwarded verbatim to a graph sampler.
        let options = GenerateOptions::default();
        assert!(options.greedy, "runtime default is greedy");
        assert_eq!(options.top_k, 0, "top_k default disables truncation");
        assert_eq!(options.temperature, 1.0, "temperature default is neutral");

        let sampling = effective_sampling(&request(|options| {
            options.greedy = true;
            options.temperature = 0.7;
            options.top_k = 64;
            options.top_p = 0.9;
            options.min_p = 0.05;
        }));

        assert_eq!(sampling.temperature, 0.0);
        assert_eq!(sampling.top_k, 1);
        assert_eq!(sampling.top_p, 1.0);
        assert_eq!(sampling.min_p, 0.0);
    }

    #[test]
    fn sampling_requests_bind_caller_parameters_unchanged() {
        let sampling = effective_sampling(&request(|options| {
            options.greedy = false;
            options.temperature = 0.7;
            options.top_k = 64;
            options.top_p = 0.9;
            options.min_p = 0.05;
        }));

        assert_eq!(sampling.temperature, 0.7);
        assert_eq!(sampling.top_k, 64);
        assert_eq!(sampling.top_p, 0.9);
        assert_eq!(sampling.min_p, 0.05);
    }

    #[test]
    fn multi_row_prompt_tokens_bind_as_rank_two() {
        let mut request = request(|_| {});
        request.prompt = GeneratePrompt::TokenRows(vec![vec![1, 2, 3], vec![4, 5, 6]]);
        let contract = TensorContract {
            dtype: "int64".to_string(),
            shape: vec![TensorDimension::Any; 2],
            optional: false,
            batch_layout: BatchLayout::default(),
            padding: Vec::new(),
        };

        let value = workflow_request_value(&RuntimeInputRole::PromptTokens, &request, &contract)
            .expect("prompt binding")
            .expect("prompt value");
        assert_eq!(value.shape(), &[2, 3]);
        assert_eq!(
            value.to_vec_i64().expect("prompt rows"),
            vec![1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn multi_row_prompt_tokens_require_equal_lengths() {
        let mut request = request(|_| {});
        request.prompt = GeneratePrompt::TokenRows(vec![vec![1, 2], vec![3]]);
        let contract = TensorContract {
            dtype: "int64".to_string(),
            shape: vec![TensorDimension::Any; 2],
            optional: false,
            batch_layout: BatchLayout::default(),
            padding: Vec::new(),
        };

        let error =
            match workflow_request_value(&RuntimeInputRole::PromptTokens, &request, &contract) {
                Ok(_) => panic!("ragged rows must fail"),
                Err(error) => error,
            };
        let message = error.to_string();
        assert!(message.contains("equal lengths"), "{message}");
        assert!(message.contains("padding.valid_lengths"), "{message}");
    }

    #[test]
    fn eos_roles_materialize_one_effective_set_for_policy_graphs() {
        let mut request = request(|options| {
            options.eos_token_ids = vec![2, 3];
        });
        request.prompt = GeneratePrompt::TokenRows(vec![vec![1], vec![4]]);
        let rank_two = TensorContract {
            dtype: "int64".to_string(),
            shape: vec![TensorDimension::Any; 2],
            optional: false,
            batch_layout: BatchLayout::default(),
            padding: Vec::new(),
        };
        let ids = workflow_request_value(&RuntimeInputRole::EosTokenIds, &request, &rank_two)
            .expect("EOS binding")
            .expect("EOS ids");
        assert_eq!(ids.shape(), &[2, 2]);
        assert_eq!(ids.to_vec_i64().expect("EOS rows"), [2, 3, 2, 3]);

        let lengths_contract = TensorContract {
            shape: vec![TensorDimension::Any],
            ..rank_two.clone()
        };
        let lengths = workflow_request_value(
            &RuntimeInputRole::EosTokenLengths,
            &request,
            &lengths_contract,
        )
        .expect("EOS-length binding")
        .expect("EOS lengths");
        assert_eq!(lengths.to_vec_i64().expect("EOS lengths"), [2, 2]);

        request.options.stop_on_eos = false;
        let lengths = workflow_request_value(
            &RuntimeInputRole::EosTokenLengths,
            &request,
            &lengths_contract,
        )
        .expect("disabled EOS binding")
        .expect("disabled EOS lengths");
        assert_eq!(lengths.to_vec_i64().expect("EOS lengths"), [0, 0]);

        let rank_one = TensorContract {
            shape: vec![TensorDimension::Any],
            ..rank_two
        };
        let ids = workflow_request_value(&RuntimeInputRole::EosTokenIds, &request, &rank_one)
            .expect("shared EOS binding")
            .expect("shared EOS ids");
        assert_eq!(ids.shape(), &[2]);
        assert_eq!(ids.to_vec_i64().expect("EOS ids"), [2, 3]);
    }

    #[test]
    fn greedy_sampling_roles_resolve_to_argmax_forcing_values() {
        let request = request(|options| {
            options.greedy = true;
            options.top_k = 0;
        });
        let contract = TensorContract {
            dtype: "int64".to_string(),
            shape: vec![TensorDimension::Fixed(1)],
            optional: false,
            batch_layout: BatchLayout::default(),
            padding: Vec::new(),
        };

        let top_k = workflow_request_value(&RuntimeInputRole::SamplingTopK, &request, &contract)
            .expect("top_k binding")
            .expect("top_k value");
        assert_eq!(top_k.to_vec_i64().expect("i64 rows"), vec![1]);

        let temperature =
            workflow_request_value(&RuntimeInputRole::SamplingTemperature, &request, &contract)
                .expect("temperature binding")
                .expect("temperature value");
        assert_eq!(temperature.to_vec_f32().expect("f32 rows"), vec![0.0]);
    }
}

/// The node-host seam: a runtime executor runs, or the declared step fails.
#[cfg(test)]
mod node_host_tests {
    use super::*;

    fn batching_workflow(implementation: &str) -> WorkflowSpec {
        serde_yaml::from_str(&format!(
            r#"
manifest: {{}}
inputs: {{}}
outputs: {{}}
components:
  encoder:
    implementation: {implementation}
    contract: {{ id: onnx-genai.token-policy, version: "1" }}
    batch_capacity:
      budgets:
        - {{ dimensions: [items], max_total: 1 }}
    ports:
      inputs:
        payload:
          dtype: int64
          shape: [items]
          batch_layout:
            kind: token_packed
            axis: 0
            levels:
              - {{ offsets: offsets, owner: owner }}
        offsets:
          dtype: int64
          shape: [offset_rows]
          batch_layout: {{ kind: shared }}
        owner:
          dtype: int64
          shape: [owner_rows]
          batch_layout: {{ kind: shared }}
      outputs: {{}}
state: {{}}
steps: []
"#
        ))
        .expect("test workflow")
    }

    fn request_aligned_workflow() -> WorkflowSpec {
        serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  rows:
    contract:
      dtype: int64
      shape: [batch, hidden]
      batch_layout: { kind: request_aligned, axis: 0 }
    role: { kind: opaque }
    source: { kind: application, name: rows }
outputs: {}
components:
  encoder:
    implementation: { kind: onnx, artifact: encoder.onnx }
    contract: { id: onnx-genai.token-policy, version: "1" }
    ports:
      inputs:
        rows:
          dtype: int64
          shape: [batch, hidden]
          batch_layout: { kind: request_aligned, axis: 0 }
      outputs: {}
state: {}
steps: []
"#,
        )
        .expect("request-aligned workflow")
    }

    fn shared_branch_workflow() -> WorkflowSpec {
        serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  rows:
    contract:
      dtype: int64
      shape: [batch, hidden]
      batch_layout: { kind: request_aligned, axis: 0 }
    role: { kind: opaque }
    source: { kind: application, name: rows }
  seed:
    contract:
      dtype: int64
      shape: [seed_items]
      batch_layout: { kind: shared }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  choose:
    contract:
      dtype: int64
      shape: [one]
      batch_layout: { kind: shared }
    role: { kind: opaque }
    source: { kind: application, name: choose }
outputs: {}
components:
  encoder:
    implementation: { kind: onnx, artifact: encoder.onnx }
    contract: { id: onnx-genai.token-policy, version: "1" }
    batch_capacity: {}
    ports:
      inputs:
        seed:
          dtype: int64
          shape: [seed_items]
          batch_layout: { kind: shared }
      outputs:
        packed:
          dtype: int64
          shape: [items]
          batch_layout:
            kind: token_packed
            axis: 0
            levels:
              - { offsets: packed_offsets, owner: packed_owner }
        packed_offsets:
          dtype: int64
          shape: [offset_rows]
          batch_layout: { kind: shared }
        packed_owner:
          dtype: int64
          shape: [owner_rows]
          batch_layout: { kind: shared }
state: {}
steps:
  - kind: branch
    predicate: choose
    cases:
      "1":
        kind: invoke
        component: encoder
        inputs: { seed: seed }
        outputs:
          packed: branch.packed
          packed_offsets: branch.packed_offsets
          packed_owner: branch.packed_owner
"#,
        )
        .expect("shared branch workflow")
    }

    fn lifecycle_workflow() -> WorkflowSpec {
        serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  active:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: active }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: limit }
outputs: {}
components:
  setup:
    implementation: { kind: binding }
    contract: { id: test.loop.lifecycle, version: "1" }
    ports:
      inputs:
        value: { dtype: int64, shape: [1] }
      outputs:
        value: { dtype: int64, shape: [1] }
  body:
    implementation: { kind: binding }
    contract: { id: test.loop.lifecycle, version: "1" }
    ports:
      inputs:
        value: { dtype: int64, shape: [1] }
      outputs:
        value: { dtype: int64, shape: [1] }
state: {}
steps:
  - kind: loop
    setup:
      - kind: invoke
        component: setup
        inputs: { value: seed }
        outputs: { value: setup.value }
    steps:
      - kind: invoke
        component: body
        inputs: { value: setup.value }
        outputs: { value: body.value }
    continue_when: active
    max_iterations: limit
"#,
        )
        .expect("loop lifecycle workflow")
    }

    fn lifecycle_request(active: i64, limit: i64) -> PipelineGenerateRequest {
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input(
                "seed",
                Value::from_slice_i64(&[7], &[1]).expect("seed value"),
            )
            .with_input(
                "active",
                Value::from_raw_bytes(vec![u8::from(active != 0)], &[], DataType::Bool)
                    .expect("active value"),
            )
            .with_input(
                "limit",
                Value::from_slice_i64(&[limit], &[]).expect("limit value"),
            )
    }

    fn over_budget_values() -> PipelineTensors {
        PipelineTensors::from([
            (
                "payload_value".to_string(),
                Value::from_slice_i64(&[10, 11], &[2]).expect("payload"),
            ),
            (
                "offsets_value".to_string(),
                Value::from_slice_i64(&[0, 2], &[2]).expect("offsets"),
            ),
            (
                "owner_value".to_string(),
                Value::from_slice_i64(&[0, 0], &[2]).expect("owners"),
            ),
        ])
    }

    fn packed_invoke() -> WorkflowNode {
        WorkflowNode::Invoke {
            component: "encoder".to_string(),
            inputs: BTreeMap::from([
                ("payload".to_string(), "payload_value".to_string()),
                ("offsets".to_string(), "offsets_value".to_string()),
                ("owner".to_string(), "owner_value".to_string()),
            ]),
            outputs: BTreeMap::new(),
            effects: BTreeMap::new(),
        }
    }

    fn test_runtime(workflow: WorkflowSpec) -> WorkflowRuntime {
        test_runtime_with_backend(workflow, crate::EngineDecodeBackend::Ort)
    }

    fn test_runtime_with_backend(
        workflow: WorkflowSpec,
        backend: crate::EngineDecodeBackend,
    ) -> WorkflowRuntime {
        let directory = onnx_genai_model_io::PipelineModelDirectory {
            root: std::path::PathBuf::from("."),
            metadata_path: None,
            spec: onnx_genai_metadata::PipelineSpec {
                additional_workflows: Default::default(),
                workflow: workflow.clone(),
            },
            adapters: None,
            metadata: None,
            preprocessing: None,
            model_paths: BTreeMap::new(),
            tokenizer_assets: onnx_genai_model_io::PipelineTokenizerAssets {
                shared: None,
                per_component: BTreeMap::new(),
            },
        };
        WorkflowRuntime::hosted(
            std::path::PathBuf::from("."),
            workflow,
            backend,
            crate::MemoryStrategyPlan::unknown(0, None, "batch admission test"),
            onnx_genai_ort::PipelineModels::hosted(
                directory,
                onnx_genai_ort::SessionOptions::default(),
                None,
            ),
            None,
            crate::ProcessorAllocationScope::standalone(16 * 1024 * 1024),
        )
        .expect("test runtime")
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn hosted_encoder_source_survives_decoder_rewind_and_refuses_source_switches()
    -> anyhow::Result<()> {
        exercise_hosted_encoder_source(false)
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn hosted_encoder_source_from_native_graph_is_checked_before_decoder() -> anyhow::Result<()> {
        exercise_hosted_encoder_source(true)
    }

    #[cfg(feature = "native-backend")]
    fn exercise_hosted_encoder_source(internal: bool) -> anyhow::Result<()> {
        let spec = r#"
manifest: {}
inputs:
  features:
    contract: { dtype: int64, shape: [3] }
    role: { kind: opaque }
    source: { kind: application, name: features }
  prompt:
    contract: { dtype: int64, shape: [sequence] }
    role: { kind: runtime, version: "1.0", role: prompt_tokens }
    source: { kind: request }
  bound:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 16
  active:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
  done:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: false
outputs:
  tokens:
    contract: { dtype: int64, shape: [generated] }
    role: tokens
    stage: pre_adapter
components:
  decoder:
    implementation: { kind: binding }
    contract: { id: test.source.decoder, version: "1" }
    ports:
      inputs: { memory: { dtype: int64, shape: [3] } }
      outputs:
        memory: { dtype: int64, shape: [3] }
        token: { dtype: int64, shape: [1] }
state:
  memory:
    contract: { dtype: int64, shape: [3] }
    scope: session
    initializer: features
    recurrence: { kind: invariant }
    management: runtime
    release_boundary: session
    service_group: source
  history:
    contract: { dtype: int64, shape: [sequence] }
    scope: session
    initializer: prompt
    recurrence: { kind: bounded, axis: 0, max: bound }
    management: runtime
    release_boundary: session
    session:
      policy: exclusive
      continuation: { kind: prompt_prefix, prompt_input: prompt, tokens_output: tokens }
serving:
  active: active
  done: done
  state_service:
    groups:
      source:
        kind: cross_attention
        layout: source_frames
        sequence_axis: 0
        update: { kind: replace }
        ports:
          decoder: { memory: { input: memory, output: memory } }
steps:
  - kind: invoke
    component: decoder
    inputs: { memory: features }
    outputs: { memory: recorded, token: decoded }
  - kind: emit
    value: decoded
    output: tokens
    mode: append
"#;
        let spec = if internal {
            spec.replace(
                "components:\n  decoder:\n    implementation: { kind: binding }\n    contract: { id: test.source.decoder, version: \"1\" }",
                "components:\n  encoder:\n    implementation: { kind: onnx, artifact: encoder.onnx.textproto }\n    ports:\n      inputs: { features: { dtype: int64, shape: [3] } }\n      outputs: { encoded: { dtype: int64, shape: [3] } }\n  decoder:\n    implementation: { kind: onnx, artifact: decoder.onnx.textproto }",
            )
            .replace("initializer: features", "initializer: encoded")
            .replace("steps:\n", "steps:\n  - kind: invoke\n    component: encoder\n    inputs: { features: features }\n    outputs: { encoded: encoded }\n")
            .replace("inputs: { memory: features }", "inputs: { memory: encoded }")
            .replace("        memory: { dtype:", "        present: { dtype:")
            .replace("input: memory, output: memory", "input: memory, output: present")
            .replace("outputs: { memory: recorded", "outputs: { present: recorded")
        } else {
            spec.to_owned()
        };
        let workflow: WorkflowSpec = serde_yaml::from_str(&spec)?;
        let mut runtime = test_runtime_with_backend(workflow, crate::EngineDecodeBackend::Native);
        let models = tempfile::tempdir()?;
        if internal {
            use super::super::native_component::{NativeComponentSet, NativeComponentSources};
            let encoder = models.path().join("encoder.onnx.textproto");
            let decoder = models.path().join("decoder.onnx.textproto");
            std::fs::write(
                &encoder,
                r#"
ir_version: 9
opset_import { version: 18 }
graph {
  name: "encoder"
  input { name: "features" type { tensor_type { elem_type: 7 shape { dim { dim_value: 3 } } } } }
  output { name: "encoded" type { tensor_type { elem_type: 7 shape { dim { dim_value: 3 } } } } }
  initializer { name: "offset" data_type: 7 int64_data: 1 }
  node { op_type: "Abs" input: "features" output: "magnitude" }
  node { op_type: "Add" input: "magnitude" input: "offset" output: "encoded" }
}
"#,
            )?;
            std::fs::write(
                &decoder,
                r#"
ir_version: 9
opset_import { version: 18 }
graph {
  name: "decoder"
  input { name: "memory" type { tensor_type { elem_type: 7 shape { dim { dim_value: 3 } } } } }
  output { name: "present" type { tensor_type { elem_type: 7 shape { dim { dim_value: 3 } } } } }
  output { name: "token" type { tensor_type { elem_type: 7 shape { dim { dim_value: 1 } } } } }
  initializer { name: "index" data_type: 7 dims: 1 int64_data: 0 }
  node { op_type: "Identity" input: "memory" output: "present" }
  node { op_type: "Gather" input: "memory" input: "index" output: "token" }
}
"#,
            )?;
            let mut components = NativeComponentSet::load(
                NativeComponentSources::Files {
                    models: &BTreeMap::from([
                        ("encoder".into(), encoder),
                        ("decoder".into(), decoder),
                    ]),
                    weights: &Default::default(),
                },
                &crate::NativeDecodeDevice::Cpu,
                Default::default(),
                None,
                &Default::default(),
            )?;
            components
                .bind_semantic_payload_scope(runtime.worker.session_allocation_scope.clone())?;
            runtime.backend.native_components = Some(std::cell::RefCell::new(components));
        }
        #[derive(Default)]
        struct SourceHost {
            invocations: usize,
            node_boundaries: usize,
        }
        impl WorkflowNodeHost for SourceHost {
            fn observe_boundary(&mut self, boundary: GenerationBoundary) -> anyhow::Result<()> {
                if matches!(boundary, GenerationBoundary::BeforeWorkflowNode) {
                    self.node_boundaries += 1;
                }
                Ok(())
            }

            fn hosted_contracts(&self) -> &'static [&'static str] {
                &["test.source.decoder"]
            }
            fn execute_contract_node(
                &mut self,
                call: WorkflowNodeRequest<'_>,
            ) -> anyhow::Result<bool> {
                self.invocations += 1;
                let source = clone_value(&call.values[&call.inputs["memory"]])?;
                let token = source.to_vec_i64()?[0];
                call.values.insert(call.outputs["memory"].clone(), source);
                call.values.insert(
                    call.outputs["token"].clone(),
                    Value::from_slice_i64(&[token], &[1])?,
                );
                Ok(true)
            }
        }
        fn run(
            runtime: &WorkflowRuntime,
            id: &str,
            data: &[i64; 3],
            host: &mut SourceHost,
        ) -> anyhow::Result<Vec<i64>> {
            let mut generation = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2]));
            generation.options.max_new_tokens = 1;
            let request = PipelineGenerateRequest::new(generation)
                .with_session_id(id)
                .with_input("features", Value::from_slice_i64(data, &[3])?);
            let mut execution =
                WorkflowExecutionPlan::new_hosted(runtime, request, host.hosted_contracts())?;
            let (outputs, _) = execution.execute_retained_with_host(&mut Some(host))?;
            Ok(outputs["tokens"].to_vec_i64()?)
        }
        let mut host = SourceHost::default();
        let tokens = run(&runtime, "a", &[3, 5, 7], &mut host)?;
        assert_eq!(tokens, [if internal { 4 } else { 3 }]);
        let checkpoint = runtime.checkpoint_session("a")?;
        let calls = host.invocations;
        let boundaries = host.node_boundaries;
        let error = run(&runtime, "a", &[4, 5, 7], &mut host).unwrap_err();
        assert!(format!("{error:#}").contains("source changed"));
        assert_eq!(host.invocations, calls);
        assert_eq!(host.node_boundaries - boundaries, usize::from(internal));
        assert_eq!(runtime.session_conversation_len("a"), Some(3));
        runtime.rewind_encoder_session_decoder("a", 1)?;
        assert_eq!(runtime.session_conversation_len("a"), Some(1));
        assert_eq!(
            runtime
                .worker
                .session_state
                .borrow()
                .get_cell("a", "memory")
                .unwrap()
                .to_vec_i64()?,
            if internal { [4, 6, 8] } else { [3, 5, 7] }
        );
        // The real graph may map different request bytes to the same frozen
        // encoder output. After rewind, only the output identifies the source.
        let equivalent_input = if internal { [-3, -5, -7] } else { [3, 5, 7] };
        assert_eq!(run(&runtime, "a", &equivalent_input, &mut host)?, tokens);
        assert_eq!(runtime.session_conversation_len("a"), Some(4));
        runtime.restore_session_checkpoint("a", &checkpoint)?;
        assert_eq!(runtime.session_conversation_len("a"), Some(3));
        if internal {
            let calls = host.invocations;
            assert!(
                format!(
                    "{:#}",
                    run(&runtime, "a", &[-4, -5, -7], &mut host).unwrap_err()
                )
                .contains("source changed")
            );
            assert_eq!(host.invocations, calls);
            assert_eq!(runtime.session_conversation_len("a"), Some(3));
        }
        runtime.reset_session_state("a")?;
        run(&runtime, "a", &[4, 5, 7], &mut host)?;
        assert!(
            runtime
                .restore_session_checkpoint("a", &checkpoint)
                .unwrap_err()
                .to_string()
                .contains("source identity")
        );
        assert_eq!(
            runtime
                .worker
                .session_state
                .borrow()
                .get_cell("a", "memory")
                .unwrap()
                .to_vec_i64()?,
            if internal { [5, 6, 8] } else { [4, 5, 7] }
        );
        runtime.reset_session_state("a")?;
        run(&runtime, "a", &[3, 5, 7], &mut host)?;
        assert!(
            runtime
                .restore_session_checkpoint("a", &checkpoint)
                .unwrap_err()
                .to_string()
                .contains("reset epoch")
        );
        Ok(())
    }

    fn run_test_node(
        runtime: &WorkflowRuntime,
        workflow: &WorkflowSpec,
        node: &WorkflowNode,
        values: &mut PipelineTensors,
        host: &mut Option<&mut dyn WorkflowNodeHost>,
    ) -> anyhow::Result<()> {
        let request_count =
            super::super::batching::validate_workflow_batch_inputs(workflow, values)?;
        runtime.run_workflow_node(
            node,
            workflow,
            values,
            &mut HashMap::new(),
            &std::collections::HashSet::new(),
            request_count,
            &mut HashMap::new(),
            &mut HashMap::new(),
            &HashMap::new(),
            &mut None,
            &mut WorkflowRunTelemetry::default(),
            host,
        )
    }

    /// A host that records what it was asked to run and defines its outputs by
    /// copying the first input, so a test can tell "the executor ran" from
    /// "the interpreter fell through to a port copy".
    struct RecordingHost {
        contract: String,
        seen: Vec<String>,
    }

    struct WrongCardinalityHost {
        seen: usize,
    }

    struct StateAdvanceHost;

    #[derive(Default)]
    struct LifecycleHost {
        prefix_runs: usize,
        setup_runs: usize,
        body_runs: usize,
        supports_publication: bool,
        fail_before_commit: bool,
        provisional: Vec<(String, String, OutputFinality)>,
        terminal: Vec<&'static str>,
        abort_streams: Vec<OutputStreamBaseline>,
        cancel_after_body: Option<(usize, GenerationControl)>,
    }

    impl WorkflowNodeHost for LifecycleHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.loop.lifecycle"]
        }

        fn before_turn_commit(&mut self, _turn: &TurnTransaction) -> anyhow::Result<()> {
            anyhow::ensure!(
                !self.fail_before_commit,
                "injected lifecycle pre-commit failure"
            );
            Ok(())
        }

        fn supports_provisional_output_publications(&self) -> bool {
            self.supports_publication
        }

        fn publish_provisional_output_publications(
            &mut self,
            publications: &[WorkflowOutputPublication],
        ) -> anyhow::Result<()> {
            for publication in publications {
                let WorkflowOutputPublication::Revision(envelope) = publication else {
                    anyhow::bail!(
                        "lifecycle provisional transport received a non-revision publication"
                    );
                };
                self.provisional.push((
                    envelope.output.clone(),
                    envelope.stream.0.clone(),
                    envelope.finality,
                ));
            }
            Ok(())
        }

        fn publish_transaction_outcome(
            &mut self,
            publication: &WorkflowOutputPublication,
        ) -> anyhow::Result<()> {
            match publication {
                WorkflowOutputPublication::TransactionCommitted { .. } => {
                    self.terminal.push("commit")
                }
                WorkflowOutputPublication::AbortToBaseline { streams, .. } => {
                    self.terminal.push("abort");
                    self.abort_streams = streams.clone();
                }
                _ => anyhow::bail!("lifecycle transport received a non-terminal outcome"),
            }
            Ok(())
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != "test.loop.lifecycle" {
                return Ok(false);
            }
            match request.component {
                "prefix" => self.prefix_runs += 1,
                "setup" => self.setup_runs += 1,
                "body" => self.body_runs += 1,
                component => anyhow::bail!("unexpected lifecycle component '{component}'"),
            }
            if request.component == "body"
                && let Some((after, control)) = &self.cancel_after_body
                && self.body_runs == *after
            {
                assert!(control.cancel());
            }
            let input = request
                .inputs
                .get("value")
                .context("lifecycle input is bound")?;
            let output = request
                .outputs
                .get("value")
                .context("lifecycle output is bound")?;
            let value = request
                .values
                .get(input)
                .context("lifecycle input is available")?
                .to_vec_i64()?;
            request
                .values
                .insert(output.clone(), Value::from_slice_i64(&value, &[1])?);
            Ok(true)
        }
    }

    impl WorkflowNodeHost for StateAdvanceHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.state.advance"]
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != "test.state.advance" {
                return Ok(false);
            }
            let input = request
                .inputs
                .get("state")
                .context("state advance input is bound")?;
            let current = request
                .values
                .get(input)
                .context("state advance input is available")?
                .to_vec_i64()?[0];
            let increment = match request.component {
                "prefill" => 1,
                "decode" => 10,
                component => anyhow::bail!("unexpected state advance component '{component}'"),
            };
            let output = request
                .outputs
                .get("state")
                .context("state advance output is bound")?;
            request.values.insert(
                output.clone(),
                Value::from_slice_i64(&[current + increment], &[1])?,
            );
            Ok(true)
        }
    }

    struct BranchStateAdvanceHost;

    impl WorkflowNodeHost for BranchStateAdvanceHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.state.branch_advance"]
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != "test.state.branch_advance" {
                return Ok(false);
            }
            let state = request
                .inputs
                .get("state")
                .and_then(|input| request.values.get(input))
                .context("branch writer state is available")?
                .to_vec_i64()?[0];
            let increment = request
                .inputs
                .get("increment")
                .and_then(|input| request.values.get(input))
                .context("branch writer increment is available")?
                .to_vec_i64()?[0];
            let output = request
                .outputs
                .get("state")
                .context("branch writer state output is bound")?;
            request.values.insert(
                output.clone(),
                Value::from_slice_i64(&[state + increment], &[1])?,
            );
            Ok(true)
        }
    }

    impl WorkflowNodeHost for WrongCardinalityHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            super::super::generation::DECODE_CORE_CONTRACTS
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != "onnx-genai.token-policy" {
                return Ok(false);
            }
            self.seen += 1;
            for (port, value_ref) in request.outputs {
                let value = match port.as_str() {
                    "packed" => Value::from_slice_i64(&[10], &[1])?,
                    "packed_offsets" => Value::from_slice_i64(&[0, 1], &[2])?,
                    "packed_owner" => Value::from_slice_i64(&[0], &[1])?,
                    _ => continue,
                };
                request.values.insert(value_ref.clone(), value);
            }
            Ok(true)
        }
    }

    impl WorkflowNodeHost for RecordingHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            super::super::generation::DECODE_CORE_CONTRACTS
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != self.contract {
                return Ok(false);
            }
            self.seen.push(request.component.to_string());
            let source = request
                .inputs
                .values()
                .next()
                .context("the test host expects one input")?;
            let tensor = clone_value(
                request
                    .values
                    .get(source)
                    .context("the test host's input must be bound")?,
            )?;
            for output in request.outputs.values() {
                request.values.insert(output.clone(), clone_value(&tensor)?);
            }
            Ok(true)
        }
    }

    /// The registry is the single answer to "can this runtime run this step?".
    ///
    /// A contract absent from it is a package this build cannot execute, and
    /// the operator's fix is a version, not a retry. A contract present in it
    /// but unhandled at runtime is a missing resource for *this request*. The
    /// two errors say different things because they have different fixes.
    #[test]
    fn the_registry_names_exactly_the_contracts_this_runtime_implements() {
        let registry = runtime_contract_registry();
        assert!(
            registry
                .contains(onnx_genai_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT)
        );
        assert!(registry.contains(onnx_genai_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT));
        assert!(
            !registry.contains("vendor.not-a-contract-we-implement"),
            "an unregistered contract must not be claimed; a package naming it is one this \
             build cannot run, and saying otherwise sends an operator looking for a bug that \
             is really a version mismatch"
        );
    }

    /// A binding whose contract no host implements is an error.
    ///
    /// The alternative — falling through to the same-name port copy — would
    /// define the outputs with the wrong tensors and let a declared step
    /// silently not happen, which is indistinguishable from success at the API.
    #[test]
    fn an_unimplemented_contract_fails_closed() {
        let mut host = RecordingHost {
            contract: "vendor.something-else".to_string(),
            seen: Vec::new(),
        };
        let mut publication_journal = None;
        let request = WorkflowNodeRequest {
            execution: &mut Default::default(),
            contract: "onnx-genai.token-policy",
            component: "token_policy",
            inputs: &BTreeMap::new(),
            outputs: &BTreeMap::new(),
            values: &mut PipelineTensors::default(),
            publication_journal: &mut publication_journal,
        };
        assert!(
            !host.execute_contract_node(request).expect("no error"),
            "a host must decline a contract it does not implement, so the interpreter can \
             report it rather than silently doing nothing"
        );
    }

    /// A host that claims a contract is the implementation of that node.
    #[test]
    fn a_host_executor_defines_the_declared_outputs() {
        let mut values = PipelineTensors::default();
        values.insert(
            "in".to_string(),
            Value::from_slice_i64(&[7], &[1]).expect("value"),
        );
        let inputs = BTreeMap::from([("logits".to_string(), "in".to_string())]);
        let outputs = BTreeMap::from([("token".to_string(), "out".to_string())]);
        let mut host = RecordingHost {
            contract: "onnx-genai.token-policy".to_string(),
            seen: Vec::new(),
        };
        let mut publication_journal = None;

        let handled = host
            .execute_contract_node(WorkflowNodeRequest {
                execution: &mut Default::default(),
                contract: "onnx-genai.token-policy",
                component: "token_policy",
                inputs: &inputs,
                outputs: &outputs,
                values: &mut values,
                publication_journal: &mut publication_journal,
            })
            .expect("the host runs");

        assert!(handled);
        assert_eq!(host.seen, vec!["token_policy".to_string()]);
        assert!(
            values.contains_key("out"),
            "the host must define every output the invocation declares"
        );
    }

    #[test]
    fn hosted_onnx_fails_admission_before_the_host_can_execute() {
        let workflow = batching_workflow("{ kind: onnx, artifact: encoder.onnx }");
        let runtime = test_runtime(workflow.clone());
        let mut values = over_budget_values();
        let mut host = RecordingHost {
            contract: "onnx-genai.token-policy".to_string(),
            seen: Vec::new(),
        };
        let error = {
            let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
            run_test_node(
                &runtime,
                &workflow,
                &packed_invoke(),
                &mut values,
                &mut hosted,
            )
            .expect_err("the materialized item budget must reject the hosted invocation")
        };

        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(super::super::batching::BatchContractError::Admission { .. })
        ));
        assert!(
            host.seen.is_empty(),
            "admission must run before the hosted executor"
        );
    }

    #[test]
    fn adapter_fails_admission_before_abi_dispatch() {
        let workflow = batching_workflow(r#"{ kind: adapter, abi: "test.missing", version: "1" }"#);
        let runtime = test_runtime(workflow.clone());
        let mut values = over_budget_values();
        let mut host = None;

        let error = run_test_node(
            &runtime,
            &workflow,
            &packed_invoke(),
            &mut values,
            &mut host,
        )
        .expect_err("the materialized item budget must reject the adapter invocation");

        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(super::super::batching::BatchContractError::Admission { .. })
        ));
        assert!(
            !error.to_string().contains("unsupported ABI"),
            "admission must fail before adapter dispatch"
        );
    }

    #[test]
    fn request_aligned_hosted_invocation_needs_declared_capacity() {
        let workflow = request_aligned_workflow();
        let runtime = test_runtime(workflow.clone());
        let mut values = PipelineTensors::from([(
            "rows".to_string(),
            Value::from_slice_i64(&[1, 2], &[2, 1]).expect("rows"),
        )]);
        let node = WorkflowNode::Invoke {
            component: "encoder".to_string(),
            inputs: BTreeMap::from([("rows".to_string(), "rows".to_string())]),
            outputs: BTreeMap::new(),
            effects: BTreeMap::new(),
        };
        let mut host = RecordingHost {
            contract: "onnx-genai.token-policy".to_string(),
            seen: Vec::new(),
        };
        let error = {
            let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
            run_test_node(&runtime, &workflow, &node, &mut values, &mut hosted)
                .expect_err("known two-row inputs require batch_capacity")
        };

        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(
                super::super::batching::BatchContractError::UndeclaredCapacity {
                    request_count: 2,
                    ..
                }
            )
        ));
        assert!(host.seen.is_empty());
    }

    #[test]
    fn canonical_request_count_reaches_a_shared_input_branch() {
        let workflow = shared_branch_workflow();
        let runtime = test_runtime(workflow.clone());
        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input(
            "rows",
            Value::from_slice_i64(&[1, 2], &[2, 1]).expect("rows"),
        )
        .with_input("seed", Value::from_slice_i64(&[7], &[1]).expect("seed"))
        .with_input(
            "choose",
            Value::from_slice_i64(&[1], &[1]).expect("branch selector"),
        );
        let mut plan = WorkflowExecutionPlan::new(&runtime, request).expect("execution plan");
        assert_eq!(plan.request_count, 2);
        let mut host = WrongCardinalityHost { seen: 0 };
        let error = {
            let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
            match plan.execute_retained_with_host(&mut hosted) {
                Ok(_) => panic!("one owner cannot represent a canonical two-request workflow"),
                Err(error) => error,
            }
        };

        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(super::super::batching::BatchContractError::RequestExtent {
                actual: 1,
                expected: 2,
                ..
            })
        ));
        assert_eq!(host.seen, 1);
        assert!(!plan.values.contains_key("branch.packed"));
        assert!(!plan.values.contains_key("branch.packed_offsets"));
        assert!(!plan.values.contains_key("branch.packed_owner"));
    }

    #[test]
    fn generic_loop_runs_non_empty_setup_once_for_zero_trip() -> anyhow::Result<()> {
        let workflow = lifecycle_workflow();
        let runtime = test_runtime(workflow);
        let mut plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            lifecycle_request(0, 3),
            &["test.loop.lifecycle"],
        )?;
        let mut lifecycle = LifecycleHost::default();
        {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
            plan.execute_retained_with_host(&mut host)?;
        }

        assert_eq!(lifecycle.setup_runs, 1);
        assert_eq!(lifecycle.body_runs, 0);
        Ok(())
    }

    fn provisional_lifecycle_workflow() -> WorkflowSpec {
        let mut workflow = lifecycle_workflow();
        workflow.publication_mode =
            onnx_genai_metadata::WorkflowPublicationMode::ProvisionalRevisions;
        workflow.publication_mode_authored = true;
        workflow.outputs.insert(
            "answer".to_string(),
            onnx_genai_metadata::WorkflowOutput {
                contract: serde_yaml::from_str("{ dtype: int64, shape: [sequence] }")
                    .expect("revision contract"),
                role: onnx_genai_metadata::WorkflowOutputRole::Tensor,
                family: onnx_genai_metadata::WorkflowOutputFamily::Revisions {
                    version: TYPED_REVISION_PROTOCOL_VERSION.to_string(),
                },
                family_authored: true,
                value_range: None,
                stage: onnx_genai_metadata::OutputStage::PreAdapter,
                media: None,
            },
        );
        let onnx_genai_metadata::WorkflowStep::Loop { steps, .. } = &mut workflow.steps[0] else {
            unreachable!("lifecycle workflow has one loop");
        };
        steps.push(onnx_genai_metadata::WorkflowStep::Emit {
            value: "body.value".to_string(),
            when: None,
            valid_length: None,
            output: "answer".to_string(),
            stream: Some("main".to_string()),
            mode: WorkflowEmitMode::Append,
            axis: None,
        });
        workflow
    }

    #[test]
    fn named_tensor_turns_lease_validate_and_advance_without_authored_session_cells()
    -> anyhow::Result<()> {
        let runtime = test_runtime(lifecycle_workflow());
        assert_eq!(runtime.resolved_state_plan().session_cells().count(), 0);
        let request = || lifecycle_request(1, 1).with_session_id("named-tensor");
        let mut first =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        let mut stale =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        let mut host = LifecycleHost::default();
        let lease = SessionLeaseGuard::acquire(&runtime.worker.session_leases, "named-tensor")?;
        let error = first
            .execute_retained_with_host(&mut Some(&mut host))
            .err()
            .context("rejected named turn unexpectedly committed")?;
        assert!(
            format!("{error:#}").contains("already has a turn in flight"),
            "{error:#}"
        );
        assert_eq!((host.setup_runs, host.body_runs), (0, 0));
        assert_eq!(runtime.session_turn_version("named-tensor"), 0);
        drop(lease);
        first.execute_retained_with_host(&mut Some(&mut host))?;
        assert_eq!((host.setup_runs, host.body_runs), (1, 1));
        assert_eq!(runtime.session_turn_version("named-tensor"), 1);
        let mut untouched = LifecycleHost::default();
        let error = stale
            .execute_retained_with_host(&mut Some(&mut untouched))
            .err()
            .context("rejected named turn unexpectedly committed")?;
        assert!(format!("{error:#}").contains("stale"), "{error:#}");
        assert_eq!((untouched.setup_runs, untouched.body_runs), (0, 0));
        let mut aborted =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        let mut failed = LifecycleHost {
            fail_before_commit: true,
            ..Default::default()
        };
        let error = aborted
            .execute_retained_with_host(&mut Some(&mut failed))
            .err()
            .context("rejected named turn unexpectedly committed")?;
        assert!(
            format!("{error:#}").contains("injected lifecycle pre-commit failure"),
            "{error:#}"
        );
        assert_eq!((failed.setup_runs, failed.body_runs), (1, 1));
        assert_eq!(
            runtime.session_turn_version("named-tensor"),
            1,
            "aborted turns cannot consume a committed version"
        );
        let mut next =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        next.execute_retained_with_host(&mut Some(&mut host))?;
        assert_eq!(runtime.session_turn_version("named-tensor"), 2);
        let mut before_reset =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        runtime.reset_session_state("named-tensor")?;
        assert_eq!(
            runtime.session_turn_version("named-tensor"),
            3,
            "reset retains a new incarnation stamp instead of resurrecting version zero"
        );
        assert!(
            format!(
                "{:#}",
                before_reset
                    .execute_retained_with_host(&mut Some(&mut untouched))
                    .err()
                    .context("pre-reset named plan unexpectedly committed")?
            )
            .contains("stale")
        );
        assert_eq!((untouched.setup_runs, untouched.body_runs), (0, 0));
        Ok(())
    }

    #[test]
    fn named_turn_version_overflow_refuses_before_forward_or_reset() -> anyhow::Result<()> {
        let runtime = test_runtime(lifecycle_workflow());
        runtime.worker.session_turn_versions.borrow_mut().insert(
            "exhausted".into(),
            super::super::SessionTurnVersion::new(u64::MAX),
        );
        let request = lifecycle_request(1, 1).with_session_id("exhausted");
        let mut plan =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.loop.lifecycle"])?;
        let mut host = LifecycleHost::default();
        let error = plan
            .execute_retained_with_host(&mut Some(&mut host))
            .err()
            .context("rejected named turn unexpectedly committed")?;
        let message = format!("{error:#}");
        assert!(
            message.contains("exhausted")
                && message.contains(&u64::MAX.to_string())
                && message.contains("fresh session"),
            "{message}"
        );
        assert_eq!(
            (host.setup_runs, host.body_runs),
            (0, 0),
            "version overflow must be checked before an actual forward"
        );
        assert_eq!(runtime.session_turn_version("exhausted"), u64::MAX);
        let error = runtime.reset_session_state("exhausted").unwrap_err();
        assert!(format!("{error:#}").contains("cannot advance"), "{error:#}");
        assert_eq!(runtime.session_turn_version("exhausted"), u64::MAX);
        assert!(runtime.worker.session_outputs.borrow().is_empty());
        assert!(runtime.worker.last_output_publications.borrow().is_empty());
        Ok(())
    }

    #[test]
    fn final_close_releases_version_slots_and_raw_name_reuse_never_revives_old_plans()
    -> anyhow::Result<()> {
        let runtime = test_runtime(lifecycle_workflow());
        let request = || lifecycle_request(1, 1).with_session_id("reused-name");
        let mut old =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        assert_eq!(runtime.session_turn_version("reused-name"), 0);
        runtime.forget_session("reused-name")?;
        assert!(
            runtime.worker.session_turn_versions.borrow().is_empty(),
            "close releases the complete live slot without retaining a tombstone"
        );
        let mut fresh =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        assert_eq!(runtime.session_turn_version("reused-name"), 0);
        let mut host = LifecycleHost::default();
        let error = old
            .execute_retained_with_host(&mut Some(&mut host))
            .err()
            .context("a closed zero-version incarnation unexpectedly resumed")?;
        assert!(format!("{error:#}").contains("incarnation"), "{error:#}");
        assert_eq!((host.setup_runs, host.body_runs), (0, 0));
        fresh.execute_retained_with_host(&mut Some(&mut host))?;
        assert_eq!(runtime.session_turn_version("reused-name"), 1);
        runtime
            .worker
            .session_turn_versions
            .borrow_mut()
            .get_mut("reused-name")
            .unwrap()
            .value = u64::MAX;
        runtime.forget_session("reused-name")?;
        assert!(
            runtime.worker.session_turn_versions.borrow().is_empty(),
            "final close must release an exhausted version instead of stranding a live owner"
        );
        Ok(())
    }

    #[test]
    fn replacement_version_token_admits_once_and_abort_releases_only_its_placeholder()
    -> anyhow::Result<()> {
        let runtime = test_runtime(lifecycle_workflow());
        let staged = runtime.prepare_session_replacement_version("fresh-destination")?;
        assert!(runtime.session_has_active_turn("fresh-destination"));
        assert_eq!(runtime.session_turn_version("fresh-destination"), 0);
        assert!(
            runtime.forget_session("fresh-destination").is_err(),
            "replacement owns the exclusive destination lease until commit or abort"
        );
        drop(staged);
        assert!(
            runtime.worker.session_turn_versions.borrow().is_empty(),
            "aborted new destination must not retain an orphan version slot"
        );
        assert!(!runtime.session_has_active_turn("fresh-destination"));
        runtime
            .prepare_session_replacement_version("fresh-destination")?
            .publish();
        let before = runtime.bind_session_turn_version("fresh-destination")?;
        assert_eq!(before.value, 1);
        let staged = runtime.prepare_session_replacement_version("fresh-destination")?;
        drop(staged);
        assert!(
            runtime.session_version_matches("fresh-destination", &before),
            "aborted replacement must preserve an old destination's exact committed incarnation"
        );
        let same_scalar = super::super::PreparedSessionVersionReplacement::prepare(
            &runtime.worker,
            "fresh-destination",
            before.value,
        )?;
        same_scalar.publish();
        assert_eq!(
            runtime.session_turn_version("fresh-destination"),
            before.value
        );
        assert!(
            !runtime.session_version_matches("fresh-destination", &before),
            "fresh origin distinguishes replacement even when legitimate in-memory scalar versions coincide"
        );
        let wrong = runtime.prepare_session_replacement_version("unpublished-source")?;
        let other = test_runtime(lifecycle_workflow());
        assert!(
            wrong
                .ensure_target(&other.worker, "unpublished-source")
                .is_err()
        );
        drop(wrong);
        assert!(
            !runtime
                .worker
                .session_turn_versions
                .borrow()
                .contains_key("unpublished-source")
        );
        runtime.forget_session("fresh-destination")?;
        assert!(runtime.worker.session_turn_versions.borrow().is_empty());
        Ok(())
    }

    #[test]
    fn generic_generation_control_aborts_between_nodes_and_retracts_provisional_output()
    -> anyhow::Result<()> {
        let runtime = test_runtime(provisional_lifecycle_workflow());
        let control = GenerationControl::new();
        let mut plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            lifecycle_request(1, 100).with_generation_control(control.clone()),
            &["test.loop.lifecycle"],
        )?;
        let mut lifecycle = LifecycleHost {
            supports_publication: true,
            cancel_after_body: Some((2, control)),
            ..Default::default()
        };
        let error = plan
            .execute_retained_with_host(&mut Some(&mut lifecycle))
            .err()
            .context("cancelled generation unexpectedly completed")?;
        assert!(matches!(
            error.downcast_ref::<GenerationCancelled>(),
            Some(GenerationCancelled {
                boundary: GenerationBoundary::BeforeWorkflowNode,
            })
        ));
        assert_eq!(lifecycle.setup_runs, 1);
        assert_eq!(
            lifecycle.body_runs, 2,
            "cancellation must stop the remaining 98 iterations"
        );
        assert_eq!(lifecycle.provisional.len(), 1);
        assert_eq!(lifecycle.terminal, ["abort"]);
        assert!(runtime.worker.session_state.borrow().is_empty());
        assert!(runtime.worker.session_outputs.borrow().is_empty());
        assert!(runtime.worker.last_output_publications.borrow().is_empty());
        Ok(())
    }

    #[test]
    fn generic_generation_control_owns_the_commit_race() -> anyhow::Result<()> {
        for cancel_at_commit in [false, true] {
            let runtime = test_runtime(provisional_lifecycle_workflow());
            let authority = GenerationControl::new();
            let cancellation = authority.clone();
            let control = authority.clone().with_checkpoint(move |boundary| {
                if cancel_at_commit && boundary == GenerationBoundary::BeforeSemanticCommit {
                    assert!(cancellation.cancel());
                }
                Ok(())
            });
            let mut plan = WorkflowExecutionPlan::new_hosted(
                &runtime,
                lifecycle_request(1, 2).with_generation_control(control),
                &["test.loop.lifecycle"],
            )?;
            let mut lifecycle = LifecycleHost {
                supports_publication: true,
                ..Default::default()
            };
            let result = plan.execute_retained_with_host(&mut Some(&mut lifecycle));
            if cancel_at_commit {
                assert!(matches!(
                    result
                        .err()
                        .and_then(|error| error.downcast::<GenerationCancelled>().ok()),
                    Some(GenerationCancelled {
                        boundary: GenerationBoundary::BeforeSemanticCommit,
                    })
                ));
                assert_eq!(lifecycle.terminal, ["abort"]);
            } else {
                result?;
                assert_eq!(lifecycle.terminal, ["commit"]);
                assert!(
                    !authority.cancel(),
                    "committed state cannot be cancelled retroactively"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn generic_provisional_transport_observes_revisions_then_exact_terminal_outcome()
    -> anyhow::Result<()> {
        let runtime = test_runtime(provisional_lifecycle_workflow());
        let mut plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            lifecycle_request(1, 2),
            &["test.loop.lifecycle"],
        )?;
        let mut lifecycle = LifecycleHost {
            supports_publication: true,
            ..Default::default()
        };
        {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
            plan.execute_retained_with_host(&mut host)?;
        }
        assert_eq!(lifecycle.provisional.len(), 3);
        assert!(
            lifecycle
                .provisional
                .iter()
                .all(|(output, stream, finality)| {
                    output == "answer"
                        && stream == "main"
                        && *finality == OutputFinality::Provisional
                }),
            "the transport receives only typed provisional revisions before commit"
        );
        assert_eq!(lifecycle.terminal, ["commit"]);

        let mut failing_plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            lifecycle_request(1, 1),
            &["test.loop.lifecycle"],
        )?;
        lifecycle.provisional.clear();
        lifecycle.terminal.clear();
        lifecycle.abort_streams.clear();
        lifecycle.fail_before_commit = true;
        {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
            let error = match failing_plan.execute_retained_with_host(&mut host) {
                Ok(_) => panic!("pre-commit failure must abort provisional output"),
                Err(error) => error,
            };
            assert!(format!("{error:#}").contains("injected lifecycle pre-commit failure"));
        }
        assert_eq!(lifecycle.provisional.len(), 1);
        assert_eq!(lifecycle.terminal, ["abort"]);
        assert_eq!(
            lifecycle.abort_streams,
            vec![OutputStreamBaseline {
                output: "answer".to_string(),
                stream: OutputStreamId("main".to_string()),
                head: 0,
                sequence: 0,
                lineage: 0,
                closed: false,
                legacy_event_sequence: None,
            }]
        );
        Ok(())
    }

    #[test]
    fn per_token_cursor_runs_setup_once_before_multiple_iterations() -> anyhow::Result<()> {
        let workflow = lifecycle_workflow();
        let runtime = test_runtime(workflow);
        let mut lifecycle = LifecycleHost::default();
        let mut cursor = {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
            WorkflowGenerationCursor::start(
                &runtime,
                lifecycle_request(1, 2),
                &["test.loop.lifecycle"],
                &mut host,
            )?
        };
        assert_eq!(lifecycle.setup_runs, 1);
        assert_eq!(lifecycle.body_runs, 0);
        {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
            assert!(cursor.advance(&runtime, &mut host)?);
            assert!(cursor.advance(&runtime, &mut host)?);
            assert!(!cursor.advance(&runtime, &mut host)?);
        }
        assert_eq!(lifecycle.setup_runs, 1);
        assert_eq!(lifecycle.body_runs, 2);
        Ok(())
    }

    #[test]
    fn per_token_cursor_declines_typed_revisions_before_starting_a_turn() {
        let mut workflow = lifecycle_workflow();
        workflow.outputs.insert(
            "answer".to_string(),
            onnx_genai_metadata::WorkflowOutput {
                contract: serde_yaml::from_str("{ dtype: int64, shape: [sequence] }")
                    .expect("revision output contract"),
                role: onnx_genai_metadata::WorkflowOutputRole::Tensor,
                family: onnx_genai_metadata::WorkflowOutputFamily::Revisions {
                    version: TYPED_REVISION_PROTOCOL_VERSION.to_string(),
                },
                family_authored: true,
                value_range: None,
                stage: onnx_genai_metadata::OutputStage::PreAdapter,
                media: None,
            },
        );
        let runtime = test_runtime(workflow);
        let error = match WorkflowGenerationCursor::start(
            &runtime,
            lifecycle_request(1, 2),
            &["test.loop.lifecycle"],
            &mut None,
        ) {
            Ok(_) => panic!("the specialized cursor must decline typed revision publication"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("typed revision output publication needs the generic turn transaction"),
            "{error:#}"
        );
    }

    #[test]
    fn generic_path_executes_workflow_when_cursor_declines_topology() -> anyhow::Result<()> {
        let mut workflow = lifecycle_workflow();
        let prefix = workflow
            .components
            .get("setup")
            .expect("fixture declares setup")
            .clone();
        workflow.components.insert("prefix".to_string(), prefix);
        workflow.steps.insert(
            0,
            onnx_genai_metadata::WorkflowStep::Invoke {
                component: "prefix".to_string(),
                inputs: BTreeMap::from([("value".to_string(), "seed".to_string())]),
                outputs: BTreeMap::from([("value".to_string(), "prefix.value".to_string())]),
            },
        );
        let onnx_genai_metadata::WorkflowStep::Loop { setup, .. } =
            workflow.steps.get_mut(1).expect("fixture loop remains")
        else {
            panic!("second step is the lifecycle loop");
        };
        let onnx_genai_metadata::WorkflowStep::Invoke { inputs, .. } =
            setup.first_mut().expect("fixture setup remains")
        else {
            panic!("setup step is an invocation");
        };
        inputs.insert("value".to_string(), "prefix.value".to_string());

        let runtime = test_runtime(workflow);
        let error = match WorkflowGenerationCursor::start(
            &runtime,
            lifecycle_request(0, 3),
            &["test.loop.lifecycle"],
            &mut None,
        ) {
            Ok(_) => panic!("the per-token cursor must decline a multi-step root"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("one generation loop"),
            "{error:#}"
        );
        assert!(
            error.downcast_ref::<PerTokenCursorIneligible>().is_some(),
            "a valid topology decline must remain distinct from package validation failure: {error:#}"
        );

        let mut plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            lifecycle_request(0, 3),
            &["test.loop.lifecycle"],
        )?;
        let mut lifecycle = LifecycleHost::default();
        {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
            plan.execute_retained_with_host(&mut host)?;
        }

        assert_eq!(lifecycle.prefix_runs, 1);
        assert_eq!(lifecycle.setup_runs, 1);
        assert_eq!(lifecycle.body_runs, 0);
        Ok(())
    }

    #[test]
    fn two_turn_split_state_commits_the_true_final_writer() -> anyhow::Result<()> {
        let workflow: WorkflowSpec = serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  keep_running:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
  one_iteration:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 1
outputs: {}
components:
  prefill:
    implementation: { kind: binding }
    contract: { id: test.state.advance, version: "1" }
    ports:
      inputs:
        state: { dtype: int64, shape: [1] }
      outputs:
        state: { dtype: int64, shape: [1] }
  decode:
    implementation: { kind: binding }
    contract: { id: test.state.advance, version: "1" }
    ports:
      inputs:
        state: { dtype: int64, shape: [1] }
      outputs:
        state: { dtype: int64, shape: [1] }
state:
  accumulator:
    contract: { dtype: int64, shape: [1] }
    scope: session
    initializer: seed
    recurrence: { kind: invariant }
    management: runtime
    release_boundary: session
steps:
  - kind: loop
    steps:
      - kind: invoke
        component: prefill
        inputs: { state: accumulator }
        outputs: { state: prefill.next }
    continue_when: keep_running
    max_iterations: one_iteration
    carried:
      - { cell: accumulator, next: prefill.next }
  - kind: loop
    steps:
      - kind: invoke
        component: decode
        inputs: { state: accumulator }
        outputs: { state: decode.next }
    continue_when: keep_running
    max_iterations: one_iteration
    carried:
      - { cell: accumulator, next: decode.next }
"#,
        )?;
        let runtime = test_runtime(workflow);
        let WorkflowNode::Sequence { nodes } = runtime.plan.compiled_workflow.graph() else {
            panic!("workflow lowers to a sequence");
        };
        let WorkflowNode::Loop {
            carried: prefill, ..
        } = &nodes[0]
        else {
            panic!("first phase lowers to a loop");
        };
        let WorkflowNode::Loop {
            carried: decode, ..
        } = &nodes[1]
        else {
            panic!("second phase lowers to a loop");
        };
        assert_eq!(prefill[0].current, "seed");
        assert_eq!(
            prefill[0].current_source,
            onnx_genai_metadata::WorkflowLoopCarrySource::Initializer
        );
        assert_eq!(decode[0].current, "accumulator");
        assert_eq!(
            decode[0].current_source,
            onnx_genai_metadata::WorkflowLoopCarrySource::PriorState
        );

        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input(
            "seed",
            Value::from_slice_i64(&[0], &[1]).expect("external seed"),
        )
        .with_session_id("two-phase");
        let mut plan =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.state.advance"])?;
        let mut host = StateAdvanceHost;
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        plan.execute_retained_with_host(&mut hosted)?;

        let state = runtime.worker.session_state.borrow();
        let committed = state
            .get(&("two-phase".to_string(), "accumulator".to_string()))
            .context("session state was committed")?;
        assert_eq!(
            committed.to_vec_i64()?,
            vec![11],
            "the decode loop advances the prefill result and owns the committed final value"
        );
        drop(state);

        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input(
            "seed",
            Value::from_slice_i64(&[100], &[1]).expect("new external seed"),
        )
        .with_session_id("two-phase");
        let mut plan =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.state.advance"])?;
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        plan.execute_retained_with_host(&mut hosted)?;
        let state = runtime.worker.session_state.borrow();
        let committed = state
            .get(&("two-phase".to_string(), "accumulator".to_string()))
            .context("continued session state was committed")?;
        assert_eq!(
            committed.to_vec_i64()?,
            vec![22],
            "the next turn restores once, then each sequential loop carries the preceding update"
        );
        drop(state);

        let authority = GenerationControl::new();
        let cancel = authority.clone();
        let control = authority.with_checkpoint(move |boundary| {
            if boundary == GenerationBoundary::BeforeSemanticCommit {
                assert!(cancel.cancel());
            }
            Ok(())
        });
        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input("seed", Value::from_slice_i64(&[100], &[1])?)
        .with_session_id("two-phase")
        .with_generation_control(control);
        let mut cancelled =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.state.advance"])?;
        let error = cancelled
            .execute_retained_with_host(&mut Some(&mut host))
            .err()
            .context("cancelled session turn unexpectedly committed")?;
        assert!(error.downcast_ref::<GenerationCancelled>().is_some());
        assert_eq!(
            runtime
                .worker
                .session_state
                .borrow()
                .get(&("two-phase".to_string(), "accumulator".to_string()))
                .context("cancelled turn lost the prior committed state")?
                .to_vec_i64()?,
            vec![22]
        );
        assert_eq!(
            runtime
                .worker
                .session_turn_versions
                .borrow()
                .get("two-phase")
                .map(|stamp| stamp.value),
            Some(2)
        );
        Ok(())
    }

    #[test]
    fn two_turn_conversion_restores_the_persisted_state_representation() -> anyhow::Result<()> {
        let workflow: WorkflowSpec = serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: float32, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
outputs: {}
components:
  prefill:
    implementation: { kind: binding }
    contract: { id: test.state.f32, version: "1" }
    ports:
      inputs: { state: { dtype: float32, shape: [1] } }
      outputs: { state: { dtype: float32, shape: [1] } }
  compact:
    implementation: { kind: binding }
    contract: { id: test.state.f32-to-f16, version: "1" }
    ports:
      inputs: { state: { dtype: float32, shape: [1] } }
      outputs: { state: { dtype: float16, shape: [1] } }
  decode:
    implementation: { kind: binding }
    contract: { id: test.state.f16, version: "1" }
    ports:
      inputs: { state: { dtype: float16, shape: [1] } }
      outputs: { state: { dtype: float16, shape: [1] } }
  restore:
    implementation: { kind: binding }
    contract: { id: test.state.f16-to-f32, version: "1" }
    ports:
      inputs: { state: { dtype: float16, shape: [1] } }
      outputs: { state: { dtype: float32, shape: [1] } }
state:
  memory:
    contract: { dtype: float32, shape: [1] }
    scope: session
    initializer: seed
    recurrence: { kind: invariant }
    management: runtime
    release_boundary: session
    service_group: memory
serving:
  active: active
  done: done
  state_service:
    groups:
      memory:
        kind: recurrent
        layout: scalar
        update: { kind: replace }
        ports:
          prefill: { memory: { input: state, output: state } }
          compact: { memory: { input: state, output: state } }
          decode: { memory: { input: state, output: state } }
          restore: { memory: { input: state, output: state } }
steps:
  - kind: invoke
    component: prefill
    inputs: { state: seed }
    outputs: { state: prefill.next }
  - kind: invoke
    component: compact
    inputs: { state: prefill.next }
    outputs: { state: compact.next }
  - kind: invoke
    component: decode
    inputs: { state: compact.next }
    outputs: { state: decode.next }
  - kind: invoke
    component: restore
    inputs: { state: decode.next }
    outputs: { state: restore.next }
"#,
        )?;
        let runtime = test_runtime(workflow);

        #[derive(Default)]
        struct ConversionHost {
            prefill_inputs: Vec<onnx_genai_model_io::DataType>,
            decode_inputs: Vec<onnx_genai_model_io::DataType>,
        }

        impl WorkflowNodeHost for ConversionHost {
            fn hosted_contracts(&self) -> &'static [&'static str] {
                &[
                    "test.state.f32",
                    "test.state.f32-to-f16",
                    "test.state.f16",
                    "test.state.f16-to-f32",
                ]
            }

            fn execute_contract_node(
                &mut self,
                request: WorkflowNodeRequest<'_>,
            ) -> anyhow::Result<bool> {
                let input = request
                    .inputs
                    .get("state")
                    .context("conversion state input is bound")?;
                let value = request
                    .values
                    .get(input)
                    .context("conversion state input is available")?;
                let output = request
                    .outputs
                    .get("state")
                    .context("conversion state output is bound")?;
                let next = match request.component {
                    "prefill" => {
                        self.prefill_inputs.push(value.dtype());
                        Value::from_slice_f32(&[value.to_vec_f32()?[0] + 1.0], &[1])?
                    }
                    "compact" => {
                        let bits = match value.to_vec_f32()?[0] as i64 {
                            2 => 0x4000,
                            3 => 0x4200,
                            other => anyhow::bail!("unexpected compact input {other}"),
                        };
                        Value::from_vec_f16_bits(vec![bits], &[1])?
                    }
                    "decode" => {
                        self.decode_inputs.push(value.dtype());
                        Value::from_vec_f16_bits(value.to_vec_f16_bits()?, &[1])?
                    }
                    "restore" => {
                        let value = match value.to_vec_f16_bits()?[0] {
                            0x4000 => 2.0,
                            0x4200 => 3.0,
                            other => anyhow::bail!("unexpected restore input {other:#x}"),
                        };
                        Value::from_slice_f32(&[value], &[1])?
                    }
                    component => anyhow::bail!("unexpected conversion component '{component}'"),
                };
                request.values.insert(output.clone(), next);
                Ok(true)
            }
        }

        let mut host = ConversionHost::default();
        for (seed, expected) in [(1.0, 2.0), (99.0, 3.0)] {
            let request = PipelineGenerateRequest::new(GenerateRequest::new(
                GeneratePrompt::TokenIds(Vec::new()),
            ))
            .with_input("seed", Value::from_slice_f32(&[seed], &[1])?)
            .with_session_id("conversion-session");
            let mut plan =
                WorkflowExecutionPlan::new_hosted(&runtime, request, host.hosted_contracts())?;
            let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
            plan.execute_retained_with_host(&mut hosted)?;
            let state = runtime.worker.session_state.borrow();
            let committed = state
                .get(&("conversion-session".to_string(), "memory".to_string()))
                .context("converted session state commits")?;
            assert_eq!(committed.dtype(), onnx_genai_model_io::DataType::Float32);
            assert_eq!(committed.to_vec_f32()?, vec![expected]);
        }
        assert_eq!(
            host.prefill_inputs,
            vec![
                onnx_genai_model_io::DataType::Float32,
                onnx_genai_model_io::DataType::Float32
            ]
        );
        assert_eq!(
            host.decode_inputs,
            vec![
                onnx_genai_model_io::DataType::Float16,
                onnx_genai_model_io::DataType::Float16
            ]
        );
        Ok(())
    }

    #[test]
    fn branch_phi_commits_the_selected_same_writer_value() -> anyhow::Result<()> {
        let workflow: WorkflowSpec = serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  state:
    contract: { dtype: int64, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: state }
  choose:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: choose }
  add_zero:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: add_zero }
  add_ten:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: add_ten }
  active:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
  done:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: false
outputs: {}
components:
  writer:
    implementation: { kind: binding }
    contract: { id: test.state.branch_advance, version: "1" }
    ports:
      inputs:
        state: { dtype: int64, shape: [1] }
        increment: { dtype: int64, shape: [] }
      outputs:
        state: { dtype: int64, shape: [1] }
state:
  accumulator:
    contract: { dtype: int64, shape: [1] }
    scope: session
    initializer: state
    recurrence: { kind: invariant }
    service_group: memory
    management: runtime
    release_boundary: session
serving:
  active: active
  done: done
  state_service:
    groups:
      memory:
        kind: recurrent
        layout: scalar
        update: { kind: replace }
        ports:
          writer:
            accumulator: { input: state, output: state }
steps:
  - kind: branch
    predicate: choose
    cases:
      "0":
        kind: invoke
        component: writer
        inputs: { state: state, increment: add_zero }
        outputs: { state: branch.next }
      "1":
        kind: invoke
        component: writer
        inputs: { state: state, increment: add_ten }
        outputs: { state: branch.next }
    outputs:
      joined.accumulator:
        cases: { "0": branch.next, "1": branch.next }
"#,
        )?;
        let runtime = test_runtime(workflow);
        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input(
            "state",
            Value::from_slice_i64(&[5], &[1]).expect("initial state"),
        )
        .with_input(
            "choose",
            Value::from_slice_i64(&[1], &[]).expect("selected branch"),
        )
        .with_input(
            "add_zero",
            Value::from_slice_i64(&[0], &[]).expect("zero increment"),
        )
        .with_input(
            "add_ten",
            Value::from_slice_i64(&[10], &[]).expect("selected increment"),
        )
        .with_session_id("branch-phi");
        let mut plan =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.state.branch_advance"])?;
        let mut host = BranchStateAdvanceHost;
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        plan.execute_retained_with_host(&mut hosted)?;

        let state = runtime.worker.session_state.borrow();
        let committed = state
            .get(&("branch-phi".to_string(), "accumulator".to_string()))
            .context("selected branch value was committed through its phi")?;
        assert_eq!(committed.to_vec_i64()?, vec![15]);
        Ok(())
    }
}

#[cfg(test)]
mod atomic_component_output_tests {
    use super::*;

    fn component_with_packed_outputs() -> onnx_genai_metadata::WorkflowComponent {
        serde_yaml::from_str(
            r#"
implementation: { kind: binding }
ports:
  inputs: {}
  outputs:
    good:
      dtype: int64
      shape: [batch]
      batch_layout: { kind: request_aligned, axis: 0 }
    packed:
      dtype: int64
      shape: [items]
      batch_layout:
        kind: token_packed
        axis: 0
        levels:
          - { offsets: packed_offsets, owner: packed_owner }
    packed_offsets:
      dtype: int64
      shape: [offset_rows]
      batch_layout: { kind: shared }
    packed_owner:
      dtype: int64
      shape: [owner_rows]
      batch_layout: { kind: shared }
"#,
        )
        .expect("component")
    }

    fn output_bindings() -> BTreeMap<String, String> {
        BTreeMap::from([
            ("good".to_string(), "good_value".to_string()),
            ("packed".to_string(), "packed_value".to_string()),
            (
                "packed_offsets".to_string(),
                "packed_offsets_value".to_string(),
            ),
            ("packed_owner".to_string(), "packed_owner_value".to_string()),
        ])
    }

    fn produced_packed_outputs(offsets: &[i64], owners: &[i64]) -> Vec<(String, Value)> {
        vec![
            (
                "good".to_string(),
                Value::from_slice_i64(&[7], &[1]).expect("good"),
            ),
            (
                "packed".to_string(),
                Value::from_slice_i64(&[10, 11], &[2]).expect("packed"),
            ),
            (
                "packed_offsets".to_string(),
                Value::from_slice_i64(offsets, &[offsets.len() as i64]).expect("offsets"),
            ),
            (
                "packed_owner".to_string(),
                Value::from_slice_i64(owners, &[owners.len() as i64]).expect("owners"),
            ),
        ]
    }

    #[test]
    fn malformed_packed_output_publishes_no_sibling_outputs() {
        let mut values = PipelineTensors::default();
        let error = validate_and_publish_component_outputs(
            "encoder",
            &component_with_packed_outputs(),
            &BTreeMap::new(),
            &output_bindings(),
            produced_packed_outputs(&[0, 1], &[0]),
            &mut values,
            &mut HashMap::new(),
            &std::collections::HashSet::new(),
            1,
        )
        .expect_err("the packed terminal extent must be validated before publication");

        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(super::super::batching::BatchContractError::TerminalExtent { .. })
        ));
        assert!(
            output_bindings()
                .values()
                .all(|value| !values.contains_key(value)),
            "no output may become visible when any sibling output is malformed"
        );
    }

    #[test]
    fn packed_output_request_count_must_match_the_inputs() {
        let mut values = PipelineTensors::default();
        let error = validate_and_publish_component_outputs(
            "encoder",
            &component_with_packed_outputs(),
            &BTreeMap::new(),
            &output_bindings(),
            produced_packed_outputs(&[0, 1, 2], &[0, 1]),
            &mut values,
            &mut HashMap::new(),
            &std::collections::HashSet::new(),
            1,
        )
        .expect_err("two output owners cannot be published for one input request");

        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(super::super::batching::BatchContractError::RequestExtent { .. })
        ));
        assert!(values.is_empty());
    }

    #[test]
    fn ownership_companions_are_not_planned_as_native_device_outputs() {
        let declaration = component_with_packed_outputs();
        let shapes = resolve_component_output_shapes(
            &declaration,
            &output_bindings(),
            &HashMap::from([
                ("batch".to_string(), 1),
                ("items".to_string(), 2),
                ("offset_rows".to_string(), 2),
                ("owner_rows".to_string(), 2),
            ]),
            &std::collections::HashSet::new(),
        );

        assert_eq!(shapes.get("packed"), Some(&vec![2]));
        assert_eq!(shapes.get("good"), Some(&vec![1]));
        assert!(!shapes.contains_key("packed_offsets"));
        assert!(!shapes.contains_key("packed_owner"));
    }
}

/// The loop records why it stopped.
#[cfg(test)]
mod loop_stop_cause_tests {
    use super::*;

    /// A fresh run has not yet ended by predicate.
    ///
    /// The flag must start false, because it is read as "the model stopped
    /// itself" and a default of true would report every bound-exhausted run as
    /// an EOS — the exact inversion of the bug it fixes.
    #[test]
    fn the_stop_cause_defaults_to_the_bound() {
        let telemetry = WorkflowRunTelemetry::default();
        assert!(
            !telemetry.loop_ended_by_predicate,
            "an unstarted run must not claim the model ended it"
        );
    }

    /// The counters carry the cause out of the run, which is the only way the
    /// generate path can see it.
    #[test]
    fn the_stop_cause_reaches_the_counters() {
        let mut counters = WorkflowPerformanceCounters::default();
        let telemetry = WorkflowRunTelemetry {
            loop_ended_by_predicate: true,
            ..WorkflowRunTelemetry::default()
        };
        counters.last_loop_ended_by_predicate = telemetry.loop_ended_by_predicate;
        assert!(counters.last_loop_ended_by_predicate);
    }
}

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
fn loop_emits_generation_tokens(body: &WorkflowNode, workflow: &WorkflowSpec) -> bool {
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
        for carry in carried {
            if carry.body_input == carry.next {
                continue;
            }
            let current = values
                .get(&carry.next)
                .with_context(|| format!("workflow loop value '{}' is unavailable", carry.next))?;
            values.insert(carry.body_input.clone(), clone_value(current)?);
            telemetry.execution.alias(&carry.next, &carry.body_input);
        }
        self.run_workflow_node(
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
        )?;
        for carry in carried {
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
                let current = values.get(&carry.next).with_context(|| {
                    format!("workflow loop value '{}' is unavailable", carry.next)
                })?;
                let next = values.get(&carry.body_output).with_context(|| {
                    format!("workflow loop body did not produce '{}'", carry.body_output)
                })?;
                validate_state_recurrence(&carry.cell, current, next, state, values)?;
            }
            let next_value =
                if active_rows.iter().all(|active| *active) || state.service_group.is_some() {
                    // Service-managed state preserves inactive rows
                    // through its logical lengths. Retain the device
                    // value directly instead of materializing it on the
                    // host merely to clone the same tensor.
                    share_workflow_value(values, &carry.body_output)?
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
            } else if active_rows.iter().all(|active| *active) || state.service_group.is_some() {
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
struct NativePublicationDestination {
    queue: Rc<std::cell::RefCell<Vec<WorkflowOutputPublication>>>,
}
#[cfg(feature = "native-backend")]
impl NativePublicationDestination {
    fn prepare(source: &WorkflowRuntime, destination: &WorkflowRuntime) -> anyhow::Result<Self> {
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
struct NativeResponsePublicationTurn {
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
fn validate_per_token_suspend_boundaries(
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

fn contains_decode_core_contract(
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
fn sole_generation_loop(graph: &WorkflowNode) -> anyhow::Result<&WorkflowNode> {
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

fn loop_plan(node: &WorkflowNode) -> anyhow::Result<WorkflowLoopPlan<'_>> {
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

#[cfg(all(test, feature = "native-backend"))]
mod native_publication_destination_tests {
    use super::*;
    #[test]
    fn native_publication_destination_accepts_only_the_same_worker_or_its_authored_variant()
    -> anyhow::Result<()> {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let config = crate::EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        };
        let engine = crate::Engine::from_dir(&path, config.clone())?;
        let foreign = crate::Engine::from_dir(&path, config)?;
        let same = NativePublicationDestination::prepare(&engine.workflow, &engine.workflow)?;
        assert!(Rc::ptr_eq(
            &same.queue,
            &engine.workflow.worker.last_output_publications
        ));
        let variant = engine.workflow.iteration_runtime(
            onnx_genai_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
        )?;
        let authorized = NativePublicationDestination::prepare(&variant, &engine.workflow)?;
        assert!(Rc::ptr_eq(
            &authorized.queue,
            &engine.workflow.worker.last_output_publications
        ));
        assert!(!Rc::ptr_eq(
            &authorized.queue,
            &variant.worker.last_output_publications
        ));
        let error = NativePublicationDestination::prepare(&variant, &foreign.workflow)
            .err()
            .expect(
                "identical metadata on another worker does not establish publication authority",
            );
        assert!(format!("{error:#}").contains("did not author this workflow variant"));
        assert!(
            foreign
                .workflow
                .worker
                .last_output_publications
                .borrow()
                .is_empty()
        );
        Ok(())
    }
}
