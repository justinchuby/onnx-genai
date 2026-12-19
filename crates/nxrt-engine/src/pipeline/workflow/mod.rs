//! Universal typed workflow interpreter.
use nxrt_ort::OrtValueExt as _;

use std::collections::BTreeMap;

use super::output::OutputPublicationJournal;
use super::runtime_state::{GraphCaptureId, PassId};
use super::turn_transaction::{
    TurnAbortReason, TurnPublicationMode, TurnStateBaseline, TurnTransaction,
};
use super::*;
use crate::decode::clone_value;
use nxrt_metadata::{StateAliasing, StatePortAccess};
use nxrt_ort::{IoBinding, Session};
#[path = "../streaming_audio.rs"]
mod streaming_audio;

type ResolvedComponentInvocation<'a> = (
    &'a str,
    &'a nxrt_metadata::WorkflowComponent,
    std::borrow::Cow<'a, std::collections::BTreeMap<String, String>>,
    std::borrow::Cow<'a, std::collections::BTreeMap<String, String>>,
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

mod device_bridge;
mod execution;
mod fast_index;
use device_bridge::*;
pub(crate) use device_bridge::{
    ComponentBindingKey, ComponentOutputKey, SessionLeaseGuard, StableComponentBinding,
    WorkflowPerformanceCounters, WorkflowRunTelemetry, compile_device_bridge_components,
    supports_workflow_adapter, workflow_prompt_continuation,
};
pub use device_bridge::{
    WorkflowExecutionPlan, WorkflowPerformanceDiagnostic, workflow_carries_session_state,
};
pub(crate) use execution::WorkflowNodeRequest;
use execution::{
    ControlledWorkflowHost, abort_workflow_turn, publish_pending_provisional_publications,
    publish_terminal_transaction_outcome, publish_terminal_transaction_outcome_to_host,
};
pub(crate) use fast_index::{
    EMPTY_SYMBOL_SET, WorkflowFastIndex, analyze_loop, upsert_tensor_value,
};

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
        // SAFETY: the value is a completed output on the resolved device.
        unsafe { super::device_transfer::materialize_cuda_on_host(value, device_id) }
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
            // SAFETY: the native component has published this output on its
            // owning device. The owner remains live through the download.
            unsafe { super::device_transfer::materialize_cuda_on_host(value, device_id) }
                .with_context(|| {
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
            self.plan.workflow.storage_policy == nxrt_metadata::WorkflowStoragePolicy::PrivateHost,
            "private tensor workflow invocation requires pipeline.workflow.storage_policy: private_host; declare its actual storage capability before loading"
        );
        anyhow::ensure!(
            self.plan.workflow.state.is_empty() && self.plan.workflow.effects.is_empty(),
            "private tensor workflow execution requires no state cells or external effects; author a stateless head workflow"
        );
        #[cfg(feature = "native-backend")]
        if self.plan.decode_backend == EngineDecodeBackend::Native {
            fn collect(
                steps: &[nxrt_metadata::WorkflowStep],
                names: &mut std::collections::BTreeSet<String>,
            ) {
                use nxrt_metadata::WorkflowStep;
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
        contract: &nxrt_metadata::TensorContract,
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
        contract: &nxrt_metadata::TensorContract,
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
        if engine.plan.workflow.storage_policy == nxrt_metadata::WorkflowStoragePolicy::PrivateHost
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
        let runtime_managed_seeds = super::generation::runtime_managed_seeds(workflow, hosted);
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
                == nxrt_metadata::WorkflowStoragePolicy::PrivateHost,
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
        let _pass_span = nxrt_ort::profile::Span::new("workflow.pass");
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
            nxrt_metadata::WorkflowPublicationMode::ProvisionalRevisions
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
        let session_state = nxrt_metadata::classify_session_state(workflow);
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
                    nxrt_metadata::SessionStateCarrier::LoopCarry => {
                        carried_values.insert(session_state_value_name(cell), value);
                    }
                    nxrt_metadata::SessionStateCarrier::StateServiceGroup => {
                        for reader in &resolved.readers {
                            if let nxrt_metadata::state_plan::StateReader::ComponentPort {
                                binding,
                                ..
                            } = reader
                            {
                                carried_values.insert(binding.clone(), clone_value(&value)?);
                            }
                        }
                    }
                    nxrt_metadata::SessionStateCarrier::PromptContinuation => {}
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
                    nxrt_metadata::state_plan::StateFinalWriter::Continuation {
                        output, ..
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
                    nxrt_metadata::state_plan::StateFinalWriter::Writer(writer) => {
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
                    let nxrt_metadata::state_plan::StateFinalWriter::Writer(writer) =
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
                nxrt_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT,
                nxrt_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT,
                nxrt_metadata::decoder_workflow::CONTINUOUS_BATCH_CONTRACT,
                nxrt_metadata::decoder_workflow::SPECULATIVE_BLOCK_CONTRACT,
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
    fn committed_tool_calls(&self) -> Vec<nxrt_metadata::ToolCall> {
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
