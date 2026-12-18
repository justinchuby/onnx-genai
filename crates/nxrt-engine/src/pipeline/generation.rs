//! Autoregressive generation, executed by the workflow interpreter.
//!
//! A package that generates text declares a loop: a decoder step, a token
//! policy step, and an emit that publishes the selected token into the
//! package's `tokens` output. This module supplies the *executors* for the two
//! runtime-implemented steps and hands them to the interpreter. It does not own
//! a loop.
//!
//! That distinction is the whole point. The iteration bound, the liveness
//! predicate, the carried state, the emit gate and the stop are read from the
//! workflow by [`crate::pipeline::workflow`]'s `Loop` node, exactly as they are
//! for a composite pipeline. What a single-decoder package gets that a
//! composite one does not is a *faster executor for one declared step*: the
//! fused decode session, which owns paged KV, the device sampling fast paths
//! and the CUDA graph. It is selected because the component declares
//! `onnx-genai.autoregressive-decode` and this runtime registered an executor
//! for that contract — not because Rust inspected the package's shape.
//!
//! # What the executors own, and what they must not
//!
//! [`GenerationNodeHost`] advances exactly one node per call. Between the
//! decode node and the policy node it holds one thing: the forward pass's
//! outcome, which is that iteration's logits (or the token a device fast path
//! already selected). Everything else — how many iterations may run, whether
//! another one may, which value the emit publishes — belongs to the
//! interpreter.
//!
//! The decode node's `logits` output is deliberately *not* published into the
//! SSA environment. A fused session keeps them on device, and materializing
//! them on the host to satisfy a name nothing reads would undo the fast path it
//! exists for. [`validate_generation_workflow`] refuses at load if any step
//! other than a runtime-implemented one reads that value, so the omission is a
//! checked property of the package rather than an assumption about it.

use std::collections::{BTreeMap, HashSet};

use anyhow::Context as _;
use nxrt_metadata::decoder_workflow::{
    AUTOREGRESSIVE_DECODE_CONTRACT, CONTINUOUS_BATCH_CONTRACT, SPECULATIVE_BLOCK_CONTRACT,
    TOKEN_POLICY_CONTRACT,
};
use nxrt_metadata::{WorkflowSpec, WorkflowStep};
use nxrt_model_io::DataType;
use nxrt_model_io::Tokenizer;
use nxrt_model_io::Value;

use crate::config::{FinishReason, GenerateOptions, GenerateResult, GenerateTokenCallback};
use crate::decode_loop::{
    DecodeLoopBackend, DecodeLoopState, ForwardOutcome, finish_result, forward_step,
    reached_context_limit, select_and_commit_step,
};
use crate::logits::ProcessorChain;

use super::workflow::{WorkflowExecutionPlan, WorkflowNodeHost, WorkflowNodeRequest};
use super::{
    GenerationStopReason, PipelineGenerateRequest, StagedOutputObservation,
    ToolCallStagedOutputObserver, WorkflowRuntime,
};

/// The contracts a decode core implements for the interpreter.
///
/// One list, read both by the plan (which inputs the executors supply
/// themselves) and by the interpreter's node dispatch (which nodes to hand to
/// the host). A second copy of it could disagree with this one, and the symptom
/// would be a required input refused for a step that was never going to read
/// it.
pub(crate) const DECODE_CORE_CONTRACTS: &[&str] =
    &[AUTOREGRESSIVE_DECODE_CONTRACT, TOKEN_POLICY_CONTRACT];

/// The contract a row-major batch executor implements.
pub(crate) const CONTINUOUS_BATCH_CONTRACTS: &[&str] = &[CONTINUOUS_BATCH_CONTRACT];

/// The contract a propose-verify-accept executor implements.
pub(crate) const SPECULATIVE_BLOCK_CONTRACTS: &[&str] = &[SPECULATIVE_BLOCK_CONTRACT];

/// Every hosted iteration algorithm a declared generation body may select.
/// Valid auxiliary-compute nodes run through the generic component executor.
///
/// One list, so a body naming a step this build has no executor for is refused
/// with the contract's own name rather than reaching the interpreter and
/// failing as an unimplemented node mid-generation.
const ITERATION_CONTRACTS: &[&str] = &[
    AUTOREGRESSIVE_DECODE_CONTRACT,
    TOKEN_POLICY_CONTRACT,
    CONTINUOUS_BATCH_CONTRACT,
    SPECULATIVE_BLOCK_CONTRACT,
];

/// Refuse a generation workflow this runtime cannot execute as declared.
///
/// Checking at load is what makes the declared document load-bearing: a package
/// whose loop says something the runtime would silently override fails here,
/// naming the field, rather than producing tokens that are the wrong tokens for
/// the workflow as written.
pub(crate) fn validate_generation_workflow(workflow: &WorkflowSpec) -> anyhow::Result<()> {
    let (body, continue_when, max_iterations, termination, carried) = workflow
        .steps
        .iter()
        .find_map(|step| match step {
            WorkflowStep::Loop {
                steps,
                continue_when,
                max_iterations,
                termination,
                carried,
                ..
            } => Some((steps, continue_when, max_iterations, termination, carried)),
            _ => None,
        })
        .context(
            "the workflow declares no loop; an autoregressive decoder's token stream is a loop \
             by construction",
        )?;

    anyhow::ensure!(
        *termination == nxrt_metadata::WorkflowLoopTermination::GenerationEos,
        "this workflow's loop declares termination '{termination:?}', but the runtime's token \
         policy ends generation; a predicate-terminated loop states its stop condition in the \
         graph and is executed by the interpreter's own predicate instead"
    );

    // The bound must be the request's, because the token policy bounds by the
    // request. A bound the runtime cannot see is a bound it would ignore.
    let bound = workflow.inputs.get(max_iterations).with_context(|| {
        format!(
            "this workflow's loop is bounded by '{max_iterations}', which it does not declare as \
             an input; the runtime bounds generation by the request's max_new_tokens and cannot \
             honour a bound it cannot see"
        )
    })?;
    anyhow::ensure!(
        matches!(
            &bound.role,
            nxrt_metadata::SemanticInputRole::Runtime { role, .. }
                if *role == nxrt_metadata::RuntimeInputRole::MaxIterations
                    || *role == nxrt_metadata::RuntimeInputRole::MaxOutputTokens
        ),
        "this workflow's loop is bounded by '{max_iterations}', which declares no max_iterations \
         role; the runtime would bound it by the request instead, silently ignoring the \
         package's own bound"
    );

    let serving = workflow.serving.as_ref().context(
        "this workflow declares a generation loop but no serving contract, so nothing names the \
         cell its liveness predicate reads",
    )?;
    anyhow::ensure!(
        continue_when == &serving.active,
        "this workflow's loop continues while '{continue_when}', but its serving contract names \
         '{}' as the active cell; the runtime's token policy writes the serving cell, so a \
         different predicate would never be updated",
        serving.active
    );
    let active_seed = workflow
        .state
        .get(&serving.active)
        .map_or(serving.active.as_str(), |state| state.initializer.as_str());
    anyhow::ensure!(
        workflow.inputs.contains_key(active_seed),
        "this workflow's serving active value '{}' resolves to initializer '{active_seed}', which \
         is not a workflow input; generation admission must know the initial active request rows \
         before setup executes",
        serving.active
    );
    for carry in carried {
        anyhow::ensure!(
            workflow.state.contains_key(&carry.cell),
            "this workflow's loop carries '{}', which it does not declare as state",
            carry.cell
        );
    }

    let mut decode_nodes = 0usize;
    let mut policy_nodes = 0usize;
    let mut batch_nodes = 0usize;
    let mut block_nodes = 0usize;
    let mut emits_tokens = false;
    for step in body {
        match step {
            WorkflowStep::Invoke { component, .. } => {
                let declaration = workflow.components.get(component).with_context(|| {
                    format!("the loop invokes undeclared component '{component}'")
                })?;
                let contract = declaration.contract.as_ref().map(|c| c.id.as_str());
                match contract {
                    Some(AUTOREGRESSIVE_DECODE_CONTRACT) => decode_nodes += 1,
                    Some(TOKEN_POLICY_CONTRACT) => policy_nodes += 1,
                    Some(CONTINUOUS_BATCH_CONTRACT) => batch_nodes += 1,
                    Some(SPECULATIVE_BLOCK_CONTRACT) => block_nodes += 1,
                    Some(nxrt_metadata::execution_semantics::AUXILIARY_COMPUTE_CONTRACT) => {
                        nxrt_metadata::execution_semantics::auxiliary_compute_contract(workflow,component,declaration)
                            .map_err(anyhow::Error::msg)?
                            .with_context(||format!("component '{component}' has no resolved auxiliary-compute purpose; declare its exact non-decoder contract"))?;
                        // This is real generic Native/ORT component work, not
                        // another logical decoder or token-selection step.
                        // Do not add it to ITERATION/DECODE_CORE_CONTRACTS.
                    }
                    Some(other) => anyhow::bail!(
                        "the generation loop invokes component '{component}' with contract \
                         '{other}', which no registered executor implements"
                    ),
                    None => anyhow::bail!(
                        "component '{component}' runs inside the generation loop but declares no \
                         contract, so this runtime cannot tell what step it is being asked to run"
                    ),
                }
            }
            WorkflowStep::Emit { output, .. } => {
                anyhow::ensure!(
                    workflow.outputs.contains_key(output),
                    "the loop emits into '{output}', which the workflow does not declare as an \
                     output"
                );
                emits_tokens |= output == nxrt_metadata::decoder_workflow::TOKENS_OUTPUT;
            }
            other => anyhow::bail!(
                "the generation loop body may only invoke components and emit; found {other:?}"
            ),
        }
    }
    validate_iteration_body(decode_nodes, policy_nodes, batch_nodes, block_nodes)?;
    anyhow::ensure!(
        emits_tokens,
        "the generation loop never emits '{}', so it would decode without producing the token \
         stream the caller reads",
        nxrt_metadata::decoder_workflow::TOKENS_OUTPUT
    );

    validate_runtime_managed_values(workflow, body)?;
    Ok(())
}

/// Refuse a loop body that does not declare exactly one iteration algorithm.
///
/// The three bodies are alternatives, not a menu to mix: a body that declared a
/// row-major batch *and* a single-token policy would have two things selecting
/// and stopping in one iteration, and nothing could say which one the emit
/// published. Counting them here — rather than at each executor — is what lets
/// the interpreter dispatch on the contract without ever asking what kind of
/// package it holds.
fn validate_iteration_body(
    decode_nodes: usize,
    policy_nodes: usize,
    batch_nodes: usize,
    block_nodes: usize,
) -> anyhow::Result<()> {
    match (decode_nodes, policy_nodes, batch_nodes, block_nodes) {
        (1, 1, 0, 0) | (0, 0, 1, 0) | (0, 0, 0, 1) => Ok(()),
        (decode, policy, 0, 0) => {
            anyhow::ensure!(
                decode == 1,
                "the generation loop runs {decode} autoregressive-decode steps; the decode core \
                 executes exactly one forward pass per iteration"
            );
            anyhow::bail!(
                "the generation loop applies {policy} token policies, so nothing would select or \
                 stop exactly once per iteration"
            )
        }
        (decode, policy, batch, block) => anyhow::bail!(
            "the generation loop declares {} iteration steps ({decode} decode, {policy} policy, \
             {batch} continuous-batch, {block} speculative-block); a body declares exactly one \
             iteration algorithm, and the registered executors are {ITERATION_CONTRACTS:?}",
            decode + policy + batch + block
        ),
    }
}

/// Refuse a workflow that reads a value the decode executors keep internal.
///
/// The fused decode session's logits stay where it produced them — on device,
/// behind a captured graph — and the token policy consumes them without the
/// interpreter ever seeing a tensor. That is only sound while the *only* reader
/// of the decode node's outputs is another runtime-implemented step. A package
/// routing logits into an ONNX component (an in-graph sampler, a reward head)
/// is asking for a value nobody would produce, and it must say so at load
/// rather than fail mid-generation.
fn validate_runtime_managed_values(
    workflow: &WorkflowSpec,
    body: &[WorkflowStep],
) -> anyhow::Result<()> {
    let mut runtime_managed = HashSet::new();
    let state_plan = std::cell::OnceCell::new();
    for step in body {
        let WorkflowStep::Invoke {
            component, outputs, ..
        } = step
        else {
            continue;
        };
        let Some(declaration) = workflow.components.get(component) else {
            continue;
        };
        let is_decode = declaration
            .contract
            .as_ref()
            .is_some_and(|contract| contract.id == AUTOREGRESSIVE_DECODE_CONTRACT);
        if !is_decode {
            continue;
        }
        let state_plan =
            state_plan.get_or_init(|| nxrt_metadata::state_plan::resolve_state_plan(workflow));
        let runtime_cells: HashSet<&str> = state_plan
            .cells()
            .filter_map(|(_, cell)| {
                cell.readers
                    .iter()
                    .any(|reader| {
                        matches!(
                            reader,
                            nxrt_metadata::state_plan::StateReader::ComponentPort { .. }
                        )
                    })
                    .then_some(cell.source.binding.as_str())
            })
            .collect();
        for (port, value) in outputs {
            // State the runtime already manages (the KV service group) never
            // becomes an SSA value in the first place; only ordinary outputs
            // are at issue here.
            if runtime_cells.contains(value.as_str()) {
                continue;
            }
            let _ = port;
            runtime_managed.insert(value.clone());
        }
    }
    for step in body {
        let WorkflowStep::Invoke {
            component, inputs, ..
        } = step
        else {
            continue;
        };
        let Some(declaration) = workflow.components.get(component) else {
            continue;
        };
        let hosted = declaration
            .contract
            .as_ref()
            .is_some_and(|contract| ITERATION_CONTRACTS.contains(&contract.id.as_str()));
        if hosted {
            continue;
        }
        for value in inputs.values() {
            anyhow::ensure!(
                !runtime_managed.contains(value),
                "component '{component}' reads '{value}', which the autoregressive-decode \
                 executor keeps on the device it produced it on; a package that observes the \
                 decoder's scores must declare a component this runtime executes generically, \
                 not one bound to a runtime contract"
            );
        }
    }
    Ok(())
}

/// Package inputs the decode core's executors supply themselves.
///
/// A declared input read only by a step the runtime implements is that step's
/// business: the fused decode session builds its own attention mask and
/// position ids from the sequence it owns. Demanding the caller supply them
/// too would be asking for a second answer to a question the executor has
/// already answered — and the two could disagree.
///
/// Derived from what the workflow declares and which contracts the caller says
/// it implements. An input any generically executed component reads stays
/// required, so a composite package loses nothing.
pub(crate) fn host_supplied_inputs(workflow: &WorkflowSpec, hosted: &[&str]) -> HashSet<String> {
    let mut consumers: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut visit = |steps: &[WorkflowStep]| {
        for step in walk_steps(steps) {
            if let WorkflowStep::Invoke {
                component, inputs, ..
            } = step
            {
                let hosted_component = workflow
                    .components
                    .get(component)
                    .and_then(|declaration| declaration.contract.as_ref())
                    .is_some_and(|contract| hosted.contains(&contract.id.as_str()));
                for value in inputs.values() {
                    let Some((name, _)) = workflow.inputs.get_key_value(value) else {
                        continue;
                    };
                    let entry = consumers.entry(name.as_str()).or_default();
                    entry.0 += 1;
                    entry.1 += usize::from(hosted_component);
                }
            }
        }
    };
    visit(&workflow.steps);
    consumers
        .into_iter()
        .filter(|(_, (total, hosted))| *total > 0 && total == hosted)
        .map(|(name, _)| name.to_string())
        .collect()
}

/// Everything a decode core contributes to a generation beyond executing nodes.
///
/// The interpreter produces the token stream; a core that owns paged KV, a
/// sampler and a session knows things the interpreter cannot see — why it
/// stopped, how much of the prompt a shared prefix already held, the per-token
/// logprobs it captured while scoring. A package with no such core simply has
/// none of those, and says so, rather than having them fabricated.
pub(crate) trait GenerationCore: WorkflowNodeHost {
    /// Why this core ended generation, if it did.
    fn finish(&self) -> Option<FinishReason>;
    /// Prompt tokens served from an already-populated cache.
    fn prefix_cache_hit_len(&self) -> usize;
    /// Per-token logprobs, when the request asked for them.
    fn has_probability_reporting(&self) -> bool;
    fn publication_preparation(
        &self,
    ) -> Option<&std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>>;
    fn timings(&self) -> Option<crate::config::GenerationTimings>;
    /// The tokens this core committed, cross-checked against the emitted stream.
    fn committed_tokens(&self) -> &[crate::TokenId];
    /// Whether this core already delivered each token to the request callback.
    fn streams_tokens(&self) -> bool;
    /// A normal host-requested stop, including committed tool calls.
    fn host_stop_reason(&self) -> Option<GenerationStopReason>;
}

/// Everything one generation needs beyond its decode executor.
pub(crate) struct GenerationRequest<'a> {
    pub(crate) control: Option<&'a super::GenerationControl>,
    pub(crate) options: &'a GenerateOptions,
    pub(crate) chain: &'a ProcessorChain,
    pub(crate) tokenizer: &'a Tokenizer,
    pub(crate) max_context: Option<usize>,
}

/// The decode core, as node executors the interpreter drives.
///
/// Advances exactly one declared node per call and holds nothing about the
/// loop. That split is what lets the fused decode session — paged KV, device
/// sampling, captured graphs — be a *step inside* a workflow rather than a
/// second loop beside one.
pub(crate) struct GenerationNodeHost<'a, 'c, B: DecodeLoopBackend + ?Sized> {
    pub(crate) backend: &'a mut B,
    pub(crate) state: &'a mut DecodeLoopState,
    options: &'a GenerateOptions,
    chain: &'a ProcessorChain,
    tokenizer: &'a Tokenizer,
    max_context: Option<usize>,
    control: Option<&'a super::GenerationControl>,
    callback: Option<&'a mut GenerateTokenCallback<'c>>,
    staged_output_observer: Option<&'a mut ToolCallStagedOutputObserver>,
    /// Logits from this iteration's decode node, awaiting its policy node.
    pending_forward: Option<ForwardOutcome>,
    /// The stop the policy node reached, if any.
    finish: Option<FinishReason>,
    loop_stop: Option<GenerationStopReason>,
    /// Nodes this host executed, by contract. Proves — to a test, and to a
    /// reader — that the interpreter selected these executors from what the
    /// workflow declared rather than the drive calling them directly.
    executed: BTreeMap<&'static str, usize>,
}

impl<'a, 'c, B: DecodeLoopBackend + ?Sized> GenerationNodeHost<'a, 'c, B> {
    pub(crate) fn new(
        backend: &'a mut B,
        state: &'a mut DecodeLoopState,
        request: &GenerationRequest<'a>,
        callback: Option<&'a mut GenerateTokenCallback<'c>>,
    ) -> Self {
        Self::new_with_staged_output_observer(backend, state, request, callback, None)
    }

    pub(crate) fn new_with_staged_output_observer(
        backend: &'a mut B,
        state: &'a mut DecodeLoopState,
        request: &GenerationRequest<'a>,
        callback: Option<&'a mut GenerateTokenCallback<'c>>,
        staged_output_observer: Option<&'a mut ToolCallStagedOutputObserver>,
    ) -> Self {
        Self {
            backend,
            state,
            options: request.options,
            chain: request.chain,
            tokenizer: request.tokenizer,
            max_context: request.max_context,
            control: request.control,
            callback,
            staged_output_observer,
            pending_forward: None,
            finish: None,
            loop_stop: None,
            executed: BTreeMap::new(),
        }
    }

    /// The stop this core reached, if its policy node reached one.
    pub(crate) fn reached_finish(&self) -> Option<FinishReason> {
        self.finish.clone()
    }

    /// Whether execution can move to another scheduler turn without dropping
    /// decoder output that a later token-policy node still has to consume.
    pub(crate) fn can_suspend(&self) -> bool {
        self.pending_forward.is_none()
    }

    fn run_decode_node(&mut self, request: &WorkflowNodeRequest<'_>) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.pending_forward.is_none(),
            "the generation loop ran two decoder forward passes without applying its token \
             policy between them; the second pass's scores would replace the first's unread"
        );
        let uses_producer = self
            .backend
            .needs_workflow_inputs(request.inputs, request.values);
        let context_len = if uses_producer {
            self.backend
                .workflow_context_len(request.inputs, request.values)?
        } else {
            self.backend.context_len()
        };
        // Producer-backed inputs reveal their physical extent only here. The
        // effective generation bound is already resolved by the caller; reject
        // before decoder work, including a cached step that would fill it.
        if uses_producer
            && let Some(maximum) = self.max_context
            && context_len >= maximum
        {
            return Err(crate::ContextLimitError::ExceededPrompt {
                maximum,
                prompt_tokens: context_len,
            }
            .into());
        }
        let first_forward = !self.state.clock.has_finished_prompt();
        if first_forward && let Some(control) = self.control {
            control.report_prompt_progress(
                self.state
                    .clock
                    .initial_progress(context_len, self.state.prefix_cache_hit_len),
            )?;
        }
        struct ClearPrefillProgress<'a, B: DecodeLoopBackend + ?Sized>(&'a mut B, bool);
        impl<B: DecodeLoopBackend + ?Sized> Drop for ClearPrefillProgress<'_, B> {
            fn drop(&mut self) {
                if self.1 {
                    self.0.set_prefill_progress(None);
                }
            }
        }
        let progress_scope = first_forward
            .then_some(self.control)
            .flatten()
            .map(|control| {
                let initial = self
                    .state
                    .clock
                    .initial_progress(context_len, self.state.prefix_cache_hit_len);
                crate::decode_loop::PrefillProgressScope {
                    total: context_len,
                    cache: self.state.prefix_cache_hit_len,
                    base_processed: initial.processed,
                    base_elapsed: initial.elapsed,
                    started: std::time::Instant::now(),
                    control: control.clone(),
                }
            });
        let installed = progress_scope.is_some();
        if let Some(scope) = progress_scope {
            self.backend.set_prefill_progress(Some(scope));
        }
        let guard = ClearPrefillProgress(&mut *self.backend, installed);
        let forward_result = if uses_producer {
            let mut backend = WorkflowInputBackend {
                backend: guard.0,
                component: request.component,
                bindings: request.inputs,
                values: request.values,
                context_len,
            };
            // Device loops cannot reuse the previous producer's embeddings. The ordinary
            // logits path uses this exact invocation's inputs and canonical token policy.
            forward_step(&mut backend, self.state, self.options, self.chain)
        } else {
            forward_step(guard.0, self.state, self.options, self.chain)
        };
        drop(guard);
        self.pending_forward = Some(forward_result?);
        if let Some(control) = self.control {
            control.check(super::GenerationBoundary::AfterDecoderForward)?;
            if first_forward && let Some(sample) = self.state.clock.snapshot() {
                let total = sample.prompt_tokens + sample.cached_prompt_tokens;
                control.report_prompt_progress(super::PromptProgress {
                    total,
                    cache: sample.cached_prompt_tokens,
                    processed: total,
                    elapsed: sample.prompt_elapsed,
                })?;
            }
        }
        Ok(())
    }

    fn run_policy_node(&mut self, request: &mut WorkflowNodeRequest<'_>) -> anyhow::Result<()> {
        let forward = self.pending_forward.take().context(
            "the generation loop applied its token policy before any decoder forward pass \
             produced logits",
        )?;
        let wants_callback = self.callback.is_some();
        let mut committed_event = None;
        let mut capture = |event: crate::config::GenerateToken| {
            committed_event = Some(event);
            Ok(())
        };
        let (token, mut reason) = select_and_commit_step(
            self.backend,
            self.state,
            self.options,
            self.chain,
            self.tokenizer,
            forward,
            if wants_callback {
                Some(&mut capture)
            } else {
                None
            },
        )?;
        // The context bound is a stop like any other, decided by the policy that
        // just committed a token: the next iteration is the one that could not
        // fit. Expressing it here rather than as a branch around the loop is
        // what lets `continue_when` remain the single liveness predicate.
        if reason.is_none() && reached_context_limit(self.backend.context_len(), self.max_context) {
            reason = Some(FinishReason::Length);
            let tail = self.state.text_decoder.finish(self.tokenizer)?;
            if let Some(event) = committed_event.as_mut().filter(|_| !tail.is_empty()) {
                let bytes = event.text.len().checked_add(tail.len()).context(
                    "context-limit callback text length overflow; reduce the generated output size",
                )?;
                let mut text = crate::Utf8TextBuilder::new(
                    self.state.allocation_scope.clone(),
                    bytes,
                    crate::ProcessorAllocationRole::Output,
                );
                // Admit the complete replacement before copying either segment;
                // the prior event owner stays funded until replacement succeeds.
                let prepared = text.prepare_append(bytes)?;
                text.commit_append(prepared, event.text.as_str())?;
                text.append(&tail)?;
                event.text = text.freeze();
            }
            self.state.generated_text.push_str(&tail);
        }
        self.finish = reason.clone();
        if let Some(callback) = self.callback.as_deref_mut() {
            let mut event = committed_event.context("generation policy omitted its committed token event; repair the decode policy callback")?;
            event.finish_reason = reason.clone();
            callback(event)?;
        }
        self.publish_policy_outputs(request, token, reason.is_some())
    }

    /// Define the SSA values the policy node declares.
    ///
    /// The interpreter reads these and nothing else: `active` is the liveness
    /// predicate the loop tests, and the token is what the emit publishes. A
    /// policy that committed a token without defining them would leave the loop
    /// running on last iteration's answer.
    fn publish_policy_outputs(
        &self,
        request: &mut WorkflowNodeRequest<'_>,
        token: crate::TokenId,
        finished: bool,
    ) -> anyhow::Result<()> {
        for (port, value) in request.outputs.iter() {
            let tensor = match port.as_str() {
                "token" => Value::from_slice_i64(&[i64::from(token)], &[1, 1])?,
                "active" => bool_row(!finished)?,
                "done" => bool_row(finished)?,
                "accepted_len" => Value::from_slice_i64(&[1], &[1])?,
                // A static-cache package carries each row's logical cache
                // length; the executor that owns the cache is the only thing
                // that knows it.
                "cache_lengths" | "lengths" => Value::from_slice_i64(
                    &[i64::try_from(self.backend.context_len())
                        .context("cache length exceeds int64")?],
                    &[1],
                )?,
                other => anyhow::bail!(
                    "the token policy declares output port '{other}', which this runtime's \
                     policy executor does not produce"
                ),
            };
            request.values.insert(value.clone(), tensor);
        }
        Ok(())
    }
}

fn bool_row(value: bool) -> anyhow::Result<Value> {
    Value::from_raw_bytes(vec![u8::from(value)], &[1], DataType::Bool).map_err(Into::into)
}

/// One invocation owns its producer environment only until this actual forward completes.
struct WorkflowInputBackend<'a, B: ?Sized> {
    backend: &'a mut B,
    component: &'a str,
    bindings: &'a BTreeMap<String, String>,
    values: &'a super::PipelineTensors,
    context_len: usize,
}
impl<B: DecodeLoopBackend + ?Sized> DecodeLoopBackend for WorkflowInputBackend<'_, B> {
    fn context_len(&self) -> usize {
        self.context_len
    }
    fn processor_prompt_tokens(&self) -> &[crate::TokenId] {
        self.backend.processor_prompt_tokens()
    }
    fn next_logits(&mut self) -> anyhow::Result<crate::logits_batch::LogitsRow> {
        self.backend
            .next_logits_with_workflow_inputs(self.component, self.bindings, self.values)
    }
    fn commit_token(&mut self, token: crate::TokenId) -> anyhow::Result<()> {
        self.backend.commit_token(token)
    }
}

impl<B: DecodeLoopBackend + ?Sized> WorkflowNodeHost for GenerationNodeHost<'_, '_, B> {
    fn logprobs(&self) -> Option<Vec<crate::config::TokenLogprob>> {
        self.state.logprobs.clone()
    }

    fn generation_execution_coverage(&self) -> super::workflow::GenerationExecutionCoverage {
        super::workflow::GenerationExecutionCoverage::ExecutionSide
    }

    fn validate_generation_tokens(
        &self,
        output: &str,
        tokens: &[crate::TokenId],
    ) -> anyhow::Result<()> {
        assert_streams_agree(output, tokens, &self.state.generated_tokens)
    }

    fn hosted_contracts(&self) -> &'static [&'static str] {
        DECODE_CORE_CONTRACTS
    }

    fn observe_boundary(&mut self, boundary: super::GenerationBoundary) -> anyhow::Result<()> {
        if let Some(control) = self.control {
            control.check(boundary)?;
        }
        Ok(())
    }

    fn begin_turn(&mut self, _turn: &super::TurnTransaction) -> anyhow::Result<()> {
        if let Some(observer) = self.staged_output_observer.as_deref_mut() {
            observer.begin_turn();
        }
        Ok(())
    }

    fn generation_finish_reason(&self) -> Option<FinishReason> {
        self.finish.clone()
    }
    fn set_generation_finish_reason(&mut self, reason: FinishReason) {
        self.finish.get_or_insert(reason);
    }
    fn committed_tool_calls(&self) -> Vec<nxrt_metadata::ToolCall> {
        self.staged_output_observer
            .as_deref()
            .map_or_else(Vec::new, ToolCallStagedOutputObserver::committed_calls)
    }
    fn before_turn_commit(&mut self, _turn: &super::TurnTransaction) -> anyhow::Result<()> {
        // The enclosing decoder participant owns semantic commit. This inner
        // workflow pass only observes cancellation while its output is staged.
        self.observe_boundary(super::GenerationBoundary::BeforeWorkflowNode)?;
        let bounded = self
            .finish
            .as_ref()
            .is_some_and(FinishReason::permits_incomplete_channel);
        if let Some(observer) = self.staged_output_observer.as_deref_mut()
            && let StagedOutputObservation::TerminalComplete(calls) = observer
                .finish("semantic commit", self.finish.as_ref())
                .context("validate staged generated tool protocol before semantic commit")?
            && !bounded
        {
            self.loop_stop = Some(GenerationStopReason::ToolCallsReady(calls));
            self.finish = Some(FinishReason::ToolCalls);
        }
        Ok(())
    }

    fn turn_committed(&mut self, _outcome: super::TurnTransactionOutcome) {
        if let Some(observer) = self.staged_output_observer.as_deref_mut() {
            observer.commit_turn();
        }
    }

    fn turn_aborted(&mut self, _outcome: super::TurnTransactionOutcome) {
        if let Some(observer) = self.staged_output_observer.as_deref_mut() {
            observer.abort_turn();
        }
    }

    fn loop_host_outcome(&self) -> super::workflow::WorkflowLoopHostOutcome {
        self.loop_stop.clone().map_or(
            super::workflow::WorkflowLoopHostOutcome::Continue,
            super::workflow::WorkflowLoopHostOutcome::Stop,
        )
    }

    fn observe_staged_generation_tokens(
        &mut self,
        tokens: &[crate::TokenId],
    ) -> anyhow::Result<()> {
        let Some(observer) = self.staged_output_observer.as_deref_mut() else {
            return Ok(());
        };
        observer
            .observe_tokens(self.tokenizer, tokens)
            .context("observe staged generated output before output publication")?;
        Ok(())
    }

    fn execute_contract_node(
        &mut self,
        mut request: WorkflowNodeRequest<'_>,
    ) -> anyhow::Result<bool> {
        match request.contract {
            AUTOREGRESSIVE_DECODE_CONTRACT => {
                self.run_decode_node(&request)?;
                *self
                    .executed
                    .entry(AUTOREGRESSIVE_DECODE_CONTRACT)
                    .or_default() += 1;
                Ok(true)
            }
            TOKEN_POLICY_CONTRACT => {
                self.run_policy_node(&mut request)?;
                *self.executed.entry(TOKEN_POLICY_CONTRACT).or_default() += 1;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

impl<B: DecodeLoopBackend + ?Sized> GenerationCore for GenerationNodeHost<'_, '_, B> {
    fn finish(&self) -> Option<FinishReason> {
        self.reached_finish()
    }

    fn prefix_cache_hit_len(&self) -> usize {
        self.state.prefix_cache_hit_len
    }

    fn has_probability_reporting(&self) -> bool {
        self.state.logprobs.is_some()
    }
    fn publication_preparation(
        &self,
    ) -> Option<&std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>> {
        self.chain.publication_preparation()
    }

    fn committed_tokens(&self) -> &[crate::TokenId] {
        &self.state.generated_tokens
    }
    fn timings(&self) -> Option<crate::config::GenerationTimings> {
        self.state.clock.snapshot()
    }

    fn streams_tokens(&self) -> bool {
        self.callback.is_some()
    }

    fn host_stop_reason(&self) -> Option<GenerationStopReason> {
        self.loop_stop.clone()
    }
}

/// Generic workflows stop at loop-body boundaries; speculative drivers retain
/// only the accepted token prefix before recomputing state.
pub(super) enum OutputObservationMode {
    GenericLoop,
    AcceptedPrefix,
}

/// The logical text bound belongs to output controls independently of which
/// executor advances their canonical processor chain. Keep the same admission
/// and EOF rule for observed graph output and runtime-hosted selection.
#[derive(Debug, thiserror::Error)]
#[error(
    "generation output observer exceeds max_constraint_bytes={limit} at {current} bytes plus {additional}; shorten generated output or increase its explicit byte budget"
)]
pub(super) struct GenerationOutputTextBudgetExceeded {
    limit: usize,
    current: usize,
    additional: usize,
}

#[derive(Clone, Copy)]
pub(super) struct GenerationOutputTextBudget(usize);
impl GenerationOutputTextBudget {
    pub(super) fn for_controls(options: &GenerateOptions) -> Option<Self> {
        (options
            .max_prediction_time
            .is_some_and(|limit| !limit.is_zero())
            || options.minimum_indent > 0
            || options
                .stop_sequences
                .iter()
                .any(|stop| matches!(stop, crate::StopSequence::Text(text) if !text.is_empty())))
        .then_some(Self(options.max_constraint_bytes))
    }
    pub(super) fn check_append(self, before: usize, additional: usize) -> anyhow::Result<()> {
        if before
            .checked_add(additional)
            .is_none_or(|size| size > self.0)
        {
            return Err(GenerationOutputTextBudgetExceeded {
                limit: self.0,
                current: before,
                additional,
            }
            .into());
        }
        Ok(())
    }
}

pub(super) struct GenerationOutputObserver {
    chain: crate::logits::ProcessorChain,
    decoder: Option<crate::tokenization::TokenTextDecoder>,
    history: crate::processor_history::ProcessorHistory,
    step: usize,
    max_tokens: usize,
    text_budget: GenerationOutputTextBudget,
    stop_reason: Option<GenerationStopReason>,
}
impl GenerationOutputObserver {
    pub(super) fn new(
        options: &GenerateOptions,
        tokenizer: Option<&Tokenizer>,
        mode: OutputObservationMode,
        scope: crate::ProcessorAllocationScope,
        text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
    ) -> anyhow::Result<Option<Self>> {
        use crate::logits::{ProcessorChain, StopSequence};
        let text_budget = GenerationOutputTextBudget::for_controls(options);
        let token_stops = options
            .stop_sequences
            .iter()
            .any(|stop| matches!(stop, StopSequence::Tokens(tokens) if !tokens.is_empty()));
        if matches!(mode, OutputObservationMode::AcceptedPrefix)
            && text_budget.is_none()
            && !token_stops
        {
            return Ok(None);
        }
        let needs_text = text_budget.is_some();
        anyhow::ensure!(
            !needs_text || tokenizer.is_some(),
            "text stops, indentation and prediction time limits require the package tokenizer; declare one before requesting these controls"
        );
        let mut chain = ProcessorChain::new(scope.clone());
        chain.bind_text_execution(text_execution.clone())?;
        crate::processors::append_output_observers(&mut chain, options);
        let decoder = if needs_text {
            let tokenizer = tokenizer.context("text publication requires the package tokenizer")?;
            let prepared = crate::publication_decoder::PreparedPublicationDecoder::prepare(
                tokenizer,
                options,
                &scope,
                text_execution.clone(),
            )
            .map_err(crate::ProcessorConfigurationError::classify)?;
            let mut decoder = crate::tokenization::TokenTextDecoder::with_preserved_tokens(
                &options.effective_preserved_tokens(),
                &scope,
            );
            if let Some(prepared) = prepared {
                decoder.bind_preparation(prepared);
            }
            Some(decoder)
        } else {
            None
        };
        Ok(Some(Self {
            chain,
            decoder,
            history: crate::processor_history::ProcessorHistory::new(
                scope,
                options.max_new_tokens,
                options.max_constraint_bytes,
            ),
            step: 0,
            max_tokens: options.max_new_tokens,
            text_budget: GenerationOutputTextBudget(options.max_constraint_bytes),
            stop_reason: None,
        }))
    }
    fn append_text(&mut self, text: &str, options: &GenerateOptions) -> anyhow::Result<()> {
        self.text_budget
            .check_append(self.history.text().len(), text.len())?;
        self.history.append_text(text)?;
        if (self.stop_reason.is_none()
            || matches!(
                self.stop_reason,
                Some(GenerationStopReason::BudgetExhausted)
            ))
            && !self.history.tokens().is_empty()
        {
            let signal = self.chain.signal(&self.history.view(&[], self.step));
            self.stop_reason = if self
                .history
                .tokens()
                .last()
                .is_some_and(|token| options.terminates(*token))
            {
                Some(GenerationStopReason::EosCommitted)
            } else {
                signal
                    .map(|signal| match signal {
                        crate::logits::ProcessorSignal::IndentationLimit { .. } => {
                            GenerationStopReason::IndentationLimit
                        }
                        crate::logits::ProcessorSignal::PredictionTimeLimit => {
                            GenerationStopReason::PredictionTimeLimit
                        }
                        crate::logits::ProcessorSignal::StopSequence { index } => {
                            GenerationStopReason::StopSequence { index }
                        }
                    })
                    .or_else(|| {
                        (self.history.tokens().len() >= self.max_tokens)
                            .then_some(GenerationStopReason::BudgetExhausted)
                    })
            };
        }
        Ok(())
    }
    fn ensure_token_budget(&self, count: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.history
                .tokens()
                .len()
                .checked_add(count)
                .is_some_and(|size| size <= self.max_tokens),
            "generation output observer received more than max_new_tokens={}; increase the request budget to fit the workflow's atomic emitted unit, or repair its token emission budget",
            self.max_tokens
        );
        Ok(())
    }
    fn observe(
        &mut self,
        tokenizer: Option<&Tokenizer>,
        tokens: &[crate::TokenId],
        options: &GenerateOptions,
    ) -> anyhow::Result<()> {
        self.ensure_token_budget(tokens.len())?;
        for &token in tokens {
            self.history.append_tokens(&[token])?;
            let text = match self.decoder.as_mut() {
                Some(decoder) => decoder.step(
                    tokenizer.context(
                        "generation output text observation lost the admitted package tokenizer",
                    )?,
                    token,
                )?,
                None => String::new(),
            };
            self.append_text(&text, options)?;
            self.step += 1;
        }
        Ok(())
    }
    pub(super) fn stop_reason(&self) -> Option<&GenerationStopReason> {
        self.stop_reason.as_ref()
    }
    pub(super) fn observe_prefix(
        &mut self,
        tokenizer: Option<&Tokenizer>,
        tokens: &[crate::TokenId],
        options: &GenerateOptions,
    ) -> anyhow::Result<usize> {
        anyhow::ensure!(
            self.stop_reason.is_none(),
            "generation driver attempted to accept another token block after a normal output stop; repair the workflow's stop propagation before retrying"
        );
        for (index, &token) in tokens.iter().enumerate() {
            self.observe(tokenizer, std::slice::from_ref(&token), options)?;
            if self.stop_reason.is_some() {
                return Ok(index + 1);
            }
        }
        Ok(tokens.len())
    }
    pub(super) fn finish(
        &mut self,
        tokenizer: Option<&Tokenizer>,
        options: &GenerateOptions,
    ) -> anyhow::Result<()> {
        let text =
            match self.decoder.as_mut() {
                Some(decoder) => decoder.finish(tokenizer.context(
                    "generation output finalization lost the admitted package tokenizer",
                )?)?,
                None => String::new(),
            };
        self.append_text(&text, options)
    }
}

/// Observer-only host participating in generic workflow transaction and stop hooks.
struct StagedOutputObserverHost<'a> {
    tokenizer: Option<&'a Tokenizer>,
    observer: Option<&'a mut ToolCallStagedOutputObserver>,
    output: Option<(GenerationOutputObserver, GenerateOptions)>,
    finish_reason: Option<FinishReason>,
}
impl WorkflowNodeHost for StagedOutputObserverHost<'_> {
    fn hosted_contracts(&self) -> &'static [&'static str] {
        &[]
    }
    fn begin_turn(&mut self, _turn: &super::TurnTransaction) -> anyhow::Result<()> {
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.begin_turn();
        }
        Ok(())
    }
    fn generation_finish_reason(&self) -> Option<FinishReason> {
        self.finish_reason.clone().or_else(|| {
            self.output.as_ref().and_then(|(output, _)| {
                output
                    .stop_reason()
                    .map(GenerationStopReason::finish_reason)
            })
        })
    }
    fn set_generation_finish_reason(&mut self, reason: FinishReason) {
        self.finish_reason = Some(reason);
    }
    fn committed_tool_calls(&self) -> Vec<nxrt_metadata::ToolCall> {
        self.observer
            .as_deref()
            .map_or_else(Vec::new, ToolCallStagedOutputObserver::committed_calls)
    }
    fn before_turn_commit(&mut self, _turn: &super::TurnTransaction) -> anyhow::Result<()> {
        if let Some((output, options)) = self.output.as_mut() {
            output.finish(self.tokenizer, options)?;
            if let Some(reason) = output.stop_reason() {
                self.finish_reason = Some(reason.finish_reason());
            }
        }
        if let Some(observer) = self.observer.as_deref_mut() {
            observer
                .finish("semantic commit", self.finish_reason.as_ref())
                .context("validate staged generated tool protocol before semantic commit")?;
        }
        Ok(())
    }
    fn turn_committed(&mut self, _outcome: super::TurnTransactionOutcome) {
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.commit_turn();
        }
    }
    fn turn_aborted(&mut self, _outcome: super::TurnTransactionOutcome) {
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.abort_turn();
        }
    }
    fn loop_host_outcome(&self) -> super::workflow::WorkflowLoopHostOutcome {
        if let Some(reason) = self
            .finish_reason
            .as_ref()
            .filter(|reason| reason.permits_incomplete_channel())
        {
            return super::workflow::WorkflowLoopHostOutcome::Stop(match reason {
                FinishReason::Length => GenerationStopReason::ContextExhausted,
                _ => GenerationStopReason::BudgetExhausted,
            });
        }
        let reason = self
            .observer
            .as_deref()
            .and_then(|observer| observer.stop_reason())
            .or_else(|| {
                self.output
                    .as_ref()
                    .and_then(|(output, _)| output.stop_reason().cloned())
            });
        reason.map_or(
            super::workflow::WorkflowLoopHostOutcome::Continue,
            super::workflow::WorkflowLoopHostOutcome::Stop,
        )
    }
    fn observe_staged_generation_tokens(
        &mut self,
        tokens: &[crate::TokenId],
    ) -> anyhow::Result<()> {
        let observed = if let Some((output, options)) = self.output.as_mut() {
            // Every emit belongs to the same atomic body, including emits
            // following a stop. Refuse overflow before its publication.
            output.ensure_token_budget(tokens.len())?;
            if output.stop_reason().is_some() {
                0
            } else {
                output
                    .observe_prefix(self.tokenizer, tokens, options)
                    .context("observe staged output for normal generation stops")?
            }
        } else {
            tokens.len()
        };
        if let Some(observer) = self.observer.as_deref_mut() {
            observer
                .observe_tokens(
                    self.tokenizer
                        .context("tool-call output observation requires the package tokenizer")?,
                    &tokens[..observed],
                )
                .context("observe staged generated output before output publication")?;
        }
        Ok(())
    }
    fn execute_contract_node(&mut self, _request: WorkflowNodeRequest<'_>) -> anyhow::Result<bool> {
        Ok(false)
    }
}

/// A semantic workflow turn committed before transport delivery failed. The
/// token count is the actual committed output, never a turn-version estimate.
#[derive(Debug, thiserror::Error)]
#[error(
    "workflow output delivery failed after semantic commit for {committed_tokens} token(s); committed state remains durable and this partial delivery will not be replayed automatically: {source}"
)]
pub struct CommittedOutputDeliveryError {
    pub committed_tokens: usize,
    #[source]
    pub source: anyhow::Error,
}

/// Run a package's declared generation loop to completion.
///
/// The one drive. The loop bound, the liveness predicate, the carried state and
/// the emit that publishes the token stream are the workflow's, walked by the
/// interpreter. `core` supplies executors for the steps the package declares as
/// runtime contracts; a package that declares none — one whose sampler and
/// termination predicate are ONNX components — passes `None` and the same
/// interpreter runs every step from its artifact.
// Keep callback borrows independent of the request and prepared execution state.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_declared_generation(
    runtime: &WorkflowRuntime,
    tokenizer: Option<&Tokenizer>,
    request: PipelineGenerateRequest,
    mut core: Option<&mut dyn GenerationCore>,
    staged_output_observer: Option<&mut ToolCallStagedOutputObserver>,
    mut callback: Option<&mut GenerateTokenCallback<'_>>,
    scope: crate::ProcessorAllocationScope,
    text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
) -> anyhow::Result<GenerateResult> {
    if core.is_none() {
        let hostable = !super::token_policy::declared_policies(runtime.workflow_spec())?.is_empty();
        super::token_policy::require_hostable_controls(
            &request.request.options,
            hostable,
            crate::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
        )?;
        if hostable {
            let text_execution = text_execution.or_else(|| {
                request
                    .request
                    .options
                    .response_projection
                    .as_ref()
                    .and_then(|projection| projection.prepared())
                    .cloned()
            });
            let prepared = super::token_policy::prepare_interpreted_generation(
                runtime,
                tokenizer,
                request,
                scope,
                text_execution,
            )?;
            return super::token_policy::run_prepared_interpreted_generation(
                runtime,
                tokenizer,
                prepared,
                staged_output_observer,
                callback,
            );
        }
    }
    if core.as_deref().map_or(
        super::workflow::GenerationExecutionCoverage::Unknown,
        |core| core.generation_execution_coverage(),
    ) == super::workflow::GenerationExecutionCoverage::Unknown
    {
        // A graph-owned/constant generation stream has no canonical selected-
        // token lifecycle, even when all its ONNX helpers declare auxiliaries.
        crate::execution_metrics::uncovered_operation();
    }
    // Commit-only output is delivered to callbacks below, after the workflow
    // turn has committed. A disconnected or backpressured consumer is then a
    // delivery error only; it cannot retract state or output that belongs to a
    // successful semantic transaction.
    let hosted: &[&str] = match core.as_deref() {
        Some(core) => core.hosted_contracts(),
        None => &[],
    };
    if !request
        .request
        .options
        .effective_preserved_tokens()
        .is_empty()
        || request.request.options.response_projection.is_some()
    {
        request.request.options.validate_preserved_tokens(tokenizer.context("preserved_tokens requires a package tokenizer; declare one before preserving output tokens")?)?;
    }
    let contextual = tokenizer
        .map(crate::contextual_decoder::ContextualDecoderPlan::required)
        .transpose()?
        .unwrap_or(false);
    let output_options =
        (request.request.options.minimum_indent > 0 || contextual || text_execution.is_some())
            .then(|| request.request.options.clone());
    let preserved_tokens = request.request.options.effective_preserved_tokens();
    let output = if core.is_none() {
        GenerationOutputObserver::new(
            &request.request.options,
            tokenizer,
            OutputObservationMode::GenericLoop,
            scope.clone(),
            text_execution.clone(),
        )?
        .map(|output| (output, request.request.options.clone()))
    } else {
        None
    };
    let mut prepared_publication = core
        .as_deref()
        .and_then(GenerationCore::publication_preparation)
        .cloned()
        .or_else(|| {
            output
                .as_ref()
                .and_then(|(observer, _)| observer.decoder.as_ref())
                .and_then(crate::tokenization::TokenTextDecoder::publication_preparation)
                .cloned()
        });
    if prepared_publication.is_none()
        && let Some(tokenizer) = tokenizer
    {
        prepared_publication = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            tokenizer,
            &request.request.options,
            &scope,
            text_execution.clone(),
        )?;
    }
    let prepare_probability_text = core
        .as_deref()
        .is_some_and(GenerationCore::has_probability_reporting);
    let publication_options = request.request.options.clone();
    let project_channels = publication_options.response_projection.is_some();
    let mut plan = WorkflowExecutionPlan::new_hosted(runtime, request, hosted)?;
    plan.ensure_single_stream_generation()?;
    let output_name = runtime
        .workflow_spec()
        .outputs
        .iter()
        .find(|(_, output)| output.role == nxrt_metadata::WorkflowOutputRole::Tokens)
        .map(|(name, _)| name)
        .context("generation requires one package output with role: tokens")?;
    let mut prepared_token_ids = None;
    let mut prepared_text = None;
    let mut prepared_fragments = None;
    let mut prepared_channels = None;
    let mut prepared_channel_fragments = crate::ChannelTextFragments::default();
    let mut prepared_logprobs = None;
    let prepared_tool_calls;
    let replay_callbacks =
        callback.is_some() && !core.as_deref().is_some_and(GenerationCore::streams_tokens);
    let (outputs, host_stop_reason) = {
        anyhow::ensure!(
            core.is_none() || staged_output_observer.is_none(),
            "a decode core owns staged-output observation; a second observer host would duplicate \
             parser authority"
        );
        anyhow::ensure!(
            staged_output_observer.is_none() || tokenizer.is_some(),
            "tool-call output observation requires the package tokenizer; declare one before requesting tool output"
        );
        let mut observer_host =
            if core.is_none() && (staged_output_observer.is_some() || output.is_some()) {
                Some(StagedOutputObserverHost {
                    tokenizer,
                    observer: staged_output_observer,
                    output,
                    finish_reason: None,
                })
            } else {
                None
            };
        let mut host: Option<&mut dyn WorkflowNodeHost> = match core.as_deref_mut() {
            Some(core) => Some(core as &mut dyn WorkflowNodeHost),
            None => observer_host
                .as_mut()
                .map(|host| host as &mut dyn WorkflowNodeHost),
        };
        let (values, row_outputs) = plan.execute_retained_with_host_before_commit(
            &mut host,
            |values, row_outputs, ended_by_predicate, host| {
                let tokens = prepare_generation_token_output(runtime, values, row_outputs, &scope)?;
                if let Some(host) = host { host.validate_generation_tokens(output_name, &tokens)?; }
                let finish = host.and_then(WorkflowNodeHost::generation_finish_reason)
                    .or_else(|| match host.map(WorkflowNodeHost::loop_host_outcome) {
                        Some(super::workflow::WorkflowLoopHostOutcome::Stop(reason)) => Some(reason.finish_reason()), _=>None,
                    }).unwrap_or(if ended_by_predicate {FinishReason::EosToken} else {FinishReason::MaxTokens});

                prepared_text = Some(match tokenizer {
                    Some(tokenizer) => match output_options.as_ref() {
                        Some(options) => crate::canonical_decode_bound::generation_text(
                            tokenizer,
                            &tokens,
                            options,
                            crate::publication_decoder::PublicationContext {
                                scope: &scope,
                                prepared: prepared_publication.as_ref(),
                            },
                        )?,
                        None => crate::canonical_decode_bound::decode(
                            tokenizer,
                            &tokens,
                            &preserved_tokens,
                            &scope,
                            crate::ProcessorAllocationRole::Output,
                        )?
                        .into_text()?,
                    },
                    None => crate::Utf8Text::empty(),
                });
                if replay_callbacks || prepare_probability_text || project_channels {
                    prepared_fragments = Some(crate::canonical_decode_bound::fragments(
                        tokenizer,
                        tokens.clone(),
                        &preserved_tokens,
                        crate::publication_decoder::PublicationContext {
                            scope: &scope,
                            prepared: prepared_publication.as_ref(),
                        },
                    )?);
                }
                let records=host.and_then(WorkflowNodeHost::logprobs);
                anyhow::ensure!(!prepare_probability_text || records.is_some(),"probability reporting lost its request's numeric records before semantic commit; retain the actual selection host");
                prepared_logprobs=records.map(|entries|crate::GenerationLogprobs::prepare(entries,prepared_fragments.clone().unwrap_or_default(),&tokens)).transpose()?;
                if project_channels {
                    (prepared_channels,prepared_channel_fragments)=crate::text_publication::project_result(
                        &publication_options,tokens.len(),
                        prepared_fragments.as_ref().context("declared response requires admitted token-aligned raw fragments before commit")?,
                        prepared_text.as_ref().context("declared response requires admitted canonical raw text before commit")?.as_str(),&scope,&finish)?;
                }
                prepared_token_ids = Some(tokens);
                Ok(())
            },
        )?;
        prepared_tool_calls = host
            .as_deref()
            .map_or_else(Vec::new, WorkflowNodeHost::committed_tool_calls);
        let host_stop_reason = match host.as_deref().map(WorkflowNodeHost::loop_host_outcome) {
            Some(super::workflow::WorkflowLoopHostOutcome::Stop(reason)) => Some(reason),
            _ => None,
        };
        (
            runtime.package_outputs(values, row_outputs, Vec::new()),
            host_stop_reason,
        )
    };

    let rows = outputs.rows(output_name);
    anyhow::ensure!(
        rows.len() <= 1,
        "generation cannot flatten multi-row ragged output '{output_name}'; consume semantic row \
         streams with the tensor workflow API instead"
    );
    let token_ids = prepared_token_ids.context("generation committed without its pre-admitted token output owner; prepare token materialization before semantic commit")?;

    // The emitted stream and the core's committed history describe the same
    // generation. If they disagree, one is wrong and nothing outside can tell
    // which — so this refuses rather than picking one.
    if let Some(core) = core.as_deref() {
        assert_streams_agree(output_name, &token_ids, core.committed_tokens())?;
    }

    // Why the loop stopped, from whatever knows: a decode core that reached a
    // stop, or the interpreter's own record of whether the liveness predicate
    // ended the loop. Reporting `MaxTokens` unconditionally would tell a caller
    // that a workflow which ended at its own EOS ran out of budget, which is
    // the one thing a finish reason exists to distinguish.
    let stop_reason = core
        .as_deref()
        .and_then(GenerationCore::host_stop_reason)
        .or(host_stop_reason);
    let finish_reason = match stop_reason.as_ref() {
        Some(reason) => reason.finish_reason(),
        None => match core.as_deref().and_then(GenerationCore::finish) {
            Some(reason) => reason,
            None if runtime.last_generation_ended_by_predicate() => FinishReason::EosToken,
            None => FinishReason::MaxTokens,
        },
    };

    let text=prepared_text.context("generation committed without its pre-admitted text owner; prepare canonical output before semantic commit")?;

    // A core that scored each token already delivered it. Replaying the stream
    // here would double every token a server streamed.
    let logprobs = prepared_logprobs;
    let already_streamed = core.as_deref().is_some_and(GenerationCore::streams_tokens);
    if let (Some(callback), false) = (callback.as_mut(), already_streamed) {
        let pieces=prepared_fragments.as_ref().context("generation callback replay was not prepared before semantic commit; stage fragment owners in the retained-turn precommit boundary")?;
        for (index, (token_id, token_text)) in
            token_ids.iter().copied().zip(pieces.iter()).enumerate()
        {
            callback(crate::config::GenerateToken {
                channels: prepared_channel_fragments.get(index).cloned(),
                timings: None,
                logprob: logprobs
                    .as_ref()
                    .and_then(|values| values.get(index))
                    .cloned(),
                token_id,
                text: token_text.clone(),
                finish_reason: (index + 1 == token_ids.len()).then(|| finish_reason.clone()),
            })
            .map_err(|source| {
                anyhow::Error::new(CommittedOutputDeliveryError {
                    committed_tokens: token_ids.len(),
                    source: source.context(format!("callback failed at token {index}")),
                })
            })?;
        }
    }

    Ok(GenerateResult {
        channels: prepared_channels,
        channel_fragments: prepared_channel_fragments,
        timings: core.as_deref().and_then(GenerationCore::timings),
        retained_cache_tokens: 0,
        text_fragments: prepared_fragments.unwrap_or_default(),
        text,
        preserved_tokens,
        token_ids,
        finish_reason,
        tool_calls: prepared_tool_calls,
        // A package with no decode core has no prefix cache to have hit: the
        // interpreter recomputes every component from the request's own inputs.
        prefix_cache_hit_len: core
            .as_deref()
            .map_or(0, GenerationCore::prefix_cache_hit_len),
        // Logprobs are the scoring core's record. A package whose sampler is an
        // ONNX component never scored on the host, so it has none to report —
        // which is a fact about the package, not a missing feature.
        logprobs,
        budget_cap: None,
    })
}

/// Materialize exactly once while rollback remains possible. This owner is
/// carried through semantic commit into the returned result.
pub(super) fn prepare_generation_token_output(
    runtime: &WorkflowRuntime,
    values: &super::PipelineTensors,
    row_outputs: &std::collections::BTreeMap<String, Vec<String>>,
    scope: &crate::ProcessorAllocationScope,
) -> anyhow::Result<crate::TokenIds> {
    let output = runtime
        .workflow_spec()
        .outputs
        .iter()
        .find(|(_, output)| output.role == nxrt_metadata::WorkflowOutputRole::Tokens)
        .map(|(name, _)| name)
        .context("generation requires one package output with role: tokens")?;
    let mut rows = row_outputs
        .get(output)
        .into_iter()
        .flatten()
        .filter_map(|name| values.get(name));
    let first = rows.next();
    anyhow::ensure!(
        rows.next().is_none(),
        "generation cannot flatten multi-row ragged output '{output}'; consume semantic row streams with the tensor workflow API instead"
    );
    let value = values
        .get(output)
        .or(first)
        .with_context(|| format!("the workflow did not emit tokens output '{output}'"))?;
    crate::TokenIds::from_i64_value(
        scope.clone(),
        value,
        output,
        crate::ProcessorAllocationRole::Output,
    )
}

/// Generate through a decode core executing the package's declared loop.
///
/// The direct replacement for a hand-rolled token loop: the iteration bound,
/// the stop predicate and the emit come from the workflow, and `backend` is
/// the executor the interpreter routes the declared decode step to.
#[cfg(test)]
pub(crate) fn generate_with_decode_core<B: DecodeLoopBackend + ?Sized>(
    runtime: &WorkflowRuntime,
    backend: &mut B,
    state: &mut DecodeLoopState,
    prompt_tokens: &[crate::TokenId],
    request: GenerationRequest<'_>,
    callback: Option<&mut GenerateTokenCallback<'_>>,
) -> anyhow::Result<GenerateResult> {
    generate_with_decode_core_and_staged_observer(
        runtime,
        backend,
        state,
        prompt_tokens,
        request,
        None,
        callback,
        None,
    )
}

/// Generate through a decode core while a host observes staged token output.
///
/// Tool-aware callers receive their ordinary callback events only after the
/// enclosing transaction commits. The observer itself receives only provisional
/// output and never invokes that callback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_with_decode_core_and_staged_observer<B: DecodeLoopBackend + ?Sized>(
    runtime: &WorkflowRuntime,
    backend: &mut B,
    state: &mut DecodeLoopState,
    prompt_tokens: &[crate::TokenId],
    request: GenerationRequest<'_>,
    mut staged_output_observer: Option<&mut ToolCallStagedOutputObserver>,
    callback: Option<&mut GenerateTokenCallback<'_>>,
    pipeline_request: Option<PipelineGenerateRequest>,
) -> anyhow::Result<GenerateResult> {
    // A prompt that already fills the context cannot take a step. Refusing
    // before the plan binds anything keeps the refusal free of partial state.
    if reached_context_limit(backend.context_len(), request.max_context) {
        let tool_calls = if let Some(observer) = staged_output_observer.as_deref_mut() {
            observer
                .finish("context-limit boundary", Some(&FinishReason::Length))
                .context("validate generated tool protocol before returning")?;
            observer.committed_calls()
        } else {
            Vec::new()
        };
        let finish_reason = FinishReason::Length;
        let mut result = finish_result(
            request.tokenizer,
            &state.generated_tokens,
            finish_reason,
            state.prefix_cache_hit_len,
            state.logprobs.as_deref(),
            request.options,
            crate::publication_decoder::PublicationContext::from_chain(request.chain),
        )?;
        result.tool_calls = tool_calls;
        return Ok(result);
    }
    state.generated_tokens.reserve(
        request
            .options
            .max_new_tokens
            .saturating_sub(state.generated_tokens.len()),
    );
    if let Some(logprobs) = state.logprobs.as_mut() {
        logprobs.reserve(
            request
                .options
                .max_new_tokens
                .saturating_sub(logprobs.len()),
        );
    }
    let tokenizer = request.tokenizer;
    let pipeline_request = pipeline_request.unwrap_or_else(|| {
        PipelineGenerateRequest::new(crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(prompt_tokens.to_vec()),
            options: request.options.clone(),
        })
    });
    let allocation_scope = state.allocation_scope.clone();
    match staged_output_observer {
        Some(observer) => {
            let mut host = GenerationNodeHost::new_with_staged_output_observer(
                backend,
                state,
                &request,
                None,
                Some(observer),
            );
            run_declared_generation(
                runtime,
                Some(tokenizer),
                pipeline_request,
                Some(&mut host),
                None,
                callback,
                allocation_scope,
                request.chain.text_execution().cloned(),
            )
        }
        None => {
            let mut host = GenerationNodeHost::new(backend, state, &request, callback);
            run_declared_generation(
                runtime,
                Some(tokenizer),
                pipeline_request,
                Some(&mut host),
                None,
                None,
                allocation_scope,
                request.chain.text_execution().cloned(),
            )
        }
    }
}

/// The declared token stream and the generated one must be the same stream.
///
/// The workflow's `emit` is what publishes tokens to a caller reading the
/// package's output; the decode core's committed history is what the text and
/// logprobs are built from. Checking them against each other is what keeps the
/// emit load-bearing rather than decorative — an emit that silently dropped or
/// duplicated a token would otherwise be invisible.
pub(crate) fn verify_emitted_tokens(
    runtime: &WorkflowRuntime,
    cursor: &super::WorkflowGenerationCursor,
    committed: &[crate::TokenId],
) -> anyhow::Result<()> {
    let Some(value) = cursor.emitted_token_value(runtime)? else {
        return assert_streams_agree("tokens", &[], committed);
    };
    verify_token_value(value, committed)
}

fn verify_token_value(value: &Value, committed: &[crate::TokenId]) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.dtype() == DataType::Int64,
        "workflow token output has dtype {:?}; emit Int64 token IDs to match the decoder",
        value.dtype()
    );
    // Raw storage may be unaligned. Compare every position, including the
    // previously committed prefix, without materializing either token vector.
    let bytes = value.as_raw_bytes()?;
    let (tokens, _) = bytes.as_chunks::<8>();
    anyhow::ensure!(
        tokens.len() == committed.len(),
        "workflow emitted {} tokens but the decode core committed {}; emit exactly one token per committed position",
        tokens.len(),
        committed.len()
    );
    for (i, (word, &expected)) in tokens.iter().zip(committed).enumerate() {
        let token = u32::try_from(i64::from_ne_bytes(*word)).with_context(|| {
            format!(
                "the workflow emitted a token outside uint32 at position {i}; emit a valid token ID"
            )
        })?;
        anyhow::ensure!(
            token == expected,
            "workflow emitted token {token} at position {i} while the decode core committed {expected}; emit the selected token at each position"
        );
    }
    Ok(())
}

pub(super) fn assert_streams_agree(
    output: &str,
    emitted: &[crate::TokenId],
    committed: &[crate::TokenId],
) -> anyhow::Result<()> {
    anyhow::ensure!(
        emitted == committed,
        "the workflow emitted {emitted:?} into '{output}' while the decode core committed \
         {committed:?}; the declared token stream and the generated one must be the same stream"
    );
    Ok(())
}

/// Package inputs that exist only to seed state a hosted service owns.
///
/// When every `ComponentPort` reader of a `state_service` cell is executed by a
/// hosted contract in `hosted`, that host owns the cell's backing buffer (the
/// paged KV cache, the fused session's captured workspace). Leaving its
/// unconsumed initializer unbound avoids inventing a buffer the host replaces
/// and avoids failing on a growing cache whose seed declares rank without an
/// initial extent.
///
/// Conversely, when any `ComponentPort` reader executes generically (including
/// when `hosted` is empty), the generic interpreter invokes that component
/// directly and MUST materialize declared literal/default initializers so the
/// loop seeds the cell before the first iteration.
pub(crate) fn runtime_managed_seeds(workflow: &WorkflowSpec, hosted: &[&str]) -> HashSet<String> {
    if hosted.is_empty() {
        return HashSet::new();
    }
    let mut consumed = HashSet::new();
    for step in walk_steps(&workflow.steps) {
        if let WorkflowStep::Invoke { inputs, .. } = step {
            consumed.extend(inputs.values().cloned());
        }
    }
    let mut seeds: HashSet<String> = HashSet::new();
    let mut non_hosted_seeds: HashSet<String> = HashSet::new();
    for (_, cell) in nxrt_metadata::state_plan::resolve_state_plan(workflow).cells() {
        let mut has_component_port = false;
        let mut all_ports_hosted = true;
        for reader in &cell.readers {
            if let nxrt_metadata::state_plan::StateReader::ComponentPort { component, .. } = reader
            {
                has_component_port = true;
                let component_hosted = workflow
                    .components
                    .get(component)
                    .and_then(|declaration| declaration.contract.as_ref())
                    .is_some_and(|contract| hosted.contains(&contract.id.as_str()));
                if !component_hosted {
                    all_ports_hosted = false;
                }
            }
        }
        if has_component_port && all_ports_hosted {
            seeds.insert(cell.source.binding.clone());
        } else {
            non_hosted_seeds.insert(cell.source.binding.clone());
        }
    }
    seeds
        .into_iter()
        .filter(|seed| {
            workflow.inputs.contains_key(seed)
                && !consumed.contains(seed)
                && !non_hosted_seeds.contains(seed)
        })
        .collect()
}

/// Which serving-service control signal a workflow value carries.
///
/// The three roles the serving contract names are not free parameters of a
/// request: a row that has just been admitted is live, is not finished, and has
/// had nothing accepted for it yet. Naming them as an enum is what lets the
/// seed be derived from the *role* rather than from any property of the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ServingControl {
    Active,
    Done,
    AcceptedLen,
}

impl ServingControl {
    /// The value this control holds for a newly admitted row.
    ///
    /// Expressed as the literal a package would have declared for it, so the
    /// derived seed goes through the same materialization — and the same
    /// symbolic-extent rebinding — as a declared default.
    pub(crate) fn admission_seed(self) -> nxrt_metadata::LiteralValue {
        use nxrt_metadata::{LiteralValue, ScalarValue};
        match self {
            Self::Active => LiteralValue::Scalar(ScalarValue::Bool(true)),
            Self::Done => LiteralValue::Scalar(ScalarValue::Bool(false)),
            Self::AcceptedLen => LiteralValue::Scalar(ScalarValue::Integer(0)),
        }
    }
}

/// Package inputs that exist only to seed the serving service's own controls.
///
/// `pipeline.workflow.serving.{active,done,accepted_len}` is the package
/// declaring that the *runtime* owns those three signals: the token policy
/// writes them, the loop's `continue_when` reads them, and the batch service
/// permutes them when it compacts. A caller has nothing to say about them —
/// asking an application whether the row it just submitted is already `done` is
/// asking for a second answer to a question the serving service has already
/// answered, and the two could disagree.
///
/// So a serving control that resolves to a workflow input is seeded here from
/// its declared role rather than demanded of the request. Nothing is invented:
/// a caller-supplied value still wins, a package-declared default still wins
/// over this, and an input the serving contract does not name is untouched and
/// stays exactly as required as it was.
///
/// The name a serving role carries is either a workflow input directly or a
/// state cell whose `initializer` is one — the canonical decoder emitter
/// declares cells, a composite package binds the inputs straight through — so
/// both spellings resolve to the same seed.
pub(crate) fn serving_control_seeds(workflow: &WorkflowSpec) -> BTreeMap<String, ServingControl> {
    let Some(serving) = workflow.serving.as_ref() else {
        return BTreeMap::new();
    };
    [
        (Some(&serving.active), ServingControl::Active),
        (Some(&serving.done), ServingControl::Done),
        (serving.accepted_len.as_ref(), ServingControl::AcceptedLen),
    ]
    .into_iter()
    .filter_map(|(value, role)| Some((value?, role)))
    .filter_map(|(value, role)| {
        let seed = match workflow.state.get(value) {
            Some(cell) => cell.initializer.as_str(),
            None => value.as_str(),
        };
        workflow
            .inputs
            .contains_key(seed)
            .then(|| (seed.to_string(), role))
    })
    .collect()
}

/// A hosted interpreter over a canonical decoder workflow, for unit tests.
///
/// The loop a unit test drives must be a *declared* loop, or the test proves
/// nothing about what a package gets. Building it from the same emitter a real
/// minimal decoder goes through keeps these cases on the production path
/// instead of a bespoke shape that could diverge from it.
/// Cells any loop carries, at any nesting depth.
///
/// The metadata crate computes this for its own validator but keeps it
/// crate-private, so this fixture reads the same field rather than assuming the
/// canonical decoder puts its loop at the top level.
#[cfg(test)]
fn loop_carried_cell_names(
    steps: &[nxrt_metadata::WorkflowStep],
) -> std::collections::BTreeSet<String> {
    use nxrt_metadata::WorkflowStep;
    fn walk(step: &WorkflowStep, cells: &mut std::collections::BTreeSet<String>) {
        match step {
            WorkflowStep::Sequence { steps } => steps.iter().for_each(|step| walk(step, cells)),
            WorkflowStep::Loop {
                setup,
                steps,
                carried,
                ..
            } => {
                cells.extend(carried.iter().map(|carry| carry.cell.clone()));
                setup.iter().for_each(|step| walk(step, cells));
                steps.iter().for_each(|step| walk(step, cells));
            }
            WorkflowStep::Branch { cases, default, .. } => {
                cases.values().for_each(|step| walk(step, cells));
                if let Some(default) = default {
                    walk(default, cells);
                }
            }
            _ => {}
        }
    }
    let mut cells = std::collections::BTreeSet::new();
    steps.iter().for_each(|step| walk(step, &mut cells));
    cells
}

#[cfg(test)]
pub(crate) fn test_decoder_runtime() -> anyhow::Result<WorkflowRuntime> {
    test_decoder_runtime_inner(TestSessionShape::Stateless)
}

/// The same canonical decoder, declaring the conversation it carries.
///
/// [`test_decoder_runtime`] builds a package whose state is all
/// `scope: invocation` — correctly, because a bare decoder restarts from its
/// own prompt every turn. `Engine::create_session` refuses exactly that
/// package, so a test about *session* behaviour cannot use it and must not
/// paper over the refusal: the refusal is the feature.
///
/// Promoting the loop-carried cells to `scope: session` is the smallest
/// difference that makes the package session-capable, and it is the shape a
/// real multi-turn decoder declares — the cells the loop already threads from
/// one iteration to the next are the ones a session threads from one turn to
/// the next. Nothing else about the workflow changes, so a session test and a
/// stateless test still differ in one declared property rather than in two
/// unrelated fixtures.
#[cfg(all(test, feature = "native-backend"))]
pub(crate) fn test_session_decoder_runtime() -> anyhow::Result<WorkflowRuntime> {
    test_decoder_runtime_inner(TestSessionShape::LoopCarriedSession)
}

/// A package whose session carries the conversation as a **prompt prefix**.
///
/// The two fixtures above cover a package with no session state and one whose
/// session state is loop-carried. Neither can express the third shape, and it
/// is the one the scheduler charges for: a cell the workflow never reads,
/// holding every token the session has seen, which the *request binding*
/// prepends to each new turn's prompt. That is what makes turn N of a
/// conversation cost turn N's prompt plus everything before it, and it is the
/// only declaration `session_prepended_prompt_len` reads.
///
/// Loop-carried session state cannot substitute. `classify_session_state`
/// reports one carrier per cell and reaches `PromptContinuation` first, but the
/// validator refuses a cell that declares both -- "the lease and an SSA carry
/// are two answers about the same value" -- so the continuation has to be its
/// own cell, unread by any step. The doc on `SessionContinuation` names that as
/// the intended shape rather than an oversight: a conversation the request
/// binding carries has no reader inside the workflow.
#[cfg(all(test, feature = "native-backend"))]
pub(crate) fn test_conversation_decoder_runtime() -> anyhow::Result<WorkflowRuntime> {
    test_decoder_runtime_inner(TestSessionShape::PromptPrefixConversation)
}

/// Which of the three declarable session shapes a test fixture should build.
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TestSessionShape {
    /// All state invocation-scoped: every turn restarts.
    Stateless,
    /// The cells the loop threads are session-scoped, so turns continue.
    LoopCarriedSession,
    /// A session-scoped cell the workflow never reads, prepended to each turn's
    /// prompt by the request binding.
    PromptPrefixConversation,
}

#[cfg(test)]
fn test_decoder_runtime_inner(shape: TestSessionShape) -> anyhow::Result<WorkflowRuntime> {
    let abi = nxrt_metadata::DecoderAbi {
        token_input: Some("input_ids".to_string()),
        logits_output: Some("logits".to_string()),
        kv_inputs: Some(vec!["past.key".to_string(), "past.value".to_string()]),
        kv_outputs: Some(vec!["present.key".to_string(), "present.value".to_string()]),
        ..nxrt_metadata::DecoderAbi::default()
    };
    let mut workflow = nxrt_metadata::decoder_workflow::decoder_workflow(
        &abi,
        nxrt_metadata::ComponentImplementation::Onnx {
            artifact: "model.onnx".into(),
        },
        &nxrt_metadata::decoder_workflow::DecoderFacts::default(),
    )
    .map_err(|error| {
        anyhow::anyhow!("a minimal decoder is expressible as a workflow: {error:?}")
    })?;
    if shape == TestSessionShape::PromptPrefixConversation {
        // Every constraint below is one the validator enforces on a
        // continuation, asserted here by construction rather than discovered as
        // a validation failure with no explanation attached. `conversation` is
        // deliberately absent from every step: a cell the request binding
        // carries has no reader, and declaring both a lease and an SSA carry is
        // refused outright.
        const CONVERSATION_CELL: &str = "conversation";
        let tokens = workflow
            .inputs
            .iter()
            .find(|(_, input)| {
                matches!(
                    &input.role,
                    nxrt_metadata::SemanticInputRole::Runtime { role, .. }
                        if *role == nxrt_metadata::RuntimeInputRole::PromptTokens
                )
            })
            .map(|(name, _)| name.clone())
            .context("the canonical decoder workflow declares a prompt_tokens input")?;
        let bound = workflow
            .state
            .values()
            .find_map(|cell| match &cell.recurrence {
                nxrt_metadata::ShapeRecurrence::Bounded { max, .. }
                | nxrt_metadata::ShapeRecurrence::Growing { max, .. }
                    if workflow.inputs.contains_key(max) =>
                {
                    Some(max.clone())
                }
                _ => None,
            })
            .context(
                "a continuation's growth bound must name a declared workflow input, and this \
                 fixture reuses the one the canonical decoder already declares",
            )?;
        let contract = workflow
            .inputs
            .get(&tokens)
            .map(|input| input.contract.clone())
            .context("the prompt_tokens input declares a contract")?;
        anyhow::ensure!(
            !loop_carried_cell_names(&workflow.steps).contains(CONVERSATION_CELL),
            "a continuation cell must not also be loop-carried; the validator refuses a cell \
             that declares both, so this fixture would fail to build rather than test anything"
        );
        workflow.state.insert(
            CONVERSATION_CELL.to_string(),
            nxrt_metadata::WorkflowStateCell {
                // Tokens accumulate on the final axis, which is the axis the
                // recurrence has to name for a rank-2 contract.
                recurrence: nxrt_metadata::ShapeRecurrence::Bounded {
                    axis: contract.rank().saturating_sub(1),
                    max: bound,
                },
                contract,
                class: nxrt_metadata::WorkflowStateClass::Semantic,
                scope: nxrt_metadata::WorkflowStateScope::Session,
                initializer: tokens.clone(),
                management: nxrt_metadata::StateManagement::Runtime,
                release_boundary: Some(nxrt_metadata::StateReleaseBoundary::Session),
                service_group: None,
                session: Some(nxrt_metadata::SessionLeaseContract {
                    policy: nxrt_metadata::SessionMutationPolicy::Exclusive,
                    continuation: Some(nxrt_metadata::SessionContinuation::PromptPrefix {
                        prompt_input: tokens,
                        tokens_output: nxrt_metadata::decoder_workflow::TOKENS_OUTPUT.to_string(),
                    }),
                }),
            },
        );
        let facts = nxrt_metadata::classify_session_state(&workflow);
        anyhow::ensure!(
            facts.prompt_continuation() == Some(CONVERSATION_CELL),
            "the promoted cell must be the one `session_prepended_prompt_len` reads, or this \
             fixture pins a carry the scheduler never charges for"
        );
    }
    if shape == TestSessionShape::LoopCarriedSession {
        let carried = loop_carried_cell_names(&workflow.steps);
        anyhow::ensure!(
            !carried.is_empty(),
            "the canonical decoder workflow is expected to carry state through its loop; \
             promoting nothing would produce a package that still declares no session state \
             and this fixture would silently build the stateless one"
        );
        let mut promoted = 0usize;
        for (cell, state) in workflow.state.iter_mut() {
            if carried.contains(cell) {
                state.scope = nxrt_metadata::WorkflowStateScope::Session;
                promoted += 1;
            }
        }
        anyhow::ensure!(
            promoted > 0,
            "no declared state cell matched a loop carry, so this fixture would be \
             indistinguishable from the stateless one"
        );
        anyhow::ensure!(
            crate::pipeline::workflow_carries_session_state(&workflow),
            "the promoted workflow must satisfy the same predicate `create_session` reads, \
             or this fixture proves nothing about sessions"
        );
    }
    if shape != TestSessionShape::Stateless {
        // `validate_generation_workflow` below is the engine's own loop
        // validator, not the document validator, and nothing had ever asked
        // these fixtures whether they are packages a real loader would accept.
        // They were not: every session test in this crate was asserting
        // runtime behaviour over a document shape `validate_pipeline_spec`
        // refuses. A fixture that cannot be loaded is a weak premise for a
        // test about what happens once it is.
        nxrt_metadata::validate_pipeline_spec(&nxrt_metadata::PipelineSpec {
            additional_workflows: Default::default(),
            workflow: workflow.clone(),
        })
        .map_err(|error| anyhow::anyhow!("the fixture package must validate: {error:?}"))?;
    }
    validate_generation_workflow(&workflow)?;
    let directory = nxrt_model_io::PipelineModelDirectory {
        root: std::path::PathBuf::from("."),
        metadata_path: None,
        spec: nxrt_metadata::PipelineSpec {
            additional_workflows: Default::default(),
            workflow: workflow.clone(),
        },
        adapters: None,
        metadata: None,
        preprocessing: None,
        model_paths: BTreeMap::new(),
        tokenizer_assets: nxrt_model_io::PipelineTokenizerAssets {
            shared: None,
            per_component: BTreeMap::new(),
        },
    };
    WorkflowRuntime::hosted(
        std::path::PathBuf::from("."),
        workflow,
        crate::EngineDecodeBackend::Ort,
        crate::MemoryStrategyPlan::unknown(0, None, "hosted test interpreter"),
        nxrt_ort::PipelineModels::hosted(
            directory,
            nxrt_ort::SessionOptions::default(),
            // This fixture delegates token selection to the runtime. Supply
            // the real vocabulary before admission, exactly as a loaded
            // hostable package must; its intentionally missing KV producer
            // still exercises execution failure and scheduler refunds.
            Some(nxrt_model_io::Tokenizer::from_file(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
            )?),
        ),
        None,
        crate::ProcessorAllocationScope::standalone(16 * 1024 * 1024),
    )
}

/// Every declared step, including the ones nested inside control flow.
///
/// A one-level walk misses `Branch` cases and loops within loops. For the
/// consumer analyses above that is not cosmetic: an input a nested step reads
/// would be classified as unconsumed, and an unconsumed runtime-managed seed is
/// skipped at binding — so the pass fails mid-run with "references unavailable
/// value" for a package that is perfectly well formed.
fn walk_steps(steps: &[WorkflowStep]) -> Vec<&WorkflowStep> {
    fn collect<'s>(steps: &'s [WorkflowStep], into: &mut Vec<&'s WorkflowStep>) {
        for step in steps {
            into.push(step);
            match step {
                WorkflowStep::Sequence { steps } => {
                    collect(steps, into);
                }
                WorkflowStep::Loop { setup, steps, .. } => {
                    collect(setup, into);
                    collect(steps, into);
                }
                WorkflowStep::Branch { cases, default, .. } => {
                    for case in cases.values() {
                        collect(std::slice::from_ref(case), into);
                    }
                    if let Some(default) = default {
                        collect(std::slice::from_ref(default.as_ref()), into);
                    }
                }
                _ => {}
            }
        }
    }
    let mut collected = Vec::new();
    collect(steps, &mut collected);
    collected
}

#[cfg(test)]
#[test]
fn token_verification_checks_the_full_stream_without_truncating_ids() -> anyhow::Result<()> {
    let ids = [0, u32::MAX, 9];
    let value = Value::from_slice_i64(&ids.map(i64::from), &[1, 3])?;
    verify_token_value(&value, &ids)?;
    assert!(verify_token_value(&value, &[1, u32::MAX, 9]).is_err());
    assert!(verify_token_value(&value, &ids[..2]).is_err());
    for invalid in [-1, i64::from(u32::MAX) + 1] {
        let value = Value::from_slice_i64(&[invalid], &[1])?;
        assert!(verify_token_value(&value, &[invalid as u32]).is_err());
    }
    assert!(verify_token_value(&Value::from_slice_f32(&[0.0], &[1])?, &[0]).is_err());
    verify_token_value(&Value::from_slice_i64(&[], &[0])?, &[])
}

#[cfg(test)]
mod publication_clock_tests {
    use super::*;
    #[test]
    fn output_observer_retains_actual_request_clock_over_default_and_finishes_canonical_text()
    -> anyhow::Result<()> {
        let tokenizer = crate::publication_decoder::test_budget_regex_tokenizer()?;
        let options = GenerateOptions {
            max_new_tokens: 512,
            max_constraint_bytes: 4096,
            stop_sequences: vec![crate::logits::StopSequence::Text("unreachable-stop".into())],
            ..Default::default()
        };
        let scope = crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024);
        let mut observer = GenerationOutputObserver::new(
            &options,
            Some(&tokenizer),
            OutputObservationMode::GenericLoop,
            scope,
            None,
        )?
        .unwrap();
        let ids: Vec<_> = (0..options.max_new_tokens)
            .map(|index| (index % 2) as u32)
            .collect();
        for &id in &ids {
            observer.observe(Some(&tokenizer), &[id], &options)?;
        }
        observer.finish(Some(&tokenizer), &options)?;
        let original = upstream_tokenizers::Tokenizer::from_bytes(
            tokenizer.inner().to_string(false)?.as_bytes(),
        )
        .map_err(anyhow::Error::from_boxed)?;
        assert_eq!(
            observer.history.text(),
            original
                .decode(&ids, true)
                .map_err(anyhow::Error::from_boxed)?
        );
        assert_eq!(observer.history.tokens().len(), ids.len());
        Ok(())
    }
}

#[cfg(test)]
mod hosted_input_tests {
    use super::*;
    use crate::logits_batch::LogitsRow;
    struct ProducerBackend {
        seen: Vec<f32>,
    }
    impl DecodeLoopBackend for ProducerBackend {
        fn context_len(&self) -> usize {
            1
        }
        fn processor_prompt_tokens(&self) -> &[crate::TokenId] {
            &[1]
        }
        fn next_logits(&mut self) -> anyhow::Result<LogitsRow> {
            anyhow::bail!("a producer invocation must not use the token-only forward")
        }
        fn greedy_fastpath_supported(&self) -> bool {
            true
        }
        fn next_token_greedy(&mut self) -> anyhow::Result<crate::TokenId> {
            anyhow::bail!("a producer invocation must not use stale greedy inputs")
        }
        fn commit_token(&mut self, _: crate::TokenId) -> anyhow::Result<()> {
            Ok(())
        }
        fn next_logits_with_workflow_inputs(
            &mut self,
            _: &str,
            bindings: &BTreeMap<String, String>,
            values: &super::super::PipelineTensors,
        ) -> anyhow::Result<LogitsRow> {
            let source = bindings
                .get("inputs_embeds")
                .and_then(|key| values.get(key))
                .context("required embedding producer is unavailable")?;
            self.seen.extend_from_slice(source.as_slice_f32()?);
            anyhow::bail!("observed actual producer values")
        }
    }
    #[test]
    fn hosted_input_forward_uses_current_values_and_never_stale_greedy() {
        let mut backend = ProducerBackend { seen: Vec::new() };
        let bindings = BTreeMap::from([("inputs_embeds".to_owned(), "producer".to_owned())]);
        let mut values = super::super::PipelineTensors::new();
        {
            let mut invocation = WorkflowInputBackend {
                backend: &mut backend,
                component: "decoder",
                bindings: &bindings,
                values: &values,
                context_len: 1,
            };
            assert!(!invocation.greedy_fastpath_supported());
            assert!(!invocation.sampled_fastpath_supported());
            assert!(
                format!(
                    "{:#}",
                    invocation
                        .next_logits()
                        .expect_err("missing producer must fail")
                )
                .contains("unavailable")
            );
        }
        for value in [2.0_f32, 7.0] {
            values.insert(
                "producer".to_owned(),
                Value::from_slice_f32(&[value], &[1]).unwrap(),
            );
            let mut invocation = WorkflowInputBackend {
                backend: &mut backend,
                component: "decoder",
                bindings: &bindings,
                values: &values,
                context_len: 1,
            };
            assert!(
                format!(
                    "{:#}",
                    invocation
                        .next_logits()
                        .expect_err("probe stops after reading real values")
                )
                .contains("observed actual producer")
            );
        }
        assert_eq!(backend.seen, [2.0, 7.0]);
    }
}

#[cfg(test)]
mod generic_auxiliary_contract_tests {
    use super::*;
    use nxrt_metadata::{
        ComponentContract, ComponentImplementation, DecoderAbi, EquivalenceClass, PortRole,
        ScalarValue,
    };
    fn workflow() -> WorkflowSpec {
        let abi = DecoderAbi {
            token_input: Some("input_ids".into()),
            logits_output: Some("logits".into()),
            kv_inputs: Some(vec!["past.key".into(), "past.value".into()]),
            kv_outputs: Some(vec!["present.key".into(), "present.value".into()]),
            ..Default::default()
        };
        let mut workflow = nxrt_metadata::decoder_workflow::decoder_workflow(
            &abi,
            ComponentImplementation::Graph,
            &Default::default(),
        )
        .unwrap();
        let mut helper =
            workflow.components[nxrt_metadata::decoder_workflow::DECODER_COMPONENT].clone();
        helper.ports.inputs.clear();
        helper.ports.outputs.clear();
        helper.ports.roles.clear();
        helper.contract = Some(ComponentContract {
            id: nxrt_metadata::execution_semantics::AUXILIARY_COMPUTE_CONTRACT.into(),
            version: nxrt_metadata::extensions::AUXILIARY_COMPUTE_V1
                .version
                .into(),
            equivalence: EquivalenceClass::Semantic,
            bindings: BTreeMap::new(),
            parameters: BTreeMap::from([(
                "purpose".into(),
                ScalarValue::String("input_preparation".into()),
            )]),
        });
        workflow.components.insert("helper".into(), helper);
        body(&mut workflow).insert(
            0,
            WorkflowStep::Invoke {
                component: "helper".into(),
                inputs: BTreeMap::new(),
                outputs: BTreeMap::new(),
                state_groups: Default::default(),
            },
        );
        workflow
    }
    fn body(workflow: &mut WorkflowSpec) -> &mut Vec<WorkflowStep> {
        workflow
            .steps
            .iter_mut()
            .find_map(|step| match step {
                WorkflowStep::Loop { steps, .. } => Some(steps),
                _ => None,
            })
            .unwrap()
    }
    #[test]
    fn generation_accepts_only_canonical_generic_auxiliary_without_an_extra_decoder() {
        let mut workflow = workflow();
        assert!(
            !DECODE_CORE_CONTRACTS
                .contains(&nxrt_metadata::execution_semantics::AUXILIARY_COMPUTE_CONTRACT)
        );
        assert!(
            !ITERATION_CONTRACTS
                .contains(&nxrt_metadata::execution_semantics::AUXILIARY_COMPUTE_CONTRACT)
        );
        for purpose in [
            "input_preparation",
            "feature_encoding",
            "state_initialization",
        ] {
            workflow
                .components
                .get_mut("helper")
                .unwrap()
                .contract
                .as_mut()
                .unwrap()
                .parameters
                .insert("purpose".into(), ScalarValue::String(purpose.into()));
            validate_generation_workflow(&workflow).unwrap();
        }
        for (key, value) in [
            ("version", "999"),
            ("purpose", "guess"),
            ("id", "unknown.contract"),
        ] {
            let mut bad = workflow.clone();
            let contract = bad
                .components
                .get_mut("helper")
                .unwrap()
                .contract
                .as_mut()
                .unwrap();
            match key {
                "version" => contract.version = value.into(),
                "id" => contract.id = value.into(),
                _ => {
                    contract
                        .parameters
                        .insert(key.into(), ScalarValue::String(value.into()));
                }
            }
            assert!(
                validate_generation_workflow(&bad).is_err(),
                "{key} must refuse"
            );
        }
        let mut bad = workflow.clone();
        bad.components.get_mut("helper").unwrap().implementation =
            ComponentImplementation::Adapter {
                abi: "onnx-genai.image-preprocess".into(),
                version: "2".into(),
                artifact: None,
            };
        assert!(validate_generation_workflow(&bad).is_err());
        validate_generation_workflow(&workflow).unwrap();
    }
    #[test]
    fn generation_auxiliary_cannot_claim_causal_state_logits_or_read_hosted_scores() {
        let workflow = workflow();
        let decoder = nxrt_metadata::decoder_workflow::DECODER_COMPONENT;
        let mut causal = workflow.clone();
        let group = causal
            .serving
            .as_mut()
            .unwrap()
            .state_service
            .groups
            .values_mut()
            .find(|g| g.ports.contains_key(decoder))
            .unwrap();
        let ports = group.ports[decoder].clone();
        group.ports.insert("helper".into(), ports);
        assert!(
            validate_generation_workflow(&causal)
                .err()
                .unwrap()
                .to_string()
                .contains("causal decoder state")
        );
        let mut logits = workflow.clone();
        let contract = logits.components[decoder].ports.outputs["logits"].clone();
        let helper = logits.components.get_mut("helper").unwrap();
        helper
            .ports
            .outputs
            .insert("scores".into(), contract.clone());
        helper.ports.roles.insert("scores".into(), PortRole::Logits);
        assert!(
            validate_generation_workflow(&logits)
                .err()
                .unwrap()
                .to_string()
                .contains("logits producer")
        );
        let mut reader = workflow.clone();
        let score = body(&mut reader)
            .iter()
            .find_map(|step| match step {
                WorkflowStep::Invoke {
                    component, outputs, ..
                } if component == decoder => outputs.get("logits").cloned(),
                _ => None,
            })
            .unwrap();
        reader
            .components
            .get_mut("helper")
            .unwrap()
            .ports
            .inputs
            .insert("x".into(), contract);
        let step = body(&mut reader).remove(0);
        let WorkflowStep::Invoke {
            component, outputs, ..
        } = step
        else {
            panic!("helper invoke")
        };
        body(&mut reader).insert(
            1,
            WorkflowStep::Invoke {
                component,
                inputs: BTreeMap::from([("x".into(), score)]),
                outputs,
                state_groups: Default::default(),
            },
        );
        assert!(
            validate_generation_workflow(&reader)
                .err()
                .unwrap()
                .to_string()
                .contains("keeps on the device")
        );
        validate_generation_workflow(&workflow).unwrap();
    }
}

#[cfg(test)]
mod canonical_sequence_execution_tests {
    use super::*;
    use crate::logits_batch::LogitsRow;
    struct ObservedInputs {
        seen: Vec<Vec<i64>>,
        context: usize,
        vocabulary: usize,
    }
    impl DecodeLoopBackend for ObservedInputs {
        fn context_len(&self) -> usize {
            self.context
        }
        fn processor_prompt_tokens(&self) -> &[crate::TokenId] {
            &[2, 3, 4]
        }
        fn next_logits(&mut self) -> anyhow::Result<LogitsRow> {
            anyhow::bail!(
                "test must observe the actual interpreter invocation, not a token-only bypass"
            )
        }
        fn commit_token(&mut self, _: crate::TokenId) -> anyhow::Result<()> {
            Ok(())
        }
        fn needs_workflow_inputs(
            &self,
            _: &BTreeMap<String, String>,
            _: &super::super::PipelineTensors,
        ) -> bool {
            true
        }
        fn workflow_context_len(
            &self,
            bindings: &BTreeMap<String, String>,
            values: &super::super::PipelineTensors,
        ) -> anyhow::Result<usize> {
            let count = values
                .get(&bindings["input_ids"])
                .context("actual sequence binding unavailable")?
                .to_vec_i64()?
                .len();
            self.context
                .checked_add(count)
                .context("test logical context overflow")
        }
        fn next_logits_with_workflow_inputs(
            &mut self,
            _: &str,
            bindings: &BTreeMap<String, String>,
            values: &super::super::PipelineTensors,
        ) -> anyhow::Result<LogitsRow> {
            let ids = values
                .get(&bindings["input_ids"])
                .context("carried token sequence is not materialized")?
                .to_vec_i64()?;
            self.context += ids.len();
            self.seen.push(ids);
            let mut logits = vec![-10.; self.vocabulary];
            logits[1] = 10.;
            Ok(LogitsRow::from_host_row(logits))
        }
    }
    fn workflow() -> WorkflowSpec {
        nxrt_metadata::decoder_workflow::decoder_workflow(
            &nxrt_metadata::DecoderAbi {
                token_input: Some("input_ids".into()),
                logits_output: Some("logits".into()),
                ..Default::default()
            },
            nxrt_metadata::ComponentImplementation::Graph,
            &Default::default(),
        )
        .unwrap()
    }
    fn run(workflow: WorkflowSpec) -> anyhow::Result<Vec<Vec<i64>>> {
        let tokenizer = Tokenizer::from_file(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        )?;
        let vocabulary = tokenizer.inner().get_vocab_size(true);
        assert!(vocabulary > 4);
        validate_generation_workflow(&workflow)?;
        let directory = nxrt_model_io::PipelineModelDirectory {
            root: ".".into(),
            metadata_path: None,
            spec: nxrt_metadata::PipelineSpec {
                workflow: workflow.clone(),
                additional_workflows: Default::default(),
            },
            adapters: None,
            metadata: None,
            preprocessing: None,
            model_paths: BTreeMap::new(),
            tokenizer_assets: nxrt_model_io::PipelineTokenizerAssets {
                shared: None,
                per_component: BTreeMap::new(),
            },
        };
        let scope = crate::ProcessorAllocationScope::standalone(16 * 1024 * 1024);
        let runtime = WorkflowRuntime::hosted(
            ".".into(),
            workflow,
            crate::EngineDecodeBackend::Native,
            crate::MemoryStrategyPlan::unknown(0, None, "actual canonical interpreter carry test"),
            nxrt_ort::PipelineModels::hosted(
                directory,
                nxrt_ort::SessionOptions::default(),
                Some(tokenizer.clone()),
            ),
            None,
            scope.clone(),
        )?;
        let options = GenerateOptions {
            max_new_tokens: 3,
            greedy: true,
            stop_on_eos: false,
            ..Default::default()
        };
        let chain = ProcessorChain::new(scope.clone());
        let mut state = DecodeLoopState::new(0, None, None, scope);
        let mut backend = ObservedInputs {
            seen: Vec::new(),
            context: 0,
            vocabulary,
        };
        let result = generate_with_decode_core(
            &runtime,
            &mut backend,
            &mut state,
            &[2, 3, 4],
            GenerationRequest {
                control: None,
                options: &options,
                chain: &chain,
                tokenizer: &tokenizer,
                max_context: Some(32),
            },
            None,
        )?;
        assert_eq!(result.token_ids, [1, 1, 1]);
        assert_eq!(backend.seen.len(), 3);
        Ok(backend.seen)
    }
    #[test]
    fn actual_canonical_interpreter_prefills_prompt_then_consumes_single_selected_tokens() {
        let correct = workflow();
        let observed = run(correct.clone()).unwrap();
        assert_eq!(observed, [vec![2, 3, 4], vec![1], vec![1]]);
        // Executable counterfactual: restoring the old request binding must
        // really replay the original prompt, not merely alter a static map.
        let mut stale = correct;
        let initial = stale.state["sequence"].initializer.clone();
        let WorkflowStep::Loop { steps, .. } = &mut stale.steps[0] else {
            panic!("canonical loop")
        };
        let WorkflowStep::Invoke { inputs, .. } = &mut steps[0] else {
            panic!("decoder step")
        };
        inputs.insert("input_ids".into(), initial);
        let replayed = run(stale).unwrap();
        assert_eq!(replayed, [vec![2, 3, 4], vec![2, 3, 4], vec![2, 3, 4]]);
        assert_ne!(replayed, observed);
    }
}
