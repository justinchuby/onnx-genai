//! Per-pass logical decoder receipts, independent of output publication.
//!
//! A physical invocation creates a receipt for its actual logits SSA outputs.
//! Selection consumes that receipt once. Aliases share an owner, never a
//! thread-local binding; abort and unused-value destruction flush real work.
use std::collections::BTreeMap;

use crate::execution_metrics::{self, ExecutionClass, RateStepObservation};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StepIdentity(u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetRowProof {
    Unproven,
    DecoderLogits,
}

#[derive(Clone)]
pub(crate) struct CausalStepReceipt {
    identity: StepIdentity,
    rate: RateStepObservation,
    context: usize,
    target_row: TargetRowProof,
}

/// Full logical history follows the actual state value that a successful
/// decoder produced. Valid cache/window lengths are not this unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HistoryOrigin {
    Empty,
    DecoderStep(StepIdentity),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LogicalContextReceipt {
    origin: HistoryOrigin,
    length: usize,
}

#[derive(Default)]
enum GenerationPassOutcome {
    #[default]
    Aborted,
    Committed,
}

#[derive(Default)]
pub(crate) struct WorkflowExecutionObservation {
    #[cfg(feature = "workflow-test-support")]
    pub(crate) test_observer: Option<crate::test_support::WorkflowProviderTestObserver>,
    next_identity: u64,
    selection_started: bool,
    last_selected_context: Option<usize>,
    pending_positions: usize,
    receipts: BTreeMap<String, CausalStepReceipt>,
    contexts: BTreeMap<String, LogicalContextReceipt>,
    coverage: Option<execution_metrics::WorkflowCoverageObservation>,
    covered_selection: bool,
    uncovered_selection: bool,
    outcome: GenerationPassOutcome,
}

/// The semantic facts were resolved before execution; the clock starts only
/// where the selected provider really executes, after any input conversion.
pub(crate) struct PreparedWorkflowForward {
    pub(crate) tokens: usize,
    pub(crate) context: usize,
    pub(crate) rows: usize,
    class: ExecutionClass,
    receipt: CausalStepReceipt,
    #[cfg(feature = "workflow-test-support")]
    test: Option<(
        crate::test_support::WorkflowProviderTestObserver,
        crate::test_support::WorkflowProviderTestExecution,
    )>,
}

impl PreparedWorkflowForward {
    pub(crate) fn enter(&self) -> WorkflowForwardBinding {
        WorkflowForwardBinding {
            _phase: execution_metrics::phase(self.class),
            _rate: self.receipt.rate.enter(),
        }
    }

    pub(crate) fn start(&self) -> execution_metrics::ForwardObservation {
        execution_metrics::ForwardObservation::new(
            execution_metrics::ExecutedTokens(self.tokens),
            execution_metrics::SequenceLength(self.context),
            execution_metrics::ForwardRows(self.rows),
        )
    }
}

pub(crate) struct WorkflowForwardBinding {
    _phase: execution_metrics::PhaseObservation,
    _rate: execution_metrics::RateStepBinding,
}

impl WorkflowExecutionObservation {
    pub(crate) fn require_generation_chain(&mut self) {
        self.coverage
            .get_or_insert_with(execution_metrics::WorkflowCoverageObservation::capture);
    }

    pub(crate) fn mark_committed(&mut self) {
        self.outcome = GenerationPassOutcome::Committed;
    }

    pub(crate) fn uncovered_selection(&mut self) {
        self.uncovered_selection = true;
    }

    fn prepare(
        &mut self,
        tokens: usize,
        context: usize,
        rows: usize,
    ) -> anyhow::Result<PreparedWorkflowForward> {
        let identity = StepIdentity(self.next_identity);
        self.next_identity = self.next_identity.checked_add(1).ok_or_else(|| {
            anyhow::anyhow!("workflow execution receipt identity exhausted; end this execution pass before starting another decoder invocation")
        })?;
        Ok(PreparedWorkflowForward {
            tokens,
            context,
            rows,
            class: if !self.selection_started {
                ExecutionClass::Prompt
            } else {
                ExecutionClass::Generation
            },
            #[cfg(feature = "workflow-test-support")]
            test: None,
            receipt: CausalStepReceipt {
                identity,
                rate: execution_metrics::rate_step(),
                context,
                target_row: TargetRowProof::Unproven,
            },
        })
    }

    pub(crate) fn publish_provider_outputs(
        &mut self,
        observation: &ProviderObservation,
        declaration: &onnx_genai_metadata::WorkflowComponent,
        outputs: &BTreeMap<String, String>,
        workflow: &onnx_genai_metadata::WorkflowSpec,
        component: &str,
    ) {
        let (receipt, auxiliary) = match observation {
            ProviderObservation::Decoder(forward) => (Some(&forward.receipt), false),
            ProviderObservation::Auxiliary { receipt, .. } => (receipt.as_ref(), true),
            ProviderObservation::Unknown => (None, false),
        };
        if let Some(receipt) = receipt {
            for (port, output) in outputs {
                if auxiliary
                    || declaration.ports.roles.get(port).is_some_and(|role| {
                        matches!(
                            role,
                            onnx_genai_metadata::PortRole::Logits
                                | onnx_genai_metadata::PortRole::HiddenStates
                        )
                    })
                {
                    let mut output_receipt = receipt.clone();
                    output_receipt.target_row = if !auxiliary
                        && declaration.ports.roles.get(port)
                            == Some(&onnx_genai_metadata::PortRole::Logits)
                    {
                        TargetRowProof::DecoderLogits
                    } else {
                        // A hidden-state row or an auxiliary computation is
                        // not automatically a transparent target distribution.
                        TargetRowProof::Unproven
                    };
                    self.receipts.insert(output.clone(), output_receipt);
                }
            }
        }
        self.publish_state_contexts(observation, outputs, workflow, component);
    }

    fn publish_state_contexts(
        &mut self,
        observation: &ProviderObservation,
        outputs: &BTreeMap<String, String>,
        workflow: &onnx_genai_metadata::WorkflowSpec,
        component: &str,
    ) {
        match observation {
            ProviderObservation::Decoder(forward) => {
                if let Some(serving) = &workflow.serving {
                    for group in serving.state_service.groups.values() {
                        if matches!(
                            group.kind,
                            onnx_genai_metadata::StateKind::Encoder
                                | onnx_genai_metadata::StateKind::CrossAttention
                        ) {
                            continue;
                        }
                        if let Some(aliases) = group.ports.get(component) {
                            for alias in aliases.values() {
                                if let Some(output) =
                                    alias.output.as_ref().and_then(|port| outputs.get(port))
                                {
                                    self.contexts.insert(
                                        output.clone(),
                                        LogicalContextReceipt {
                                            origin: HistoryOrigin::DecoderStep(
                                                forward.receipt.identity,
                                            ),
                                            length: forward.context,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
            }
            ProviderObservation::Auxiliary {
                context: Some(context),
                ..
            } => {
                for output in outputs.values() {
                    self.contexts.insert(output.clone(), *context);
                }
            }
            _ => {}
        }
    }

    /// An authored alias preserves identity. An absent source invalidates an
    /// overwritten destination; a previous loop iteration must never win.
    pub(crate) fn alias(&mut self, source: &str, destination: &str) {
        if let Some(receipt) = self.receipts.get(source).cloned() {
            self.receipts.insert(destination.to_owned(), receipt);
        } else {
            self.receipts.remove(destination);
        }
        if let Some(context) = self.contexts.get(source).copied() {
            self.contexts.insert(destination.to_owned(), context);
        } else {
            self.contexts.remove(destination);
        }
    }

    pub(crate) fn clear_provenance(&mut self) {
        self.receipts.clear();
        self.contexts.clear();
    }

    pub(crate) fn invalidate<'a>(&mut self, outputs: impl IntoIterator<Item = &'a str>) {
        for output in outputs {
            self.receipts.remove(output);
            self.contexts.remove(output);
        }
    }

    /// Actual positions certified by the completed logical decoder owning
    /// these logits. Read before the existing single-consumer selection step.
    pub(crate) fn selection_context(&self, source: &str) -> Option<usize> {
        self.receipts
            .get(source)
            .filter(|receipt| receipt.target_row == TargetRowProof::DecoderLogits)
            .map(|receipt| receipt.context)
    }

    /// Remove every alias before returning the last selection owner. A second
    /// selection of the same logits must not counterfeit another physical step.
    pub(crate) fn take_selection(&mut self, source: &str) -> Option<RateStepObservation> {
        self.selection_started = true;
        self.pending_positions = match self.pending_positions.checked_add(1) {
            Some(value) => value,
            None => {
                self.uncovered_selection = true;
                return None;
            }
        };
        let receipt = self.receipts.get(source)?.clone();
        self.last_selected_context = Some(receipt.context);
        self.pending_positions = 1;
        self.receipts
            .retain(|_, candidate| candidate.identity != receipt.identity);
        if receipt.target_row != TargetRowProof::DecoderLogits {
            // Retiring the last known-work rate owner flushes its cost with
            // zero logical output steps. The actual selection still runs.
            tracing::debug!(source, target_proof = ?receipt.target_row,
                "workflow selected row has no direct decoder logits proof; retain known compute without a logical-rate output step");
            self.uncovered_selection = true;
            return None;
        }
        self.covered_selection = true;
        Some(receipt.rate)
    }
}

impl Drop for WorkflowExecutionObservation {
    fn drop(&mut self) {
        if let Some(coverage) = &self.coverage
            && (self.uncovered_selection
                || (matches!(self.outcome, GenerationPassOutcome::Committed)
                    && !self.covered_selection))
        {
            coverage.incomplete();
        }
    }
}

pub(crate) enum ProviderObservation {
    Decoder(PreparedWorkflowForward),
    Auxiliary {
        receipt: Option<CausalStepReceipt>,
        context: Option<LogicalContextReceipt>,
    },
    Unknown,
}

impl ProviderObservation {
    /// Enter only while the provider executes; never retain TLS across a node
    /// yield. Known auxiliaries contribute no invented decoder token work.
    pub(crate) fn start(&self) -> ActiveProviderObservation {
        match self {
            Self::Decoder(forward) => {
                let binding = forward.enter();
                ActiveProviderObservation {
                    forward: Some(forward.start()),
                    _binding: Some(binding),
                    _unknown_phase: None,
                    failure: Some(execution_metrics::WorkflowCoverageObservation::capture()),
                    #[cfg(feature = "workflow-test-support")]
                    test: forward.test.clone(),
                }
            }
            Self::Auxiliary { .. } => ActiveProviderObservation {
                forward: None,
                _binding: None,
                _unknown_phase: None,
                failure: None,
                #[cfg(feature = "workflow-test-support")]
                test: None,
            },
            Self::Unknown => {
                let phase = execution_metrics::phase(ExecutionClass::Unclassified);
                ActiveProviderObservation {
                    forward: Some(execution_metrics::ForwardObservation::new(
                        execution_metrics::ExecutedTokens(0),
                        execution_metrics::SequenceLength(0),
                        execution_metrics::ForwardRows(0),
                    )),
                    _binding: None,
                    _unknown_phase: Some(phase),
                    failure: Some(execution_metrics::WorkflowCoverageObservation::capture()),
                    #[cfg(feature = "workflow-test-support")]
                    test: None,
                }
            }
        }
    }
}

pub(crate) struct ActiveProviderObservation {
    forward: Option<execution_metrics::ForwardObservation>,
    _binding: Option<WorkflowForwardBinding>,
    _unknown_phase: Option<execution_metrics::PhaseObservation>,
    failure: Option<execution_metrics::WorkflowCoverageObservation>,
    #[cfg(feature = "workflow-test-support")]
    test: Option<(
        crate::test_support::WorkflowProviderTestObserver,
        crate::test_support::WorkflowProviderTestExecution,
    )>,
}
impl ActiveProviderObservation {
    pub(crate) fn completed(mut self) {
        if let Some(forward) = self.forward.take() {
            forward.completed();
        }
        self.failure.take();
        #[cfg(feature = "workflow-test-support")]
        if let Some((observer, event)) = self.test.take() {
            observer.completed(event);
        }
    }
}

impl Drop for ActiveProviderObservation {
    fn drop(&mut self) {
        if let Some(failure) = &self.failure {
            // The provider was entered but never certified successful. Its
            // partial work is unknown, not a completed zero-cost forward.
            failure.incomplete();
        }
    }
}

/// Supported single-lane decode ABI: request-aligned token IDs [request,seq]
/// or embeddings [request,seq,feature]. Other declared layouts stay uncovered;
/// neither vocabulary shape nor a component's spelling resolves sequence.
fn decoder_facts(
    workflow: &onnx_genai_metadata::WorkflowSpec,
    component: &str,
    declaration: &onnx_genai_metadata::WorkflowComponent,
    resolved: &[(&str, &onnx_genai_model_io::Value)],
    values: &super::PipelineTensors,
    bindings: &BTreeMap<String, String>,
    contexts: &BTreeMap<String, LogicalContextReceipt>,
) -> anyhow::Result<(usize, usize, usize)> {
    use anyhow::{Context, ensure};
    use onnx_genai_metadata::{BatchLayout, PortRole, StateKind, StateUpdate};
    let sequence_ports = declaration.ports.roles.iter().filter(|(port, role)| {
        declaration.ports.inputs.contains_key(*port)
            && matches!(role, PortRole::TokenIds | PortRole::InputsEmbeds)
            && resolved.iter().any(|(name, _)| name == &port.as_str())
    });
    let mut executed = None;
    for (port, role) in sequence_ports {
        let contract = &declaration.ports.inputs[port];
        ensure!(
            matches!(
                contract.batch_layout,
                BatchLayout::RequestAligned { axis: 0 }
            ) && contract.padding.is_empty(),
            "logical decoder '{component}' sequence input '{port}' has no supported unpadded single-lane request/sequence ABI"
        );
        let value = resolved
            .iter()
            .find(|(name, _)| name == &port.as_str())
            .context("resolved sequence input disappeared")?
            .1;
        let rank = if *role == PortRole::TokenIds { 2 } else { 3 };
        ensure!(
            value.shape().len() == rank && value.shape()[0] == 1,
            "logical decoder '{component}' sequence input '{port}' must obey its declared one-lane rank-{rank} ABI; actual shape {:?}",
            value.shape()
        );
        let width =
            usize::try_from(value.shape()[1]).context("negative executed sequence length")?;
        ensure!(
            executed.is_none_or(|previous| previous == width),
            "logical decoder '{component}' bound token IDs and embeddings disagree on actual executed positions; declare an unambiguous sequence ABI rather than choosing a port by name or order"
        );
        executed = Some(width);
    }
    let tokens=executed.context("logical decoder needs an actual bound TokenIds or InputsEmbeds role to measure executed positions")?;
    let mut past = None;
    if let Some(serving) = &workflow.serving {
        for (name, group) in &serving.state_service.groups {
            let Some(aliases) = group.ports.get(component) else {
                continue;
            };
            if matches!(group.kind, StateKind::Encoder | StateKind::CrossAttention) {
                continue;
            }
            let mut logical = None;
            let mut all_receipted = true;
            for alias in aliases.values() {
                if let Some(receipt) = bindings
                    .get(&alias.input)
                    .and_then(|source| contexts.get(source))
                {
                    ensure!(
                        logical.is_none_or(|previous| previous == *receipt),
                        "causal state '{name}' joins different logical-history receipts; no layer/group/map-order guess is permitted"
                    );
                    logical = Some(*receipt);
                } else {
                    all_receipted = false;
                }
            }
            let valid = if let Some(lengths) = &group.logical_lengths {
                let value = values.get(lengths).with_context(|| {
                    format!("state '{name}' valid-length cell '{lengths}' is unavailable")
                })?;
                ensure!(
                    value.is_host_resident()?,
                    "state '{name}' valid lengths are not on Host; metrics never implicitly downloads control data"
                );
                ensure!(
                    value.dtype() == onnx_genai_model_io::DataType::Int64 && value.numel() == 1,
                    "state '{name}' must expose one actual int64 valid row length"
                );
                let bytes: [u8; 8] = value
                    .as_raw_bytes()?
                    .try_into()
                    .context("state valid-length backing is not one int64")?;
                Some(
                    usize::try_from(i64::from_le_bytes(bytes))
                        .context("negative state valid length")?,
                )
            } else if matches!(
                group.kind,
                StateKind::FullAttention
                    | StateKind::SlidingAttention
                    | StateKind::MultiLatentAttention
            ) && matches!(group.update, None | Some(StateUpdate::Append))
            {
                let axis = group
                    .sequence_axis
                    .with_context(|| format!("causal state '{name}' declares no sequence axis"))?;
                let mut valid = None;
                for alias in aliases.values() {
                    let value = resolved
                        .iter()
                        .find(|(port, _)| *port == alias.input)
                        .with_context(|| {
                            format!("causal state '{name}' input '{}' is not bound", alias.input)
                        })?
                        .1;
                    let extent = usize::try_from(
                        *value
                            .shape()
                            .get(axis)
                            .context("causal state axis exceeds actual rank")?,
                    )
                    .context("negative state extent")?;
                    ensure!(
                        valid.is_none_or(|previous| previous == extent),
                        "causal state '{name}' inputs disagree on valid extent"
                    );
                    valid = Some(extent);
                }
                valid
            } else {
                None
            };
            ensure!(
                all_receipted,
                "decoder state '{name}' has no full logical context receipt; physical capacity, recurrent carry or valid cache/window length (including zero) cannot prove request context; declare state_history: empty on a genuine fresh-state initializer, or retain explicit history provenance"
            );
            let context_receipt = logical.context("causal state has no bound history aliases")?;
            ensure!(
                valid.is_none_or(|valid| valid <= context_receipt.length),
                "state '{name}' valid region exceeds its actual logical-history receipt"
            );
            ensure!(
                past.is_none_or(|previous| previous == context_receipt),
                "logical decoder '{component}' causal state groups disagree on context; no arbitrary layer/group is selected"
            );
            past = Some(context_receipt);
        }
    }
    for (port, _) in resolved {
        let role_known = declaration.ports.roles.contains_key(*port);
        let state_known=workflow.serving.as_ref().is_some_and(|serving|serving.state_service.groups.values().any(|group| {
            group.ports.get(component).is_some_and(|aliases|aliases.values().any(|alias|alias.input==*port))
            || matches!(&group.update,Some(StateUpdate::IndexedScatter{write_indices_ports,kv_length_ports,..}) if write_indices_ports.get(component).is_some_and(|name|name==port) || kv_length_ports.get(component).is_some_and(|name|name==port))
        }));
        ensure!(
            role_known || state_known,
            "logical decoder '{component}' input '{port}' has no semantic port/state role; an opaque carry cannot be assumed stateless"
        );
    }
    let context = past
        .map_or(0usize, |context: LogicalContextReceipt| context.length)
        .checked_add(tokens)
        .context("logical decoder context length overflow")?;
    Ok((tokens, context, 1))
}

impl WorkflowExecutionObservation {
    pub(crate) fn provider(
        &mut self,
        workflow: &onnx_genai_metadata::WorkflowSpec,
        components: (&str, &str),
        declaration: &onnx_genai_metadata::WorkflowComponent,
        resolved: &[(&str, &onnx_genai_model_io::Value)],
        bindings: &BTreeMap<String, String>,
        values: &super::PipelineTensors,
    ) -> ProviderObservation {
        let (component, selected) = components;
        let Some(contract) = declaration.contract.as_ref() else {
            return ProviderObservation::Unknown;
        };
        if component != selected {
            return ProviderObservation::Unknown;
        }
        let auxiliary = onnx_genai_metadata::execution_semantics::auxiliary_compute_contract(
            workflow,
            selected,
            declaration,
        )
        .ok()
        .flatten();
        if let Some(auxiliary) = auxiliary
            && auxiliary.purpose() == onnx_genai_metadata::execution_semantics::AuxiliaryComputePurpose::StateInitialization
        {
            // Initializers discard incoming joins. Only a separately declared
            // empty-history promise supplies a fresh full-history authority.
            let context = (auxiliary.state_history() == onnx_genai_metadata::execution_semantics::AuxiliaryStateHistory::Empty).then_some(LogicalContextReceipt { origin: HistoryOrigin::Empty, length: 0 });
            return ProviderObservation::Auxiliary { receipt: None, context };
        }
        let mut inherited: Option<CausalStepReceipt> = None;
        for source in bindings.values() {
            if let Some(receipt) = self.receipts.get(source) {
                if inherited
                    .as_ref()
                    .is_some_and(|previous| previous.identity != receipt.identity)
                {
                    // A join of independently owned decoder executions needs an
                    // explicit logical-step join contract, not map-order choice.
                    return ProviderObservation::Unknown;
                }
                inherited = Some(receipt.clone());
            }
        }
        if auxiliary.is_some() {
            let mut context = None;
            for source in bindings.values() {
                if let Some(receipt) = self.contexts.get(source) {
                    if context.is_some_and(|previous| previous != *receipt) {
                        return ProviderObservation::Unknown;
                    }
                    context = Some(*receipt);
                }
            }
            return ProviderObservation::Auxiliary {
                receipt: inherited,
                context,
            };
        }
        if contract.id != onnx_genai_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT
            || contract.version != onnx_genai_metadata::decoder_workflow::ITERATION_CONTRACT_VERSION
        {
            return ProviderObservation::Unknown;
        }
        let (tokens, context, rows) = match decoder_facts(
            workflow,
            component,
            declaration,
            resolved,
            values,
            bindings,
            &self.contexts,
        ) {
            Ok(facts) => facts,
            Err(error) => {
                tracing::debug!(component, selected, error = %error, context_provenance = ?self.contexts,
                    "workflow decoder execution metrics remain uncovered");
                return ProviderObservation::Unknown;
            }
        };
        if let Some(previous) = self.last_selected_context {
            let Some(minimum) = previous.checked_add(self.pending_positions) else {
                return ProviderObservation::Unknown;
            };
            if context < minimum {
                tracing::debug!(
                    component,
                    selected,
                    context,
                    minimum,
                    pending_positions = self.pending_positions,
                    "workflow decoder input has lost previously selected logical history; execution metrics remain uncovered"
                );
                return ProviderObservation::Unknown;
            }
        }
        let forward = if let Some(mut receipt) = inherited {
            receipt.context = context;
            PreparedWorkflowForward {
                tokens,
                context,
                rows,
                class: if self.selection_started {
                    ExecutionClass::Generation
                } else {
                    ExecutionClass::Prompt
                },
                receipt,
                #[cfg(feature = "workflow-test-support")]
                test: None,
            }
        } else {
            let Ok(forward) = self.prepare(tokens, context, rows) else {
                return ProviderObservation::Unknown;
            };
            forward
        };
        #[cfg(feature = "workflow-test-support")]
        let forward = {
            let mut forward = forward;
            forward.test = self.test_observer.as_ref().map(|observer| {
                (
                    observer.clone(),
                    crate::test_support::WorkflowProviderTestExecution {
                        component: selected.to_owned(),
                        input_shapes: resolved
                            .iter()
                            .map(|(port, value)| (port.to_string(), value.shape().to_vec()))
                            .collect(),
                    },
                )
            });
            forward
        };
        ProviderObservation::Decoder(forward)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
    use std::sync::Arc;

    fn complete_after_clock_tick(observation: execution_metrics::ForwardObservation) {
        // A zero-cost synthetic body can complete inside one platform clock
        // tick. Hold the actual observation across a real tick so assertions
        // about retaining positive work test ownership, not clock granularity.
        let boundary = std::time::Instant::now();
        while boundary.elapsed().is_zero() {
            std::thread::yield_now();
        }
        observation.completed();
    }

    fn fixture_workflow() -> onnx_genai_metadata::WorkflowSpec {
        let metadata: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/onnx_genai_workflows/hosted_token_policy/inference_metadata.yaml"
        )))
        .unwrap();
        serde_json::from_value(metadata["pipeline"]["workflow"].clone()).unwrap()
    }

    #[test]
    fn logits_aliases_consume_one_rate_owner_and_scrapes_do_not_split_the_pair() {
        let metrics = Arc::new(ExecutionMetrics::default());
        let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
        let request = metrics.queued();
        request.start().unwrap();
        let mut execution = WorkflowExecutionObservation::default();
        let first = execution.prepare(3, 3, 1).unwrap();
        let binding = first.enter();
        complete_after_clock_tick(first.start());
        drop(binding);
        let declaration=serde_json::from_value(serde_json::json!({"implementation":{"kind":"binding"},"ports":{"inputs":{},"outputs":{"scores":{"dtype":"float32","shape":[1,32]}},"roles":{"scores":"logits"}}})).unwrap();
        execution.publish_provider_outputs(
            &ProviderObservation::Decoder(first),
            &declaration,
            &BTreeMap::from([("scores".into(), "first.logits".into())]),
            &fixture_workflow(),
            "target",
        );
        assert_eq!(execution.selection_context("first.logits"), Some(3));
        assert_eq!(execution.selection_context("unknown.logits"), None);
        let rate = execution.take_selection("first.logits").unwrap();
        assert_eq!(execution.selection_context("first.logits"), None);
        let binding = rate.enter();
        execution_metrics::predicted(true);
        drop(binding);
        drop(rate);
        assert_eq!(metrics.snapshot().prompt_tokens, 3);
        let second = execution.prepare(1, 4, 1).unwrap();
        let binding = second.enter();
        complete_after_clock_tick(second.start());
        drop(binding);
        let declaration=serde_json::from_value(serde_json::json!({"implementation":{"kind":"binding"},"ports":{"inputs":{},"outputs":{"scores":{"dtype":"float32","shape":[1,32]}},"roles":{"scores":"logits"}}})).unwrap();
        execution.publish_provider_outputs(
            &ProviderObservation::Decoder(second),
            &declaration,
            &BTreeMap::from([("scores".into(), "actual.logits".into())]),
            &fixture_workflow(),
            "target",
        );
        execution.alias("actual.logits", "loop.carry");
        execution.alias("loop.carry", "branch.selected");

        let mid = metrics.scrape();
        assert_eq!(mid.ordinary_forwards, 2);
        assert!(mid.predicted_ns > 0);
        assert_eq!(
            (mid.window_generation_ns, mid.window_generation_steps),
            (0, 0)
        );
        assert_eq!(execution.selection_context("branch.selected"), Some(4));
        let rate = execution.take_selection("branch.selected").unwrap();
        assert_eq!(execution.selection_context("actual.logits"), None);
        assert!(execution.take_selection("actual.logits").is_none());
        assert!(execution.take_selection("loop.carry").is_none());
        let binding = rate.enter();
        execution_metrics::predicted(false);
        drop(binding);
        drop(rate);
        let finished = metrics.scrape();
        assert!(finished.window_generation_ns > 0);
        assert_eq!(finished.window_generation_steps, 1);
        assert_eq!(finished.predicted_tokens, 2);
        assert_eq!(finished.incomplete_observations, 0);
        assert_eq!(finished.unclassified_forwards, 0);
        assert_eq!(metrics.scrape().window_generation_ns, 0);
    }

    #[test]
    fn aborted_or_unused_logits_flush_real_work_without_an_output_step() {
        let metrics = Arc::new(ExecutionMetrics::default());
        let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
        let request = metrics.queued();
        request.start().unwrap();
        let mut execution = WorkflowExecutionObservation::default();
        execution.selection_started = true;
        let forward = execution.prepare(2, 7, 1).unwrap();
        let binding = forward.enter();
        complete_after_clock_tick(forward.start());
        drop(binding);
        let declaration=serde_json::from_value(serde_json::json!({"implementation":{"kind":"binding"},"ports":{"inputs":{},"outputs":{"scores":{"dtype":"float32","shape":[1,32]}},"roles":{"scores":"logits"}}})).unwrap();
        execution.publish_provider_outputs(
            &ProviderObservation::Decoder(forward),
            &declaration,
            &BTreeMap::from([("scores".into(), "unused".into())]),
            &fixture_workflow(),
            "target",
        );
        assert_eq!(metrics.scrape().window_generation_ns, 0);
        execution.alias("no-such-source", "unused");
        let aborted = metrics.scrape();
        assert_eq!(aborted.ordinary_forwards, 1);
        assert!(aborted.predicted_ns > 0 && aborted.window_generation_ns > 0);
        assert_eq!(aborted.window_generation_steps, 0);
        assert_eq!(aborted.predicted_tokens, 0);
        assert_eq!(aborted.maximum_context, 7);
        assert_eq!(aborted.incomplete_observations, 0);
        let next = execution.prepare(1, 8, 1).unwrap();
        let binding = next.enter();
        complete_after_clock_tick(next.start());
        drop(binding);
        let declaration=serde_json::from_value(serde_json::json!({"implementation":{"kind":"binding"},"ports":{"inputs":{},"outputs":{"scores":{"dtype":"float32","shape":[1,32]}},"roles":{"scores":"logits"}}})).unwrap();
        execution.publish_provider_outputs(
            &ProviderObservation::Decoder(next),
            &declaration,
            &BTreeMap::from([("scores".into(), "drop-on-error".into())]),
            &fixture_workflow(),
            "target",
        );
        drop(execution);
        assert!(metrics.scrape().window_generation_ns > 0);
    }

    #[test]
    fn fixed_sliding_and_recurrent_storage_never_counterfeit_logical_context() {
        use onnx_genai_metadata::{StateKind, StateUpdate};
        let metadata: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/onnx_genai_workflows/mixed_media_decoder/inference_metadata.yaml"
        )))
        .unwrap();
        let mut workflow: onnx_genai_metadata::WorkflowSpec =
            serde_json::from_value(metadata["pipeline"]["workflow"].clone()).unwrap();
        let group_name = workflow
            .serving
            .as_ref()
            .unwrap()
            .state_service
            .groups
            .keys()
            .next()
            .unwrap()
            .clone();
        let names =
            workflow.serving.as_ref().unwrap().state_service.groups[&group_name].ports["decoder"]
                .values()
                .map(|alias| alias.input.clone())
                .collect::<Vec<_>>();
        let tokens = onnx_genai_model_io::Value::from_vec_i64(vec![4], &[1, 1]).unwrap();
        let capacity =
            onnx_genai_model_io::Value::from_vec_f32(vec![0.0; 16], &[1, 1, 16, 1]).unwrap();
        let mut resolved = vec![("input_ids", &tokens)];
        for name in &names {
            resolved.push((name.as_str(), &capacity));
        }
        let mut values = super::super::PipelineTensors::new();
        let bindings = names
            .iter()
            .map(|name| (name.clone(), name.clone()))
            .collect::<BTreeMap<_, _>>();
        let mut contexts = BTreeMap::new();
        for (kind, update) in [
            (StateKind::FullAttention, StateUpdate::Replace),
            (StateKind::SlidingAttention, StateUpdate::Append),
            (StateKind::Recurrent, StateUpdate::Replace),
        ] {
            contexts.clear();
            let group = workflow
                .serving
                .as_mut()
                .unwrap()
                .state_service
                .groups
                .get_mut(&group_name)
                .unwrap();
            group.kind = kind;
            group.update = Some(update);
            group.logical_lengths = None;
            let error = decoder_facts(
                &workflow,
                "decoder",
                &workflow.components["decoder"],
                &resolved,
                &values,
                &bindings,
                &contexts,
            )
            .unwrap_err();
            assert!(
                format!("{error:#}").contains("logical context receipt"),
                "{kind:?}: {error:#}"
            );
            // Capacity16 remains16. A valid cache prefix2 alone still cannot
            // prove full context2; only a separate execution receipt can.
            workflow
                .serving
                .as_mut()
                .unwrap()
                .state_service
                .groups
                .get_mut(&group_name)
                .unwrap()
                .logical_lengths = Some("actual.logical_context".into());
            values.insert(
                "actual.logical_context".into(),
                onnx_genai_model_io::Value::from_vec_i64(vec![2], &[1]).unwrap(),
            );
            assert!(
                decoder_facts(
                    &workflow,
                    "decoder",
                    &workflow.components["decoder"],
                    &resolved,
                    &values,
                    &bindings,
                    &contexts
                )
                .is_err(),
                "valid prefix2 alone is not full request context2"
            );
            values.insert(
                "actual.logical_context".into(),
                onnx_genai_model_io::Value::from_vec_i64(vec![0], &[1]).unwrap(),
            );
            assert!(
                decoder_facts(
                    &workflow,
                    "decoder",
                    &workflow.components["decoder"],
                    &resolved,
                    &values,
                    &bindings,
                    &contexts
                )
                .is_err(),
                "even valid prefix0, including an emptied sliding window, is not fresh full history0"
            );
            // A separately validated fresh-empty authority, not the zero cell,
            // is sufficient to bootstrap the actual request context.
            for source in bindings.values() {
                contexts.insert(
                    source.clone(),
                    LogicalContextReceipt {
                        origin: HistoryOrigin::Empty,
                        length: 0,
                    },
                );
            }
            assert_eq!(
                decoder_facts(
                    &workflow,
                    "decoder",
                    &workflow.components["decoder"],
                    &resolved,
                    &values,
                    &bindings,
                    &contexts
                )
                .unwrap(),
                (1, 1, 1)
            );
            values.insert(
                "actual.logical_context".into(),
                onnx_genai_model_io::Value::from_vec_i64(vec![2], &[1]).unwrap(),
            );
            for source in bindings.values() {
                contexts.insert(
                    source.clone(),
                    LogicalContextReceipt {
                        origin: HistoryOrigin::DecoderStep(StepIdentity(0)),
                        length: 2,
                    },
                );
            }
            assert_eq!(
                decoder_facts(
                    &workflow,
                    "decoder",
                    &workflow.components["decoder"],
                    &resolved,
                    &values,
                    &bindings,
                    &contexts,
                )
                .unwrap(),
                (1, 3, 1)
            );
        }
        contexts.clear();
        let group = workflow
            .serving
            .as_mut()
            .unwrap()
            .state_service
            .groups
            .get_mut(&group_name)
            .unwrap();
        group.kind = StateKind::SlidingAttention;
        group.update = Some(StateUpdate::Append);
        group.logical_lengths = None;
        let emptied_window =
            onnx_genai_model_io::Value::from_vec_f32(Vec::new(), &[1, 1, 0, 1]).unwrap();
        let mut zero_window_inputs = vec![("input_ids", &tokens)];
        for port in &names {
            zero_window_inputs.push((port.as_str(), &emptied_window));
        }
        assert!(
            decoder_facts(
                &workflow,
                "decoder",
                &workflow.components["decoder"],
                &zero_window_inputs,
                &values,
                &bindings,
                &contexts
            )
            .is_err(),
            "a physically emptied sliding window cannot imply full history0"
        );
    }

    #[test]
    fn uncovered_real_selection_advances_phase_and_cannot_claim_complete() {
        let metrics = Arc::new(ExecutionMetrics::default());
        let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
        let request = metrics.queued();
        request.start().unwrap();
        let mut execution = WorkflowExecutionObservation::default();
        execution.require_generation_chain();
        assert!(execution.take_selection("unclassified-producer").is_none());
        execution.uncovered_selection();
        let subsequent = execution.prepare(1, 5, 1).unwrap();
        assert!(matches!(subsequent.class, ExecutionClass::Generation));
        let binding = subsequent.enter();
        complete_after_clock_tick(subsequent.start());
        drop(binding);
        drop(subsequent);
        drop(execution);
        let snapshot = metrics.scrape();
        assert_eq!(snapshot.prompt_tokens, 0);
        assert_eq!(snapshot.ordinary_forwards, 1);
        assert!(snapshot.predicted_ns > 0 && snapshot.window_generation_ns > 0);
        assert_eq!(snapshot.incomplete_observations, 1);
        // Requiring a generation chain is a whole-pass proof obligation,
        // including a pass that emits constants without ever selecting.
        let mut no_selection = WorkflowExecutionObservation::default();
        no_selection.require_generation_chain();
        no_selection.mark_committed();
        drop(no_selection);
        assert_eq!(metrics.snapshot().incomplete_observations, 2);
        let mut aborted = WorkflowExecutionObservation::default();
        aborted.require_generation_chain();
        let forward = aborted.prepare(3, 3, 1).unwrap();
        let binding = forward.enter();
        complete_after_clock_tick(forward.start());
        drop(binding);
        drop(forward);
        drop(aborted);
        let after_abort = metrics.snapshot();
        assert_eq!(
            after_abort.incomplete_observations, 2,
            "a known physical forward before selection failure is accounted, not unknown"
        );
        assert_eq!(after_abort.ordinary_forwards, 2);
        assert_eq!(after_abort.prompt_tokens, 3);
    }

    #[test]
    fn unknown_success_is_unclassified_and_failed_execution_invents_no_forward() {
        let metrics = Arc::new(ExecutionMetrics::default());
        let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
        let request = metrics.queued();
        request.start().unwrap();
        drop(ProviderObservation::Unknown.start());
        assert_eq!(metrics.snapshot().unclassified_forwards, 0);
        assert_eq!(metrics.snapshot().ordinary_forwards, 0);
        assert_eq!(
            metrics.snapshot().incomplete_observations,
            1,
            "an entered failed provider has unknown partial work, not an invented complete forward"
        );
        ProviderObservation::Unknown.start().completed();
        ProviderObservation::Auxiliary {
            receipt: None,
            context: None,
        }
        .start()
        .completed();
        // Auxiliary v1.0 propagation is a history-preserving promise;
        // initialization drops even ambiguous incoming history before a join.
        let workflow = fixture_workflow();
        let mut execution = WorkflowExecutionObservation::default();
        for (source, identity, length) in [("old.a", 0, 3), ("old.b", 1, 7)] {
            let forward = execution.prepare(1, length, 1).unwrap();
            execution.receipts.insert(source.into(), forward.receipt);
            execution.contexts.insert(
                source.into(),
                LogicalContextReceipt {
                    origin: HistoryOrigin::DecoderStep(StepIdentity(identity)),
                    length,
                },
            );
        }
        let declaration = |purpose| {
            serde_json::from_value(serde_json::json!({
            "implementation":{"kind":"onnx","artifact":"helper.onnx"},
            "ports":{"inputs":{},"outputs":{"result":{"dtype":"float32","shape":[1]}}},
            "contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":purpose}}
        })).unwrap()
        };
        let values = super::super::PipelineTensors::new();
        let joined = BTreeMap::from([("a".into(), "old.a".into()), ("b".into(), "old.b".into())]);
        let preserve = declaration("feature_encoding");
        assert!(matches!(
            execution.provider(
                &workflow,
                ("helper", "helper"),
                &preserve,
                &[],
                &joined,
                &values
            ),
            ProviderObservation::Unknown
        ));
        let single = BTreeMap::from([("a".into(), "old.a".into())]);
        let observation = execution.provider(
            &workflow,
            ("helper", "helper"),
            &preserve,
            &[],
            &single,
            &values,
        );
        let outputs = BTreeMap::from([("result".into(), "derived".into())]);
        execution.publish_provider_outputs(&observation, &preserve, &outputs, &workflow, "helper");
        assert_eq!(execution.contexts["derived"], execution.contexts["old.a"]);
        let initialize = declaration("state_initialization");
        let observation = execution.provider(
            &workflow,
            ("helper", "helper"),
            &initialize,
            &[],
            &joined,
            &values,
        );
        assert!(matches!(
            &observation,
            ProviderObservation::Auxiliary {
                receipt: None,
                context: None
            }
        ));
        execution.invalidate(outputs.values().map(String::as_str));
        execution.publish_provider_outputs(
            &observation,
            &initialize,
            &outputs,
            &workflow,
            "helper",
        );
        assert!(!execution.contexts.contains_key("derived"));
        assert!(!execution.receipts.contains_key("derived"));
        let mut fresh = declaration("state_initialization");
        fresh.contract.as_mut().unwrap().parameters.insert(
            "state_history".into(),
            onnx_genai_metadata::ScalarValue::String("empty".into()),
        );
        let observation = execution.provider(
            &workflow,
            ("helper", "helper"),
            &fresh,
            &[],
            &joined,
            &values,
        );
        assert!(
            !execution.contexts.contains_key("derived"),
            "preparing an initializer creates no completed history"
        );
        drop(observation.start());
        assert!(
            !execution.contexts.contains_key("derived"),
            "an aborted provider cannot publish its empty promise"
        );
        observation.start().completed();
        execution.publish_provider_outputs(&observation, &fresh, &outputs, &workflow, "helper");
        assert_eq!(
            execution.contexts["derived"],
            LogicalContextReceipt {
                origin: HistoryOrigin::Empty,
                length: 0
            }
        );
        assert!(!execution.receipts.contains_key("derived"));
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.unclassified_forwards, 1);
        assert_eq!(snapshot.ordinary_forwards, 0);
        assert_eq!(snapshot.prompt_tokens, 0);
        assert_eq!(snapshot.predicted_tokens, 0);
    }
}
