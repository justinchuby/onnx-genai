//! Request-local token selection for an explicitly authored runtime policy.
//!
//! The interpreter owns graph execution and its transaction. This host owns
//! only declared token-policy invocations; graph-owned samplers stay graphs.
use super::generation::GenerationCore;
use super::workflow::{WorkflowNodeHost, WorkflowNodeRequest};
use super::{
    GenerationStopReason, PipelineGenerateRequest, StagedOutputObservation,
    ToolCallStagedOutputObserver,
};
use crate::decode_loop::{DecodeLoopBackend, DecodeLoopState, select_and_commit_step};
use crate::{
    FinishReason, GenerateOptions, LogitsRow, ProcessorAllocationScope, ProcessorChain, TokenId,
};
use anyhow::Context as _;
use onnx_genai_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT;
use onnx_genai_metadata::{ComponentImplementation, WorkflowSpec};
use onnx_genai_model_io::DataType;
use onnx_genai_model_io::Tokenizer;
use onnx_genai_model_io::Value;

/// A policy is hostable because its package explicitly delegates selection,
/// never because a graph resembles a sampler or carries a familiar name.
pub(crate) fn declared_policies(
    workflow: &WorkflowSpec,
) -> anyhow::Result<std::collections::BTreeSet<String>> {
    let mut invoked = std::collections::BTreeSet::new();
    invoked_components(&workflow.steps, &mut invoked);
    let mut policies = std::collections::BTreeSet::new();
    for (name, component) in &workflow.components {
        if !invoked.contains(name)
            || !component
                .contract
                .as_ref()
                .is_some_and(|c| c.id == TOKEN_POLICY_CONTRACT)
        {
            continue;
        }
        anyhow::ensure!(
            component
                .contract
                .as_ref()
                .is_some_and(|contract| contract.version
                    == onnx_genai_metadata::decoder_workflow::ITERATION_CONTRACT_VERSION),
            "runtime token-policy '{name}' declares an unsupported contract version; use the registered version 1.0 or install its exact executor"
        );
        anyhow::ensure!(
            matches!(component.implementation, ComponentImplementation::Binding),
            "token-policy component '{name}' delegates runtime selection but also declares graph execution; declare a binding component or keep the graph-owned sampler without runtime controls"
        );
        anyhow::ensure!(
            component.ports.inputs.len() == 1 && component.ports.inputs.contains_key("logits"),
            "runtime token-policy '{name}' requires its one explicit 'logits' input; declare the actual target logit edge"
        );
        let logits = &component.ports.inputs["logits"];
        anyhow::ensure!(
            matches!(logits.dtype.as_str(), "float32" | "float16" | "bfloat16")
                && (1..=3).contains(&logits.shape.len()),
            "runtime token-policy '{name}' logits declare dtype {} and rank {}; expose float32/float16/bfloat16 [vocabulary], [sequence,vocabulary] or [1,sequence,vocabulary] rather than guessing a cast or batch layout",
            logits.dtype,
            logits.shape.len()
        );
        if logits.shape.len() == 3 {
            anyhow::ensure!(
                !matches!(logits.shape[0],onnx_genai_metadata::TensorDimension::Fixed(extent) if extent!=1),
                "runtime token-policy '{name}' declares multiple request rows; use an explicit batched token-policy executor"
            );
        }
        anyhow::ensure!(
            component.ports.outputs.contains_key("token"),
            "runtime token-policy '{name}' has no 'token' output; declare the selected-token edge"
        );
        anyhow::ensure!(
            component
                .ports
                .outputs
                .keys()
                .all(|p| matches!(p.as_str(), "token" | "active" | "done" | "accepted_len")),
            "runtime token-policy '{name}' requests outputs beyond token/active/done/accepted_len; keep cache-length and other graph state authored in the workflow"
        );
        for (port, contract) in &component.ports.outputs {
            let (dtype, rank) = match port.as_str() {
                "token" => ("int64", 2),
                "accepted_len" => ("int64", 1),
                "active" | "done" => ("bool", 1),
                _ => unreachable!("output names checked above"),
            };
            anyhow::ensure!(contract.dtype==dtype && contract.shape.len()==rank && contract.shape.iter().all(|dimension|!matches!(dimension,onnx_genai_metadata::TensorDimension::Fixed(extent) if *extent!=1)),
                "runtime token-policy '{name}' output '{port}' must declare dtype {dtype}, rank {rank} and one request/token extent; declare the real selected-token/control row contract");
        }
        anyhow::ensure!(
            component.effects.is_empty(),
            "runtime token-policy '{name}' declares effects this selector cannot execute; move effects into their explicit workflow component"
        );
        policies.insert(name.clone());
    }
    if !policies.is_empty() {
        validate_selection_outputs(workflow, &policies)?;
    }
    Ok(policies)
}

fn invoked_components(
    steps: &[onnx_genai_metadata::WorkflowStep],
    names: &mut std::collections::BTreeSet<String>,
) {
    use onnx_genai_metadata::WorkflowStep;
    for step in steps {
        match step {
            WorkflowStep::Invoke { component, .. } => {
                names.insert(component.clone());
            }
            WorkflowStep::Sequence { steps } => invoked_components(steps, names),
            WorkflowStep::Loop { setup, steps, .. } => {
                invoked_components(setup, names);
                invoked_components(steps, names);
            }
            WorkflowStep::Branch { cases, default, .. } => {
                for branch in cases.values() {
                    invoked_components(std::slice::from_ref(branch), names);
                }
                if let Some(branch) = default {
                    invoked_components(std::slice::from_ref(branch.as_ref()), names);
                }
            }
            WorkflowStep::Emit { .. } => {}
        }
    }
}

/// Only SSA aliases of an actual delegated selection may feed generation.
/// Graph operators are opaque: their names/topology never prove token identity.
#[derive(Debug, Clone, Copy)]
enum SelectionEdgeMode<'a> {
    TokenIdentity,
    MediaDependency,
    #[cfg_attr(
        not(feature = "native-backend"),
        expect(
            dead_code,
            reason = "Selected media dependency is constructed only by the Native streaming admission helper"
        )
    )]
    SelectedMediaDependency(&'a str),
}

fn validate_selection_outputs(
    workflow: &WorkflowSpec,
    policies: &std::collections::BTreeSet<String>,
) -> anyhow::Result<()> {
    validate_selection_edges(workflow, policies, SelectionEdgeMode::TokenIdentity)
}

fn validate_selection_edges(
    workflow: &WorkflowSpec,
    policies: &std::collections::BTreeSet<String>,
    mode: SelectionEdgeMode<'_>,
) -> anyhow::Result<()> {
    use onnx_genai_metadata::{WorkflowOutputRole, WorkflowStep};
    type Owned = std::collections::BTreeSet<String>;
    fn walk(
        steps: &[WorkflowStep],
        mut owned: Owned,
        workflow: &WorkflowSpec,
        policies: &Owned,
        validate: bool,
        emits: &mut usize,
        mode: SelectionEdgeMode<'_>,
    ) -> anyhow::Result<Owned> {
        for step in steps {
            match step {
                WorkflowStep::Invoke {
                    component,
                    inputs,
                    outputs,
                    ..
                } => {
                    let transformed = matches!(
                        mode,
                        SelectionEdgeMode::MediaDependency
                            | SelectionEdgeMode::SelectedMediaDependency(_)
                    ) && inputs.values().any(|value| owned.contains(value));
                    for (port, value) in outputs {
                        if (policies.contains(component) && port == "token") || transformed {
                            owned.insert(value.clone());
                        } else {
                            owned.remove(value);
                        }
                    }
                }
                WorkflowStep::Sequence { steps } => {
                    owned = walk(steps, owned, workflow, policies, validate, emits, mode)?
                }
                WorkflowStep::Loop {
                    setup,
                    steps,
                    carried,
                    ..
                } => {
                    owned = walk(setup, owned, workflow, policies, validate, emits, mode)?;
                    let initial = carried
                        .iter()
                        .map(|carry| {
                            let source = carry.initial.as_deref().or_else(|| {
                                workflow
                                    .state
                                    .get(&carry.cell)
                                    .map(|state| state.initializer.as_str())
                            });
                            (
                                carry.cell.clone(),
                                source.is_some_and(|source| owned.contains(source)),
                            )
                        })
                        .collect::<std::collections::BTreeMap<_, _>>();
                    let mut invariant = initial.clone();
                    for _ in 0..=carried.len() {
                        let mut body = owned.clone();
                        for (cell, belongs) in &invariant {
                            if *belongs {
                                body.insert(cell.clone());
                            } else {
                                body.remove(cell);
                            }
                        }
                        let next = walk(steps, body, workflow, policies, false, emits, mode)?;
                        let refined = carried
                            .iter()
                            .map(|carry| {
                                (
                                    carry.cell.clone(),
                                    initial[&carry.cell] && next.contains(&carry.next),
                                )
                            })
                            .collect::<std::collections::BTreeMap<_, _>>();
                        if refined == invariant {
                            break;
                        }
                        invariant = refined;
                    }
                    let mut body = owned.clone();
                    for (cell, belongs) in &invariant {
                        if *belongs {
                            body.insert(cell.clone());
                        } else {
                            body.remove(cell);
                        }
                    }
                    walk(steps, body, workflow, policies, validate, emits, mode)?;
                    for (cell, belongs) in invariant {
                        if belongs {
                            owned.insert(cell);
                        } else {
                            owned.remove(&cell);
                        }
                    }
                }
                WorkflowStep::Branch {
                    cases,
                    default,
                    outputs,
                    ..
                } => {
                    let mut branches = std::collections::BTreeMap::new();
                    for (name, branch) in cases {
                        branches.insert(
                            name.clone(),
                            walk(
                                std::slice::from_ref(branch),
                                owned.clone(),
                                workflow,
                                policies,
                                validate,
                                emits,
                                mode,
                            )?,
                        );
                    }
                    let fallback = default
                        .as_ref()
                        .map(|branch| {
                            walk(
                                std::slice::from_ref(branch.as_ref()),
                                owned.clone(),
                                workflow,
                                policies,
                                validate,
                                emits,
                                mode,
                            )
                        })
                        .transpose()?;
                    for (value, sources) in outputs {
                        let all = cases.keys().all(|name| {
                            sources
                                .cases
                                .get(name)
                                .is_some_and(|source| branches[name].contains(source))
                        }) && match (&fallback, &sources.default) {
                            (Some(values), Some(source)) => values.contains(source),
                            (None, None) => true,
                            _ => false,
                        };
                        if all {
                            owned.insert(value.clone());
                        } else {
                            owned.remove(value);
                        }
                    }
                }
                WorkflowStep::Emit {
                    mode: onnx_genai_metadata::WorkflowEmitMode::Finalize,
                    ..
                } => {}
                WorkflowStep::Emit { value, output, .. }
                    if validate
                        && workflow.outputs.get(output).is_some_and(|o| {
                            o.role
                                == match mode {
                                    SelectionEdgeMode::TokenIdentity => WorkflowOutputRole::Tokens,
                                    SelectionEdgeMode::MediaDependency
                                    | SelectionEdgeMode::SelectedMediaDependency(_) => {
                                        WorkflowOutputRole::Audio
                                    }
                                }
                                && match mode {
                                    SelectionEdgeMode::SelectedMediaDependency(selected) => {
                                        output.as_str() == selected
                                    }
                                    _ => true,
                                }
                        }) =>
                {
                    anyhow::ensure!(
                        owned.contains(value),
                        "runtime token-policy cannot own {mode:?} output '{output}' from value '{value}': a graph-owned or mixed-branch selection reaches this emit; author the actual selected-token edge and every downstream media transformation explicitly"
                    );
                    *emits = emits
                        .checked_add(1)
                        .context("generation emit count overflow")?;
                }
                WorkflowStep::Emit { .. } => {}
            }
        }
        Ok(owned)
    }
    let mut emits = 0;
    walk(
        &workflow.steps,
        Owned::new(),
        workflow,
        policies,
        true,
        &mut emits,
        mode,
    )?;
    if let SelectionEdgeMode::SelectedMediaDependency(output) = mode {
        anyhow::ensure!(
            emits > 0,
            "selected streaming audio output '{output}' has no actual policy-dependent emit; author its selected-token dataflow inside the generation loop"
        );
    }
    anyhow::ensure!(
        !matches!(mode, SelectionEdgeMode::TokenIdentity) || emits > 0,
        "runtime token-policy has no generation-token emit supplied by its invoked selections; declare the final token output boundary"
    );
    Ok(())
}

/// Reuse the canonical causal selection proof for one explicit audio boundary.
/// An opaque graph's declared edges prove dependency, not its internal mathematics.
#[cfg(feature = "native-backend")]
pub(super) fn validate_streaming_media_edges(
    workflow: &WorkflowSpec,
    output: &str,
) -> anyhow::Result<()> {
    let policies = declared_policies(workflow)?;
    anyhow::ensure!(
        policies.len() == 1,
        "streaming audio output '{output}' requires one actual delegated token policy, found {}; retain one request-local sampler/history stream",
        policies.len()
    );
    validate_selection_edges(
        workflow,
        &policies,
        SelectionEdgeMode::SelectedMediaDependency(output),
    )
}

struct AdmittedPolicy<'a> {
    tokenizer: &'a Tokenizer,
    policies: std::collections::BTreeSet<String>,
    vocabulary: SelectionVocabulary,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelectionVocabulary {
    Fixed(std::num::NonZeroUsize),
    Dynamic { maximum: std::num::NonZeroUsize },
}
impl SelectionVocabulary {
    pub(crate) fn fixed(width: usize) -> anyhow::Result<Self> {
        std::num::NonZeroUsize::new(width)
            .map(Self::Fixed)
            .context("runtime token-policy fixed vocabulary must be nonempty")
    }
    pub(crate) fn dynamic(maximum: usize) -> anyhow::Result<Self> {
        std::num::NonZeroUsize::new(maximum)
            .map(|maximum| Self::Dynamic { maximum })
            .context("runtime token-policy dynamic vocabulary needs a nonzero explicitly admitted output bound")
    }
    pub(crate) fn preparation_width(self) -> usize {
        match self {
            Self::Fixed(width) => width.get(),
            Self::Dynamic { maximum } => maximum.get(),
        }
    }
    pub(crate) fn validate_row(self, actual: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            actual > 0,
            "runtime token-policy provider returned an empty vocabulary"
        );
        match self {
            Self::Fixed(expected) => anyhow::ensure!(
                actual == expected.get(),
                "actual runtime token-policy vocabulary {actual} differs from admitted fixed vocabulary {expected}; repair the provider output contract"
            ),
            Self::Dynamic { maximum } => anyhow::ensure!(
                actual <= maximum.get(),
                "actual runtime token-policy vocabulary {actual} exceeds admitted dynamic output bound {maximum}; repair the dynamic provider output contract"
            ),
        }
        Ok(())
    }
}
impl SelectionVocabulary {
    pub(crate) fn for_tokenizer(tokenizer: &Tokenizer) -> anyhow::Result<Self> {
        Self::dynamic(tokenizer_vocabulary(tokenizer)?)
    }
    pub(crate) fn for_declared_width(
        tokenizer: &Tokenizer,
        width: Option<usize>,
    ) -> anyhow::Result<Self> {
        let vocabulary = match width {
            Some(width) => Self::fixed(width)?,
            None => Self::for_tokenizer(tokenizer)?,
        };
        vocabulary.validate_tokenizer(tokenizer)?;
        Ok(vocabulary)
    }
    pub(crate) fn for_workflow(
        workflow: &WorkflowSpec,
        tokenizer: &Tokenizer,
        declared_model_width: Option<usize>,
    ) -> anyhow::Result<Self> {
        let policies = declared_policies(workflow)?;
        let vocabulary = if policies.is_empty() {
            match declared_model_width {
                Some(width) => Self::fixed(width)?,
                None => Self::for_tokenizer(tokenizer)?,
            }
        } else {
            resolved_selection_vocabulary(workflow, tokenizer, &policies)?
        };
        vocabulary.validate_tokenizer(tokenizer)?;
        Ok(vocabulary)
    }
    pub(crate) fn validate_tokenizer(self, tokenizer: &Tokenizer) -> anyhow::Result<()> {
        let width = self.preparation_width();
        anyhow::ensure!(
            tokenizer
                .token_id_inventory()
                .ids()
                .first()
                .is_some_and(|id| (*id as usize) < width),
            "admitted sampling output extent {width} contains no defined tokenizer ID; declare the actual output shape and provide at least one decodable generated token without changing input-only IDs"
        );
        Ok(())
    }
}
/// The defined output-ID prefix, not the count of token spellings or the
/// largest input-only/sparse special ID. Work is bounded by real vocabulary
/// entries; a forged large sparse ID cannot create a huge admission scan.
fn tokenizer_vocabulary(tokenizer: &Tokenizer) -> anyhow::Result<usize> {
    let prefix = tokenizer.contiguous_token_id_prefix_len();
    anyhow::ensure!(
        prefix > 0,
        "dynamic token-policy has no explicit sampled output extent and tokenizer has no contiguous zero-based output prefix; declare a fixed logits shape or explicit sampled bound instead of guessing from sparse/input-only IDs"
    );
    Ok(prefix)
}
fn resolved_selection_vocabulary(
    workflow: &WorkflowSpec,
    tokenizer: &Tokenizer,
    policies: &std::collections::BTreeSet<String>,
) -> anyhow::Result<SelectionVocabulary> {
    let mut fixed: Option<(&str, usize)> = None;
    for name in policies {
        if let Some(onnx_genai_metadata::TensorDimension::Fixed(width)) =
            workflow.components[name].ports.inputs["logits"]
                .shape
                .last()
        {
            let width = usize::try_from(*width).with_context(|| {
                format!("token-policy '{name}' has a negative/unaddressable vocabulary")
            })?;
            if let Some((previous, expected)) = fixed {
                anyhow::ensure!(
                    width == expected,
                    "fixed vocabulary conflict between runtime token-policy '{previous}'={expected} and '{name}'={width}; declare one output vocabulary for the generation stream"
                );
            }
            anyhow::ensure!(
                width > 0,
                "runtime token-policy '{name}' declares an empty logits output extent; declare the actual nonzero output shape"
            );
            fixed = Some((name.as_str(), width));
        }
    }
    let vocabulary = match fixed {
        Some((_, width)) => SelectionVocabulary::fixed(width)?,
        None => SelectionVocabulary::dynamic(tokenizer_vocabulary(tokenizer)?)?,
    };
    Ok(vocabulary)
}

fn admit_policy_abi<'a>(
    workflow: &WorkflowSpec,
    tokenizer: Option<&'a Tokenizer>,
    residency: impl FnOnce() -> anyhow::Result<super::device_ops::Residency>,
) -> anyhow::Result<Option<AdmittedPolicy<'a>>> {
    let policies = declared_policies(workflow)?;
    if policies.is_empty() {
        return Ok(None);
    }
    anyhow::ensure!(
        workflow.publication_mode == onnx_genai_metadata::WorkflowPublicationMode::CommitOnly,
        "runtime token-policy generation requires pipeline.workflow.publication_mode: commit_only; provisional revision transport needs a transaction-aware generation host rather than a silent publication downgrade"
    );
    if !matches!(residency()?, super::device_ops::Residency::Host) {
        return Err(crate::PackageExecutionError::RuntimeSamplingUnavailable {
            field: TOKEN_POLICY_CONTRACT.into(),
            reason: crate::RuntimeSamplingUnavailableReason::NoHostLogitsBoundary,
        }
        .into());
    }
    let tokenizer =
        tokenizer.ok_or_else(
            || crate::PackageExecutionError::RuntimeSamplingUnavailable {
                field: TOKEN_POLICY_CONTRACT.into(),
                reason: crate::RuntimeSamplingUnavailableReason::MissingTokenizer,
            },
        )?;
    let vocabulary = resolved_selection_vocabulary(workflow, tokenizer, &policies)?;
    Ok(Some(AdmittedPolicy {
        tokenizer,
        policies,
        vocabulary,
    }))
}

/// A configured Engine context ceiling needs a real delegated selection ABI.
/// Raw tensor workflow invocation deliberately does not use this generation guard.
pub(crate) fn context_cap_prompt_len(
    runtime: &super::WorkflowRuntime,
    request: &PipelineGenerateRequest,
) -> anyhow::Result<usize> {
    // Only our exact policy refusals become request errors. An actual ABI,
    // device, allocator or tokenizer failure retains its original cause.
    let admitted = admit_policy_abi(runtime.workflow_spec(), runtime.package_tokenizer(), || {
        runtime.component_execution_residency()
    })?
    .ok_or_else(|| crate::ContextLimitError::UnsupportedPolicy {
        reason: "graph-owned generation loop has no delegated runtime token-policy ABI".into(),
    })?;
    if admitted.policies.len() != 1 {
        return Err(crate::ContextLimitError::UnsupportedPolicy { reason: format!("{} independent hosted token-policy streams require an explicit per-policy lifecycle", admitted.policies.len()) }.into());
    }
    // This helper is an interpreted-generation admission boundary. Delegated
    // selection alone does not prove the physical clock of a graph-executed
    // embedding decoder. Such a decoder needs the Native producer host's exact
    // pre-forward extent check; do not confuse its logical prompt with that ABI.
    let mut invoked = std::collections::BTreeSet::new();
    invoked_components(&runtime.workflow_spec().steps, &mut invoked);
    for name in invoked {
        let component = &runtime.workflow_spec().components[&name];
        if component.contract.as_ref().is_some_and(|contract| {
            contract.id == onnx_genai_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT
        }) {
            let abi = onnx_genai_metadata::decoder_abi(runtime.workflow_spec(), &name)
                .ok_or_else(|| crate::ContextLimitError::UnsupportedPolicy { reason: format!("interpreted autoregressive decoder {name:?} has no unambiguous typed decoder ABI to prove its physical context lifecycle") })?;
            if abi.sequence_source == Some(onnx_genai_metadata::SequenceInputKind::InputsEmbeds) {
                return Err(crate::ContextLimitError::UnsupportedPolicy { reason: format!("interpreted decoder {name:?} consumes InputsEmbeds whose physical sequence may differ from prompt tokens; this route does not delegate decoder execution to the Native physical-context host, so reload without this ceiling or use a supported hosted decoder lifecycle") }.into());
            }
        }
    }
    let carried = request
        .session_id
        .as_deref()
        .map_or(0, |session| runtime.session_prepended_prompt_len(session));
    if carried > 0 {
        let overrides_prompt = runtime.workflow_spec().inputs.iter().any(|(name, input)| {
            matches!(&input.role, onnx_genai_metadata::SemanticInputRole::Runtime { role: onnx_genai_metadata::RuntimeInputRole::PromptTokens, .. })
                && (request.inputs.contains_key(name) || matches!(&input.source, onnx_genai_metadata::WorkflowInputSource::Application { name } if request.inputs.contains_key(name)))
        });
        if overrides_prompt {
            return Err(crate::ContextLimitError::AmbiguousHistory {
                carried_tokens: carried,
            }
            .into());
        }
    }
    let prompt = processor_prompt(runtime, request, admitted.tokenizer)?;
    Ok(prompt.len())
}

pub(crate) fn supports_runtime_sampling(runtime: &super::WorkflowRuntime) -> bool {
    if runtime.candidate_tree_diagnostic().is_some() || runtime.dflash_diagnostic().is_some() {
        return runtime.package_tokenizer().is_some()
            && matches!(
                runtime.component_execution_residency(),
                Ok(super::device_ops::Residency::Host)
            );
    }
    admit_policy_abi(runtime.workflow_spec(), runtime.package_tokenizer(), || {
        runtime.component_execution_residency()
    })
    .is_ok_and(|admitted| admitted.is_some())
}

/// No declared selection edge means masks cannot alter authored graph choices.
/// This guard is an explicit coverage limitation, not completed compatibility.
pub(super) fn require_hostable_controls(
    options: &GenerateOptions,
    hostable: bool,
    reason: crate::RuntimeSamplingUnavailableReason,
) -> anyhow::Result<()> {
    if !hostable {
        let field = if options.constraint.is_some() {
            Some("grammar/constraint")
        } else if options.reasoning_budget.is_some() {
            Some("reasoning budget/live reasoning_end")
        } else if !options.logit_bias.is_empty() {
            Some("logit_bias")
        } else if options.sampler_order.is_some() {
            Some("samplers")
        } else if !options.greedy && options.top_n_sigma > 0.0 {
            Some("top_n_sigma")
        } else if !options.greedy
            && options
                .dynamic_temperature
                .is_some_and(|config| config.range > 0.0)
        {
            Some("dynatemp_range")
        } else {
            None
        };
        if let Some(field) = field {
            return Err(crate::PackageExecutionError::RuntimeSamplingUnavailable {
                field: field.into(),
                reason,
            }
            .into());
        }
    }
    Ok(())
}

pub(crate) struct PreparedTokenPolicy {
    policies: std::collections::BTreeSet<String>,
    options: GenerateOptions,
    prompt: crate::ProcessorArray<TokenId>,
    state: DecodeLoopState,
    chain: ProcessorChain,
    first_preparation: Option<crate::PreparedProcessorChain>,
    output_text_budget: Option<super::generation::GenerationOutputTextBudget>,
    #[cfg(feature = "workflow-test-support")]
    test_gate: Option<crate::test_support::WorkflowSelectionTestGate>,
    finish: Option<FinishReason>,
    stop: Option<GenerationStopReason>,
    control: Option<super::GenerationControl>,
}
impl PreparedTokenPolicy {
    pub(super) fn text_execution(
        &self,
    ) -> Option<&std::sync::Arc<crate::text_execution::PreparedTextExecution>> {
        self.chain.text_execution()
    }
    pub(super) fn publication_preparation(
        &self,
    ) -> Option<&std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>> {
        self.chain.publication_preparation()
    }

    fn prepare(
        runtime: &super::WorkflowRuntime,
        request: &PipelineGenerateRequest,
        abi: AdmittedPolicy<'_>,
        scope: ProcessorAllocationScope,
        text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
    ) -> anyhow::Result<Self> {
        let AdmittedPolicy {
            tokenizer,
            policies,
            vocabulary,
        } = abi;
        let options = request.request.options.clone();
        let prompt = processor_prompt(runtime, request, tokenizer)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        let mut prepared = Self::prepare_selection(
            &options,
            &prompt,
            tokenizer,
            scope,
            text_execution,
            vocabulary,
        )?;
        prepared.policies = policies;
        prepared.control = request.generation_control.clone();
        Ok(prepared)
    }

    /// One canonical processor state for actual accepted output. Proposal
    /// probability rows never enter this history until verification accepts.
    fn prepare_selection(
        options: &GenerateOptions,
        prompt: &[TokenId],
        tokenizer: &Tokenizer,
        scope: ProcessorAllocationScope,
        text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
        vocabulary: SelectionVocabulary,
    ) -> anyhow::Result<Self> {
        let options = options.clone();
        let output_text_budget =
            super::generation::GenerationOutputTextBudget::for_controls(&options);
        let mut funded_prompt = scope
            .allocate::<TokenId>(prompt.len(), crate::ProcessorAllocationRole::History)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        funded_prompt.require_backing_release();
        funded_prompt.as_mut_slice().copy_from_slice(prompt);
        let prompt = funded_prompt;
        let preparation = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            tokenizer,
            &options,
            &scope,
            text_execution.clone(),
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
        let mut chain = crate::processors::build_processor_chain(
            &options,
            Some(tokenizer),
            false,
            preparation,
            scope.clone(),
            Some(vocabulary),
            text_execution.clone(),
        )
        .map_err(crate::ProcessorConfigurationError::classify)?
        // Admitted runtime token policies require commit_only workflows; their
        // callback contract replays the complete table after semantic commit.
        .with_channel_delivery(crate::text_publication::ChannelDelivery::CommitOnly);
        chain.bind_text_execution(text_execution)?;
        let context = if chain.is_empty() {
            crate::ProcessorContext::default()
        } else {
            crate::ProcessorContext {
                prompt_tokens: &prompt,
                generated_tokens: &[],
                generated_text: "",
                step: 0,
            }
        };
        let first_preparation = Some(
            chain
                .prepare(vocabulary.preparation_width(), &context)
                .map_err(crate::ProcessorConfigurationError::classify)?,
        );
        let state = DecodeLoopState::new(0, options.seed, options.top_logprobs, scope);
        Ok(Self {
            policies: Default::default(),
            options,
            prompt,
            state,
            chain,
            first_preparation,
            output_text_budget,
            #[cfg(feature = "workflow-test-support")]
            test_gate: None,
            finish: None,
            stop: None,
            control: None,
        })
    }
}

/// The target distribution after the canonical chain, retained until exactly
/// one accepted token binds its probability record and feedback.
pub(super) struct ProcessedTargetRow {
    logits: LogitsRow,
    probabilities: crate::ProcessorArray<f32>,
    probability_record: Option<crate::decode_loop::ProbabilitySnapshot>,
    step: usize,
    _payload: crate::ProcessorExternalAdmission,
}
impl ProcessedTargetRow {
    pub(super) fn probabilities(&self) -> &[f32] {
        &self.probabilities
    }
    pub(super) fn greedy_token(&self) -> TokenId {
        crate::sampling::sample_greedy(&self.logits)
    }
}
impl PreparedTokenPolicy {
    pub(super) fn finished(&self) -> bool {
        self.finish.is_some() || self.state.step >= self.options.max_new_tokens
    }
    pub(super) fn finish_reason(&self) -> Option<FinishReason> {
        self.finish.clone().or_else(|| {
            (self.state.step >= self.options.max_new_tokens).then_some(FinishReason::MaxTokens)
        })
    }
    pub(super) fn stop_reason(&self) -> Option<GenerationStopReason> {
        self.finish_reason().and_then(|reason| {
            Some(match reason {
                FinishReason::EosToken => GenerationStopReason::EosCommitted,
                FinishReason::Length => GenerationStopReason::ContextExhausted,
                FinishReason::MaxTokens => GenerationStopReason::BudgetExhausted,
                FinishReason::StopSequence { index } => {
                    GenerationStopReason::StopSequence { index }
                }
                FinishReason::PredictionTimeLimit => GenerationStopReason::PredictionTimeLimit,
                FinishReason::IndentationLimit => GenerationStopReason::IndentationLimit,
                FinishReason::ToolCalls => return None,
            })
        })
    }
    pub(super) fn scratch_probabilities(
        &self,
        length: usize,
    ) -> anyhow::Result<crate::ProcessorArray<f32>> {
        self.state
            .allocation_scope
            .allocate(length, crate::ProcessorAllocationRole::Scratch)
    }
    pub(super) fn process_target(&mut self, row: &[f32]) -> anyhow::Result<ProcessedTargetRow> {
        anyhow::ensure!(
            !self.finished(),
            "target distribution requested after the accepted-output budget/stop; end this verification path"
        );
        let vocabulary = self
            .chain
            .sampling_vocabulary()
            .context("runtime token policy lost its admitted sampling output domain")?;
        vocabulary.validate_row(row.len())?;
        #[cfg(feature = "workflow-test-support")]
        if let Some(gate) = &self.test_gate {
            gate.before_selection(self.state.step, self.control.clone());
            if let Some(control) = &self.control {
                control.check(super::GenerationBoundary::BeforeWorkflowNode)?;
            }
        }
        let bytes = row
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|n| u64::try_from(n).ok())
            .context("target processor row byte extent overflow")?;
        let payload = self
            .state
            .allocation_scope
            .reserve_external(bytes, crate::ProcessorAllocationRole::Scratch)?;
        let mut owned = Vec::new();
        owned.try_reserve_exact(row.len()).context(
            "allocate admitted speculative target logits; free Host memory or reduce vocabulary",
        )?;
        owned.extend_from_slice(row);
        let mut logits = LogitsRow::from_host_row(owned);
        let probability_record = crate::decode_loop::ProbabilitySnapshot::capture(
            &self.options,
            &logits,
            &self.state.allocation_scope,
            self.chain.defined_token_ids(),
        )?;
        let context = if self.chain.is_empty() {
            crate::ProcessorContext::default()
        } else {
            crate::ProcessorContext {
                prompt_tokens: &self.prompt,
                generated_tokens: &self.state.generated_tokens,
                generated_text: &self.state.generated_text,
                step: self.state.step,
            }
        };
        let mut prepared = match self
            .first_preparation
            .take()
            .filter(|_| row.len() == vocabulary.preparation_width())
        {
            Some(prepared) => prepared,
            None => self.chain.prepare(logits.len(), &context)?,
        };
        self.chain
            .process_prepared(logits.try_mut()?, &context, &mut prepared)?;
        let mut probabilities = self
            .state
            .allocation_scope
            .allocate::<f32>(logits.len(), crate::ProcessorAllocationRole::Probabilities)?;
        let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        anyhow::ensure!(
            maximum != f32::NEG_INFINITY && !maximum.is_nan(),
            "canonical target processors left no selectable token; make grammar, reasoning and logit_bias mutually satisfiable"
        );
        if maximum == f32::INFINITY || self.options.selects_greedily() {
            probabilities.as_mut_slice()[crate::sampling::sample_greedy(&logits) as usize] = 1.;
        } else {
            let mut total = 0.;
            for (probability, logit) in probabilities.as_mut_slice().iter_mut().zip(logits.iter()) {
                *probability = if logit.is_finite() {
                    (*logit - maximum).exp()
                } else {
                    0.
                };
                total += *probability;
            }
            anyhow::ensure!(
                total.is_finite() && total > 0.,
                "processed target probability normalization failed; inspect non-finite model logits and sampling controls"
            );
            for probability in probabilities.as_mut_slice().iter_mut() {
                *probability /= total;
            }
        }
        Ok(ProcessedTargetRow {
            logits,
            probabilities,
            probability_record,
            step: self.state.step,
            _payload: payload,
        })
    }
    pub(super) fn commit_accepted(
        &mut self,
        mut row: ProcessedTargetRow,
        token: TokenId,
        tokenizer: &Tokenizer,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            row.step == self.state.step,
            "target distribution belongs to accepted-output step {}, current step {}; reprocess the actual accepted prefix",
            row.step,
            self.state.step
        );
        anyhow::ensure!(
            row.probabilities
                .get(token as usize)
                .is_some_and(|p| *p > 0.),
            "verified token {token} has no support after canonical target processors; reject this proposal rather than advancing grammar/reasoning"
        );
        let context = crate::ProcessorContext {
            prompt_tokens: &self.prompt,
            generated_tokens: &self.state.generated_tokens,
            generated_text: &self.state.generated_text,
            step: self.state.step,
        };
        self.chain.on_selected(token, &context)?;
        if let (Some(record), Some(logprobs)) =
            (row.probability_record.take(), self.state.logprobs.as_mut())
        {
            logprobs.push(record.for_token(&row.logits, token)?);
        }
        self.finish = crate::decode_loop::commit_selected_token(
            crate::decode_loop::SelectionObservation::Immediate,
            &mut self.state,
            &self.prompt,
            token,
            &self.options,
            &self.chain,
            tokenizer,
            None,
            None,
        )?;
        // Includes a final UTF-8 replacement/tail emitted at EOS or a token
        // limit. The workflow transaction is still provisional here and no
        // callback or state/effect publication has occurred.
        if let Some(budget) = self.output_text_budget {
            budget.check_append(0, self.state.generated_text.len())?;
        }
        if self.finish.is_none()
            && self
                .options
                .max_context
                .is_some_and(|limit| self.prompt.len().saturating_add(self.state.step) >= limit)
        {
            self.finish = Some(FinishReason::Length);
        }
        Ok(())
    }
}

pub(super) struct HostedTokenPolicy<'a> {
    prepared: PreparedTokenPolicy,
    tokenizer: &'a Tokenizer,
    observer: Option<&'a mut ToolCallStagedOutputObserver>,
}
impl PreparedTokenPolicy {
    pub(super) fn bind<'a>(
        self,
        tokenizer: &'a Tokenizer,
        observer: Option<&'a mut ToolCallStagedOutputObserver>,
    ) -> HostedTokenPolicy<'a> {
        HostedTokenPolicy {
            prepared: self,
            tokenizer,
            observer,
        }
    }
}

/// Mirror the actual public binding precedence before constructing request
/// processors. Explicit prompt tensors override GenerateRequest.prompt; normal
/// session continuation rejoins only when the graph also consumes that prompt.
fn processor_prompt(
    runtime: &super::WorkflowRuntime,
    request: &PipelineGenerateRequest,
    tokenizer: &Tokenizer,
) -> anyhow::Result<Vec<TokenId>> {
    let mut provided = None;
    for (name, input) in &runtime.workflow_spec().inputs {
        if !matches!(
            &input.role,
            onnx_genai_metadata::SemanticInputRole::Runtime {
                role: onnx_genai_metadata::RuntimeInputRole::PromptTokens,
                ..
            }
        ) {
            continue;
        }
        let value = request.inputs.get(name).or_else(|| match &input.source {
            onnx_genai_metadata::WorkflowInputSource::Application { name } => {
                request.inputs.get(name)
            }
            _ => None,
        });
        if let Some(value) = value {
            anyhow::ensure!(
                matches!(value.shape(), [_] | [1, _]),
                "runtime token-policy prompt tensor '{name}' has shape {:?}; provide one rank-one or single-row prompt",
                value.shape()
            );
            anyhow::ensure!(
                matches!(
                    super::device_ops::residency_of(value)?,
                    super::device_ops::Residency::Host
                ),
                "runtime token-policy prompt '{name}' is device-resident; explicitly provide its Host token ids for Rust processors"
            );
            let ids = value
                .to_vec_i64()?
                .into_iter()
                .map(|id| {
                    u32::try_from(id)
                        .context("runtime token-policy prompt contains a token outside u32")
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            if let Some(previous) = &provided {
                anyhow::ensure!(
                    previous == &ids,
                    "multiple declared prompt_tokens inputs provide different token histories; give the runtime selector one unambiguous request prompt or author separate row policies"
                );
            } else {
                provided = Some(ids);
            }
        }
    }
    if let Some(ids) = provided {
        return Ok(ids);
    }
    let mut generation = request.request.clone();
    if let crate::GeneratePrompt::Text(text) = &generation.prompt {
        generation.prompt = crate::GeneratePrompt::TokenIds(
            tokenizer
                .encode(text)
                .map_err(|e| anyhow::anyhow!("encode runtime token-policy prompt: {e}"))?,
        );
    }
    let (generation, _) =
        runtime.continue_session_prompt(generation, request.session_id.as_deref())?;
    match generation.prompt {
        crate::GeneratePrompt::TokenIds(ids) => Ok(ids),
        crate::GeneratePrompt::TokenRows(mut rows) if rows.len() == 1 => Ok(rows.remove(0)),
        _ => anyhow::bail!("runtime token-policy requires one declared target request row"),
    }
}

pub(super) fn prepare_speculative_policy(
    runtime: &super::WorkflowRuntime,
    request: &PipelineGenerateRequest,
    tokenizer: Option<&Tokenizer>,
    scope: ProcessorAllocationScope,
    text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
) -> anyhow::Result<Option<PreparedTokenPolicy>> {
    let Some(tokenizer) = tokenizer else {
        require_hostable_controls(
            &request.request.options,
            false,
            crate::RuntimeSamplingUnavailableReason::MissingTokenizer,
        )?;
        return Ok(None);
    };
    let prompt = processor_prompt(runtime, request, tokenizer)?;
    let vocabulary = runtime
        .plan
        .speculative
        .as_ref()
        .and_then(|contract| {
            runtime
                .workflow_spec()
                .components
                .get(&contract.target)
                .and_then(|component| {
                    component
                        .ports
                        .outputs
                        .get(&contract.verification.target_output.output)
                })
        })
        .and_then(|port| port.shape.last())
        .and_then(|dimension| match dimension {
            onnx_genai_metadata::TensorDimension::Fixed(v) => usize::try_from(*v).ok(),
            _ => None,
        })
        .map_or_else(
            || tokenizer_vocabulary(tokenizer).and_then(SelectionVocabulary::dynamic),
            SelectionVocabulary::fixed,
        )?;
    let mut policy = PreparedTokenPolicy::prepare_selection(
        &request.request.options,
        &prompt,
        tokenizer,
        scope,
        text_execution,
        vocabulary,
    )?;
    policy.control = request.generation_control.clone();
    Ok(Some(policy))
}

enum PreparedWorkflowSelection {
    Interpreted(PreparedInterpretedGeneration),
    CandidateTree {
        request: PipelineGenerateRequest,
        policy: Option<PreparedTokenPolicy>,
        scope: ProcessorAllocationScope,
        text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
    },
    DFlash {
        request: PipelineGenerateRequest,
        policy: Option<PreparedTokenPolicy>,
        scope: ProcessorAllocationScope,
        text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
    },
}
/// Entire request/selection/observer preparation is owned before admission is
/// announced. Execution consumes this value; it cannot rebuild a different
/// grammar, reasoning authority, quota owner or request after SSE has begun.
pub(crate) struct PreparedWorkflowGeneration {
    selection: PreparedWorkflowSelection,
    observer: Option<ToolCallStagedOutputObserver>,
}
#[cfg(feature = "workflow-test-support")]
impl PreparedWorkflowGeneration {
    pub(crate) fn install_test_gate(
        &mut self,
        gate: Option<crate::test_support::WorkflowSelectionTestGate>,
    ) {
        let policy = match &mut self.selection {
            PreparedWorkflowSelection::Interpreted(prepared) => &mut prepared.policy,
            PreparedWorkflowSelection::CandidateTree { policy, .. }
            | PreparedWorkflowSelection::DFlash { policy, .. } => policy,
        };
        if let Some(policy) = policy {
            policy.test_gate = gate;
        }
    }
}

pub(crate) fn prepare_workflow_generation(
    runtime: &super::WorkflowRuntime,
    tokenizer: Option<&Tokenizer>,
    request: PipelineGenerateRequest,
    observer: Option<ToolCallStagedOutputObserver>,
    scope: ProcessorAllocationScope,
    text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
) -> anyhow::Result<PreparedWorkflowGeneration> {
    if (runtime.candidate_tree_diagnostic().is_some() || runtime.dflash_diagnostic().is_some())
        && !supports_runtime_sampling(runtime)
    {
        let reason = if tokenizer.is_none() {
            crate::RuntimeSamplingUnavailableReason::MissingTokenizer
        } else if !matches!(
            runtime.component_execution_residency(),
            Ok(super::device_ops::Residency::Host)
        ) {
            crate::RuntimeSamplingUnavailableReason::NoHostLogitsBoundary
        } else {
            crate::RuntimeSamplingUnavailableReason::GraphOwnedSampler
        };
        require_hostable_controls(&request.request.options, false, reason)?;
    }
    let selection = if runtime.candidate_tree_diagnostic().is_some() {
        if !request.request.options.selects_greedily() {
            runtime
                .plan
                .speculative
                .as_ref()
                .context("candidate-tree sampling has no speculative contract")?
                .admit_sampling()
                .map_err(
                    |reason| crate::PackageExecutionError::RuntimeSamplingUnavailable {
                        field: "sampling".into(),
                        reason: crate::RuntimeSamplingUnavailableReason::SpeculativeDistribution {
                            reason,
                        },
                    },
                )?;
        }
        let policy = prepare_speculative_policy(
            runtime,
            &request,
            tokenizer,
            scope.clone(),
            text_execution.clone(),
        )?;
        PreparedWorkflowSelection::CandidateTree {
            request,
            policy,
            scope,
            text_execution,
        }
    } else if let Some(diagnostic) = runtime.dflash_diagnostic() {
        if !request.request.options.selects_greedily() && !diagnostic.proposal_probabilities {
            return Err(crate::PackageExecutionError::RuntimeSamplingUnavailable {field:"sampling".into(),
                reason:crate::RuntimeSamplingUnavailableReason::SpeculativeDistribution {reason:"DFlash sampling requires a declared actual proposal probability distribution; export truthful q or select greedy verification".into()},
            }.into());
        }
        let policy = prepare_speculative_policy(
            runtime,
            &request,
            tokenizer,
            scope.clone(),
            text_execution.clone(),
        )?;
        PreparedWorkflowSelection::DFlash {
            request,
            policy,
            scope,
            text_execution,
        }
    } else {
        PreparedWorkflowSelection::Interpreted(prepare_interpreted_generation(
            runtime,
            tokenizer,
            request,
            scope,
            text_execution,
        )?)
    };
    Ok(PreparedWorkflowGeneration {
        selection,
        observer,
    })
}
pub(crate) fn run_prepared_workflow_generation(
    runtime: &super::WorkflowRuntime,
    tokenizer: Option<&Tokenizer>,
    mut prepared: PreparedWorkflowGeneration,
    callback: Option<&mut crate::GenerateTokenCallback<'_>>,
) -> anyhow::Result<crate::GenerateResult> {
    match prepared.selection {
        PreparedWorkflowSelection::Interpreted(request) => run_prepared_interpreted_generation(
            runtime,
            tokenizer,
            request,
            prepared.observer.as_mut(),
            callback,
        ),
        PreparedWorkflowSelection::CandidateTree {
            request,
            policy,
            scope,
            text_execution,
        } => runtime.run_candidate_tree_generation(
            request,
            tokenizer,
            prepared.observer.as_mut(),
            callback,
            scope,
            policy,
            text_execution,
        ),
        PreparedWorkflowSelection::DFlash {
            request,
            policy,
            scope,
            text_execution,
        } => runtime.run_dflash_generation(
            request,
            tokenizer,
            prepared.observer.as_mut(),
            callback,
            scope,
            policy,
            text_execution,
        ),
    }
}

/// Owns both request and its processors, preventing a prepared grammar/budget
/// from being reused with another request after admission.
pub(crate) struct PreparedInterpretedGeneration {
    request: PipelineGenerateRequest,
    policy: Option<PreparedTokenPolicy>,
    scope: ProcessorAllocationScope,
    text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
}
pub(crate) fn prepare_interpreted_generation(
    runtime: &super::WorkflowRuntime,
    tokenizer: Option<&Tokenizer>,
    request: PipelineGenerateRequest,
    scope: ProcessorAllocationScope,
    text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
) -> anyhow::Result<PreparedInterpretedGeneration> {
    let abi = admit_policy_abi(runtime.workflow_spec(), tokenizer, || {
        runtime.component_execution_residency()
    })
    .map_err(crate::ProcessorConfigurationError::classify)?;
    require_hostable_controls(
        &request.request.options,
        abi.is_some(),
        crate::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
    )?;
    let policy = abi
        .map(|abi| {
            PreparedTokenPolicy::prepare(
                runtime,
                &request,
                abi,
                scope.clone(),
                text_execution.clone(),
            )
        })
        .transpose()?;
    Ok(PreparedInterpretedGeneration {
        request,
        policy,
        scope,
        text_execution,
    })
}
pub(crate) fn run_prepared_interpreted_generation(
    runtime: &super::WorkflowRuntime,
    tokenizer: Option<&Tokenizer>,
    prepared: PreparedInterpretedGeneration,
    observer: Option<&mut ToolCallStagedOutputObserver>,
    callback: Option<&mut crate::GenerateTokenCallback<'_>>,
) -> anyhow::Result<crate::GenerateResult> {
    let PreparedInterpretedGeneration {
        request,
        policy,
        scope,
        text_execution,
    } = prepared;
    match policy {
        Some(policy) => {
            let mut host = policy.bind(
                tokenizer.context("prepared runtime token-policy lost its package tokenizer")?,
                observer,
            );
            super::generation::run_declared_generation(
                runtime,
                tokenizer,
                request,
                Some(&mut host),
                None,
                callback,
                scope,
                text_execution,
            )
        }
        None => super::generation::run_declared_generation(
            runtime,
            tokenizer,
            request,
            None,
            observer,
            callback,
            scope,
            text_execution,
        ),
    }
}

/// Selection has no physical forward here: its logits were already produced
/// by the actual interpreted graph. Never fabricate a provider execution.
struct SuppliedLogits<'a> {
    prompt: &'a [TokenId],
    context_len: usize,
}
impl DecodeLoopBackend for SuppliedLogits<'_> {
    fn context_len(&self) -> usize {
        self.context_len
    }
    fn processor_prompt_tokens(&self) -> &[TokenId] {
        self.prompt
    }
    fn next_logits(&mut self) -> anyhow::Result<LogitsRow> {
        anyhow::bail!(
            "hosted token selection cannot execute a decoder; provide the declared graph's logits"
        )
    }
    fn commit_token(&mut self, _token: TokenId) -> anyhow::Result<()> {
        Ok(())
    }
}
impl WorkflowNodeHost for HostedTokenPolicy<'_> {
    fn logprobs(&self) -> Option<Vec<crate::TokenLogprob>> {
        self.prepared.state.logprobs.clone()
    }

    fn generation_execution_coverage(&self) -> super::workflow::GenerationExecutionCoverage {
        super::workflow::GenerationExecutionCoverage::InterpretedReceipts
    }

    // Exact invocations are delegated below. Their inputs must still be
    // bound/validated by the ordinary plan, not treated as host-supplied seeds.
    fn hosted_contracts(&self) -> &'static [&'static str] {
        &[]
    }
    fn hosts_invocation(
        &self,
        component: &str,
        _inputs: &std::collections::BTreeMap<String, String>,
        _outputs: &std::collections::BTreeMap<String, String>,
    ) -> bool {
        self.prepared.policies.contains(component)
    }
    fn observe_boundary(&mut self, boundary: super::GenerationBoundary) -> anyhow::Result<()> {
        if let Some(control) = &self.prepared.control {
            control.check(boundary)?;
        }
        Ok(())
    }
    fn validate_generation_tokens(&self, output: &str, tokens: &[TokenId]) -> anyhow::Result<()> {
        super::generation::assert_streams_agree(
            output,
            tokens,
            &self.prepared.state.generated_tokens,
        )
    }

    fn begin_turn(&mut self, _turn: &super::TurnTransaction) -> anyhow::Result<()> {
        if let Some(o) = self.observer.as_deref_mut() {
            o.begin_turn();
        }
        Ok(())
    }
    fn generation_finish_reason(&self) -> Option<FinishReason> {
        self.prepared.finish.clone()
    }
    fn set_generation_finish_reason(&mut self, reason: FinishReason) {
        self.prepared.finish.get_or_insert(reason);
    }
    fn committed_tool_calls(&self) -> Vec<onnx_genai_metadata::ToolCall> {
        self.observer.as_deref().map_or_else(
            Vec::new,
            super::ToolCallStagedOutputObserver::committed_calls,
        )
    }
    fn before_turn_commit(&mut self, _turn: &super::TurnTransaction) -> anyhow::Result<()> {
        self.observe_boundary(super::GenerationBoundary::BeforeWorkflowNode)?;
        let bounded = self
            .prepared
            .finish
            .as_ref()
            .is_some_and(FinishReason::permits_incomplete_channel);
        if let Some(o) = self.observer.as_deref_mut()
            && let StagedOutputObservation::TerminalComplete(calls) =
                o.finish("semantic commit", self.prepared.finish.as_ref())?
            && !bounded
        {
            self.prepared.stop = Some(GenerationStopReason::ToolCallsReady(calls));
            self.prepared.finish = Some(FinishReason::ToolCalls);
        }
        Ok(())
    }
    fn turn_committed(&mut self, _outcome: super::TurnTransactionOutcome) {
        if let Some(o) = self.observer.as_deref_mut() {
            o.commit_turn();
        }
    }
    fn turn_aborted(&mut self, _outcome: super::TurnTransactionOutcome) {
        if let Some(o) = self.observer.as_deref_mut() {
            o.abort_turn();
        }
    }
    fn loop_host_outcome(&self) -> super::workflow::WorkflowLoopHostOutcome {
        self.prepared.stop.clone().map_or(
            super::workflow::WorkflowLoopHostOutcome::Continue,
            super::workflow::WorkflowLoopHostOutcome::Stop,
        )
    }
    fn observe_staged_generation_tokens(&mut self, tokens: &[TokenId]) -> anyhow::Result<()> {
        if let Some(o) = self.observer.as_deref_mut() {
            o.observe_tokens(self.tokenizer, tokens)?;
        }
        Ok(())
    }
    fn execute_contract_node(&mut self, request: WorkflowNodeRequest<'_>) -> anyhow::Result<bool> {
        if request.contract != TOKEN_POLICY_CONTRACT
            || !self.prepared.policies.contains(request.component)
        {
            return Ok(false);
        }
        anyhow::ensure!(
            self.prepared.finish.is_none()
                && self.prepared.state.step < self.prepared.options.max_new_tokens,
            "workflow invoked token selection after this request's generation limit; terminate its loop with the policy's active/done output"
        );
        let source = request
            .inputs
            .get("logits")
            .context("runtime token-policy invocation omitted its logits binding")?;
        let value = request.values.get(source).with_context(||format!("runtime token-policy logits '{source}' is unavailable; bind the real preceding graph output"))?;
        #[cfg(feature = "workflow-test-support")]
        if let Some(gate) = &self.prepared.test_gate {
            gate.before_selection(self.prepared.state.step, self.prepared.control.clone());
        }
        self.observe_boundary(super::GenerationBoundary::AfterDecoderForward)?;
        let shape = value.shape();
        let (sequence, vocab) = match shape {
            [v] if *v > 0 => (1, *v),
            [s, v] if *s > 0 && *v > 0 => (*s, *v),
            [1, s, v] if *s > 0 && *v > 0 => (*s, *v),
            _ => anyhow::bail!(
                "runtime token-policy logits shape {shape:?} is not one nonempty [vocab], [sequence,vocab], or [1,sequence,vocab] row; declare one row or use a batched policy"
            ),
        };
        let vocab =
            usize::try_from(vocab).context("token-policy vocabulary exceeds addressable memory")?;
        let vocabulary = self
            .prepared
            .chain
            .sampling_vocabulary()
            .context("runtime token policy lost its admitted sampling output domain")?;
        vocabulary.validate_row(vocab)?;
        let sequence = usize::try_from(sequence)
            .context("token-policy sequence exceeds addressable memory")?;
        let start = (sequence - 1)
            .checked_mul(vocab)
            .context("token-policy logit row offset overflow")?;
        anyhow::ensure!(
            matches!(
                super::device_ops::residency_of(value)?,
                super::device_ops::Residency::Host
            ),
            "runtime-hosted token-policy requires Host logits for canonical Rust processors; explicitly place the selection boundary on Host rather than implicitly transferring device logits"
        );
        let scratch_values = sequence
            .checked_mul(vocab)
            .and_then(|n| n.checked_add(vocab))
            .context("token-policy scratch extent overflow")?;
        let scratch_bytes = scratch_values
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|n| u64::try_from(n).ok())
            .context("token-policy scratch bytes overflow")?;
        let _scratch = self
            .prepared
            .state
            .allocation_scope
            .reserve_external(scratch_bytes, crate::ProcessorAllocationRole::Scratch)?;
        let data = value
            .to_vec_f32_lossy()
            .context("read declared token-policy logits on the selected execution device")?;
        let row = data
            .get(
                start
                    ..start
                        .checked_add(vocab)
                        .context("token-policy logit row end overflow")?,
            )
            .context("token-policy logits backing does not match its declared extents")?;
        let actual_context = request.execution.selection_context(source);
        let prepared = &mut self.prepared;
        let mut backend = SuppliedLogits {
            prompt: &prepared.prompt,
            context_len: match actual_context {
                Some(context) => context,
                None => prepared
                    .prompt
                    .len()
                    .checked_add(prepared.state.step)
                    .context("token-policy context length overflow")?,
            },
        };
        let mut owned = Vec::new();
        owned.try_reserve_exact(row.len()).context(
            "allocate admitted interpreted target logits; free Host memory or reduce vocabulary",
        )?;
        owned.extend_from_slice(row);
        let rate = request.execution.take_selection(source);
        if rate.is_none() {
            request.execution.uncovered_selection();
        }
        let forward = crate::decode_loop::ForwardOutcome::from_supplied_logits(
            LogitsRow::from_host_row(owned),
            prepared
                .first_preparation
                .take()
                .filter(|_| vocab == vocabulary.preparation_width()),
            rate,
        );
        let (token, mut finish) = select_and_commit_step(
            &mut backend,
            &mut prepared.state,
            &prepared.options,
            &prepared.chain,
            self.tokenizer,
            forward,
            None,
        )?;
        if finish.is_none()
            && prepared
                .options
                .max_context
                .is_some_and(|max| backend.context_len().saturating_add(1) >= max)
        {
            finish = Some(FinishReason::Length);
        }
        prepared.finish = finish;
        let done =
            prepared.finish.is_some() || prepared.state.step >= prepared.options.max_new_tokens;
        for (port, name) in request.outputs {
            let value = match port.as_str() {
                "token" => Value::from_slice_i64(&[i64::from(token)], &[1, 1])?,
                "active" => Value::from_raw_bytes(vec![u8::from(!done)], &[1], DataType::Bool)?,
                "done" => Value::from_raw_bytes(vec![u8::from(done)], &[1], DataType::Bool)?,
                "accepted_len" => Value::from_slice_i64(&[1], &[1])?,
                other => anyhow::bail!(
                    "runtime token-policy cannot produce '{other}'; declare token/active/done/accepted_len"
                ),
            };
            request.values.insert(name.clone(), value);
        }
        Ok(true)
    }
}
impl GenerationCore for HostedTokenPolicy<'_> {
    fn finish(&self) -> Option<FinishReason> {
        self.prepared.finish.clone()
    }
    fn prefix_cache_hit_len(&self) -> usize {
        0
    }
    fn has_probability_reporting(&self) -> bool {
        self.prepared.state.logprobs.is_some()
    }
    fn publication_preparation(
        &self,
    ) -> Option<&std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>> {
        self.prepared.chain.publication_preparation()
    }
    fn timings(&self) -> Option<crate::GenerationTimings> {
        None
    }
    fn committed_tokens(&self) -> &[TokenId] {
        &self.prepared.state.generated_tokens
    }
    fn streams_tokens(&self) -> bool {
        false
    }
    fn host_stop_reason(&self) -> Option<GenerationStopReason> {
        self.prepared.stop.clone()
    }
}

/// Run the same admitted token-policy host while retaining all authored media
/// outputs. Selection and output validation stay inside the interpreter turn.
pub(crate) fn run_structured_generation(
    runtime: &super::WorkflowRuntime,
    request: PipelineGenerateRequest,
    scope: ProcessorAllocationScope,
) -> anyhow::Result<super::PipelineOutputs> {
    let mut request = request;
    let _decoded_text_control =
        crate::decoded_text_control::bind(request.generation_control.as_ref());
    let text_execution = request
        .request
        .options
        .prepare_text_execution(
            runtime.package_tokenizer(),
            &scope,
            crate::text_execution::TextExecutionDemand::IfProjected,
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
    let options = &request.request.options;
    options
        .validate()
        .map_err(crate::ProcessorConfigurationError::classify)?;
    if options.top_logprobs.is_some()
        || options.num_speculative_tokens.is_some()
        || options.speculative_mode.is_some()
    {
        return Err(crate::ProcessorConfigurationError::classify(
            anyhow::anyhow!(
                "structured generation returns declared workflow outputs, not a probability report or speculative execution product; omit top_logprobs/num_speculative_tokens/speculative_mode or use the corresponding declared generation API"
            ),
        ));
    }
    let tokenizer = runtime.package_tokenizer();
    let policies = declared_policies(runtime.workflow_spec())?;
    if policies.len() > 1 {
        return Err(crate::ProcessorConfigurationError::classify(
            anyhow::anyhow!(
                "structured generation has {} delegated token policies; this request supplies one sampling/history policy, so author one causal selection stream or an explicit per-policy control contract instead of sharing its RNG and history across independent samplers",
                policies.len()
            ),
        ));
    }
    if policies.is_empty() {
        require_hostable_controls(
            &request.request.options,
            false,
            crate::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
        )?;
        let o = &request.request.options;
        let defaults = GenerateOptions::default();
        let unsupported = [
            ("temperature", o.temperature != defaults.temperature),
            ("top_k", o.top_k != defaults.top_k),
            ("top_p", o.top_p != defaults.top_p),
            ("seed", o.seed.is_some()),
            (
                "repetition_penalty",
                o.repetition_penalty != defaults.repetition_penalty,
            ),
            (
                "frequency_penalty",
                o.frequency_penalty != defaults.frequency_penalty,
            ),
            (
                "presence_penalty",
                o.presence_penalty != defaults.presence_penalty,
            ),
            ("penalty_window", o.penalty_window.is_some()),
            ("dry", o.dry.is_some()),
            ("mirostat", o.mirostat.is_some()),
            ("xtc", o.xtc.is_some()),
            ("min_p", o.min_p != defaults.min_p),
            ("top_a", o.top_a != defaults.top_a),
            ("typical_p", o.typical_p != defaults.typical_p),
            ("top_n_sigma", o.top_n_sigma > 0.0),
            (
                "dynamic_temperature",
                o.dynamic_temperature.is_some_and(|v| v.range > 0.0),
            ),
            ("stop_sequences", !o.stop_sequences.is_empty()),
            (
                "max_prediction_time",
                o.max_prediction_time.is_some_and(|v| !v.is_zero()),
            ),
            ("minimum_indent", o.minimum_indent > 0),
            ("preserved_tokens", !o.preserved_tokens.is_empty()),
            ("response_projection", o.response_projection.is_some()),
            ("greedy", o.greedy != defaults.greedy),
        ]
        .into_iter()
        .find_map(|(field, changed)| changed.then_some(field));
        if let Some(field) = unsupported {
            return Err(crate::PackageExecutionError::RuntimeSamplingUnavailable {
                field: field.into(),
                reason: crate::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
            }
            .into());
        }
        return runtime.run_workflow_outputs(request);
    }
    validate_structured_selection_edges(runtime.workflow_spec(), &policies)
        .map_err(crate::ProcessorConfigurationError::classify)?;
    let PreparedInterpretedGeneration {
        request,
        policy,
        scope,
        text_execution: _text_execution,
    } = prepare_interpreted_generation(runtime, tokenizer, request, scope, text_execution)?;
    let mut host = policy
        .context("declared token-policy preparation returned no host")?
        .bind(
            tokenizer.context("runtime token-policy requires the package tokenizer")?,
            None,
        );
    let mut plan = super::workflow::WorkflowExecutionPlan::new_hosted(runtime, request, &[])?;
    plan.ensure_single_stream_generation()?;
    let output_name = runtime
        .workflow_spec()
        .outputs
        .iter()
        .find(|(_, output)| output.role == onnx_genai_metadata::WorkflowOutputRole::Tokens)
        .map(|(name, _)| name)
        .context("structured generation requires a declared tokens output")?;
    let (values, rows) = plan.execute_retained_with_host_before_commit(
        &mut Some(&mut host),
        |values, rows, _, host| {
            let tokens =
                super::generation::prepare_generation_token_output(runtime, values, rows, &scope)?;
            host.context("structured token-policy lost its execution host")?
                .validate_generation_tokens(output_name, &tokens)?;
            Ok(())
        },
    )?;
    let publications = std::mem::take(&mut *runtime.worker.last_output_publications.borrow_mut());
    Ok(runtime.package_outputs(values, rows, publications))
}

/// Media follows authored SSA transformation edges; this is not a proof of
/// numerical dependence inside an opaque ONNX component.
fn validate_structured_selection_edges(
    workflow: &WorkflowSpec,
    policies: &std::collections::BTreeSet<String>,
) -> anyhow::Result<()> {
    validate_selection_edges(workflow, policies, SelectionEdgeMode::MediaDependency)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Engine, EngineConfig, EngineDecodeBackend, GenerateConstraint, GeneratePrompt,
        GenerateRequest,
    };
    fn fixture() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/hosted_token_policy")
    }
    fn engine(backend: EngineDecodeBackend) -> Engine {
        Engine::from_dir(
            &fixture(),
            EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
        .unwrap()
    }
    fn copied_fixture() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        for entry in std::fs::read_dir(fixture()).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), root.path().join(entry.file_name())).unwrap();
        }
        root
    }
    fn write_graph_sampler(root: &std::path::Path) {
        std::fs::write(root.join("sampler.onnx.textproto"),r#"ir_version: 10
opset_import { domain: "" version: 21 }
graph {name: "authored_graph_owned_sampler"
 node {input: "logits" output: "token" op_type: "ArgMax" attribute {name: "axis" i: -1 type: INT} attribute {name: "keepdims" i: 1 type: INT}}
 node {output: "active" op_type: "Constant" attribute {name: "value" type: TENSOR t {data_type: 9 dims: 1 int32_data: 1}}}
 input {name: "logits" type {tensor_type {elem_type: 1 shape {dim {dim_value: 1} dim {dim_value: 32}}}}}
 output {name: "token" type {tensor_type {elem_type: 7 shape {dim {dim_value: 1} dim {dim_value: 1}}}}}
 output {name: "active" type {tensor_type {elem_type: 9 shape {dim {dim_value: 1}}}}}
}
"#).unwrap();
    }
    fn request(options: GenerateOptions) -> PipelineGenerateRequest {
        let mut logits = vec![-20.; 32];
        logits[4] = 20.;
        logits[5] = 10.;
        PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![4]),
            options,
        })
        .with_input(
            "request.media",
            Value::from_slice_f32(&logits, &[1, 32]).unwrap(),
        )
    }

    #[cfg(feature = "native-backend")]
    fn capped_native(path: &std::path::Path) -> Engine {
        Engine::from_dir(
            path,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                context_limit: std::num::NonZeroUsize::new(16),
                ..Default::default()
            },
        )
        .unwrap()
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn explicit_global_context_ceiling_stops_real_interpreted_native_generation_and_retries() {
        let root = copied_fixture();
        let path = root.path().join("inference_metadata.yaml");
        let mut document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        document["model"] = serde_json::json!({"max_sequence_length":32});
        std::fs::write(&path, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
        let mut engine = capped_native(root.path());
        assert!(!engine.holds_decode_core());
        for maximum in [None, Some(64)] {
            let mut req = request(GenerateOptions {
                max_new_tokens: 64,
                max_context: maximum,
                stop_on_eos: false,
                ..Default::default()
            });
            req.request.prompt = GeneratePrompt::TokenIds(vec![4; 15]);
            let before = engine.native_component_run_count().unwrap();
            let result = engine.generate_with_pipeline_request(req).unwrap();
            assert_eq!(result.token_ids.len(), 1);
            assert_eq!(result.finish_reason, FinishReason::Length);
            assert!(engine.native_component_run_count().unwrap() > before);
        }
        // The declared prompt_tokens operand is the actual history; an unused
        // GeneratePrompt fallback must not cause a second contradictory cap check.
        let mut overridden = request(GenerateOptions {
            max_new_tokens: 1,
            stop_on_eos: false,
            ..Default::default()
        })
        .with_input(
            "request.prompt",
            Value::from_slice_i64(&[4; 5], &[1, 5]).unwrap(),
        );
        overridden.request.prompt = GeneratePrompt::TokenIds(vec![4; 20]);
        let before = engine.native_component_run_count().unwrap();
        let result = engine.generate_with_pipeline_request(overridden).unwrap();
        assert_eq!(result.token_ids.len(), 1);
        assert!(engine.native_component_run_count().unwrap() > before);
        let mut full = request(GenerateOptions {
            max_new_tokens: 64,
            max_context: Some(64),
            ..Default::default()
        });
        full.request.prompt = GeneratePrompt::TokenIds(vec![4; 16]);
        let before = engine.native_component_run_count().unwrap();
        let error = engine.generate_with_pipeline_request(full).unwrap_err();
        assert!(format!("{error:#}").contains("context_limit"));
        assert_eq!(engine.native_component_run_count().unwrap(), before);
        let retry = engine
            .generate_with_pipeline_request(request(GenerateOptions {
                max_new_tokens: 1,
                stop_on_eos: false,
                ..Default::default()
            }))
            .unwrap();
        assert_eq!(retry.token_ids.len(), 1);
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn interpreted_global_context_ceiling_counts_actual_carried_prompt_before_native_forward() {
        let root = copied_fixture();
        let path = root.path().join("inference_metadata.yaml");
        let mut document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        document["model"] = serde_json::json!({"max_sequence_length":32});
        let workflow = &mut document["pipeline"]["workflow"];
        workflow["inputs"]["package.conversation_bound"] = serde_json::json!({"contract":{"dtype":"int64","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":64});
        let contract = workflow["inputs"]["request.prompt"]["contract"].clone();
        workflow["state"]["conversation"] = serde_json::json!({"contract":contract,"class":"semantic","scope":"session","initializer":"request.prompt","recurrence":{"kind":"bounded","axis":1,"max":"package.conversation_bound"},"management":"runtime","release_boundary":"session","session":{"policy":"exclusive","continuation":{"kind":"prompt_prefix","prompt_input":"request.prompt","tokens_output":"tokens"}}});
        std::fs::write(&path, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
        let mut engine = capped_native(root.path());
        let session = engine.create_session().unwrap();
        engine
            .workflow
            .seed_session_conversation(&session.to_string(), &[4; 15])
            .unwrap();
        let before = engine.native_component_run_count().unwrap();
        let req = request(GenerateOptions {
            max_new_tokens: 64,
            max_context: Some(64),
            stop_on_eos: false,
            ..Default::default()
        })
        .with_session_id(session.to_string());
        let error = engine.generate_with_pipeline_request(req).unwrap_err();
        assert!(format!("{error:#}").contains("carried"));
        assert_eq!(engine.native_component_run_count().unwrap(), before);
        engine
            .workflow
            .seed_session_conversation(&session.to_string(), &[4; 14])
            .unwrap();
        let ambiguous = request(GenerateOptions {
            max_new_tokens: 64,
            ..Default::default()
        })
        .with_session_id(session.to_string())
        .with_input(
            "request.prompt",
            Value::from_slice_i64(&[4], &[1, 1]).unwrap(),
        );
        let error = engine
            .generate_with_pipeline_request(ambiguous)
            .unwrap_err();
        assert!(format!("{error:#}").contains("ambiguous"));
        assert_eq!(engine.native_component_run_count().unwrap(), before);

        let req = request(GenerateOptions {
            max_new_tokens: 64,
            stop_on_eos: false,
            ..Default::default()
        })
        .with_session_id(session.to_string());
        let result = engine.generate_with_pipeline_request(req).unwrap();
        assert_eq!(result.token_ids.len(), 1);
        assert_eq!(result.finish_reason, FinishReason::Length);
        assert!(engine.native_component_run_count().unwrap() > before);
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn configured_generation_ceiling_refuses_graph_owned_sampler_before_native_forward() {
        let root = copied_fixture();
        write_graph_sampler(root.path());
        let path = root.path().join("inference_metadata.yaml");
        let mut document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let select = &mut document["pipeline"]["workflow"]["components"]["select"];
        select.as_object_mut().unwrap().remove("contract");
        select["implementation"] =
            serde_json::json!({"kind":"onnx","artifact":"sampler.onnx.textproto"});
        std::fs::write(&path, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
        let mut engine = capped_native(root.path());
        let before = engine.native_component_run_count().unwrap();
        let error = engine
            .generate_with_pipeline_request(request(GenerateOptions::default()))
            .unwrap_err();
        let error = format!("{error:#}");
        assert!(
            error.contains("context_limit") && error.contains("graph-owned"),
            "{error}"
        );
        assert_eq!(engine.native_component_run_count().unwrap(), before);
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn interpreted_computed_media_runtime_policy_masks_a_real_forbidden_raw_argmax() {
        interpreted_computed_media_runtime_policy_masks_a_real_forbidden_raw_argmax_for_backend(
            EngineDecodeBackend::Native,
        );
    }
    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_interpreted_computed_media_runtime_policy_masks_a_real_forbidden_raw_argmax() {
        interpreted_computed_media_runtime_policy_masks_a_real_forbidden_raw_argmax_for_backend(
            EngineDecodeBackend::Ort,
        );
    }
    fn interpreted_computed_media_runtime_policy_masks_a_real_forbidden_raw_argmax_for_backend(
        backend: EngineDecodeBackend,
    ) {
        {
            let mut engine = engine(backend);
            assert!(
                !engine.holds_decode_core(),
                "fixture must use graph interpretation, not fused decode"
            );
            let result = engine
                .generate_with_pipeline_request(request(GenerateOptions {
                    max_new_tokens: 1,
                    ..Default::default()
                }))
                .unwrap();
            assert_eq!(result.token_ids.as_slice(), [4]);
            for greedy in [true, false] {
                let result = engine
                    .generate_with_pipeline_request(request(GenerateOptions {
                        greedy,
                        temperature: 1.,
                        top_k: 0,
                        top_p: 1.,
                        max_new_tokens: 1,
                        constraint: Some(GenerateConstraint::Regex {
                            pattern: "world".into(),
                            prefix: String::new(),
                        }),
                        ..Default::default()
                    }))
                    .unwrap();
                assert_eq!(result.token_ids.as_slice(), [5]);
                assert_eq!(result.text.trim(), "world");
            }
        }
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn interpreted_policy_budget_zero_one_and_live_end_force_actual_selection() {
        interpreted_policy_budget_zero_one_and_live_end_force_actual_selection_for_backend(
            EngineDecodeBackend::Native,
        );
    }
    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_interpreted_policy_budget_zero_one_and_live_end_force_actual_selection() {
        interpreted_policy_budget_zero_one_and_live_end_force_actual_selection_for_backend(
            EngineDecodeBackend::Ort,
        );
    }
    fn interpreted_policy_budget_zero_one_and_live_end_force_actual_selection_for_backend(
        backend: EngineDecodeBackend,
    ) {
        use crate::reasoning::{ReasoningBudget, ReasoningBudgetSpec};
        let mut engine = engine(backend);
        let tokenizer = Tokenizer::from_file(fixture().join("tokenizer.json")).unwrap();
        for (limit, manual, expected) in [
            (Some(0), false, vec![23, 24, 4]),
            (Some(1), false, vec![4, 23, 24]),
            (None, true, vec![23, 24, 4]),
        ] {
            let budget = ReasoningBudget::resolve(
                &tokenizer,
                ReasoningBudgetSpec {
                    start_sequences: vec![vec![22]],
                    initially_active: false,
                    end_sequences: vec![vec![23, 24]],
                    forced_tokens: vec![],
                    prefix_tokens: vec![22],
                    max_tokens: limit,
                },
            )
            .unwrap();
            if manual {
                budget.control().request_end().unwrap();
            }
            let result = engine
                .generate_with_pipeline_request(request(GenerateOptions {
                    max_new_tokens: 3,
                    reasoning_budget: Some(budget),
                    ..Default::default()
                }))
                .unwrap();
            assert_eq!(result.token_ids.as_slice(), expected);
        }
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn invalid_interpreted_prefix_rejects_before_admission_output_and_nodes_then_retries() {
        invalid_interpreted_prefix_rejects_before_admission_output_and_nodes_then_retries_for_backend(EngineDecodeBackend::Native);
    }
    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_invalid_interpreted_prefix_rejects_before_admission_output_and_nodes_then_retries()
     {
        invalid_interpreted_prefix_rejects_before_admission_output_and_nodes_then_retries_for_backend(EngineDecodeBackend::Ort);
    }
    fn invalid_interpreted_prefix_rejects_before_admission_output_and_nodes_then_retries_for_backend(
        backend: EngineDecodeBackend,
    ) {
        let tokenizer = Tokenizer::from_file(fixture().join("tokenizer.json")).unwrap();
        let scope = crate::ProcessorAllocationScope::standalone(4);
        let error = PreparedTokenPolicy::prepare_selection(
            &GenerateOptions::default(), &[4, 5], &tokenizer, scope.clone(),
                None, SelectionVocabulary::fixed(32).unwrap(),
        ).err().expect("owned two-token prompt must obtain its actual eight Host bytes before processor admission");
        assert!(
            error
                .chain()
                .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
            "prompt payload refusal must retain the canonical typed memory cause: {error:#}"
        );
        let retry = scope
            .allocate::<TokenId>(1, crate::ProcessorAllocationRole::History)
            .expect("refused prompt must leave the same actual quota available for retry");
        assert_eq!(retry.len(), 1);
        drop(retry);
        let mut config = EngineConfig {
            decode_backend: backend,
            ..Default::default()
        };
        config.scheduler.max_total_tokens = 4;
        config.scheduler.max_batch_size = 1;
        let mut engine = Engine::from_dir(&fixture(), config).unwrap();
        for _ in 0..8 {
            let mut admitted = false;
            let mut publications = 0;
            let mut on_admitted = || {
                admitted = true;
            };
            let mut callback = |_event: crate::GenerateToken| {
                publications += 1;
                Ok(())
            };
            let error = engine
                .generate_with_pipeline_callbacks(
                    request(GenerateOptions {
                        max_new_tokens: 1,
                        constraint: Some(GenerateConstraint::Regex {
                            pattern: "world".into(),
                            prefix: "invalid".into(),
                        }),
                        ..Default::default()
                    }),
                    Some(&mut on_admitted),
                    Some(&mut callback),
                )
                .unwrap_err();
            assert!(
                !admitted,
                "invalid prefix must not release a first SSE/admitted frame: {error:#}"
            );
            assert_eq!(publications, 0);
            assert!(
                engine.component_invocations().is_empty(),
                "no stateful or stateless graph may execute before prefix admission"
            );
        }
        let result = engine
            .generate_with_pipeline_request(request(GenerateOptions {
                max_new_tokens: 1,
                ..Default::default()
            }))
            .unwrap();
        assert_eq!(
            result.token_ids.as_slice(),
            [4],
            "failed preparation must return scheduler admission for a valid same-runtime retry"
        );
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn live_end_after_real_graph_forward_and_aborted_turn_restore_effects_and_control_isolation() {
        live_end_after_real_graph_forward_and_aborted_turn_restore_effects_and_control_isolation_for_backend(EngineDecodeBackend::Native);
    }
    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_live_end_after_real_graph_forward_and_aborted_turn_restore_effects_and_control_isolation()
     {
        live_end_after_real_graph_forward_and_aborted_turn_restore_effects_and_control_isolation_for_backend(EngineDecodeBackend::Ort);
    }
    fn live_end_after_real_graph_forward_and_aborted_turn_restore_effects_and_control_isolation_for_backend(
        backend: EngineDecodeBackend,
    ) {
        use crate::reasoning::{ReasoningBudget, ReasoningBudgetSpec};
        let tokenizer = Tokenizer::from_file(fixture().join("tokenizer.json")).unwrap();
        let budget = || {
            ReasoningBudget::resolve(
                &tokenizer,
                ReasoningBudgetSpec {
                    start_sequences: vec![vec![22]],
                    initially_active: false,
                    end_sequences: vec![vec![23, 24]],
                    forced_tokens: vec![],
                    prefix_tokens: vec![22],
                    max_tokens: None,
                },
            )
            .unwrap()
        };
        let mut engine = engine(backend);
        let first = budget();
        let end = first.control();
        let fired = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let observed = std::sync::Arc::clone(&fired);
        let control = super::super::GenerationControl::new().with_checkpoint(move |boundary| {
            if boundary == super::super::GenerationBoundary::AfterDecoderForward
                && !fired.swap(true, std::sync::atomic::Ordering::AcqRel)
            {
                end.request_end()?;
            }
            Ok(())
        });
        let result = engine
            .generate_with_pipeline_request(
                request(GenerateOptions {
                    max_new_tokens: 3,
                    reasoning_budget: Some(first),
                    ..Default::default()
                })
                .with_session_id("effect-session")
                .with_generation_control(control),
            )
            .unwrap();
        assert!(
            observed.load(std::sync::atomic::Ordering::Acquire),
            "live control must be issued after actual graph execution"
        );
        assert_eq!(result.token_ids.as_slice(), [23, 24, 4]);
        // Effect cursors advance once per committed workflow transaction,
        // not once per graph invocation (turn_transaction::stage_effects).
        assert_eq!(engine.component_invocations().get("target"), Some(&3));
        assert_eq!(
            engine.workflow_session_effect_cursor("effect-session", "model_effect"),
            Some(1)
        );
        let failed = budget();
        let failed_end = failed.control();
        let control = super::super::GenerationControl::new().with_checkpoint(move |boundary| {
            if boundary == super::super::GenerationBoundary::AfterDecoderForward {
                failed_end.request_end()?;
                anyhow::bail!("injected failure after actual target graph and staged effect");
            }
            Ok(())
        });
        let mut events = 0;
        let mut callback = |_event: crate::GenerateToken| {
            events += 1;
            Ok(())
        };
        let error = engine
            .generate_with_pipeline_callbacks(
                request(GenerateOptions {
                    max_new_tokens: 3,
                    reasoning_budget: Some(failed),
                    ..Default::default()
                })
                .with_session_id("effect-session")
                .with_generation_control(control),
                None,
                Some(&mut callback),
            )
            .unwrap_err();
        assert!(format!("{error:#}").contains("injected failure"));
        assert_eq!(events, 0);
        assert_eq!(
            engine.workflow_session_effect_cursor("effect-session", "model_effect"),
            Some(1),
            "actual staged graph effect must roll back"
        );
        let retry = engine
            .generate_with_pipeline_request(
                request(GenerateOptions {
                    max_new_tokens: 1,
                    reasoning_budget: Some(budget()),
                    ..Default::default()
                })
                .with_session_id("effect-session"),
            )
            .unwrap();
        assert_eq!(
            retry.token_ids.as_slice(),
            [4],
            "aborted prior turn's live reasoning authority must not close this new turn"
        );
        assert_eq!(
            engine.workflow_session_effect_cursor("effect-session", "model_effect"),
            Some(2)
        );
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn constant_binding_and_declared_auxiliary_generation_never_advertise_complete_metrics() {
        constant_binding_and_declared_auxiliary_generation_never_advertise_complete_metrics_for_backend(EngineDecodeBackend::Native);
    }
    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_constant_binding_and_declared_auxiliary_generation_never_advertise_complete_metrics()
     {
        constant_binding_and_declared_auxiliary_generation_never_advertise_complete_metrics_for_backend(EngineDecodeBackend::Ort);
    }
    fn constant_binding_and_declared_auxiliary_generation_never_advertise_complete_metrics_for_backend(
        backend: EngineDecodeBackend,
    ) {
        use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
        use std::sync::Arc;
        {
            for auxiliary in [false, true] {
                let root = copied_fixture();
                let path = root.path().join("inference_metadata.yaml");
                let mut metadata: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                metadata["schema_version"] = serde_json::json!("v1.22");
                let workflow = &mut metadata["pipeline"]["workflow"];
                workflow["components"]
                    .as_object_mut()
                    .unwrap()
                    .remove("select");
                workflow["components"]["keep_active"] = serde_json::json!({"implementation":{"kind":"binding"},"ports":{"inputs":{"flag":{"dtype":"bool","shape":[1]}},"outputs":{"flag":{"dtype":"bool","shape":[1]}}}});
                workflow["inputs"]["literal.tokens"] = serde_json::json!({"contract":{"dtype":"int64","shape":[1,1]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":4});
                let mut body = vec![
                    serde_json::json!({"kind":"invoke","component":"keep_active","inputs":{"flag":"active"},"outputs":{"flag":"next.active"}}),
                ];
                let emitted = if auxiliary {
                    std::fs::write(
                        root.path().join("aux_tokens.onnx.textproto"),
                        r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"actual_input_preparation"
 node {input:"x" output:"y" op_type:"Identity"}
 input {name:"x" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_value:1}}}}}
 output {name:"y" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_value:1}}}}}
}"#,
                    )
                    .unwrap();
                    workflow["components"]["helper_tokens"] = serde_json::json!({"implementation":{"kind":"onnx","artifact":"aux_tokens.onnx.textproto"},"ports":{"inputs":{"x":{"dtype":"int64","shape":[1,1]}},"outputs":{"y":{"dtype":"int64","shape":[1,1]}},"roles":{"y":"token_ids"}},"contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"input_preparation"}}});
                    body.push(serde_json::json!({"kind":"invoke","component":"helper_tokens","inputs":{"x":"literal.tokens"},"outputs":{"y":"prepared.tokens"}}));
                    "prepared.tokens"
                } else {
                    "literal.tokens"
                };
                body.push(serde_json::json!({"kind":"emit","value":emitted,"output":"tokens","mode":"append"}));
                workflow["steps"] = serde_json::json!([{"kind":"loop","setup":[],"steps":body,"continue_when":"active","max_iterations":"request.limit","termination":"predicate","carried":[{"cell":"active","next":"next.active"}]}]);
                std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
                let mut engine = Engine::from_dir(
                    root.path(),
                    EngineConfig {
                        decode_backend: backend,
                        native_device: Some(crate::NativeDecodeDevice::Cpu),
                        ..Default::default()
                    },
                )
                .unwrap();
                let metrics = Arc::new(ExecutionMetrics::default());
                let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
                let active = metrics.queued();
                active.start().unwrap();
                let result = engine
                    .generate_with_pipeline_request(request(GenerateOptions {
                        max_new_tokens: 1,
                        ..Default::default()
                    }))
                    .unwrap();
                assert_eq!(result.token_ids.as_slice(), [4]);
                let snapshot = metrics.snapshot();
                assert_eq!(snapshot.ordinary_forwards, 0);
                assert_eq!(snapshot.unclassified_forwards, 0);
                assert!(
                    snapshot.incomplete_observations > 0,
                    "{backend:?}, auxiliary={auxiliary}"
                );
                assert_eq!(
                    engine.component_invocations().get("helper_tokens").copied(),
                    auxiliary.then_some(1)
                );
                #[cfg(feature = "native-backend")]
                if backend == EngineDecodeBackend::Native {
                    assert_eq!(
                        engine.native_component_run_count(),
                        Some(u64::from(auxiliary))
                    );
                }
            }
        }
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn real_recurrent_decoder_without_logical_context_executes_but_is_explicitly_uncovered() {
        real_recurrent_decoder_without_logical_context_executes_but_is_explicitly_uncovered_for_backend(EngineDecodeBackend::Native);
    }
    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_real_recurrent_decoder_without_logical_context_executes_but_is_explicitly_uncovered()
     {
        real_recurrent_decoder_without_logical_context_executes_but_is_explicitly_uncovered_for_backend(EngineDecodeBackend::Ort);
    }
    fn real_recurrent_decoder_without_logical_context_executes_but_is_explicitly_uncovered_for_backend(
        backend: EngineDecodeBackend,
    ) {
        use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
        use std::sync::Arc;
        {
            let root = copied_fixture();
            std::fs::write(root.path().join("prepare.onnx.textproto"),r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"prepare_actual_sequence"
 node {input:"ids" output:"prepared" op_type:"Identity"}
 input {name:"ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"sequence"}}}}}
 output {name:"prepared" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"sequence"}}}}}
}"#).unwrap();
            let scores = (0..32)
                .map(|id| {
                    if id == 4 {
                        "float_data:20"
                    } else {
                        "float_data:-20"
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            std::fs::write(root.path().join("recurrent.onnx.textproto"),r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"actual_recurrent_accumulator"
 initializer {name:"scores" dims:1 dims:1 dims:32 data_type:1 __SCORES__}
 initializer {name:"axis" dims:1 data_type:7 int64_data:0}
 node {input:"ids" output:"ids_f32" op_type:"Cast" attribute {name:"to" i:1 type:INT}}
 node {input:"ids_f32" output:"sum" op_type:"ReduceSum" attribute {name:"keepdims" i:0 type:INT}}
 node {input:"sum" input:"axis" output:"row_sum" op_type:"Unsqueeze"}
 node {input:"history" input:"row_sum" output:"next_history" op_type:"Add"}
 input {name:"ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"sequence"}}}}}
 input {name:"history" type {tensor_type {elem_type:1 shape {dim {dim_value:1}}}}}
 output {name:"scores" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:32}}}}}
 output {name:"next_history" type {tensor_type {elem_type:1 shape {dim {dim_value:1}}}}}
}
"#.replace("__SCORES__", &scores)).unwrap();
            let path = root.path().join("inference_metadata.yaml");
            let mut metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            metadata["schema_version"] = serde_json::json!("v1.22");
            let token = serde_json::json!({"dtype":"int64","shape":[1,"Any"],"batch_layout":{"kind":"request_aligned","axis":0}});
            let history = serde_json::json!({"dtype":"float32","shape":[1]});
            let workflow = &mut metadata["pipeline"]["workflow"];
            workflow["effects"] = serde_json::json!({});
            let mut select = workflow["components"]["select"].clone();
            select["ports"]["inputs"]["logits"]["shape"] = serde_json::json!([1, 1, 32]);
            select["ports"]["outputs"]["done"] = serde_json::json!({"dtype":"bool","shape":[1]});
            workflow["components"] = serde_json::json!({
                "prepare":{"implementation":{"kind":"onnx","artifact":"prepare.onnx.textproto"},"ports":{"inputs":{"ids":token.clone()},"outputs":{"prepared":token.clone()}},"contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"input_preparation"}}},
                "decoder":{"implementation":{"kind":"onnx","artifact":"recurrent.onnx.textproto"},"ports":{"inputs":{"ids":token.clone(),"history":history.clone()},"outputs":{"scores":{"dtype":"float32","shape":[1,1,32],"batch_layout":{"kind":"request_aligned","axis":0}},"next_history":history.clone()},"roles":{"ids":"token_ids","scores":"logits"}},"contract":{"id":"onnx-genai.autoregressive-decode","version":"1.0"}},
                "select":select});
            workflow["inputs"]["initial.history"] = serde_json::json!({"contract":history.clone(),"role":{"kind":"opaque"},"source":{"kind":"application","name":"history_seed"},"required":true});
            workflow["inputs"]["sequence.capacity"] = serde_json::json!({"contract":{"dtype":"int64","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":16});
            workflow["state"]["history"] = serde_json::json!({"contract":history,"class":"semantic","scope":"invocation","initializer":"initial.history","recurrence":{"kind":"invariant"},"management":"workflow"});
            workflow["state"]["sequence"] = serde_json::json!({"contract":token,"class":"semantic","scope":"invocation","initializer":"request.prompt","recurrence":{"kind":"bounded","axis":1,"max":"sequence.capacity"},"management":"workflow"});
            workflow["inputs"]["initial.done"] = serde_json::json!({"contract":{"dtype":"bool","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":false});
            workflow["state"]["done"] = serde_json::json!({"contract":{"dtype":"bool","shape":[1]},"class":"semantic","scope":"invocation","initializer":"initial.done","recurrence":{"kind":"invariant"},"management":"workflow"});
            workflow["state"]["history"]["service_group"] = serde_json::json!("accumulator");
            workflow["state"]["history"]["management"] = serde_json::json!("runtime");
            workflow["state"]["history"]["release_boundary"] = serde_json::json!("invocation");
            workflow["state"]["history"]["contract"]["batch_layout"] =
                serde_json::json!({"kind":"request_aligned","axis":0});
            for direction in ["inputs", "outputs"] {
                let port = if direction == "inputs" {
                    "history"
                } else {
                    "next_history"
                };
                workflow["components"]["decoder"]["ports"][direction][port]["batch_layout"] =
                    serde_json::json!({"kind":"request_aligned","axis":0});
            }
            for control in ["active", "done"] {
                workflow["state"][control]["contract"]["batch_layout"] =
                    serde_json::json!({"kind":"request_aligned","axis":0});
                workflow["components"]["select"]["ports"]["outputs"][control]["batch_layout"] =
                    serde_json::json!({"kind":"request_aligned","axis":0});
            }
            let accepted = serde_json::json!({"dtype":"int64","shape":[1],"batch_layout":{"kind":"request_aligned","axis":0}});
            workflow["inputs"]["initial.accepted"] = serde_json::json!({"contract":accepted.clone(),"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":0});
            workflow["state"]["accepted"] = serde_json::json!({"contract":accepted.clone(),"class":"semantic","scope":"invocation","initializer":"initial.accepted","recurrence":{"kind":"invariant"},"management":"workflow"});
            workflow["components"]["select"]["ports"]["outputs"]["accepted_len"] = accepted;
            workflow["serving"] = serde_json::json!({"active":"active","done":"done","accepted_len":"accepted","state_service":{"groups":{"accumulator":{"kind":"recurrent","layout":"scalar_accumulator","update":{"kind":"replace"},"ports":{"decoder":{"history":{"input":"history","output":"next_history"}}}}}}});
            workflow["steps"] = serde_json::json!([{"kind":"loop","setup":[{"kind":"invoke","component":"prepare","inputs":{"ids":"request.prompt"},"outputs":{"prepared":"prepared.prompt"}}],"steps":[{"kind":"invoke","component":"decoder","inputs":{"ids":"sequence","history":"history"},"outputs":{"scores":"actual.logits","next_history":"updated.history"}},{"kind":"invoke","component":"select","inputs":{"logits":"actual.logits"},"outputs":{"token":"selected.token","active":"next.active","done":"next.done","accepted_len":"next.accepted"}},{"kind":"emit","value":"selected.token","output":"tokens","mode":"append"}],"continue_when":"active","max_iterations":"request.limit","termination":"predicate","carried":[{"cell":"active","next":"next.active"},{"cell":"done","next":"next.done"},{"cell":"accepted","next":"next.accepted"},{"cell":"sequence","initial":"prepared.prompt","next":"selected.token"},{"cell":"history","next":"updated.history"}]}]);
            std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
            let mut engine = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(!engine.holds_decode_core());
            assert!(engine.supports_runtime_sampling());
            let metrics = Arc::new(ExecutionMetrics::default());
            let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
            let active = metrics.queued();
            active.start().unwrap();
            let mut input = request(GenerateOptions {
                max_new_tokens: 2,
                ..Default::default()
            });
            input.request.prompt = GeneratePrompt::TokenIds(vec![4, 5, 6]);
            // Runtime-owned recurrent storage is bootstrapped by the caller's
            // declared application input, not an invented scalar/KV seed.
            let input =
                input.with_input("history_seed", Value::from_slice_f32(&[0.0], &[1]).unwrap());
            let result = engine.generate_with_pipeline_request(input).unwrap();
            assert_eq!(result.token_ids.as_slice(), [4, 4]);
            assert_eq!(engine.component_invocations().get("decoder"), Some(&2));
            assert_eq!(engine.component_invocations().get("prepare"), Some(&1));
            #[cfg(feature = "native-backend")]
            if backend == EngineDecodeBackend::Native {
                assert_eq!(engine.native_component_run_count(), Some(3));
            }
            let snapshot = metrics.snapshot();
            assert_eq!(snapshot.unclassified_forwards, 2);
            assert!(snapshot.incomplete_observations > 0);
            assert_eq!(
                snapshot.maximum_context, 0,
                "no physical scalar carry extent may counterfeit logical context3→4"
            );
            assert_eq!(snapshot.ordinary_forwards, 0);
        }
    }

    fn stateless_metrics_fixture(full_prefix: bool) -> tempfile::TempDir {
        let root = copied_fixture();
        std::fs::write(root.path().join("prepare.onnx.textproto"),r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"actual_prefix_identity" node {input:"ids" output:"prepared" op_type:"Identity"}
 input {name:"ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"sequence"}}}}}
 output {name:"prepared" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"sequence"}}}}}
}"#).unwrap();
        let vector = |target| {
            (0..32)
                .map(|id| {
                    if id == target {
                        "float_data:20"
                    } else {
                        "float_data:-20"
                    }
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let (hello, world, bad) = (vector(4), vector(5), vector(25));
        std::fs::write(root.path().join("stateless.onnx.textproto"),r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"actual_prefix_sensitive_decoder"
 initializer {name:"hello" dims:1 dims:1 dims:32 data_type:1 __HELLO__}
 initializer {name:"world" dims:1 dims:1 dims:32 data_type:1 __WORLD__}
 initializer {name:"bad" dims:1 dims:1 dims:32 data_type:1 __BAD__}
 initializer {name:"initial_sum" data_type:1 float_data:15}
 initializer {name:"appended_sum" data_type:1 float_data:19}
 node {input:"ids" output:"ids_f32" op_type:"Cast" attribute {name:"to" i:1 type:INT}}
 node {input:"ids_f32" output:"sum" op_type:"ReduceSum" attribute {name:"keepdims" i:0 type:INT}}
 node {input:"sum" input:"initial_sum" output:"first" op_type:"Equal"}
 node {input:"sum" input:"appended_sum" output:"second" op_type:"Equal"}
 node {input:"first" input:"hello" input:"bad" output:"initial_or_bad" op_type:"Where"}
 node {input:"second" input:"world" input:"initial_or_bad" output:"scores" op_type:"Where"}
 input {name:"ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"sequence"}}}}}
 output {name:"scores" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:32}}}}}
}
"#.replace("__HELLO__", &hello).replace("__WORLD__", &world).replace("__BAD__", &bad)).unwrap();
        std::fs::write(root.path().join("append.onnx.textproto"),r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"actual_full_prefix_append"
 node {input:"prefix" input:"selected" output:"appended" op_type:"Concat" attribute {name:"axis" i:1 type:INT}}
 input {name:"prefix" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"prefix"}}}}}
 input {name:"selected" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_value:1}}}}}
 output {name:"appended" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"appended"}}}}}
}"#).unwrap();
        let path = root.path().join("inference_metadata.yaml");
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        metadata["schema_version"] = serde_json::json!("v1.22");
        let workflow = &mut metadata["pipeline"]["workflow"];
        workflow["effects"] = serde_json::json!({});
        let token = serde_json::json!({"dtype":"int64","shape":[1,"Any"],"batch_layout":{"kind":"request_aligned","axis":0}});
        let mut select = workflow["components"]["select"].clone();
        select["ports"]["inputs"]["logits"]["shape"] = serde_json::json!([1, 1, 32]);
        workflow["components"] = serde_json::json!({"prepare":{"implementation":{"kind":"onnx","artifact":"prepare.onnx.textproto"},"ports":{"inputs":{"ids":token.clone()},"outputs":{"prepared":token.clone()}},"contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"input_preparation"}}},"decoder":{"implementation":{"kind":"onnx","artifact":"stateless.onnx.textproto"},"ports":{"inputs":{"ids":token.clone()},"outputs":{"scores":{"dtype":"float32","shape":[1,1,32],"batch_layout":{"kind":"request_aligned","axis":0}}},"roles":{"ids":"token_ids","scores":"logits"}},"contract":{"id":"onnx-genai.autoregressive-decode","version":"1.0"}},"select":select});
        workflow["inputs"]["sequence.capacity"] = serde_json::json!({"contract":{"dtype":"int64","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":16});
        workflow["state"]["sequence"] = serde_json::json!({"contract":token.clone(),"class":"semantic","scope":"invocation","initializer":"request.prompt","recurrence":{"kind":"bounded","axis":1,"max":"sequence.capacity"},"management":"workflow"});
        let mut body = vec![
            serde_json::json!({"kind":"invoke","component":"decoder","inputs":{"ids":"sequence"},"outputs":{"scores":"actual.logits"}}),
            serde_json::json!({"kind":"invoke","component":"select","inputs":{"logits":"actual.logits"},"outputs":{"token":"selected.token","active":"next.active"}}),
        ];
        let next = if full_prefix {
            workflow["components"]["append"] = serde_json::json!({"implementation":{"kind":"onnx","artifact":"append.onnx.textproto"},"ports":{"inputs":{"prefix":token.clone(),"selected":{"dtype":"int64","shape":[1,1],"batch_layout":{"kind":"request_aligned","axis":0}}},"outputs":{"appended":token.clone()},"roles":{"appended":"token_ids"}},"contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"input_preparation"}}});
            body.push(serde_json::json!({"kind":"invoke","component":"append","inputs":{"prefix":"sequence","selected":"selected.token"},"outputs":{"appended":"full.next"}}));
            "full.next"
        } else {
            "selected.token"
        };
        body.push(serde_json::json!({"kind":"emit","value":"selected.token","output":"tokens","mode":"append"}));
        workflow["steps"] = serde_json::json!([{"kind":"loop","setup":[{"kind":"invoke","component":"prepare","inputs":{"ids":"request.prompt"},"outputs":{"prepared":"prepared.prompt"}}],"steps":body,"continue_when":"active","max_iterations":"request.limit","termination":"predicate","carried":[{"cell":"active","next":"next.active"},{"cell":"sequence","initial":"prepared.prompt","next":next}]}]);
        std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
        root
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn stateless_full_prefix_and_single_token_forgetting_have_distinct_actual_coverage() {
        stateless_full_prefix_and_single_token_forgetting_have_distinct_actual_coverage_for_backend(
            EngineDecodeBackend::Native,
        );
    }
    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_stateless_full_prefix_and_single_token_forgetting_have_distinct_actual_coverage()
     {
        stateless_full_prefix_and_single_token_forgetting_have_distinct_actual_coverage_for_backend(
            EngineDecodeBackend::Ort,
        );
    }
    fn stateless_full_prefix_and_single_token_forgetting_have_distinct_actual_coverage_for_backend(
        backend: EngineDecodeBackend,
    ) {
        use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
        use std::sync::Arc;
        {
            for full_prefix in [false, true] {
                let root = stateless_metrics_fixture(full_prefix);
                let mut engine = Engine::from_dir(
                    root.path(),
                    EngineConfig {
                        decode_backend: backend,
                        native_device: Some(crate::NativeDecodeDevice::Cpu),
                        ..Default::default()
                    },
                )
                .unwrap();
                assert!(!engine.holds_decode_core());
                let metrics = Arc::new(ExecutionMetrics::default());
                let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
                let active = metrics.queued();
                active.start().unwrap();
                let mut input = request(GenerateOptions {
                    max_new_tokens: 2,
                    ..Default::default()
                });
                input.request.prompt = GeneratePrompt::TokenIds(vec![4, 5, 6]);
                let result = engine.generate_with_pipeline_request(input).unwrap();
                assert_eq!(
                    result.token_ids.as_slice(),
                    if full_prefix { &[4, 5] } else { &[4, 25] }
                );
                assert_eq!(engine.component_invocations().get("decoder"), Some(&2));
                #[cfg(feature = "native-backend")]
                if backend == EngineDecodeBackend::Native {
                    assert_eq!(
                        engine.native_component_run_count(),
                        Some(if full_prefix { 5 } else { 3 })
                    );
                }
                let snapshot = metrics.snapshot();
                assert_eq!(snapshot.prompt_tokens, 3);
                assert_eq!(snapshot.predicted_tokens, 2);
                if full_prefix {
                    assert_eq!(snapshot.ordinary_forwards, 2);
                    assert_eq!(snapshot.maximum_context, 4);
                    assert_eq!(snapshot.incomplete_observations, 0);
                    assert_eq!(snapshot.unclassified_forwards, 0);
                    assert_eq!(snapshot.window_generation_steps, 1);
                } else {
                    assert_eq!(snapshot.ordinary_forwards, 1);
                    assert_eq!(snapshot.maximum_context, 3);
                    assert_eq!(snapshot.unclassified_forwards, 1);
                    assert!(snapshot.incomplete_observations > 0);
                }
            }
        }
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn real_hidden_or_auxiliary_target_rows_keep_work_without_forging_logical_rate() {
        real_hidden_or_auxiliary_target_rows_keep_work_without_forging_logical_rate_for_backend(
            EngineDecodeBackend::Native,
        );
    }
    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_real_hidden_or_auxiliary_target_rows_keep_work_without_forging_logical_rate() {
        real_hidden_or_auxiliary_target_rows_keep_work_without_forging_logical_rate_for_backend(
            EngineDecodeBackend::Ort,
        );
    }
    fn real_hidden_or_auxiliary_target_rows_keep_work_without_forging_logical_rate_for_backend(
        backend: EngineDecodeBackend,
    ) {
        use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
        use std::sync::Arc;
        #[derive(Clone, Copy, Debug)]
        enum TargetSource {
            Hidden,
            Auxiliary,
        }
        {
            for source in [TargetSource::Hidden, TargetSource::Auxiliary] {
                let root = stateless_metrics_fixture(true);
                let path = root.path().join("inference_metadata.yaml");
                let mut metadata: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                let workflow = &mut metadata["pipeline"]["workflow"];
                let row = serde_json::json!({"dtype":"float32","shape":[1,1,32],"batch_layout":{"kind":"request_aligned","axis":0}});
                match source {
                    TargetSource::Hidden => {
                        let graph_path = root.path().join("stateless.onnx.textproto");
                        let mut graph = std::fs::read_to_string(&graph_path).unwrap();
                        let anchor = " input {name:\"ids\"";
                        assert_eq!(graph.matches(anchor).count(), 1);
                        graph = graph.replacen(anchor, &format!(" node {{input:\"scores\" output:\"hidden_scores\" op_type:\"Identity\"}}\n{anchor}"),1);
                        let end = graph.rfind('}').unwrap();
                        graph.insert_str(end, r#" output {name:"hidden_scores" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:32}}}}}
"#);
                        std::fs::write(graph_path, graph).unwrap();
                        workflow["components"]["decoder"]["ports"]["outputs"]["hidden_scores"] =
                            row.clone();
                        workflow["components"]["decoder"]["ports"]["roles"]["hidden_scores"] =
                            serde_json::json!("hidden_states");
                        workflow["steps"][0]["steps"][0]["outputs"]["hidden_scores"] =
                            serde_json::json!("target.hidden");
                        workflow["steps"][0]["steps"][1]["inputs"]["logits"] =
                            serde_json::json!("target.hidden");
                    }
                    TargetSource::Auxiliary => {
                        std::fs::write(root.path().join("target_adapter.onnx.textproto"), r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"actual_post_decoder_target_adapter"
 node {input:"x" output:"y" op_type:"Identity"}
 input {name:"x" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:32}}}}}
 output {name:"y" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:32}}}}}
}"#).unwrap();
                        workflow["components"]["target_adapter"] = serde_json::json!({"implementation":{"kind":"onnx","artifact":"target_adapter.onnx.textproto"},"ports":{"inputs":{"x":row.clone()},"outputs":{"y":row}},"contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"feature_encoding"}}});
                        workflow["steps"][0]["steps"].as_array_mut().unwrap().insert(1,serde_json::json!({"kind":"invoke","component":"target_adapter","inputs":{"x":"actual.logits"},"outputs":{"y":"target.transformed"}}));
                        workflow["steps"][0]["steps"][2]["inputs"]["logits"] =
                            serde_json::json!("target.transformed");
                    }
                }
                std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
                let mut engine = Engine::from_dir(
                    root.path(),
                    EngineConfig {
                        decode_backend: backend,
                        native_device: Some(crate::NativeDecodeDevice::Cpu),
                        ..Default::default()
                    },
                )
                .unwrap();
                assert!(!engine.holds_decode_core());
                assert!(engine.supports_runtime_sampling());
                let metrics = Arc::new(ExecutionMetrics::default());
                let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
                let active = metrics.queued();
                active.start().unwrap();
                let mut input = request(GenerateOptions {
                    max_new_tokens: 2,
                    ..Default::default()
                });
                input.request.prompt = GeneratePrompt::TokenIds(vec![4, 5, 6]);
                let result = engine.generate_with_pipeline_request(input).unwrap();
                assert_eq!(
                    result.token_ids.as_slice(),
                    [4, 5],
                    "{backend:?}, {source:?}"
                );
                assert_eq!(engine.component_invocations().get("decoder"), Some(&2));
                assert_eq!(
                    engine
                        .component_invocations()
                        .get("target_adapter")
                        .copied(),
                    matches!(source, TargetSource::Auxiliary).then_some(2)
                );
                #[cfg(feature = "native-backend")]
                if backend == EngineDecodeBackend::Native {
                    assert_eq!(
                        engine.native_component_run_count(),
                        Some(if matches!(source, TargetSource::Auxiliary) {
                            7
                        } else {
                            5
                        })
                    );
                }
                let snapshot = metrics.snapshot();
                assert_eq!(snapshot.ordinary_forwards, 2);
                assert_eq!(snapshot.prompt_tokens, 3);
                assert_eq!(snapshot.maximum_context, 4);
                assert_eq!(snapshot.predicted_tokens, 2);
                assert_eq!(snapshot.unclassified_forwards, 0);
                assert!(
                    snapshot.incomplete_observations > 0,
                    "a hidden/aux row is not a proved target despite byte-identical output"
                );
                assert!(
                    snapshot.predicted_ns > 0 && snapshot.window_generation_ns > 0,
                    "completed known decoder work must survive taint"
                );
                assert_eq!(
                    snapshot.window_generation_steps, 0,
                    "no logical-rate output step may be forged for an unproved target row"
                );
            }
        }
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn graph_owned_sampler_runs_its_authored_graph_and_refuses_rust_masks_before_admission() {
        graph_owned_sampler_runs_its_authored_graph_and_refuses_rust_masks_before_admission_for_backend(EngineDecodeBackend::Native);
    }
    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_graph_owned_sampler_runs_its_authored_graph_and_refuses_rust_masks_before_admission()
     {
        graph_owned_sampler_runs_its_authored_graph_and_refuses_rust_masks_before_admission_for_backend(EngineDecodeBackend::Ort);
    }
    fn graph_owned_sampler_runs_its_authored_graph_and_refuses_rust_masks_before_admission_for_backend(
        backend: EngineDecodeBackend,
    ) {
        {
            let scratch = tempfile::tempdir().unwrap();
            for entry in std::fs::read_dir(fixture()).unwrap() {
                let entry = entry.unwrap();
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
            let path = scratch.path().join("inference_metadata.yaml");
            let mut metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            // An unused declaration is not a selection authority and must not
            // change real graph-owned execution or advertise Rust sampler support.
            metadata["pipeline"]["workflow"]["components"]["unused_binding"] =
                metadata["pipeline"]["workflow"]["components"]["select"].clone();
            let sampler = &mut metadata["pipeline"]["workflow"]["components"]["select"];
            sampler.as_object_mut().unwrap().remove("contract");
            sampler["implementation"] =
                serde_json::json!({"kind":"onnx","artifact":"sampler.onnx.textproto"});
            metadata["pipeline"]["workflow"]["inputs"]["request.offset"] = serde_json::json!({"contract":{"dtype":"int64","shape":[1,1]},"role":{"kind":"opaque"},"source":{"kind":"application","name":"offset"},"required":false,"default":0});
            metadata["pipeline"]["workflow"]["components"]["select"]["ports"]["inputs"]["offset"] =
                serde_json::json!({"dtype":"int64","shape":[1,1]});
            metadata["pipeline"]["workflow"]["steps"][1]["steps"][1]["inputs"]["offset"] =
                serde_json::json!("request.offset");
            std::fs::write(path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
            write_graph_sampler(scratch.path());
            let sampler_path = scratch.path().join("sampler.onnx.textproto");
            let graph = std::fs::read_to_string(&sampler_path).unwrap();
            assert_eq!(
                graph.matches("input: \"logits\" output: \"token\"").count(),
                1
            );
            let graph=graph.replace("input: \"logits\" output: \"token\"","input: \"logits\" output: \"base_token\"")
                .replace(" node {output: \"active\"", " node {input: \"base_token\" input: \"offset\" output: \"token\" op_type: \"Add\"}\n node {output: \"active\"")
                .replace(" input {name: \"logits\"", " input {name: \"offset\" type {tensor_type {elem_type: 7 shape {dim {dim_value: 1} dim {dim_value: 1}}}}}\n input {name: \"logits\"");
            std::fs::write(sampler_path, graph).unwrap();

            let mut engine = Engine::from_dir(
                scratch.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )
            .unwrap();
            let metrics =
                std::sync::Arc::new(crate::execution_metrics::ExecutionMetrics::default());
            let _worker = crate::execution_metrics::ExecutionObservation::Enabled(
                std::sync::Arc::clone(&metrics),
            )
            .enter_worker();
            let active = metrics.queued();
            active.start().unwrap();
            assert!(!engine.supports_runtime_sampling());
            assert_eq!(
                engine
                    .generate_with_pipeline_request(
                        request(GenerateOptions {
                            max_new_tokens: 1,
                            ..Default::default()
                        })
                        .with_session_id("raw-decoder")
                    )
                    .unwrap()
                    .token_ids
                    .as_slice(),
                [4]
            );
            assert!(
                metrics.snapshot().incomplete_observations > 0,
                "actual graph-owned selection cannot be a complete canonical generation observation"
            );
            assert!(
                metrics.snapshot().unclassified_forwards > 0,
                "the authored ONNX sampler really executed without a logical decoder contract"
            );
            let before = engine.component_invocations();
            let mut admitted = false;
            let error = engine
                .generate_with_pipeline_callbacks(
                    request(GenerateOptions {
                        max_new_tokens: 1,
                        constraint: Some(GenerateConstraint::Regex {
                            pattern: "world".into(),
                            prefix: String::new(),
                        }),
                        ..Default::default()
                    }),
                    Some(&mut || admitted = true),
                    None,
                )
                .unwrap_err();
            assert!(!admitted);
            assert_eq!(engine.component_invocations(), before);
            assert!(
                matches!(
                    crate::package_execution_error(&error),
                    Some(crate::PackageExecutionError::RuntimeSamplingUnavailable {
                        reason: crate::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
                        ..
                    })
                ),
                "{error:#}"
            );
            assert_eq!(
                engine
                    .generate_with_pipeline_request(request(GenerateOptions {
                        max_new_tokens: 1,
                        ..Default::default()
                    }))
                    .unwrap()
                    .token_ids
                    .as_slice(),
                [4]
            );
            let mut admitted = false;
            let mut outputs = 0;
            let bad = request(GenerateOptions {
                greedy: true,
                max_new_tokens: 1,
                ..Default::default()
            })
            .with_session_id("raw-decoder")
            .with_input(
                "request.offset",
                Value::from_slice_i64(&[64], &[1, 1]).unwrap(),
            );
            let error = engine
                .generate_with_pipeline_callbacks(
                    bad,
                    Some(&mut || admitted = true),
                    Some(&mut |_| {
                        outputs += 1;
                        Ok(())
                    }),
                )
                .unwrap_err();
            assert!(
                admitted && outputs == 0,
                "actual graph-owned token/decoder error must remain transactional: {error:#}"
            );
            assert!(
                format!("{error:#}").contains("68"),
                "actual ArgMax+offset result must retain its invalid-token cause: {error:#}"
            );
            assert_eq!(
                engine.workflow_session_effect_cursor("raw-decoder", "model_effect"),
                Some(1)
            );
            assert_eq!(
                engine
                    .generate_with_pipeline_request(
                        request(GenerateOptions {
                            greedy: true,
                            max_new_tokens: 1,
                            ..Default::default()
                        })
                        .with_session_id("raw-decoder")
                    )
                    .unwrap()
                    .token_ids
                    .as_slice(),
                [4]
            );
            assert_eq!(
                engine.workflow_session_effect_cursor("raw-decoder", "model_effect"),
                Some(2)
            );
            drop(engine);
            metadata["package"]
                .as_object_mut()
                .unwrap()
                .remove("tokenizer");
            std::fs::remove_file(scratch.path().join("tokenizer.json")).unwrap();
            std::fs::write(
                scratch.path().join("inference_metadata.yaml"),
                serde_json::to_vec_pretty(&metadata).unwrap(),
            )
            .unwrap();
            let mut numeric = Engine::from_dir(
                scratch.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(!numeric.supports_runtime_sampling());
            let result = numeric
                .generate_with_pipeline_request(request(GenerateOptions {
                    greedy: true,
                    max_new_tokens: 1,
                    ..Default::default()
                }))
                .unwrap();
            assert_eq!(result.token_ids.as_slice(), [4]);
            assert!(
                result.text.is_empty(),
                "unused binding must not impose a tokenizer on a real numeric graph-owned profile"
            );
        }
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_interpreted_policy_executes_after_real_ort_load_refusal_in_fresh_process() {
        const CHILD: &str = "NXRT_HOSTED_POLICY_NO_ORT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            struct ChildOwner(std::process::Child);
            impl Drop for ChildOwner {
                fn drop(&mut self) {
                    let _ = self.0.kill();
                    let _ = self.0.wait();
                }
            }
            let logs = tempfile::tempdir().unwrap();
            let stdout = logs.path().join("stdout");
            let stderr = logs.path().join("stderr");
            let missing = logs.path().join("absent-onnxruntime-library");
            let mut child=ChildOwner(std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","pipeline::token_policy::tests::native_interpreted_policy_executes_after_real_ort_load_refusal_in_fresh_process","--nocapture","--test-threads=1"])
                .env(CHILD,"1").env("ONNX_GENAI_ORT_LIB",missing).env_remove("ONNX_GENAI_ORT_LIB_DIR").env_remove("NXRT_ORT_LIB_DIR")
                .stdout(std::fs::File::create(&stdout).unwrap()).stderr(std::fs::File::create(&stderr).unwrap()).spawn().unwrap());
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            let status = loop {
                if let Some(status) = child.0.try_wait().unwrap() {
                    break status;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "Native interpreted child exceeded deadline; owner will kill and reap"
                );
                std::thread::sleep(std::time::Duration::from_millis(10));
            };
            let out = std::fs::read_to_string(stdout).unwrap();
            let err = std::fs::read_to_string(stderr).unwrap();
            assert!(status.success(), "fresh-process stdout={out} stderr={err}");
            assert!(
                out.contains("test result: ok. 1 passed; 0 failed; 0 ignored"),
                "{out}"
            );
            assert!(
                out.contains("actual ORT refusal and Native interpreted token mask verified"),
                "{out}"
            );
            return;
        }
        let error = Engine::from_dir(
            &fixture(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Ort,
                ..Default::default()
            },
        )
        .err()
        .expect("explicit ORT must fail in fresh invalid-library process");
        let message = format!("{error:#}");
        assert!(
            message.contains("ONNX_GENAI_ORT_LIB")
                && message.contains("absent-onnxruntime-library"),
            "{message}"
        );
        let mut engine = engine(EngineDecodeBackend::Native);
        let result = engine
            .generate_with_pipeline_request(request(GenerateOptions {
                max_new_tokens: 1,
                constraint: Some(GenerateConstraint::Regex {
                    pattern: "world".into(),
                    prefix: String::new(),
                }),
                ..Default::default()
            }))
            .unwrap();
        assert_eq!(result.token_ids.as_slice(), [5]);
        assert_eq!(engine.component_invocations().get("target"), Some(&1));
        println!("actual ORT refusal and Native interpreted token mask verified");
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn declared_selection_abi_requires_host_and_tokenizer_even_without_request_controls() {
        declared_selection_abi_requires_host_and_tokenizer_even_without_request_controls_for_backend(EngineDecodeBackend::Native);
    }
    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_declared_selection_abi_requires_host_and_tokenizer_even_without_request_controls()
     {
        declared_selection_abi_requires_host_and_tokenizer_even_without_request_controls_for_backend(EngineDecodeBackend::Ort);
    }
    fn declared_selection_abi_requires_host_and_tokenizer_even_without_request_controls_for_backend(
        backend: EngineDecodeBackend,
    ) {
        let tokenizer = Tokenizer::from_file(fixture().join("tokenizer.json")).unwrap();
        let metadata: serde_json::Value = serde_json::from_slice(
            &std::fs::read(fixture().join("inference_metadata.yaml")).unwrap(),
        )
        .unwrap();
        let workflow: WorkflowSpec =
            serde_json::from_value(metadata["pipeline"]["workflow"].clone()).unwrap();
        // This is a typed capability negative, not execution on an absent GPU.
        let error = admit_policy_abi(&workflow, Some(&tokenizer), || {
            Ok(super::super::device_ops::Residency::Cuda(0))
        })
        .err()
        .expect(
            "declared Host ABI must refuse off-Host ownership without looking at request masks",
        );
        assert!(
            matches!(
                crate::package_execution_error(&error),
                Some(crate::PackageExecutionError::RuntimeSamplingUnavailable {
                    reason: crate::RuntimeSamplingUnavailableReason::NoHostLogitsBoundary,
                    ..
                })
            ),
            "{error:#}"
        );
        let mut provisional = workflow.clone();
        provisional.publication_mode =
            onnx_genai_metadata::WorkflowPublicationMode::ProvisionalRevisions;
        let error = admit_policy_abi(&provisional, Some(&tokenizer), || {
            Ok(super::super::device_ops::Residency::Host)
        })
        .err()
        .expect("known unsupported publication ABI must fail before admission");
        assert!(format!("{error:#}").contains("commit_only"), "{error:#}");
        {
            let root = copied_fixture();
            let path = root.path().join("inference_metadata.yaml");
            let mut metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            metadata["package"]
                .as_object_mut()
                .unwrap()
                .remove("tokenizer");
            std::fs::remove_file(root.path().join("tokenizer.json")).unwrap();
            std::fs::write(path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
            let mut engine = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )
            .unwrap();
            let mut admitted = false;
            let mut outputs = 0;
            let error = engine
                .generate_with_pipeline_callbacks(
                    request(GenerateOptions {
                        greedy: true,
                        max_new_tokens: 1,
                        ..Default::default()
                    }),
                    Some(&mut || admitted = true),
                    Some(&mut |_| {
                        outputs += 1;
                        Ok(())
                    }),
                )
                .unwrap_err();
            assert!(
                !admitted && outputs == 0,
                "default greedy must reject its impossible binding before first frame: {error:#}"
            );
            assert!(engine.component_invocations().is_empty());
            assert!(
                matches!(
                    crate::package_execution_error(&error),
                    Some(crate::PackageExecutionError::RuntimeSamplingUnavailable {
                        reason: crate::RuntimeSamplingUnavailableReason::MissingTokenizer,
                        ..
                    })
                ),
                "{error:#}"
            );
        }
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn explicit_padded_output_extent_runs_authored_native_policy_without_prefix_or_max_input_inference()
    -> anyhow::Result<()> {
        use serde_json::json;
        for lacks_zero in [false, true] {
            let root = copied_fixture();
            let vocab = if lacks_zero {
                json!({"[UNK]":2,"forty":40,"input":200})
            } else {
                json!({"[UNK]":0,"one":1,"two":2,"":4,"input":12,"forty":40})
            };
            let input_id = if lacks_zero { 200 } else { 12 };
            let document = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":{"type":"Fuse"},"model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"}});
            std::fs::write(
                root.path().join("tokenizer.json"),
                serde_json::to_vec(&document)?,
            )?;
            let metadata_path = root.path().join("inference_metadata.yaml");
            let mut metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&metadata_path)?)?;
            fn widen(value: &mut serde_json::Value) {
                match value {
                    serde_json::Value::Array(values) => {
                        for v in values {
                            widen(v);
                        }
                    }
                    serde_json::Value::Object(map) => {
                        for v in map.values_mut() {
                            widen(v);
                        }
                    }
                    v if *v == serde_json::json!(32) => *v = serde_json::json!(64),
                    _ => {}
                }
            }
            widen(&mut metadata);
            metadata["package"]["tokenizer"]["vocab_size"] =
                json!(if lacks_zero { 201 } else { 41 });
            metadata["package"]["tokenizer"]["special_tokens"] =
                json!({"bos_token_id":2,"eos_token_id":[2]});
            std::fs::write(&metadata_path, serde_json::to_vec(&metadata)?)?;
            let graph_path = root.path().join("negate.onnx.textproto");
            let graph = std::fs::read_to_string(&graph_path)?;
            assert!(graph.contains("dim_value: 32"));
            std::fs::write(graph_path, graph.replace("dim_value: 32", "dim_value: 64"))?;
            let tokenizer = Tokenizer::from_file(root.path().join("tokenizer.json"))?;
            assert_eq!(tokenizer.encode("input")?, [input_id]);
            assert_eq!(tokenizer.decode(&[input_id])?, "input");
            assert_eq!(tokenizer.decode(&[40])?, "forty");
            assert!(tokenizer.inner().id_to_token(63).is_none());
            let workflow: WorkflowSpec =
                serde_json::from_value(metadata["pipeline"]["workflow"].clone())?;
            let authority = SelectionVocabulary::for_workflow(&workflow, &tokenizer, None)?;
            assert_eq!(authority, SelectionVocabulary::fixed(64)?);
            assert!(authority.validate_row(63).is_err());
            assert!(SelectionVocabulary::fixed(7)?.validate_row(8).is_err());
            let dynamic = SelectionVocabulary::dynamic(64)?;
            dynamic.validate_tokenizer(&tokenizer)?;
            dynamic.validate_row(41)?;
            dynamic.validate_row(64)?;
            assert!(dynamic.validate_row(65).is_err());
            if lacks_zero {
                assert!(
                    SelectionVocabulary::for_tokenizer(&tokenizer).is_err(),
                    "without an explicit extent do not infer a dynamic cap from input200"
                );
            }
            let contract = crate::byte_stream::ByteStreamContract::resolve_output(
                &tokenizer,
                &Default::default(),
            )?
            .context("explicit Fuse contract")?
            .restrict_output_vocabulary(authority)?;
            assert_eq!(contract.pieces.len(), 64);
            assert_eq!(
                contract.pieces.occupied_len(),
                if lacks_zero { 2 } else { 6 }
            );
            assert_eq!(
                contract.pieces.get(40).map(Vec::as_slice),
                Some(b"forty".as_slice())
            );
            assert!(contract.pieces.get(63).is_none());
            let mut raw = vec![f32::NEG_INFINITY; 64];
            raw[if lacks_zero { 2 } else { 0 }] = 1.;
            raw[40] = 2.;
            raw[63] = 9.;
            let mut engine = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            for source in [crate::LogprobSource::Model, crate::LogprobSource::Processed] {
                let result = engine.generate_with_pipeline_request(
                    PipelineGenerateRequest::new(GenerateRequest {
                        prompt: GeneratePrompt::TokenIds(vec![input_id]),
                        options: GenerateOptions {
                            greedy: true,
                            max_new_tokens: 1,
                            top_logprobs: Some(64),
                            logprob_source: source,
                            ..Default::default()
                        },
                    })
                    .with_input("request.media", Value::from_slice_f32(&raw, &[1, 64])?),
                )?;
                assert_eq!(result.token_ids.as_slice(), [40]);
                assert_eq!(result.text.trim(), "forty");
                assert!(
                    engine
                        .component_invocations()
                        .get("target")
                        .is_some_and(|count| *count > 0)
                );
                assert!(engine.workflow.native_component_run_count().unwrap() > 0);
                let report = result
                    .logprobs
                    .as_ref()
                    .context("actual model/processed report")?
                    .first()
                    .context("actual selected token probability")?;
                let expected = if source == crate::LogprobSource::Model {
                    2. - (9. + (1. + (-7.0_f32).exp() + (-8.0_f32).exp()).ln())
                } else {
                    -(1. + (-1.0_f32).exp()).ln()
                };
                assert!(
                    (report.logprob() - expected).abs() < 1e-5,
                    "source={source:?}: actual={} expected={expected}",
                    report.logprob()
                );
                assert!(report.top().iter().all(|(id, _)| {
                    tokenizer.token_id_inventory().contains(id) && (id as usize) < 64
                }));
                assert_eq!(report.top().len(), if lacks_zero { 2 } else { 6 });
                assert_eq!(report.top().iter().filter(|(id, _)| *id == 40).count(), 1);
            }
            let options = GenerateOptions {
                greedy: true,
                max_new_tokens: 1,
                max_constraint_bytes: 4096,
                constraint: Some(GenerateConstraint::RawLark {
                    grammar: "start: <[40]>".into(),
                }),
                ..Default::default()
            };
            let mut policy = PreparedTokenPolicy::prepare_selection(
                &options,
                &[input_id],
                &tokenizer,
                crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
                None,
                authority,
            )?;
            let selected = policy.process_target(&raw)?;
            assert!(selected.logits[40].is_finite());
            assert!(!selected.logits[63].is_finite());
            let invalid = GenerateOptions {
                constraint: Some(GenerateConstraint::RawLark {
                    grammar: "start: <[63]>".into(),
                }),
                ..options
            };
            let error = PreparedTokenPolicy::prepare_selection(
                &invalid,
                &[input_id],
                &tokenizer,
                crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
                None,
                authority,
            )
            .err()
            .expect("padding row63 is not a model token despite the admitted64 extent");
            assert!(format!("{error:#}").contains("63"));
            let dynamic_options = GenerateOptions {
                greedy: true,
                ..Default::default()
            };
            let chain = crate::processors::build_processor_chain(
                &dynamic_options,
                Some(&tokenizer),
                false,
                None,
                crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
                Some(dynamic),
                None,
            )?;
            for width in [41, 64] {
                let mut row = raw[..width].to_vec();
                assert_eq!(
                    crate::processors::select_next_token(
                        &mut row,
                        &crate::ProcessorContext::default(),
                        &dynamic_options,
                        &chain,
                        0.5
                    )?,
                    40
                );
            }
            assert_eq!(tokenizer.decode(&[input_id])?, "input");
        }
        Ok(())
    }

    fn output_domain_tokenizer(input_only_id: u32) -> (tempfile::TempDir, Tokenizer) {
        use serde_json::json;
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("tokenizer.json");
        let mut vocab = json!({"[UNK]":0,"x":1,"y":2,"[EOS]":3,"a":4,"z":5,"w":6});
        vocab["b"] = json!(input_only_id);
        let value = json!({"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[{"id":3,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,
            "decoder":{"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"String":"ab"},"content":"7"}]},
            "model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"}});
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(path).unwrap();
        (root, tokenizer)
    }
    #[test]
    fn fixed_output_domain_excludes_dense_and_sparse_input_only_literal_witnesses_but_dynamic_keeps_admitted_future_width()
    -> anyhow::Result<()> {
        use serde_json::json;
        for input_only_id in [7, 12] {
            let (_root, tokenizer) = output_domain_tokenizer(input_only_id);
            assert_eq!(tokenizer.encode("b")?, [input_only_id]);
            assert_eq!(tokenizer.decode(&[input_only_id])?, "b");
            assert_eq!(
                crate::tokenization::token_pieces(&tokenizer, &[input_only_id])?,
                [b"b".to_vec()],
                "ordinary WordLevel/Fuse token piece queries keep real input-only IDs"
            );
            let options = GenerateOptions {
                greedy: true,
                max_new_tokens: 2,
                max_constraint_bytes: 4096,
                eos_token_ids: vec![3],
                constraint: Some(GenerateConstraint::JsonSchema {
                    schema: json!({"const":7}).to_string(),
                    prefix: String::new(),
                }),
                ..Default::default()
            };
            let mut fixed = PreparedTokenPolicy::prepare_selection(
                &options,
                &[input_only_id],
                &tokenizer,
                crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
                None,
                SelectionVocabulary::fixed(7)?,
            )?;
            assert_eq!(fixed.prompt.as_slice(), [input_only_id]);
            let mut actual_row = vec![-20.; 7];
            actual_row[4] = 20.;
            let error=fixed.process_target(&actual_row).err().expect("a cannot become7 without a model-generatable b; input-only IDs are not future witnesses");
            assert!(
                fixed.state.generated_tokens.is_empty(),
                "rejected target row must not enter accepted history: {error:#}"
            );
            assert_eq!(
                tokenizer.encode("b")?,
                [input_only_id],
                "rejecting an output must not crop the input tokenizer"
            );
            if input_only_id == 7 {
                let mut dynamic = PreparedTokenPolicy::prepare_selection(
                    &options,
                    &[7],
                    &tokenizer,
                    crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
                    None,
                    SelectionVocabulary::dynamic(8)?,
                )?;
                assert_eq!(
                    tokenizer.decode(&[4, 7])?,
                    "7",
                    "independent tokenizer language witness a→b"
                );
                let contract = crate::byte_stream::ByteStreamContract::resolve_output(
                    &tokenizer,
                    &Default::default(),
                )?
                .context("actual literal decoder contract")?;
                let mut stream = contract.new_state();
                let mut emitted = Vec::new();
                for id in [4usize, 7] {
                    emitted.extend_from_slice(
                        stream
                            .step(&contract.pieces[id], contract.kinds[id], 4096)?
                            .as_ref(),
                    );
                }
                emitted.extend(stream.finish(4096)?);
                assert_eq!(
                    emitted, b"7",
                    "actual streaming contract must match the independent tokenizer witness"
                );
                let first = dynamic
                    .process_target(&actual_row)
                    .context("dynamic initial row7 with admitted future8 and witness4→7")?;
                assert_eq!(
                    first.greedy_token(),
                    4,
                    "current seven-entry row does not narrow the admitted dynamic future maximum8"
                );
                dynamic.commit_accepted(first, 4, &tokenizer)?;
                let mut later_row = vec![-20.; 8];
                later_row[7] = 20.;
                let second = dynamic
                    .process_target(&later_row)
                    .context("dynamic successor row8 after accepted a4")?;
                assert_eq!(second.greedy_token(), 7);
                dynamic.commit_accepted(second, 7, &tokenizer)?;
                assert_eq!(dynamic.state.generated_tokens.as_slice(), [4, 7]);
                assert_eq!(dynamic.state.generated_text.as_str(), "7");
            }
        }
        Ok(())
    }
    #[test]
    fn raw_model_token_grammar_cannot_name_input_only_ids_outside_admitted_output_domain()
    -> anyhow::Result<()> {
        for input_only_id in [7, 12] {
            let (_root, tokenizer) = output_domain_tokenizer(input_only_id);
            assert_eq!(tokenizer.encode("b")?, [input_only_id]);
            for constraint in [
                GenerateConstraint::RawLark {
                    grammar: format!("start: <[{input_only_id}]>"),
                },
                GenerateConstraint::Gbnf {
                    grammar: format!("root ::= <[{input_only_id}]>"),
                    activation: None,
                },
            ] {
                let result = PreparedTokenPolicy::prepare_selection(
                    &GenerateOptions {
                        constraint: Some(constraint),
                        max_new_tokens: 2,
                        max_constraint_bytes: 4096,
                        eos_token_ids: vec![3],
                        ..Default::default()
                    },
                    &[input_only_id],
                    &tokenizer,
                    crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
                    None,
                    SelectionVocabulary::fixed(7)?,
                );
                let error = result.err().expect(
                    "model-token references bind sampled output IDs, not input-only tokenizer IDs",
                );
                let message = format!("{error:#}");
                assert!(
                    message.contains(&input_only_id.to_string()),
                    "name the rejected model token: {message}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn multiple_policy_vocabularies_and_dynamic_provider_width_preserve_one_authority() {
        multiple_policy_vocabularies_and_dynamic_provider_width_preserve_one_authority_for_backend(
            EngineDecodeBackend::Native,
        );
    }
    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_multiple_policy_vocabularies_and_dynamic_provider_width_preserve_one_authority()
     {
        multiple_policy_vocabularies_and_dynamic_provider_width_preserve_one_authority_for_backend(
            EngineDecodeBackend::Ort,
        );
    }
    fn multiple_policy_vocabularies_and_dynamic_provider_width_preserve_one_authority_for_backend(
        backend: EngineDecodeBackend,
    ) {
        use serde_json::json;
        {
            // Alphabetical order differs from execution order. Both actual
            // selections share the same tokenizer and accepted-prefix cursor.
            let root = copied_fixture();
            let path = root.path().join("inference_metadata.yaml");
            let mut metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let workflow = &mut metadata["pipeline"]["workflow"];
            workflow["components"]["a_second"] = workflow["components"]["select"].clone();
            let body = workflow["steps"][1]["steps"].as_array_mut().unwrap();
            body.push(json!({"kind":"invoke","component":"a_second","inputs":{"logits":"actual.logits"},"outputs":{"token":"second.token","active":"second.active"}}));
            body.push(
                json!({"kind":"emit","value":"second.token","output":"tokens","mode":"append"}),
            );
            workflow["steps"][1]["carried"][0]["next"] = json!("second.active");
            std::fs::write(&path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
            let mut config = EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            };
            config.scheduler.max_total_tokens = 4;
            config.scheduler.max_batch_size = 1;
            let mut engine = Engine::from_dir(root.path(), config.clone()).unwrap();
            let result = engine
                .generate_with_pipeline_request(request(GenerateOptions {
                    greedy: true,
                    max_new_tokens: 2,
                    constraint: Some(GenerateConstraint::Regex {
                        pattern: "world world".into(),
                        prefix: String::new(),
                    }),
                    ..Default::default()
                }))
                .unwrap();
            assert_eq!(result.token_ids.as_slice(), [5, 5]);
            assert_eq!(&*result.text, "world world");
            assert_eq!(
                engine.component_invocations().get("target"),
                Some(&1),
                "two declared selections must not fabricate a second decoder forward"
            );
            drop(engine);
            // Input-only tokenizer IDs do not enlarge an explicitly fixed
            // model output head. Coverage is a prefix, not equality of counts.
            let extra = copied_fixture();
            let extra_path = extra.path().join("inference_metadata.yaml");
            let mut extra_metadata = metadata.clone();
            extra_metadata["package"]["tokenizer"]["vocab_size"] = json!(33);
            let token_path = extra.path().join("tokenizer.json");
            let mut tokens: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&token_path).unwrap()).unwrap();
            tokens["model"]["vocab"]["input-only"] = json!(32);
            std::fs::write(&token_path, serde_json::to_vec_pretty(&tokens).unwrap()).unwrap();
            std::fs::write(
                extra_path,
                serde_json::to_vec_pretty(&extra_metadata).unwrap(),
            )
            .unwrap();
            let tokenizer = Tokenizer::from_file(token_path).unwrap();
            assert_eq!(tokenizer_vocabulary(&tokenizer).unwrap(), 33);
            let mut extra_engine = Engine::from_dir(extra.path(), config.clone()).unwrap();
            let result = extra_engine
                .generate_with_pipeline_request(request(GenerateOptions {
                    greedy: true,
                    max_new_tokens: 2,
                    constraint: Some(GenerateConstraint::Regex {
                        pattern: "world world".into(),
                        prefix: String::new(),
                    }),
                    ..Default::default()
                }))
                .unwrap();
            assert_eq!(result.token_ids.as_slice(), [5, 5]);
            assert_eq!(&*result.text, "world world");
            drop(extra_engine);
            let mut duplicate = metadata.clone();
            duplicate["pipeline"]["workflow"]["inputs"]["request.duplicate"] = json!({"contract":{"dtype":"bool","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"application","name":"duplicate"},"required":false,"default":false});
            duplicate["pipeline"]["workflow"]["outputs"]["tokens"]["contract"]["batch_layout"] =
                json!({"kind":"request_aligned","axis":0});
            duplicate["pipeline"]["workflow"]["steps"][1]["steps"].as_array_mut().unwrap().push(json!({"kind":"emit","value":"selected.token","output":"tokens","mode":"append","when":"request.duplicate"}));
            std::fs::write(&path, serde_json::to_vec_pretty(&duplicate).unwrap()).unwrap();
            let mut duplicate_engine = Engine::from_dir(root.path(), config.clone()).unwrap();
            let duplicate_request = |enabled| {
                request(GenerateOptions {
                    greedy: true,
                    max_new_tokens: 2,
                    constraint: Some(GenerateConstraint::Regex {
                        pattern: "world world".into(),
                        prefix: String::new(),
                    }),
                    ..Default::default()
                })
                .with_session_id("duplicate-session")
                .with_input(
                    "request.duplicate",
                    Value::from_raw_bytes(vec![u8::from(enabled)], &[1], DataType::Bool).unwrap(),
                )
            };
            assert_eq!(
                duplicate_engine
                    .generate_with_pipeline_request(duplicate_request(false))
                    .unwrap()
                    .token_ids
                    .as_slice(),
                [5, 5]
            );
            assert_eq!(
                duplicate_engine
                    .workflow_session_effect_cursor("duplicate-session", "model_effect"),
                Some(1)
            );
            let mut output = 0;
            let error = duplicate_engine
                .generate_with_pipeline_callbacks(
                    duplicate_request(true),
                    None,
                    Some(&mut |_| {
                        output += 1;
                        Ok(())
                    }),
                )
                .unwrap_err();
            assert!(
                format!("{error:#}").contains("must be the same stream"),
                "{error:#}"
            );
            assert_eq!(output, 0);
            assert_eq!(
                duplicate_engine
                    .workflow_session_effect_cursor("duplicate-session", "model_effect"),
                Some(1),
                "stream mismatch must be detected before semantic effect commit"
            );
            assert_eq!(
                duplicate_engine
                    .generate_with_pipeline_request(duplicate_request(false))
                    .unwrap()
                    .token_ids
                    .as_slice(),
                [5, 5]
            );
            assert_eq!(
                duplicate_engine
                    .workflow_session_effect_cursor("duplicate-session", "model_effect"),
                Some(2)
            );
            drop(duplicate_engine);
            // A genuinely separate provider emits the conflicting width. Its
            // edge is internally valid; the shared selection ABI is not.
            metadata["pipeline"]["workflow"]["components"]["a_second"]["ports"]["inputs"]["logits"]
                ["shape"] = json!([1, 64]);
            metadata["pipeline"]["workflow"]["components"]["other_target"] = json!({"implementation":{"kind":"onnx","artifact":"other.onnx.textproto"},"ports":{"inputs":{},"outputs":{"logits":{"dtype":"float32","shape":[1,64]}}}});
            let body = metadata["pipeline"]["workflow"]["steps"][1]["steps"]
                .as_array_mut()
                .unwrap();
            body.insert(3,json!({"kind":"invoke","component":"other_target","inputs":{},"outputs":{"logits":"other.logits"}}));
            body[4]["inputs"]["logits"] = json!("other.logits");
            let data = (0..64)
                .map(|_| "float_data: 0")
                .collect::<Vec<_>>()
                .join(" ");
            std::fs::write(root.path().join("other.onnx.textproto"),format!(r#"ir_version: 10
opset_import {{domain: "" version: 21}}
graph {{name: "explicit_other_vocabulary"
 node {{output: "logits" op_type: "Constant" attribute {{name: "value" type: TENSOR t {{data_type: 1 dims: 1 dims: 64 {data}}}}}}}
 output {{name: "logits" type {{tensor_type {{elem_type: 1 shape {{dim {{dim_value: 1}} dim {{dim_value: 64}}}}}}}}}}
}}
"#)).unwrap();
            metadata["package"]["tokenizer"]["vocab_size"] = json!(64);
            let tokenizer_path = root.path().join("tokenizer.json");
            let mut tokens: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&tokenizer_path).unwrap()).unwrap();
            for id in 32..64 {
                tokens["model"]["vocab"][format!("extra-{id}")] = json!(id);
            }
            std::fs::write(tokenizer_path, serde_json::to_vec_pretty(&tokens).unwrap()).unwrap();
            std::fs::write(&path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
            let mut engine = Engine::from_dir(root.path(), config.clone()).unwrap();
            let mut admitted = false;
            let error = engine
                .generate_with_pipeline_callbacks(
                    request(GenerateOptions {
                        greedy: true,
                        max_new_tokens: 2,
                        ..Default::default()
                    }),
                    Some(&mut || admitted = true),
                    None,
                )
                .unwrap_err();
            assert!(
                !admitted && engine.component_invocations().is_empty(),
                "fixed vocab conflict must fail before prepare/admission/nodes: {error:#}"
            );
            assert!(
                format!("{error:#}").contains("fixed vocabulary conflict")
                    && format!("{error:#}").contains("'a_second'=64")
                    && format!("{error:#}").contains("'select'=32"),
                "{error:#}"
            );
            // Dynamic signatures admit the known tokenizer, then validate each
            // actual provider row while its effects and output are provisional.
            let dynamic = copied_fixture();
            let path = dynamic.path().join("inference_metadata.yaml");
            let mut metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            fn loosen(value: &mut serde_json::Value) {
                if let Some(object) = value.as_object_mut() {
                    if object.get("dtype").and_then(|v| v.as_str()) == Some("float32")
                        && object.get("shape") == Some(&serde_json::json!([1, 32]))
                    {
                        object.insert("shape".into(), serde_json::json!([1, "Any"]));
                    }
                    for child in object.values_mut() {
                        loosen(child);
                    }
                } else if let Some(array) = value.as_array_mut() {
                    for child in array {
                        loosen(child);
                    }
                }
            }
            loosen(&mut metadata);
            std::fs::write(&path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
            let model = dynamic.path().join("negate.onnx.textproto");
            let text = std::fs::read_to_string(&model).unwrap();
            // Edit the declared ONNX port types, independently of TextFormat
            // layout and inferred IR facts. Preserve all other protobuf fields.
            use onnx_runtime_ir::onnx::{tensor_shape_proto::dimension, type_proto};
            let mut authored = onnx_std::textproto::from_textproto(&text)
                .unwrap()
                .to_proto()
                .unwrap();
            let graph = authored.graph.as_mut().unwrap();
            assert_eq!(graph.input.len(), 1);
            assert_eq!(graph.output.len(), 1);
            for value in graph.input.iter_mut().chain(&mut graph.output) {
                let Some(type_proto::Value::TensorType(tensor)) =
                    value.r#type.as_mut().unwrap().value.as_mut()
                else {
                    panic!("Neg policy ports must be tensors")
                };
                let shape = tensor.shape.as_mut().unwrap();
                assert_eq!(shape.dim.len(), 2);
                assert_eq!(shape.dim[0].value, Some(dimension::Value::DimValue(1)));
                assert_eq!(shape.dim[1].value, Some(dimension::Value::DimValue(32)));
                shape.dim[1].value = Some(dimension::Value::DimParam("vocabulary".into()));
            }
            let authored = onnx_std::Model::from_proto(authored).unwrap();
            std::fs::write(model, onnx_std::textproto::to_textproto(&authored).unwrap()).unwrap();
            let mut engine = Engine::from_dir(dynamic.path(), config).unwrap();
            let options = GenerateOptions {
                greedy: true,
                max_new_tokens: 1,
                ..Default::default()
            };
            assert_eq!(
                engine
                    .generate_with_pipeline_request(
                        request(options.clone()).with_session_id("width-session")
                    )
                    .unwrap()
                    .token_ids
                    .as_slice(),
                [4]
            );
            assert_eq!(
                engine.workflow_session_effect_cursor("width-session", "model_effect"),
                Some(1)
            );
            let mut smaller = vec![-20.; 16];
            smaller[4] = 20.;
            let small = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![4]),
                options: options.clone(),
            })
            .with_input(
                "request.media",
                Value::from_slice_f32(&smaller, &[1, 16]).unwrap(),
            )
            .with_session_id("width-session");
            assert_eq!(
                engine
                    .generate_with_pipeline_request(small)
                    .unwrap()
                    .token_ids
                    .as_slice(),
                [4]
            );
            assert_eq!(
                engine.workflow_session_effect_cursor("width-session", "model_effect"),
                Some(2)
            );
            let saw = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let count = saw.clone();
            let control = super::super::GenerationControl::new().with_checkpoint(move |boundary| {
                if boundary == super::super::GenerationBoundary::AfterDecoderForward {
                    count.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                }
                Ok(())
            });
            let bad = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![4]),
                options: options.clone(),
            })
            .with_input(
                "request.media",
                Value::from_slice_f32(&[1.; 64], &[1, 64]).unwrap(),
            )
            .with_session_id("width-session")
            .with_generation_control(control);
            let mut admitted = false;
            let mut output = 0;
            let error = engine
                .generate_with_pipeline_callbacks(
                    bad,
                    Some(&mut || admitted = true),
                    Some(&mut |_| {
                        output += 1;
                        Ok(())
                    }),
                )
                .unwrap_err();
            assert!(
                admitted && saw.load(std::sync::atomic::Ordering::Acquire) == 1,
                "dynamic bad row must be an actual provider result, not a preflight fake: {error:#}"
            );
            assert_eq!(output, 0);
            assert!(
                format!("{error:#}").contains("vocabulary 64")
                    && format!("{error:#}").contains("admitted dynamic output bound 32"),
                "{error:#}"
            );
            assert_eq!(
                engine.workflow_session_effect_cursor("width-session", "model_effect"),
                Some(2),
                "bad actual row must not commit state/effect/output"
            );
            assert_eq!(
                engine
                    .generate_with_pipeline_request(
                        request(options).with_session_id("width-session")
                    )
                    .unwrap()
                    .token_ids
                    .as_slice(),
                [4]
            );
            assert_eq!(
                engine.workflow_session_effect_cursor("width-session", "model_effect"),
                Some(3),
                "same owner and quota must retry after the aborted provider row"
            );
        }
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn mixed_selection_branches_refuse_early_and_owned_branches_execute_both_paths() {
        mixed_selection_branches_refuse_early_and_owned_branches_execute_both_paths_for_backend(
            EngineDecodeBackend::Native,
        );
    }
    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_mixed_selection_branches_refuse_early_and_owned_branches_execute_both_paths() {
        mixed_selection_branches_refuse_early_and_owned_branches_execute_both_paths_for_backend(
            EngineDecodeBackend::Ort,
        );
    }
    fn mixed_selection_branches_refuse_early_and_owned_branches_execute_both_paths_for_backend(
        backend: EngineDecodeBackend,
    ) {
        use serde_json::json;
        {
            let root = copied_fixture();
            let path = root.path().join("inference_metadata.yaml");
            let mut metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let workflow = &mut metadata["pipeline"]["workflow"];
            workflow["components"]["other_select"] = workflow["components"]["select"].clone();
            workflow["inputs"]["request.branch"] = json!({"contract":{"dtype":"bool","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"application","name":"branch"},"required":false,"default":true});
            let branch = |component: &str, prefix: &str| json!({"kind":"sequence","steps":[{"kind":"invoke","component":component,"inputs":{"logits":"actual.logits"},"outputs":{"token":format!("{prefix}.token"),"active":format!("{prefix}.active")}},{"kind":"emit","value":format!("{prefix}.token"),"output":"tokens","mode":"append"}]});
            let target = workflow["steps"][1]["steps"][0].clone();
            workflow["steps"][1]["steps"] = json!([target,{"kind":"branch","predicate":"request.branch","cases":{"true":branch("select","yes")},"default":branch("other_select","no"),"outputs":{"joined.active":{"cases":{"true":"yes.active"},"default":"no.active"}}}]);
            workflow["steps"][1]["carried"][0]["next"] = json!("joined.active");
            std::fs::write(&path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
            let config = EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            };
            let mut engine = Engine::from_dir(root.path(), config.clone()).unwrap();
            for flag in [true, false] {
                let mut input = request(GenerateOptions {
                    greedy: true,
                    max_new_tokens: 1,
                    constraint: Some(GenerateConstraint::Regex {
                        pattern: "world".into(),
                        prefix: String::new(),
                    }),
                    ..Default::default()
                });
                input = input.with_input(
                    "request.branch",
                    Value::from_raw_bytes(vec![u8::from(flag)], &[1], DataType::Bool).unwrap(),
                );
                let result = engine.generate_with_pipeline_request(input).unwrap();
                assert_eq!(result.token_ids.as_slice(), [5]);
                assert_eq!(&*result.text, "world");
            }
            drop(engine);
            let component = &mut metadata["pipeline"]["workflow"]["components"]["other_select"];
            component.as_object_mut().unwrap().remove("contract");
            component["implementation"] =
                json!({"kind":"onnx","artifact":"sampler.onnx.textproto"});
            write_graph_sampler(root.path());
            std::fs::write(path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
            let mut engine = Engine::from_dir(root.path(), config).unwrap();
            assert!(!engine.supports_runtime_sampling());
            for flag in [true, false] {
                let input = request(GenerateOptions {
                    greedy: true,
                    max_new_tokens: 1,
                    ..Default::default()
                })
                .with_input(
                    "request.branch",
                    Value::from_raw_bytes(vec![u8::from(flag)], &[1], DataType::Bool).unwrap(),
                );
                let mut admitted = false;
                let mut output = 0;
                let error = engine
                    .generate_with_pipeline_callbacks(
                        input,
                        Some(&mut || admitted = true),
                        Some(&mut |_| {
                            output += 1;
                            Ok(())
                        }),
                    )
                    .unwrap_err();
                assert!(
                    !admitted && output == 0 && engine.component_invocations().is_empty(),
                    "mixed final-selection ownership must reject even default greedy before any branch executes: {error:#}"
                );
                assert!(format!("{error:#}").contains("mixed-branch"), "{error:#}");
            }
        }
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod structured_tests {
    use super::*;
    fn fixture() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/speech_sampled")
    }
    fn engine(path: &std::path::Path) -> crate::Engine {
        crate::Engine::from_dir(
            path,
            crate::EngineConfig {
                decode_backend: crate::EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                limits: crate::ResourceLimits {
                    host_ram_limit: crate::ResourceLimit::Bytes(16 * 1024 * 1024),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap()
    }
    fn request() -> PipelineGenerateRequest {
        PipelineGenerateRequest::new(crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(vec![0]),
            options: GenerateOptions {
                max_new_tokens: 1,
                temperature: 0.0,
                repetition_penalty: 2.0,
                ..Default::default()
            },
        })
    }
    #[test]
    fn structured_policy_native_cancel_after_real_logits_then_retry_returns_actual_pcm() {
        let mut engine = engine(&fixture());
        let observed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fired = observed.clone();
        let control = super::super::GenerationControl::new().with_checkpoint(move |boundary| {
            if boundary == super::super::GenerationBoundary::AfterDecoderForward {
                fired.store(true, std::sync::atomic::Ordering::SeqCst);
                anyhow::bail!("cancel after actual speech logits before selection");
            }
            Ok(())
        });
        let error = engine
            .run_generation_outputs(request().with_generation_control(control))
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("cancel after actual speech logits"));
        assert!(observed.load(std::sync::atomic::Ordering::SeqCst));
        assert!(engine.take_committed_workflow_publications().is_empty());
        let outputs = engine.run_generation_outputs(request()).unwrap();
        let audio = engine
            .structured_output_for_role(&outputs, onnx_genai_metadata::WorkflowOutputRole::Audio)
            .unwrap();
        assert_eq!(audio.to_vec_f32_lossy().unwrap(), [0.5]);
        let tokens = engine
            .structured_output_for_role(&outputs, onnx_genai_metadata::WorkflowOutputRole::Tokens)
            .unwrap();
        assert_eq!(tokens.to_vec_i64().unwrap(), [1]);
    }
    #[test]
    fn structured_graph_owned_controls_report_actual_field_before_execution() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/speech_wav");
        for package in [path.as_path(), fixture().as_path()] {
            let mut invalid_engine = engine(package);
            for field in ["max_new_tokens", "top_n_sigma", "frequency_penalty"] {
                let mut req = request();
                req.request.options = GenerateOptions::default();
                match field {
                    "max_new_tokens" => req.request.options.max_new_tokens = 0,
                    "top_n_sigma" => req.request.options.top_n_sigma = f32::NAN,
                    "frequency_penalty" => req.request.options.frequency_penalty = f32::INFINITY,
                    _ => unreachable!(),
                }
                let error = invalid_engine.run_generation_outputs(req).err().unwrap();
                assert!(
                    error
                        .chain()
                        .any(|cause| cause.is::<crate::ProcessorConfigurationError>()),
                    "{error:#}"
                );
                assert!(format!("{error:#}").contains(field), "{error:#}");
                assert!(invalid_engine.component_invocations().is_empty());
                assert!(
                    invalid_engine
                        .take_committed_workflow_publications()
                        .is_empty()
                );
            }
        }
        let mut engine = engine(&path);
        for field in [
            "frequency_penalty",
            "presence_penalty",
            "min_p",
            "max_prediction_time",
            "minimum_indent",
            "stop_sequences",
        ] {
            let mut req = request();
            req.request.options = GenerateOptions::default();
            match field {
                "frequency_penalty" => req.request.options.frequency_penalty = 1.0,
                "presence_penalty" => req.request.options.presence_penalty = 1.0,
                "min_p" => req.request.options.min_p = 0.5,
                "max_prediction_time" => {
                    req.request.options.max_prediction_time =
                        Some(std::time::Duration::from_secs(1))
                }
                "minimum_indent" => req.request.options.minimum_indent = 1,
                "stop_sequences" => {
                    req.request.options.stop_sequences = vec![crate::StopSequence::Tokens(vec![1])]
                }
                _ => unreachable!(),
            }
            let error = engine.run_generation_outputs(req).err().unwrap();
            let capability = error
                .chain()
                .find_map(|cause| cause.downcast_ref::<crate::PackageExecutionError>())
                .unwrap();
            assert!(
                matches!(capability,crate::PackageExecutionError::RuntimeSamplingUnavailable{field:actual,..} if actual==field),
                "{error:#}"
            );
            assert!(engine.component_invocations().is_empty());
        }
    }

    #[test]
    fn structured_policy_full_host_admission_refusal_preserves_ledger_and_retry() {
        use onnx_runtime_memory_api::Tier;
        let mut engine = engine(&fixture());
        let scope = engine.processor_allocation_scope().unwrap();
        let memory = scope.memory_governor();
        let before = memory.used(Tier::Host);
        let pressure = scope
            .reserve_external(
                memory.available(Tier::Host),
                crate::ProcessorAllocationRole::Scratch,
            )
            .unwrap();
        let full = memory.used(Tier::Host);
        let error = engine.run_generation_outputs(request()).err().unwrap();
        assert_eq!(
            memory.used(Tier::Host),
            full,
            "failed preparation must refund all partial numeric owners while its error remains alive: {error:#}"
        );
        assert!(engine.take_committed_workflow_publications().is_empty());
        drop(pressure);
        assert_eq!(memory.used(Tier::Host), before);
        let outputs = engine.run_generation_outputs(request()).unwrap();
        assert_eq!(
            engine
                .structured_output_for_role(
                    &outputs,
                    onnx_genai_metadata::WorkflowOutputRole::Audio
                )
                .unwrap()
                .to_vec_f32_lossy()
                .unwrap(),
            [0.5]
        );
    }

    #[test]
    fn structured_policy_rejects_independent_policies_and_disconnected_audio_before_publication() {
        for independent in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            for item in std::fs::read_dir(fixture()).unwrap() {
                let item = item.unwrap();
                std::fs::copy(item.path(), dir.path().join(item.file_name())).unwrap();
            }
            let p = dir.path().join("inference_metadata.yaml");
            let mut m: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
            if independent {
                m["pipeline"]["workflow"]["components"]["select_aux"] =
                    m["pipeline"]["workflow"]["components"]["select"].clone();
                m["pipeline"]["workflow"]["steps"].as_array_mut().unwrap().insert(1,serde_json::json!({"kind":"invoke","component":"select_aux","inputs":{"logits":"actual.logits"},"outputs":{"token":"aux.token"}}));
            } else {
                // Same valid dtype/rank as selected.token, but an unrelated
                // declared literal is now the codec's actual input edge.
                m["pipeline"]["workflow"]["inputs"]["unrelated"] = serde_json::json!({"contract":{"dtype":"int64","shape":[1,1]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":0});
                m["pipeline"]["workflow"]["steps"][2]["inputs"]["token"] =
                    serde_json::json!("unrelated");
            }
            std::fs::write(&p, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
            let mut engine = engine(dir.path());
            let error = engine.run_generation_outputs(request()).err().unwrap();
            assert!(
                error
                    .chain()
                    .any(|cause| cause.is::<crate::ProcessorConfigurationError>()),
                "{error:#}"
            );
            assert!(engine.take_committed_workflow_publications().is_empty());
            let message = format!("{error:#}");
            assert!(
                message.contains(if independent {
                    "delegated token policies"
                } else {
                    "MediaDependency"
                }),
                "{message}"
            );
        }
    }
}
