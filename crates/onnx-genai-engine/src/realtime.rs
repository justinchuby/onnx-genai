//! Native, session-owned realtime execution. Transport framing lives in server.
use crate::TextResources;
use crate::realtime_mask::RealtimeMask;
use crate::{
    Engine, GenerateOptions, GeneratePrompt, GenerateRequest, PipelineGenerateRequest, SessionId,
};
use anyhow::{Context, ensure};
use onnx_genai_metadata::{
    RealtimeMode,
    realtime::{RealtimeContract, RealtimeOperation, realtime_contract},
};
use onnx_genai_model_io::{DataType, Value};

/// One admitted native quantum. Audio is mono normalized PCM at the contract's
/// input rate; token inputs have already been assembled with package prompting.
pub enum RealtimeInput<'a> {
    Audio(&'a [f32]),
    Text(&'a [u32]),
    Commit,
    Generate(&'a [u32]),
    Poll,
    Cancel,
}

/// Remaining response allowance supplied with each quantum. Unlimited duplex execution never
/// inherits an ordinary GenerateOptions default.
#[derive(Debug, Clone, Copy)]
pub enum RealtimeTokenBudget {
    Unlimited,
    Remaining(u64),
}
impl RealtimeTokenBudget {
    fn wire(self) -> anyhow::Result<i64> {
        match self { Self::Unlimited=>Ok(-1),Self::Remaining(tokens)=>i64::try_from(tokens).context("realtime output token budget exceeds int64; use Unlimited or a representable remaining count") }
    }
}

#[derive(Debug)]
pub struct RealtimeOutput {
    pub tokens: Vec<u32>,
    pub audio: Vec<f32>,
    pub done: bool,
    /// Model-authored termination provenance; absent for workflows that do not
    /// distinguish natural completion from reaching the supplied allowance.
    pub output_limit_reached: Option<bool>,
    pub needs_input: bool,
    /// Counts for this quantum, not a fabricated duration-based estimate.
    pub prompt_tokens: usize,
    pub output_tokens: usize,
}

/// Exclusive engine borrow and native session lifetime are the same lifetime.
/// Neither transport IDs nor clients can forge this session authority.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SessionHealth {
    Ready,
    RequiresReset,
}
pub struct RealtimeSession<'a> {
    engine: &'a mut Engine,
    id: SessionId,
    contract: RealtimeContract,
    health: SessionHealth,
    text_resources: TextResources,
    grammar: Option<RealtimeGrammar>,
}

struct RealtimeGrammar {
    allocation_scope: crate::ProcessorAllocationScope,
    terminal_mask: RealtimeMask,
    constraint: RealtimeConstraint,
    history: crate::processor_history::ProcessorHistory,
    vocabulary: usize,
    endings: Vec<u32>,
    text_ended: bool,
    _decoder_workspace: Option<crate::ProcessorExternalAdmission>,
}
enum RealtimeConstraint {
    Logical(Box<crate::response_constraint::ContentConstraint>),
    Raw(Box<dyn crate::logits::Constraint>),
}
struct PreparedRealtimeFinish {
    constraint: crate::PreparedConstraint,
    allowed: Option<crate::ProcessorArray<bool>>,
}
impl RealtimeGrammar {
    fn mask(&self) -> anyhow::Result<RealtimeMask> {
        if self.text_ended {
            return self.terminal_mask.try_clone();
        }
        // Both the semantic mask and its serialized workflow backing are
        // admitted before any constraint/parser or sampler state changes.
        let (mut allowed, bytes) = RealtimeMask::allocate(
            &self.allocation_scope,
            self.vocabulary,
            crate::ProcessorAllocationRole::Scratch,
        )?;
        match &self.constraint {
            RealtimeConstraint::Logical(constraint) => {
                use crate::logits::Constraint as _;
                let candidates =
                    crate::TokenCandidateSource::vocabulary(&[], &self.endings, self.vocabulary)?;
                let context = self.history.view(&[], self.history.tokens().len());
                let mut prepared = constraint.prepare(&context, &self.allocation_scope)?;
                constraint.allowed_next_tokens(
                    &context,
                    candidates,
                    allowed.as_mut_slice(),
                    &mut prepared,
                )?;
                ensure!(
                    allowed.iter().any(|allowed| *allowed)
                        || constraint.can_finish(
                            &self.history.view(&[], self.history.tokens().len()),
                            &self.allocation_scope
                        )?,
                    "realtime grammar admits no token before logical completion; repair the grammar or tokenizer vocabulary"
                );
            }
            RealtimeConstraint::Raw(constraint) => {
                let context = self.history.view(&[], self.history.tokens().len());
                let candidates =
                    crate::TokenCandidateSource::vocabulary(&[], &self.endings, self.vocabulary)?;
                let mut prepared = constraint.prepare(&context, &self.allocation_scope)?;
                constraint.allowed_next_tokens(
                    &context,
                    candidates,
                    allowed.as_mut_slice(),
                    &mut prepared,
                )?;
                ensure!(
                    allowed.iter().any(|allowed| *allowed),
                    "realtime raw grammar admits no selectable token; repair the grammar or tokenizer vocabulary"
                );
            }
        }
        RealtimeMask::finish(allowed, bytes)
    }
    fn prepare_finish(&self) -> anyhow::Result<PreparedRealtimeFinish> {
        use crate::logits::Constraint as _;
        let context = self.history.view(&[], self.history.tokens().len());
        match &self.constraint {
            RealtimeConstraint::Logical(constraint) => Ok(PreparedRealtimeFinish {
                constraint: constraint.prepare_advance(&context, &self.allocation_scope)?,
                allowed: None,
            }),
            RealtimeConstraint::Raw(constraint) => {
                let allowed = self
                    .allocation_scope
                    .allocate(self.vocabulary, crate::ProcessorAllocationRole::Scratch)?;
                let constraint = constraint.prepare_advance(&context, &self.allocation_scope)?;
                Ok(PreparedRealtimeFinish {
                    constraint,
                    allowed: Some(allowed),
                })
            }
        }
    }
    fn finish_prepared(&self, prepared: &mut PreparedRealtimeFinish) -> anyhow::Result<bool> {
        if self.text_ended {
            return Ok(true);
        }
        let context = self.history.view(&[], self.history.tokens().len());
        prepared.constraint.bind_successor(&context)?;
        match &self.constraint {
            RealtimeConstraint::Logical(constraint) => {
                constraint.can_finish_prepared(&context, &mut prepared.constraint)
            }
            RealtimeConstraint::Raw(constraint) => {
                let allowed = prepared.allowed.as_mut().context("raw realtime completion lost its pre-admitted mask; prepare before the Native quantum")?;
                let candidates =
                    crate::TokenCandidateSource::vocabulary(&[], &self.endings, self.vocabulary)?;
                constraint.allowed_next_tokens(
                    &context,
                    candidates,
                    allowed.as_mut_slice(),
                    &mut prepared.constraint,
                )?;
                Ok(self
                    .endings
                    .iter()
                    .any(|id| allowed.get(*id as usize) == Some(&true)))
            }
        }
    }
    #[cfg(all(test, feature = "native-backend"))]
    fn can_finish(&self) -> anyhow::Result<bool> {
        let mut prepared = self.prepare_finish()?;
        self.finish_prepared(&mut prepared)
    }
}

impl Engine {
    pub fn open_realtime_session(
        &mut self,
        mode: RealtimeMode,
        initial_tokens: &[u32],
        text_resources: TextResources,
        control: crate::GenerationControl,
    ) -> anyhow::Result<(RealtimeSession<'_>, RealtimeOutput)> {
        let contract = realtime_contract(self.metadata()).map_err(anyhow::Error::msg)?
            .context("model has no realtime quantum profile; select a package declaring native realtime session inputs and outputs")?;
        ensure!(
            contract.supports(mode),
            "realtime profile '{}' does not support mode {mode:?}; select a declared mode or compatible model",
            contract.profile()
        );
        let id = self
            .create_session()
            .context("opening native realtime workflow session")?;
        let mut session = RealtimeSession {
            engine: self,
            id,
            contract,
            health: SessionHealth::Ready,
            text_resources,
            grammar: None,
        };
        let operation = match mode {
            RealtimeMode::Realtime => RealtimeOperation::StartRealtime,
            RealtimeMode::Transcription => RealtimeOperation::StartTranscription,
            RealtimeMode::Duplex => RealtimeOperation::StartDuplex,
        };
        let output = session.invoke(
            operation,
            &[],
            initial_tokens,
            RealtimeTokenBudget::Unlimited,
            control,
        )?;
        Ok((session, output))
    }
}

impl RealtimeSession<'_> {
    /// Prepare transport publication on the native owner without consuming a quantum.
    /// The returned decoder owns its admitted workspace through all publication forks.
    pub fn prepare_text_decoder(
        &self,
        preserved: &std::collections::BTreeSet<u32>,
    ) -> anyhow::Result<crate::tokenization::TokenTextDecoder> {
        let tokenizer = self
            .engine
            .workflow_runtime()
            .package_tokenizer()
            .context("realtime text output requires the admitted package tokenizer")?;
        let options = GenerateOptions {
            max_new_tokens: usize::MAX,
            preserved_tokens: preserved.clone(),
            ..self.text_resources.options()
        };
        let scope = self.engine.processor_allocation_scope()?;
        let preparation = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            tokenizer, &options, &scope, None,
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
        let mut decoder =
            crate::tokenization::TokenTextDecoder::with_preserved_tokens(preserved, &scope);
        decoder.set_byte_limit(self.text_resources.output_bytes.get())?;
        if let Some(prepared) = preparation {
            decoder.bind_preparation(prepared);
        }
        Ok(decoder)
    }

    /// Install a fresh response-local grammar before Generate. Native graphs
    /// must explicitly consume the declared token mask before selecting tokens.
    pub fn set_constraint(
        &mut self,
        constraint: Option<crate::GenerateConstraint>,
    ) -> anyhow::Result<()> {
        self.install_text_contract(constraint, None, crate::ToolCallPolicy::Disabled)
    }

    /// Install the actual seeded channel projection and offered parameter graph.
    /// The same logical cursor drives native token masks and completion checks.
    pub fn set_channel_contract(
        &mut self,
        projection: crate::response_template::ResponseProjection,
        policy: crate::ToolCallPolicy,
    ) -> anyhow::Result<()> {
        ensure!(
            projection.channel_xml_options().is_some(),
            "realtime channel contract requires an explicit channel-xml projection"
        );
        self.install_text_contract(None, Some(projection), policy)
    }

    fn install_text_contract(
        &mut self,
        constraint: Option<crate::GenerateConstraint>,
        projection: Option<crate::response_template::ResponseProjection>,
        policy: crate::ToolCallPolicy,
    ) -> anyhow::Result<()> {
        let grammar = if constraint.is_some() || projection.is_some() {
            ensure!(
                self.contract.spec().inputs.token_mask.is_some(),
                "realtime constrained sampling requires profiles.{}.realtime.inputs.token_mask; export a workflow that masks native logits before selecting one text token per quantum",
                self.contract.profile()
            );
            let tokenizer = self.engine.workflow_runtime().package_tokenizer().context("realtime constrained sampling requires the workflow package tokenizer; declare and load its tokenizer artifact")?;
            let vocabulary =
                crate::pipeline::token_policy::SelectionVocabulary::for_declared_width(
                    tokenizer,
                    self.engine
                        .metadata()
                        .model
                        .as_ref()
                        .and_then(|model| model.vocab_size)
                        .map(usize::try_from)
                        .transpose()
                        .context("declared realtime model output vocabulary is not addressable")?,
                )?;
            let endings = self
                .contract
                .ending_tokens()
                .iter()
                .copied()
                .filter(|id| (*id as usize) < vocabulary.preparation_width())
                .collect::<Vec<_>>();
            let mut options = GenerateOptions {
                max_new_tokens: usize::MAX,
                greedy: true,
                constraint,
                response_projection: projection,
                eos_token_id: endings.first().copied(),
                eos_token_ids: endings.clone(),
                ..self.text_resources.options()
            };
            if let Some(declaration) = self
                .engine
                .metadata()
                .package
                .as_ref()
                .and_then(|p| p.tool_protocol.as_ref())
            {
                let protocol = onnx_genai_metadata::ToolProtocol::from_declaration(declaration)?;
                for marker in protocol.syntax_markers() {
                    options
                        .preserved_tokens
                        .extend(tokenizer.encode_with_options(marker, Default::default())?);
                }
            }
            // Realtime publishes canonical streaming decoder text. Token-local
            // byte approximations cannot model contextual whitespace or prove
            // completion, so text grammars use the shared logical cursor.
            let decoder_workspace = self
                .engine
                .reserve_literal_decoder_workspace(tokenizer, &options)?;
            let request_scope = self.engine.processor_allocation_scope()?;
            let text_execution = options.prepare_text_execution(
                Some(tokenizer),
                &request_scope,
                crate::text_execution::TextExecutionDemand::Required,
            )?;
            if let Some(execution) = &text_execution {
                execution
                    .prepare_tool_catalog(&options, &policy)
                    .map_err(crate::ProcessorConfigurationError::classify)?;
            }
            let decoder = crate::publication_decoder::PreparedPublicationDecoder::prepare(
                tokenizer,
                &options,
                &request_scope,
                text_execution.clone(),
            )
            .map_err(crate::ProcessorConfigurationError::classify)?;
            let text = |grammar: &crate::config::TextGrammar, prefix: &str| {
                crate::response_constraint::ContentConstraint::text(
                    tokenizer,
                    grammar,
                    crate::text_projection::ProjectionKind::Plain,
                    prefix,
                    options.max_constraint_bytes,
                    crate::response_constraint::ConstraintTokens::decoded(
                        endings.clone(),
                        &options.effective_preserved_tokens(),
                        decoder.clone(),
                        options.max_new_tokens,
                    )
                    .with_search_workspace(options.admission.max_decoder_workspace_bytes)?
                    .with_sampling_vocabulary(vocabulary)?,
                )
            };
            let json = |schema: &serde_json::Value, prefix: &str| {
                crate::response_constraint::ContentConstraint::json_schema(
                    tokenizer,
                    schema,
                    crate::text_projection::ProjectionKind::Plain,
                    prefix,
                    options.max_constraint_bytes,
                    crate::response_constraint::ConstraintTokens::decoded(
                        endings.clone(),
                        &options.effective_preserved_tokens(),
                        decoder.clone(),
                        options.max_new_tokens,
                    )
                    .with_search_workspace(options.admission.max_decoder_workspace_bytes)?
                    .with_sampling_vocabulary(vocabulary)?,
                )
            };
            let logical = if let Some(projection) = options.response_projection.as_ref() {
                Some(
                    crate::response_constraint::ContentConstraint::channel_protocol(
                        tokenizer,
                        crate::text_projection::ProjectionKind::Declared(
                            projection.template().clone(),
                            projection.prepared().cloned(),
                        ),
                        projection.prefix(),
                        options.max_constraint_bytes,
                        crate::response_constraint::ConstraintTokens::decoded(
                            endings.clone(),
                            &options.effective_preserved_tokens(),
                            decoder.clone(),
                            options.max_new_tokens,
                        )
                        .with_search_workspace(options.admission.max_decoder_workspace_bytes)?
                        .with_sampling_vocabulary(vocabulary)?,
                    )?,
                )
            } else {
                match options.constraint.as_ref() {
                    Some(crate::GenerateConstraint::LarkCatalog {
                        spelling, prefix, ..
                    }) => {
                        let execution = text_execution
                            .as_ref()
                            .context("realtime catalog lost its actual request execution owner")?;
                        let catalog = execution.prepared_tool_catalog()?;
                        Some(
                            crate::response_constraint::ContentConstraint::prepared_catalog(
                                tokenizer,
                                catalog.wire_view(options.max_constraint_bytes)?,
                                *spelling,
                                crate::text_projection::ProjectionKind::Plain,
                                prefix,
                                options.max_constraint_bytes,
                                crate::response_constraint::ConstraintTokens::decoded(
                                    endings.clone(),
                                    &options.effective_preserved_tokens(),
                                    decoder.clone(),
                                    options.max_new_tokens,
                                )
                                .with_search_workspace(
                                    options.admission.max_decoder_workspace_bytes,
                                )?
                                .with_sampling_vocabulary(vocabulary)?,
                            )?,
                        )
                    }
                    Some(crate::GenerateConstraint::Regex { pattern, prefix }) => Some(text(
                        &crate::config::TextGrammar::Regex(pattern.clone()),
                        prefix,
                    )?),
                    Some(crate::GenerateConstraint::Lark { grammar, prefix }) => Some(text(
                        &crate::config::TextGrammar::Lark(grammar.clone()),
                        prefix,
                    )?),
                    Some(crate::GenerateConstraint::Json { prefix }) => {
                        Some(json(&serde_json::Value::Bool(true), prefix)?)
                    }
                    Some(crate::GenerateConstraint::JsonSchema { schema, prefix }) => Some(json(
                        &serde_json::from_str(schema)
                            .context("parse realtime JSON Schema constraint")?,
                        prefix,
                    )?),
                    _ => None,
                }
            }
            .map(Box::new);
            let constraint = if let Some(constraint) = logical {
                RealtimeConstraint::Logical(constraint)
            } else {
                ensure!(
                    !endings.is_empty(),
                    "raw realtime grammar requires package tokenizer EOS IDs to prove token grammar completion"
                );
                RealtimeConstraint::Raw(
                    crate::processors::build_constraint(
                        &options,
                        tokenizer,
                        None,
                        &self.engine.processor_allocation_scope()?,
                        Some(vocabulary),
                        text_execution.clone(),
                    )?
                    .constraint,
                )
            };
            let allocation_scope = self.engine.processor_allocation_scope()?;
            let vocabulary = vocabulary.preparation_width();
            let terminal_mask = RealtimeMask::blank(&allocation_scope, vocabulary)?;
            let grammar = RealtimeGrammar {
                allocation_scope: allocation_scope.clone(),
                terminal_mask,
                _decoder_workspace: decoder_workspace,
                constraint,
                history: crate::processor_history::ProcessorHistory::new(
                    allocation_scope,
                    usize::MAX,
                    options.max_constraint_bytes,
                ),
                vocabulary,
                endings,
                text_ended: false,
            };
            ensure!(
                grammar.mask()?.iter().any(|allowed| *allowed),
                "realtime constraint admits no tokenizer tokens; repair the grammar or vocabulary"
            );
            Some(grammar)
        } else {
            None
        };
        self.grammar = grammar;
        Ok(())
    }

    pub fn contract(&self) -> &RealtimeContract {
        &self.contract
    }

    /// Snapshot synchronous workflow-stage timing without ending the session.
    /// These engine counters exclude transport and client playback buffering.
    pub fn workflow_performance_diagnostic(
        &self,
    ) -> crate::pipeline::WorkflowPerformanceDiagnostic {
        self.engine.workflow_performance_diagnostic()
    }

    pub fn step(
        &mut self,
        input: RealtimeInput<'_>,
        budget: RealtimeTokenBudget,
        control: crate::GenerationControl,
    ) -> anyhow::Result<RealtimeOutput> {
        let (operation, audio, tokens) = match input {
            RealtimeInput::Audio(audio) => {
                ensure!(
                    !audio.is_empty() && audio.len() <= self.contract.spec().input_frame_samples,
                    "realtime audio quantum has {} samples; provide 1..={} mono samples at {} Hz",
                    audio.len(),
                    self.contract.spec().input_frame_samples,
                    self.contract.spec().input_sample_rate_hz
                );
                ensure!(
                    audio
                        .iter()
                        .all(|value| value.is_finite() && (-1.0..=1.0).contains(value)),
                    "realtime audio quantum contains nonfinite or out-of-range PCM; normalize samples to [-1, 1]"
                );
                (RealtimeOperation::Audio, audio, &[][..])
            }
            RealtimeInput::Text(tokens) => (RealtimeOperation::Text, &[][..], tokens),
            RealtimeInput::Commit => (RealtimeOperation::Commit, &[][..], &[][..]),
            RealtimeInput::Generate(tokens) => (RealtimeOperation::Generate, &[][..], tokens),
            RealtimeInput::Poll => (RealtimeOperation::Poll, &[][..], &[][..]),
            RealtimeInput::Cancel => (RealtimeOperation::Cancel, &[][..], &[][..]),
        };
        self.invoke(operation, audio, tokens, budget, control)
    }

    /// Rebuild model-authored conditioning before transport freezes a session,
    /// or between independent transcription turns. Reset is native state reset,
    /// not a fabricated transport acknowledgement.
    pub fn configure(
        &mut self,
        mode: RealtimeMode,
        tokens: &[u32],
        control: crate::GenerationControl,
    ) -> anyhow::Result<RealtimeOutput> {
        ensure!(
            self.contract.supports(mode),
            "realtime profile '{}' does not support mode {mode:?}",
            self.contract.profile()
        );
        self.health = SessionHealth::RequiresReset;
        self.grammar = None;
        self.engine
            .reset_session(self.id)
            .context("resetting native realtime conditioning state")?;
        self.health = SessionHealth::Ready;
        let operation = match mode {
            RealtimeMode::Realtime => RealtimeOperation::StartRealtime,
            RealtimeMode::Transcription => RealtimeOperation::StartTranscription,
            RealtimeMode::Duplex => RealtimeOperation::StartDuplex,
        };
        self.invoke(
            operation,
            &[],
            tokens,
            RealtimeTokenBudget::Unlimited,
            control,
        )
    }

    fn invoke(
        &mut self,
        operation: RealtimeOperation,
        audio: &[f32],
        tokens: &[u32],
        budget: RealtimeTokenBudget,
        control: crate::GenerationControl,
    ) -> anyhow::Result<RealtimeOutput> {
        ensure!(
            self.health == SessionHealth::Ready,
            "realtime session requires native reset after a failed quantum; configure a fresh conditioning context or close the session before submitting more input"
        );
        // A constrained authored quantum can emit at most one text token.
        // Realtime Unlimited is not the ordinary generation default token cap.
        // Admit future capacity before mask/parser/native state can advance.
        let mut prepared_history = self
            .grammar
            .as_ref()
            .map(|grammar| {
                let additional = usize::from(
                    operation != RealtimeOperation::Cancel
                        && !matches!(budget, RealtimeTokenBudget::Remaining(0)),
                );
                grammar.history.prepare_tokens(additional)
            })
            .transpose()?;
        // Completion can be reported by this Native quantum. Admit its
        // synchronization/mask before even the current mask changes parser state.
        let mut prepared_finish = self
            .grammar
            .as_ref()
            .filter(|grammar| {
                !grammar.text_ended
                    && operation != RealtimeOperation::Cancel
                    && !matches!(budget, RealtimeTokenBudget::Remaining(0))
            })
            .map(RealtimeGrammar::prepare_finish)
            .transpose()?;
        let mask = self
            .grammar
            .as_ref()
            .map(|grammar| {
                if operation == RealtimeOperation::Cancel {
                    // Terminal control must remain executable even if an unfinished
                    // grammar has no continuation in this tokenizer's vocabulary.
                    // No text/EOS is permitted; the normal output guard still runs.
                    grammar.terminal_mask.try_clone()
                } else {
                    grammar.mask()
                }
            })
            .transpose()?;
        let inputs = &self.contract.spec().inputs;
        let budget_wire = budget.wire()?;
        let mut request = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(Vec::new()),
            // This is a bounded workflow quantum, never an ordinary generation
            // loop. Its authored control flow decides what one invocation does.
            options: GenerateOptions {
                max_new_tokens: 1,
                ..Default::default()
            },
        })
        .with_session_id(self.id.to_string())
        .with_generation_control(control)
        .with_input(
            &inputs.output_token_budget,
            Value::from_vec_i64(vec![budget_wire], &[])?,
        )
        .with_input(
            &inputs.operation,
            Value::from_vec_i64(vec![operation as i64], &[])?,
        )
        .with_input(
            &inputs.audio,
            Value::from_vec_f32(audio.to_vec(), &[i64::try_from(audio.len())?])?,
        )
        .with_input(
            &inputs.tokens,
            Value::from_vec_i64(
                tokens.iter().map(|token| i64::from(*token)).collect(),
                &[i64::try_from(tokens.len())?],
            )?,
        );
        if let Some(endpoint) = &inputs.token_mask {
            let value = if let Some(mask) = &mask {
                mask.wire_value()?
            } else {
                Value::from_raw_bytes(Vec::new(), &[0], onnx_genai_model_io::DataType::Bool)?
            };
            request = request.with_input(endpoint, value);
        }

        let execution = self.engine.run_pipeline_outputs(request).with_context(|| {
            format!(
                "realtime profile '{}' failed {operation:?} quantum",
                self.contract.profile()
            )
        });
        let outputs = match execution {
            Ok(outputs) => outputs,
            Err(error) => {
                self.health = SessionHealth::RequiresReset;
                return Err(error);
            }
        };
        let result = (|| {
            let value = |role: &str| -> anyhow::Result<&Value> {
                let name = self
                    .contract
                    .output(role)
                    .with_context(|| format!("realtime profile has no '{role}' output binding"))?;
                outputs.aggregate(name).with_context(|| format!("realtime {operation:?} quantum omitted declared output '{name}' ({role}); emit every result, including empty PCM/token vectors"))
            };
            let count = |role: &str| -> anyhow::Result<usize> {
                let value = value(role)?;
                ensure!(
                    value.shape().is_empty(),
                    "realtime {role} output must be scalar; got {:?}",
                    value.shape()
                );
                let raw = value.to_vec_i64()?[0];
                usize::try_from(raw).with_context(|| format!("realtime {role} returned invalid count {raw}; emit a nonnegative count for this quantum"))
            };
            let token_value = value("tokens")?;
            ensure!(
                token_value.shape().len() == 1,
                "realtime tokens must be a vector; got {:?}",
                token_value.shape()
            );
            let tokens: Vec<u32> = token_value.to_vec_i64()?.into_iter().map(|token| u32::try_from(token).with_context(|| format!("realtime workflow emitted invalid token ID {token}; emit representable tokenizer IDs"))).collect::<anyhow::Result<_>>()?;
            if !tokens.is_empty() {
                let tokenizer = self.engine.workflow_runtime().package_tokenizer().context(
                    "realtime emitted text tokens without an admitted tokenizer inventory",
                )?;
                let width = self
                    .engine
                    .metadata()
                    .model
                    .as_ref()
                    .and_then(|model| model.vocab_size)
                    .map(usize::try_from)
                    .transpose()
                    .context("realtime sampled output extent is not addressable")?;
                let domain =
                    crate::pipeline::token_policy::SelectionVocabulary::for_declared_width(
                        tokenizer, width,
                    )?;
                for token in &tokens {
                    ensure!(
                        tokenizer.token_id_inventory().contains(*token)
                            && (*token as usize) < domain.preparation_width(),
                        "realtime workflow emitted token {token} outside its defined sampled inventory; apply the declared output token mask instead of selecting holes or input-only IDs"
                    );
                }
            }
            if let Some(mask) = &mask {
                if let RealtimeTokenBudget::Remaining(remaining) = budget {
                    ensure!(
                        u64::try_from(tokens.len())? <= remaining,
                        "realtime constrained quantum emitted {} text tokens with only {remaining} remaining; obey output_token_budget even when reporting output usage",
                        tokens.len()
                    );
                }
                ensure!(
                    tokens.len() <= 1,
                    "realtime constrained quantum emitted {} tokens; emit at most one text token after consuming token_mask",
                    tokens.len()
                );
                for token in &tokens {
                    ensure!(
                        mask.get(*token as usize) == Some(&true),
                        "realtime workflow emitted token {token} forbidden by token_mask; apply the mask before native sampling"
                    );
                }
            }
            let audio = if self.contract.output("audio").is_some() {
                let audio = value("audio")?;
                ensure!(
                    audio.shape().len() == 1,
                    "realtime audio must be a mono vector; got {:?}",
                    audio.shape()
                );
                let samples = audio.to_vec_f32()?;
                ensure!(
                    samples.iter().all(|sample| sample.is_finite()),
                    "realtime workflow emitted nonfinite PCM; emit finite mono samples (the PCM16 transport saturates finite peaks)"
                );
                samples
            } else {
                Vec::new()
            };
            let done = value("done")?;
            ensure!(
                done.shape().is_empty(),
                "realtime done must be a bool scalar; got {:?}",
                done.shape()
            );
            let needs_input = value("needs_input")?;
            ensure!(
                needs_input.shape().is_empty(),
                "realtime needs_input must be a bool scalar; got {:?}",
                needs_input.shape()
            );
            let needs_input = needs_input.to_vec_bool()?[0];
            let output_tokens = count("output_tokens")?;
            ensure!(
                output_tokens >= tokens.len(),
                "realtime output_tokens={output_tokens} underreports {} emitted text tokens; report actual generated-token usage so response budgets remain enforceable",
                tokens.len()
            );
            if let RealtimeTokenBudget::Remaining(remaining) = budget {
                ensure!(
                    u64::try_from(output_tokens)? <= remaining,
                    "realtime {operation:?} quantum emitted {output_tokens} output tokens with only {remaining} tokens remaining; repair the workflow to obey its explicit output_token_budget input"
                );
            }
            let done = done.to_vec_bool()?[0];
            let output_limit_reached = if self.contract.output("output_limit_reached").is_some() {
                let reached = value("output_limit_reached")?;
                ensure!(
                    reached.dtype() == DataType::Bool && reached.shape().is_empty(),
                    "realtime output_limit_reached must be a bool scalar, got {:?} {:?}; bind the workflow's scalar termination-provenance flag",
                    reached.dtype(),
                    reached.shape()
                );
                let reached = reached.to_vec_bool()?[0];
                ensure!(
                    !reached
                        || (done
                            && operation != RealtimeOperation::Cancel
                            && matches!(budget, RealtimeTokenBudget::Remaining(limit) if u64::try_from(output_tokens)? == limit)),
                    "realtime output_limit_reached requires a terminal non-cancel quantum consuming its remaining allowance; report the actual model stop cause"
                );
                Some(reached)
            } else {
                None
            };
            if let Some(grammar) = self.grammar.as_mut() {
                grammar.history.commit_tokens(prepared_history.take().context("realtime grammar lost its staged history admission; prepare before invoking the native quantum")?,&tokens)?;
                grammar.text_ended |= tokens
                    .last()
                    .is_some_and(|token| grammar.endings.contains(token));
                let at_response_limit = output_limit_reached.unwrap_or(matches!(budget, RealtimeTokenBudget::Remaining(limit) if u64::try_from(output_tokens)? == limit));
                if done
                    && operation != RealtimeOperation::Cancel
                    && !grammar.text_ended
                    && !at_response_limit
                {
                    let complete = grammar.finish_prepared(prepared_finish.as_mut().context(
                        "realtime completion was not pre-admitted; prepare before invoking Native",
                    )?)?;
                    ensure!(
                        complete,
                        "realtime workflow completed before its constrained grammar accepted an ending; continue sampling or cancel explicitly"
                    );
                }
            }
            Ok(RealtimeOutput {
                tokens,
                audio,
                done,
                output_limit_reached,
                needs_input,
                prompt_tokens: count("prompt_tokens")?,
                output_tokens,
            })
        })();
        if result.as_ref().is_ok_and(|output| output.done) {
            self.grammar = None;
        }
        if result.is_err() {
            self.health = SessionHealth::RequiresReset;
        }
        result
    }
}

impl Drop for RealtimeSession<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.engine.close_session(self.id) {
            tracing::warn!(session = %self.id, error = %error, "closing native realtime session failed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_realtime_unlimited_contextual_empty_tokens_use_funded_history_and_resource_retry()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor as _;
        use std::num::NonZeroUsize;
        let source = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let package = tempfile::tempdir()?;
        for file in ["inference_metadata.yaml", "tokenizer.json"] {
            std::fs::copy(source.join(file), package.path().join(file))?;
        }
        let path = package.path().join("tokenizer.json");
        let mut value: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        value["model"]["vocab"]
            .as_object_mut()
            .unwrap()
            .retain(|_, id| id.as_u64() != Some(4));
        value["model"]["vocab"][""] = serde_json::json!(4);
        value["decoder"] = serde_json::json!({"type":"Sequence","decoders":[
            {"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Replace","pattern":{"Regex":"never"},"content":""}
        ]});
        std::fs::write(&path, serde_json::to_vec(&value)?)?;
        let oracle =
            upstream_tokenizers::Tokenizer::from_file(&path).map_err(anyhow::Error::from_boxed)?;
        assert_eq!(
            oracle
                .decode(&[4, 4, 4], true)
                .map_err(anyhow::Error::from_boxed)?,
            ""
        );
        let graph = std::fs::read_to_string(source.join("model.onnx.textproto"))?;
        let old =
            "node { input: \"responding\" input: \"cancelling\" output: \"done\" op_type: \"Or\" }";
        ensure!(
            graph.contains(old),
            "unlimited fixture must retain the real authored completion boundary"
        );
        std::fs::write(
            package.path().join("model.onnx.textproto"),
            graph.replace(
                old,
                "node { input: \"cancelling\" output: \"done\" op_type: \"Identity\" }",
            ),
        )?;
        let mut engine = Engine::from_dir(package.path(), crate::fixture_engine_config())?;
        let memory = engine.governor.memory().clone();
        let manager = engine.governor.process_memory_manager();
        let tokenizer = engine
            .workflow_runtime()
            .package_tokenizer()
            .unwrap()
            .clone();
        let resources = TextResources {
            decoder_work_units: None,
            output_bytes: NonZeroUsize::new(4096).unwrap(),
            decoder_workspace_bytes: NonZeroUsize::new(128 * 1024),
            decoder_program_bytes: NonZeroUsize::new(4 * 1024 * 1024),
        };
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            resources,
            crate::GenerationControl::new(),
        )?;
        let mut publication = session.prepare_text_decoder(&Default::default())?;
        let prepared = publication.publication_preparation().unwrap();
        let plan = prepared.contextual().unwrap();
        let capacity = plan.limits().history_tokens;
        assert_eq!(plan.limits().generation_tokens, usize::MAX);
        assert!(
            capacity > crate::GenerateOptions::default().max_new_tokens + 2,
            "funded capacity={capacity} with workspace={} must cross ordinary default{}+2; enlarge this explicit test quota rather than weaken Unlimited-history coverage",
            resources.decoder_workspace_bytes.unwrap().get(),
            crate::GenerateOptions::default().max_new_tokens
        );
        assert!(
            plan.workspace_bytes()?
                <= u64::try_from(resources.decoder_workspace_bytes.unwrap().get())?
        );
        let constraint = || crate::GenerateConstraint::Regex {
            pattern: String::new(),
            prefix: String::new(),
        };
        session.set_constraint(Some(constraint()))?;
        for index in 0..capacity - 1 {
            let output = session.step(
                RealtimeInput::Generate(&[]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert_eq!(
                output.tokens,
                [4],
                "actual zero-byte token at quantum {index}"
            );
            assert!(!output.done);
            assert!(publication.step(&tokenizer, 4)?.is_empty());
        }
        let grammar = session.grammar.as_ref().unwrap();
        assert_eq!(grammar.history.tokens().len(), capacity - 1);
        assert!(grammar.history.tokens().iter().all(|id| *id == 4));
        let pointer = grammar.history.tokens().as_ptr();
        let charge = memory.used(Tier::Host);
        let process_charge = manager.process_used(Tier::Host);
        let runs = session.engine.native_component_run_count().unwrap();
        for _ in 0..2 {
            let error = session
                .step(
                    RealtimeInput::Generate(&[]),
                    RealtimeTokenBudget::Unlimited,
                    crate::GenerationControl::new(),
                )
                .unwrap_err();
            assert!(
                error
                    .chain()
                    .any(|cause| cause
                        .is::<crate::contextual_decoder::DecoderHistoryResourceExceeded>()),
                "capacity is unknown, not a generation EOF/language refusal: {error:#}"
            );
            assert!(crate::decoded_text_resource_limit(&error));
            assert!(session.health == SessionHealth::Ready);
            let kept = session.grammar.as_ref().unwrap();
            assert_eq!(kept.history.tokens().as_ptr(), pointer);
            assert_eq!(kept.history.tokens().len(), capacity - 1);
            assert_eq!(
                manager.process_used(Tier::Host),
                process_charge,
                "resource refusal must preserve the same process grant while its error lives"
            );
            assert_eq!(
                memory.used(Tier::Host),
                charge,
                "resource refusal must retain the same owners/charge while the error lives"
            );
            assert_eq!(
                session.engine.native_component_run_count().unwrap(),
                runs,
                "capacity refusal precedes any native quantum"
            );
        }
        // Real terminal control remains callable after refusal, without
        // pretending the resource boundary was successful grammar EOF.
        let cancelled = session.step(
            RealtimeInput::Cancel,
            RealtimeTokenBudget::Unlimited,
            crate::GenerationControl::new(),
        )?;
        assert!(cancelled.done);
        drop(publication);
        drop(session);
        let larger = TextResources {
            decoder_work_units: None,
            decoder_workspace_bytes: NonZeroUsize::new(256 * 1024),
            ..resources
        };
        let (mut retry, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            larger,
            crate::GenerationControl::new(),
        )?;
        let decoder = retry.prepare_text_decoder(&Default::default())?;
        let larger_capacity = decoder
            .publication_preparation()
            .unwrap()
            .contextual()
            .unwrap()
            .limits()
            .history_tokens;
        assert!(larger_capacity > capacity + 1);
        retry.set_constraint(Some(constraint()))?;
        for index in 0..=capacity {
            let output = retry.step(
                RealtimeInput::Generate(&[]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert_eq!(
                output.tokens,
                [4],
                "larger-policy same-language quantum {index}"
            );
            assert!(!output.done);
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_realtime_text_resources_refuse_frontier_without_replacing_old_grammar_and_larger_session_retries()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor as _;
        use std::num::NonZeroUsize;
        let source = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let package = tempfile::tempdir()?;
        for file in [
            "inference_metadata.yaml",
            "model.onnx.textproto",
            "tokenizer.json",
        ] {
            std::fs::copy(source.join(file), package.path().join(file))?;
        }
        let path = package.path().join("tokenizer.json");
        let mut value: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let vocab = value["model"]["vocab"].as_object_mut().unwrap();
        for (id, piece) in [(4, "a"), (5, "b")] {
            vocab.retain(|_, value| value.as_u64() != Some(id));
            vocab.insert(piece.into(), serde_json::json!(id));
        }
        value["decoder"] = serde_json::json!({"type":"Sequence","decoders":[
            {"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Replace","pattern":{"String":"ab"},"content":"7"}
        ]});
        std::fs::write(&path, serde_json::to_vec(&value)?)?;
        let independent =
            upstream_tokenizers::Tokenizer::from_file(&path).map_err(anyhow::Error::from_boxed)?;
        assert_eq!(
            independent
                .decode(&[4, 5], true)
                .map_err(anyhow::Error::from_boxed)?,
            "7"
        );
        let mut engine = Engine::from_dir(package.path(), crate::fixture_engine_config())?;
        let tokenizer = engine
            .workflow_runtime()
            .package_tokenizer()
            .unwrap()
            .clone();
        let memory = engine.governor.memory().clone();
        let resources = TextResources {
            decoder_work_units: None,
            output_bytes: NonZeroUsize::new(4096).unwrap(),
            decoder_workspace_bytes: NonZeroUsize::new(1),
            decoder_program_bytes: None,
        };
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            resources,
            crate::GenerationControl::new(),
        )?;
        let mut publication = session.prepare_text_decoder(&Default::default())?;
        let preparation = publication.publication_preparation().unwrap();
        assert_eq!(preparation.limit(), resources.output_bytes.get());
        let publication_owner = std::sync::Arc::as_ptr(preparation);
        session.set_constraint(Some(crate::GenerateConstraint::Gbnf {
            grammar: "root ::= \"a\"".into(),
            activation: None,
        }))?;
        let old = session.grammar.as_ref().unwrap();
        let old_mask_owner = old.terminal_mask.as_ptr();
        let old_workspace = old
            ._decoder_workspace
            .as_ref()
            .map(|owner| (owner as *const _, owner.bytes()));
        let charged = memory.used(Tier::Host);
        let replacement = || crate::GenerateConstraint::JsonSchema {
            schema: serde_json::json!({"const":7}).to_string(),
            prefix: String::new(),
        };
        for _ in 0..2 {
            let error = session.set_constraint(Some(replacement())).unwrap_err();
            assert!(
                crate::decoded_text_resource_limit(&error),
                "frontier allowance is resource-unknown, not invalid language: {error:#}"
            );
            assert!(
                format!("{error:#}").contains("1 retained bytes"),
                "the shared one-byte resource policy must reach grammar preparation: {error:#}"
            );
            let kept = session.grammar.as_ref().unwrap();
            assert_eq!(kept.terminal_mask.as_ptr(), old_mask_owner);
            assert_eq!(
                kept._decoder_workspace
                    .as_ref()
                    .map(|owner| (owner as *const _, owner.bytes())),
                old_workspace
            );
            assert_eq!(
                std::sync::Arc::as_ptr(publication.publication_preparation().unwrap()),
                publication_owner
            );
            assert_eq!(
                memory.used(Tier::Host),
                charged,
                "failed replacement keeps exact original owners even while the error lives"
            );
        }
        let output = session.step(
            RealtimeInput::Generate(&[]),
            RealtimeTokenBudget::Unlimited,
            crate::GenerationControl::new(),
        )?;
        assert_eq!(
            output.tokens,
            [4],
            "the old raw grammar must still select its actual Native token after replacement refusal"
        );
        let mut published = publication.step(&tokenizer, 4)?;
        published.push_str(&publication.finish(&tokenizer)?);
        assert_eq!(published, "a");
        drop(publication);
        drop(session);
        let larger = TextResources {
            decoder_work_units: None,
            decoder_workspace_bytes: NonZeroUsize::new(1024 * 1024),
            ..resources
        };
        let (mut retry, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            larger,
            crate::GenerationControl::new(),
        )?;
        retry.set_constraint(Some(replacement()))?;
        assert!(
            retry.grammar.as_ref().unwrap().mask()?[4],
            "same tokenizer/language/output allowance admits the formerly unknown continuation with explicit larger workspace"
        );
        let decoder = retry.prepare_text_decoder(&Default::default())?;
        assert_eq!(
            decoder.publication_preparation().unwrap().limit(),
            resources.output_bytes.get()
        );
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_realtime_publication_uses_explicit_immutable_program_and_output_resource_policy()
    -> anyhow::Result<()> {
        use std::num::NonZeroUsize;
        let source = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let package = tempfile::tempdir()?;
        for file in [
            "inference_metadata.yaml",
            "model.onnx.textproto",
            "tokenizer.json",
        ] {
            std::fs::copy(source.join(file), package.path().join(file))?;
        }
        let path = package.path().join("tokenizer.json");
        let mut value: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        value["decoder"] = serde_json::json!({"type":"Sequence","decoders":[
            {"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Replace","pattern":{"Regex":r"\A(?:hello)+\z"},"content":"world"}
        ]});
        std::fs::write(&path, serde_json::to_vec(&value)?)?;
        let mut engine = Engine::from_dir(package.path(), crate::fixture_engine_config())?;
        let resources = TextResources {
            decoder_work_units: None,
            output_bytes: NonZeroUsize::new(2048).unwrap(),
            decoder_workspace_bytes: NonZeroUsize::new(16 * 1024),
            decoder_program_bytes: NonZeroUsize::new(1),
        };
        let (session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            resources,
            crate::GenerationControl::new(),
        )?;
        let error = session
            .prepare_text_decoder(&Default::default())
            .err()
            .expect("one byte must not authorize the real immutable regex program");
        assert!(crate::decoded_text_resource_limit(&error), "{error:#}");
        drop(session);
        let larger = TextResources {
            decoder_work_units: None,
            decoder_program_bytes: NonZeroUsize::new(4 * 1024 * 1024),
            ..resources
        };
        let (session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            larger,
            crate::GenerationControl::new(),
        )?;
        let decoder = session.prepare_text_decoder(&Default::default())?;
        let prepared = decoder.publication_preparation().unwrap();
        assert_eq!(prepared.limit(), larger.output_bytes.get());
        let limits = prepared.contextual().unwrap().limits();
        assert_eq!(limits.output_bytes, larger.output_bytes.get());
        assert!(limits.stage_bytes <= larger.decoder_workspace_bytes.unwrap().get());
        assert_eq!(
            limits.immutable_program_bytes,
            larger.decoder_program_bytes.unwrap().get()
        );
        Ok(())
    }

    #[test]
    fn native_duplex_unlimited_constraint_history_grows_past_default_and_pre_quantum_denial_retries()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor as _;
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let package = tempfile::tempdir()?;
        for file in ["tokenizer.json", "inference_metadata.yaml"] {
            std::fs::copy(root.join(file), package.path().join(file))?;
        }
        let tokenizer_path = package.path().join("tokenizer.json");
        let mut tokenizer_json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&tokenizer_path)?)?;
        tokenizer_json["decoder"] = serde_json::json!({
            "type": "Sequence", "decoders": [{"type":"ByteFallback"}, {"type":"Fuse"}]
        });
        std::fs::write(&tokenizer_path, serde_json::to_vec(&tokenizer_json)?)?;
        let tokenizer = onnx_genai_model_io::Tokenizer::from_file(&tokenizer_path)?;
        // The canonical upstream tokenizer, not a host-side concatenation,
        // proves this fixture's explicit lossless saved-decoder semantics.
        assert_eq!(
            tokenizer
                .inner()
                .decode(&[4, 4], true)
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            "hellohello"
        );
        assert_eq!(tokenizer.decode(&vec![4; 514])?, "hello".repeat(514));
        assert_eq!(tokenizer.decode_with_special_tokens(&[4, 3])?, "hello<eos>");
        let original =
            "node { input: \"responding\" input: \"cancelling\" output: \"done\" op_type: \"Or\" }";
        let graph = std::fs::read_to_string(root.join("model.onnx.textproto"))?;
        anyhow::ensure!(
            graph.contains(original),
            "continuous fixture must replace the actual authored completion node"
        );
        let graph = graph.replace(
            original,
            "node { input: \"cancelling\" output: \"done\" op_type: \"Identity\" }",
        );
        std::fs::write(package.path().join("model.onnx.textproto"), graph)?;
        for constraint in [
            crate::GenerateConstraint::Regex {
                pattern: "(?:hello){514}".into(),
                prefix: String::new(),
            },
            crate::GenerateConstraint::RawLark {
                grammar: format!("%llguidance {{}}\nstart: {:?}", "hello".repeat(514)),
            },
            crate::GenerateConstraint::Gbnf {
                grammar: format!("root ::= {:?}", "hello".repeat(514)),
                activation: None,
            },
        ] {
            let config = crate::EngineConfig {
                limits: crate::ResourceLimits {
                    host_ram_limit: crate::ResourceLimit::Bytes(32 * 1024 * 1024),
                    ..Default::default()
                },
                ..crate::fixture_engine_config()
            };
            let mut engine = Engine::from_dir(package.path(), config)?;
            let scope = engine.processor_allocation_scope()?;
            let memory = engine.governor.memory().clone();
            let (mut session, initial) = engine.open_realtime_session(
                RealtimeMode::Duplex,
                &[],
                TextResources::default(),
                crate::GenerationControl::new(),
            )?;
            assert!(!initial.done);
            session.set_constraint(Some(constraint))?;
            let default_tokens = crate::GenerateOptions::default().max_new_tokens;
            let history_boundary = 512;
            assert!(
                default_tokens < history_boundary,
                "the real ordinary default ({default_tokens}) must be crossed before the historical 512-token boundary"
            );
            for index in 0..history_boundary {
                let output = session.step(
                    RealtimeInput::Generate(&[]),
                    RealtimeTokenBudget::Unlimited,
                    crate::GenerationControl::new(),
                )?;
                assert_eq!(
                    output.tokens,
                    [4],
                    "native masked selection at quantum {index}"
                );
                assert_eq!(output.output_tokens, 1);
                assert!(!output.done);
                if index + 1 == default_tokens {
                    assert_eq!(
                        session.grammar.as_ref().unwrap().history.tokens().len(),
                        default_tokens,
                        "actual ordinary default boundary remains resumable under Unlimited"
                    );
                }
            }
            let history = session.grammar.as_ref().unwrap().history.tokens();
            assert_eq!(history.len(), history_boundary);
            assert!(history.iter().all(|token| *token == 4));
            let pointer = history.as_ptr();
            let before = memory.used(Tier::Host);
            let pressure = scope.allocate::<u8>(
                usize::try_from(memory.available(Tier::Host))?,
                crate::ProcessorAllocationRole::Scratch,
            )?;
            #[cfg(feature = "native-backend")]
            let runs_before_refusal = session.engine.native_component_run_count().unwrap();
            let failure = session
                .step(
                    RealtimeInput::Audio(&[0.25]),
                    RealtimeTokenBudget::Unlimited,
                    crate::GenerationControl::new(),
                )
                .unwrap_err();
            let message = format!("{failure:#}");
            assert!(
                message.contains("History")
                    && message.contains("processor")
                    && message.contains("payload"),
                "history allocation refusal: {failure:#}"
            );
            assert!(
                failure
                    .chain()
                    .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
                "history refusal must retain its typed memory cause: {failure:#}"
            );
            #[cfg(feature = "native-backend")]
            assert_eq!(
                session.engine.native_component_run_count().unwrap(),
                runs_before_refusal,
                "history preflight refusal must precede every Native component invocation"
            );
            assert!(
                session.health == SessionHealth::Ready,
                "pre-quantum capacity refusal must not poison native state"
            );
            let history = session.grammar.as_ref().unwrap().history.tokens();
            assert_eq!(history.len(), history_boundary);
            assert_eq!(history.as_ptr(), pointer);
            drop(pressure);
            assert_eq!(
                memory.used(Tier::Host),
                before,
                "failed capacity staging releases its grant"
            );
            // The candidate token owner fits; the following mask/constraint
            // preparation must refuse and release that uncommitted candidate.
            let replacement_bytes =
                u64::try_from(2 * history_boundary * std::mem::size_of::<crate::TokenId>())?;
            let available = memory.available(Tier::Host);
            assert!(available > replacement_bytes);
            let pressure = scope.allocate::<u8>(
                usize::try_from(available - replacement_bytes)?,
                crate::ProcessorAllocationRole::Scratch,
            )?;
            let pressured = memory.used(Tier::Host);
            #[cfg(feature = "native-backend")]
            let runs_before_refusal = session.engine.native_component_run_count().unwrap();
            let failure = session
                .step(
                    RealtimeInput::Audio(&[0.25]),
                    RealtimeTokenBudget::Unlimited,
                    crate::GenerationControl::new(),
                )
                .unwrap_err();
            assert!(
                format!("{failure:#}").contains("processor"),
                "later-stage refusal: {failure:#}"
            );
            assert!(
                failure
                    .chain()
                    .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
                "later-stage refusal must retain its typed memory cause: {failure:#}"
            );
            #[cfg(feature = "native-backend")]
            assert_eq!(
                session.engine.native_component_run_count().unwrap(),
                runs_before_refusal,
                "later-stage preflight refusal must precede every Native component invocation"
            );
            assert_eq!(
                memory.used(Tier::Host),
                pressured,
                "later-stage refusal releases the separately prepared history candidate"
            );
            let history = session.grammar.as_ref().unwrap().history.tokens();
            assert_eq!(history.len(), history_boundary);
            assert_eq!(history.as_ptr(), pointer);
            assert!(session.health == SessionHealth::Ready);
            drop(pressure);
            assert_eq!(memory.used(Tier::Host), before);
            let retry = session.step(
                RealtimeInput::Audio(&[0.25]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            #[cfg(feature = "native-backend")]
            assert!(
                session.engine.native_component_run_count().unwrap() > runs_before_refusal,
                "the valid retry must execute actual Native components after both preflight refusals"
            );
            assert_eq!(
                retry.audio,
                [0.25],
                "denied audio quantum must not have advanced the actual native accumulator"
            );
            assert!(retry.tokens.is_empty());
            assert!(!retry.done);
            let following = session.step(
                RealtimeInput::Audio(&[0.25]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert_eq!(following.audio, [0.5]);
            for index in history_boundary..history_boundary + 2 {
                let output = session.step(
                    RealtimeInput::Generate(&[]),
                    RealtimeTokenBudget::Unlimited,
                    crate::GenerationControl::new(),
                )?;
                assert_eq!(
                    output.tokens,
                    [4],
                    "actual native selection beyond ordinary cap at {index}"
                );
                assert!(!output.done);
            }
            assert_eq!(
                session.grammar.as_ref().unwrap().history.tokens().len(),
                history_boundary + 2
            );
            let eos = session.step(
                RealtimeInput::Generate(&[]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert_eq!(
                eos.tokens,
                [3],
                "exact514-token grammar must retain the entire pre/post-denial prefix before admitting EOS"
            );
            assert!(!eos.done);
            assert!(session.grammar.as_ref().unwrap().text_ended);
            let cancelled = session.step(
                RealtimeInput::Cancel,
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert!(cancelled.done);
            assert!(session.grammar.is_none());
        }
        Ok(())
    }

    #[test]
    fn native_realtime_completion_consumes_prepared_owners_under_exhausted_host_quota()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor as _;
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let package = tempfile::tempdir()?;
        for file in ["tokenizer.json", "inference_metadata.yaml"] {
            std::fs::copy(root.join(file), package.path().join(file))?;
        }
        let tokenizer_path = package.path().join("tokenizer.json");
        let mut tokenizer_json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&tokenizer_path)?)?;
        tokenizer_json["decoder"] = serde_json::json!({
            "type": "Sequence", "decoders": [{"type":"ByteFallback"}, {"type":"Fuse"}]
        });
        std::fs::write(&tokenizer_path, serde_json::to_vec(&tokenizer_json)?)?;
        let tokenizer = onnx_genai_model_io::Tokenizer::from_file(&tokenizer_path)?;
        // The canonical upstream tokenizer, not a host-side concatenation,
        // proves this fixture's explicit lossless saved-decoder semantics.
        assert_eq!(
            tokenizer
                .inner()
                .decode(&[4, 4], true)
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            "hellohello"
        );
        assert_eq!(tokenizer.decode(&vec![4; 514])?, "hello".repeat(514));
        assert_eq!(tokenizer.decode_with_special_tokens(&[4, 3])?, "hello<eos>");
        // Keep the response active after its actual Native token. This permits
        // retaining the exact prepared completion owner across the forward and
        // independently exhausting every remaining Host byte before consuming it.
        let graph = std::fs::read_to_string(root.join("model.onnx.textproto"))?.replace(
            "node { input: \"responding\" input: \"cancelling\" output: \"done\" op_type: \"Or\" }",
            "node { input: \"cancelling\" output: \"done\" op_type: \"Identity\" }",
        );
        std::fs::write(package.path().join("model.onnx.textproto"), graph)?;
        for constraint in [
            crate::GenerateConstraint::Regex {
                pattern: "hello".into(),
                prefix: String::new(),
            },
            crate::GenerateConstraint::RawLark {
                grammar: "%llguidance {}\nstart: \"hello\"".into(),
            },
            crate::GenerateConstraint::Gbnf {
                grammar: "root ::= \"hello\"".into(),
                activation: None,
            },
        ] {
            let config = crate::EngineConfig {
                limits: crate::ResourceLimits {
                    host_ram_limit: crate::ResourceLimit::Bytes(32 * 1024 * 1024),
                    ..Default::default()
                },
                ..crate::fixture_engine_config()
            };
            let mut engine = Engine::from_dir(package.path(), config)?;
            let scope = engine.processor_allocation_scope()?;
            let memory = engine.governor.memory().clone();
            let (mut session, _) = engine.open_realtime_session(
                RealtimeMode::Realtime,
                &[],
                TextResources::default(),
                crate::GenerationControl::new(),
            )?;
            session.set_constraint(Some(constraint))?;
            let mut prepared = session.grammar.as_ref().unwrap().prepare_finish()?;
            let output = session.step(
                RealtimeInput::Generate(&[]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert_eq!(output.tokens, [4]);
            assert!(!output.done);
            let pressure = scope.allocate::<u8>(
                usize::try_from(memory.available(Tier::Host))?,
                crate::ProcessorAllocationRole::Scratch,
            )?;
            let full = memory.used(Tier::Host);
            assert_eq!(memory.available(Tier::Host), 0);
            let grammar = session.grammar.as_mut().unwrap();
            assert!(grammar.finish_prepared(&mut prepared)?);
            let after_completion = memory.used(Tier::Host);
            assert!(
                after_completion <= full,
                "completion consumes existing owners without fresh Host admission; replacing an earlier history owner may refund its capacity"
            );
            grammar.text_ended = true;
            let terminal = grammar.mask()?;
            assert!(terminal.iter().all(|allowed| !allowed));
            assert_eq!(
                memory.used(Tier::Host),
                after_completion,
                "terminal mask reuses standing physical backing under pressure"
            );
            drop(terminal);
            drop(pressure);
        }
        Ok(())
    }

    #[test]
    fn native_realtime_rejects_ignored_masks_and_premature_completion_until_reset()
    -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        for (ignored, pattern, diagnostic) in [
            (true, "hello", "forbidden by token_mask"),
            (
                false,
                "hello world",
                "completed before its constrained grammar",
            ),
        ] {
            let package = tempfile::tempdir()?;
            for file in ["tokenizer.json", "inference_metadata.yaml"] {
                std::fs::copy(root.join(file), package.path().join(file))?;
            }
            let mut graph = std::fs::read_to_string(root.join("model.onnx.textproto"))?;
            if ignored {
                graph = graph.replace(
                    "input: \"effective_mask\" input: \"ranked_logits\"",
                    "input: \"all_allowed\" input: \"ranked_logits\"",
                );
            }
            std::fs::write(package.path().join("model.onnx.textproto"), graph)?;
            let mut engine = Engine::from_dir(package.path(), crate::fixture_engine_config())?;
            let (mut session, _) = engine.open_realtime_session(
                RealtimeMode::Realtime,
                &[],
                TextResources::default(),
                crate::GenerationControl::new(),
            )?;
            session.set_constraint(Some(crate::GenerateConstraint::Regex {
                pattern: pattern.into(),
                prefix: String::new(),
            }))?;
            let failure = session
                .step(
                    RealtimeInput::Generate(&[7]),
                    RealtimeTokenBudget::Unlimited,
                    crate::GenerationControl::new(),
                )
                .unwrap_err();
            assert!(format!("{failure:#}").contains(diagnostic), "{failure:#}");
            let poisoned = session
                .step(
                    RealtimeInput::Poll,
                    RealtimeTokenBudget::Unlimited,
                    crate::GenerationControl::new(),
                )
                .unwrap_err();
            assert!(poisoned.to_string().contains("requires native reset"));
            session.configure(RealtimeMode::Realtime, &[], crate::GenerationControl::new())?;
            let recovered = session.step(
                RealtimeInput::Generate(&[7]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert_eq!(recovered.tokens, [31]);
        }
        Ok(())
    }

    #[test]
    fn native_realtime_advances_grammar_across_poll_quanta_and_admits_eos_only_at_completion()
    -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let package = tempfile::tempdir()?;
        for file in ["tokenizer.json", "inference_metadata.yaml"] {
            std::fs::copy(root.join(file), package.path().join(file))?;
        }
        let graph = std::fs::read_to_string(root.join("model.onnx.textproto"))?
            .replace("node { input: \"generating\" input: \"asr\"", "initializer { name: \"polling_op\" data_type: 7 int64_data: 7 }\nnode { input: \"operation\" input: \"polling_op\" output: \"polling\" op_type: \"Equal\" }\nnode { input: \"generating\" input: \"polling\" output: \"decoding\" op_type: \"Or\" }\nnode { input: \"decoding\" input: \"asr\"")
            .replace("node { input: \"generating\" output: \"candidate_tokens\"", "node { input: \"decoding\" output: \"candidate_tokens\"")
            .replace("node { input: \"responding\" input: \"cancelling\" output: \"done\" op_type: \"Or\" }", "node { input: \"tokens_out\" output: \"emitted_id\" op_type: \"ReduceSum\" attribute { name: \"keepdims\" i: 0 type: INT } }\nnode { input: \"emitted_id\" input: \"three\" output: \"ending\" op_type: \"Equal\" }\nnode { input: \"ending\" input: \"cancelling\" output: \"done\" op_type: \"Or\" }");
        std::fs::write(package.path().join("model.onnx.textproto"), graph)?;
        let mut engine = Engine::from_dir(package.path(), crate::fixture_engine_config())?;
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            TextResources::default(),
            crate::GenerationControl::new(),
        )?;
        session.set_constraint(Some(crate::GenerateConstraint::Regex {
            pattern: "hello world".into(),
            prefix: String::new(),
        }))?;
        for (input, expected, done) in [
            (RealtimeInput::Generate(&[]), 4, false),
            (RealtimeInput::Poll, 5, false),
            (RealtimeInput::Poll, 3, true),
        ] {
            let output = session.step(
                input,
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert_eq!(output.tokens, [expected]);
            assert_eq!(output.done, done);
            assert!(!output.needs_input);
        }
        assert!(session.grammar.is_none());
        Ok(())
    }

    #[test]
    fn native_realtime_limit_provenance_requires_a_terminal_fully_consumed_allowance()
    -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        for (claim, terminal, budget, constrained, valid) in [
            (true, true, RealtimeTokenBudget::Remaining(1), false, true),
            (false, true, RealtimeTokenBudget::Remaining(1), false, true),
            (true, true, RealtimeTokenBudget::Remaining(2), false, false),
            (true, true, RealtimeTokenBudget::Unlimited, false, false),
            (true, false, RealtimeTokenBudget::Remaining(1), false, false),
            (true, true, RealtimeTokenBudget::Remaining(1), true, true),
            (false, true, RealtimeTokenBudget::Remaining(1), true, false),
        ] {
            let package = tempfile::tempdir()?;
            std::fs::copy(
                root.join("tokenizer.json"),
                package.path().join("tokenizer.json"),
            )?;
            let mut metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(
                root.join("inference_metadata.yaml"),
            )?)?;
            metadata["profiles"]["live"]["outputs"]["output_limit_reached"] = "limited".into();
            let workflow = &mut metadata["pipeline"]["workflow"];
            workflow["outputs"]["limited"] = workflow["outputs"]["done"].clone();
            workflow["steps"][0]["outputs"]["limited"] = "chunk.limited".into();
            workflow["steps"]
                .as_sequence_mut()
                .unwrap()
                .push(serde_yaml::from_str(
                    "{kind: emit, value: chunk.limited, output: limited, mode: replace}",
                )?);
            std::fs::write(
                package.path().join("inference_metadata.yaml"),
                serde_yaml::to_string(&metadata)?,
            )?;
            let mut graph = std::fs::read_to_string(root.join("model.onnx.textproto"))?
                .replace("graph { name: \"stateful_realtime_quantum\"", &format!(
                    "graph {{ name: \"stateful_realtime_quantum\"\ninitializer {{ name: \"limit_claim\" data_type: 9 int32_data: {} }}\nnode {{ input: \"responding\" input: \"limit_claim\" output: \"limited\" op_type: \"And\" }}\noutput {{ name: \"limited\" type {{ tensor_type {{ elem_type: 9 shape {{}} }} }} }}",
                    i32::from(claim)));
            if !terminal {
                graph = graph.replace(
                    "node { input: \"responding\" input: \"cancelling\" output: \"done\" op_type: \"Or\" }",
                    "node { input: \"cancelling\" output: \"done\" op_type: \"Identity\" }");
            }
            std::fs::write(package.path().join("model.onnx.textproto"), graph)?;
            let mut engine = Engine::from_dir(package.path(), crate::fixture_engine_config())?;
            let (mut session, initial) = engine.open_realtime_session(
                RealtimeMode::Realtime,
                &[],
                TextResources::default(),
                crate::GenerationControl::new(),
            )?;
            assert_eq!(initial.output_limit_reached, Some(false));
            if constrained {
                session.set_constraint(Some(crate::GenerateConstraint::Regex {
                    pattern: "hello world".into(),
                    prefix: String::new(),
                }))?;
            }
            let result = session.step(
                RealtimeInput::Generate(&[4]),
                budget,
                crate::GenerationControl::new(),
            );
            if valid {
                assert_eq!(result?.output_limit_reached, Some(claim));
            } else {
                let failure = result.unwrap_err();
                let diagnostic = if constrained && !claim {
                    "constrained grammar"
                } else {
                    "output_limit_reached"
                };
                assert!(failure.to_string().contains(diagnostic), "{failure:#}");
            }
        }
        Ok(())
    }

    #[test]
    fn native_realtime_budget_cannot_be_bypassed_by_underreported_usage() -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let package = tempfile::tempdir()?;
        for file in ["tokenizer.json", "inference_metadata.yaml"] {
            std::fs::copy(root.join(file), package.path().join(file))?;
        }
        let graph = std::fs::read_to_string(root.join("model.onnx.textproto"))?
            .replace(
                "input: \"responding\" input: \"output_token_budget\"",
                "input: \"responding\" input: \"unlimited\"",
            )
            .replace(
                "node { input: \"tokens_out\" output: \"count\" op_type: \"Size\" }",
                "node { input: \"zero\" output: \"count\" op_type: \"Identity\" }",
            );
        std::fs::write(package.path().join("model.onnx.textproto"), graph)?;
        let mut engine = Engine::from_dir(package.path(), crate::fixture_engine_config())?;
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            TextResources::default(),
            crate::GenerationControl::new(),
        )?;
        for (remaining, diagnostic) in [(0, "only 0 remaining"), (2, "underreports")] {
            session.configure(RealtimeMode::Realtime, &[], crate::GenerationControl::new())?;
            session.set_constraint(Some(crate::GenerateConstraint::Regex {
                pattern: "hello".into(),
                prefix: String::new(),
            }))?;
            let failure = session
                .step(
                    RealtimeInput::Generate(&[]),
                    RealtimeTokenBudget::Remaining(remaining),
                    crate::GenerationControl::new(),
                )
                .unwrap_err();
            assert!(failure.to_string().contains(diagnostic), "{failure:#}");
        }
        Ok(())
    }

    #[test]
    fn native_realtime_keeps_codec_tail_after_text_eos() -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let package = tempfile::tempdir()?;
        for file in ["tokenizer.json", "inference_metadata.yaml"] {
            std::fs::copy(root.join(file), package.path().join(file))?;
        }
        let graph = std::fs::read_to_string(root.join("model.onnx.textproto"))?
            .replace("node { input: \"generating\" input: \"asr\"", "initializer { name: \"polling_op\" data_type: 7 int64_data: 7 }\nnode { input: \"operation\" input: \"polling_op\" output: \"polling\" op_type: \"Equal\" }\nnode { input: \"generating\" input: \"polling\" output: \"decoding\" op_type: \"Or\" }\nnode { input: \"decoding\" input: \"asr\"")
            .replace("node { input: \"generating\" output: \"candidate_tokens\"", "node { input: \"sampling\" output: \"candidate_tokens\"")
            .replace("node { input: \"responding\" input: \"cancelling\" output: \"done\" op_type: \"Or\" }", r#"node { input: "token_mask" output: "allowed_bits" op_type: "Cast" attribute { name: "to" i: 7 type: INT } }
node { input: "allowed_bits" output: "allowed_count" op_type: "ReduceSum" attribute { name: "keepdims" i: 0 type: INT } }
node { input: "allowed_count" input: "zero" output: "no_allowed" op_type: "Equal" }
node { input: "has_mask" input: "no_allowed" output: "text_finished" op_type: "And" }
node { input: "text_finished" output: "text_active" op_type: "Not" }
node { input: "decoding" input: "text_active" output: "sampling" op_type: "And" }
node { input: "text_finished" input: "cancelling" output: "done" op_type: "Or" }
initializer { name: "tail" data_type: 1 dims: 1 float_data: 0.25 }
node { input: "text_finished" output: "audio_out" op_type: "If"
attribute { name: "then_branch" type: GRAPH g { name: "codec_tail" node { input: "tail" output: "result" op_type: "Identity" } output { name: "result" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } } } }
attribute { name: "else_branch" type: GRAPH g { name: "live_audio" node { input: "raw_audio" output: "result" op_type: "Identity" } output { name: "result" type { tensor_type { elem_type: 1 shape { dim { dim_param: "samples" } } } } } } }
}"#)
            .replace("output: \"audio_out\" op_type: \"Add\"", "output: \"raw_audio\" op_type: \"Add\"");
        std::fs::write(package.path().join("model.onnx.textproto"), graph)?;
        let mut engine = Engine::from_dir(package.path(), crate::fixture_engine_config())?;
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            TextResources::default(),
            crate::GenerationControl::new(),
        )?;
        session.set_constraint(Some(crate::GenerateConstraint::Regex {
            pattern: "hello".into(),
            prefix: String::new(),
        }))?;
        for (input, expected) in [(RealtimeInput::Generate(&[]), 4), (RealtimeInput::Poll, 3)] {
            let output = session.step(
                input,
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert_eq!(output.tokens, [expected]);
            assert!(!output.done);
            assert!(!output.needs_input);
        }
        let tail = session.step(
            RealtimeInput::Poll,
            RealtimeTokenBudget::Unlimited,
            crate::GenerationControl::new(),
        )?;
        assert!(tail.tokens.is_empty());
        assert_eq!(tail.audio, [0.25]);
        assert!(tail.done);
        assert!(session.grammar.is_none());
        Ok(())
    }

    #[test]
    fn native_realtime_logical_completion_does_not_require_an_eos_role() -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let package = tempfile::tempdir()?;
        for file in ["tokenizer.json", "model.onnx.textproto"] {
            std::fs::copy(root.join(file), package.path().join(file))?;
        }
        let metadata = std::fs::read_to_string(root.join("inference_metadata.yaml"))?
            .replace("eos_token_id: [3]", "eos_token_id: []");
        std::fs::write(package.path().join("inference_metadata.yaml"), metadata)?;
        let mut engine = Engine::from_dir(package.path(), crate::fixture_engine_config())?;
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            TextResources::default(),
            crate::GenerationControl::new(),
        )?;
        assert!(session.contract.ending_tokens().is_empty());
        session.set_constraint(Some(crate::GenerateConstraint::Regex {
            pattern: "hello".into(),
            prefix: String::new(),
        }))?;
        let output = session.step(
            RealtimeInput::Generate(&[]),
            RealtimeTokenBudget::Unlimited,
            crate::GenerationControl::new(),
        )?;
        assert_eq!(output.tokens, [4]);
        assert!(output.done);
        Ok(())
    }

    #[test]
    fn native_realtime_masks_follow_actual_token_id_span_with_vocabulary_holes()
    -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let package = tempfile::tempdir()?;
        let mut tokenizer: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("tokenizer.json"))?)?;
        tokenizer["model"]["vocab"]["tok31"] = serde_json::json!(40);
        std::fs::write(
            package.path().join("tokenizer.json"),
            serde_json::to_vec(&tokenizer)?,
        )?;
        std::fs::write(
            package.path().join("inference_metadata.yaml"),
            std::fs::read_to_string(root.join("inference_metadata.yaml"))?
                .replace("vocab_size: 32", "vocab_size: 41")
                .replace(
                    "schema_version: v1.13",
                    "schema_version: v1.13\nmodel: { vocab_size: 41 }",
                ),
        )?;
        let graph = std::fs::read_to_string(root.join("model.onnx.textproto"))?
            .lines()
            .map(|line| {
                if line.starts_with("initializer { name: \"ranked_logits\"") {
                    format!(
                        "initializer {{ name: \"ranked_logits\" data_type: 1 dims: 41 {} }}",
                        (0..41)
                            .map(|i| format!("float_data: {i}"))
                            .collect::<Vec<_>>()
                            .join(" ")
                    )
                } else if line.starts_with("initializer { name: \"all_allowed\"") {
                    format!(
                        "initializer {{ name: \"all_allowed\" data_type: 9 dims: 41 {} }}",
                        std::iter::repeat_n("int32_data: 1", 41)
                            .collect::<Vec<_>>()
                            .join(" ")
                    )
                } else {
                    line.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(package.path().join("model.onnx.textproto"), graph)?;
        let mut engine = Engine::from_dir(package.path(), crate::fixture_engine_config())?;
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            TextResources::default(),
            crate::GenerationControl::new(),
        )?;
        session.set_constraint(Some(crate::GenerateConstraint::Regex {
            pattern: "tok31".into(),
            prefix: String::new(),
        }))?;
        let output = session.step(
            RealtimeInput::Generate(&[]),
            RealtimeTokenBudget::Unlimited,
            crate::GenerationControl::new(),
        )?;
        assert_eq!(output.tokens, [40]);
        assert!(output.done);
        Ok(())
    }

    #[test]
    fn native_realtime_transmits_remaining_response_budget_without_quantum_clamping()
    -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let package = tempfile::tempdir()?;
        for file in ["tokenizer.json", "inference_metadata.yaml"] {
            std::fs::copy(root.join(file), package.path().join(file))?;
        }
        let graph = std::fs::read_to_string(root.join("model.onnx.textproto"))?.replace("node { input: \"responding\" input: \"cancelling\" output: \"done\" op_type: \"Or\" }", "node { input: \"output_token_budget\" input: \"count\" output: \"limit_equal\" op_type: \"Equal\" }\nnode { input: \"limit_equal\" input: \"responding\" output: \"limit_done\" op_type: \"And\" }\nnode { input: \"limit_done\" input: \"cancelling\" output: \"done\" op_type: \"Or\" }");
        std::fs::write(package.path().join("model.onnx.textproto"), graph)?;
        let mut engine = Engine::from_dir(package.path(), crate::fixture_engine_config())?;
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            TextResources::default(),
            crate::GenerationControl::new(),
        )?;
        session.set_constraint(Some(crate::GenerateConstraint::Regex {
            pattern: "hello world".into(),
            prefix: String::new(),
        }))?;
        let output = session.step(
            RealtimeInput::Generate(&[]),
            RealtimeTokenBudget::Remaining(4),
            crate::GenerationControl::new(),
        )?;
        assert_eq!(output.tokens, [4]);
        assert!(
            !output.done,
            "one quantum must not masquerade as the remaining response allowance"
        );
        assert!(
            session
                .step(
                    RealtimeInput::Cancel,
                    RealtimeTokenBudget::Unlimited,
                    crate::GenerationControl::new()
                )?
                .done
        );
        Ok(())
    }

    #[test]
    fn native_realtime_allows_budget_truncation_but_rejects_premature_model_completion()
    -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let mut engine = Engine::from_dir(&root, crate::fixture_engine_config())?;
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            TextResources::default(),
            crate::GenerationControl::new(),
        )?;
        session.set_constraint(Some(crate::GenerateConstraint::Regex {
            pattern: "hello world".into(),
            prefix: String::new(),
        }))?;
        let output = session.step(
            RealtimeInput::Generate(&[]),
            RealtimeTokenBudget::Remaining(1),
            crate::GenerationControl::new(),
        )?;
        assert_eq!(output.tokens, [4]);
        assert!(output.done);
        session.configure(RealtimeMode::Realtime, &[], crate::GenerationControl::new())?;
        session.set_constraint(Some(crate::GenerateConstraint::Regex {
            pattern: "hello world".into(),
            prefix: String::new(),
        }))?;
        let failure = session
            .step(
                RealtimeInput::Generate(&[]),
                RealtimeTokenBudget::Remaining(4),
                crate::GenerationControl::new(),
            )
            .unwrap_err();
        assert!(
            failure
                .to_string()
                .contains("completed before its constrained grammar"),
            "{failure:#}"
        );
        Ok(())
    }

    #[test]
    fn native_realtime_applies_response_grammar_before_selecting_tokens() -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let mut engine = Engine::from_dir(&root, crate::fixture_engine_config())?;
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            TextResources::default(),
            crate::GenerationControl::new(),
        )?;
        let baseline = session.step(
            RealtimeInput::Generate(&[7]),
            RealtimeTokenBudget::Unlimited,
            crate::GenerationControl::new(),
        )?;
        assert_eq!(baseline.tokens, [31]);
        for (pattern, expected) in [("hello", 4), ("world", 5)] {
            session.set_constraint(Some(crate::GenerateConstraint::Regex {
                pattern: pattern.into(),
                prefix: String::new(),
            }))?;
            let output = session.step(
                RealtimeInput::Generate(&[7]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert_eq!(output.tokens, [expected]);
            assert!(output.done);
            assert_eq!(output.output_tokens, 1);
            assert!(
                session.grammar.is_none(),
                "completed response releases its grammar"
            );
        }
        Ok(())
    }

    #[test]
    fn native_realtime_quanta_keep_state_and_drop_closes_the_session() -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime");
        let mut engine = Engine::from_dir(&root, crate::fixture_engine_config())?;
        let closed_id;
        {
            let (mut session, initial) = engine.open_realtime_session(
                RealtimeMode::Duplex,
                &[4, 5],
                TextResources::default(),
                crate::GenerationControl::new(),
            )?;
            closed_id = session.id;
            assert_eq!(initial.tokens, [4, 5]);
            assert_eq!((initial.prompt_tokens, initial.output_tokens), (2, 2));
            assert!(!initial.done);
            assert!(initial.audio.is_empty());
            assert_eq!(
                session
                    .step(
                        RealtimeInput::Audio(&[0.1, 0.2]),
                        RealtimeTokenBudget::Unlimited,
                        crate::GenerationControl::new()
                    )?
                    .audio,
                [0.1, 0.2]
            );
            let next = session.step(
                RealtimeInput::Audio(&[0.2]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert!((next.audio[0] - 0.5).abs() < 1e-6);
            assert!(
                !session
                    .step(
                        RealtimeInput::Poll,
                        RealtimeTokenBudget::Unlimited,
                        crate::GenerationControl::new()
                    )?
                    .done
            );
            assert!(
                session
                    .step(
                        RealtimeInput::Cancel,
                        RealtimeTokenBudget::Unlimited,
                        crate::GenerationControl::new()
                    )?
                    .done
            );
            let reset =
                session.configure(RealtimeMode::Duplex, &[6], crate::GenerationControl::new())?;
            assert_eq!(reset.tokens, [6]);
            assert_eq!(
                session
                    .step(
                        RealtimeInput::Audio(&[0.1]),
                        RealtimeTokenBudget::Unlimited,
                        crate::GenerationControl::new()
                    )?
                    .audio,
                [0.1]
            );
            let error = session
                .step(
                    RealtimeInput::Text(&[4, 5]),
                    RealtimeTokenBudget::Remaining(1),
                    crate::GenerationControl::new(),
                )
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("output_token_budget") && error.contains("only 1"),
                "{error}"
            );
            assert!(
                session
                    .step(
                        RealtimeInput::Poll,
                        RealtimeTokenBudget::Unlimited,
                        crate::GenerationControl::new()
                    )
                    .unwrap_err()
                    .to_string()
                    .contains("requires native reset")
            );
            session.configure(RealtimeMode::Duplex, &[], crate::GenerationControl::new())?;
            assert_eq!(
                session
                    .step(
                        RealtimeInput::Audio(&[0.1]),
                        RealtimeTokenBudget::Unlimited,
                        crate::GenerationControl::new()
                    )?
                    .audio,
                [0.1]
            );

            session.step(
                RealtimeInput::Audio(&[0.6]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert!(
                session
                    .step(
                        RealtimeInput::Audio(&[0.6]),
                        RealtimeTokenBudget::Unlimited,
                        crate::GenerationControl::new()
                    )?
                    .audio[0]
                    > 1.0,
                "finite model peaks are preserved until PCM16 transport saturation"
            );
            assert!(
                session
                    .step(
                        RealtimeInput::Audio(&[f32::NAN]),
                        RealtimeTokenBudget::Unlimited,
                        crate::GenerationControl::new()
                    )
                    .unwrap_err()
                    .to_string()
                    .contains("PCM")
            );
            assert!(
                session
                    .step(
                        RealtimeInput::Audio(&[0.0; 321]),
                        RealtimeTokenBudget::Unlimited,
                        crate::GenerationControl::new()
                    )
                    .unwrap_err()
                    .to_string()
                    .contains("320")
            );
        }
        assert!(
            engine.session_token_count(closed_id).is_err(),
            "dropped realtime session must be removed from the canonical engine registry"
        );
        // A separately owned session starts from the model's initializer rather
        // than retaining the previous connection's codec/conversation history.
        let (mut next, _) = engine.open_realtime_session(
            RealtimeMode::Transcription,
            &[],
            TextResources::default(),
            crate::GenerationControl::new(),
        )?;
        assert_eq!(
            next.step(
                RealtimeInput::Audio(&[0.1]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new()
            )?
            .audio,
            [0.1]
        );
        Ok(())
    }
    #[cfg(feature = "native-backend")]
    fn logical_cancel_native_package(
        piece: &str,
        cancel_token: Option<u32>,
    ) -> anyhow::Result<tempfile::TempDir> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let package = tempfile::tempdir()?;
        std::fs::copy(
            root.join("inference_metadata.yaml"),
            package.path().join("inference_metadata.yaml"),
        )?;
        let mut tokenizer: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("tokenizer.json"))?)?;
        tokenizer["model"]["vocab"]
            .as_object_mut()
            .unwrap()
            .remove("tok16");
        tokenizer["model"]["vocab"][piece] = serde_json::json!(16);
        tokenizer["added_tokens"].as_array_mut().unwrap().push(serde_json::json!({"id":16,"content":piece,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}));
        tokenizer["decoder"] = serde_json::json!({"type":"Fuse"});
        std::fs::write(
            package.path().join("tokenizer.json"),
            serde_json::to_vec(&tokenizer)?,
        )?;
        let mut graph = std::fs::read_to_string(root.join("model.onnx.textproto"))?;
        let done =
            "node { input: \"responding\" input: \"cancelling\" output: \"done\" op_type: \"Or\" }";
        assert!(graph.contains(done));
        // The authored Cancel branch also checks the actual mask input. This
        // proves transport of a full-width all-false vocabulary mask, rather
        // than merely disabling host-side continuation validation.
        graph = graph.replace(done, concat!(
            "initializer { name: \"cancel_mask_width\" data_type: 7 int64_data: 32 }\n",
            "node { input: \"cancelling\" output: \"done\" op_type: \"If\"\n",
            "attribute { name: \"then_branch\" type: GRAPH g { name: \"cancel_mask_contract\"\n",
            "node { input: \"token_mask\" output: \"width\" op_type: \"Size\" }\n",
            "node { input: \"width\" input: \"cancel_mask_width\" output: \"width_ok\" op_type: \"Equal\" }\n",
            "node { input: \"token_mask\" output: \"bits\" op_type: \"Cast\" attribute { name: \"to\" i: 7 type: INT } }\n",
            "node { input: \"bits\" output: \"allowed_count\" op_type: \"ReduceSum\" attribute { name: \"keepdims\" i: 0 type: INT } }\n",
            "node { input: \"allowed_count\" input: \"zero\" output: \"none_allowed\" op_type: \"Equal\" }\n",
            "node { input: \"width_ok\" input: \"none_allowed\" output: \"result\" op_type: \"And\" }\n",
            "output { name: \"result\" type { tensor_type { elem_type: 9 shape {} } } } } }\n",
            "attribute { name: \"else_branch\" type: GRAPH g { name: \"ongoing_response\" node { input: \"cancelling\" output: \"result\" op_type: \"Identity\" } output { name: \"result\" type { tensor_type { elem_type: 9 shape {} } } } } }\n",
            "}"
        ));
        if let Some(id) = cancel_token {
            let slice = "node { input: \"candidate_tokens\" input: \"axis\" input: \"ends\" input: \"axis\" output: \"tokens_out\" op_type: \"Slice\" }";
            assert!(graph.contains(slice));
            let attack = format!(
                concat!(
                    "node {{ input: \"candidate_tokens\" input: \"axis\" input: \"ends\" input: \"axis\" output: \"normal_tokens\" op_type: \"Slice\" }}\n",
                    "initializer {{ name: \"cancel_token\" data_type: 7 dims: 1 int64_data: {} }}\n",
                    "node {{ input: \"cancelling\" output: \"tokens_out\" op_type: \"If\"\n",
                    "attribute {{ name: \"then_branch\" type: GRAPH g {{ name: \"illegal_cancel_text\" node {{ input: \"cancel_token\" output: \"result\" op_type: \"Identity\" }} output {{ name: \"result\" type {{ tensor_type {{ elem_type: 7 shape {{ dim {{ dim_value: 1 }} }} }} }} }} }} }}\n",
                    "attribute {{ name: \"else_branch\" type: GRAPH g {{ name: \"ordinary_output\" node {{ input: \"normal_tokens\" output: \"result\" op_type: \"Identity\" }} output {{ name: \"result\" type {{ tensor_type {{ elem_type: 7 shape {{ dim {{ dim_param: \"emitted_tokens\" }} }} }} }} }} }} }}\n",
                    "}}"
                ),
                id
            );
            graph = graph.replace(slice, &attack);
        }
        std::fs::write(package.path().join("model.onnx.textproto"), graph)?;
        Ok(package)
    }

    #[cfg(feature = "native-backend")]
    fn native_cancel_config() -> crate::EngineConfig {
        crate::EngineConfig {
            decode_backend: crate::EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        }
    }

    #[cfg(feature = "native-backend")]
    fn logical_hello_constraint() -> crate::GenerateConstraint {
        crate::GenerateConstraint::JsonSchema {
            schema: serde_json::json!({"const":"hello"}).to_string(),
            prefix: String::new(),
        }
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_realtime_cancels_logical_prefix_without_any_continuation_and_rearms()
    -> anyhow::Result<()> {
        let package = logical_cancel_native_package("\"hello", None)?;
        let mut engine = Engine::from_dir(package.path(), native_cancel_config())?;
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            TextResources::default(),
            crate::GenerationControl::new(),
        )?;
        for _ in 0..2 {
            session.set_constraint(Some(logical_hello_constraint()))?;
            assert!(matches!(
                &session.grammar.as_ref().unwrap().constraint,
                RealtimeConstraint::Logical(_)
            ));
            let first = session.step(
                RealtimeInput::Generate(&[]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert_eq!(first.tokens, [16]);
            assert_eq!(first.output_tokens, 1);
            assert!(!first.done);
            let grammar = session.grammar.as_ref().unwrap();
            assert!(!grammar.can_finish()?);
            // The real tokenizer has no closing-quote token. Ordinary sampling
            // cannot continue; cancellation must still execute its native graph.
            let exhausted = grammar.mask().unwrap_err();
            assert!(
                exhausted
                    .to_string()
                    .contains("admits no token before logical completion"),
                "{exhausted:#}"
            );
            let cancelled = session.step(
                RealtimeInput::Cancel,
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert!(cancelled.done);
            assert!(cancelled.tokens.is_empty());
            assert_eq!(cancelled.output_tokens, 0);
            assert!(session.grammar.is_none());
            assert!(matches!(session.health, SessionHealth::Ready));
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_realtime_rejects_cancel_text_and_eos_even_when_grammar_would_allow_them()
    -> anyhow::Result<()> {
        for (id, piece) in [(16_u32, "\"hello"), (3, "\"hello\"")] {
            let package = logical_cancel_native_package(piece, Some(id))?;
            let mut engine = Engine::from_dir(package.path(), native_cancel_config())?;
            let (mut session, _) = engine.open_realtime_session(
                RealtimeMode::Realtime,
                &[],
                TextResources::default(),
                crate::GenerationControl::new(),
            )?;
            session.set_constraint(Some(logical_hello_constraint()))?;
            if id == 3 {
                let complete = session.step(
                    RealtimeInput::Generate(&[]),
                    RealtimeTokenBudget::Unlimited,
                    crate::GenerationControl::new(),
                )?;
                assert_eq!(complete.tokens, [16]);
                assert!(!complete.done);
                assert!(session.grammar.as_ref().unwrap().can_finish()?);
            }
            // Distinguish a truly non-generating Cancel mask from simply
            // reusing the ordinary allowed grammar mask (text or ending).
            assert_eq!(
                session.grammar.as_ref().unwrap().mask()?.get(id as usize),
                Some(&true)
            );
            let failure = session
                .step(
                    RealtimeInput::Cancel,
                    RealtimeTokenBudget::Unlimited,
                    crate::GenerationControl::new(),
                )
                .unwrap_err();
            assert!(
                format!("{failure:#}").contains(&format!("token {id} forbidden by token_mask")),
                "{failure:#}"
            );
            assert!(matches!(session.health, SessionHealth::RequiresReset));
            assert!(session.grammar.is_some());
            let blocked = session
                .step(
                    RealtimeInput::Poll,
                    RealtimeTokenBudget::Unlimited,
                    crate::GenerationControl::new(),
                )
                .unwrap_err();
            assert!(blocked.to_string().contains("requires native reset"));
            session.configure(RealtimeMode::Realtime, &[], crate::GenerationControl::new())?;
            assert!(session.grammar.is_none());
            assert!(matches!(session.health, SessionHealth::Ready));
            let recovered = session.step(
                RealtimeInput::Generate(&[]),
                RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert_eq!(recovered.tokens, [31]);
        }
        Ok(())
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn native_realtime_shared_catalog_keeps_plain_wire_beside_empty_args_and_refuses_forced_empty_before_replacing_owner()
    -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let mut engine = Engine::from_dir(&root, crate::fixture_engine_config())?;
        let (mut session, _) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &[],
            TextResources::default(),
            crate::GenerationControl::new(),
        )?;
        let parameters =
            std::collections::BTreeMap::from([("empty".to_owned(), serde_json::json!(false))]);
        session.set_constraint(Some(crate::GenerateConstraint::LarkCatalog {
            grammar: "start: \"hello\"".into(),
            parameters: parameters.clone(),
            selected: None,
            prefix: String::new(),
            spelling: crate::GrammarSpelling::Literal,
        }))?;
        let before = session.grammar.as_ref().unwrap().mask()?.to_vec();
        assert!(before[4], "the active grammar must allow hello");
        let error = session
            .set_constraint(Some(crate::GenerateConstraint::LarkCatalog {
                grammar: "start: @parameter_0".into(),
                parameters,
                selected: Some(std::collections::BTreeSet::from(["empty".to_owned()])),
                prefix: String::new(),
                spelling: crate::GrammarSpelling::Literal,
            }))
            .unwrap_err();
        assert!(format!("{error:#}").contains("empty"), "{error:#}");
        assert_eq!(
            session.grammar.as_ref().unwrap().mask()?.as_ref(),
            before.as_slice(),
            "failed replacement must preserve the active grammar's actual token mask"
        );
        let output = session.step(
            RealtimeInput::Generate(&[7]),
            RealtimeTokenBudget::Unlimited,
            crate::GenerationControl::new(),
        )?;
        assert_eq!(output.tokens, [4]);
        assert!(output.done);
        assert_eq!(output.output_tokens, 1);
        assert!(session.grammar.is_none());
        Ok(())
    }
}
