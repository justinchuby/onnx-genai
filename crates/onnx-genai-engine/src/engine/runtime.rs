//! Runtime session, generation, and prefix-connector APIs.

use super::*;
#[cfg(feature = "native-backend")]
use crate::PipelineGenerateRequest;

use super::session_state::{CheckedPosition, SessionLen, SessionStore};

struct OrtPrefixTensor {
    name: String,
    shape: Vec<i64>,
    dtype: DataType,
    bytes: Vec<u8>,
}

struct OrtPrefixSnapshot {
    length: usize,
    tensors: Vec<OrtPrefixTensor>,
    _lease: onnx_runtime_memory_governor::MemoryLease,
}

fn generate_uses_scheduler(_backend: EngineDecodeBackend) -> bool {
    true
}

/// Inspect owned cache payloads, never merely a remembered token history.
fn retained_prefix_cache_tokens(cache: &mut PrefixCache, tokens: &[TokenId]) -> usize {
    let snapshot = cache
        .lookup_snapshot::<OrtPrefixSnapshot>(tokens)
        .map_or(0, |(length, _)| length);
    let (paged, _) = cache.lookup(tokens);
    snapshot.max(paged)
}

impl SessionLen for Engine {
    fn logical_len(&self, id: SessionId) -> Option<usize> {
        if !self.holds_decode_core() {
            return hosted_logical_len(self, id);
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            return native_logical_len(self, id);
        }
        ort_logical_len(self, id)
    }
}

pub(super) fn hosted_logical_len(engine: &Engine, id: SessionId) -> Option<usize> {
    let counted_tokens = *engine.workflow_sessions.get(&id)?;
    Some(
        engine
            .workflow
            .session_conversation_len(&id.to_string())
            .unwrap_or(counted_tokens),
    )
}

fn ort_logical_len(engine: &Engine, id: SessionId) -> Option<usize> {
    engine.sessions.get(&id).map(|state| state.tokens.len())
}

#[cfg(feature = "native-backend")]
fn native_logical_len(engine: &Engine, id: SessionId) -> Option<usize> {
    engine
        .native_sessions
        .get(&id)
        .map(|state| state.tokens.len())
}

mod output_policy;
mod session_stores;
#[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
use output_policy::TEST_NATIVE_OUTPUT_STAGE_LIMIT;
use output_policy::preserve_tool_protocol_markers;
#[cfg(all(test, feature = "native-backend"))]
pub(crate) use output_policy::with_native_owner_admission_hook;
#[cfg(feature = "native-backend")]
pub(crate) use output_policy::{CommitOnlyTokenStager, native_output_stage_limit};
pub(crate) use output_policy::{EndTokenPolicy, apply_eos_policy};
#[cfg(all(test, feature = "native-backend"))]
use output_policy::{TEST_NATIVE_OWNER_ADMISSION, with_native_output_stage_limit_for_test};
use session_stores::HostedSessions;
pub(super) use session_stores::OrtSessions;
#[cfg(all(test, feature = "native-backend"))]
use session_stores::apply_native_rewind;
#[cfg(feature = "native-backend")]
pub(crate) use session_stores::poison_native_generation;
#[cfg(feature = "native-backend")]
use session_stores::{NativeSessions, healthy_native_identity};

pub(crate) use super::turn_lifecycle::DecoderTurnParticipant;
#[cfg(test)]
use super::turn_lifecycle::restore_full_prompt_pages;
#[cfg(feature = "native-backend")]
pub(crate) use super::turn_lifecycle::{
    NativeBufferedExecution, NativeCommittedTurn, NativeDecoderTurnParticipant,
    NativePreparedSessionPrompt, NativeSessionTarget, NativeTurnBaseline,
    NativeTurnOutputAuthority, NativeTurnPreparation, native_semantic_prefix_key,
    native_state_boundary,
};

fn generation_budget_cap(cap: ScheduledBudgetCap) -> GenerationBudgetCap {
    GenerationBudgetCap {
        requested_max_new_tokens: cap.requested_max_tokens,
        admitted_max_new_tokens: cap.admitted_max_tokens,
        requested_bytes: cap.requested_bytes,
        admitted_bytes: cap.admitted_bytes,
        available_bytes: cap.available_bytes,
    }
}

#[cfg(feature = "native-backend")]
fn native_workspace_query_rows(
    prompt_rows: usize,
    plan: Option<&NativeSpeculationPlan>,
    effective_max_new_tokens: usize,
    max_context: Option<usize>,
) -> usize {
    let remaining_context = max_context
        .map(|limit| limit.saturating_sub(prompt_rows))
        .unwrap_or(effective_max_new_tokens);
    let verify_rows = plan.map_or(0, |plan| {
        crate::native_speculative::verification_width(
            plan.width,
            effective_max_new_tokens,
            remaining_context,
        )
    });
    prompt_rows.max(verify_rows)
}

impl Engine {
    fn admit_generate_request_with_scheduler(
        &mut self,
        session_id: SessionId,
        prompt_tokens: usize,
        max_new_tokens: usize,
        priority: Priority,
    ) -> anyhow::Result<ScheduledRequest> {
        let request_id = self.scheduler.enqueue_generate_request(
            session_id,
            prompt_tokens,
            max_new_tokens,
            priority,
        );
        let scheduled = match self.scheduler.drive_next_fcfs_result() {
            Ok(Some(scheduled)) => scheduled,
            Ok(None) => {
                self.scheduler.cancel_request(request_id);
                anyhow::bail!(
                    "scheduler had no waiting request after enqueueing request {request_id} for session {session_id}"
                );
            }
            Err(error) => {
                self.scheduler.cancel_request(request_id);
                return Err(error.into());
            }
        };
        if scheduled.request_id != request_id || scheduled.seq_id != session_id {
            self.scheduler.cancel_request(scheduled.request_id);
            if scheduled.request_id != request_id {
                self.scheduler.cancel_request(request_id);
            }
            anyhow::bail!(
                "scheduler admitted request {} for session {}, expected request {} for session {}",
                scheduled.request_id,
                scheduled.seq_id,
                request_id,
                session_id
            );
        }
        Ok(scheduled)
    }

    /// Every token id this model ends generation on.
    ///
    /// Numeric package defaults have one authority:
    /// `package.tokenizer.special_tokens`. Tokenizer assets supply spellings
    /// and chat templates, never an additional numeric stop set.
    pub(crate) fn default_eos_token_ids(&self) -> anyhow::Result<Vec<TokenId>> {
        if let Some(tokens) = self
            .metadata
            .package
            .as_ref()
            .and_then(|package| package.tokenizer.as_ref())
            .and_then(|tokenizer| tokenizer.special_tokens.as_ref())
        {
            return Ok(tokens.eos_token_id.clone());
        }

        let version =
            onnx_genai_metadata::version::normalize(self.metadata.schema_version.as_deref())
                .map_err(anyhow::Error::msg)?;
        if version < onnx_genai_metadata::version::TOKEN_AUTHORITY_SCHEMA_VERSION {
            return Ok(self
                .tokenizer
                .as_deref()
                .map(|tokenizer| tokenizer.legacy_eos_token_ids().to_vec())
                .unwrap_or_default());
        }

        Ok(Vec::new())
    }

    pub(crate) fn default_end_token_policy(&self) -> anyhow::Result<EndTokenPolicy> {
        let eot = self
            .metadata
            .package
            .as_ref()
            .and_then(|p| p.tokenizer.as_ref())
            .and_then(|t| t.special_tokens.as_ref())
            .and_then(|t| t.eot_token_id);
        EndTokenPolicy::new(self.default_eos_token_ids()?, eot)
    }

    /// Apply the model's stop condition to a request.
    ///
    /// Every effective EOS id becomes a stop sequence, not just the first. A
    /// model with two end tokens is stopped by either, which a single
    /// `eos_token_id` field cannot express — and silently dropping the rest
    /// means generation runs past its end and emits control tokens as text.
    ///
    /// A caller's explicit EOS set is a request override. When absent, the
    /// package defaults come from
    /// `package.tokenizer.special_tokens.eos_token_id`.
    pub(super) fn apply_eos_defaults(&self, options: &mut GenerateOptions) -> anyhow::Result<()> {
        apply_eos_policy(options, &self.default_end_token_policy()?)
    }

    /// Effective context limit for a request, combining model metadata,
    /// per-request override, and decode-path capacity.
    /// The package's tokenizer, or an error naming why text decode is
    /// unavailable.
    ///
    /// A workflow package may ship no tokenizer at all (an image-generation
    /// pipeline, for instance). Making that an explicit error here keeps the
    /// absence a diagnosable load-time fact rather than a panic deep in the
    /// decode loop.
    pub(crate) fn require_tokenizer(&self) -> anyhow::Result<&Tokenizer> {
        self.tokenizer
            .as_deref()
            .context("this package declares no tokenizer, so it cannot tokenize or decode text")
    }

    pub(crate) fn resolve_tool_call_protocol(
        &self,
        policy: &ToolCallPolicy,
    ) -> anyhow::Result<Option<onnx_genai_metadata::ToolProtocol>> {
        if !policy.observes_output() {
            return Ok(None);
        }
        if let ToolCallPolicy::Specific { function } = policy.requirement() {
            anyhow::ensure!(
                !function.is_empty(),
                "specific tool-call policy requires a non-empty function name"
            );
        }
        let declaration = self
            .metadata
            .package
            .as_ref()
            .and_then(|package| package.tool_protocol.as_ref())
            .context(
                "tool-call generation was requested, but package.tool_protocol is absent; declare \
                 one exact supported identity/version pair or disable tool-call observation",
            )?;
        let protocol = onnx_genai_metadata::ToolProtocol::from_declaration(declaration)
            .map_err(anyhow::Error::new)?;
        Ok(Some(protocol))
    }

    pub(crate) fn tool_call_observer(
        &self,
        policy: &ToolCallPolicy,
        options: &GenerateOptions,
        execution: Option<&Arc<crate::text_execution::PreparedTextExecution>>,
    ) -> anyhow::Result<Option<crate::pipeline::ToolCallStagedOutputObserver>> {
        let Some(protocol) = self.resolve_tool_call_protocol(policy)? else {
            return Ok(None);
        };
        let observer = crate::pipeline::ToolCallStagedOutputObserver::new(
            protocol,
            policy.clone(),
            options.effective_preserved_tokens(),
        )
        .bind_parameter_catalog(execution)?;
        Ok(Some(match options.response_projection.as_ref() {
            Some(projection) => {
                observer.with_projection(projection.clone(), self.tokenizer.as_deref()).map_err(|source| crate::logits::ConstraintPrefixError {
                    source: anyhow::Error::new(source).context("validate declared assistant tool prefix before generation; repair continue_final_message content or the model chat_template"),
                })?
            }
            None => observer,
        }))
    }

    pub(crate) fn reserve_literal_decoder_workspace(
        &self,
        tokenizer: &Tokenizer,
        options: &GenerateOptions,
    ) -> anyhow::Result<Option<crate::ProcessorExternalAdmission>> {
        crate::byte_stream::reserve_workspace(
            tokenizer,
            options,
            &self.processor_allocation_scope()?,
        )
    }
    fn build_governed_processor_chain(
        &self,
        options: &mut GenerateOptions,
        custom_sampler: bool,
        demand: crate::text_execution::TextExecutionDemand,
        policy: &ToolCallPolicy,
    ) -> anyhow::Result<crate::ProcessorChain> {
        let tokenizer = self.require_tokenizer()?;
        if let Some(protocol) = self.resolve_tool_call_protocol(policy)? {
            preserve_tool_protocol_markers(tokenizer, protocol, &mut options.preserved_tokens)?;
        }
        let issued_scope = self.processor_allocation_scope()?;
        let demand = if policy.observes_output()
            || matches!(
                options.constraint,
                Some(crate::GenerateConstraint::LarkCatalog { .. })
            ) {
            crate::text_execution::TextExecutionDemand::Required
        } else {
            demand
        };
        let text_execution = options
            .prepare_text_execution(Some(tokenizer), &issued_scope, demand)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        if let Some(execution) = &text_execution {
            execution
                .prepare_tool_catalog(options, policy)
                .map_err(crate::ProcessorConfigurationError::classify)?;
        }
        let scope = match &options.response_projection {
            Some(projection) => projection.prepared().context("actual Engine request response matcher was not issued before decoder preparation")?.scope().clone(),
            None => issued_scope,
        };
        let preparation = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            tokenizer,
            options,
            &scope,
            text_execution.clone(),
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
        let mut chain = build_processor_chain(
            options,
            Some(tokenizer),
            custom_sampler,
            preparation.clone(),
            scope,
            Some(
                crate::pipeline::token_policy::SelectionVocabulary::for_workflow(
                    self.workflow_runtime().workflow_spec(),
                    tokenizer,
                    self.metadata
                        .model
                        .as_ref()
                        .and_then(|model| model.vocab_size)
                        .map(usize::try_from)
                        .transpose()
                        .context("declared model output vocabulary is not addressable")?,
                )?,
            ),
            text_execution.clone(),
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
        chain.bind_publication_preparation(preparation)?;
        chain.bind_text_execution(text_execution)?;
        Ok(chain)
    }

    pub(crate) fn admit_stateful_ngram_request(
        &self,
        options: &GenerateOptions,
    ) -> anyhow::Result<()> {
        admit_stateful_ngram_backend(
            options
                .speculative_mode
                .as_ref()
                .unwrap_or(&self.speculative_mode),
            self.decode_backend == EngineDecodeBackend::Native && self.holds_decode_core(),
        )
    }

    #[cfg(feature = "native-backend")]
    fn prepare_native_ngram_execution(
        &self,
        kind: NativeSpeculationKind,
        width: usize,
        identity: crate::native_decode::NativeLogicalStateIdentity,
        prompt: &[TokenId],
        scope: crate::ProcessorAllocationScope,
    ) -> anyhow::Result<crate::native_speculative::NativeSpeculativeExecution> {
        let native = self.native_session.as_ref().context(
            "n-gram setup lost its admitted Native decoder; retain the physical participant until response completion")?;
        let state = self.native_sessions.get(&identity.session_id).context(
            "n-gram setup lost its admitted logical session; retain its history owner until response completion")?;
        let prior = state
            .ngram_checkpoint
            .as_ref()
            .and_then(|checkpoint| checkpoint.matching_checkpoint(identity, native));
        let history = self.admit_native_token_history(scope.clone(), prompt, &[])?;
        match kind {
            NativeSpeculationKind::NgramMap(config) => {
                let max_keys = self
                    .max_context_for_request(&GenerateOptions::default())
                    .unwrap_or(usize::MAX)
                    .max(1);
                crate::native_speculative::NativeSpeculativeExecution::ngram_map(
                    config, width, scope, max_keys, history, prior,
                )
            }
            NativeSpeculationKind::NgramMod(config) => {
                crate::native_speculative::NativeSpeculativeExecution::ngram_mod(
                    config, width, scope, history, prior,
                )
            }
            _ => anyhow::bail!(
                "Native stateful n-gram setup received a different proposer family; resolve the matching speculation plan before preparing its table"
            ),
        }
    }

    pub fn effective_max_context(&self, options: &GenerateOptions) -> Option<usize> {
        self.max_context_for_request(options)
    }

    /// One explicit global generation ceiling, checked against actual resolved
    /// prompt positions before any prefill/forward or mutable turn admission.
    pub(super) fn apply_generation_context_limit(
        &self,
        prompt_positions: usize,
        options: &mut GenerateOptions,
    ) -> anyhow::Result<()> {
        if self.context_limit.is_none() {
            return Ok(());
        }
        let maximum = self
            .max_context_for_request(options)
            .context("configured Engine context ceiling has no effective bound")?;
        if prompt_positions >= maximum {
            return Err(crate::ContextLimitError::ExceededPrompt {
                maximum,
                prompt_tokens: prompt_positions,
            }
            .into());
        }
        // No output beyond this actual context can be reached. Bound the
        // owned request once before scheduler, processors and workflow planning;
        // do not reserve the caller's unreachable token allowance.
        options.max_context = Some(maximum);
        options.max_new_tokens = options.max_new_tokens.min(maximum - prompt_positions);
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    fn generate_native_cold_with_callback(
        &mut self,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        control: Option<&crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        let bindings = self.prepare_native_adapter_bindings(&mut request.options)?;
        self.with_native_parameter_bindings(bindings, |engine| {
            engine.generate_native_cold_with_callback_with_bound_adapters(
                request,
                tool_call_policy,
                control,
                admission_callback,
                callback,
                None,
            )
        })
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn generate_native_pipeline_with_callbacks(
        &mut self,
        mut request: PipelineGenerateRequest,
        admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        let bindings = self.prepare_native_adapter_bindings(&mut request.request.options)?;
        // The outer Native participant owns the one cancellation/commit race.
        // Inner workflow nodes observe it through GenerationNodeHost only.
        let control = request.generation_control.take();
        let policy = request.tool_call_policy.clone();
        let generation = GenerateRequest {
            prompt: request.request.prompt.clone(),
            options: request.request.options.clone(),
        };
        self.with_native_parameter_bindings(bindings, |engine| {
            engine.generate_native_cold_with_callback_with_bound_adapters(
                generation,
                policy,
                control.as_ref(),
                admission_callback,
                callback,
                Some(request),
            )
        })
    }

    #[cfg(feature = "native-backend")]
    fn generate_native_cold_with_callback_with_bound_adapters(
        &mut self,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        control: Option<&crate::pipeline::GenerationControl>,
        mut admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        mut pipeline_request: Option<PipelineGenerateRequest>,
    ) -> anyhow::Result<GenerateResult> {
        self.workflow.discard_committed_output_publications();
        self.resolve_native_speculation_options(&mut request.options);
        reject_native_request_speculation(&request.options)?;
        request.options.validate()?;
        let mut options = request.options;
        if matches!(options.speculative_mode, Some(SpeculativeMode::Mtp(_)))
            && !options.selects_greedily()
        {
            self.metadata
                .speculative
                .as_ref()
                .context("native MTP mode was selected without a canonical speculative contract")?
                .admit_sampling()
                .map_err(anyhow::Error::msg)?;
        }
        self.apply_eos_defaults(&mut options)?;
        let prompt_tokens = self.tokenize_prompt(&request.prompt)?;
        if prompt_tokens.is_empty() && pipeline_request.is_none() {
            anyhow::bail!("prompt must contain at least one token");
        }
        let prompt_positions = match pipeline_request.as_ref().and_then(|request| {
            self._prepared_model
                .as_ref()
                .and_then(|model| model.image_input_contract())
                .filter(|contract| request.inputs.contains_key(contract.encoded_input))
        }) {
            Some(contract) => prompt_tokens
                .len()
                .checked_add(contract.feature_positions)
                .context("expanded Native prompt positions overflow")?,
            None => prompt_tokens.len(),
        };
        options.max_context = self.max_context_for_request(&options);
        self.apply_generation_context_limit(prompt_positions, &mut options)?;
        let chain = self
            .build_governed_processor_chain(
                &mut options,
                false,
                crate::text_execution::TextExecutionDemand::IfProjected,
                &tool_call_policy,
            )?
            .with_channel_delivery(crate::text_publication::ChannelDelivery::CommitOnly);
        let mut tool_observer =
            self.tool_call_observer(&tool_call_policy, &options, chain.text_execution())?;
        // Speculation is an optimization. Until its accepted-token callback can
        // carry a normal host stop, tool-aware requests use the ordinary
        // declared loop rather than losing transactional observation.
        let speculation_plan = tool_observer
            .is_none()
            .then(|| native_speculation_plan(&options, &chain))
            .flatten()
            .filter(|_| {
                options.selects_greedily()
                    || self.native_session.as_mut().is_some_and(|native| {
                        native.has_verify_trajectories()
                            && native.batch_verification_is_admitted().unwrap_or(false)
                    })
            });
        anyhow::ensure!(
            pipeline_request.is_none() || speculation_plan.is_none(),
            "workflow producer inputs require ordinary per-step Native decode; disable speculative token blocks for this request"
        );
        // Cold describes input reuse, not retirement of newly evaluated state.
        let retained = self.default_native_session()?;
        let next_version = self.next_native_commit_version(retained)?;
        let scheduler_session_id = retained;
        // Admit isolated proposer storage before reset/workspace preparation.
        // A quota rejection must leave the prior successful physical cache intact.
        let identity = self.ensure_native_session_dispatchable(retained)?;
        let prepared_speculation = match speculation_plan
            .as_ref()
            .map(|plan| (plan.kind, plan.width))
        {
            Some((
                kind @ (NativeSpeculationKind::NgramMap(_) | NativeSpeculationKind::NgramMod(_)),
                width,
            )) => Some(self.prepare_native_ngram_execution(
                kind,
                width,
                identity,
                &prompt_tokens,
                chain.allocation_scope().clone(),
            )?),
            Some((NativeSpeculationKind::Qwen4Mtp, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .mtp()
                    .context("Qwen4 MTP request has no loaded MTP sidecar in proposer pool; attach one with --mtp-model or POST /v1/speculative")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::qwen4_mtp(runner, width))
            }
            Some((NativeSpeculationKind::DFlash2, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .dflash2()
                    .context("DFlash2 request has no loaded DFlash2 sidecar in proposer pool; attach one with --dflash-model or POST /v1/speculative")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dflash2(runner, width))
            }
            Some((NativeSpeculationKind::Dmtp, width)) => {
                let pool = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                let mtp = pool.mtp().context("DMTP request missing loaded MTP sidecar in proposer pool")?;
                let df = pool.dflash2().context("DMTP request missing loaded DFlash2 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dmtp(mtp, df, width))
            }
            Some((NativeSpeculationKind::GgufEagle3, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .eagle3()
                    .context("EAGLE-3 request has no loaded EAGLE-3 sidecar in proposer pool; attach one with --eagle3-model or POST /v1/speculative")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::gguf_eagle3(runner, width))
            }
            Some((NativeSpeculationKind::Eagle,width))=>Some(crate::native_speculative::NativeSpeculativeExecution::eagle(self.native_proposer.as_ref().and_then(NativeProposerModel::as_eagle).context("Native EAGLE request has no independently loaded actual head; configure its EAGLE graph and hidden ports before requesting speculation")?.clone(),width)),
            Some((NativeSpeculationKind::Draft, width)) => Some(crate::native_speculative::NativeSpeculativeExecution::draft(
                self.native_proposer.as_ref().and_then(NativeProposerModel::as_draft).context("Native Draft request has no independently loaded draft_model; configure its decoder package before requesting Draft speculation")?.clone(), width,
            )),
            _ => None,
        };
        let scheduled = self.admit_generate_request_with_scheduler(
            scheduler_session_id,
            prompt_positions,
            options.max_new_tokens,
            Priority::Normal,
        )?;
        let budget_cap = scheduled.budget_cap.map(generation_budget_cap);
        options.max_new_tokens = scheduled.max_tokens;
        let mut staged_output =
            CommitOnlyTokenStager::new(native_output_stage_limit(options.max_new_tokens));
        let admitted_turn = if pipeline_request.is_some() {
            // Media rows are physical positions, not tokenizer IDs. Preserve the
            // actual old physical boundary rather than attempting token-prefix undo.
            NativeDecoderTurnParticipant::admit_reset(
                self,
                NativeSessionTarget::CachedRequest(scheduler_session_id),
                &prompt_tokens,
            )
        } else {
            NativeDecoderTurnParticipant::admit(
                self,
                NativeSessionTarget::CachedRequest(scheduler_session_id),
                &prompt_tokens,
            )
        };
        let turn = match admitted_turn {
            Ok(turn) => turn,
            Err(error) => {
                self.scheduler.complete(scheduler_session_id);
                return Err(error);
            }
        };

        let begin_generation = (|| {
            self.prepare_native_semantic_owner(
                NativeSessionTarget::CachedRequest(scheduler_session_id),
                identity,
            )?;
            self.native_active_session = None;
            let native = self
                .native_session
                .as_mut()
                .context("native decoder session is unavailable")?;
            // Workspace input validation reads the active conditioning frame.
            // Establish it only after admission captured the prior turn state.
            native
                .prepare_request_conditioning()
                .and_then(|()| native.reset())
                .and_then(|()| native.bind_logical_state(turn.identity))
        })();
        if let Err(error) = begin_generation {
            self.scheduler.complete(scheduler_session_id);
            return match turn.abort(self, crate::pipeline::TurnAbortReason::ExecutionFailure) {
                Ok(_) => Err(error),
                Err(rollback) => Err(error.context(format!(
                    "atomic native cold turn could not start a clean physical generation and its \
                     baseline restoration also failed: {rollback:#}"
                ))),
            };
        }
        self.last_speculative_stats = SpeculativeStats::default();
        let workspace_query_rows = native_workspace_query_rows(
            prompt_tokens.len(),
            speculation_plan.as_ref(),
            options.max_new_tokens,
            options.max_context,
        );
        let prepare_workspace = if pipeline_request.is_some() {
            // No fake token or embedding is executed for planning. The actual
            // invocation runs canonical shape/provider preparation with its producer.
            Ok(())
        } else {
            self.native_session
                .as_mut()
                .context("native decoder session is unavailable")?
                .prepare_generation_workspace_for_query_rows(&prompt_tokens, workspace_query_rows)
                .map(crate::native_decode::accept_eager_workspace_preparation)
        };
        if let Err(error) = prepare_workspace {
            self.scheduler.complete(scheduler_session_id);
            return match turn.abort(self, crate::pipeline::TurnAbortReason::ExecutionFailure) {
                Ok(_) => Err(error),
                Err(rollback) => Err(error.context(format!(
                    "atomic native cold turn failed during workspace preparation and its \
                     baseline restoration also failed: {rollback:#}"
                ))),
            };
        }
        if let Some(callback) = admission_callback.as_mut() {
            callback();
        }

        let result = {
            let mut stage_token = |token| {
                if let Some(control) = control {
                    control.check(crate::pipeline::GenerationBoundary::BeforeWorkflowNode)?;
                }
                staged_output.stage(token)
            };
            // Speculation ON (implemented greedy prompt-lookup) → the native
            // speculative driver. Every other request stays on the untouched plain
            // M=1 fast path below, preserving the 762 tok/s non-regression guarantee.
            // Borrowed before the mutable native-session borrows below.
            let tokenizer = self
                .tokenizer
                .as_ref()
                .context("this package declares no tokenizer, so it cannot decode text")?;
            let runtime = &*self.workflow;
            // The authored block body this request iterates, read from the
            // package's own declared loop. Resolved before the mutable native
            // session borrow below, which the driver holds for the whole drive.
            let block_runtime = match speculation_plan.as_ref() {
                Some(_) => Some(self.workflow.iteration_runtime(
                    onnx_genai_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
                )?),
                None => None,
            };
            if let Some(plan) = speculation_plan {
                let block_runtime =
                    block_runtime.expect("a speculation plan resolves a block body");
                let mut stats = SpeculativeStats::default();
                let result = (|| {
                    let native_session = self
                        .native_session
                        .as_mut()
                        .context("native decoder session is unavailable")?;
                    let driver = match plan.kind {
                        NativeSpeculationKind::PromptLookup { ngram, max_tokens } => {
                            crate::native_speculative::NativeSpeculativeDriver::new_prompt_lookup(
                                native_session,
                                ngram,
                                max_tokens,
                                plan.width,
                            )?
                        }
                        NativeSpeculationKind::NgramSimple(config) => {
                            crate::native_speculative::NativeSpeculativeDriver::new_ngram_simple(
                                native_session,
                                config,
                                plan.width,
                            )
                        }
                        NativeSpeculationKind::NgramMap(_) | NativeSpeculationKind::NgramMod(_) => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                prepared_speculation
                                    .context("Native n-gram plan lost its prepared proposer")?,
                            )
                        }
                        NativeSpeculationKind::Qwen4Mtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                prepared_speculation.context(
                                    "Native Qwen4 MTP cold request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::DFlash2 => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                prepared_speculation.context(
                                    "Native DFlash2 cold request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::Dmtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                prepared_speculation.context(
                                    "Native DMTP cold request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::GgufEagle3 => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                prepared_speculation.context(
                                    "Native GGUF EAGLE-3 cold request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::Eagle => crate::native_speculative::NativeSpeculativeDriver::from_execution(native_session,prepared_speculation.context("Native EAGLE cold request lost its pre-admitted actual proposer")?),
                        NativeSpeculationKind::Draft => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                prepared_speculation.context(
                                    "Native Draft request lost its pre-admitted actual proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::Mtp => {
                            let mtp = self
                                .native_proposer
                                .as_ref()
                                .and_then(NativeProposerModel::as_mtp)
                                .context(
                                    "native MTP speculation requested without a loaded MTP head",
                                )?;
                            // The head uses the selected Native graph executor;
                            // shared proposal/verification state stays backend-neutral.
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                mtp.native_execution(plan.width)?,
                            )
                        }
                    };
                    driver.generate(
                        &prompt_tokens,
                        &options,
                        &chain,
                        tokenizer,
                        block_runtime.clone(),
                        &self.workflow,
                        &turn.output_authority,
                        &mut stats,
                        control,
                        Some(&mut stage_token),
                    )
                })();
                self.last_speculative_stats = stats;
                if let Ok(mut pool) = self.proposer_pool.lock() {
                    let strategy = match plan.kind {
                        NativeSpeculationKind::Qwen4Mtp => "mtp",
                        NativeSpeculationKind::DFlash2 => "dflash2",
                        NativeSpeculationKind::Dmtp => "dmtp",
                        NativeSpeculationKind::GgufEagle3 => "eagle3",
                        NativeSpeculationKind::NgramSimple(_) => "ngram-simple",
                        NativeSpeculationKind::PromptLookup { .. } => "prompt-lookup",
                        NativeSpeculationKind::NgramMap(cfg) => cfg.kind().as_str(),
                        NativeSpeculationKind::NgramMod(_) => "ngram-mod",
                        NativeSpeculationKind::Draft => "draft-simple",
                        NativeSpeculationKind::Eagle => "eagle3",
                        NativeSpeculationKind::Mtp => "draft-mtp",
                    };
                    pool.record_request(
                        strategy,
                        stats.verification_steps,
                        stats.proposed_tokens,
                        stats.accepted_tokens,
                    );
                }
                result.map(|prepared| NativeBufferedExecution::Speculative(Box::new(prepared)))
            } else {
                let native_session = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;
                native_session
                    .generate_with_callback_and_staged_observer(
                        &prompt_tokens,
                        &options,
                        &chain,
                        tokenizer,
                        runtime,
                        control,
                        tool_observer.as_mut(),
                        Some(&mut stage_token),
                        pipeline_request.take().map(|mut request| {
                            request.request.prompt =
                                GeneratePrompt::TokenIds(prompt_tokens.clone());
                            request.request.options = options.clone();
                            request
                        }),
                    )
                    .map(|result| NativeBufferedExecution::Direct(Box::new(result)))
            }
        };
        // Backend compatibility advice belongs at model-load boundaries.
        // Runtime quota/publication errors retain their actionable cause.
        let result = result.and_then(|mut result| {
            result.budget_cap = budget_cap;
            staged_output.prepare_channels(&result)?;
            if let Some(control) = control {
                control.require_commit()?;
            }
            let history = self.admit_native_token_history(
                chain.allocation_scope().clone(),
                &prompt_tokens,
                &result.token_ids,
            )?;
            result.prepare_history(history)
        });
        super::turn_lifecycle::resolve_turn(
            "native cold",
            self,
            turn,
            control,
            result,
            |engine, turn, prepared| {
                let committed = turn.commit()?;
                engine
                    .native_sessions
                    .get_mut(&retained)
                    .expect("exclusive Native commit retains its logical owner")
                    .commit_version = next_version;
                let (mut result, history, map) = prepared.complete(committed)?;
                let stamp = engine.touch_native_session();
                let state = engine
                    .native_sessions
                    .get_mut(&retained)
                    .expect("admitted default cache remains until commit");
                state.tokens = history;
                state.retained_execution = None;
                if let Some(map) = map {
                    state.ngram_checkpoint = Some(map);
                }
                state.last_access = stamp;
                engine.native_active_session = Some(retained);
                engine.evict_native_sessions(retained);
                result.retained_cache_tokens = engine
                    .native_session
                    .as_ref()
                    .context("committed Native cache is absent")?
                    .current_len();
                Ok((result, ()))
            },
            |_, _| Ok(()),
            |engine, turn, reason| turn.abort(engine, reason).map(|_| ()),
            |engine| {
                engine.scheduler.complete(scheduler_session_id);
            },
            |(), _| staged_output.flush(callback),
        )
    }

    #[cfg(not(feature = "native-backend"))]
    fn generate_native_cold_with_callback(
        &mut self,
        _request: GenerateRequest,
        _tool_call_policy: ToolCallPolicy,
        _control: Option<&crate::pipeline::GenerationControl>,
        _admission_callback: Option<&mut dyn FnMut()>,
        _callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        anyhow::bail!(
            "native decoder backend requires building onnx-genai-engine with the 'native-backend' feature"
        )
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn next_native_session_id(&mut self) -> SessionId {
        self.native_session_ids.mint()
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn next_native_commit_version(
        &self,
        id: SessionId,
    ) -> anyhow::Result<super::model::NativeSessionCommitVersion> {
        self.native_sessions.get(&id).with_context(||format!("cannot admit Native semantic commit for missing session {id}; create the session first"))?.commit_version.next().with_context(||format!("admit Native semantic commit version for session {id} before physical publication"))
    }

    /// Stamp a session as most-recently-used and return the new stamp.
    #[cfg(feature = "native-backend")]
    pub(super) fn touch_native_session(&mut self) -> u64 {
        self.native_access_counter = self.native_access_counter.saturating_add(1);
        self.native_access_counter
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn native_turn_identity(
        &self,
        id: SessionId,
    ) -> anyhow::Result<crate::native_decode::NativeLogicalStateIdentity> {
        match self.native_sessions.get(&id) {
            Some(state) => healthy_native_identity(id, state),
            // Cold generation requests use a freshly minted, non-retained id.
            None => Ok(crate::native_decode::NativeLogicalStateIdentity {
                session_id: id,
                generation: 1,
            }),
        }
    }

    #[cfg(feature = "native-backend")]
    fn ensure_native_session_dispatchable(
        &self,
        id: SessionId,
    ) -> anyhow::Result<crate::native_decode::NativeLogicalStateIdentity> {
        let state = self
            .native_sessions
            .get(&id)
            .with_context(|| format!("session {id} not found"))?;
        healthy_native_identity(id, state)
    }

    #[cfg(feature = "native-backend")]
    fn create_native_session_state(&mut self) -> anyhow::Result<SessionId> {
        if self.decode_backend != EngineDecodeBackend::Native {
            anyhow::bail!("native session state requires the native decode backend");
        }
        let id = self.next_native_session_id();
        let last_access = self.touch_native_session();
        self.native_sessions.insert(
            id,
            NativeSessionState {
                commit_version: super::model::NativeSessionCommitVersion::initial(),
                retained_execution: None,
                #[cfg(feature = "native-cuda")]
                parked_cuda_owner: None,
                tokens: TokenIds::default(),
                ngram_checkpoint: None,
                last_access,
                generation: 1,
                poison: None,
            },
        );
        Ok(id)
    }

    /// Drop least-recently-used sessions until the retention limit is met.
    ///
    /// `keep` is the session the caller is currently working with and is
    /// structurally excluded: there is a `filter` and deliberately **no**
    /// fallback scan. An earlier version had one, and under a byte budget it
    /// let a session pick itself as the victim and be deleted while the caller
    /// was writing to it -- generation returned `Ok`, and the failure surfaced
    /// later as a bare "session not found".
    ///
    /// With only a count limit that path is unreachable, because every caller
    /// touches `keep` immediately before evicting, making it the *most*
    /// recently used. So this is defensive and no test claims to cover it. It
    /// is written this way because adding any limit that `keep` alone can
    /// exceed would make a fallback reachable again instantly.
    ///
    /// The count limit bounds logical histories. Graphs with semantic kernels
    /// additionally retain admitted dormant execution boundaries; removing a
    /// victim releases both its Host tensor owners and snapshot lease. Their
    /// payload budget is enforced by the central resource governor, independent
    /// of this logical-session count limit.
    #[cfg(feature = "native-backend")]
    pub(super) fn evict_native_sessions(&mut self, keep: SessionId) {
        while self.native_max_sessions != 0 && self.native_sessions.len() > self.native_max_sessions
        {
            let Some(victim) = self
                .native_sessions
                .iter()
                .filter(|(id, _)| {
                    **id != keep
                        && !(self.native_active_session == Some(**id)
                            && self
                                .native_session
                                .as_ref()
                                .is_some_and(|native| native.has_resident_plan()))
                })
                .min_by_key(|(_, state)| state.last_access)
                .map(|(&id, _)| id)
            else {
                break;
            };
            self.native_sessions.remove(&victim);
            if self.native_active_session == Some(victim) {
                self.native_active_session = None;
            }
            if self.native_default_session == Some(victim) {
                self.native_default_session = None;
            }
        }
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn default_native_session(&mut self) -> anyhow::Result<SessionId> {
        if let Some(id) = self.native_default_session
            && self.native_sessions.contains_key(&id)
        {
            return Ok(id);
        }
        // The private owner is provisional until publication. Evicting here
        // could remove the physical owner before the turn can retain it.
        let id = self.create_native_session_state()?;
        self.native_default_session = Some(id);
        Ok(id)
    }

    fn require_ort_backend(&self, feature: &str) -> anyhow::Result<()> {
        if self.decode_backend == EngineDecodeBackend::Native {
            anyhow::bail!(
                "the native single-session backend does not support {feature}; use independent serialized requests"
            );
        }
        Ok(())
    }

    /// Evaluate the complete prompt without sampling or publishing an output token.
    pub fn prefill(&mut self, request: PrefillRequest) -> anyhow::Result<PrefillResult> {
        self.prefill_with_callbacks(request, None, None)
    }

    /// Prompt-only evaluation with ordinary admission and atomic cancellation.
    pub fn prefill_with_callbacks(
        &mut self,
        request: PrefillRequest,
        control: Option<crate::pipeline::GenerationControl>,
        mut admitted: Option<&mut dyn FnMut()>,
    ) -> anyhow::Result<PrefillResult> {
        #[cfg(feature = "native-backend")]
        self.require_nonresident_decoder("standalone prefill")?;
        let _phase =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::Prompt);
        self.require_workflow_execution_admitted()?;
        let unavailable = |reason: String| PackageExecutionError::PrefillUnavailable { reason };
        if !self.holds_decode_core() {
            return Err(
                unavailable("the package has no runtime-owned decode executor".into()).into(),
            );
        }
        let workflow = self.workflow.workflow_spec();
        crate::pipeline::generation::validate_generation_workflow(workflow).map_err(|error| {
            unavailable(format!(
                "the generation contract cannot be isolated: {error:#}"
            ))
        })?;
        // Only a decoder/policy/emit loop with no authored setup can have its
        // decoder evaluated alone. Component identities and model names carry
        // no authority; the declared contracts and effects decide this.
        let [onnx_genai_metadata::WorkflowStep::Loop { setup, steps, .. }] =
            workflow.steps.as_slice()
        else {
            return Err(unavailable(
                "the workflow includes steps outside its generation loop".into(),
            )
            .into());
        };
        let [
            onnx_genai_metadata::WorkflowStep::Invoke {
                component: decoder, ..
            },
            onnx_genai_metadata::WorkflowStep::Invoke {
                component: policy, ..
            },
            onnx_genai_metadata::WorkflowStep::Emit { .. },
        ] = steps.as_slice()
        else {
            return Err(unavailable(
                "the loop includes authored work beyond decoder, token policy and emission".into(),
            )
            .into());
        };
        let implements = |name: &str, expected: &str| {
            workflow.components.get(name).is_some_and(|component| {
                component.effects.is_empty()
                    && component
                        .contract
                        .as_ref()
                        .is_some_and(|contract| contract.id == expected)
            })
        };
        if !setup.is_empty()
            || !implements(
                decoder,
                onnx_genai_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT,
            )
            || !implements(
                policy,
                onnx_genai_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT,
            )
        {
            return Err(unavailable(
                "the loop has setup, external effects, or non-runtime decoder/policy contracts"
                    .into(),
            )
            .into());
        }
        let tokens = self.tokenize_prompt(&request.prompt)?;
        anyhow::ensure!(
            !tokens.is_empty(),
            "prefill prompt must contain at least one token"
        );
        let tokenizer = self.require_tokenizer()?;
        for (index, &id) in tokens.iter().enumerate() {
            anyhow::ensure!(
                tokenizer.inner().id_to_token(id).is_some(),
                "prefill prompt[{index}] token id {id} is absent from the package vocabulary; tokenize with this package"
            );
        }
        anyhow::ensure!(
            request.max_context != Some(0),
            "prefill max_context must be greater than zero"
        );
        let max_context = self.max_context_for_request(&GenerateOptions::default());
        let max_context = match (max_context, request.max_context) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        anyhow::ensure!(
            max_context.is_none_or(|limit| tokens.len() <= limit),
            "prefill prompt contains {} tokens, exceeding max_context {:?}; shorten the prompt",
            tokens.len(),
            max_context
        );
        if let Some(control) = &control {
            control.check(crate::pipeline::GenerationBoundary::BeforeWorkflowNode)?;
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            return self.prefill_native(&tokens, request.cold_start, control.as_ref(), admitted);
        }
        let session = self.create_session()?;
        let result = (|| -> anyhow::Result<PrefillResult> {
            self.admit_generate_request_with_scheduler(session, tokens.len(), 0, Priority::Normal)?;
            let result = (|| -> anyhow::Result<PrefillResult> {
                let mut state = self
                    .sessions
                    .remove(&session)
                    .context("prefill session disappeared before admission")?;
                let outcome = (|| -> anyhow::Result<PrefillResult> {
                    let turn = DecoderTurnParticipant::admit(
                        self.workflow.next_turn_transaction_id(),
                        &mut state,
                        self.last_speculative_stats,
                        self.connector.stats().clone(),
                    )?;
                    let result = (|| -> anyhow::Result<PrefillResult> {
                        if let Some(callback) = admitted.as_mut() {
                            callback();
                        }
                        let prefix_cache_hit_len = if request.cold_start {
                            if self.connector.is_active() {
                                self.connector.reset_stats();
                            }
                            state.tokens.extend_from_slice(&tokens);
                            0
                        } else {
                            self.prepare_session_prefix(session, &mut state, &tokens)?
                        };
                        if let Some(control) = &control {
                            control.report_prompt_progress(crate::pipeline::PromptProgress {
                                total: tokens.len(),
                                cache: prefix_cache_hit_len,
                                processed: prefix_cache_hit_len,
                                elapsed: std::time::Duration::ZERO,
                            })?;
                        }
                        crate::execution_metrics::cached(crate::execution_metrics::ExecutedTokens(
                            prefix_cache_hit_len,
                        ));
                        let started = std::time::Instant::now();
                        // This also runs a no-KV decoder: ensure_session_kv_current
                        // alone would skip its entire forward pass.
                        let _ = next_session_token_logits(
                            self.session.as_deref().context(MISSING_ORT_SESSION)?,
                            self.kv_model.as_ref(),
                            &mut self.kv_cache,
                            session,
                            &mut state,
                        )?;
                        self.ensure_session_kv_current(session, &mut state)?;
                        let elapsed = started.elapsed();
                        if let Some(control) = &control {
                            control
                                .check(crate::pipeline::GenerationBoundary::AfterDecoderForward)?;
                            control.report_prompt_progress(crate::pipeline::PromptProgress {
                                total: tokens.len(),
                                cache: prefix_cache_hit_len,
                                processed: tokens.len(),
                                elapsed,
                            })?;
                            control.require_commit()?;
                        }
                        Ok(PrefillResult {
                            timings: crate::GenerationTimings {
                                speculative: None,
                                prompt_tokens: tokens.len() - prefix_cache_hit_len,
                                cached_prompt_tokens: prefix_cache_hit_len,
                                generated_tokens: 0,
                                prompt_elapsed: elapsed,
                                generation_elapsed: std::time::Duration::ZERO,
                            },
                            prompt_tokens: tokens.len(),
                            prefix_cache_hit_len,
                            retained_cache_tokens: 0,
                        })
                    })();
                    let mut ctx = (&mut *self, Some(state));
                    super::turn_lifecycle::resolve_turn_without_publication(
                        "prompt-only decoder",
                        &mut ctx,
                        turn,
                        control.as_ref(),
                        result,
                        |(engine, _), turn, result| {
                            turn.commit(engine)?;
                            Ok(result)
                        },
                        |(engine, state), result| {
                            let state = state.as_ref().expect("admitted prefill session state");
                            if let Err(error) =
                                engine.insert_cached_prefixes(session, state, tokens.len())
                            {
                                tracing::debug!(
                                    %error,
                                    "prefill committed but optional prefix publication failed"
                                );
                            }
                            result.retained_cache_tokens =
                                retained_prefix_cache_tokens(&mut engine.prefix_cache, &tokens);
                            Ok(())
                        },
                        |(engine, state), turn, reason| {
                            let state = state.as_mut().expect("admitted prefill session state");
                            turn.abort(engine, session, state, reason).map(|_| ())
                        },
                        |(engine, state)| {
                            if let Some(state) = state.take() {
                                engine.sessions.insert(session, state);
                            }
                        },
                    )
                })();
                outcome
            })();
            self.scheduler.complete(session);
            result
        })();
        let closed = self.close_session(session);
        match (result, closed) {
            (Ok(result), Ok(())) => Ok(result),
            (Err(error), _) | (Ok(_), Err(error)) => Err(error),
        }
    }

    #[cfg(feature = "native-backend")]
    fn prefill_native(
        &mut self,
        tokens: &[TokenId],
        cold_start: bool,
        control: Option<&crate::pipeline::GenerationControl>,
        mut admitted: Option<&mut dyn FnMut()>,
    ) -> anyhow::Result<PrefillResult> {
        let session = self.default_native_session()?;
        let identity = self.ensure_native_session_dispatchable(session)?;
        let next_version = self.next_native_commit_version(session)?;
        self.admit_generate_request_with_scheduler(session, tokens.len(), 0, Priority::Normal)?;
        let result = (|| -> anyhow::Result<PrefillResult> {
            let preparation = if cold_start || !self.prefix_reuse_permitted() {
                NativeTurnPreparation::ResetPhysicalState
            } else {
                NativeTurnPreparation::AppendPrefill
            };
            let turn = NativeDecoderTurnParticipant::admit_preparing(
                self,
                NativeSessionTarget::CachedRequest(session),
                tokens,
                preparation,
            )?;
            let result = (|| -> anyhow::Result<PrefillResult> {
                let active_matches = self.native_active_session == Some(session);
                self.prepare_native_semantic_owner(
                    NativeSessionTarget::CachedRequest(session),
                    identity,
                )?;
                self.establish_native_request_conditioning()?;
                if let Some(callback) = admitted.as_mut() {
                    callback();
                }
                let prefix_reusable = self.prefix_reuse_permitted();
                let prefix = self
                    .native_sessions
                    .get(&session)
                    .context("native prefill logical history disappeared before evaluation")?
                    .tokens
                    .as_slice();
                let matched = common_prefix_len(prefix, tokens);
                let native = self
                    .native_session
                    .as_mut()
                    .context("native prefill executor is unavailable")?;
                let mut reused = if active_matches && !cold_start && prefix_reusable {
                    native.ensure_logical_state(identity)?;
                    matched.min(native.current_len())
                } else {
                    0
                };
                // A complete carried prefix may be appended to. State without
                // sliceable history cannot reconstruct a shorter prefix, so it
                // must recompute instead of advertising a token-only cache hit.
                if reused < native.current_len() && native.has_recurrent_state() {
                    reused = 0;
                }
                if reused == 0 {
                    native.reset()?;
                    native.bind_logical_state(identity)?;
                    self.native_active_session = Some(session);
                } else if reused < native.current_len() {
                    native.rewind(reused)?;
                }
                crate::execution_metrics::cached(crate::execution_metrics::ExecutedTokens(reused));
                let pending = &tokens[reused..];
                if let Some(control) = control {
                    control.report_prompt_progress(crate::pipeline::PromptProgress {
                        total: tokens.len(),
                        cache: reused,
                        processed: reused,
                        elapsed: std::time::Duration::ZERO,
                    })?;
                }
                let elapsed = if !pending.is_empty() {
                    let workspace =
                        native.prepare_generation_workspace_preserving_state(pending)?;
                    crate::native_decode::accept_eager_workspace_preparation(workspace);
                    let started = std::time::Instant::now();
                    let progress_scope =
                        control.map(|control| crate::decode_loop::PrefillProgressScope {
                            total: tokens.len(),
                            cache: reused,
                            base_processed: reused,
                            base_elapsed: std::time::Duration::ZERO,
                            started,
                            control: control.clone(),
                        });
                    native.with_prefill_progress(progress_scope, |native| {
                        native.prefill_prefix(pending)
                    })?;
                    started.elapsed()
                } else {
                    std::time::Duration::ZERO
                };
                if let Some(control) = control {
                    control.check(crate::pipeline::GenerationBoundary::AfterDecoderForward)?;
                    control.report_prompt_progress(crate::pipeline::PromptProgress {
                        total: tokens.len(),
                        cache: reused,
                        processed: tokens.len(),
                        elapsed,
                    })?;
                    control.require_commit()?;
                }
                Ok(PrefillResult {
                    timings: crate::GenerationTimings {
                        speculative: None,
                        prompt_tokens: tokens.len() - reused,
                        cached_prompt_tokens: reused,
                        generated_tokens: 0,
                        prompt_elapsed: elapsed,
                        generation_elapsed: std::time::Duration::ZERO,
                    },
                    prompt_tokens: tokens.len(),
                    prefix_cache_hit_len: reused,
                    retained_cache_tokens: native.current_len(),
                })
            })();
            let result = result.and_then(|result| {
                Ok((
                    result,
                    self.admit_native_token_history(
                        self.processor_allocation_scope()?,
                        tokens,
                        &[],
                    )?,
                ))
            });
            super::turn_lifecycle::resolve_turn_without_publication(
                "native prompt-only",
                self,
                turn,
                control,
                result,
                |engine, turn, (result, history)| {
                    turn.commit()?;
                    let last_access = engine.touch_native_session();
                    let state = engine
                        .native_sessions
                        .get_mut(&session)
                        .context("admitted native prefill session disappeared")?;
                    state.tokens = history;
                    state.retained_execution = None;
                    state.last_access = last_access;
                    state.commit_version = next_version;
                    Ok(result)
                },
                |engine, _| {
                    engine.evict_native_sessions(session);
                    Ok(())
                },
                |engine, turn, reason| turn.abort(engine, reason).map(|_| ()),
                |_| {},
            )
        })();
        self.scheduler.complete(session);
        result
    }

    /// Generate text for a request.
    ///
    pub fn generate(&mut self, request: GenerateRequest) -> anyhow::Result<GenerateResult> {
        self.generate_with_callback(request, None)
    }

    /// Run a single text generation request through the package workflow with
    /// caller-owned device KV. Supply a fresh decoder for the same package and
    /// allocator compatible with its plugin device. The request owns the decoder
    /// until completion, including when generation returns an error.
    #[cfg(feature = "native-backend")]
    pub fn generate_with_external_kv<B: crate::interop::ExternalDeviceAllocation>(
        &mut self,
        request: GenerateRequest,
        decoder: crate::NativeExternalKvDecoder<B>,
        allocate: impl FnMut(DataType, &[usize]) -> anyhow::Result<B>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.validate_external_kv_model(decoder.model_path())?;
        self.run_external_kv_request(request, decoder, allocate, None, None, callback)
    }

    /// Enable caller-owned device KV for ordinary text requests on this Engine.
    /// Requests share the admitted ONNX source and immutable weights, while each
    /// gets a fresh prefix and its own execution state.
    #[cfg(feature = "native-backend")]
    pub fn configure_external_kv<B: crate::interop::ExternalDeviceAllocation + 'static>(
        &mut self,
        decoder: crate::NativeExternalKvDecoder<B>,
        allocate: impl Fn(DataType, &[usize]) -> anyhow::Result<B> + Send + Sync + 'static,
    ) -> anyhow::Result<()> {
        self.validate_external_kv_model(decoder.model_path())?;
        anyhow::ensure!(
            decoder.prefix_len() == 0,
            "configure external KV with a fresh decoder"
        );
        let factory = decoder.request_factory();
        self.external_kv_request = Some(Arc::new(
            move |engine, request, control, admission, callback| {
                engine.run_external_kv_request(
                    request,
                    factory(),
                    &allocate,
                    control,
                    admission,
                    callback,
                )
            },
        ));
        Ok(())
    }

    /// Enable shared KV by discovering an allocator on the selected native plugin.
    /// The decoder ABI and varying axes describe the package's ONNX ports.
    #[cfg(feature = "native-backend")]
    pub fn configure_plugin_shared_kv(
        &mut self,
        device: crate::NativeDecodeDevice,
        abi: onnx_genai_metadata::DecoderAbi,
        axes: Vec<(String, usize, crate::NativeDecodeExtent)>,
        profile_cache: Option<std::num::NonZeroUsize>,
    ) -> anyhow::Result<()> {
        let model = self.external_kv_model_path()?;
        let decoder = crate::NativeExternalKvDecoder::with_host_resources(
            model,
            device,
            abi,
            axes,
            self.governor.cpu_memory_resources(Default::default()),
        )?;
        let allocator = decoder.shared_tensor_allocator()?;
        let decoder = match profile_cache {
            Some(capacity) => decoder.with_profile_cache(capacity),
            None => decoder,
        };
        self.configure_external_kv(decoder, move |dtype, shape| {
            Ok(allocator.allocate(dtype, shape)?)
        })
    }

    #[cfg(feature = "native-backend")]
    fn external_kv_model_path(&self) -> anyhow::Result<std::path::PathBuf> {
        self.require_nonresident_decoder("external KV")?;
        self.require_workflow_execution_admitted()?;
        anyhow::ensure!(
            self.decode_backend == EngineDecodeBackend::Native,
            "shared KV requires a Native Engine"
        );
        let Some(crate::native_model_source::NativeModelSource::File(path)) = self
            ._prepared_model
            .as_ref()
            .map(|model| model.native_source())
        else {
            anyhow::bail!(
                "external KV generation requires a package with a file-backed ONNX decoder"
            );
        };
        Ok(path)
    }

    #[cfg(feature = "native-backend")]
    fn validate_external_kv_model(&self, decoder_path: &std::path::Path) -> anyhow::Result<()> {
        let path = self.external_kv_model_path()?;
        let model_path = path
            .canonicalize()
            .with_context(|| format!("resolve the Engine decoder '{}'", path.display()))?;
        anyhow::ensure!(
            self.decode_backend == EngineDecodeBackend::Native && model_path == decoder_path,
            "external KV decoder '{}' must match the Engine's native ONNX decoder '{}'",
            decoder_path.display(),
            model_path.display()
        );
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    fn run_external_kv_request<B: crate::interop::ExternalDeviceAllocation>(
        &mut self,
        request: GenerateRequest,
        mut decoder: crate::NativeExternalKvDecoder<B>,
        allocate: impl FnMut(DataType, &[usize]) -> anyhow::Result<B>,
        control: Option<&crate::pipeline::GenerationControl>,
        admission: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        anyhow::ensure!(
            request.options.adapter_selection.is_none() && self.native_adapters.is_none(),
            "external KV generation does not bind adapter weights; use an unadapted package and request"
        );
        self.validate_adapter_request(&request.options)?;
        anyhow::ensure!(
            request.options.speculative_mode.is_none() && decoder.prefix_len() == 0,
            "external KV generation requires a fresh decoder and ordinary token steps; clear the prefix and disable speculative generation"
        );
        let mut options = request.options;
        options.validate()?;
        self.apply_eos_defaults(&mut options)?;
        let prompt = self.tokenize_prompt(&request.prompt)?;
        anyhow::ensure!(
            !prompt.is_empty(),
            "external KV generation requires a nonempty token prompt"
        );
        options.max_context = self.max_context_for_request(&options);
        self.apply_generation_context_limit(prompt.len(), &mut options)?;
        let chain = self.build_governed_processor_chain(
            &mut options,
            false,
            crate::text_execution::TextExecutionDemand::IfProjected,
            &ToolCallPolicy::Disabled,
        )?;
        let tokenizer = self
            .tokenizer
            .clone()
            .context("external KV generation requires the package tokenizer")?;
        let session = self.next_native_session_id();
        let scheduled = self.admit_generate_request_with_scheduler(
            session,
            prompt.len(),
            options.max_new_tokens,
            Priority::Normal,
        )?;
        options.max_new_tokens = scheduled.max_tokens;
        if let Some(admission) = admission {
            admission();
        }
        let mut state = crate::decode_loop::DecodeLoopState::new(
            0,
            options.seed,
            options.top_logprobs,
            chain.allocation_scope().clone(),
        );
        let mut backend = crate::native_decode::ExternalKvLoop {
            decoder: &mut decoder,
            prompt: &prompt,
            pending: prompt.clone(),
            allocate,
        };
        let result = crate::pipeline::generation::generate_with_decode_core_and_staged_observer(
            &self.workflow,
            &mut backend,
            &mut state,
            &prompt,
            crate::pipeline::generation::GenerationRequest {
                control,
                options: &options,
                chain: &chain,
                tokenizer: &tokenizer,
                max_context: options.max_context,
            },
            None,
            callback,
            None,
        );
        self.scheduler.complete(session);
        result.map(|mut result| {
            result.budget_cap = scheduled.budget_cap.map(generation_budget_cap);
            result
        })
    }

    /// Generate text using a caller-supplied [`Sampler`] for final token
    /// selection.
    ///
    /// The logit-processor chain (temperature, top-k, top-p, min-p, penalties,
    /// constraints, …) still runs; only the terminal greedy/categorical pick is
    /// replaced by `sampler`. This is the public extension seam that the C ABI
    /// ([`crate::capi`]) exposes to foreign samplers. Not supported on the
    /// native single-session backend.
    pub fn generate_with_sampler(
        &mut self,
        request: GenerateRequest,
        sampler: Box<dyn Sampler>,
    ) -> anyhow::Result<GenerateResult> {
        if self.decode_backend == EngineDecodeBackend::Native {
            anyhow::bail!("custom samplers are not supported on the native single-session backend");
        }
        let session_id = self.create_session()?;
        let mut result = self.generate_in_session_with_sampler(session_id, request, sampler);
        if let (Ok(result), Some(state)) = (&mut result, self.sessions.get(&session_id)) {
            result.retained_cache_tokens =
                retained_prefix_cache_tokens(&mut self.prefix_cache, &state.tokens);
        }
        let close_result = self.close_session(session_id);
        match (result, close_result) {
            (Ok(result), Ok(())) => Ok(result),
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
        }
    }

    /// The proposer configuration resolved from explicit runtime policy and
    /// canonical metadata. Per-request eligibility and actual execution are
    /// reported separately by generation timings and verification statistics.
    pub fn resolved_speculative_mode(&self) -> &SpeculativeMode {
        &self.speculative_mode
    }

    #[cfg(all(test, feature = "native-backend"))]
    pub(crate) fn admit_native_cursor_test_turn(
        &mut self,
    ) -> anyhow::Result<NativeDecoderTurnParticipant> {
        let id = self.default_native_session()?;
        NativeDecoderTurnParticipant::admit(self, NativeSessionTarget::CachedRequest(id), &[])
    }

    /// Speculative verification diagnostics from the most recent generation.
    pub fn last_speculative_stats(&self) -> SpeculativeStats {
        self.last_speculative_stats
    }

    /// Native CUDA decode diagnostics from the engine-owned session.
    #[cfg(feature = "native-backend")]
    pub fn native_cuda_debug_stats(&self) -> Option<crate::native_decode::CudaKvDebugStats> {
        self.native_session
            .as_ref()
            .and_then(crate::native_decode::NativeDecodeSession::cuda_kv_debug_stats)
    }

    /// Mutable access to the engine-owned native decode session, if any.
    ///
    /// Exposed so measurement harnesses can drive the batch-N decode entry
    /// points (`decode_greedy_batch`) against the *fully governed* session —
    /// the one whose weight-offload policy carries the managed no-spill
    /// stable-VA authority. A bare `load_with_resolved_io` session takes the
    /// conservative pointer-unstable default and would decline capture by
    /// construction, so a harness that wants to observe the real
    /// capture-plus-streaming behaviour must go through the engine.
    /// Trusted resident decoders are only accessible through named turns.
    #[cfg(feature = "native-backend")]
    pub fn native_decode_session_mut(
        &mut self,
    ) -> Option<&mut crate::native_decode::NativeDecodeSession> {
        self.native_session
            .as_mut()
            .filter(|decoder| !decoder.has_resident_plan())
    }

    /// Teacher-forced native generation over an exact token prefix.
    ///
    /// Divergence and decode-lock audits feed a fixed prefix and read the top
    /// log-probabilities of the single next token, which the ordinary text
    /// entry points cannot express: they tokenize a prompt, and the whole point
    /// is to pin the *exact* ids an oracle agreed on. Exposed here rather than
    /// on the native session so a caller never needs the interpreter type.
    #[cfg(feature = "native-backend")]
    pub fn generate_native_from_token_ids(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &crate::logits::ProcessorChain,
        tokenizer: &Tokenizer,
    ) -> anyhow::Result<GenerateResult> {
        self.require_nonresident_decoder("teacher-forced generation")?;
        // The public audit API borrows its options; consume the Native
        // selection in one local options snapshot, without copying the prefix.
        let mut options = options.clone();
        let bindings = self.prepare_native_adapter_bindings(&mut options)?;
        self.with_native_parameter_bindings(bindings, |engine| {
            engine.generate_native_from_token_ids_with_bound_adapters(
                prompt_tokens,
                &options,
                chain,
                tokenizer,
            )
        })
    }

    #[cfg(feature = "native-backend")]
    fn generate_native_from_token_ids_with_bound_adapters(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &crate::logits::ProcessorChain,
        tokenizer: &Tokenizer,
    ) -> anyhow::Result<GenerateResult> {
        let mut effective_options = options.clone();
        self.apply_generation_context_limit(prompt_tokens.len(), &mut effective_options)?;
        let options = &effective_options;
        let runtime = &*self.workflow;
        let session = self
            .native_session
            .as_mut()
            .context("native decoder session is unavailable")?;
        // This audit API is already destructive; install the scoped frame
        // before its own fresh-generation reset and workspace preparation.
        session.prepare_request_conditioning()?;
        session.generate(prompt_tokens, options, chain, tokenizer, runtime)
    }

    /// Whether this runtime can execute ordered sampling stages itself.
    pub fn supports_runtime_sampling(&self) -> bool {
        self.holds_decode_core()
            || crate::pipeline::token_policy::supports_runtime_sampling(&self.workflow)
    }

    /// Whether this runtime holds the fused decode session that implements the
    /// declared `onnx-genai.autoregressive-decode` step.
    ///
    /// A question about which executor exists, not about what kind of package
    /// was loaded: a package whose decode step this runtime has no fused
    /// session for still runs the same declared loop, with the interpreter
    /// invoking the component from its own artifact.
    pub(crate) fn holds_decode_core(&self) -> bool {
        #[cfg(feature = "native-backend")]
        if self.native_session.is_some() {
            return true;
        }
        self.session.is_some()
    }

    /// Continue a conversation the interpreter keeps in session-scoped state.
    ///
    /// The session id is bound into the request rather than looked up in a
    /// decode core: a workflow's `scope: session` cells are keyed by it, and
    /// that is where this package's conversation lives.
    pub(crate) fn generate_in_workflow_session(
        &mut self,
        session_id: SessionId,
        request: crate::pipeline::PipelineGenerateRequest,
        on_admitted: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        anyhow::ensure!(
            self.workflow_sessions.contains_key(&session_id),
            "session {session_id} not found"
        );
        let result = self.generate_with_pipeline_callbacks(
            request.with_session_id(session_id.to_string()),
            on_admitted,
            callback,
        );
        let delivery_commit = result
            .as_ref()
            .err()
            .and_then(|error| {
                error.downcast_ref::<crate::pipeline::generation::CommittedOutputDeliveryError>()
            })
            .map(|error| error.committed_tokens);
        let result = match result {
            Ok(result) => result,
            Err(error) => {
                if let Some(committed) = delivery_commit
                    && let Some(count) = self.workflow_sessions.get_mut(&session_id)
                {
                    *count = self
                        .workflow
                        .session_conversation_len(&session_id.to_string())
                        .unwrap_or_else(|| count.saturating_add(committed));
                }
                return Err(error);
            }
        };
        // A package that declares its conversation knows how long it is; asking
        // it is what keeps `session_token_count` the same number a decode-core
        // session reports — prompt and generated tokens both — rather than the
        // generated ones alone.
        //
        // The cost of that conversation is stated rather than hidden: a package
        // whose lease is a prompt prefix re-prefills every earlier turn on each
        // new one, because its invocation-scoped cache is released when the
        // invocation ends. Over a conversation of N tokens that is O(N²) prefill
        // work, against O(N) for a decode core whose paged KV survives the turn.
        // It is the cost of continuing a conversation a package can express
        // rather than one it cannot, and a package that wants the linear cost
        // declares its cache session-scoped and is executed by a core that keeps
        // it.
        let declared = self
            .workflow
            .session_conversation_len(&session_id.to_string());
        if let Some(count) = self.workflow_sessions.get_mut(&session_id) {
            match declared {
                Some(length) => *count = length,
                None => *count += result.token_ids.len(),
            }
        }
        Ok(result)
    }

    /// Admit a workflow-driven request through the scheduler.
    ///
    /// A workflow-driven request still shares this runtime's scheduler, and —
    /// when the process configured one — its KV byte budget: components own
    /// their own caches, but the byte accounting a shared budget protects is
    /// shared regardless of which executor a step names. Called from
    /// [`crate::engine::workflow_api::Engine::generate_with_pipeline_callbacks`]'s
    /// workflow branch — the one place every request that runs the declared
    /// workflow passes through, whether it arrived cold
    /// ([`Self::generate_with_tool_policy_callbacks`]), through a continuing workflow session
    /// ([`Self::generate_in_workflow_session`]), or carrying tensors no prompt
    /// can express — this gives the path
    /// the same "reject at the door" guarantee
    /// [`Self::generate_native_cold_with_callback`] already has instead of
    /// letting the request fail deep inside node execution once a value the
    /// loop needed never arrives.
    pub(crate) fn admit_interpreted_generate_request(
        &mut self,
        session_id: SessionId,
        prompt: &GeneratePrompt,
        max_new_tokens: usize,
    ) -> anyhow::Result<(Option<GenerationBudgetCap>, usize)> {
        // What this request costs is its prompt plus whatever the runtime will
        // put in front of it, which for a package continuing its conversation by
        // prepending is every earlier turn. Admitting on the request alone
        // under-reserves for exactly the turns that need the most.
        //
        // Read unconditionally, from the map that holds the value. #2251: this
        // was gated on `workflow_sessions` -- engine-side, keyed by `SessionId`
        // -- while the value comes from `workflow.worker.session_state`, which
        // is pipeline-side and keyed by `(String, cell)`. Since
        // `session_prepended_prompt_len` is total and answers 0 for a session it
        // does not know, the gate was redundant whenever the two maps agreed and
        // discarded a real prefix whenever they did not. Its only reachable
        // effect was to under-reserve, which is the failure this comment warns
        // about. The sole caller is the workflow path, so nothing on a
        // non-workflow hot path pays for the removal.
        let carried = self
            .workflow
            .session_prepended_prompt_len(&session_id.to_string());
        let prompt_tokens = self.interpreted_prompt_token_count(prompt)?.checked_add(carried)
            .context("interpreted prompt plus carried conversation exceeds addressable token extent; shorten or reset the conversation")?;
        let scheduled = self.admit_generate_request_with_scheduler(
            session_id,
            prompt_tokens,
            max_new_tokens,
            Priority::Normal,
        )?;
        Ok((
            scheduled.budget_cap.map(generation_budget_cap),
            scheduled.max_tokens,
        ))
    }

    /// Prompt length for scheduler admission before a workflow-driven
    /// request has bound any input.
    ///
    /// The interpreter tokenizes a text prompt itself once the workflow runs
    /// (from the package's own tokenizer, since this engine owns none for a
    /// workflow package); admission needs that count earlier, to gate the run
    /// rather than join it, so it is derived the same way here rather than
    /// waiting for the loop to do it.
    fn interpreted_prompt_token_count(&self, prompt: &GeneratePrompt) -> anyhow::Result<usize> {
        match prompt {
            GeneratePrompt::TokenIds(tokens) => Ok(tokens.len()),
            // Equal-length rows bind into one `[rows, columns]` tensor and run
            // as a single batched step (see
            // `workflow.rs::workflow_request_value`'s `PromptTokens` binding),
            // so the KV byte budget a batch of `rows` sequences needs scales
            // with the whole rectangle, not just its widest row.
            GeneratePrompt::TokenRows(rows) => {
                Ok(rows.iter().map(Vec::len).max().unwrap_or(0) * rows.len())
            }
            // The package's tokenizer and no other, because it is the one
            // `run_declared_workflow_generation` will encode with: a count
            // taken from a different vocabulary would gate the run on a length
            // the run never produces. It is also why a package that ships none
            // is refused here rather than admitted and failed at encode two
            // frames later -- the two sites agree on when a text prompt is
            // encodable, so the gate is the first thing to say so.
            GeneratePrompt::Text(text) => {
                let tokenizer = self.workflow.package_tokenizer().context(
                    "this package declares a prompt_tokens input but ships no tokenizer, so a \
                     text prompt cannot be encoded for it; supply token ids instead",
                )?;
                tokenizer
                    .encode(text)
                    .map(|ids| ids.len())
                    .map_err(|e| anyhow::anyhow!("Failed to tokenize prompt: {e}"))
            }
        }
    }

    /// Access the engine-owned Resource Governor handle.
    pub fn governor(&self) -> &EngineResourceGovernor {
        &self.governor
    }

    /// Convenience snapshot of configured and live resource state.
    pub fn resource_snapshot(&self) -> GovernorSnapshot {
        self.governor().snapshot()
    }

    /// Bytes by which the device memory ledger exceeds its live ceiling.
    pub fn device_oversubscribed_bytes(&self) -> u64 {
        self.governor().device_oversubscribed_bytes()
    }

    /// Static weight placement computed from `device_policy` at model load.
    pub fn weight_placement_report(&self) -> Option<&WeightPlacementReport> {
        #[cfg(feature = "native-backend")]
        {
            self.weight_placement.as_ref()
        }
        #[cfg(not(feature = "native-backend"))]
        {
            None
        }
    }

    pub fn memory_strategy_plan(&self) -> &MemoryStrategyPlan {
        &self.memory_strategy_plan
    }

    /// Change the live VRAM ceiling when runtime overrides are enabled.
    pub fn set_vram_limit(
        &self,
        limit: ResourceLimit,
    ) -> Result<GovernorReconfigureOutcome, EngineGovernorError> {
        self.governor().set_vram_limit(limit)
    }

    /// Cumulative KV page activity: allocations, frees, and evictions.
    ///
    /// Evictions or allocation failures mean the KV pool is under pressure,
    /// which no per-token latency figure explains on its own.
    /// What the KV page pool is holding right now.
    pub fn page_usage(&self) -> onnx_genai_kv::PageUsage {
        self.kv_cache.page_table.usage()
    }

    pub fn page_stats(&self) -> onnx_genai_kv::PageStats {
        self.kv_cache.page_table.stats()
    }

    /// Attach a lock-free mirror of the KV pool's aggregate state.
    ///
    /// [`page_usage`](Self::page_usage) cannot serve a live monitor: it is
    /// `O(pages)` and allocates, and reaching it requires `&self` on an engine
    /// that is mutably borrowed for the whole of a generation. The mirror is
    /// updated incrementally at the pool's mutation sites and read from any
    /// thread, so a reader can observe the pool *during* generation, which is
    /// the only time paged-KV behaviour is worth watching.
    ///
    /// Returns `false` when this engine's KV cannot page, so a caller can
    /// report the numbers as not-applicable rather than presenting a pool that
    /// will never move as one that is merely idle. The pool is attached either
    /// way: its capacity is a real number, and a client that knows the
    /// mechanism is inactive can still show it truthfully.
    ///
    /// A caller must not infer this from the *absence* of some other
    /// capability. See [`pages_kv`](Self::pages_kv).
    pub fn attach_kv_telemetry(
        &mut self,
        telemetry: std::sync::Arc<onnx_genai_kv::KvTelemetry>,
    ) -> bool {
        self.kv_cache.page_table.attach_telemetry(telemetry);
        self.pages_kv()
    }

    /// Whether this engine's KV cache can actually hold paged tensors.
    ///
    /// Both halves are required and neither implies the other: an engine can
    /// own a KV model while its page table carries no tensor storage, in which
    /// case the page table is bookkeeping the decoder never consults.
    ///
    /// Do not derive this from the absence of another capability. A pool that
    /// reports a non-zero capacity is not thereby in use, which is exactly the
    /// reading that makes an inactive mechanism look active.
    pub fn pages_kv(&self) -> bool {
        self.kv_model.is_some() && self.kv_cache.page_table.tensor_config.is_some()
    }

    /// External KV connector activity from the most recent generation.
    ///
    /// Reflects lookups, would-be prefix extensions, tokens actually fetched and
    /// injected (K4 materialization), and chunk stores. Returns
    /// [`ConnectorStats::default`] when no connector is configured.
    pub fn last_connector_stats(&self) -> ConnectorStats {
        self.connector.stats().clone()
    }

    #[cfg(feature = "native-backend")]
    pub fn recurrent_prefix_cache_stats(&self) -> RecurrentPrefixCacheStats {
        self.native_recurrent_prefix_stats
    }

    /// Generate the middle text for a fill-in-the-middle request.
    pub fn generate_fim(
        &mut self,
        prefix: impl AsRef<str>,
        suffix: impl AsRef<str>,
        options: GenerateOptions,
    ) -> anyhow::Result<GenerateResult> {
        let fim_config = self
            .fim_config
            .clone()
            .context("model tokenizer_config.json does not declare recognized FIM tokens")?;
        self.generate_fim_with_config(prefix, suffix, options, &fim_config)
    }

    /// Generate the middle text using an explicit fill-in-the-middle configuration.
    pub fn generate_fim_with_config(
        &mut self,
        prefix: impl AsRef<str>,
        suffix: impl AsRef<str>,
        options: GenerateOptions,
        fim_config: &FimConfig,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_fim_with_config_and_callbacks(
            prefix, suffix, options, fim_config, None, None, None,
        )
    }

    /// Generate FIM text and notify the caller immediately after scheduler admission.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_fim_with_config_and_callbacks(
        &mut self,
        prefix: impl AsRef<str>,
        suffix: impl AsRef<str>,
        options: GenerateOptions,
        fim_config: &FimConfig,
        control: Option<crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        let prompt = fim_config.format_prompt(prefix.as_ref(), suffix.as_ref());
        let mut request = GenerateRequest::new(prompt);
        request.options = options;
        self.generate_fim_request_with_config_and_callbacks(
            request,
            fim_config,
            control,
            admission_callback,
            token_callback,
        )
    }

    /// Execute a completely prepared FIM prompt, preserving its exact token IDs
    /// for native HTTP prompt accounting and actual execution.
    pub fn generate_fim_request_with_config_and_callbacks(
        &mut self,
        mut request: GenerateRequest,
        fim_config: &FimConfig,
        control: Option<crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        request.options = self.fim_options(fim_config, request.options)?;
        self.generate_with_tool_policy_callbacks(
            request,
            ToolCallPolicy::Disabled,
            control,
            admission_callback,
            token_callback,
        )
    }

    /// Generate text and optionally stream each generated token to `callback`.
    pub fn generate_with_callback(
        &mut self,
        request: GenerateRequest,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_callbacks(request, None, callback)
    }

    /// Generate text, notifying `admission_callback` after scheduler admission
    /// and before backend execution, then streaming tokens to `token_callback`.
    /// This notification is scheduler acceptance, not proof that every deferred
    /// workspace demand has been admitted; execution failures still abort the turn.
    pub fn generate_with_callbacks(
        &mut self,
        request: GenerateRequest,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_tool_policy_callbacks(
            request,
            ToolCallPolicy::Disabled,
            None,
            admission_callback,
            token_callback,
        )
    }

    /// Generate with a transport-neutral tool-call policy.
    ///
    /// When enabled, token callbacks are commit-only: protocol parsing and
    /// request-policy validation complete inside the semantic transaction
    /// before any generated output is delivered.
    /// An optional control aborts provisional execution at workflow boundaries
    /// and races semantic commit through the decoder's existing transaction.
    pub fn generate_with_tool_policy_callbacks(
        &mut self,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        control: Option<crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        #[cfg(feature = "native-backend")]
        self.require_nonresident_decoder("stateless generation")?;
        let _decoded_text_control = crate::decoded_text_control::bind(control.as_ref());
        self.require_workflow_execution_admitted()?;
        #[cfg(feature = "native-backend")]
        if let Some(generate) = self.external_kv_request.clone() {
            anyhow::ensure!(
                !tool_call_policy.observes_output(),
                "external KV generation requires tool-call interpretation to be disabled"
            );
            return generate(
                self,
                request,
                control.as_ref(),
                admission_callback,
                token_callback,
            );
        }
        self.validate_adapter_request(&request.options)?;
        self.admit_stateful_ngram_request(&request.options)?;
        // Resolve the exact protocol and request policy before a cold path can
        // allocate its short-lived session or admit scheduler state.
        let _ = self.resolve_tool_call_protocol(&tool_call_policy)?;
        // One entry point, one interpreter, one declared loop. What varies is
        // whether this runtime holds the fused decode session that implements
        // the package's declared `autoregressive-decode` step. Without one, the
        // interpreter invokes every declared component from the artifact the
        // package names — the same loop, the same emits, the same stop.
        if !self.holds_decode_core() {
            let mut request = crate::pipeline::PipelineGenerateRequest::new(request)
                .with_tool_call_policy(tool_call_policy);
            request.generation_control = control;
            return self.generate_with_pipeline_callbacks(
                request,
                admission_callback,
                token_callback,
            );
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            // Every supported Native proposer participates in the prepared
            // session transaction. Merely specifying a mode (including None)
            // must not discard its owned target prefix; only an explicit cold
            // request chooses the full-prompt cold execution path.
            if request.options.cold_start {
                return self.generate_native_cold_with_callback(
                    request,
                    tool_call_policy,
                    control.as_ref(),
                    admission_callback,
                    token_callback,
                );
            }
            let session_id = self.default_native_session()?;
            return self.generate_native_in_session_with_callbacks(
                NativeSessionTarget::CachedRequest(session_id),
                request,
                tool_call_policy,
                control.as_ref(),
                admission_callback,
                token_callback,
            );
        }
        if !generate_uses_scheduler(self.decode_backend) {
            #[cfg(not(feature = "native-backend"))]
            {
                return self.generate_native_cold_with_callback(
                    request,
                    tool_call_policy,
                    control.as_ref(),
                    admission_callback,
                    token_callback,
                );
            }
        }

        let session_id = self.create_session()?;
        let mut result = self.generate_in_session_with_priority_and_callback(
            session_id,
            request,
            Priority::Normal,
            None,
            tool_call_policy,
            control,
            admission_callback,
            token_callback,
        );
        if let (Ok(result), Some(state)) = (&mut result, self.sessions.get(&session_id)) {
            result.retained_cache_tokens =
                retained_prefix_cache_tokens(&mut self.prefix_cache, &state.tokens);
        }
        let close_result = self.close_session(session_id);
        match (result, close_result) {
            (Ok(result), Ok(())) => Ok(result),
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
        }
    }

    /// Generate through the ordinary Engine surface with a request-scoped
    /// cancellation authority and transaction checkpoints.
    pub fn generate_with_control_callbacks(
        &mut self,
        request: GenerateRequest,
        control: crate::pipeline::GenerationControl,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_tool_policy_callbacks(
            request,
            ToolCallPolicy::Disabled,
            Some(control),
            admission_callback,
            token_callback,
        )
    }

    /// Generate text in a persistent session, reusing the session's accumulated KV state.
    pub fn generate_in_session(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_callback(session_id, request, None)
    }

    /// Generate text in a persistent session with an explicit scheduler priority.
    pub fn generate_in_session_with_priority(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        priority: Priority,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_priority_and_callback(
            session_id,
            request,
            priority,
            None,
            ToolCallPolicy::Disabled,
            None,
            None,
            None,
        )
    }

    /// Generate text in a persistent session and optionally stream generated tokens.
    pub fn generate_in_session_with_callback(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_priority_and_callback(
            session_id,
            request,
            Priority::Normal,
            None,
            ToolCallPolicy::Disabled,
            None,
            None,
            callback,
        )
    }

    /// Generate in a persistent session with an explicit admission notification.
    pub fn generate_in_session_with_callbacks(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_tool_policy_callbacks(
            session_id,
            request,
            ToolCallPolicy::Disabled,
            None,
            admission_callback,
            token_callback,
        )
    }

    /// Continue a session with transport-neutral tool-call observation.
    pub fn generate_in_session_with_tool_policy_callbacks(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        control: Option<crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_priority_and_callback(
            session_id,
            request,
            Priority::Normal,
            None,
            tool_call_policy,
            control,
            admission_callback,
            token_callback,
        )
    }

    /// Continue a session with request-scoped
    /// cancellation and transaction checkpoints.
    pub fn generate_in_session_with_control_callbacks(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        control: crate::pipeline::GenerationControl,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_tool_policy_callbacks(
            session_id,
            request,
            ToolCallPolicy::Disabled,
            Some(control),
            admission_callback,
            token_callback,
        )
    }

    /// Generate text in a persistent session using a caller-supplied [`Sampler`].
    ///
    /// The custom sampler replaces the built-in greedy/categorical token
    /// selection while the full logit-processor chain (temperature, top-k,
    /// top-p, penalties, constraints, …) still runs first. This is the Rust
    /// extension seam that the C ABI ([`crate::capi`]) plugs foreign samplers
    /// into. The device greedy fast path is bypassed so the sampler always sees
    /// the processed logits.
    pub fn generate_in_session_with_sampler(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        sampler: Box<dyn Sampler>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_priority_and_callback(
            session_id,
            request,
            Priority::Normal,
            Some(sampler),
            ToolCallPolicy::Disabled,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_in_session_with_priority_and_callback(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        priority: Priority,
        mut custom_sampler: Option<Box<dyn Sampler>>,
        tool_call_policy: ToolCallPolicy,
        control: Option<crate::pipeline::GenerationControl>,
        mut admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        let _decoded_text_control = crate::decoded_text_control::bind(control.as_ref());
        self.require_workflow_execution_admitted()?;
        self.validate_adapter_request(&request.options)?;
        self.admit_stateful_ngram_request(&request.options)?;
        anyhow::ensure!(
            self.supports_adapter_sessions(),
            "adapter requests cannot reuse session-scoped tensors beyond replayed token history; send the full conversation as a stateless request"
        );
        // A package with no decode core keeps its conversation in the
        // session-scoped cells its workflow declares. Routing here rather than
        // in one of the wrappers above is what makes every `generate_in_session`
        // variant reach it — a caller that picked the priority form should not
        // get a different answer about whether sessions exist.
        if !self.holds_decode_core() {
            anyhow::ensure!(
                custom_sampler.is_none(),
                "a package whose components the interpreter invokes declares its sampler; a \
                 caller-supplied one would replace a step the package states in its own graph"
            );
            let mut request = crate::pipeline::PipelineGenerateRequest::new(request)
                .with_tool_call_policy(tool_call_policy);
            request.generation_control = control;
            return self.generate_in_workflow_session(
                session_id,
                request,
                admission_callback,
                callback,
            );
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            if priority != Priority::Normal {
                anyhow::bail!("native backend does not support prioritized session generation");
            }
            if custom_sampler.is_some() {
                anyhow::bail!("custom samplers are not supported on the native backend");
            }
            return self.generate_native_in_session_with_callbacks(
                NativeSessionTarget::Conversation(session_id),
                request,
                tool_call_policy,
                control.as_ref(),
                admission_callback,
                callback,
            );
        }

        request.options.validate()?;
        let mut options = request.options.clone();
        self.apply_eos_defaults(&mut options)?;
        let prompt_tokens = self.tokenize_prompt(&request.prompt)?;
        if prompt_tokens.is_empty() {
            anyhow::bail!("prompt must contain at least one token");
        }
        if !self.sessions.contains_key(&session_id) {
            anyhow::bail!("session {session_id} not found");
        }

        let prompt_positions = match options.session_prompt_mode {
            crate::SessionPromptMode::Full => prompt_tokens.len(),
            crate::SessionPromptMode::Append => self.sessions[&session_id]
                .tokens
                .len()
                .checked_add(prompt_tokens.len())
                .context("Append session prompt token count overflows")?,
        };
        self.apply_generation_context_limit(prompt_positions, &mut options)?;
        let max_context = self.max_context_for_request(&options);
        let chain = self
            .build_governed_processor_chain(
                &mut options,
                custom_sampler.is_some(),
                crate::text_execution::TextExecutionDemand::IfProjected,
                &tool_call_policy,
            )?
            .with_channel_delivery(crate::text_publication::ChannelDelivery::CommitOnly);
        let mut tool_observer =
            self.tool_call_observer(&tool_call_policy, &options, chain.text_execution())?;

        let scheduled = self.admit_generate_request_with_scheduler(
            session_id,
            match options.session_prompt_mode {
                crate::SessionPromptMode::Full => prompt_tokens.len(),
                crate::SessionPromptMode::Append => self.sessions[&session_id]
                    .tokens
                    .len()
                    .checked_add(prompt_tokens.len())
                    .context("Append session prompt token count overflows")?,
            },
            options.max_new_tokens,
            priority,
        )?;
        let budget_cap = scheduled.budget_cap.map(generation_budget_cap);
        options.max_new_tokens = scheduled.max_tokens;
        if let Some(callback) = admission_callback.as_mut() {
            callback();
        }

        let Some(mut state) = self.sessions.remove(&session_id) else {
            self.scheduler.complete(session_id);
            anyhow::bail!("session {session_id} not found");
        };
        let mut turn = match DecoderTurnParticipant::admit(
            self.workflow.next_turn_transaction_id(),
            &mut state,
            self.last_speculative_stats,
            self.connector.stats().clone(),
        ) {
            Ok(turn) => turn,
            Err(error) => {
                self.sessions.insert(session_id, state);
                self.scheduler.complete(session_id);
                return Err(error);
            }
        };
        self.last_speculative_stats = SpeculativeStats::default();

        let record_timings = callback.is_some();
        let mut token_timings = Vec::new();
        let mut record_token = |token: crate::config::GenerateToken| -> anyhow::Result<()> {
            token_timings
                .try_reserve(1)
                .context("failed to reserve a committed token timing entry")?;
            token_timings.push((token.token_id, token.timings));
            Ok(())
        };
        let result = (|| -> anyhow::Result<GenerateResult> {
            if let Some(control) = &control {
                control.check(crate::pipeline::GenerationBoundary::BeforeWorkflowNode)?;
            }
            let prefix_cache_hit_len = if options.session_prompt_mode == crate::SessionPromptMode::Full {
                turn.protect_full_prompt(self, session_id, &mut state, &prompt_tokens)?;
                self.prepare_full_session_prompt(session_id, &mut state, &prompt_tokens)?
            } else if options.cold_start && state.tokens.is_empty() {
                if self.connector.is_active() {
                    self.connector.reset_stats();
                }
                state.tokens.extend_from_slice(&prompt_tokens);
                0
            } else {
                self.prepare_session_prefix(session_id, &mut state, &prompt_tokens)?
            };
            let mut loop_state =
                DecodeLoopState::new(prefix_cache_hit_len, options.seed, options.top_logprobs,chain.allocation_scope().clone());
            let has_custom_sampler = custom_sampler.is_some();
            loop_state.custom_sampler = custom_sampler.take();

            if tool_observer.is_none()
                && self.should_use_speculative(&options)
                && !has_custom_sampler
            {
                return self.generate_speculative_loop(crate::speculative::SpeculativeLoopState {
                    control: control.as_ref(),
                    session_id,
                    state: &mut state,
                    options: &options,
                    chain: &chain,
                    max_context,
                    prefix_cache_hit_len,
                    generated_tokens: &mut loop_state.generated_tokens,
                    generated_text: &mut loop_state.generated_text,
                    text_decoder: &mut loop_state.text_decoder,
                    publication: &mut loop_state.publication,
                    generated_logprobs: &mut loop_state.logprobs,
                    rng: &mut loop_state.rng,
                    callback: None,
                });
            }

            // Borrow the tokenizer and the canonical workflow before the
            // disjoint mutable borrows below: the decode backend takes
            // `&mut self.kv_cache` / `&mut self.scheduler`, so a later `&self`
            // accessor call would overlap.
            let tokenizer = self
                .tokenizer
                .as_ref()
                .context("this package declares no tokenizer, so it cannot decode text")?;
            let runtime = &*self.workflow;
            let mut backend = SessionDecodeLoopBackend {
                session: self
                    .session
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!(MISSING_ORT_SESSION))?,
                kv_model: self.kv_model.as_ref(),
                kv_cache: &mut self.kv_cache,
                scheduler: &mut self.scheduler,
                session_id,
                state: &mut state,
            };
            // Every generated token comes out of the interpreter walking the
            // package's declared loop. The backend below is the executor the
            // interpreter routes the declared `autoregressive-decode` step to
            // -- one forward pass, KV stays its business -- and the token
            // policy beside it is the single sampling/stopping implementation,
            // shared with every other package.
            crate::pipeline::generation::generate_with_decode_core_and_staged_observer(
                runtime,
                &mut backend,
                &mut loop_state,
                &prompt_tokens,
                crate::pipeline::generation::GenerationRequest {
                    control: control.as_ref(),
                    options: &options,
                    chain: &chain,
                    tokenizer,
                    max_context,
                },
                tool_observer.as_mut(),
                if record_timings { Some(&mut record_token) } else { None },

                None,
            )
        })()
        .and_then(|mut result| {
            if record_timings && result.timings.is_some() {
                anyhow::ensure!(token_timings.len() == result.token_ids.len()
                    && token_timings.iter().zip(&result.token_ids).all(|((id,_),expected)| id == expected),
                    "decoder timing journal does not match the generated token stream; refusing to commit divergent measurements");
            }
            if !exceeded_context_limit(state.tokens.len(), max_context) {
                self.ensure_generated_kv_current(session_id, &mut state, result.token_ids.len())?;
            }
            result.budget_cap = budget_cap;
            result.retained_cache_tokens = if self.kv_model.is_some() {
                state.kv_token_count
            } else {
                0
            };
            if let Some(control) = &control {
                control.require_commit()?;
            }
            Ok(result)
        });
        let result = result.and_then(|result| {
            // This public path delivers only after the outer decoder turn
            // commits, including requests with a timing-only inner callback.
            crate::text_publication::validate_channel_fragments(&result)?;
            let fragments = callback
                .as_ref()
                .map(|_| {
                    crate::canonical_decode_bound::fragments(
                        Some(self.require_tokenizer()?),
                        result.token_ids.clone(),
                        &result.preserved_tokens,
                        crate::publication_decoder::PublicationContext::scoped(
                            &self.processor_allocation_scope()?,
                        ),
                    )
                })
                .transpose()?;
            Ok((result, fragments))
        });
        let mut ctx = (self, Some(state));
        super::turn_lifecycle::resolve_turn(
            "decoder",
            &mut ctx,
            turn,
            control.as_ref(),
            result,
            |(engine, _), turn, (result, fragments)| {
                let _outcome = turn.commit(engine)?;
                Ok((result, fragments))
            },
            |(engine, state), _| {
                let state = state.as_ref().expect("admitted decoder session state");
                if !exceeded_context_limit(state.tokens.len(), max_context)
                    && let Err(error) =
                        engine.insert_cached_prefixes(session_id, state, prompt_tokens.len())
                {
                    tracing::debug!(
                        %error,
                        "committed decoder turn could not publish optional prefix-cache state"
                    );
                }
                Ok(())
            },
            |(engine, state), turn, reason| {
                let state = state.as_mut().expect("admitted decoder session state");
                turn.abort(engine, session_id, state, reason).map(|_| ())
            },
            |(engine, state)| {
                if let Some(state) = state.take() {
                    engine.sessions.insert(session_id, state);
                }
                engine.scheduler.complete(session_id);
            },
            |fragments, result| {
                DecoderTurnParticipant::publish_committed_tokens(
                    fragments.as_ref(),
                    result,
                    &token_timings,
                    callback,
                )
            },
        )
    }

    /// Drive a set of already-arrived prioritized requests to completion.
    ///
    /// This is the Phase 3 engine-facing scheduler drive API. It runs one
    /// sequence at a time for now, but honors priority ordering and scheduler
    /// preemption decisions while preserving session decode state and KV in place.
    pub fn drive_prioritized_requests(
        &mut self,
        requests: Vec<PrioritizedGenerateRequest>,
    ) -> anyhow::Result<Vec<PrioritizedGenerateResult>> {
        let arrivals = requests
            .into_iter()
            .map(|request| ScheduledGenerateArrival {
                arrival_step: 0,
                request,
            })
            .collect();
        self.drive_prioritized_arrivals(arrivals)
    }

    /// Drive prioritized requests that arrive after specific generated-token steps.
    ///
    /// This lets async server code drain newly-arrived requests between scheduler
    /// iterations. Preemption is swap-style: active `EngineSession` state, ORT past
    /// tensors, and mirrored paged KV stay owned by the engine and are resumed
    /// without recomputation.
    pub fn drive_prioritized_arrivals(
        &mut self,
        mut arrivals: Vec<ScheduledGenerateArrival>,
    ) -> anyhow::Result<Vec<PrioritizedGenerateResult>> {
        self.require_ort_backend("prioritized request scheduling")?;
        arrivals.sort_by_key(|arrival| arrival.arrival_step);
        let total_requests = arrivals.len();
        let mut next_arrival = 0;
        let mut generated_steps = 0;
        let mut active: HashMap<SessionId, ActiveGenerate> = HashMap::new();
        let mut results = Vec::with_capacity(total_requests);

        while results.len() < total_requests {
            while next_arrival < arrivals.len()
                && arrivals[next_arrival].arrival_step <= generated_steps
            {
                let arrival = arrivals[next_arrival].clone();
                next_arrival += 1;
                let active_request = match self.prepare_active_generate(arrival.request.clone()) {
                    Ok(active) => active,
                    Err(error)
                        if error
                            .downcast_ref::<crate::pipeline::PerTokenCursorIneligible>()
                            .is_some() =>
                    {
                        let result = self
                            .generate_in_session_with_priority_and_callback(
                                arrival.request.session_id,
                                arrival.request.request,
                                arrival.request.priority,
                                None,
                                ToolCallPolicy::Disabled,
                                None,
                                None,
                                None,
                            )
                            .context(
                                "the prioritized cursor declined a valid topology and generic \
                                 workflow execution failed",
                            )?;
                        generated_steps += result.token_ids.len();
                        results.push(PrioritizedGenerateResult {
                            session_id: arrival.request.session_id,
                            result,
                        });
                        continue;
                    }
                    Err(error) => return Err(error),
                };
                if active
                    .insert(active_request.session_id, active_request)
                    .is_some()
                {
                    anyhow::bail!("session already has an active generation request");
                }
            }

            if results.len() == total_requests {
                break;
            }

            let decision = self.scheduler.schedule();
            self.execute_kv_movement(&decision)?;
            let mut runnable = Vec::new();
            for seq in decision
                .prefill
                .iter()
                .chain(decision.swap_in.iter())
                .chain(decision.decode.iter())
            {
                if !decision.preempt.contains(seq) && !runnable.contains(seq) {
                    runnable.push(*seq);
                }
            }

            if runnable.is_empty() {
                if next_arrival < arrivals.len() {
                    generated_steps = arrivals[next_arrival].arrival_step;
                    continue;
                }
                anyhow::bail!("scheduler made no runnable decision with active requests remaining");
            }

            for session_id in runnable {
                let mut active_request = active.remove(&session_id).with_context(|| {
                    format!("active request for session {session_id} not found")
                })?;
                if let Some(max_tokens) = self.scheduler.running_max_tokens(session_id) {
                    active_request.budget_cap = self
                        .scheduler
                        .running_budget_cap(session_id)
                        .map(generation_budget_cap);
                    active_request.options.max_new_tokens = max_tokens;
                }
                let step_result = match self.step_active_generate(&mut active_request) {
                    Ok(result) => result,
                    Err(error) => {
                        let rollback = active_request.turn.abort(
                            self,
                            session_id,
                            &mut active_request.state,
                            crate::pipeline::TurnAbortReason::ExecutionFailure,
                        );
                        self.sessions.insert(session_id, active_request.state);
                        self.scheduler.complete(session_id);
                        return match rollback {
                            Ok(_) => Err(error),
                            Err(rollback) => Err(error.context(format!(
                                "atomic prioritized turn failed and its baseline restoration \
                                 also failed: {rollback:#}"
                            ))),
                        };
                    }
                };
                generated_steps += 1;
                if let Some(mut result) = step_result {
                    let session_id = active_request.session_id;
                    result.retained_cache_tokens = self.finish_active_generate(active_request)?;
                    results.push(PrioritizedGenerateResult { session_id, result });
                } else {
                    active.insert(session_id, active_request);
                }
            }
        }

        Ok(results)
    }

    /// Execute the KV-cache movement a scheduler decision calls for.
    ///
    /// This is the engine-side counterpart to the scheduler's preemption
    /// bookkeeping: a `ScheduleDecision::preempt` entry evicts that sequence's
    /// paged KV off the hot tier (freeing residency for higher-priority work),
    /// and a `ScheduleDecision::swap_in` entry restores it before the sequence
    /// runs again. Each sequence movement stages destination stores before
    /// publication and preserves page identity and bytes (see
    /// [`PagedKvCache::preempt_sequence`]).
    ///
    /// When the scheduler emits neither preemption nor swap-in (the common
    /// single-sequence / no-pressure path) this is a no-op, keeping normal
    /// decoding behavior-identical.
    fn execute_kv_movement(&mut self, decision: &ScheduleDecision) -> anyhow::Result<()> {
        for seq in &decision.preempt {
            self.kv_cache
                .preempt_sequence(*seq)
                .map_err(|e| anyhow::anyhow!("failed to preempt KV for sequence {seq}: {e}"))?;
        }
        for seq in &decision.swap_in {
            self.kv_cache
                .restore_sequence(*seq)
                .map_err(|e| anyhow::anyhow!("failed to restore KV for sequence {seq}: {e}"))?;
        }
        Ok(())
    }

    /// Create a new generation session.
    pub fn create_session(&mut self) -> anyhow::Result<SessionId> {
        // A package whose components the interpreter invokes has no paged KV
        // sequence to open, but it does have sessions: its workflow may declare
        // `scope: session` state, and this is the id that state is keyed by.
        // Refusing here would have made "sessions" a property of which executor
        // runs the decode step, which is not what a caller is asking about.
        if !self.holds_decode_core() {
            // What a caller opening a session asks for is that the next turn
            // continue this one. A package that publishes a token stream is one
            // whose turns are a conversation, so a session over it that carries
            // nothing would silently restart every turn — a wrong answer that
            // reads like a forgetful model. Say so instead, and name what the
            // package has to declare. A package that publishes no tokens has no
            // conversation to lose, and its session is an ordinary handle.
            let workflow = self.workflow.workflow_spec();
            let publishes_tokens = workflow
                .outputs
                .values()
                .any(|output| output.role == onnx_genai_metadata::WorkflowOutputRole::Tokens);
            if publishes_tokens && !crate::pipeline::workflow_carries_session_state(workflow) {
                // A typed refusal, not a formatted string: what a front end has
                // to decide is whether the caller asked for something this
                // package cannot do, or whether the server failed. Matching on
                // prose would make that a guess, and it was being reported as a
                // 500 for a package that is simply stateless.
                return Err(PackageExecutionError::NoSessionState.into());
            }
            let id = self.workflow_session_ids.mint();
            self.workflow_sessions.insert(id, 0);
            return Ok(id);
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            let id = self.create_native_session_state()?;
            self.evict_native_sessions(id);
            return Ok(id);
        }
        let decode_state = self.new_target_decode_state()?;
        let id = self.kv_cache.create_sequence();
        let draft = if let Some(draft_model) = &mut self.draft {
            Some(DraftSession {
                seq: draft_model.kv_cache.create_sequence(),
                tokens: Vec::new(),
                kv_token_count: 0,
                decode_state: DecodeState::new_for_path_with_io(
                    &draft_model.session,
                    &draft_model.decode_path,
                    draft_model.io.as_ref(),
                )?,
            })
        } else {
            None
        };
        let state = EngineSession {
            tokens: Vec::new(),
            kv_token_count: 0,
            decode_state,
            draft,
            sampled_fastpath_failed: false,
        };
        self.sessions.insert(id, state);
        Ok(id)
    }

    /// Read the current logical token coordinate for a persistent session.
    ///
    /// This counts prompt and generated tokens in the committed decode history
    /// or declared workflow conversation. A workflow without a declared prompt
    /// continuation reports its counted generated tokens, not an invocation
    /// revision. The coordinate neither saves state nor guarantees rewind support.
    pub fn session_position(&self, session_id: SessionId) -> anyhow::Result<SessionPosition> {
        session_state::position(self, session_id)
    }

    /// Rewind a persistent session by `tokens` logical tokens.
    ///
    /// This mutates only the named session. Cached prefixes remain valid because
    /// they own their page-table references independently of session ownership;
    /// pages that are no longer referenced by the session or a prefix cache entry
    /// are released by the underlying paged KV cache.
    pub fn rewind_session_by(
        &mut self,
        session_id: SessionId,
        tokens: RewindTokenCount,
    ) -> anyhow::Result<SessionPosition> {
        if !self.holds_decode_core() {
            return session_state::rewind_by(&mut HostedSessions(self), session_id, tokens);
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            return session_state::rewind_by(&mut NativeSessions(self), session_id, tokens);
        }
        self.require_ort_backend("session rewind")?;
        session_state::rewind_by(&mut OrtSessions(self), session_id, tokens)
    }

    /// Rewind a persistent session to an absolute logical token position.
    ///
    /// Rewind reuses the same KV truncation path as speculative decoding, after
    /// validating the requested target against the logical length and backend KV
    /// support. Hosted workflows can truncate only when their Native runtime
    /// supports replaying the decoder history with frozen encoder state. A
    /// rewind truncates the current history; it does not restore an earlier one.
    pub fn rewind_session_to(
        &mut self,
        session_id: SessionId,
        position: SessionPosition,
    ) -> anyhow::Result<()> {
        if !self.holds_decode_core() {
            return session_state::rewind_to(&mut HostedSessions(self), session_id, position);
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            return session_state::rewind_to(&mut NativeSessions(self), session_id, position);
        }
        self.require_ort_backend("session rewind")?;
        session_state::rewind_to(&mut OrtSessions(self), session_id, position)
    }

    /// Reset a persistent session, freeing its current state while keeping the id usable.
    pub fn reset_session(&mut self, session_id: SessionId) -> anyhow::Result<()> {
        // Resetting is the same promise for every package: the id stays usable
        // and everything the conversation accumulated is gone. For an
        // interpreted package that is exactly its session-scoped cells, so the
        // lease is dropped and the token count returns to zero.
        if !self.holds_decode_core() {
            return session_state::reset(&mut HostedSessions(self), session_id);
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            return session_state::reset(&mut NativeSessions(self), session_id);
        }
        self.require_ort_backend("persistent sessions")?;
        session_state::reset(&mut OrtSessions(self), session_id)
    }

    pub(crate) fn new_target_decode_state(&self) -> anyhow::Result<DecodeState> {
        let session = self
            .session
            .as_ref()
            .context("ORT decoder session is unavailable")?;
        // Bind ports from explicit metadata or unambiguous tensor shapes.
        let io = self.metadata.decoder_io();
        let fixed_state_budget_bytes = self.governor().snapshot().resolved_limits.host_ram_bytes;
        if matches!(
            &self.speculative_mode,
            SpeculativeMode::Mtp(_) | SpeculativeMode::Eagle3(_)
        ) {
            DecodeState::new_with_io_positions_and_state_budget(
                session.as_ref(),
                io,
                None,
                fixed_state_budget_bytes,
            )
        } else {
            DecodeState::new_for_path_with_io_positions_and_state_budget(
                session,
                &self.decode_path,
                io,
                None,
                fixed_state_budget_bytes,
            )
        }
    }

    /// Close a persistent session and free its associated state.
    pub fn close_session(&mut self, session_id: SessionId) -> anyhow::Result<()> {
        if !self.holds_decode_core() {
            return session_state::close(&mut HostedSessions(self), session_id);
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            return session_state::close(&mut NativeSessions(self), session_id);
        }
        self.require_ort_backend("persistent sessions")?;
        session_state::close(&mut OrtSessions(self), session_id)
    }

    /// Logical token count, as reported by [`Self::session_position`].
    pub fn session_token_count(&self, session_id: SessionId) -> anyhow::Result<usize> {
        self.session_position(session_id).map(SessionPosition::get)
    }

    /// Whether the loaded package continues a conversation by putting it in
    /// front of the next turn's prompt.
    ///
    /// This answers only whether the authored workflow explicitly prepends a
    /// token conversation. It is **false** for everything else:
    ///
    /// * a **decode core** keeps its conversation in KV, which the request does
    ///   not carry and the prefill does not repeat;
    /// * a **loop-carried** or **group-held** lease is handed back inside the
    ///   graph, so the tokens it stands for live in a cache the package bounds
    ///   itself rather than in front of a prompt;
    /// * a package with no session state has no conversation at all.
    ///
    /// Answered from the shared classifier, never from "does this session hold
    /// state": those are different questions with the same shape.
    pub fn prepends_session_conversation(&self) -> bool {
        if self.holds_decode_core() {
            return false;
        }
        self.workflow.prepends_session_conversation()
    }

    /// What this session contributes ahead of the next prompt.
    ///
    /// ORT decode-core sessions append a turn to their retained sequence, so
    /// that sequence is attended but served from KV rather than re-prefilled.
    /// Native decode-core sessions replace their cached prefix with the
    /// incoming prompt, so their retained tokens contribute neither value.
    /// Prompt continuation contributes both; graph-carried state contributes
    /// neither because the package bounds that cache itself.
    pub fn session_prefill_carry(
        &self,
        session_id: SessionId,
    ) -> anyhow::Result<SessionPrefillCarry> {
        if self.holds_decode_core() {
            let retained = self.session_token_count(session_id)?;
            #[cfg(feature = "native-backend")]
            if self.decode_backend == EngineDecodeBackend::Native {
                return Ok(SessionPrefillCarry::default());
            }
            return Ok(SessionPrefillCarry {
                attended: retained,
                reprefilled: 0,
            });
        }
        anyhow::ensure!(
            self.workflow_sessions.contains_key(&session_id),
            "session {session_id} not found"
        );
        let prepended = self
            .workflow
            .session_prepended_prompt_len(&session_id.to_string());
        Ok(SessionPrefillCarry {
            attended: prepended,
            reprefilled: prepended,
        })
    }

    /// The tokens a session's conversation holds, oldest first.
    ///
    /// `None` when the package carries its conversation somewhere a token list
    /// cannot describe — a decode core's KV sequence, or a workflow whose
    /// session state is not a declared prompt continuation. A caller reads this
    /// to see what a session has heard without keeping a second copy of it,
    /// which is the copy that drifts.
    pub fn session_conversation(
        &self,
        session_id: SessionId,
    ) -> anyhow::Result<Option<Vec<TokenId>>> {
        if self.holds_decode_core() {
            return Ok(None);
        }
        anyhow::ensure!(
            self.workflow_sessions.contains_key(&session_id),
            "session {session_id} not found"
        );
        self.workflow
            .session_conversation(&session_id.to_string())
            .map(|conversation| {
                conversation
                    .into_iter()
                    .map(|token| {
                        TokenId::try_from(token)
                            .context("a conversation token id does not fit the token type")
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
            })
            .transpose()
    }

    /// Initial explicit file registrations and their configured signed scales.
    pub fn startup_adapter_selection(&self) -> Option<&crate::pipeline::AdapterSelection> {
        #[cfg(feature = "native-backend")]
        if let Some(adapters) = &self.native_adapters {
            return adapters.startup_selection();
        }
        None
    }

    /// Adapter service actually admitted by the workflow executor.
    pub fn adapter_service(&self) -> Option<&onnx_genai_metadata::AdapterServiceContract> {
        #[cfg(feature = "native-backend")]
        if let Some(adapters) = &self.native_adapters {
            return Some(adapters.service());
        }
        if self.holds_decode_core() {
            None
        } else {
            self.workflow.adapter_service()
        }
    }

    /// Adapter service admitted specifically for the declared embedding workflow.
    pub fn embedding_adapter_service(
        &self,
    ) -> anyhow::Result<Option<&onnx_genai_metadata::AdapterServiceContract>> {
        Ok(
            onnx_genai_metadata::task_profiles::embedding_contract(self.metadata())?
                .and_then(|_| self.workflow.adapter_service()),
        )
    }

    /// Whether named adapter requests can reconstruct every dependent tensor.
    pub fn supports_adapter_sessions(&self) -> bool {
        #[cfg(feature = "native-backend")]
        if self.native_adapters.is_some() {
            return true;
        }
        self.adapter_service().is_none() || self.workflow.supports_adapter_sessions()
    }

    pub(crate) fn validate_adapter_request(&self, options: &GenerateOptions) -> anyhow::Result<()> {
        if let Some(ticket) = &options.execution_ticket {
            ticket.start()?;
        }
        if let Some(selection) = &options.adapter_selection {
            anyhow::ensure!(
                self.adapter_service().is_some() || selection.rows.iter().all(Vec::is_empty),
                "this executor has no admitted adapter service; select a package with an adapter-aware workflow or omit adapter_selection"
            );
        }
        Ok(())
    }

    /// Get the loaded metadata.
    pub fn metadata(&self) -> &InferenceMetadata {
        &self.metadata
    }

    /// Validated `onnx_runtime.*` hints consumed while loading the model.
    pub fn metadata_hints(&self) -> &MetadataHints {
        &self.metadata_hints
    }

    /// Resolved decoder execution backend.
    pub fn decode_backend(&self) -> EngineDecodeBackend {
        self.decode_backend
    }

    /// Execution-provider placement reported by the loaded ORT session.
    ///
    /// This is intentionally read from the live session instead of reconstructing
    /// it from requested settings, so explicit CPU fallbacks and skipped
    /// providers are visible to status/profile output.
    pub fn execution_provider_status(&self) -> String {
        // Reported by whoever owns the sessions: the decode core when it holds
        // the package's one graph, the interpreter's components otherwise.
        match self.session.as_deref() {
            Some(session) => session.execution_provider_status().summary(),
            None => self.workflow.execution_provider_status(),
        }
    }
    /// Latest native activation-memory planner measurement, if the current
    /// backend is native and has executed far enough to resolve concrete shapes.
    ///
    /// Returns `None` unless the planner is switched on, which it is not by
    /// default: set `NXRT_ACTIVATION_MEMORY_PLAN=1` (or
    /// `NXRT_EXEC_PHASE_PROFILE=1`) first. Being native and having executed is
    /// necessary but not sufficient.
    pub fn activation_memory_plan_stats(&self) -> Option<crate::ActivationMemoryPlanSummary> {
        #[cfg(feature = "native-backend")]
        {
            self.native_session
                .as_ref()
                .and_then(crate::native_decode::NativeDecodeSession::activation_memory_plan_stats)
        }
        #[cfg(not(feature = "native-backend"))]
        {
            None
        }
    }

    /// Process-global CUDA VMM arena counters, when this build has the native
    /// CUDA execution provider.
    ///
    /// `None` means the build cannot have an arena. All-zero means no native
    /// CUDA session has initialized the always-on arena in this process yet,
    /// and is distinguishable from an initialized arena that never committed
    /// anything (`reserved_bytes > 0, commits == 0`), which is the bug #659 hid
    /// behind a log line for an entire release.
    pub fn vmm_arena_stats(&self) -> Option<crate::VmmArenaStats> {
        #[cfg(feature = "native-cuda")]
        {
            let stats = onnx_runtime_cuda_memory::vmm_allocator::global_vmm_stats();
            Some(crate::VmmArenaStats {
                commits: stats.commits,
                releases: stats.releases,
                committed_bytes: stats.committed_bytes,
                reserved_bytes: stats.reserved_bytes,
                peak_committed_bytes: stats.peak_committed_bytes,
                allocations: stats.allocations,
                ref_underflows: stats.ref_underflows,
                byte_underflows: stats.byte_underflows,
                unaccounted_committed_bytes: stats.unaccounted_committed_bytes,
            })
        }
        #[cfg(not(feature = "native-cuda"))]
        {
            None
        }
    }

    /// Auto-detected fill-in-the-middle configuration, if the tokenizer declares one.
    pub fn fim_config(&self) -> Option<&FimConfig> {
        self.fim_config.as_ref()
    }

    fn fim_options(
        &self,
        fim_config: &FimConfig,
        mut options: GenerateOptions,
    ) -> anyhow::Result<GenerateOptions> {
        self.apply_eos_defaults(&mut options)?;
        for (role, token) in [
            ("prefix_token", fim_config.prefix_token.as_str()),
            ("middle_token", fim_config.middle_token.as_str()),
            ("suffix_token", fim_config.suffix_token.as_str()),
        ]
        .into_iter()
        .chain(
            fim_config
                .additional_stop_tokens
                .iter()
                .map(|token| ("additional_stop_tokens", token.as_str())),
        ) {
            let token_id = self.tokenizer.as_ref().and_then(|tokenizer| tokenizer.token_id(token)).with_context(|| format!("FimConfig.{role} {token:?} is absent from the active tokenizer; register this exact token or repair the declared FIM configuration"))?;
            push_unique_stop_sequence(
                &mut options.stop_sequences,
                StopSequence::Tokens(vec![token_id]),
            );
        }
        Ok(options)
    }

    pub(super) fn max_context_for_request(&self, options: &GenerateOptions) -> Option<usize> {
        let declared = options.effective_context_limit(
            self.metadata
                .model
                .as_ref()
                .and_then(|model| model.max_sequence_length),
            self.decode_path_max_len(),
        );
        match (declared, self.context_limit) {
            (Some(limit), Some(cap)) => Some(limit.min(cap.get())),
            (limit, None) => limit,
            (None, Some(cap)) => Some(cap.get()),
        }
    }

    fn decode_path_max_len(&self) -> Option<usize> {
        match self.decode_path {
            ModelDecodePath::StaticCache { max_len } => Some(max_len),
            ModelDecodePath::PastPresent {
                shared_buffer: true,
                max_len,
                ..
            } => max_len,
            ModelDecodePath::PastPresent { .. } | ModelDecodePath::Generic => None,
        }
    }

    /// Tokenize `text` with the model's own tokenizer.
    ///
    /// This is the public tokenization seam used by higher-level pipelines to
    /// convert prompt text into token ids (e.g. to compute prompt length or
    /// `max_length`, or to feed [`Engine::embed`] and the generation APIs). It
    /// uses the same tokenizer path as the engine's internal prompt handling.
    pub fn tokenize(&self, text: &str) -> anyhow::Result<Vec<TokenId>> {
        // Whoever owns the package's tokenizer answers. The decode core opens
        // one when it holds the package's graph; a package whose components the
        // interpreter invokes keeps its tokenizer with those components.
        let Some(tokenizer) = self.tokenizer.as_ref() else {
            return self.workflow.tokenize(text);
        };
        tokenizer.encode(text).map_err(|e| {
            anyhow::anyhow!(
                "failed to tokenize input text with the model's tokenizer: {e}; \
                 verify the model directory contains a valid tokenizer.json"
            )
        })
    }

    fn tokenize_prompt(&self, prompt: &GeneratePrompt) -> anyhow::Result<Vec<TokenId>> {
        match prompt {
            GeneratePrompt::TokenIds(tokens) => Ok(tokens.clone()),
            GeneratePrompt::TokenRows(_) => {
                anyhow::bail!("multi-row prompts are supported only by workflow pipelines")
            }
            GeneratePrompt::Text(text) => self
                .require_tokenizer()?
                .encode(text)
                .map_err(|e| anyhow::anyhow!("Failed to tokenize prompt: {e}")),
        }
    }

    fn prefix_reuse_permitted(&self) -> bool {
        self.metadata.decoder_io().is_none_or(|io| {
            io.state_groups
                .iter()
                .all(|group| group.reuse.prefix_reusable)
        })
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn require_nonresident_decoder(&self, operation: &str) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self
                .native_session
                .as_ref()
                .is_some_and(|decoder| decoder.has_resident_plan()),
            "trusted Device decoder does not support {operation}; use buffered named-session generation"
        );
        Ok(())
    }

    // Called only after DecoderTurnParticipant captures both decoder participants.
    fn prepare_full_session_prompt(
        &mut self,
        session_id: SessionId,
        state: &mut EngineSession,
        prompt: &[TokenId],
    ) -> anyhow::Result<usize> {
        let common = crate::kv_bridge::common_prefix_len(&state.tokens, prompt);
        if !state.tokens.is_empty() && self.ort_session_has_recurrent_state() {
            // Matching the live materialized prefix is continuation, not replay.
            // Preserve non-addressable state and feed exactly the remaining
            // pending token/new suffix, just as Append would.
            let consumed = if state.decode_state.use_kv {
                state.kv_token_count
            } else {
                state.tokens.len()
            };
            anyhow::ensure!(
                common >= consumed && (!state.decode_state.use_kv || prompt.len() > consumed),
                "Full session prompt diverges before this decoder's live recurrent position {consumed}; use Append or start a fresh session because recurrent state cannot be rewound"
            );
            state.tokens.truncate(consumed);
            return self.prepare_session_prefix(session_id, state, &prompt[consumed..]);
        }
        let materialized = if state.decode_state.has_runner() {
            state.decode_state.runner_len()
        } else {
            state.kv_token_count
        };
        // Keep one input token to obtain the next logits even on an exact hit.
        let keep = common.min(materialized).min(prompt.len().saturating_sub(1));
        let request = RewindRequest::new(keep, RewindRunnerPolicy::AllowRunnerRewind);
        validate_target_state_rewind_to_len(self.kv_model.as_ref(), &self.kv_cache, session_id, state, request)
            .context("Full session prompt cannot reuse this decoder state; select a decoder with declared rewind support")?;
        let draft_keep = state.draft.as_ref().map(|draft| {
            crate::kv_bridge::common_prefix_len(&draft.tokens, prompt)
                .min(draft.kv_token_count)
                .min(keep)
        });
        if let (Some(model), Some(draft), Some(len)) = (&self.draft, &state.draft, draft_keep) {
            validate_draft_state_rewind_to_len(
                model,
                draft,
                RewindRequest::new(len, RewindRunnerPolicy::AllowRunnerRewind),
            )?;
        }
        rewind_target_state_to_len(
            self.session.as_deref().context(MISSING_ORT_SESSION)?,
            self.kv_model.as_ref(),
            &mut self.kv_cache,
            session_id,
            state,
            request,
        )?;
        if let (Some(model), Some(draft), Some(len)) =
            (&mut self.draft, &mut state.draft, draft_keep)
        {
            rewind_draft_state_to_len(
                model,
                draft,
                RewindRequest::new(len, RewindRunnerPolicy::AllowRunnerRewind),
            )?;
        }
        self.prepare_session_prefix(session_id, state, &prompt[keep..])
    }

    fn prepare_session_prefix(
        &mut self,
        session_id: SessionId,
        state: &mut EngineSession,
        prompt_tokens: &[TokenId],
    ) -> anyhow::Result<usize> {
        let _phase = crate::execution_metrics::prompt_if_unclassified();
        if self.connector.is_active() {
            self.connector.reset_stats();
        }
        let same_session_hit_len = if state.decode_state.has_runner() {
            state.decode_state.runner_len().min(state.tokens.len())
        } else if state.decode_state.use_kv {
            state.kv_token_count.min(state.tokens.len())
        } else {
            0
        };
        let started_empty = state.tokens.is_empty();
        let mut loaded_prompt_prefix = 0;
        let mut cross_session_hit_len = 0;

        if started_empty
            && self.prefix_reuse_permitted()
            && state.decode_state.runner_supports_kv_handoff()
        {
            if let Some((matched, snapshot)) = self
                .prefix_cache
                .lookup_snapshot::<OrtPrefixSnapshot>(prompt_tokens)
            {
                let materialized = matched.min(prompt_tokens.len().saturating_sub(1));
                if materialized > 0
                    && let Ok(_staging) = onnx_runtime_memory_governor::MemoryGovernor::reserve(
                        self.governor.memory(),
                        onnx_runtime_memory_api::Tier::Host,
                        snapshot._lease.bytes().checked_mul(2).context("ORT prefix restore staging size overflows")?,
                        Holder::OrtPrefixSnapshot.role(),
                        Holder::OrtPrefixSnapshot.id(),
                    ).inspect_err(|error| tracing::debug!(%error, materialized, "portable KV prefix restore lacks host staging budget; recomputing the complete prompt"))
                {
                    let kv = snapshot
                        .tensors
                        .iter()
                        .map(|tensor| {
                            Ok((
                                tensor.name.clone(),
                                onnx_genai_model_io::Value::from_raw_bytes(
                                    tensor.bytes.clone(),
                                    &tensor.shape,
                                    tensor.dtype,
                                )?,
                            ))
                        })
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    state.decode_state.import_runner_kv(snapshot.length, kv)?;
                    state.decode_state.rewind_runner(materialized)?;
                    self.kv_cache.append(session_id, materialized)?;
                    state.kv_token_count = materialized;
                    state
                        .tokens
                        .extend_from_slice(&prompt_tokens[..materialized]);
                    loaded_prompt_prefix = materialized;
                    cross_session_hit_len = materialized;
                }
            }
        } else if started_empty
            && self.prefix_reuse_permitted()
            && !state.decode_state.has_runner()
            && !state.decode_state.is_windowed()
            && state.decode_state.use_kv
            && self.kv_model.is_some()
            && self.kv_cache.page_table.tensor_config.is_some()
            && !self.ort_session_has_recurrent_state()
        {
            let matched = self
                .prefix_cache
                .lookup_shared(prompt_tokens, &mut self.kv_cache.page_table);
            if matched.matched_tokens > 0 {
                cross_session_hit_len = matched.matched_tokens;
                let materialized_len = if matched.matched_tokens == prompt_tokens.len() {
                    matched.matched_tokens.saturating_sub(1)
                } else {
                    matched.matched_tokens
                };
                let page_ids = matched
                    .page_ids
                    .iter()
                    .copied()
                    .take(materialized_len.div_ceil(self.kv_cache.page_table.page_size))
                    .collect::<Vec<_>>();
                for &page_id in &page_ids {
                    self.kv_cache.page_table.retain(page_id);
                }
                self.prefix_cache.release_shared(
                    prompt_tokens,
                    matched.matched_tokens,
                    &mut self.kv_cache.page_table,
                );
                if materialized_len > 0 {
                    attach_pages_to_sequence(
                        &mut self.kv_cache,
                        session_id,
                        &page_ids,
                        materialized_len,
                    )?;
                    let materialized = self
                        .kv_cache
                        .materialize_sequence(session_id)
                        .map_err(|e| anyhow::anyhow!("Failed to materialize prefix KV: {e}"))?;
                    load_materialized_past(
                        self.ort_session()?,
                        self.kv_model.as_ref().expect("checked above"),
                        &mut state.decode_state,
                        &materialized,
                    )?;
                    state.kv_token_count = materialized_len;
                    state
                        .tokens
                        .extend_from_slice(&prompt_tokens[..materialized_len]);
                    loaded_prompt_prefix = materialized_len;
                }
            }
        }

        if started_empty {
            state
                .tokens
                .extend_from_slice(&prompt_tokens[loaded_prompt_prefix..]);
        } else {
            state.tokens.extend_from_slice(prompt_tokens);
        }
        let in_process_hit = same_session_hit_len.max(cross_session_hit_len);

        // K4: consult the external connector for prefix reuse *beyond* the
        // in-process hit. When the active decode path can accept an owned-KV
        // handoff (a ZeroCopyRebind `PastPresent` runner with f32 KV) and the
        // session started empty, fetch the real KV bytes for the contiguous hit
        // chunks and inject them into the runner so prefill genuinely skips
        // those tokens. Because the chunk key is prefix-dependent, an equal key
        // guarantees an identical prefix, so injecting fetched KV at the same
        // absolute positions is byte-exact — proven token-identical by the gold
        // integration test. If injection is not possible we fall back to the
        // reporting-only `lookup_extension`, never claiming a hit we can't serve.
        if self.connector.is_active() && self.prefix_reuse_permitted() {
            let injected =
                self.try_connector_kv_injection(session_id, state, prompt_tokens, in_process_hit)?;
            if let Some(total) = injected {
                return Ok(in_process_hit.max(total));
            }
            let _ = self
                .connector
                .lookup_extension(session_id, prompt_tokens, in_process_hit);
        }
        Ok(in_process_hit)
    }

    /// Try to materialize cross-session KV from the connector into the decode
    /// runner, genuinely shortening prefill. Returns `Some(total_len)` (the KV
    /// token count now resident in the runner) when injection happened, else
    /// `None` (caller falls back to reporting-only lookup).
    ///
    /// Only runs for a freshly started session on a ZeroCopyRebind `PastPresent`
    /// runner whose KV is f32. `import_kv` *replaces* the runner KV, so the
    /// boundary must be the current `kv_token_count` (0 for a fresh session).
    /// At least one prompt token is always left un-injected so decode has an
    /// input to feed.
    fn try_connector_kv_injection(
        &mut self,
        session_id: SessionId,
        state: &mut EngineSession,
        prompt_tokens: &[TokenId],
        in_process_hit: usize,
    ) -> anyhow::Result<Option<usize>> {
        if !state.decode_state.has_runner()
            || !state.decode_state.runner_supports_kv_handoff()
            || state.kv_token_count != 0
            || in_process_hit != 0
        {
            return Ok(None);
        }
        // Scope the immutable `kv_model` borrow so it does not overlap the
        // `&mut self.connector` fetch below.
        let past_is_f32 = match self.kv_model.as_ref() {
            Some(kv_model) => kv_model_past_is_f32(self.ort_session()?, kv_model),
            None => false,
        };
        if !past_is_f32 {
            return Ok(None);
        }

        let boundary = 0usize;
        // Leave at least one prompt token to feed the decoder: cap the fetch to
        // `prompt_len - 1` tokens so `fetched_tokens` equals what we inject.
        let max_tokens = prompt_tokens.len().saturating_sub(1);
        let outcome = self.connector.fetch_extension(
            session_id,
            prompt_tokens,
            boundary,
            max_tokens,
            Device::Cpu,
        );
        if outcome.fetched_tokens == 0 {
            return Ok(None);
        }

        let mut chunks = outcome.chunks;
        let mut total: usize = boundary + chunks.iter().map(|c| c.num_tokens).sum::<usize>();
        // Safety net: the `max_tokens` cap already guarantees `total <
        // prompt_len`, but drop trailing chunks if any invariant slipped.
        while total >= prompt_tokens.len() {
            match chunks.pop() {
                Some(dropped) => total -= dropped.num_tokens,
                None => return Ok(None),
            }
        }
        if chunks.is_empty() || total == 0 {
            return Ok(None);
        }

        let placed: Vec<PlacedPayload<'_>> = chunks
            .iter()
            .map(|chunk| PlacedPayload {
                relative_start: chunk.start - boundary,
                payload: &chunk.payload,
            })
            .collect();
        let kv_model = self.kv_model.as_ref().expect("checked present above");
        let kv = past_kv_from_payloads(self.ort_session()?, kv_model, &placed, total)?;
        state.decode_state.import_runner_kv(total, kv)?;
        state.kv_token_count = total;
        Ok(Some(total))
    }

    fn prepare_active_generate(
        &mut self,
        request: PrioritizedGenerateRequest,
    ) -> anyhow::Result<ActiveGenerate> {
        request.request.options.validate()?;
        self.admit_stateful_ngram_request(&request.request.options)?;
        let mut options = request.request.options.clone();
        self.apply_eos_defaults(&mut options)?;
        let prompt_tokens = self.tokenize_prompt(&request.request.prompt)?;
        if prompt_tokens.is_empty() {
            anyhow::bail!("prompt must contain at least one token");
        }
        if !self.sessions.contains_key(&request.session_id) {
            anyhow::bail!("session {} not found", request.session_id);
        }
        if self.should_use_speculative(&options) {
            return Err(crate::pipeline::PerTokenCursorIneligible::new(
                "this valid request selects speculative proposal and verification, which cannot \
                 suspend at the prioritized cursor's one-target-token boundary",
            )
            .into());
        }

        let prompt_positions = match options.session_prompt_mode {
            crate::SessionPromptMode::Full => prompt_tokens.len(),
            crate::SessionPromptMode::Append => self.sessions[&request.session_id]
                .tokens
                .len()
                .checked_add(prompt_tokens.len())
                .context("Append session prompt token count overflows")?,
        };
        self.apply_generation_context_limit(prompt_positions, &mut options)?;
        let max_context = self.max_context_for_request(&options);
        let chain = self.build_governed_processor_chain(
            &mut options,
            false,
            crate::text_execution::TextExecutionDemand::IfProjected,
            &ToolCallPolicy::Disabled,
        )?;
        crate::pipeline::WorkflowGenerationCursor::validate_per_token_capability(&self.workflow)?;
        let mut state = self
            .sessions
            .remove(&request.session_id)
            .with_context(|| format!("session {} not found", request.session_id))?;
        let mut turn = match DecoderTurnParticipant::admit(
            self.workflow.next_turn_transaction_id(),
            &mut state,
            self.last_speculative_stats,
            self.connector.stats().clone(),
        ) {
            Ok(turn) => turn,
            Err(error) => {
                self.sessions.insert(request.session_id, state);
                return Err(error);
            }
        };
        let prepared = (|| -> anyhow::Result<_> {
            let prefix_cache_hit_len = if options.session_prompt_mode
                == crate::SessionPromptMode::Full
            {
                turn.protect_full_prompt(self, request.session_id, &mut state, &prompt_tokens)?;
                self.prepare_full_session_prompt(request.session_id, &mut state, &prompt_tokens)?
            } else if options.cold_start && state.tokens.is_empty() {
                if self.connector.is_active() {
                    self.connector.reset_stats();
                }
                state.tokens.extend_from_slice(&prompt_tokens);
                0
            } else {
                self.prepare_session_prefix(request.session_id, &mut state, &prompt_tokens)?
            };
            let mut loop_state = DecodeLoopState::new(
                prefix_cache_hit_len,
                options.seed,
                options.top_logprobs,
                chain.allocation_scope().clone(),
            );
            let (cursor, setup_finish) = {
                let tokenizer = self
                    .tokenizer
                    .as_ref()
                    .context("this package declares no tokenizer, so it cannot decode text")?;
                let mut backend = SessionDecodeLoopBackend {
                    session: self
                        .session
                        .as_deref()
                        .ok_or_else(|| anyhow::anyhow!(MISSING_ORT_SESSION))?,
                    kv_model: self.kv_model.as_ref(),
                    kv_cache: &mut self.kv_cache,
                    scheduler: &mut self.scheduler,
                    session_id: request.session_id,
                    state: &mut state,
                };
                let mut host = crate::pipeline::generation::GenerationNodeHost::new(
                    &mut backend,
                    &mut loop_state,
                    &crate::pipeline::generation::GenerationRequest {
                        control: None,
                        options: &options,
                        chain: &chain,
                        tokenizer,
                        max_context,
                    },
                    None,
                );
                let cursor = {
                    let mut host_ref: Option<&mut dyn crate::pipeline::WorkflowNodeHost> =
                        Some(&mut host);
                    crate::pipeline::WorkflowGenerationCursor::start(
                        &self.workflow,
                        crate::pipeline::PipelineGenerateRequest::new(GenerateRequest {
                            prompt: crate::GeneratePrompt::TokenIds(prompt_tokens.clone()),
                            options: options.clone(),
                        }),
                        crate::pipeline::generation::DECODE_CORE_CONTRACTS,
                        &mut host_ref,
                    )?
                };
                anyhow::ensure!(
                    host.can_suspend(),
                    "authored loop setup leaves a decoder result pending for a later policy node; \
                     the prioritized per-token optimization cannot suspend at that boundary, so \
                     execute this package through the generic generation path"
                );
                (cursor, host.reached_finish())
            };
            Ok((cursor, setup_finish, prefix_cache_hit_len, loop_state))
        })();
        let (cursor, setup_finish, prefix_cache_hit_len, loop_state) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                let rollback = turn.abort(
                    self,
                    request.session_id,
                    &mut state,
                    crate::pipeline::TurnAbortReason::ExecutionFailure,
                );
                self.sessions.insert(request.session_id, state);
                return match rollback {
                    Ok(_) => Err(error),
                    Err(rollback) => Err(error.context(format!(
                        "atomic prioritized-turn preparation failed and its baseline restoration \
                         also failed: {rollback:#}"
                    ))),
                };
            }
        };
        self.scheduler.enqueue_generate_request(
            request.session_id,
            prompt_tokens.len(),
            options.max_new_tokens,
            request.priority,
        );
        Ok(ActiveGenerate {
            clock: loop_state.clock,
            cursor,
            turn,
            session_id: request.session_id,
            state,
            options,
            chain,
            max_context,
            prompt_len: prompt_tokens.len(),
            prefix_cache_hit_len,
            generated_tokens: loop_state.generated_tokens,
            generated_text: loop_state.generated_text,
            text_decoder: loop_state.text_decoder,
            publication: loop_state.publication,
            logprobs: loop_state.logprobs,
            budget_cap: None,
            step: loop_state.step,
            rng: loop_state.rng,
            setup_finish,
        })
    }

    fn step_active_generate(
        &mut self,
        active: &mut ActiveGenerate,
    ) -> anyhow::Result<Option<GenerateResult>> {
        let mut loop_state = DecodeLoopState {
            allocation_scope: active.chain.allocation_scope().clone(),
            clock: active.clock.clone(),
            generated_tokens: std::mem::take(&mut active.generated_tokens),
            generated_text: std::mem::take(&mut active.generated_text),
            text_decoder: std::mem::take(&mut active.text_decoder),
            publication: std::mem::take(&mut active.publication),
            logprobs: active.logprobs.take(),
            step: active.step,
            prefix_cache_hit_len: active.prefix_cache_hit_len,
            rng: std::mem::replace(&mut active.rng, SamplingRng::new(Some(0))),
            custom_sampler: None,
        };
        let step_result = if let Some(finish_reason) = active.setup_finish.take() {
            let tokenizer = self
                .tokenizer
                .as_ref()
                .context("this package declares no tokenizer, so it cannot decode text")?;

            Some(crate::decode_loop::finish_result(
                tokenizer,
                &loop_state.generated_tokens,
                finish_reason,
                loop_state.prefix_cache_hit_len,
                loop_state.logprobs.as_deref(),
                &active.options,
                crate::publication_decoder::PublicationContext::from_chain(&active.chain),
            )?)
        } else {
            // Borrowed before the disjoint mutable borrows the backend takes.
            let tokenizer = self
                .tokenizer
                .as_ref()
                .context("this package declares no tokenizer, so it cannot decode text")?;
            let runtime = &*self.workflow;
            let cursor = &mut active.cursor;
            let mut backend = SessionDecodeLoopBackend {
                session: self
                    .session
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!(MISSING_ORT_SESSION))?,
                kv_model: self.kv_model.as_ref(),
                kv_cache: &mut self.kv_cache,
                scheduler: &mut self.scheduler,
                session_id: active.session_id,
                state: &mut active.state,
            };
            // One iteration of the *declared* loop, advanced through the same
            // interpreter method the run-to-completion path drives in a `for`.
            // The scheduler owns which request runs next; the workflow owns
            // what one step of that request is.
            let mut host = crate::pipeline::generation::GenerationNodeHost::new(
                &mut backend,
                &mut loop_state,
                &crate::pipeline::generation::GenerationRequest {
                    control: None,
                    options: &active.options,
                    chain: &active.chain,
                    tokenizer,
                    max_context: active.max_context,
                },
                None,
            );
            let (ran, finish) = {
                let mut host_ref: Option<&mut dyn crate::pipeline::WorkflowNodeHost> =
                    Some(&mut host);
                let ran = cursor.advance(runtime, &mut host_ref)?;
                anyhow::ensure!(
                    host.can_suspend(),
                    "an authored loop iteration leaves a decoder result pending for a later \
                     policy node; the prioritized per-token optimization cannot suspend at that \
                     boundary, so execute this package through the generic generation path"
                );
                (ran, host.reached_finish())
            };
            let finish = match (ran, finish) {
                (_, Some(reason)) => Some(reason),
                // The predicate ended the loop without this iteration running a
                // step, which means the previous one already reported why.
                (false, None) => Some(FinishReason::MaxTokens),
                (true, None) => None,
            };
            match finish {
                Some(finish_reason) => Some(crate::decode_loop::finish_result(
                    tokenizer,
                    &loop_state.generated_tokens,
                    finish_reason,
                    loop_state.prefix_cache_hit_len,
                    loop_state.logprobs.as_deref(),
                    &active.options,
                    crate::publication_decoder::PublicationContext::from_chain(&active.chain),
                )?),
                None => None,
            }
        };
        active.clock = loop_state.clock;
        active.generated_tokens = loop_state.generated_tokens;
        active.generated_text = loop_state.generated_text;
        active.text_decoder = loop_state.text_decoder;
        active.publication = loop_state.publication;
        active.logprobs = loop_state.logprobs;
        active.step = loop_state.step;
        active.rng = loop_state.rng;
        if let Some(mut result) = step_result {
            result.timings = active.clock.snapshot();
            result.budget_cap = active.budget_cap;
            return Ok(Some(result));
        }
        if active.generated_tokens.len() >= active.options.max_new_tokens {
            return self
                .finish_result(
                    &active.generated_tokens,
                    FinishReason::MaxTokens,
                    active.prefix_cache_hit_len,
                    active.logprobs.as_deref(),
                    &active.options,
                )
                .map(|mut result| {
                    result.timings = active.clock.snapshot();
                    result.budget_cap = active.budget_cap;
                    Some(result)
                });
        }

        Ok(None)
    }

    fn finish_active_generate(&mut self, mut active: ActiveGenerate) -> anyhow::Result<usize> {
        let session_id = active.session_id;
        let result = (|| -> anyhow::Result<()> {
            // The workflow's own emit and the tokens this drive committed describe
            // the same generation; if they disagree, one is wrong and nothing
            // outside can tell which.
            crate::pipeline::generation::verify_emitted_tokens(
                &self.workflow,
                &active.cursor,
                &active.generated_tokens,
            )?;
            active.cursor.finish(&self.workflow)?;
            if !exceeded_context_limit(active.state.tokens.len(), active.max_context) {
                self.ensure_generated_kv_current(
                    active.session_id,
                    &mut active.state,
                    active.generated_tokens.len(),
                )?;
            }
            Ok(())
        })();
        let result = match result {
            Ok(()) => {
                let _outcome = active.turn.commit(self)?;
                if !exceeded_context_limit(active.state.tokens.len(), active.max_context)
                    && let Err(error) = self.insert_cached_prefixes(
                        active.session_id,
                        &active.state,
                        active.prompt_len,
                    )
                {
                    tracing::debug!(
                        %error,
                        "committed prioritized turn could not publish optional prefix-cache state"
                    );
                }
                Ok(if self.kv_model.is_some() {
                    active.state.kv_token_count
                } else {
                    0
                })
            }
            Err(error) => match active.turn.abort(
                self,
                session_id,
                &mut active.state,
                crate::pipeline::TurnAbortReason::CommitFailure,
            ) {
                Ok(_outcome) => Err(error),
                Err(rollback) => Err(error.context(format!(
                    "atomic prioritized turn failed during commit and its baseline restoration \
                     also failed: {rollback:#}"
                ))),
            },
        };
        self.sessions.insert(session_id, active.state);
        self.scheduler.complete(active.session_id);
        result
    }

    /// Borrow the ORT decoder session, returning an error instead of aborting
    /// the host when the backend is in an invalid state without a session. The
    /// ORT decode paths structurally guarantee a session is present, so this is
    /// a defensive accessor: a future invalid backend state surfaces as a
    /// recoverable error rather than a process abort.
    fn ort_session(&self) -> anyhow::Result<&Session> {
        self.session
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!(MISSING_ORT_SESSION))
    }

    /// Whether the loaded ORT decoder declares loop-carried recurrent state, in
    /// which case paged / materialized-past prefix reuse must be declined and a
    /// full recompute forced (#701), mirroring the native `has_recurrent_state`
    /// gate (#700). Returns `false` when no ORT session is loaded — the paged
    /// reuse path requires one, so the guard cannot suppress a legitimate reuse.
    fn ort_session_has_recurrent_state(&self) -> bool {
        let Some(session) = self.session.as_deref() else {
            return false;
        };
        let io = self.metadata.decoder_io();
        ort_session_has_recurrent_state(session, io)
    }

    /// Complete the committed sequence's physical KV after generation. This
    /// consumes already-selected output tokens; it is real generation work,
    /// not another prompt evaluation or another token selection.
    fn ensure_generated_kv_current(
        &mut self,
        session_id: SessionId,
        state: &mut EngineSession,
        generated_tokens: usize,
    ) -> anyhow::Result<()> {
        if !state.decode_state.use_kv || state.kv_token_count >= state.tokens.len() {
            return Ok(());
        }
        let prompt_end = state.tokens.len().checked_sub(generated_tokens)
            .context("generation finalization output count exceeds its committed sequence; preserve the prompt/output boundary when committing decoder tokens")?;
        let class = if generated_tokens == 0 {
            crate::execution_metrics::ExecutionClass::Prompt
        } else if state.kv_token_count >= prompt_end {
            crate::execution_metrics::ExecutionClass::Generation
        } else {
            // A single pending physical step would straddle unknown prompt and
            // output provenance. Do not silently classify it as all prompt or
            // all generation while claiming complete metrics.
            crate::execution_metrics::uncovered_operation();
            crate::execution_metrics::ExecutionClass::Unclassified
        };
        let _phase = crate::execution_metrics::phase(class);
        let rate = crate::execution_metrics::rate_step();
        let _binding = rate.enter();
        self.ensure_session_kv_current(session_id, state)
    }

    fn ensure_session_kv_current(
        &mut self,
        session_id: SessionId,
        state: &mut EngineSession,
    ) -> anyhow::Result<()> {
        let _phase = crate::execution_metrics::prompt_if_unclassified();
        while state.decode_state.use_kv && state.kv_token_count < state.tokens.len() {
            let _ = next_session_token_logits(
                self.session
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!(MISSING_ORT_SESSION))?,
                self.kv_model.as_ref(),
                &mut self.kv_cache,
                session_id,
                state,
            )?;
        }
        Ok(())
    }

    /// Extract the runner's freshly computed KV and store each complete resident
    /// chunk in the connector. Best-effort: any gating failure or extraction
    /// error skips storing (never surfaced to inference). See
    /// [`crate::connector_bridge::ConnectorBridge::store_prefix_with`].
    fn store_connector_prefix(&mut self, session_id: SessionId, state: &EngineSession) {
        if !state.decode_state.runner_supports_kv_handoff() {
            return;
        }
        let config = match (self.kv_model.as_ref(), self.session.as_deref()) {
            (Some(kv_model), Some(session)) if kv_model_past_is_f32(session, kv_model) => {
                kv_model.tensor_config
            }
            _ => return,
        };
        let exported = match state.decode_state.export_runner_kv() {
            Ok(exported) => exported,
            Err(error) => {
                tracing::debug!(%error, "runner KV export failed; not storing to connector");
                return;
            }
        };
        let kv_model = self.kv_model.as_ref().expect("checked present above");
        let layers = match exported_layers_from_runner(kv_model, &exported) {
            Ok(layers) => layers,
            Err(error) => {
                tracing::debug!(%error, "collecting exported runner KV failed; not storing");
                return;
            }
        };
        self.connector.store_prefix_with(
            session_id,
            &state.tokens,
            state.kv_token_count,
            |chunk_start, num_tokens| {
                chunk_payload_from_exported(&layers, config, chunk_start, num_tokens)
            },
        );
    }

    fn insert_cached_prefixes(
        &mut self,
        session_id: SessionId,
        state: &EngineSession,
        prompt_len: usize,
    ) -> anyhow::Result<()> {
        if !self.prefix_reuse_permitted() {
            return Ok(());
        }
        // K4: extract the freshly computed KV for each complete resident chunk
        // and push the real bytes to the external connector for future
        // cross-session / cross-node reuse. Only ZeroCopyRebind `PastPresent`
        // runners with f32 KV can hand off owned tensors; other paths skip
        // (store is a no-op for the default `Null` connector regardless).
        if self.connector.is_active() {
            self.store_connector_prefix(session_id, state);
        }
        if state.decode_state.has_runner() || state.decode_state.is_windowed() {
            if state.decode_state.runner_supports_kv_handoff() {
                if prompt_len > 0 && prompt_len <= state.kv_token_count {
                    self.insert_runner_prefix(state, prompt_len)?;
                }
                if state.kv_token_count == state.tokens.len() && state.kv_token_count != prompt_len
                {
                    self.insert_runner_prefix(state, state.kv_token_count)?;
                }
            }
            return Ok(());
        }
        if self.kv_model.is_none() || state.kv_token_count == 0 {
            return Ok(());
        }
        if prompt_len > 0 && prompt_len <= state.kv_token_count {
            self.insert_cached_prefix(session_id, &state.tokens[..prompt_len])?;
        }
        if state.kv_token_count == state.tokens.len() {
            self.insert_cached_prefix(session_id, &state.tokens)?;
        }
        Ok(())
    }

    fn insert_cached_prefix(
        &mut self,
        session_id: SessionId,
        tokens: &[TokenId],
    ) -> anyhow::Result<()> {
        if tokens.is_empty() || self.prefix_cache.lookup(tokens).0 == tokens.len() {
            return Ok(());
        }
        let page_ids = sequence_pages_for_len(&self.kv_cache, session_id, tokens.len())?;
        self.prefix_cache
            .insert_pages(tokens, &page_ids, &mut self.kv_cache.page_table);
        Ok(())
    }

    fn insert_runner_prefix(&mut self, state: &EngineSession, length: usize) -> anyhow::Result<()> {
        let tokens = &state.tokens[..length];
        if self
            .prefix_cache
            .lookup_snapshot::<OrtPrefixSnapshot>(tokens)
            .is_some_and(|(matched, _)| matched == length)
        {
            return Ok(());
        }
        let bytes = state.decode_state.runner_prefix_bytes(length)?;
        let memory = self.governor.memory();
        let reserve = || {
            onnx_runtime_memory_governor::MemoryGovernor::reserve(
                memory,
                onnx_runtime_memory_api::Tier::Host,
                bytes,
                Holder::OrtPrefixSnapshot.role(),
                Holder::OrtPrefixSnapshot.id(),
            )
        };
        let lease = match reserve() {
            Ok(lease) => lease,
            Err(_) if self.prefix_cache.evict_lru_snapshot() => reserve()?,
            Err(error) => return Err(error.into()),
        };
        // Export and compacting/raw-byte copies coexist only during capture.
        let _staging = reserve()?;
        let exported = state.decode_state.export_runner_prefix(length)?;
        let tensors = exported
            .into_iter()
            .map(|(name, value)| {
                Ok(OrtPrefixTensor {
                    name,
                    shape: value.shape().to_vec(),
                    dtype: value.dtype(),
                    bytes: value.to_raw_bytes()?,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        self.prefix_cache.insert_snapshot(
            tokens,
            Arc::new(OrtPrefixSnapshot {
                length,
                tensors,
                _lease: lease,
            }),
        );
        Ok(())
    }

    pub(crate) fn finish_result(
        &self,
        generated_tokens: &[TokenId],
        finish_reason: FinishReason,
        prefix_cache_hit_len: usize,
        logprobs: Option<&[crate::config::TokenLogprob]>,
        options: &GenerateOptions,
    ) -> anyhow::Result<GenerateResult> {
        let scope = self.processor_allocation_scope()?;
        crate::decode_loop::finish_result(
            self.require_tokenizer()?,
            generated_tokens,
            finish_reason,
            prefix_cache_hit_len,
            logprobs,
            options,
            crate::publication_decoder::PublicationContext::scoped(&scope),
        )
    }
}

struct SessionDecodeLoopBackend<'a> {
    session: &'a Session,
    kv_model: Option<&'a KvModelInfo>,
    kv_cache: &'a mut PagedKvCache,
    scheduler: &'a mut Scheduler,
    session_id: SessionId,
    state: &'a mut EngineSession,
}

impl DecodeLoopBackend for SessionDecodeLoopBackend<'_> {
    fn context_len(&self) -> usize {
        self.state.tokens.len()
    }

    fn processor_prompt_tokens(&self) -> &[TokenId] {
        &self.state.tokens
    }

    fn next_logits(&mut self) -> anyhow::Result<crate::LogitsRow> {
        next_session_token_logits(
            self.session,
            self.kv_model,
            self.kv_cache,
            self.session_id,
            self.state,
        )
    }

    fn commit_token(&mut self, token_id: TokenId) -> anyhow::Result<()> {
        self.state.tokens.push(token_id);
        self.scheduler.advance(self.session_id);
        Ok(())
    }

    fn greedy_fastpath_supported(&self) -> bool {
        self.state.decode_state.has_runner() && self.state.decode_state.runner_supports_argmax()
    }

    fn next_token_greedy(&mut self) -> anyhow::Result<TokenId> {
        next_session_token_argmax(
            self.session,
            self.kv_model,
            self.kv_cache,
            self.session_id,
            self.state,
        )?
        .context("greedy fast path unexpectedly returned no token")
    }

    fn sampled_fastpath_supported(&self) -> bool {
        !self.state.sampled_fastpath_failed
            && self.state.decode_state.has_runner()
            && self.state.decode_state.runner_supports_sampled()
    }

    fn next_token_sampled(
        &mut self,
        params: &onnx_genai_ort::DeviceSampleParams,
    ) -> anyhow::Result<Option<TokenId>> {
        next_session_token_sampled(
            self.session,
            self.kv_model,
            self.kv_cache,
            self.session_id,
            self.state,
            params,
        )
    }

    fn sampled_fastpath_failed(&mut self) {
        self.state.sampled_fastpath_failed = true;
    }
}

#[cfg(any(feature = "native-backend", test))]
fn normalize_session_prompt(
    previous: &[TokenId],
    supplied: Vec<TokenId>,
    mode: crate::SessionPromptMode,
) -> anyhow::Result<Vec<TokenId>> {
    if mode == crate::SessionPromptMode::Full {
        return Ok(supplied);
    }
    let size = previous
        .len()
        .checked_add(supplied.len())
        .context("Append session prompt token count overflows; shorten the session or prompt")?;
    let mut full = Vec::new();
    full.try_reserve(size)
        .context("cannot allocate appended session prompt; shorten the session or prompt")?;
    full.extend_from_slice(previous);
    full.extend(supplied);
    Ok(full)
}

// ─── Native session shims and implementation ────────────────────────────────

#[cfg(feature = "native-backend")]
mod native_request;
#[cfg(feature = "native-backend")]
mod native_stream;

#[cfg(feature = "native-backend")]
impl Engine {
    /// Override the native turn's staged-output bound for a dependent-crate
    /// regression test. The `test-output-staging` feature is never enabled by
    /// production feature sets.
    #[cfg(feature = "test-output-staging")]
    #[doc(hidden)]
    pub fn set_native_output_staging_limit_for_test(&mut self, limit: Option<usize>) {
        TEST_NATIVE_OUTPUT_STAGE_LIMIT.with(|stage_limit| stage_limit.set(limit));
    }

    /// Retain the actual closed physical owner before a cold rollback guard
    /// could detach it. Immutable retained capsules share their original lease.
    pub(super) fn retain_active_native_owner(&mut self) -> anyhow::Result<()> {
        let Some(previous) = self.native_active_session else {
            return Ok(());
        };
        let identity = self.native_turn_identity(previous)?;
        let native = self
            .native_session
            .as_mut()
            .context("Native owner retention requires its physical decoder; reload the model")?;
        native.ensure_logical_state(identity)?;
        if let Some(retained) = self
            .native_sessions
            .get(&previous)
            .context("previous Native owner is missing; reset or reload the decoder")?
            .retained_execution
            .as_ref()
        {
            retained.ensure_origin(native.physical_output_origin())?;
            retained
                .proposer()
                .validate(self.native_proposer.as_ref())?;
            return Ok(());
        }
        let bytes = native.snapshot_reservation_bytes()?;
        let required = native.has_semantic_node_state()?
            || super::native_proposer_state::NativeProposerState::requires_owner_retention(
                self.native_proposer.as_ref(),
            )?;
        #[cfg(test)]
        if let Some(hook) = TEST_NATIVE_OWNER_ADMISSION.with(|slot| slot.borrow_mut().take()) {
            hook(bytes)?;
        }
        let lease = match onnx_runtime_memory_governor::MemoryGovernor::reserve(
            self.governor.memory(), onnx_runtime_memory_api::Tier::Host, bytes,
            Holder::NativeSessionSnapshot.role(), Holder::NativeSessionSnapshot.id(),
        ) {
            Ok(lease) => Some(lease),
            Err(onnx_runtime_memory_api::MemoryError::TierExhausted { .. }) if !required => {
                // Ordinary replay already reconstructs this graph's KV. Its
                // retained boundary is advisory; refusing that cache must
                // not turn an otherwise admissible owner switch into an
                // error. Fork preparation still requires an actual capsule.
                None
            }
            Err(error) => return Err(error).context("admit dormant Native owner state before switching conversations; release Host headroom or close an inactive conversation"),
        };
        let retained = if let Some(lease) = lease {
            let snapshot = native.snapshot_past().context(
                "capture the previous Native owner's executable boundary before switching",
            )?;
            let proposer = super::native_proposer_state::NativeProposerState::capture(
                self.native_proposer.as_ref(),
            )?;
            Some(super::model::NativeRetainedExecution::new(
                snapshot,
                proposer,
                Some(lease),
                native.physical_output_origin().clone(),
            ))
        } else {
            None
        };
        self.native_sessions
            .get_mut(&previous)
            .context("previous Native owner is missing; reset or reload the decoder")?
            .retained_execution = retained;
        Ok(())
    }

    /// Resolve retained physical/logical prompt state once, shared by atomic
    /// and streaming generation. This performs no new-token sampling/publication.
    /// Install the destination after turn admission has retained the outgoing
    /// boundary. Do not retry retention here: workspace preparation may have
    /// already changed the physical request conditioning.
    fn prepare_native_semantic_owner(
        &mut self,
        target: NativeSessionTarget,
        identity: crate::native_decode::NativeLogicalStateIdentity,
    ) -> anyhow::Result<Option<bool>> {
        if self.native_active_session == Some(target.id()) {
            return Ok(None);
        }
        if !self
            .native_session
            .as_ref()
            .context("Native owner transfer requires its decoder; reload the model")?
            .supports_past_snapshots()
        {
            return Ok(None);
        }
        let native = self
            .native_session
            .as_mut()
            .context("Native owner transfer requires its decoder; reload the model")?;
        let retained = self
            .native_sessions
            .get(&target.id())
            .context("destination Native owner is missing; create the session before switching")?
            .retained_execution
            .as_ref();
        let initial = if retained.is_none() {
            Some((
                native.capture_initial_node_states()?,
                super::native_proposer_state::NativeProposerState::initial(
                    self.native_proposer.as_ref(),
                )?,
            ))
        } else {
            None
        };
        if let Some((initial, proposer)) = &initial {
            native.validate_node_states(initial)?;
            proposer.validate(self.native_proposer.as_ref())?;
        }
        if let Some(retained) = retained {
            retained.ensure_origin(native.physical_output_origin())?;
            retained
                .proposer()
                .validate(self.native_proposer.as_ref())?;
        }
        native.reset()?;
        native.bind_logical_state(identity)?;
        let reused = if let Some(retained) = retained {
            let reused = native.restore_retained_owner(retained.snapshot())?;
            retained.proposer().restore(self.native_proposer.as_ref())?;
            reused
        } else {
            let (initial, proposer) = initial
                .as_ref()
                .expect("complete initial participant admission precedes writes");
            native.restore_node_states(initial)?;
            proposer.restore(self.native_proposer.as_ref())?;
            false
        };
        self.native_active_session = Some(target.id());
        Ok(Some(reused))
    }

    fn prepare_native_session_prompt(
        &mut self,
        target: NativeSessionTarget,
        identity: crate::native_decode::NativeLogicalStateIdentity,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        control: Option<&crate::pipeline::GenerationControl>,
    ) -> anyhow::Result<NativePreparedSessionPrompt> {
        let retained_owner = self.prepare_native_semantic_owner(target, identity)?;
        self.establish_native_request_conditioning()?;
        let session_id = target.id();
        let cached_request = matches!(target, NativeSessionTarget::CachedRequest(_));
        let mut pending_semantic_snapshot = None;
        let active_matches =
            retained_owner.unwrap_or(self.native_active_session == Some(session_id));
        let semantic_prefix_len = options
            .semantic_prefix_len
            .filter(|&len| len > 0 && len < prompt_tokens.len());
        if !active_matches {
            let native = self
                .native_session
                .as_mut()
                .context("native decoder session is unavailable")?;
            if retained_owner.is_none() {
                native.reset()?;
                native.bind_logical_state(identity)?;
            }
            self.native_active_session = Some(session_id);
        } else {
            self.native_session
                .as_ref()
                .context("native decoder session is unavailable")?
                .ensure_logical_state(identity)?;
        }

        let prefix_len = {
            let state = self
                .native_sessions
                .get(&session_id)
                .with_context(|| format!("session {session_id} not found"))?;
            common_prefix_len(&state.tokens, prompt_tokens)
        };

        // Semantic-prefix caching targets recurrent history. Complete
        // turn snapshots also admit dense host KV, without changing this
        // cache's scope or its recurrent-prefix telemetry.
        let prefix_reuse_permitted = self.prefix_reuse_permitted();
        let supports_past_snapshots = prefix_reuse_permitted
            && self.native_session.as_ref().is_some_and(|native| {
                native.has_recurrent_state() && native.supports_past_snapshots()
            });
        let mut restored_prefix_len = None;
        let mut evaluated_semantic_prefix = None;
        let mut semantic_key = None;
        if !active_matches
            && supports_past_snapshots
            && let Some(boundary) = semantic_prefix_len
        {
            let native = self
                .native_session
                .as_ref()
                .context("Native prefix identity requires the loaded decoder")?;
            let key = native_semantic_prefix_key(native, &prompt_tokens[..boundary]);
            self.native_recurrent_prefix_stats.lookups += 1;
            if let Some((_, snapshot)) = self
                .prefix_cache
                .lookup_snapshot::<NativePrefixSnapshot>(&key)
                .filter(|(matched, _)| *matched == key.len())
            {
                let native = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;
                anyhow::ensure!(
                    snapshot.loaded_identity == native.state_identity
                        && snapshot.snapshot.conditioning_identity()
                            == native.conditioning_identity(),
                    "Native semantic prefix snapshot belongs to another loaded artifact or conditioning source; discard the cache before retrying"
                );
                native.restore_affine_host_snapshot(&snapshot.snapshot, &snapshot.origin)
                    .context("restore an already funded Native semantic prefix; discard the cache if its origin or state is invalid")?;
                self.native_recurrent_prefix_stats.hits += 1;
                self.native_recurrent_prefix_stats.restored_tokens += boundary as u64;
                restored_prefix_len = Some(boundary);
            } else {
                semantic_key = Some((boundary, key));
            }
        }

        if let Some((boundary, key)) = semantic_key {
            if let Some(control) = control {
                control.report_prompt_progress(crate::pipeline::PromptProgress {
                    total: prompt_tokens.len(),
                    cache: 0,
                    processed: 0,
                    elapsed: std::time::Duration::ZERO,
                })?;
            }
            let preparation_started = std::time::Instant::now();
            let snapshot = {
                let native = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;
                let progress_scope =
                    control.map(|control| crate::decode_loop::PrefillProgressScope {
                        total: prompt_tokens.len(),
                        cache: 0,
                        base_processed: 0,
                        base_elapsed: std::time::Duration::ZERO,
                        started: preparation_started,
                        control: control.clone(),
                    });
                native.with_prefill_progress(progress_scope, |native| {
                    native.prefill_prefix(&prompt_tokens[..boundary])
                })?;
                native.snapshot_past()
            };
            match snapshot {
                Ok(snapshot) => {
                    let reservation_bytes = snapshot.reservation_bytes()?;
                    // Borrow the governor field directly, not through
                    // `governor()`: the closure below runs while
                    // `self.prefix_cache` is mutably borrowed, and a
                    // whole-`self` accessor borrow would conflict.
                    let governor_memory = self.governor.memory();
                    let reserve_snapshot = || {
                        onnx_runtime_memory_governor::MemoryGovernor::reserve(
                            governor_memory,
                            onnx_runtime_memory_api::Tier::Host,
                            reservation_bytes,
                            Holder::RecurrentPrefixSnapshot.role(),
                            Holder::RecurrentPrefixSnapshot.id(),
                        )
                    };
                    let lease = match reserve_snapshot() {
                        Ok(lease) => Some(lease),
                        Err(first_error) if self.prefix_cache.evict_lru_snapshot() => {
                            match reserve_snapshot() {
                                Ok(lease) => Some(lease),
                                Err(error) => {
                                    tracing::debug!(
                                        "skipping native recurrent prefix snapshot store; cannot \
                                     reserve {} bytes after evicting an older snapshot: \
                                     {first_error}; retry: {error}",
                                        snapshot.bytes()
                                    );
                                    None
                                }
                            }
                        }
                        Err(error) => {
                            tracing::debug!(
                                "skipping native recurrent prefix snapshot store; cannot reserve \
                             {} bytes: {error}",
                                snapshot.bytes()
                            );
                            None
                        }
                    };
                    if let Some(lease) = lease {
                        let native = self
                            .native_session
                            .as_ref()
                            .context("publish Native prefix only for its loaded decoder")?;
                        pending_semantic_snapshot = Some((
                            key,
                            Arc::new(NativePrefixSnapshot {
                                snapshot,
                                loaded_identity: native.state_identity,
                                origin: Arc::clone(native.physical_output_origin()),
                                _lease: lease,
                            }),
                        ));
                    }
                    restored_prefix_len = Some(boundary);
                    evaluated_semantic_prefix = Some((boundary, preparation_started.elapsed()));
                }
                Err(error) => {
                    tracing::debug!(
                        "skipping native recurrent prefix snapshot store after snapshot failure: \
                     {error:#}"
                    );
                }
            }
        }

        let native = self
            .native_session
            .as_ref()
            .context("native decoder session is unavailable")?;
        let mut resume_from = if let Some(restored) = restored_prefix_len {
            restored
        } else if active_matches {
            prefix_len.min(native.current_len())
        } else {
            0
        };
        if resume_from >= prompt_tokens.len() {
            resume_from = prompt_tokens.len().saturating_sub(1);
        }
        // Reusing an implementation cache obeys the package's prefix
        // policy. A recurrent/record state cannot be reconstructed by
        // slicing an earlier token boundary; re-evaluate the complete
        // prompt instead, under the already admitted turn checkpoint.
        if (cached_request && !prefix_reuse_permitted)
            || (native.has_recurrent_state() && resume_from < native.current_len())
        {
            resume_from = 0;
        }

        Ok(NativePreparedSessionPrompt {
            prefix: match evaluated_semantic_prefix {
                Some((boundary, elapsed)) if boundary == resume_from => {
                    crate::decode_loop::PreparedPrompt::Evaluated {
                        tokens: resume_from,
                        elapsed,
                    }
                }
                _ => crate::decode_loop::PreparedPrompt::Reused {
                    tokens: resume_from,
                },
            },
            semantic_snapshot: pending_semantic_snapshot,
        })
    }

    fn generate_native_in_session_with_callbacks(
        &mut self,
        target: NativeSessionTarget,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        control: Option<&crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        let bindings = self.prepare_native_adapter_bindings(&mut request.options)?;
        self.with_native_parameter_bindings(bindings, |engine| {
            engine.generate_native_in_session_with_callbacks_with_bound_adapters(
                target,
                request,
                tool_call_policy,
                control,
                admission_callback,
                callback,
            )
        })
    }

    fn generate_native_in_session_with_callbacks_with_bound_adapters(
        &mut self,
        target: NativeSessionTarget,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        control: Option<&crate::pipeline::GenerationControl>,
        mut admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.workflow.discard_committed_output_publications();
        let session_id = target.id();
        request.options.validate()?;
        let mut options = request.options;
        self.resolve_native_speculation_options(&mut options);
        reject_native_request_speculation(&options)?;
        self.apply_eos_defaults(&mut options)?;
        let supplied = self.tokenize_prompt(&request.prompt)?;
        let prompt_tokens = match target {
            NativeSessionTarget::Conversation(id) => normalize_session_prompt(
                &self
                    .native_sessions
                    .get(&id)
                    .with_context(|| format!("session {id} not found"))?
                    .tokens,
                supplied,
                options.session_prompt_mode,
            )?,
            NativeSessionTarget::CachedRequest(_) => supplied,
        };
        if prompt_tokens.is_empty() {
            anyhow::bail!("prompt must contain at least one token");
        }
        options.max_context = self.max_context_for_request(&options);
        self.apply_generation_context_limit(prompt_tokens.len(), &mut options)?;
        let chain = self
            .build_governed_processor_chain(
                &mut options,
                false,
                crate::text_execution::TextExecutionDemand::IfProjected,
                &tool_call_policy,
            )?
            .with_channel_delivery(crate::text_publication::ChannelDelivery::CommitOnly);
        let mut tool_observer =
            self.tool_call_observer(&tool_call_policy, &options, chain.text_execution())?;
        let speculation = tool_observer
            .is_none()
            .then(|| native_speculation_plan(&options, &chain))
            .flatten()
            .filter(|_| {
                options.selects_greedily()
                    || self.native_session.as_mut().is_some_and(|native| {
                        native.has_verify_trajectories()
                            && native.batch_verification_is_admitted().unwrap_or(false)
                    })
            });
        let resident_dispatch = self
            .native_session
            .as_ref()
            .is_some_and(|native| native.has_resident_plan());
        anyhow::ensure!(
            !resident_dispatch
                || (speculation.is_none()
                    && options.semantic_prefix_len.is_none()
                    && !options.cold_start),
            "trusted Device decoder does not support speculation, cold starts or semantic prefix snapshots; remove those request options"
        );
        let block_runtime = speculation
            .as_ref()
            .map(|_| {
                self.workflow.iteration_runtime(
                    onnx_genai_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
                )
            })
            .transpose()?;
        if !self.native_sessions.contains_key(&session_id) {
            anyhow::bail!("session {session_id} not found");
        }
        let identity = self.ensure_native_session_dispatchable(session_id)?;
        // Proposer admission is read-only with respect to committed session/KV state.
        // Complete it before admitting any participant that can reset that state.
        let prepared_speculation = match speculation.as_ref().map(|plan| (plan.kind, plan.width)) {
            Some((
                kind @ (NativeSpeculationKind::NgramMap(_) | NativeSpeculationKind::NgramMod(_)),
                width,
            )) => Some(self.prepare_native_ngram_execution(
                kind,
                width,
                identity,
                &prompt_tokens,
                chain.allocation_scope().clone(),
            )?),
            Some((NativeSpeculationKind::Qwen4Mtp, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .mtp()
                    .context("named Qwen4 MTP request has no loaded MTP sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::qwen4_mtp(runner, width))
            }
            Some((NativeSpeculationKind::DFlash2, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .dflash2()
                    .context("named DFlash2 request has no loaded DFlash2 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dflash2(runner, width))
            }
            Some((NativeSpeculationKind::Dmtp, width)) => {
                let pool = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                let mtp = pool.mtp().context("named DMTP request missing loaded MTP sidecar in proposer pool")?;
                let df = pool.dflash2().context("named DMTP request missing loaded DFlash2 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dmtp(mtp, df, width))
            }
            Some((NativeSpeculationKind::GgufEagle3, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .eagle3()
                    .context("named GGUF EAGLE-3 request has no loaded EAGLE-3 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::gguf_eagle3(runner, width))
            }
            Some((NativeSpeculationKind::Eagle,width))=>Some(crate::native_speculative::NativeSpeculativeExecution::eagle(self.native_proposer.as_ref().and_then(NativeProposerModel::as_eagle).context("Native EAGLE request has no independently loaded actual head; configure its EAGLE graph and hidden ports before requesting speculation")?.clone(),width)),
            Some((NativeSpeculationKind::Draft, width)) => Some(crate::native_speculative::NativeSpeculativeExecution::draft(
                self.native_proposer.as_ref().and_then(NativeProposerModel::as_draft).context("Native Draft request has no independently loaded draft_model; configure its actual decoder package before requesting Draft speculation")?.clone(), width,
            )),
            Some((NativeSpeculationKind::Mtp, width)) => Some(self.native_proposer.as_ref().and_then(NativeProposerModel::as_mtp)
                .context("named Native MTP request has no loaded head; enable the package's declared proposer")?
                .native_execution(width)?),
            _ => None,
        };
        if let Some(explicit_mode) = options.speculative_mode.as_ref() {
            let trunk_supports_mtp = self.trunk_supports_qwen4_mtp();
            let trunk_supports_dflash2 = self.trunk_supports_dflash2();
            self.proposer_pool
                .lock()
                .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                .validate_mode(explicit_mode, trunk_supports_mtp, trunk_supports_dflash2)?;
        }
        let next_version = self.next_native_commit_version(session_id)?;
        let scheduled = self.admit_generate_request_with_scheduler(
            session_id,
            prompt_tokens.len(),
            options.max_new_tokens,
            Priority::Normal,
        )?;
        let budget_cap = scheduled.budget_cap.map(generation_budget_cap);
        options.max_new_tokens = scheduled.max_tokens;
        let mut staged_output =
            CommitOnlyTokenStager::new(native_output_stage_limit(options.max_new_tokens));
        let force_fresh_prefill = matches!(
            speculation.as_ref().map(|p| p.kind),
            Some(
                NativeSpeculationKind::Qwen4Mtp
                    | NativeSpeculationKind::DFlash2
                    | NativeSpeculationKind::Dmtp
                    | NativeSpeculationKind::GgufEagle3
            )
        );
        let admitted_turn = if force_fresh_prefill {
            NativeDecoderTurnParticipant::admit_reset(self, target, &prompt_tokens)
        } else {
            NativeDecoderTurnParticipant::admit(self, target, &prompt_tokens)
        };
        let mut turn = match admitted_turn {
            Ok(turn) => turn,
            Err(error) => {
                self.scheduler.complete(session_id);
                return Err(error);
            }
        };

        self.last_speculative_stats = SpeculativeStats::default();
        let workspace = if resident_dispatch {
            Ok(())
        } else {
            let native = self
                .native_session
                .as_mut()
                .context("native decoder session is unavailable")?;
            native.prepare_request_conditioning().and_then(|()| {
                native
                    .prepare_generation_workspace_preserving_state(&prompt_tokens)
                    .map(crate::native_decode::accept_eager_workspace_preparation)
            })
        };
        if let Err(error) = workspace {
            self.scheduler.complete(session_id);
            return match turn.abort(self, crate::pipeline::TurnAbortReason::ExecutionFailure) {
                Ok(_) => Err(error),
                Err(rollback) => Err(error.context(format!(
                    "atomic native decoder turn failed during workspace preparation and its \
                     baseline restoration also failed: {rollback:#}"
                ))),
            };
        }
        if let Some(callback) = admission_callback.as_mut() {
            callback();
        }

        let mut pending_semantic_snapshot = None;
        let result = (|| -> anyhow::Result<NativeBufferedExecution> {
            let mut prepared = if force_fresh_prefill {
                self.prepare_native_semantic_owner(target, identity)?;
                let native = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;
                native.prepare_request_conditioning()?;
                native.reset()?;
                native.bind_logical_state(identity)?;
                self.native_active_session = Some(session_id);
                NativePreparedSessionPrompt {
                    prefix: crate::decode_loop::PreparedPrompt::Reused { tokens: 0 },
                    semantic_snapshot: None,
                }
            } else if let NativeTurnBaseline::Resident { length, .. } = &turn.baseline {
                NativePreparedSessionPrompt {
                    prefix: crate::decode_loop::PreparedPrompt::Exact { tokens: *length },
                    semantic_snapshot: None,
                }
            } else {
                self.prepare_native_session_prompt(
                    target,
                    identity,
                    &prompt_tokens,
                    &options,
                    control,
                )?
            };
            if matches!(target, NativeSessionTarget::Conversation(_)) && speculation.is_none() {
                turn.retain_exact_cpu_baseline(self, &prompt_tokens, &mut prepared.prefix)?;
            }
            pending_semantic_snapshot = prepared.semantic_snapshot;

            let mut result = {
                let mut stage_token = |token| {
                    if let Some(control) = control {
                        control.check(crate::pipeline::GenerationBoundary::BeforeWorkflowNode)?;
                    }
                    staged_output.stage(token)
                };
                // Borrowed before the mutable native-session borrow below.
                let tokenizer = self
                    .tokenizer
                    .as_ref()
                    .context("this package declares no tokenizer, so it cannot decode text")?;
                let runtime = &*self.workflow;
                let native = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;

                if let Some(plan) = speculation {
                    let driver = match plan.kind {
                        NativeSpeculationKind::NgramSimple(config) => {
                            crate::native_speculative::NativeSpeculativeDriver::new_ngram_simple(
                                native, config, plan.width,
                            )
                        }
                        NativeSpeculationKind::PromptLookup { ngram, max_tokens } => {
                            crate::native_speculative::NativeSpeculativeDriver::new_prompt_lookup(
                                native, ngram, max_tokens, plan.width,
                            )?
                        }
                        NativeSpeculationKind::NgramMap(_) | NativeSpeculationKind::NgramMod(_) => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation
                                    .context("Native n-gram plan lost its prepared proposer")?,
                            )
                        }
                        NativeSpeculationKind::Qwen4Mtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "Native Qwen4 MTP named request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::DFlash2 => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "Native DFlash2 named request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::Dmtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "Native DMTP named request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::GgufEagle3 => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "Native GGUF EAGLE-3 named request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::Eagle => crate::native_speculative::NativeSpeculativeDriver::from_execution(native,prepared_speculation.context("Native EAGLE named request lost its pre-admitted actual proposer")?),
                        NativeSpeculationKind::Draft => crate::native_speculative::NativeSpeculativeDriver::from_execution(
                            native,
                            prepared_speculation.context("named Native Draft request lost its pre-admitted actual proposer")?,
                        ),
                        NativeSpeculationKind::Mtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "named Native MTP plan lost its pre-admitted proposer",
                                )?,
                            )
                        }
                    };
                    let out = driver
                        .generate_prepared(
                            &prompt_tokens,
                            prepared.prefix,
                            &options,
                            &chain,
                            tokenizer,
                            block_runtime
                                .as_ref()
                                .context(
                                    "named speculative request lost its authored block runtime",
                                )?
                                .clone(),
                            &self.workflow,
                            &turn.output_authority,
                            &mut self.last_speculative_stats,
                            control,
                            Some(&mut stage_token),
                        )
                        .map(|prepared| NativeBufferedExecution::Speculative(Box::new(prepared)))?;
                    if let Ok(mut pool) = self.proposer_pool.lock() {
                        let strategy = match plan.kind {
                            NativeSpeculationKind::Qwen4Mtp => "mtp",
                            NativeSpeculationKind::DFlash2 => "dflash2",
                            NativeSpeculationKind::Dmtp => "dmtp",
                            NativeSpeculationKind::GgufEagle3 => "eagle3",
                            NativeSpeculationKind::NgramSimple(_) => "ngram-simple",
                            NativeSpeculationKind::PromptLookup { .. } => "prompt-lookup",
                            NativeSpeculationKind::NgramMap(cfg) => cfg.kind().as_str(),
                            NativeSpeculationKind::NgramMod(_) => "ngram-mod",
                            NativeSpeculationKind::Draft => "draft-simple",
                            NativeSpeculationKind::Eagle => "eagle3",
                            NativeSpeculationKind::Mtp => "draft-mtp",
                        };
                        pool.record_request(
                            strategy,
                            self.last_speculative_stats.verification_steps,
                            self.last_speculative_stats.proposed_tokens,
                            self.last_speculative_stats.accepted_tokens,
                        );
                    }
                    out
                } else {
                    native
                        .generate_incremental_with_callback_and_staged_observer(
                            &prompt_tokens,
                            prepared.prefix,
                            &options,
                            &chain,
                            tokenizer,
                            runtime,
                            control,
                            tool_observer.as_mut(),
                            Some(&mut stage_token),
                            match &mut turn.baseline {
                                NativeTurnBaseline::Resident { candidate, .. } => Some(candidate),
                                _ => None,
                            },
                        )
                        .map(|result| NativeBufferedExecution::Direct(Box::new(result)))?
                }
            };
            result.budget_cap = budget_cap;
            Ok(result)
        })();
        let result = result.and_then(|result| {
            staged_output.prepare_channels(&result)?;
            if let Some(control) = control {
                control.require_commit()?;
            }
            let history = self.admit_native_token_history(
                chain.allocation_scope().clone(),
                &prompt_tokens,
                &result.token_ids,
            )?;
            result.prepare_history(history)
        });
        super::turn_lifecycle::resolve_turn(
            "native decoder",
            self,
            turn,
            control,
            result,
            |engine, turn, prepared| {
                let committed = turn.commit()?;
                if resident_dispatch {
                    engine.native_active_session = Some(session_id);
                }
                engine
                    .native_sessions
                    .get_mut(&session_id)
                    .expect("exclusive Native commit retains its logical owner")
                    .commit_version = next_version;
                let (result, history, map) = prepared.complete(committed)?;
                // Staging validation and cancellation must finish before any
                // durable history or retention policy changes. The exclusive
                // engine borrow keeps this admitted session present until here.
                let last_access = engine.touch_native_session();
                let state = engine
                    .native_sessions
                    .get_mut(&session_id)
                    .expect("admitted native session remains until turn resolution");
                state.tokens = history;
                state.retained_execution = None;
                if let Some(map) = map {
                    state.ngram_checkpoint = Some(map);
                }
                state.last_access = last_access;
                if let Some((key, snapshot)) = pending_semantic_snapshot.take() {
                    engine.prefix_cache.insert_snapshot(&key, snapshot);
                    engine.native_recurrent_prefix_stats.stores += 1;
                }
                Ok((result, ()))
            },
            |engine, result| {
                engine.evict_native_sessions(session_id);
                result.retained_cache_tokens = engine
                    .native_session
                    .as_ref()
                    .context("committed Native cache is absent")?
                    .current_len();
                Ok(())
            },
            |engine, turn, reason| turn.abort(engine, reason).map(|_| ()),
            |engine| {
                engine.scheduler.complete(session_id);
            },
            |(), _| staged_output.flush(callback),
        )
    }
}

#[cfg(test)]
mod policy_tests;
#[cfg(test)]
mod tests;
