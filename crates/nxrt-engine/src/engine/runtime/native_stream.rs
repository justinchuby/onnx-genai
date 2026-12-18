//! Commit Native response prefixes before releasing their token events.
use super::*;
use crate::native_decode::{NativeGenerationCursor, NativeQuantumContinuation};
use crate::pipeline::{GenerationBoundary, GenerationCancelled, StreamingGenerationControl};

enum NativeStreamDelivery<'a, 'callback> {
    Tokens(Option<&'a mut GenerateTokenCallback<'callback>>),
    Batches(&'a mut dyn crate::TokenBatchSink),
    Pcm {
        output: crate::pipeline::StreamingPcmOutput,
        sink: &'a mut dyn crate::pipeline::PcmBatchSink,
    },
}

enum PreparedNativeDelivery<'a, 'b, 'callback> {
    Tokens(&'a mut Option<&'b mut GenerateTokenCallback<'callback>>),
    Batch(Box<dyn crate::TokenBatchPermit>),
    Pcm(Box<dyn crate::pipeline::PcmBatchPermit>),
}

impl Engine {
    /// Whether plain token requests are served by the Native decoder participant.
    /// Authored suspension eligibility is checked separately before admission.
    pub fn has_native_decode_session(&self) -> bool {
        self.native_session.is_some()
    }

    /// Preserve the package's FIM stopping rules while selecting committed streaming.
    pub fn generate_fim_committed_stream_with_callbacks(
        &mut self,
        mut request: GenerateRequest,
        fim_config: &FimConfig,
        authority: StreamingGenerationControl,
        admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.workflow.discard_committed_output_publications();
        request.options = self.fim_options(fim_config, request.options)?;
        self.generate_committed_stream_with_tool_policy_callbacks(
            None,
            request,
            ToolCallPolicy::Disabled,
            authority,
            admission_callback,
            callback,
        )
    }

    /// Run an explicitly streaming response. Each published prefix is durable;
    /// a later failure restores only its unpublished quantum. Ordinary generate
    /// APIs retain their whole-response atomic contract.
    pub fn generate_committed_stream_with_tool_policy_callbacks(
        &mut self,
        session_id: Option<SessionId>,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        authority: StreamingGenerationControl,
        admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_committed_native_stream(
            session_id,
            request,
            tool_call_policy,
            authority,
            admission_callback,
            NativeStreamDelivery::Tokens(callback),
        )
    }

    /// Atomically admit each verified Native block to a pre-reserved bounded
    /// sink. A committed batch remains durable if the receiver later cancels.
    pub fn generate_committed_batches_with_tool_policy_sink(
        &mut self,
        session_id: Option<SessionId>,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        authority: StreamingGenerationControl,
        admission_callback: Option<&mut dyn FnMut()>,
        sink: &mut dyn crate::TokenBatchSink,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_committed_native_stream(
            session_id,
            request,
            tool_call_policy,
            authority,
            admission_callback,
            NativeStreamDelivery::Batches(sink),
        )
    }

    /// Stream actual committed waveform appends through the original Native owner.
    /// Buffered and token-only callers retain their response-final output semantics.
    pub fn generate_committed_pcm_stream(
        &mut self,
        mut request: GenerateRequest,
        output_name: &str,
        format: crate::pipeline::AudioOutputFormat,
        authority: StreamingGenerationControl,
        mut admission: Option<&mut dyn FnMut(&crate::pipeline::AudioStreamFormat)>,
        sink: &mut dyn crate::pipeline::PcmBatchSink,
    ) -> anyhow::Result<GenerateResult> {
        let output = crate::pipeline::StreamingPcmOutput::resolve(
            self.workflow.workflow_spec(),
            output_name,
            format,
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
        crate::pipeline::WorkflowGenerationCursor::validate_selected_pcm(&self.workflow, &output)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        if self.native_session.is_none() || matches!(request.prompt, GeneratePrompt::TokenRows(_)) {
            return Err(crate::ProcessorConfigurationError::classify(
                anyhow::anyhow!(
                    "streaming PCM output '{output_name}' requires an available Native decoder and one TokenIds/Text prompt row; use buffered speech for multi-row guidance"
                ),
            ));
        }
        request
            .options
            .validate()
            .map_err(crate::ProcessorConfigurationError::classify)?;
        self.resolve_native_speculation_options(&mut request.options);
        reject_native_request_speculation(&request.options)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        let info = output.format_info();
        let mut admitted = || {
            if let Some(callback) = admission.as_mut() {
                callback(&info);
            }
        };
        self.generate_committed_native_stream(
            None,
            request,
            ToolCallPolicy::Disabled,
            authority,
            Some(&mut admitted),
            NativeStreamDelivery::Pcm { output, sink },
        )
    }

    fn generate_committed_native_stream(
        &mut self,
        session_id: Option<SessionId>,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        authority: StreamingGenerationControl,
        admission_callback: Option<&mut dyn FnMut()>,
        delivery: NativeStreamDelivery<'_, '_>,
    ) -> anyhow::Result<GenerateResult> {
        let bindings = self.prepare_native_adapter_bindings(&mut request.options)?;
        self.with_native_parameter_bindings(bindings, |engine| {
            engine.generate_committed_native_stream_with_bound_adapters(
                session_id,
                request,
                tool_call_policy,
                authority,
                admission_callback,
                delivery,
            )
        })
    }

    fn generate_committed_native_stream_with_bound_adapters(
        &mut self,
        session_id: Option<SessionId>,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        authority: StreamingGenerationControl,
        mut admission_callback: Option<&mut dyn FnMut()>,
        mut delivery: NativeStreamDelivery<'_, '_>,
    ) -> anyhow::Result<GenerateResult> {
        self.require_nonresident_decoder("resumable streaming")?;
        let _decoded_text_control =
            crate::decoded_text_control::bind(Some(authority.generation_control()));
        self.workflow.discard_committed_output_publications();
        self.require_workflow_execution_admitted()?;
        self.validate_adapter_request(&request.options)?;
        anyhow::ensure!(
            self.native_session.is_some(),
            "committed decoder streaming requires an available Native decoder participant; select the Native backend or use the declared workflow publication API"
        );
        NativeGenerationCursor::validate(&self.workflow)?;
        // Register before prompt preparation so peers can see this request
        // between forwards as well as during the first prefill.
        let _primary_request = self
            .native_session
            .as_ref()
            .and_then(|session| session.prefill_load.as_ref())
            .filter(|p| p.peer_wait_us.is_some() && p.decode_guard_rows.is_empty())
            .map(|p| p.load.primary_request());
        let mut options = request.options;
        let has_auxiliary_components = self.workflow.native_component_run_count().is_some();
        if has_auxiliary_components {
            // The authored auxiliary producers must execute before a decoder
            // forward. A token-only prefix replay cannot supply their outputs.
            options.cold_start = true;
        }
        self.resolve_native_speculation_options(&mut options);
        options.validate()?;
        reject_native_request_speculation(&options)?;
        self.apply_eos_defaults(&mut options)?;
        options.max_context = self.max_context_for_request(&options);
        let supplied = self.tokenize_prompt(&request.prompt)?;
        let prompt = match session_id {
            Some(id) => normalize_session_prompt(
                &self
                    .native_sessions
                    .get(&id)
                    .with_context(|| format!("session {id} not found"))?
                    .tokens,
                supplied,
                options.session_prompt_mode,
            )?,
            None => supplied,
        };
        anyhow::ensure!(
            !prompt.is_empty(),
            "Native streaming requires a nonempty prompt; send text or at least one token ID"
        );
        self.apply_generation_context_limit(prompt.len(), &mut options)?;
        let chain = self.build_governed_processor_chain(
            &mut options,
            false,
            crate::text_execution::TextExecutionDemand::IfProjected,
            &tool_call_policy,
        )?;
        let observer =
            self.tool_call_observer(&tool_call_policy, &options, chain.text_execution())?;
        let executable_plan = native_speculation_plan(&options, &chain).filter(|_| {
            options.selects_greedily()
                || self.native_session.as_mut().is_some_and(|native| {
                    native.has_verify_trajectories()
                        && native.batch_verification_is_admitted().unwrap_or(false)
                })
        });
        if matches!(delivery, NativeStreamDelivery::Pcm { .. }) && executable_plan.is_some() {
            return Err(crate::ProcessorConfigurationError::classify(
                anyhow::anyhow!(
                    "selected PCM requires the authored per-token waveform path, but the resolved speculative executor {:?} bypasses that loop; disable this speculative mode or use a compatible committed waveform executor",
                    options.speculative_mode
                ),
            ));
        }
        // Legacy per-token callbacks retain their single-token durable boundary.
        let plan = if matches!(delivery, NativeStreamDelivery::Batches(_)) && observer.is_none() {
            executable_plan
        } else {
            None
        };
        let runtime = if plan.is_some() {
            Some(self.workflow.iteration_runtime(
                nxrt_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
            )?)
        } else {
            None
        };
        NativeGenerationCursor::validate(runtime.as_deref().unwrap_or(&self.workflow))?;
        let target = match session_id {
            Some(id) => NativeSessionTarget::Conversation(id),
            None => NativeSessionTarget::CachedRequest(self.default_native_session()?),
        };
        let id = target.id();
        let identity = self.ensure_native_session_dispatchable(id)?;
        // Prepare the isolated proposer before workspace/prompt preparation can
        // mutate a cached or named physical prefix. Failure needs no rollback.
        let speculation = match plan.as_ref().map(|plan| (plan.kind, plan.width)) {
            Some((NativeSpeculationKind::NgramSimple(config), width)) => Some(
                crate::native_speculative::NativeSpeculativeExecution::ngram_simple(config, width),
            ),
            Some((NativeSpeculationKind::PromptLookup { ngram, max_tokens }, width)) => Some(
                crate::native_speculative::NativeSpeculativeExecution::prompt_lookup(
                    ngram, max_tokens, width,
                )?,
            ),
            Some((
                kind @ (NativeSpeculationKind::NgramMap(_) | NativeSpeculationKind::NgramMod(_)),
                width,
            )) => Some(self.prepare_native_ngram_execution(
                kind,
                width,
                identity,
                &prompt,
                chain.allocation_scope().clone(),
            )?),
            Some((NativeSpeculationKind::Qwen4Mtp, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .mtp()
                    .context("Native Qwen4 MTP streaming request has no loaded MTP sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::qwen4_mtp(runner, width))
            }
            Some((NativeSpeculationKind::DFlash2, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .dflash2()
                    .context("Native DFlash2 streaming request has no loaded DFlash2 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dflash2(runner, width))
            }
            Some((NativeSpeculationKind::Dmtp, width)) => {
                let pool = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                let mtp = pool.mtp().context("Native DMTP streaming request missing loaded MTP sidecar in proposer pool")?;
                let df = pool.dflash2().context("Native DMTP streaming request missing loaded DFlash2 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dmtp(mtp, df, width))
            }
            Some((NativeSpeculationKind::GgufEagle3, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .eagle3()
                    .context("Native GGUF EAGLE-3 streaming request has no loaded EAGLE-3 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::gguf_eagle3(runner, width))
            }
            Some((NativeSpeculationKind::Eagle,width))=>Some(crate::native_speculative::NativeSpeculativeExecution::eagle(self.native_proposer.as_ref().and_then(NativeProposerModel::as_eagle).context("Native EAGLE streaming request has no independently loaded actual head; configure its EAGLE graph and hidden ports before requesting speculation")?.clone(),width)),
            Some((NativeSpeculationKind::Draft, width)) => Some(crate::native_speculative::NativeSpeculativeExecution::draft(
                self.native_proposer.as_ref().and_then(NativeProposerModel::as_draft).context("Native Draft request has no independently loaded draft_model; configure its actual decoder package before requesting Draft speculation")?.clone(), width,
            )),
            Some((NativeSpeculationKind::Mtp, width)) => Some(self.native_proposer.as_ref().and_then(NativeProposerModel::as_mtp)
                .context("Native MTP streaming request has no loaded head; enable the package's declared proposer")?
                .native_execution(width)?),
            None => None,
        };
        if let Some(explicit_mode) = options.speculative_mode.as_ref() {
            let trunk_supports_mtp = self.trunk_supports_qwen4_mtp();
            let trunk_supports_dflash2 = self.trunk_supports_dflash2();
            self.proposer_pool
                .lock()
                .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                .validate_mode(explicit_mode, trunk_supports_mtp, trunk_supports_dflash2)?;
        }
        let history_scope = chain.allocation_scope().clone();
        let mut next_version = self.next_native_commit_version(id)?;
        let scheduled = self.admit_generate_request_with_scheduler(
            id,
            prompt.len(),
            options.max_new_tokens,
            Priority::Normal,
        )?;
        let budget_cap = scheduled.budget_cap.map(generation_budget_cap);
        options.max_new_tokens = scheduled.max_tokens;
        let force_fresh_prefill = options.cold_start
            || matches!(
                plan.as_ref().map(|p| p.kind),
                Some(
                    NativeSpeculationKind::Qwen4Mtp
                        | NativeSpeculationKind::DFlash2
                        | NativeSpeculationKind::Dmtp
                        | NativeSpeculationKind::GgufEagle3
                )
            );
        // A standalone anonymous request may discard its prior cache, as in
        // buffered generation. Conversations and auxiliary state cannot.
        let admit_needs_reset = force_fresh_prefill
            && (has_auxiliary_components || matches!(target, NativeSessionTarget::Conversation(_)));
        let admitted_turn = if admit_needs_reset {
            NativeDecoderTurnParticipant::admit_reset(self, target, &prompt)
        } else {
            NativeDecoderTurnParticipant::admit(self, target, &prompt)
        };
        let mut turn = match admitted_turn {
            Ok(turn) => Some(turn),
            Err(error) => {
                self.scheduler.complete(id);
                return Err(error);
            }
        };
        self.last_speculative_stats = SpeculativeStats::default();
        let mut recorded_stream_request = false;
        let mut prev_recorded_stats = SpeculativeStats::default();
        let result = (|| -> anyhow::Result<GenerateResult> {
            if force_fresh_prefill {
                self.prepare_native_semantic_owner(target, identity)?;
            }
            {
                let native = self
                    .native_session
                    .as_mut()
                    .context("Native streaming decoder session is unavailable")?;
                // The admitted turn owns rollback before conditioning may reset KV.
                native.prepare_request_conditioning()?;
                native
                    .prepare_generation_workspace_preserving_state(&prompt)
                    .map(crate::native_decode::accept_eager_workspace_preparation)?;
            }
            let mut quantum = authority.begin_quantum()?;
            let prepared = if force_fresh_prefill {
                let native = self
                    .native_session
                    .as_mut()
                    .context("Native streaming decoder session is unavailable")?;
                native.prepare_request_conditioning()?;
                native.reset()?;
                native.bind_logical_state(identity)?;
                self.native_active_session = Some(id);
                NativePreparedSessionPrompt {
                    prefix: crate::decode_loop::PreparedPrompt::Reused { tokens: 0 },
                    semantic_snapshot: None,
                }
            } else {
                self.prepare_native_session_prompt(
                    target,
                    identity,
                    &prompt,
                    &options,
                    Some(authority.generation_control()),
                )?
            };
            let resume = prepared.prefix.tokens();
            {
                let native = self
                    .native_session
                    .as_mut()
                    .context("Native streaming decoder session is unavailable")?;
                if resume == 0 {
                    native.reset()?;
                    native.bind_logical_state(identity)?;
                } else if native.current_len() > resume {
                    native.rewind(resume)?;
                }
            }
            if let Some(admitted) = admission_callback.as_mut() {
                admitted();
            }
            let mut cursor = NativeGenerationCursor::start(
                self.native_session
                    .as_mut()
                    .context("Native streaming decoder session is unavailable")?,
                runtime.as_deref().unwrap_or(&self.workflow),
                &self.workflow,
                self.tokenizer
                    .as_deref()
                    .context("Native streaming requires the package tokenizer")?,
                prompt.clone(),
                prompt[resume..].to_vec(),
                prepared.prefix,
                options,
                chain,
                observer,
                &authority,
                speculation,
                match &delivery {
                    NativeStreamDelivery::Pcm { output, .. } => Some(output.clone()),
                    _ => None,
                },
            )?;
            loop {
                // Own queue capacity before decoder work and physical commit.
                // The permit's publish operation cannot allocate, wait or fail.
                let prepared_delivery = match &mut delivery {
                    NativeStreamDelivery::Batches(sink) => {
                        PreparedNativeDelivery::Batch(sink.reserve()?)
                    }
                    NativeStreamDelivery::Tokens(callback) => {
                        PreparedNativeDelivery::Tokens(callback)
                    }
                    NativeStreamDelivery::Pcm { sink, .. } => {
                        PreparedNativeDelivery::Pcm(sink.reserve()?)
                    }
                };
                let pending = cursor.advance(
                    self.native_session
                        .as_mut()
                        .context("Native streaming decoder session is unavailable")?,
                    runtime.as_deref().unwrap_or(&self.workflow),
                    self.tokenizer
                        .as_deref()
                        .context("Native streaming requires the package tokenizer")?,
                    &quantum,
                    turn.as_ref()
                        .context(
                            "Native streaming lost its admitted physical authority before advance",
                        )?
                        .output_authority(),
                )?;
                // Materialize the complete replacement while physical rollback
                // remains possible. Previous immutable history stays funded.
                let history = self.admit_native_token_history(
                    history_scope.clone(),
                    pending.prompt_tokens(),
                    pending.generated_tokens(),
                )?;
                let speculative_stats = pending.speculative_stats();
                let prepared_quantum = pending.prepare_history(history)?;
                let commit = quantum.begin_commit()?;
                let physical = turn
                    .take()
                    .context("Native streaming lost its admitted physical quantum")?
                    .commit()
                    .context("commit Native streaming physical state")?;
                self.native_sessions
                    .get_mut(&id)
                    .expect("exclusive Native quantum retains its owner")
                    .commit_version = next_version;
                let committed = prepared_quantum.commit(commit.finish(), physical)?;
                let (history, map, events, pcm, continuation) = committed.into_parts();
                let stamp = self.touch_native_session();
                let state = self
                    .native_sessions
                    .get_mut(&id)
                    .expect("the exclusive streaming response retains its admitted session");
                state.tokens = history;
                state.retained_execution = None;
                if let Some(map) = map {
                    state.ngram_checkpoint = Some(map);
                }
                state.last_access = stamp;
                self.native_active_session = Some(id);
                self.last_speculative_stats = speculative_stats;
                if let Some(p) = &plan
                    && let Ok(mut pool) = self.proposer_pool.lock()
                {
                    let strategy = match p.kind {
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
                    let steps_delta = speculative_stats
                        .verification_steps
                        .saturating_sub(prev_recorded_stats.verification_steps);
                    let proposed_delta = speculative_stats
                        .proposed_tokens
                        .saturating_sub(prev_recorded_stats.proposed_tokens);
                    let accepted_delta = speculative_stats
                        .accepted_tokens
                        .saturating_sub(prev_recorded_stats.accepted_tokens);
                    pool.record_batch_delta(
                        strategy,
                        !recorded_stream_request,
                        steps_delta,
                        proposed_delta,
                        accepted_delta,
                    );
                    recorded_stream_request = true;
                    prev_recorded_stats = speculative_stats;
                }
                // The whole queue-admitted batch is durable. Per-frame/network
                // cancellation cannot retroactively split its physical commit.
                match prepared_delivery {
                    PreparedNativeDelivery::Batch(permit) => {
                        anyhow::ensure!(
                            pcm.is_none(),
                            "token-only batch sink cannot consume a committed PCM participant; use the typed PCM streaming entry"
                        );
                        #[cfg(any(test, feature = "test-output-staging"))]
                        let published_count = events.len();
                        permit.publish(events);
                        #[cfg(any(test, feature = "test-output-staging"))]
                        if let Some(gate) = &self.native_stream_test_gate {
                            gate.after_batch(
                                published_count,
                                authority.generation_control().clone(),
                            );
                        }
                    }
                    PreparedNativeDelivery::Tokens(callback) => {
                        anyhow::ensure!(
                            pcm.is_none(),
                            "token callback cannot consume a committed PCM participant; use the typed PCM streaming entry"
                        );
                        for event in events {
                            if authority
                                .generation_control()
                                .observe_after_commit(GenerationBoundary::BeforeOutputPublication)?
                            {
                                return Err(GenerationCancelled {
                                    boundary: GenerationBoundary::BeforeOutputPublication,
                                }
                                .into());
                            }
                            if let Some(deliver) = callback.as_deref_mut() {
                                deliver(event).context("deliver a committed Native streaming quantum; the published prefix remains durable")?;
                            }
                        }
                    }
                    PreparedNativeDelivery::Pcm(permit) => {
                        let batch = pcm.context("PCM sink has no matching committed waveform participant; refuse a token-only result")?;
                        #[cfg(any(test, feature = "test-output-staging"))]
                        let published_count = events.len();
                        drop(events);
                        permit.publish(batch);
                        #[cfg(any(test, feature = "test-output-staging"))]
                        if let Some(gate) = &self.native_stream_test_gate {
                            gate.after_batch(
                                published_count,
                                authority.generation_control().clone(),
                            );
                        }
                    }
                }
                match continuation {
                    NativeQuantumContinuation::Terminal(response) => {
                        let completed = authority.finish_response()?;
                        let mut result = response
                            .complete(runtime.as_deref().unwrap_or(&self.workflow), completed)?;
                        result.budget_cap = budget_cap;
                        result.retained_cache_tokens = self
                            .native_session
                            .as_ref()
                            .context("committed Native streaming cache is unavailable")?
                            .current_len();
                        if let Some((key, snapshot)) = prepared.semantic_snapshot {
                            self.prefix_cache.insert_snapshot(&key, snapshot);
                            self.native_recurrent_prefix_stats.stores += 1;
                        }
                        self.evict_native_sessions(id);
                        return Ok(result);
                    }
                    NativeQuantumContinuation::Continue(next) => {
                        self.last_speculative_stats = next.speculative_stats();
                        cursor = next;
                    }
                }
                quantum = authority.begin_quantum()?;
                let context = self
                    .native_sessions
                    .get(&id)
                    .context("committed Native streaming session disappeared")?
                    .tokens
                    .clone();
                next_version = self.next_native_commit_version(id)?;
                turn = Some(NativeDecoderTurnParticipant::admit(
                    self,
                    NativeSessionTarget::Conversation(id),
                    &context,
                )?);
            }
        })();
        let result = match result {
            Ok(result) => Ok(result),
            Err(error) => {
                authority.cancel();
                match turn.take() {
                    None => Err(error), // Post-commit delivery/next-admission failure.
                    Some(turn) => {
                        let reason = super::super::turn_lifecycle::abort_reason_for_error(&error);
                        match turn.abort(self, reason) {
                            Ok(_) => Err(error),
                            Err(rollback) => Err(error.context(format!(
                                "Native streaming quantum failed and restoration of its last committed prefix also failed: {rollback:#}"
                            ))),
                        }
                    }
                }
            }
        };
        self.scheduler.complete(id);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EngineConfig, GeneratePrompt, NativeDecodeDevice};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    fn engine() -> anyhow::Result<Engine> {
        Engine::from_dir(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine"),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
    }
    fn request(prompt: Vec<TokenId>, tokens: usize, cold: bool) -> GenerateRequest {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt));
        request.options.session_prompt_mode = crate::SessionPromptMode::Full;
        request.options.max_new_tokens = tokens;
        request.options.greedy = true;
        request.options.temperature = 0.;
        request.options.stop_on_eos = false;
        request.options.cold_start = cold;
        request
    }
    #[test]
    fn native_conditioning_changes_precede_workspace_on_all_engine_entry_paths()
    -> anyhow::Result<()> {
        use crate::native_decode::{NativeDecodeSession, NativeRequestInputValues};
        use nxrt_session::Tensor;
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("inference_metadata.yaml"))?)?;
        let shape = metadata["pipeline"]["workflow"]["inputs"]["request.audio_features"]
            ["contract"]["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| usize::try_from(n.as_u64().unwrap()).unwrap())
            .collect::<Vec<_>>();
        let vocabulary: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("tokenizer.json"))?)?;
        let id = |word: &str| {
            u32::try_from(vocabulary["model"]["vocab"][word].as_u64().unwrap()).unwrap()
        };
        let prompt = vec![id("hello"), id("tok22")];
        for route in 0..9 {
            let mut engine = Engine::from_dir(
                &root,
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            let named = matches!(route, 2 | 5 | 8)
                .then(|| engine.create_session())
                .transpose()?;
            let mut observed = Vec::new();
            let mut outgoing = None;
            for level in [-20.0, 0.0, -20.0] {
                let inputs = || -> anyhow::Result<Vec<(String, Tensor)>> {
                    Ok(vec![(
                        "audio_features".into(),
                        Tensor::from_f32(&shape, &vec![level; shape.iter().product()])?,
                    )])
                };
                // Independent fresh physical decoder oracle: no Engine cache,
                // transaction, request-static scope or workspace helper.
                let mut oracle = NativeDecodeSession::load_with_resolved_io(
                    root.join("model.onnx.textproto"),
                    NativeDecodeDevice::Cpu,
                )?;
                let mut logits = oracle.decode_with_step_inputs(&prompt, 0, &inputs()?)?;
                let expected = u32::try_from(
                    logits
                        .row_mut(0)?
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0,
                )?;
                let values = NativeRequestInputValues::new(inputs()?);
                let actual = engine.with_native_request_inputs(&values, |engine| {
                    let mut request = request(prompt.clone(), 1, route == 0 || route == 3);
                    match route {
                        0 | 1 => engine.generate(request),
                        2 => engine.generate_in_session(named.unwrap(), request),
                        3..=5 => {
                            let mut sink = RecordedBatchSink {
                                batches: Arc::new(std::sync::Mutex::new(Vec::new())),
                                cancel: None,
                                reserve_count: 0,
                                fail_at: None,
                            };
                            engine.generate_committed_batches_with_tool_policy_sink(
                                named,
                                request,
                                ToolCallPolicy::Disabled,
                                StreamingGenerationControl::new(),
                                None,
                                &mut sink,
                            )
                        }
                        6 => {
                            let chain = engine.build_governed_processor_chain(
                                &mut request.options,
                                false,
                                crate::text_execution::TextExecutionDemand::IfProjected,
                                &crate::ToolCallPolicy::Disabled,
                            )?;
                            let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
                            engine.generate_native_from_token_ids(
                                &prompt,
                                &request.options,
                                &chain,
                                &tokenizer,
                            )
                        }
                        7 => {
                            let result = engine.prefill(crate::PrefillRequest {
                                prompt: GeneratePrompt::TokenIds(prompt.clone()),
                                max_context: None,
                                cold_start: false,
                            })?;
                            assert_eq!(result.prompt_tokens, prompt.len());
                            engine.generate(request)
                        }
                        8 if level == 0.0 => engine.generate(request),
                        8 => engine.generate_in_session(named.unwrap(), request),
                        _ => unreachable!(),
                    }
                })?;
                assert_eq!(actual.token_ids, [expected], "route={route} level={level}");
                if route == 8 {
                    if observed.is_empty() {
                        outgoing = Some(engine.native_session.as_mut().unwrap().snapshot_past()?);
                    } else if level == 0.0 {
                        let before = outgoing.as_ref().unwrap();
                        let retained = engine.native_sessions[&named.unwrap()]
                            .retained_execution
                            .as_ref()
                            .context(
                                "conditioned owner must be retained before workspace preparation",
                            )?
                            .snapshot();
                        assert_eq!(
                            retained.conditioning_identity(),
                            before.conditioning_identity()
                        );
                        assert_eq!(retained.len(), before.len());
                        assert_eq!(retained.host_contents(), before.host_contents());
                    }
                }
                observed.push(expected);
            }
            assert_ne!(
                observed[0], observed[1],
                "fixture must detect stale conditioning"
            );
            assert_eq!(observed[0], observed[2]);
        }
        Ok(())
    }

    fn same_physical_state(left: &mut Engine, right: &mut Engine) -> anyhow::Result<()> {
        let left = left.native_session.as_mut().unwrap().snapshot_past()?;
        let right = right.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(left.len(), right.len());
        let actual = left.host_contents();
        let expected = right.host_contents();
        for (name, (shape, dtype, bytes)) in &actual {
            if let Some((_, _, expected_bytes)) = expected.get(name)
                && bytes != expected_bytes
                && *dtype == nxrt_ir::DataType::Float32
                && bytes.len() == expected_bytes.len()
            {
                let mut different = 0usize;
                let mut max_abs = 0f32;
                let mut max_ulp = 0u32;
                for (a, b) in bytes.chunks_exact(4).zip(expected_bytes.chunks_exact(4)) {
                    let a = u32::from_le_bytes(a.try_into()?);
                    let b = u32::from_le_bytes(b.try_into()?);
                    different += usize::from(a != b);
                    max_abs = max_abs.max((f32::from_bits(a) - f32::from_bits(b)).abs());
                    let ordered = |x: u32| {
                        if x & (1 << 31) != 0 {
                            !x
                        } else {
                            x | (1 << 31)
                        }
                    };
                    max_ulp = max_ulp.max(ordered(a).abs_diff(ordered(b)));
                }
                eprintln!(
                    "NGRAM_KV_DIAGNOSTIC port={name} shape={shape:?} different={different} max_abs={max_abs} max_ulp={max_ulp}"
                );
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(left.cpu_kv_snapshot(), right.cpu_kv_snapshot());
        Ok(())
    }

    #[test]
    fn anonymous_cold_stream_abort_discards_only_the_request_cache() -> anyhow::Result<()> {
        for preceding_stream in [false, true] {
            let mut engine = engine()?;
            let warm = request(vec![4], 1, true);
            if preceding_stream {
                engine.generate_committed_stream_with_tool_policy_callbacks(
                    None,
                    warm,
                    ToolCallPolicy::Disabled,
                    StreamingGenerationControl::new(),
                    None,
                    Some(&mut |_| Ok(())),
                )?;
            } else {
                engine.generate(warm)?;
            }
            assert!(engine.native_active_session.is_some());
            assert!(engine.native_session.as_ref().unwrap().current_len() > 0);

            let cold = request(vec![5, 4], 2, true);
            let control = crate::GenerationControl::new()
                .with_checkpoint(|boundary| {
                    if boundary == GenerationBoundary::AfterLoopSetup {
                        anyhow::bail!("anonymous cold setup fault");
                    }
                    Ok(())
                })
                .into_streaming()?;
            let error = engine
                .generate_committed_stream_with_tool_policy_callbacks(
                    None,
                    cold.clone(),
                    ToolCallPolicy::Disabled,
                    control,
                    None,
                    Some(&mut |_| panic!("setup fault must precede token publication")),
                )
                .expect_err("the injected setup fault must abort the anonymous request");
            assert!(format!("{error:#}").contains("anonymous cold setup fault"));
            assert!(engine.native_active_session.is_none());
            assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);

            let expected = self::engine()?.generate(cold.clone())?;
            let actual = engine.generate_committed_stream_with_tool_policy_callbacks(
                None,
                cold,
                ToolCallPolicy::Disabled,
                StreamingGenerationControl::new(),
                None,
                Some(&mut |_| Ok(())),
            )?;
            assert_eq!(actual.token_ids, expected.token_ids);
            assert_eq!(actual.prefix_cache_hit_len, 0);
        }
        Ok(())
    }

    #[test]
    fn cold_stream_setup_abort_restores_named_session_before_native_forward() -> anyhow::Result<()>
    {
        for cancellation in [false, true] {
            let mut engine = engine()?;
            let mut reference = self::engine()?;
            let session = engine.create_session()?;
            let control_session = reference.create_session()?;
            engine.generate_in_session(session, request(vec![4], 1, false))?;
            reference.generate_in_session(control_session, request(vec![4], 1, false))?;
            let before = engine.native_sessions[&session].tokens.clone();
            let mut prompt = before.to_vec();
            prompt.push(5);
            let flag = Arc::new(AtomicBool::new(false));
            let probe = flag.clone();
            let control = crate::GenerationControl::from_cancellation_probe(move || {
                probe.load(Ordering::Acquire)
            })
            .with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::AfterLoopSetup {
                    if cancellation {
                        flag.store(true, Ordering::Release);
                    } else {
                        anyhow::bail!("cold streaming setup checkpoint fault");
                    }
                }
                Ok(())
            })
            .into_streaming()?;
            let mut events = Vec::new();
            let error = engine
                .generate_committed_stream_with_tool_policy_callbacks(
                    Some(session),
                    request(prompt.clone(), 2, true),
                    ToolCallPolicy::Disabled,
                    control,
                    None,
                    Some(&mut |event| {
                        events.push(event);
                        Ok(())
                    }),
                )
                .expect_err("setup cancellation/fault must restore the existing named session");
            if cancellation {
                assert!(
                    error.downcast_ref::<GenerationCancelled>().is_some(),
                    "{error:#}"
                );
            } else {
                assert!(
                    format!("{error:#}").contains("cold streaming setup checkpoint fault"),
                    "{error:#}"
                );
            }
            assert!(events.is_empty());
            assert_eq!(engine.native_sessions[&session].tokens, before);
            assert!(engine.native_sessions[&session].poison.is_none());
            assert_eq!(engine.native_active_session, Some(session));
            same_physical_state(&mut engine, &mut reference)?;
            let resumed = engine.generate_in_session(session, request(prompt.clone(), 1, false))?;
            let expected =
                reference.generate_in_session(control_session, request(prompt, 1, false))?;
            assert_eq!(resumed.token_ids, expected.token_ids);
            same_physical_state(&mut engine, &mut reference)?;
        }
        Ok(())
    }

    #[test]
    fn committed_stream_reuses_empty_publication_storage_after_encoding_error() -> anyhow::Result<()>
    {
        let mut engine = engine()?;
        let generate = |engine: &mut Engine| {
            engine.generate_committed_stream_with_tool_policy_callbacks(
                None,
                request(vec![4], 3, true),
                ToolCallPolicy::Disabled,
                StreamingGenerationControl::new(),
                None,
                None,
            )
        };
        let first = generate(&mut engine)?;
        let storage = engine.consume_committed_workflow_publications(|batch| {
            assert_eq!(batch.len(), first.token_ids.len());
            batch.as_ptr()
        });
        assert!(engine.consume_committed_workflow_publications(<[_]>::is_empty));
        let second = generate(&mut engine)?;
        assert_eq!(first.token_ids, second.token_ids);
        let failed = engine.consume_committed_workflow_publications(|batch| {
            assert_eq!(batch.len(), second.token_ids.len());
            assert_eq!(storage, batch.as_ptr());
            Err::<(), _>("encoding failed")
        });
        assert_eq!(failed, Err("encoding failed"));
        assert!(engine.consume_committed_workflow_publications(<[_]>::is_empty));
        generate(&mut engine)?;
        let owned = engine.take_committed_workflow_publications();
        assert_eq!(storage, owned.as_ptr());
        assert_eq!(owned.len(), first.token_ids.len());
        assert!(engine.take_committed_workflow_publications().is_empty());
        Ok(())
    }

    #[test]
    fn static_stream_rejection_cannot_return_previous_response_publications() -> anyhow::Result<()>
    {
        let mut engine = engine()?;
        engine.generate(request(vec![4], 1, false))?;
        assert!(
            !engine.take_committed_workflow_publications().is_empty(),
            "the control must actually create final workflow publications"
        );
        engine.generate(request(vec![4], 1, false))?;
        let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let mut admissions = 0;
        let error = engine
            .generate_committed_stream_with_tool_policy_callbacks(
                None,
                request(vec![4], 0, false),
                ToolCallPolicy::Disabled,
                StreamingGenerationControl::new(),
                Some(&mut || admissions += 1),
                None,
            )
            .expect_err("zero output budget must fail validation before admission");
        assert!(format!("{error:#}").contains("max_new_tokens"), "{error:#}");
        assert_eq!(admissions, 0);
        assert!(engine.take_committed_workflow_publications().is_empty());
        let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(before.len(), after.len());
        assert_eq!(before.host_contents(), after.host_contents());
        assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
        Ok(())
    }

    #[test]
    fn streaming_second_forward_failure_preserves_published_named_prefix() -> anyhow::Result<()> {
        let mut engine = engine()?;
        let mut reference = self::engine()?;
        let session = engine.create_session()?;
        let reference_session = reference.create_session()?;
        let expected =
            reference.generate_in_session(reference_session, request(vec![4], 1, false))?;
        let forwards = Arc::new(AtomicUsize::new(0));
        let observed = forwards.clone();
        let authority = crate::GenerationControl::new()
            .with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::AfterDecoderForward {
                    let count = observed.fetch_add(1, Ordering::SeqCst) + 1;
                    anyhow::ensure!(count != 2, "second Native streaming forward fault");
                }
                Ok(())
            })
            .into_streaming()?;
        let mut events = Vec::new();
        let error = engine
            .generate_committed_stream_with_tool_policy_callbacks(
                Some(session),
                request(vec![4], 3, false),
                ToolCallPolicy::Disabled,
                authority,
                None,
                Some(&mut |event| {
                    events.push(event);
                    Ok(())
                }),
            )
            .expect_err("the second actual forward must fail after one committed event");
        assert!(
            format!("{error:#}").contains("second Native streaming forward fault"),
            "{error:#}"
        );
        assert_eq!(forwards.load(Ordering::SeqCst), 2);
        assert_eq!(
            events
                .iter()
                .map(|event| event.token_id)
                .collect::<Vec<_>>(),
            expected.token_ids.as_slice().to_vec()
        );
        assert_eq!(
            engine.native_sessions[&session].tokens,
            reference.native_sessions[&reference_session].tokens
        );
        assert!(engine.native_sessions[&session].poison.is_none());
        same_physical_state(&mut engine, &mut reference)?;
        let mut continuation = engine.native_sessions[&session].tokens.to_vec();
        continuation.push(5);
        let actual =
            engine.generate_in_session(session, request(continuation.clone(), 1, false))?;
        let expected =
            reference.generate_in_session(reference_session, request(continuation, 1, false))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        same_physical_state(&mut engine, &mut reference)?;
        Ok(())
    }
    fn check_named_session_after_first_committed_callback(cancel: bool) -> anyhow::Result<()> {
        let mut engine = engine()?;
        let mut reference = self::engine()?;
        let session = engine.create_session()?;
        let reference_session = reference.create_session()?;
        // Start with an actual retained conversation, then ask both engines
        // to extend it. The control completes one ordinary atomic token turn.
        engine.generate_in_session(session, request(vec![4], 1, false))?;
        reference.generate_in_session(reference_session, request(vec![4], 1, false))?;
        let before = engine.native_sessions[&session].tokens.clone();
        let mut prompt = before.to_vec();
        prompt.push(5);
        let expected =
            reference.generate_in_session(reference_session, request(prompt.clone(), 1, false))?;
        let forwards = Arc::new(AtomicUsize::new(0));
        let observed = forwards.clone();
        let authority = crate::GenerationControl::new()
            .with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::AfterDecoderForward {
                    observed.fetch_add(1, Ordering::SeqCst);
                }
                Ok(())
            })
            .into_streaming()?;
        let cancellation = authority.clone();
        let mut events = Vec::new();
        let error = engine.generate_committed_stream_with_tool_policy_callbacks(
            Some(session), request(prompt, 3, false), ToolCallPolicy::Disabled,
            authority, None, Some(&mut |event| {
                events.push(event);
                if cancel {
                    anyhow::ensure!(cancellation.cancel(), "the first delivered callback must latch cancellation before response completion");
                    Ok(())
                } else {
                    anyhow::bail!("intentional first committed callback delivery failure")
                }
            }),
        ).expect_err("post-commit cancellation or delivery failure must stop this response");
        if cancel {
            assert!(
                error.downcast_ref::<GenerationCancelled>().is_some(),
                "{error:#}"
            );
        } else {
            assert!(
                format!("{error:#}")
                    .contains("intentional first committed callback delivery failure"),
                "{error:#}"
            );
        }
        assert_eq!(
            forwards.load(Ordering::SeqCst),
            1,
            "delivery failure/cancellation must prevent another Native forward"
        );
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].token_id, expected.token_ids[0]);
        assert!(
            engine.native_sessions[&session].tokens.len() > before.len(),
            "the delivered token must remain committed instead of restoring the pre-request conversation"
        );
        assert_eq!(
            engine.native_sessions[&session].tokens,
            reference.native_sessions[&reference_session].tokens
        );
        assert!(engine.native_sessions[&session].poison.is_none());
        assert_eq!(engine.native_active_session, Some(session));
        same_physical_state(&mut engine, &mut reference)?;
        assert!(
            engine.take_committed_workflow_publications().is_empty(),
            "an interrupted response must not publish response-level final workflow output"
        );
        // Resume the same conversation, not merely another request on the
        // worker. Exact output and KV parity catch stale decoder state as well
        // as a logical-history-only restoration that superficially succeeds.
        let mut continuation = engine.native_sessions[&session].tokens.to_vec();
        continuation.push(5);
        let actual =
            engine.generate_in_session(session, request(continuation.clone(), 2, false))?;
        let expected =
            reference.generate_in_session(reference_session, request(continuation, 2, false))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        assert_eq!(
            engine.native_sessions[&session].tokens,
            reference.native_sessions[&reference_session].tokens
        );
        same_physical_state(&mut engine, &mut reference)?;
        Ok(())
    }

    #[test]
    fn named_stream_callback_cancel_preserves_committed_prefix_and_continuation()
    -> anyhow::Result<()> {
        check_named_session_after_first_committed_callback(true)
    }

    #[test]
    fn named_stream_callback_error_preserves_committed_prefix_and_continuation()
    -> anyhow::Result<()> {
        check_named_session_after_first_committed_callback(false)
    }
    #[test]
    fn native_probability_fork_budget_failure_restores_named_and_cached_state_before_retry()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
        for name in [
            "model.onnx.textproto",
            "inference_metadata.yaml",
            "tokenizer.json",
        ] {
            std::fs::copy(fixture.join(name), root.path().join(name))?;
        }
        let path = root.path().join("tokenizer.json");
        let mut tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        tokenizer["decoder"] = serde_json::json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":""},"content":"|"}]});
        std::fs::write(path, serde_json::to_vec(&tokenizer)?)?;
        let load = || {
            Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    limits: crate::ResourceLimits {
                        host_ram_limit: crate::ResourceLimit::Bytes(32 * 1024 * 1024),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
        };
        for named in [false, true] {
            let mut engine = load()?;
            let mut reference = load()?;
            let session = named.then(|| engine.create_session()).transpose()?;
            let reference_session = named.then(|| reference.create_session()).transpose()?;
            let mut prompt = vec![4];
            if let (Some(session), Some(control_session)) = (session, reference_session) {
                let mut warm = request(prompt.clone(), 1, false);
                warm.options.max_constraint_bytes = 4096;
                engine.generate_in_session(session, warm.clone())?;
                reference.generate_in_session(control_session, warm)?;
                prompt = engine.native_sessions[&session].tokens.to_vec();
                prompt.push(5);
            }
            let before = session.map(|id| engine.native_sessions[&id].tokens.clone());
            let physical_before = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let mut scored = request(prompt.clone(), 1, false);
            // 4KiB response cap keeps the actual required workspace small.
            scored.options.max_constraint_bytes = 4096;
            scored.options.top_logprobs = Some(2);
            scored.options.logprob_source = crate::config::LogprobSource::Model;
            let expected = match reference_session {
                Some(id) => reference.generate_in_session(id, scored.clone())?,
                None => reference.generate(scored.clone())?,
            };
            let scope = engine.processor_allocation_scope()?;
            let tokenizer = engine.tokenizer.as_ref().unwrap();
            let required = crate::canonical_decode_bound::TokenPrefixBudget::default()
                .extended(tokenizer, expected.token_ids[0], &scope)?
                .fork_bytes(tokenizer)?;
            let free = u64::try_from(
                required
                    .checked_sub(1)
                    .context("candidate fork must require a nonempty payload grant")?,
            )?;

            let pressure = Arc::new(std::sync::Mutex::new(None));
            let held = pressure.clone();
            let forwards = Arc::new(AtomicUsize::new(0));
            let observed = forwards.clone();
            let control = crate::GenerationControl::new().with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::AfterDecoderForward {
                    observed.fetch_add(1, Ordering::SeqCst);
                    let available = scope
                        .memory_governor()
                        .available(nxrt_memory_api::Tier::Host);
                    let bytes = available.checked_sub(free).context(
                        "probability fixture requires room for a real bounded pressure allocation",
                    )?;
                    *held.lock().unwrap() = Some(scope.allocate::<u8>(
                        usize::try_from(bytes)?,
                        crate::ProcessorAllocationRole::Scratch,
                    )?);
                }
                Ok(())
            });
            let mut callbacks = 0;
            let mut callback = |_| {
                callbacks += 1;
                Ok(())
            };
            let error = match session {
                Some(id) => engine.generate_in_session_with_tool_policy_callbacks(
                    id,
                    scored.clone(),
                    ToolCallPolicy::Disabled,
                    Some(control),
                    None,
                    Some(&mut callback),
                ),
                None => engine.generate_with_tool_policy_callbacks(
                    scored.clone(),
                    ToolCallPolicy::Disabled,
                    Some(control),
                    None,
                    Some(&mut callback),
                ),
            }
            .expect_err("a real top decoder fork must be denied before publication under pressure");
            assert!(
                format!("{error:#}").contains("admit contextual probability decoder fork"),
                "{error:#}"
            );
            assert_eq!(forwards.load(Ordering::SeqCst), 1);
            assert_eq!(callbacks, 0);
            if let Some(id) = session {
                assert_eq!(engine.native_sessions[&id].tokens, before.unwrap());
                assert!(engine.native_sessions[&id].poison.is_none());
            } else {
                assert!(
                    engine
                        .native_sessions
                        .values()
                        .all(|session| session.tokens.is_empty())
                );
            }
            drop(pressure.lock().unwrap().take());
            let physical_after = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(physical_after.len(), physical_before.len());
            assert_eq!(
                physical_after.host_contents(),
                physical_before.host_contents()
            );
            assert_eq!(
                physical_after.cpu_kv_snapshot(),
                physical_before.cpu_kv_snapshot()
            );
            let actual = match session {
                Some(id) => engine.generate_in_session(id, scored.clone())?,
                None => engine.generate(scored.clone())?,
            };
            assert_eq!(actual.token_ids, expected.token_ids);
            assert_eq!(actual.text, expected.text);
            assert_eq!(
                actual.logprobs, expected.logprobs,
                "retry must retain exact selected and contextual alternative text"
            );
            same_physical_state(&mut engine, &mut reference)?;
        }
        Ok(())
    }
    mod ngram_fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_ngram_decoder.rs"
        ));
    }
    fn ngram_engine(root: &Path, enabled: bool) -> anyhow::Result<Engine> {
        Engine::from_dir(
            root,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                speculative_mode: if enabled {
                    SpeculativeMode::NgramSimple(crate::NgramSimpleConfig::new(1, 2, 7)?)
                } else {
                    SpeculativeMode::None
                },
                limits: crate::ResourceLimits {
                    host_ram_limit: crate::ResourceLimit::Bytes(32 * 1024 * 1024),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
    }
    fn ngram_map_config(kind: crate::NgramMapKind) -> anyhow::Result<crate::NgramMapConfig> {
        Ok(crate::NgramMapConfig::new(
            kind,
            crate::NgramKeyWidth::new(1)?,
            crate::NgramDraftWidth::new(2)?,
            crate::NgramMapMinHits::new(1)?,
        ))
    }
    fn ngram_map_engine(root: &Path, mode: SpeculativeMode) -> anyhow::Result<Engine> {
        ngram_engine_with_proposer_budget(root, mode.clone(), &mode)
    }
    fn ngram_engine_with_proposer_budget(
        root: &Path,
        mode: SpeculativeMode,
        admitted: &SpeculativeMode,
    ) -> anyhow::Result<Engine> {
        let table_peak = if matches!(admitted, SpeculativeMode::NgramMod(_)) {
            2 * crate::NgramModConfig::TABLE_PAYLOAD_BYTES as u64
        } else {
            0
        };

        Engine::from_dir(
            root,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                speculative_mode: mode,
                limits: crate::ResourceLimits {
                    host_ram_limit: crate::ResourceLimit::Bytes(32 * 1024 * 1024 + table_peak),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
    }
    #[test]
    fn native_stateful_ngram_public_engine_routes_publish_matching_persistent_history()
    -> anyhow::Result<()> {
        let (root, cycle) = ngram_cycle_fixture()?;
        for config in [
            SpeculativeMode::NgramMap(ngram_map_config(crate::NgramMapKind::Key)?),
            SpeculativeMode::NgramMap(ngram_map_config(crate::NgramMapKind::KeyFourValues)?),
            SpeculativeMode::NgramMod(crate::NgramModConfig::new(
                crate::NgramModMatchWidth::new(1)?,
                crate::NgramModMinimumDraft::new(0)?,
                crate::NgramModMaximumDraft::new(2)?,
            )),
        ] {
            for inherited in [false, true] {
                for named in [false, true] {
                    for cold in [false, true] {
                        for stream in [false, true] {
                            let mode = if inherited {
                                config.clone()
                            } else {
                                SpeculativeMode::None
                            };
                            let mut engine = ngram_engine_with_proposer_budget(
                                root.path(),
                                mode.clone(),
                                &config,
                            )?;
                            assert_eq!(engine.resolved_speculative_mode(), &mode);
                            let session = named.then(|| engine.create_session()).transpose()?;
                            let mut prompt =
                                cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
                            for response in 0..2 {
                                let mut generation = request(prompt.clone(), 4, cold);
                                if !inherited {
                                    generation.options.speculative_mode = Some(config.clone());
                                }
                                let mut plain = generation.clone();
                                plain.options.speculative_mode = Some(SpeculativeMode::None);
                                let expected = ngram_engine(root.path(), false)?.generate(plain)?;
                                let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
                                let mut sink = RecordedBatchSink {
                                    batches: batches.clone(),
                                    cancel: None,
                                    reserve_count: 0,
                                    fail_at: None,
                                };
                                let result = if stream {
                                    engine.generate_committed_batches_with_tool_policy_sink(
                                        session,
                                        generation,
                                        ToolCallPolicy::Disabled,
                                        StreamingGenerationControl::new(),
                                        None,
                                        &mut sink,
                                    )?
                                } else if let Some(id) = session {
                                    engine.generate_in_session(id, generation)?
                                } else {
                                    engine.generate(generation)?
                                };
                                assert_eq!(
                                    result.token_ids, expected.token_ids,
                                    "{config:?} inherited={inherited} named={named} cold={cold} stream={stream} response={response}"
                                );
                                assert_eq!(result.text, expected.text);
                                let stats = engine.last_speculative_stats();
                                assert!(
                                    stats.proposed_tokens > 0 && stats.accepted_tokens > 0,
                                    "public {config:?} must execute actual verified drafts: {stats:?}"
                                );
                                if stream {
                                    let batches = batches.lock().unwrap();
                                    assert!(batches.iter().any(|batch| batch.len() > 1));
                                    let emitted = batches
                                        .iter()
                                        .flat_map(|batch| {
                                            batch.events().iter().map(|event| event.token_id)
                                        })
                                        .collect::<Vec<_>>();
                                    assert_eq!(emitted, result.token_ids.as_ref());
                                }
                                let id = session
                                    .unwrap_or_else(|| engine.native_default_session.unwrap());
                                let identity = engine.ensure_native_session_dispatchable(id)?;
                                let state = &engine.native_sessions[&id];
                                let map = state.ngram_checkpoint.as_ref().expect(
                                    "the public map path must install a committed checkpoint",
                                );
                                assert!(
                                    map.matching_checkpoint(
                                        identity,
                                        engine.native_session.as_ref().unwrap()
                                    )
                                    .is_some()
                                );
                                let mut full = prompt.clone();
                                full.extend_from_slice(&result.token_ids);
                                assert_eq!(state.tokens.as_ref(), full);
                                prompt = full;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn native_ngram_strategy_changes_keep_algorithm_and_physical_history_bound()
    -> anyhow::Result<()> {
        let (root, cycle) = ngram_cycle_fixture()?;
        ngram_fixture::extend_context(root.path(), 18)?;
        let modulo = SpeculativeMode::NgramMod(crate::NgramModConfig::new(
            crate::NgramModMatchWidth::new(1)?,
            crate::NgramModMinimumDraft::new(0)?,
            crate::NgramModMaximumDraft::new(2)?,
        ));
        let mut engine = ngram_map_engine(root.path(), modulo.clone())?;
        let session = engine.create_session()?;
        let mut prompt = cycle.iter().copied().cycle().take(9).collect::<Vec<_>>();
        for mode in [
            SpeculativeMode::NgramMap(ngram_map_config(crate::NgramMapKind::Key)?),
            modulo,
            SpeculativeMode::NgramMap(ngram_map_config(crate::NgramMapKind::KeyFourValues)?),
        ] {
            let mut generation = request(prompt.clone(), 3, false);
            generation.options.speculative_mode = Some(mode.clone());
            let mut plain = generation.clone();
            plain.options.speculative_mode = Some(SpeculativeMode::None);
            let expected = ngram_engine(root.path(), false)?.generate(plain)?;
            let result = engine.generate_in_session(session, generation)?;
            assert_eq!(result.token_ids, expected.token_ids, "{mode:?}");
            assert_eq!(result.text, expected.text);
            let stats = engine.last_speculative_stats();
            assert!(
                stats.proposed_tokens > 0 && stats.accepted_tokens > 0,
                "{mode:?}: {stats:?}"
            );
            let identity = engine.ensure_native_session_dispatchable(session)?;
            let state = &engine.native_sessions[&session];
            let checkpoint = state
                .ngram_checkpoint
                .as_ref()
                .unwrap()
                .matching_checkpoint(identity, engine.native_session.as_ref().unwrap())
                .unwrap();
            assert_eq!(
                checkpoint.as_mod().is_some(),
                matches!(mode, SpeculativeMode::NgramMod(_))
            );
            assert_eq!(
                checkpoint.as_map().is_some(),
                matches!(mode, SpeculativeMode::NgramMap(_))
            );
            prompt.extend_from_slice(&result.token_ids);
            assert_eq!(state.tokens.as_ref(), prompt);
        }
        Ok(())
    }

    #[test]
    fn native_modulo_clone_quota_error_preserves_history_and_plain_retry() -> anyhow::Result<()> {
        let (root, cycle) = ngram_cycle_fixture()?;
        let mode = SpeculativeMode::NgramMod(crate::NgramModConfig::new(
            crate::NgramModMatchWidth::new(1)?,
            crate::NgramModMinimumDraft::new(0)?,
            crate::NgramModMaximumDraft::new(2)?,
        ));
        // Deliberately admit only one table plus normal execution overhead.
        // The second response must refuse its full old+new table peak.
        let mut engine = ngram_engine_with_proposer_budget(
            root.path(),
            SpeculativeMode::None,
            &SpeculativeMode::None,
        )?;
        let mut prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
        let mut first = request(prompt.clone(), 3, false);
        first.options.speculative_mode = Some(mode.clone());
        let first = engine.generate(first)?;
        assert!(engine.last_speculative_stats().accepted_tokens > 0);
        prompt.extend_from_slice(&first.token_ids);
        let id = engine.native_default_session.unwrap();
        let baseline = engine.native_sessions[&id].tokens.clone();
        let active = engine.native_active_session;
        let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let mut refused = request(prompt.clone(), 3, false);
        refused.options.speculative_mode = Some(mode);
        let error = engine
            .generate(refused)
            .expect_err("a second full table cannot fit in 32 MiB");
        let message = format!("{error:#}");
        assert!(
            message.contains("ngram-mod") && message.contains("cannot reserve 16777216 bytes"),
            "{message}"
        );
        assert!(
            !message.contains("ONNX_GENAI_BACKEND=ort"),
            "a Host quota refusal must not recommend an unsupported backend: {message}"
        );
        assert_eq!(engine.native_sessions[&id].tokens, baseline);
        assert_eq!(engine.native_active_session, active);
        let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(before.len(), after.len());
        assert_eq!(before.host_contents(), after.host_contents());
        assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
        let mut plain = request(prompt, 3, false);
        plain.options.speculative_mode = Some(SpeculativeMode::None);
        let expected = ngram_engine(root.path(), false)?.generate(plain.clone())?;
        let actual = engine.generate(plain)?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        assert_eq!(engine.last_speculative_stats(), SpeculativeStats::default());
        Ok(())
    }

    #[test]
    fn native_cold_postcommit_callback_error_keeps_committed_cache_and_checkpoint()
    -> anyhow::Result<()> {
        let (root, cycle) = ngram_cycle_fixture()?;
        let mode = SpeculativeMode::NgramMod(crate::NgramModConfig::new(
            crate::NgramModMatchWidth::new(1)?,
            crate::NgramModMinimumDraft::new(0)?,
            crate::NgramModMaximumDraft::new(2)?,
        ));
        let mut engine = ngram_map_engine(root.path(), mode.clone())?;
        let mut reference = ngram_engine(root.path(), false)?;
        let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
        let mut generation = request(prompt.clone(), 3, true);
        generation.options.speculative_mode = Some(mode);
        let mut plain = generation.clone();
        plain.options.speculative_mode = Some(SpeculativeMode::None);
        let expected = reference.generate(plain)?;
        let mut delivered = 0;
        let error = engine
            .generate_with_tool_policy_callbacks(
                generation,
                ToolCallPolicy::Disabled,
                None,
                None,
                Some(&mut |_| {
                    delivered += 1;
                    anyhow::bail!("intentional buffered postcommit callback failure")
                }),
            )
            .expect_err(
                "delivery failure must report an error after the whole buffered turn commits",
            );
        assert!(format!("{error:#}").contains("intentional buffered postcommit callback failure"));
        assert_eq!(delivered, 1);
        let id = engine.native_default_session.unwrap();
        assert_eq!(engine.native_active_session, Some(id));
        let mut history = prompt;
        history.extend_from_slice(&expected.token_ids);
        assert_eq!(engine.native_sessions[&id].tokens.as_ref(), history);
        assert!(engine.native_sessions[&id].poison.is_none());
        let identity = engine.ensure_native_session_dispatchable(id)?;
        assert!(
            engine.native_sessions[&id]
                .ngram_checkpoint
                .as_ref()
                .unwrap()
                .matching_checkpoint(identity, engine.native_session.as_ref().unwrap())
                .unwrap()
                .as_mod()
                .is_some()
        );
        assert!(engine.last_speculative_stats().accepted_tokens > 0);
        let mut continuation = request(history, 3, false);
        continuation.options.speculative_mode = Some(SpeculativeMode::None);
        let actual = engine.generate(continuation.clone())?;
        let expected = reference.generate(continuation)?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        Ok(())
    }

    #[test]
    fn native_modulo_clone_quota_preflight_preserves_named_and_streamed_physical_state()
    -> anyhow::Result<()> {
        let (root, cycle) = ngram_cycle_fixture()?;
        let mode = SpeculativeMode::NgramMod(crate::NgramModConfig::new(
            crate::NgramModMatchWidth::new(1)?,
            crate::NgramModMinimumDraft::new(0)?,
            crate::NgramModMaximumDraft::new(2)?,
        ));
        for (named, streaming, cold) in [
            (true, false, false),
            (false, true, false),
            (true, true, false),
            (false, true, true),
            (true, true, true),
        ] {
            let mut engine = ngram_engine_with_proposer_budget(
                root.path(),
                SpeculativeMode::None,
                &SpeculativeMode::None,
            )?;
            let session = named.then(|| engine.create_session()).transpose()?;
            let mut prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
            let mut first = request(prompt.clone(), 3, false);
            first.options.speculative_mode = Some(mode.clone());
            let first = match session {
                Some(id) => engine.generate_in_session(id, first)?,
                None => engine.generate(first)?,
            };
            assert!(engine.last_speculative_stats().accepted_tokens > 0);
            prompt.extend_from_slice(&first.token_ids);
            let id = session.unwrap_or_else(|| engine.native_default_session.unwrap());
            let baseline = engine.native_sessions[&id].tokens.clone();
            let active = engine.native_active_session;
            let statistics = engine.last_speculative_stats();
            let identity = engine.ensure_native_session_dispatchable(id)?;
            let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut sink = RecordedBatchSink {
                batches: batches.clone(),
                cancel: None,
                reserve_count: 0,
                fail_at: None,
            };
            let mut refused = request(prompt.clone(), 3, cold);
            refused.options.speculative_mode = Some(mode.clone());
            let error = if streaming {
                engine.generate_committed_batches_with_tool_policy_sink(
                    session,
                    refused,
                    ToolCallPolicy::Disabled,
                    StreamingGenerationControl::new(),
                    None,
                    &mut sink,
                )
            } else {
                engine.generate_in_session(id, refused)
            }
            .expect_err("isolated working table cannot fit beside the committed modulo table");
            let message = format!("{error:#}");
            assert!(
                message.contains("ngram-mod") && message.contains("cannot reserve 16777216 bytes"),
                "named={named} streaming={streaming} cold={cold}: {message}"
            );
            assert!(!message.contains("ONNX_GENAI_BACKEND=ort"), "{message}");
            assert_eq!(
                sink.reserve_count, 0,
                "preflight must precede queue admission"
            );
            assert!(batches.lock().unwrap().is_empty());
            assert_eq!(engine.native_active_session, active);
            assert_eq!(engine.last_speculative_stats(), statistics);
            let state = &engine.native_sessions[&id];
            assert_eq!(state.tokens, baseline);
            assert!(state.poison.is_none());
            assert!(
                state
                    .ngram_checkpoint
                    .as_ref()
                    .unwrap()
                    .matching_checkpoint(identity, engine.native_session.as_ref().unwrap())
                    .unwrap()
                    .as_mod()
                    .is_some(),
                "preflight rejection must retain the committed healthy proposer"
            );
            let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(before.len(), after.len());
            assert_eq!(before.host_contents(), after.host_contents());
            assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
            let mut plain = request(prompt, 3, false);
            plain.options.speculative_mode = Some(SpeculativeMode::None);
            let expected = ngram_engine(root.path(), false)?.generate(plain.clone())?;
            let actual = match session {
                Some(id) => engine.generate_in_session(id, plain)?,
                None => engine.generate(plain)?,
            };
            assert_eq!(actual.token_ids, expected.token_ids);
            assert_eq!(actual.text, expected.text);
            assert_eq!(engine.last_speculative_stats(), SpeculativeStats::default());
        }
        Ok(())
    }

    #[test]
    fn native_ngram_mod_reset_none_and_zero_maximum_keep_ordinary_selection() -> anyhow::Result<()>
    {
        let (root, cycle) = ngram_cycle_fixture()?;
        let config = crate::NgramModConfig::new(
            crate::NgramModMatchWidth::new(1)?,
            crate::NgramModMinimumDraft::new(0)?,
            crate::NgramModMaximumDraft::new(2)?,
        );
        let mut engine = ngram_map_engine(root.path(), SpeculativeMode::NgramMod(config))?;
        let session = engine.create_session()?;
        let generation = request(cycle.iter().copied().cycle().take(6).collect(), 3, false);
        engine.generate_in_session(session, generation.clone())?;
        assert!(engine.native_sessions[&session].ngram_checkpoint.is_some());
        engine.reset_session(session)?;
        assert!(engine.native_sessions[&session].ngram_checkpoint.is_none());
        let zero = crate::NgramModConfig::new(
            crate::NgramModMatchWidth::new(1)?,
            crate::NgramModMinimumDraft::new(1024)?,
            crate::NgramModMaximumDraft::new(0)?,
        );
        for mode in [SpeculativeMode::None, SpeculativeMode::NgramMod(zero)] {
            let mut actual_request = generation.clone();
            actual_request.options.speculative_mode = Some(mode);
            let mut plain = actual_request.clone();
            plain.options.speculative_mode = Some(SpeculativeMode::None);
            let expected = ngram_engine(root.path(), false)?.generate(plain)?;
            let actual = engine.generate_in_session(session, actual_request)?;
            assert_eq!(actual.token_ids, expected.token_ids);
            assert_eq!(actual.text, expected.text);
            assert_eq!(engine.last_speculative_stats(), SpeculativeStats::default());
            assert!(engine.native_sessions[&session].ngram_checkpoint.is_none());
        }
        Ok(())
    }

    #[test]
    fn modulo_ort_request_refuses_before_admission_and_keeps_ordinary_retry() -> anyhow::Result<()>
    {
        let (root, cycle) = ngram_cycle_fixture()?;
        let mode = SpeculativeMode::NgramMod(crate::NgramModConfig::default());
        let load = Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Ort,
                speculative_mode: mode.clone(),
                ..Default::default()
            },
        )
        .err()
        .expect("ORT cannot own a Native modulo table");
        assert!(format!("{load:#}").contains("ngram-mod requires an ordinary Native decoder"));
        let mut engine = Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Ort,
                ..Default::default()
            },
        )?;
        let mut generation = request(cycle.iter().copied().cycle().take(6).collect(), 3, false);
        generation.options.speculative_mode = Some(mode);
        let mut admissions = 0;
        let error = engine
            .generate_with_callbacks(generation.clone(), Some(&mut || admissions += 1), None)
            .expect_err("a request override must refuse before the callback");
        assert!(format!("{error:#}").contains("ngram-mod requires an ordinary Native decoder"));
        assert_eq!(admissions, 0);
        generation.options.speculative_mode = Some(SpeculativeMode::None);
        let expected = Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Ort,
                ..Default::default()
            },
        )?
        .generate(generation.clone())?;
        let actual = engine.generate(generation)?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        Ok(())
    }

    #[test]
    fn native_ngram_map_explicit_none_and_reset_preserve_ordinary_execution() -> anyhow::Result<()>
    {
        let (root, cycle) = ngram_cycle_fixture()?;
        for kind in [crate::NgramMapKind::Key, crate::NgramMapKind::KeyFourValues] {
            let mut engine = ngram_map_engine(
                root.path(),
                SpeculativeMode::NgramMap(ngram_map_config(kind)?),
            )?;
            let id = engine.create_session()?;
            let generation = request(cycle.iter().copied().cycle().take(6).collect(), 4, false);
            engine.generate_in_session(id, generation.clone())?;
            assert!(engine.native_sessions[&id].ngram_checkpoint.is_some());
            engine.reset_session(id)?;
            assert!(engine.native_sessions[&id].ngram_checkpoint.is_none());
            let mut ordinary = generation;
            ordinary.options.speculative_mode = Some(SpeculativeMode::None);
            let expected = ngram_engine(root.path(), false)?.generate(ordinary.clone())?;
            let actual = engine.generate_in_session(id, ordinary)?;
            assert_eq!(actual.token_ids, expected.token_ids);
            assert_eq!(engine.last_speculative_stats(), SpeculativeStats::default());
            assert!(engine.native_sessions[&id].ngram_checkpoint.is_none());
        }
        Ok(())
    }

    #[test]
    fn ngram_map_ort_configuration_and_request_refusal_leave_healthy_ordinary_retry()
    -> anyhow::Result<()> {
        let (root, cycle) = ngram_cycle_fixture()?;
        for kind in [crate::NgramMapKind::Key, crate::NgramMapKind::KeyFourValues] {
            let config = ngram_map_config(kind)?;
            let error = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Ort,
                    speculative_mode: SpeculativeMode::NgramMap(config),
                    ..Default::default()
                },
            )
            .err()
            .expect("ORT must not silently ignore a configured Native map");
            assert!(
                format!("{error:#}").contains("requires an ordinary Native decoder"),
                "{error:#}"
            );
            let mut engine = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Ort,
                    ..Default::default()
                },
            )?;
            let mut generation = request(cycle.iter().copied().cycle().take(6).collect(), 4, false);
            generation.options.speculative_mode = Some(SpeculativeMode::NgramMap(config));
            let mut admitted = 0;
            let error = engine
                .generate_with_callbacks(generation.clone(), Some(&mut || admitted += 1), None)
                .expect_err("unsupported map must fail before admitting ORT work");
            assert!(
                format!("{error:#}").contains("requires an ordinary Native decoder"),
                "{error:#}"
            );
            assert_eq!(admitted, 0);
            generation.options.speculative_mode = Some(SpeculativeMode::None);
            let actual = engine.generate(generation.clone())?;
            let expected = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Ort,
                    ..Default::default()
                },
            )?
            .generate(generation)?;
            assert_eq!(actual.token_ids, expected.token_ids);
        }
        Ok(())
    }

    struct RecordedBatchSink {
        batches: Arc<std::sync::Mutex<Vec<crate::CommittedTokenBatch>>>,
        cancel: Option<StreamingGenerationControl>,
        reserve_count: usize,
        fail_at: Option<usize>,
    }
    struct RecordedBatchPermit {
        batches: Arc<std::sync::Mutex<Vec<crate::CommittedTokenBatch>>>,
        cancel: Option<StreamingGenerationControl>,
    }
    impl crate::TokenBatchPermit for RecordedBatchPermit {
        fn publish(self: Box<Self>, batch: crate::CommittedTokenBatch) {
            self.batches.lock().unwrap().push(batch);
            if let Some(control) = self.cancel {
                control.cancel();
            }
        }
    }
    impl crate::TokenBatchSink for RecordedBatchSink {
        fn reserve(&mut self) -> anyhow::Result<Box<dyn crate::TokenBatchPermit>> {
            self.reserve_count += 1;
            anyhow::ensure!(
                self.fail_at != Some(self.reserve_count),
                "intentional precommit batch queue refusal"
            );
            Ok(Box::new(RecordedBatchPermit {
                batches: self.batches.clone(),
                cancel: self.cancel.clone(),
            }))
        }
    }
    #[test]
    fn native_ngram_batch_cancel_queue_refusal_and_forward_error_preserve_named_and_cached_prefix()
    -> anyhow::Result<()> {
        let (root, cycle) = ngram_cycle_fixture()?;
        let token = cycle[0];
        for named in [false, true] {
            for mode in ["cancel", "queue", "forward", "verify_cancel"] {
                let mut engine = ngram_engine(root.path(), true)?;
                let mut reference = ngram_engine(root.path(), false)?;
                let session = named.then(|| engine.create_session()).transpose()?;
                let reference_session = named.then(|| reference.create_session()).transpose()?;
                if let (Some(id), Some(reference_id)) = (session, reference_session) {
                    let mut warm = request(vec![token], 1, false);
                    warm.options.speculative_mode = Some(SpeculativeMode::None);
                    engine.generate_in_session(id, warm.clone())?;
                    reference.generate_in_session(reference_id, warm)?;
                }
                let forwards = Arc::new(AtomicUsize::new(0));
                let observed = forwards.clone();
                let verifier_blocks = Arc::new(AtomicUsize::new(0));
                let completed_verifiers = verifier_blocks.clone();
                let fail_forward = mode == "forward";
                let cancel_verifier = mode == "verify_cancel";
                let cancelled = Arc::new(AtomicBool::new(false));
                let probe = cancelled.clone();
                let authority = crate::GenerationControl::from_cancellation_probe(move || {
                    probe.load(Ordering::Acquire)
                })
                .with_checkpoint(move |boundary| {
                    if boundary == GenerationBoundary::AfterDecoderForward {
                        observed.fetch_add(1, Ordering::SeqCst);
                        anyhow::ensure!(
                            !fail_forward || completed_verifiers.load(Ordering::SeqCst) == 0,
                            "intentional second block Native forward fault"
                        );
                    }
                    if boundary == GenerationBoundary::AfterVerifier {
                        let block = completed_verifiers.fetch_add(1, Ordering::SeqCst) + 1;
                        if cancel_verifier && block == 2 {
                            cancelled.store(true, Ordering::Release);
                        }
                    }
                    Ok(())
                })
                .into_streaming()?;
                let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
                let mut sink = RecordedBatchSink {
                    batches: batches.clone(),
                    cancel: (mode == "cancel").then(|| authority.clone()),
                    reserve_count: 0,
                    fail_at: (mode == "queue").then_some(2),
                };
                let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
                let error = engine.generate_committed_batches_with_tool_policy_sink(session, request(prompt.clone(), 6, false), ToolCallPolicy::Disabled, authority, None, &mut sink).expect_err("interrupted second quantum must stop without rolling back its durable first batch");
                match mode {
                    "cancel" | "verify_cancel" => assert!(
                        error.downcast_ref::<GenerationCancelled>().is_some(),
                        "{error:#}"
                    ),
                    "queue" => assert!(
                        format!("{error:#}").contains("batch queue refusal"),
                        "{error:#}"
                    ),
                    _ => assert!(
                        format!("{error:#}").contains("second block Native forward fault"),
                        "{error:#}"
                    ),
                }
                let batches = batches.lock().unwrap();
                assert_eq!(batches.len(), 1, "only one complete durable batch");
                assert!(
                    batches[0].len() > 1,
                    "must exercise a real verified multi-token block"
                );
                let ids = batches[0]
                    .events()
                    .iter()
                    .map(|event| event.token_id)
                    .collect::<Vec<_>>();
                assert_eq!(
                    ids,
                    vec![cycle[0], cycle[1], cycle[2]],
                    "sequential N=1 M=2 emits its guaranteed seed and two actually verified copies; the final selected token stays pending"
                );
                assert!(
                    engine.last_speculative_stats().accepted_tokens > 1,
                    "single-token callbacks cannot satisfy this test"
                );
                let expected = match reference_session {
                    Some(id) => reference
                        .generate_in_session(id, request(prompt.clone(), ids.len(), false))?,
                    None => reference.generate(request(prompt.clone(), ids.len(), false))?,
                };
                assert_eq!(ids.as_slice(), expected.token_ids.as_ref());
                let logical = session.map_or_else(
                    || {
                        engine
                            .native_sessions
                            .values()
                            .find(|state| !state.tokens.is_empty())
                            .unwrap()
                            .tokens
                            .clone()
                    },
                    |id| engine.native_sessions[&id].tokens.clone(),
                );
                let mut expected_history = prompt.clone();
                expected_history.extend_from_slice(&ids);
                assert_eq!(logical.as_ref(), expected_history.as_slice());
                let mut oracle = cycle_physical_oracle(root.path(), cycle, named, &prompt, 2)?;
                eprintln!(
                    "NGRAM_TRANSACTION_BOUNDARY mode={mode} named={named} cursor={} oracle={}",
                    engine.native_session.as_ref().unwrap().current_len(),
                    oracle.native_session.as_ref().unwrap().current_len()
                );
                same_physical_state(&mut engine, &mut oracle)?;
                assert!(
                    engine.take_committed_workflow_publications().is_empty(),
                    "an interrupted response has no final publications"
                );
                drop(batches);
                let mut continuation = expected_history;
                continuation.push(token);
                let mut retry = request(continuation, 1, false);
                retry.options.speculative_mode = Some(SpeculativeMode::None);
                let mut resumed_ids = match &retry.prompt {
                    GeneratePrompt::TokenIds(tokens) => tokens.clone(),
                    _ => anyhow::bail!("synthetic continuation must retain exact token ids"),
                };
                let actual = match session {
                    Some(id) => engine.generate_in_session(id, retry.clone())?,
                    None => engine.generate(retry.clone())?,
                };
                assert_eq!(
                    actual.prefix_cache_hit_len,
                    prompt.len() + ids.len() - 1,
                    "explicit None is a warm continuation, not an implicit cold replay: mode={mode} named={named}"
                );
                let control = match reference_session {
                    Some(id) => reference.generate_in_session(id, retry)?,
                    None => reference.generate(retry)?,
                };
                assert_eq!(actual.token_ids, control.token_ids);
                assert_eq!(actual.text, control.text);
                let past = oracle.native_session.as_ref().unwrap().current_len();
                oracle
                    .native_session
                    .as_mut()
                    .unwrap()
                    .decode(&[cycle[2], token], past)?;
                eprintln!(
                    "NGRAM_TRANSACTION_BOUNDARY mode={mode} named={named} cursor={} oracle={}",
                    engine.native_session.as_ref().unwrap().current_len(),
                    oracle.native_session.as_ref().unwrap().current_len()
                );
                same_physical_state(&mut engine, &mut oracle)?;
                resumed_ids.extend_from_slice(&actual.token_ids);
                resumed_ids.push(token);
                let before_resume = engine.native_session.as_ref().unwrap().current_len();
                let resume_request = request(resumed_ids.clone(), 3, false);
                let resumed = match session {
                    Some(id) => engine.generate_in_session(id, resume_request.clone())?,
                    None => engine.generate(resume_request.clone())?,
                };
                let expected = match reference_session {
                    Some(id) => reference.generate_in_session(id, resume_request)?,
                    None => reference.generate(resume_request)?,
                };
                assert_eq!(
                    resumed.prefix_cache_hit_len, before_resume,
                    "re-enabled proposer must continue the real target prefix: mode={mode} named={named}"
                );
                assert!(engine.last_speculative_stats().verification_steps > 0);
                assert_eq!(resumed.token_ids, expected.token_ids);
                assert_eq!(resumed.text, expected.text);
                let native = oracle.native_session.as_mut().unwrap();
                native.decode(&resumed_ids[before_resume..], before_resume)?;
                for &selected in resumed.token_ids.iter().take(resumed.token_ids.len() - 1) {
                    native.decode(&[selected], native.current_len())?;
                }
                same_physical_state(&mut engine, &mut oracle)?;
            }
        }
        Ok(())
    }
    #[test]
    fn native_ngram_intermediate_budget_refusal_after_forward_has_no_batch_and_recovers_state()
    -> anyhow::Result<()> {
        assert_native_ngram_publication_pressure(SpeculativeMode::NgramSimple(
            crate::NgramSimpleConfig::new(1, 2, 7)?,
        ))
    }
    #[test]
    fn native_ngram_map_intermediate_budget_refusal_restores_state_and_verifies_healthy_retry()
    -> anyhow::Result<()> {
        for kind in [crate::NgramMapKind::Key, crate::NgramMapKind::KeyFourValues] {
            assert_native_ngram_publication_pressure(SpeculativeMode::NgramMap(ngram_map_config(
                kind,
            )?))?;
        }
        Ok(())
    }
    #[test]
    fn native_ngram_mod_intermediate_budget_refusal_restores_state_and_verifies_healthy_retry()
    -> anyhow::Result<()> {
        assert_native_ngram_publication_pressure(SpeculativeMode::NgramMod(
            crate::NgramModConfig::new(
                crate::NgramModMatchWidth::new(1)?,
                crate::NgramModMinimumDraft::new(0)?,
                crate::NgramModMaximumDraft::new(2)?,
            ),
        ))
    }
    fn assert_native_ngram_publication_pressure(mode: SpeculativeMode) -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let token = ngram_fixture::build(
            root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )?;
        // Forward scratch can retire after pressure is installed. Give the
        // selected token a real, bounded publication payload larger than those
        // scratch credits; do not assume every already-funded batch must fail.
        let piece_bytes = 16 * 1024;
        let tokenizer_path = root.path().join("tokenizer.json");
        let mut tokenizer: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&tokenizer_path)?)?;
        let vocab = tokenizer["model"]["vocab"]
            .as_object_mut()
            .context("publication pressure fixture requires its declared vocabulary")?;
        let spelling = vocab
            .iter()
            .find(|(_, id)| id.as_u64() == Some(u64::from(token)))
            .map(|(spelling, _)| spelling.clone())
            .context("publication pressure fixture's selected token is absent")?;
        vocab.remove(&spelling);
        vocab.insert("q".repeat(piece_bytes), serde_json::Value::from(token));
        std::fs::write(tokenizer_path, serde_json::to_vec(&tokenizer)?)?;
        for named in [false, true] {
            let mut engine = ngram_map_engine(root.path(), mode.clone())?;
            // Byte-exact physical comparison requires the same verification
            // partition. Ordinary M=1 is a separate logical/text oracle.
            let mut reference = ngram_map_engine(root.path(), mode.clone())?;
            let session = named.then(|| engine.create_session()).transpose()?;
            let reference_session = named.then(|| reference.create_session()).transpose()?;
            if let (Some(id), Some(reference_id)) = (session, reference_session) {
                let mut warm = request(vec![token], 1, false);
                warm.options.speculative_mode = Some(SpeculativeMode::None);
                engine.generate_in_session(id, warm.clone())?;
                reference.generate_in_session(reference_id, warm)?;
            }
            let baseline = session.map(|id| engine.native_sessions[&id].tokens.clone());
            let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let scope = engine.processor_allocation_scope()?;
            let pressure = Arc::new(std::sync::Mutex::new(None));
            let held = pressure.clone();
            let forwards = Arc::new(AtomicUsize::new(0));
            let observed = forwards.clone();
            let authority = crate::GenerationControl::new()
                .with_checkpoint(move |boundary| {
                    if boundary == GenerationBoundary::AfterDecoderForward {
                        observed.fetch_add(1, Ordering::SeqCst);
                    }
                    // After the first real verifier forward, a selected token still
                    // needs its admitted text payload. Refuse that work before
                    // any provisional event can reach the durable batch.
                    if boundary == GenerationBoundary::AfterDecoderForward
                        && observed.load(Ordering::SeqCst) == 2
                    {
                        let available = scope
                            .memory_governor()
                            .available(nxrt_memory_api::Tier::Host);
                        anyhow::ensure!(available > 0, "pressure fixture needs positive real canonical headroom before it can exhaust it");
                        *held.lock().unwrap() = Some(scope.reserve_external(
                            available,
                            crate::ProcessorAllocationRole::Scratch,
                        )?);
                        anyhow::ensure!(scope.memory_governor().available(nxrt_memory_api::Tier::Host) == 0, "real canonical Host headroom must be exhausted before publication admission");
                    }
                    Ok(())
                })
                .into_streaming()?;
            let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut sink = RecordedBatchSink {
                batches: batches.clone(),
                cancel: None,
                reserve_count: 0,
                fail_at: None,
            };
            let mut generation = request(vec![token; 6], 6, false);
            generation.options.max_constraint_bytes = piece_bytes * 8;
            let error = engine
                .generate_committed_batches_with_tool_policy_sink(
                    session,
                    generation.clone(),
                    ToolCallPolicy::Disabled,
                    authority,
                    None,
                    &mut sink,
                )
                .expect_err("real governed pressure after forward must refuse unpublished work");
            assert_eq!(
                forwards.load(Ordering::SeqCst),
                2,
                "prefill plus one real one-token verifier forward must precede pressure: {error:#}"
            );
            let diagnostic = format!("{error:#}");
            assert!(
                diagnostic.contains("shared Host/process capacity before allocation")
                    && diagnostic.contains("headroom"),
                "must refuse real governed capacity admission, not a synthetic checkpoint error: {diagnostic}"
            );
            let published = batches
                .lock()
                .unwrap()
                .iter()
                .map(|batch| {
                    batch
                        .events()
                        .iter()
                        .map(|event| event.token_id)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            assert!(
                published.is_empty(),
                "named={named}: quota refusal must precede every batch; published={published:?}; stats={:?}; {diagnostic}",
                engine.last_speculative_stats()
            );
            assert!(
                pressure.lock().unwrap().is_some(),
                "the real pressure owner must be acquired before the subsequent publication refusal: {error:#}"
            );
            if let Some(id) = session {
                assert_eq!(engine.native_sessions[&id].tokens, baseline.unwrap());
                assert!(engine.native_sessions[&id].poison.is_none());
                assert!(engine.native_sessions[&id].ngram_checkpoint.is_none());
            } else {
                assert!(
                    engine
                        .native_sessions
                        .values()
                        .all(|state| state.tokens.is_empty() && state.ngram_checkpoint.is_none())
                );
            }
            drop(pressure.lock().unwrap().take());
            let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(before.len(), after.len());
            assert_eq!(before.host_contents(), after.host_contents());
            assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
            let actual = match session {
                Some(id) => engine.generate_in_session(id, generation.clone())?,
                None => engine.generate(generation.clone())?,
            };
            let ordinary = ngram_engine(root.path(), false)?.generate(generation.clone())?;
            assert_eq!(actual.token_ids, ordinary.token_ids);
            assert_eq!(actual.text, ordinary.text);
            let expected = match reference_session {
                Some(id) => reference.generate_in_session(id, generation)?,
                None => reference.generate(generation)?,
            };
            assert_eq!(actual.token_ids, expected.token_ids);
            assert_eq!(actual.text, expected.text);
            let stats = engine.last_speculative_stats();
            assert!(
                stats.proposed_tokens > 0 && stats.accepted_tokens > 0,
                "healthy retry must execute the configured strategy {mode:?}: {stats:?}"
            );
            if matches!(
                mode,
                SpeculativeMode::NgramMap(_) | SpeculativeMode::NgramMod(_)
            ) {
                let id = session.unwrap_or_else(|| engine.native_default_session.unwrap());
                let identity = engine.ensure_native_session_dispatchable(id)?;
                let map = engine.native_sessions[&id]
                    .ngram_checkpoint
                    .as_ref()
                    .expect("healthy map retry must install its real committed checkpoint");
                assert!(
                    map.matching_checkpoint(identity, engine.native_session.as_ref().unwrap())
                        .is_some()
                );
            }
            same_physical_state(&mut engine, &mut reference)?;
        }
        Ok(())
    }
    #[test]
    fn metadata_mtp_explicit_none_stream_stays_single_token_and_disables_proposer_execution()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        ngram_fixture::copy_tree(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full"),
            root.path(),
        )?;
        let path = root.path().join("inference_metadata.yaml");
        let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&path)?)?;
        // The synthetic target is still independently verified greedily. This
        // authored opt-in exercises automatic loading, not a named-model rule.
        metadata["speculative"]["distribution_preserving"] = serde_yaml::Value::Bool(true);
        std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
        let load = |auto_enable_mtp| {
            Engine::from_dir(
                root.path(),
                EngineConfig {
                    native_device: Some(NativeDecodeDevice::Cpu),
                    auto_enable_mtp,
                    ..Default::default()
                },
            )
        };
        let mut enabled = load(true)?;
        let mut disabled = load(false)?;
        assert!(
            enabled.native_proposer.is_some()
                && matches!(enabled.speculative_mode, SpeculativeMode::Mtp(_)),
            "the control must actually auto-load a declared MTP head"
        );
        assert!(
            disabled.native_proposer.is_none()
                && disabled.speculative_mode == SpeculativeMode::None,
            "explicit none must disable auto-loading, not merely hide its counters"
        );
        let generation = request(vec![0, 1], 3, false);
        let expected = disabled.generate(generation.clone())?;
        assert_eq!(
            disabled.last_speculative_stats(),
            SpeculativeStats::default()
        );
        enabled.generate(generation.clone())?;
        assert!(
            enabled.last_speculative_stats().verification_steps > 0,
            "positive control must run the real MTP verifier"
        );
        let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut sink = RecordedBatchSink {
            batches: batches.clone(),
            cancel: None,
            reserve_count: 0,
            fail_at: None,
        };
        let mut explicit_none = generation;
        explicit_none.options.speculative_mode = Some(SpeculativeMode::None);
        let actual = enabled.generate_committed_batches_with_tool_policy_sink(
            None,
            explicit_none,
            ToolCallPolicy::Disabled,
            StreamingGenerationControl::new(),
            None,
            &mut sink,
        )?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        assert_eq!(
            enabled.last_speculative_stats(),
            SpeculativeStats::default(),
            "explicit none must not execute an automatically loaded MTP proposer"
        );
        let batches = batches.lock().unwrap();
        assert_eq!(
            batches
                .iter()
                .map(crate::CommittedTokenBatch::len)
                .sum::<usize>(),
            actual.token_ids.len()
        );
        assert!(
            batches.iter().all(|batch| batch.len() <= 1),
            "explicit-none streaming retains its single-token durable boundary"
        );
        Ok(())
    }
    #[test]
    fn native_ngram_buffered_and_streamed_final_publications_reach_only_engine_owner_after_success()
    -> anyhow::Result<()> {
        use crate::pipeline::{OutputFinality, WorkflowOutputPublication};
        let root = tempfile::tempdir()?;
        let token = ngram_fixture::build(
            root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )?;
        for stream in [false, true] {
            for named in [false, true] {
                let mut engine = ngram_engine(root.path(), true)?;
                assert!(
                    matches!(engine.resolved_speculative_mode(), SpeculativeMode::NgramSimple(config) if config.size_n() == 1 && config.size_m() == 2 && config.min_hits() == 7)
                );
                let session = named.then(|| engine.create_session()).transpose()?;
                let generation = request(vec![token; 6], 6, false);
                let result = if stream {
                    let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
                    let mut sink = RecordedBatchSink {
                        batches: batches.clone(),
                        cancel: None,
                        reserve_count: 0,
                        fail_at: None,
                    };
                    let result = engine.generate_committed_batches_with_tool_policy_sink(
                        session,
                        generation,
                        ToolCallPolicy::Disabled,
                        StreamingGenerationControl::new(),
                        None,
                        &mut sink,
                    )?;
                    assert!(batches.lock().unwrap().iter().any(|batch| batch.len() > 1));
                    result
                } else {
                    match session {
                        Some(id) => engine.generate_in_session(id, generation)?,
                        None => engine.generate(generation)?,
                    }
                };
                assert_eq!(result.token_ids.as_ref(), vec![token; 6].as_slice());
                assert!(engine.last_speculative_stats().verification_steps > 0);
                let publications = engine.take_committed_workflow_publications();
                assert!(
                    !publications.is_empty(),
                    "variant response finality must not be stranded in an inaccessible child queue"
                );
                let mut tokens = Vec::new();
                for publication in publications {
                    match publication {
                        WorkflowOutputPublication::Materialized {
                            output,
                            payload,
                            finality,
                            ..
                        }
                        | WorkflowOutputPublication::Event {
                            output,
                            payload,
                            finality,
                            ..
                        } => {
                            assert_eq!(
                                finality,
                                OutputFinality::Final,
                                "commit-only outputs must not advertise provisional finality"
                            );
                            if output == nxrt_metadata::decoder_workflow::TOKENS_OUTPUT {
                                tokens.extend(payload.to_vec_i64()?);
                            }
                        }
                        other => anyhow::bail!(
                            "unexpected publication after successful stateless Native response: {other:?}"
                        ),
                    }
                }
                assert_eq!(
                    tokens,
                    vec![i64::from(token); 6],
                    "real emitted block payloads must retain all selected IDs in authored order"
                );
                assert!(
                    engine.take_committed_workflow_publications().is_empty(),
                    "final output ownership transfers once"
                );
            }
        }
        Ok(())
    }
    #[test]
    fn native_ngram_prepared_buffered_output_rejects_unrelated_physical_turn_receipt()
    -> anyhow::Result<()> {
        let (root, cycle) = ngram_cycle_fixture()?;
        let mut engine = ngram_engine(root.path(), true)?;
        let mut foreign = ngram_engine(root.path(), true)?;
        let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
        let own_id = engine.default_native_session()?;
        let foreign_id = foreign.default_native_session()?;
        let turn = NativeDecoderTurnParticipant::admit_reset(
            &mut engine,
            NativeSessionTarget::CachedRequest(own_id),
            &prompt,
        )?;
        let other = NativeDecoderTurnParticipant::admit_reset(
            &mut foreign,
            NativeSessionTarget::CachedRequest(foreign_id),
            &prompt,
        )?;
        let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let mut options = request(prompt.clone(), 4, true).options;
        let chain = engine.build_governed_processor_chain(
            &mut options,
            false,
            crate::text_execution::TextExecutionDemand::IfProjected,
            &crate::ToolCallPolicy::Disabled,
        )?;
        let runtime = engine.workflow.iteration_runtime(
            nxrt_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
        )?;
        let mut stats = SpeculativeStats::default();
        let staged = crate::native_speculative::NativeSpeculativeDriver::new_ngram_simple(
            engine.native_session.as_mut().unwrap(),
            crate::NgramSimpleConfig::new(1, 2, 1)?,
            3,
        )
        .generate(
            &prompt,
            &options,
            &chain,
            engine.tokenizer.as_ref().unwrap(),
            runtime,
            &engine.workflow,
            &turn.output_authority,
            &mut stats,
            None,
            None,
        )?;
        assert!(
            stats.multi_token_accepts > 0,
            "the prepared owner must contain actual Native verified output"
        );
        assert!(
            engine.take_committed_workflow_publications().is_empty(),
            "physical commit has not yet authorized final output"
        );
        let history = engine.admit_native_token_history(
            engine.processor_allocation_scope()?,
            &prompt,
            &staged.result().token_ids,
        )?;
        let staged = staged.prepare_history(&history)?;
        let unrelated = other.commit()?;
        let error = staged
            .complete(unrelated)
            .err()
            .expect("a successful foreign physical turn cannot authorize these workflow outputs");
        assert!(
            format!("{error:#}").contains("another physical turn"),
            "{error:#}"
        );
        assert!(engine.take_committed_workflow_publications().is_empty());
        turn.abort(
            &mut engine,
            crate::pipeline::TurnAbortReason::ExecutionFailure,
        )?;
        let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(before.len(), after.len());
        assert_eq!(before.host_contents(), after.host_contents());
        assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
        Ok(())
    }
    #[test]
    fn native_ngram_map_buffered_seals_history_before_matching_physical_commit()
    -> anyhow::Result<()> {
        for kind in [crate::NgramMapKind::Key, crate::NgramMapKind::KeyFourValues] {
            let (root, cycle) = ngram_cycle_fixture()?;
            let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
            let mut generation = request(prompt.clone(), 4, false);
            let expected = ngram_engine(root.path(), false)?.generate(generation.clone())?;
            let mut engine = ngram_engine(root.path(), false)?;
            let id = engine.default_native_session()?;
            let turn = NativeDecoderTurnParticipant::admit_reset(
                &mut engine,
                NativeSessionTarget::CachedRequest(id),
                &prompt,
            )?;
            let identity = turn.output_authority.logical_identity();
            let chain = engine.build_governed_processor_chain(
                &mut generation.options,
                false,
                crate::text_execution::TextExecutionDemand::IfProjected,
                &crate::ToolCallPolicy::Disabled,
            )?;
            let initial = engine.admit_native_token_history(
                engine.processor_allocation_scope()?,
                &prompt,
                &[],
            )?;
            let execution = crate::native_speculative::NativeSpeculativeExecution::ngram_map(
                crate::NgramMapConfig::new(
                    kind,
                    crate::NgramKeyWidth::new(1)?,
                    crate::NgramDraftWidth::new(2)?,
                    crate::NgramMapMinHits::new(1)?,
                ),
                3,
                chain.allocation_scope().clone(),
                128,
                initial,
                None,
            )?;
            let runtime = engine.workflow.iteration_runtime(
                nxrt_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
            )?;
            let mut stats = SpeculativeStats::default();
            let pending = crate::native_speculative::NativeSpeculativeDriver::from_execution(
                engine.native_session.as_mut().unwrap(),
                execution,
            )
            .generate(
                &prompt,
                &generation.options,
                &chain,
                engine.tokenizer.as_ref().unwrap(),
                runtime,
                &engine.workflow,
                &turn.output_authority,
                &mut stats,
                None,
                None,
            )?;
            assert!(
                stats.proposed_tokens > 0 && stats.accepted_tokens > 0,
                "{kind:?}: {stats:?}"
            );
            assert!(engine.take_committed_workflow_publications().is_empty());
            let history = engine.admit_native_token_history(
                engine.processor_allocation_scope()?,
                &prompt,
                &pending.result().token_ids,
            )?;
            let pointer = history.as_ptr();
            let prepared =
                NativeBufferedExecution::Speculative(Box::new(pending)).prepare_history(history)?;
            assert!(engine.native_sessions[&id].ngram_checkpoint.is_none());
            let (result, history, map) = prepared.complete(turn.commit()?)?;
            assert_eq!(
                history.as_ptr(),
                pointer,
                "reuse the exact admitted history owner"
            );
            let map =
                map.expect("actual buffered map must return a physically committed checkpoint");
            assert!(
                map.matching_checkpoint(identity, engine.native_session.as_ref().unwrap())
                    .is_some()
            );
            assert_eq!(result.token_ids, expected.token_ids);
            assert_eq!(result.text, expected.text);
            assert_eq!(&history[prompt.len()..], result.token_ids.as_ref());
            let state = engine.native_sessions.get_mut(&id).unwrap();
            state.tokens = history;
            state.ngram_checkpoint = Some(map);
            assert_eq!(state.tokens.len(), prompt.len() + 4);
        }
        Ok(())
    }

    #[test]
    fn native_ngram_map_buffered_history_refusal_aborts_without_publishing_and_allows_retry()
    -> anyhow::Result<()> {
        for (kind, bad) in [crate::NgramMapKind::Key, crate::NgramMapKind::KeyFourValues]
            .into_iter()
            .flat_map(|kind| (0..3).map(move |bad| (kind, bad)))
        {
            let (root, cycle) = ngram_cycle_fixture()?;
            let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
            let mut generation = request(prompt.clone(), 4, true);
            let mut engine = ngram_engine(root.path(), true)?;
            let id = engine.default_native_session()?;
            let turn = NativeDecoderTurnParticipant::admit_reset(
                &mut engine,
                NativeSessionTarget::CachedRequest(id),
                &prompt,
            )?;
            let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let chain = engine.build_governed_processor_chain(
                &mut generation.options,
                false,
                crate::text_execution::TextExecutionDemand::IfProjected,
                &crate::ToolCallPolicy::Disabled,
            )?;
            let runtime = engine.workflow.iteration_runtime(
                nxrt_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
            )?;
            let mut stats = SpeculativeStats::default();
            let initial = engine.admit_native_token_history(
                engine.processor_allocation_scope()?,
                &prompt,
                &[],
            )?;
            let execution = crate::native_speculative::NativeSpeculativeExecution::ngram_map(
                crate::NgramMapConfig::new(
                    kind,
                    crate::NgramKeyWidth::new(1)?,
                    crate::NgramDraftWidth::new(2)?,
                    crate::NgramMapMinHits::new(1)?,
                ),
                3,
                chain.allocation_scope().clone(),
                128,
                initial,
                None,
            )?;
            let pending = crate::native_speculative::NativeSpeculativeDriver::from_execution(
                engine.native_session.as_mut().unwrap(),
                execution,
            )
            .generate(
                &prompt,
                &generation.options,
                &chain,
                engine.tokenizer.as_ref().unwrap(),
                runtime,
                &engine.workflow,
                &turn.output_authority,
                &mut stats,
                None,
                None,
            )?;
            let mut wrong = pending.result().token_ids.to_vec();
            let mut history_prompt = prompt.clone();
            match bad {
                0 => {
                    wrong.pop();
                }
                1 => {
                    let index = cycle.iter().position(|id| *id == wrong[0]).unwrap();
                    wrong[0] = cycle[(index + 1) % cycle.len()];
                }
                2 => {
                    let index = cycle
                        .iter()
                        .position(|id| *id == history_prompt[0])
                        .unwrap();
                    history_prompt[0] = cycle[(index + 1) % cycle.len()];
                }
                _ => unreachable!(),
            }
            let history = engine.admit_native_token_history(
                engine.processor_allocation_scope()?,
                &history_prompt,
                &wrong,
            )?;
            let error = pending
                .prepare_history(&history)
                .err()
                .expect("wrong length/suffix must fail before physical commit");
            assert!(
                format!("{error:#}").contains(if bad == 2 {
                    "candidate history changed its retained prefix"
                } else {
                    "replacement history does not match"
                }),
                "{error:#}"
            );
            assert!(engine.take_committed_workflow_publications().is_empty());
            turn.abort(
                &mut engine,
                crate::pipeline::TurnAbortReason::ExecutionFailure,
            )?;
            let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(before.len(), after.len());
            assert_eq!(before.host_contents(), after.host_contents());
            assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
            let result = engine.generate(generation.clone())?;
            let expected = ngram_engine(root.path(), true)?.generate(generation)?;
            assert_eq!(result.token_ids, expected.token_ids);
        }
        Ok(())
    }

    fn ngram_cycle_fixture() -> anyhow::Result<(tempfile::TempDir, [TokenId; 3])> {
        let root = tempfile::tempdir()?;
        let ids = ngram_fixture::build_cycle(
            root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            ["tok22", "tok23", "tok24"],
        )?;
        Ok((root, ids))
    }

    /// Independent physical oracle: explicit known token rows, no proposer,
    /// cursor, acceptance, stop parser or production prefix-restoration helper.
    fn cycle_physical_oracle(
        root: &Path,
        cycle: [TokenId; 3],
        named: bool,
        prompt: &[TokenId],
        materialized: usize,
    ) -> anyhow::Result<Engine> {
        let mut oracle = ngram_engine(root, false)?;
        if named {
            let id = oracle.create_session()?;
            let mut warm = request(vec![cycle[0]], 1, false);
            warm.options.speculative_mode = Some(SpeculativeMode::None);
            oracle.generate_in_session(id, warm)?;
        }
        let native = oracle.native_session.as_mut().unwrap();
        let past = native.current_len();
        native.decode(&prompt[past..], past)?;
        for index in 0..materialized {
            native.decode(&[cycle[index % cycle.len()]], prompt.len() + index)?;
        }
        Ok(oracle)
    }
    #[test]
    fn native_ngram_multi_token_eos_stop_and_context_cuts_restore_exact_retained_prefix_and_continue_session()
    -> anyhow::Result<()> {
        for mode in ["eos", "stop", "context"] {
            let (root, ids) = ngram_cycle_fixture()?;
            if mode == "context" {
                // GenerateOptions::max_context is a fallback only when the
                // package omits its model bound. Keep the real graph's declared
                // position table so a subsequent uncapped request can continue.
                let path = root.path().join("inference_metadata.yaml");
                let mut metadata: serde_yaml::Value =
                    serde_yaml::from_slice(&std::fs::read(&path)?)?;
                metadata["model"]
                    .as_mapping_mut()
                    .context("context fixture requires its declared model metadata")?
                    .remove(serde_yaml::Value::String("max_sequence_length".into()));
                std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
            }
            let mut engine = ngram_engine(root.path(), true)?;
            let mut reference = ngram_engine(root.path(), false)?;
            let session = engine.create_session()?;
            let control_session = reference.create_session()?;
            let mut warm = request(vec![ids[0]], 1, false);
            warm.options.speculative_mode = Some(SpeculativeMode::None);
            engine.generate_in_session(session, warm.clone())?;
            reference.generate_in_session(control_session, warm)?;
            let prompt = ids.iter().copied().cycle().take(6).collect::<Vec<_>>();
            let mut generation = request(prompt.clone(), 6, false);
            match mode {
                "eos" => {
                    generation.options.stop_on_eos = true;
                    generation.options.eos_token_id = Some(ids[1]);
                }
                "stop" => {
                    generation.options.stop_sequences =
                        vec![crate::StopSequence::Tokens(vec![ids[0], ids[1]])]
                }
                _ => generation.options.max_context = Some(prompt.len() + 2),
            }
            if mode == "context" {
                assert_eq!(
                    engine.effective_max_context(&generation.options),
                    Some(prompt.len() + 2)
                );
                assert_eq!(
                    reference.effective_max_context(&generation.options),
                    Some(prompt.len() + 2)
                );
            }
            let expected = reference.generate_in_session(control_session, generation.clone())?;
            let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut sink = RecordedBatchSink {
                batches: batches.clone(),
                cancel: None,
                reserve_count: 0,
                fail_at: None,
            };
            let actual = engine.generate_committed_batches_with_tool_policy_sink(
                Some(session),
                generation,
                ToolCallPolicy::Disabled,
                StreamingGenerationControl::new(),
                None,
                &mut sink,
            )?;
            assert_eq!(actual.token_ids, expected.token_ids, "{mode}");
            assert_eq!(actual.text, expected.text, "{mode}");
            assert_eq!(actual.finish_reason, expected.finish_reason, "{mode}");
            assert_eq!(
                actual.token_ids.as_ref(),
                &ids[..2],
                "a real wider verify must cut before the third accepted candidate or bonus: {mode}"
            );
            let statistics = engine.last_speculative_stats();
            assert!(
                statistics.verification_steps > 0 && statistics.proposed_tokens > 0,
                "{mode}: must execute actual Native speculative verification"
            );
            let batches = batches.lock().unwrap();
            let selected = batches
                .iter()
                .flat_map(|batch| batch.events())
                .map(|event| event.token_id)
                .collect::<Vec<_>>();
            assert_eq!(
                selected,
                ids[..2],
                "no rejected/stop-tail/bonus token can escape: {mode}"
            );
            assert_eq!(batches.iter().filter(|batch| !batch.is_empty()).count(), 1);
            assert_eq!(
                batches
                    .iter()
                    .find(|batch| !batch.is_empty())
                    .unwrap()
                    .len(),
                2,
                "must publish an actual multi-token accepted batch: {mode}"
            );
            let mut history = prompt.clone();
            history.extend_from_slice(&ids[..2]);
            assert_eq!(
                engine.native_sessions[&session].tokens.as_ref(),
                history.as_slice()
            );
            assert_eq!(
                reference.native_sessions[&control_session].tokens.as_ref(),
                history.as_slice()
            );
            assert_eq!(
                engine.native_session.as_ref().unwrap().current_len(),
                history.len() - 1,
                "the final selected token remains pending at the exact retained stop boundary: {mode}"
            );
            let mut oracle = cycle_physical_oracle(root.path(), ids, true, &prompt, 1)?;
            same_physical_state(&mut engine, &mut oracle)?;
            drop(batches);
            history.push(ids[0]);
            let mut continuation = request(history, 1, false);
            continuation.options.speculative_mode = Some(SpeculativeMode::None);
            let actual = engine.generate_in_session(session, continuation.clone())?;
            let expected = reference.generate_in_session(control_session, continuation)?;
            assert_eq!(
                actual.token_ids, expected.token_ids,
                "same named session continuation after {mode}"
            );
            assert_eq!(actual.text, expected.text);
            let past = oracle.native_session.as_ref().unwrap().current_len();
            oracle
                .native_session
                .as_mut()
                .unwrap()
                .decode(&[ids[1], ids[0]], past)?;
            same_physical_state(&mut engine, &mut oracle)?;
        }
        Ok(())
    }
    #[test]
    fn native_explicit_cold_recomputes_the_full_prompt_after_a_warm_none_continuation()
    -> anyhow::Result<()> {
        let (root, cycle) = ngram_cycle_fixture()?;
        let mut engine = ngram_engine(root.path(), false)?;
        let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
        let warm = engine.generate(request(prompt.clone(), 3, false))?;
        let mut continuation = prompt;
        continuation.extend_from_slice(&warm.token_ids);
        continuation.push(cycle[0]);
        let mut cold = request(continuation.clone(), 1, true);
        cold.options.speculative_mode = Some(SpeculativeMode::None);
        let result = engine.generate(cold)?;
        assert_eq!(
            result.prefix_cache_hit_len, 0,
            "explicit cold_start still discards target prefix reuse"
        );
        let mut oracle = ngram_engine(root.path(), false)?;
        oracle
            .native_session
            .as_mut()
            .unwrap()
            .decode(&continuation, 0)?;
        assert_eq!(result.retained_cache_tokens, continuation.len());
        same_physical_state(&mut engine, &mut oracle)?;
        Ok(())
    }
    mod pcm_fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_streaming_pcm.rs"
        ));
    }

    struct TestPcmSink(tokio::sync::mpsc::Sender<crate::pipeline::CommittedPcmBatch>);
    struct TestPcmPermit(tokio::sync::mpsc::OwnedPermit<crate::pipeline::CommittedPcmBatch>);
    impl crate::pipeline::PcmBatchSink for TestPcmSink {
        fn reserve(&mut self) -> anyhow::Result<Box<dyn crate::pipeline::PcmBatchPermit>> {
            Ok(Box::new(TestPcmPermit(
                self.0.clone().try_reserve_owned().map_err(|error| {
                    anyhow::anyhow!("reserve actual PCM test channel before forward: {error}")
                })?,
            )))
        }
    }
    impl crate::pipeline::PcmBatchPermit for TestPcmPermit {
        fn publish(self: Box<Self>, batch: crate::pipeline::CommittedPcmBatch) {
            self.0.send(batch);
        }
    }
    fn pcm_request(steps: usize) -> GenerateRequest {
        GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![0]),
            options: GenerateOptions {
                max_new_tokens: steps,
                stop_on_eos: false,
                temperature: 0.0,
                ..Default::default()
            },
        }
    }
    fn pcm_engine(path: &std::path::Path) -> anyhow::Result<Engine> {
        Engine::from_dir(
            path,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
    }
    fn pcm_expected_bytes(
        token: u32,
        steps: usize,
        format: crate::pipeline::AudioOutputFormat,
    ) -> Vec<u8> {
        pcm_fixture::expected_f32(token, steps)
            .into_iter()
            .flat_map(|sample| match format {
                crate::pipeline::AudioOutputFormat::PcmF32Le => sample.to_le_bytes().to_vec(),
                crate::pipeline::AudioOutputFormat::PcmS16Le => {
                    ((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                        .to_le_bytes()
                        .to_vec()
                }
                crate::pipeline::AudioOutputFormat::Wav => {
                    panic!("raw fixture oracle requires PCM")
                }
            })
            .collect()
    }
    fn pcm_bytes(batch: crate::pipeline::CommittedPcmBatch) -> Vec<u8> {
        batch
            .into_iter()
            .flat_map(|chunk| {
                assert_eq!(chunk.sample_rate_hz, 16000);
                assert_eq!(chunk.channels, 2);
                chunk.bytes
            })
            .collect()
    }
    struct ReleasePcmGate(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);
    impl ReleasePcmGate {
        fn release(&self) {
            let (lock, wake) = &*self.0;
            *lock.lock().unwrap() = true;
            wake.notify_all();
        }
    }
    impl Drop for ReleasePcmGate {
        fn drop(&mut self) {
            self.release();
        }
    }

    #[test]
    fn native_pcm_first_committed_waveform_precedes_second_real_iteration_and_matches_buffered_source()
    -> anyhow::Result<()> {
        for format in [
            crate::pipeline::AudioOutputFormat::PcmF32Le,
            crate::pipeline::AudioOutputFormat::PcmS16Le,
        ] {
            let root = tempfile::tempdir()?;
            pcm_fixture::build(
                root.path(),
                &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
                pcm_fixture::Options::default(),
            );
            let original = std::fs::read(root.path().join("pcm/model.onnx.textproto"))?;
            let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
            let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
            let gate = ReleasePcmGate(Arc::new((
                std::sync::Mutex::new(false),
                std::sync::Condvar::new(),
            )));
            let held = gate.0.clone();
            let once = std::sync::atomic::AtomicBool::new(false);
            let test_gate = crate::config::NativeStreamTestGate::new(move |accepted, _| {
                assert_eq!(
                    accepted, 1,
                    "fixture selects exactly one actual token per waveform quantum"
                );
                if once.swap(true, Ordering::SeqCst) {
                    return;
                }
                entered.try_send(()).unwrap();
                let (lock, wake) = &*held;
                let (released, timeout) = wake
                    .wait_timeout_while(
                        lock.lock().unwrap(),
                        std::time::Duration::from_secs(30),
                        |released| !*released,
                    )
                    .unwrap();
                assert!(
                    *released && !timeout.timed_out(),
                    "held second actual Native waveform iteration was not released"
                );
            });
            let path = root.path().to_path_buf();
            let worker = std::thread::spawn(move || -> anyhow::Result<(Vec<u32>, bool)> {
                let mut engine = Engine::from_dir(
                    &path,
                    EngineConfig {
                        decode_backend: EngineDecodeBackend::Native,
                        native_device: Some(NativeDecodeDevice::Cpu),
                        ..Default::default()
                    }
                    .with_native_stream_test_gate(Some(test_gate)),
                )?;
                let mut sink = TestPcmSink(sender);
                let mut info = None;
                let mut request = pcm_request(2);
                // A real multi-token prefill must become the one-token carried
                // sequence on the second physical decoder iteration.
                request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 0]);
                let result = engine.generate_committed_pcm_stream(
                    request,
                    "audio",
                    format,
                    StreamingGenerationControl::new(),
                    Some(&mut |actual| info = Some(actual.clone())),
                    &mut sink,
                )?;
                let info = info.context("actual PCM admission metadata was not observed")?;
                assert_eq!(info.sample_rate_hz(), 16000);
                assert_eq!(info.channels(), 2);
                assert!(info.content_type().contains("rate=16000;channels=2"));
                let publications = engine.take_committed_workflow_publications();
                let mut summary = false;
                for publication in publications {
                    match publication {
                        crate::pipeline::WorkflowOutputPublication::Materialized {
                            output,
                            finality,
                            ..
                        } => {
                            assert_ne!(
                                output, "audio",
                                "selected PCM must not be duplicated by response-final delivery"
                            );
                            if output == "summary" {
                                assert_eq!(finality, crate::pipeline::OutputFinality::Final);
                                summary = true;
                            }
                        }
                        other => anyhow::bail!("unexpected fixture output {other:?}"),
                    }
                }
                Ok((result.token_ids.to_vec(), summary))
            });
            entered_rx
                .recv_timeout(std::time::Duration::from_secs(30))
                .context("first real Native PCM commit did not reach its gate")?;
            let first = pcm_bytes(
                receiver
                    .blocking_recv()
                    .context("first actual PCM batch absent")?,
            );
            assert_eq!(first, pcm_expected_bytes(1, 1, format));
            assert!(matches!(
                receiver.try_recv(),
                Err(tokio::sync::mpsc::error::TryRecvError::Empty)
            ));
            assert!(
                !worker.is_finished(),
                "first waveform must be visible before the held second iteration completes"
            );
            gate.release();
            let second = pcm_bytes(
                receiver
                    .blocking_recv()
                    .context("second actual PCM batch absent")?,
            );
            let mut all = first;
            all.extend(second);
            let (tokens, summary) = worker
                .join()
                .map_err(|_| anyhow::anyhow!("actual PCM owner thread panicked"))??;
            assert_eq!(tokens, vec![1, 1]);
            assert!(summary);
            assert_eq!(all, pcm_expected_bytes(1, 2, format));
            assert!(receiver.blocking_recv().is_none());
            // A separate, real same-source buffered execution is the differential reference.
            let mut buffered = pcm_engine(root.path())?;
            let mut request = pcm_request(2);
            // Keep the buffered speech route's actual one-row TokenRows ABI.
            request.prompt = GeneratePrompt::TokenRows(vec![vec![0, 1, 0]]);
            let outputs = buffered
                .run_generation_outputs(crate::pipeline::PipelineGenerateRequest::new(request))?;
            let expected = buffered.encode_audio_output(&outputs, "audio", format)?;
            assert_eq!(all, expected.bytes);
            assert_eq!(
                std::fs::read(root.path().join("pcm/model.onnx.textproto"))?,
                original
            );
        }
        Ok(())
    }

    #[test]
    fn native_pcm_late_nonfinite_preserves_committed_prefix_and_same_engine_retry()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        pcm_fixture::build(
            root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            pcm_fixture::Options {
                nonfinite_second: true,
                empty_first: false,
            },
        );
        let mut engine = pcm_engine(root.path())?;
        let before = engine
            .native_component_run_count()
            .context("authored waveform must use a real Native component")?;
        let (sender, mut receiver) = tokio::sync::mpsc::channel(4);
        let mut sink = TestPcmSink(sender);
        let error = engine
            .generate_committed_pcm_stream(
                pcm_request(2),
                "audio",
                crate::pipeline::AudioOutputFormat::PcmF32Le,
                StreamingGenerationControl::new(),
                None,
                &mut sink,
            )
            .expect_err("second actual waveform quantum must contain NaN");
        assert!(format!("{error:#}").contains("not finite"), "{error:#}");
        assert_eq!(
            pcm_bytes(
                receiver
                    .try_recv()
                    .context("first committed PCM disappeared after later failure")?
            ),
            pcm_expected_bytes(1, 1, crate::pipeline::AudioOutputFormat::PcmF32Le)
        );
        assert!(matches!(
            receiver.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
        assert!(
            engine.take_committed_workflow_publications().is_empty(),
            "failed response cannot publish its complementary final output"
        );
        assert_eq!(engine.native_component_run_count(), Some(before + 5));
        let active = engine
            .native_active_session
            .context("first committed Native prefix disappeared")?;
        assert_eq!(
            &*engine.native_sessions.get(&active).unwrap().tokens,
            &[0, 1]
        );
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
        let (sender, mut healthy) = tokio::sync::mpsc::channel(2);
        let mut retry = TestPcmSink(sender);
        let result = engine.generate_committed_pcm_stream(
            pcm_request(1),
            "audio",
            crate::pipeline::AudioOutputFormat::PcmF32Le,
            StreamingGenerationControl::new(),
            None,
            &mut retry,
        )?;
        assert_eq!(result.token_ids, vec![1]);
        assert_eq!(
            pcm_bytes(healthy.try_recv()?),
            pcm_expected_bytes(1, 1, crate::pipeline::AudioOutputFormat::PcmF32Le)
        );
        assert_eq!(engine.native_component_run_count(), Some(before + 8));
        Ok(())
    }

    #[test]
    fn native_pcm_empty_append_is_not_eos_and_selected_token_changes_real_waveform()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        pcm_fixture::build(
            root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            pcm_fixture::Options {
                empty_first: true,
                ..Default::default()
            },
        );
        let mut engine = pcm_engine(root.path())?;
        for token in [1, 0] {
            let (sender, mut receiver) = tokio::sync::mpsc::channel(3);
            let mut sink = TestPcmSink(sender);
            let mut request = pcm_request(2);
            request
                .options
                .logit_bias
                .insert(token, crate::logits::LogitBias::Add(100.0));
            let result = engine.generate_committed_pcm_stream(
                request,
                "audio",
                crate::pipeline::AudioOutputFormat::PcmF32Le,
                StreamingGenerationControl::new(),
                None,
                &mut sink,
            )?;
            assert_eq!(result.token_ids, vec![token, token]);
            let first = pcm_bytes(receiver.try_recv()?);
            assert!(
                first.is_empty(),
                "first actual Slice is empty, not a fabricated nonempty waveform"
            );
            let second = pcm_bytes(receiver.try_recv()?);
            let full = pcm_expected_bytes(token, 2, crate::pipeline::AudioOutputFormat::PcmF32Le);
            assert_eq!(second, full[6 * 4..]);
            assert!(matches!(
                receiver.try_recv(),
                Err(tokio::sync::mpsc::error::TryRecvError::Empty)
            ));
        }
        Ok(())
    }
    #[test]
    fn native_pcm_cold_admission_preserves_controls_and_rejects_nonappend_before_forward()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        pcm_fixture::build(
            root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            pcm_fixture::Options::default(),
        );
        let mut engine = pcm_engine(root.path())?;
        let before = engine.native_component_run_count();
        for case in ["wav", "rows", "zero-width", "actual-speculation"] {
            let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
            let mut sink = TestPcmSink(sender);
            let mut request = pcm_request(2);
            let format = if case == "wav" {
                crate::pipeline::AudioOutputFormat::Wav
            } else {
                crate::pipeline::AudioOutputFormat::PcmF32Le
            };
            match case {
                "rows" => request.prompt = GeneratePrompt::TokenRows(vec![vec![0], vec![1]]),
                "zero-width" => request.options.num_speculative_tokens = Some(0),
                "actual-speculation" => {
                    request.options.speculative_mode = Some(crate::SpeculativeMode::PromptLookup {
                        ngram: 1,
                        max_tokens: 2,
                    })
                }
                _ => {}
            }
            let error = engine
                .generate_committed_pcm_stream(
                    request,
                    "audio",
                    format,
                    StreamingGenerationControl::new(),
                    None,
                    &mut sink,
                )
                .expect_err("unsupported raw PCM request must fail before execution");
            assert!(
                error
                    .downcast_ref::<crate::ProcessorConfigurationError>()
                    .is_some(),
                "{case}: {error:#}"
            );
            let text = format!("{error:#}");
            assert!(
                match case {
                    "wav" => text.contains("raw pcm/pcm16"),
                    "rows" => text.contains("one TokenIds/Text prompt row"),
                    "zero-width" => text.contains("must be greater than zero"),
                    "actual-speculation" => text.contains("resolved speculative executor"),
                    _ => false,
                },
                "{case}: {text}"
            );
            assert_eq!(engine.native_component_run_count(), before);
            assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
            assert!(matches!(
                receiver.try_recv(),
                Err(tokio::sync::mpsc::error::TryRecvError::Empty)
            ));
        }
        // Non-greedy prompt lookup resolves to the existing ordinary executor;
        // explicit controls are retained, not rejected by field presence.
        let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
        let mut sink = TestPcmSink(sender);
        let mut request = pcm_request(1);
        request.options.greedy = false;
        request.options.temperature = 1.0;
        request.options.top_k = 1;
        request.options.seed = Some(41);
        request.options.speculative_mode = Some(crate::SpeculativeMode::PromptLookup {
            ngram: 1,
            max_tokens: 2,
        });
        let result = engine.generate_committed_pcm_stream(
            request,
            "audio",
            crate::pipeline::AudioOutputFormat::PcmF32Le,
            StreamingGenerationControl::new(),
            None,
            &mut sink,
        )?;
        assert_eq!(result.token_ids.as_slice(), &[1]);
        assert_eq!(
            pcm_bytes(receiver.try_recv()?),
            pcm_expected_bytes(1, 1, crate::pipeline::AudioOutputFormat::PcmF32Le)
        );

        // A declared output colliding with a real producer SSA slot is readable;
        // metadata admission permits it, so delivery-only admission must refuse it.
        let read_root = tempfile::tempdir()?;
        pcm_fixture::build(
            read_root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            pcm_fixture::Options::default(),
        );
        let read_path = read_root.path().join("inference_metadata.yaml");
        let mut read_metadata: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&read_path)?)?;
        let outputs = read_metadata["pipeline"]["workflow"]["outputs"]
            .as_mapping_mut()
            .unwrap();
        let declaration = outputs
            .remove(serde_yaml::Value::String("audio".into()))
            .unwrap();
        outputs.insert(serde_yaml::Value::String("step.pcm".into()), declaration);
        for node in read_metadata["pipeline"]["workflow"]["steps"][0]["steps"]
            .as_sequence_mut()
            .unwrap()
        {
            if node["output"].as_str() == Some("audio") {
                node["output"] = serde_yaml::Value::String("step.pcm".into());
            }
        }
        std::fs::write(read_path, serde_yaml::to_string(&read_metadata)?)?;
        let mut reader = pcm_engine(read_root.path())?;
        let before = reader.native_component_run_count();
        let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
        let mut sink = TestPcmSink(sender);
        let error = reader
            .generate_committed_pcm_stream(
                pcm_request(2),
                "step.pcm",
                crate::pipeline::AudioOutputFormat::PcmF32Le,
                StreamingGenerationControl::new(),
                None,
                &mut sink,
            )
            .expect_err("reading the output slot must refuse delivery-only streaming");
        assert!(
            format!("{error:#}").contains("is read by the workflow"),
            "{error:#}"
        );
        assert_eq!(reader.native_component_run_count(), before);
        assert_eq!(reader.native_session.as_ref().unwrap().current_len(), 0);
        assert!(receiver.try_recv().is_err());

        let metadata_path = root.path().join("inference_metadata.yaml");
        let mut metadata: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&metadata_path)?)?;
        for node in metadata["pipeline"]["workflow"]["steps"][0]["steps"]
            .as_sequence_mut()
            .unwrap()
        {
            if node["output"].as_str() == Some("audio") {
                node["mode"] = serde_yaml::Value::String("replace".into());
                node["axis"] = serde_yaml::Value::Null;
            }
        }
        std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
        let mut invalid = pcm_engine(root.path())?;
        let before = invalid.native_component_run_count();
        let (sender, _receiver) = tokio::sync::mpsc::channel(2);
        let mut sink = TestPcmSink(sender);
        let error = invalid
            .generate_committed_pcm_stream(
                pcm_request(1),
                "audio",
                crate::pipeline::AudioOutputFormat::PcmF32Le,
                StreamingGenerationControl::new(),
                None,
                &mut sink,
            )
            .expect_err("a replace emit is not an append-only raw stream");
        assert!(
            format!("{error:#}").contains("requires append"),
            "{error:#}"
        );
        assert_eq!(invalid.native_component_run_count(), before);
        assert_eq!(invalid.native_session.as_ref().unwrap().current_len(), 0);
        Ok(())
    }
}
