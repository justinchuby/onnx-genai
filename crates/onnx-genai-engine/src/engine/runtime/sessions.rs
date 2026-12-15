//! Session lifecycle, prefix-cache management, and runtime introspection.

use super::*;

impl Engine {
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

    pub(super) fn fim_options(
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

    pub(super) fn tokenize_prompt(&self, prompt: &GeneratePrompt) -> anyhow::Result<Vec<TokenId>> {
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

    pub(super) fn prefix_reuse_permitted(&self) -> bool {
        self.metadata.decoder_io().is_none_or(|io| {
            io.state_groups
                .iter()
                .all(|group| group.reuse.prefix_reusable)
        })
    }

    #[cfg(feature = "native-backend")]
    pub(in super::super) fn require_nonresident_decoder(
        &self,
        operation: &str,
    ) -> anyhow::Result<()> {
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
    pub(super) fn prepare_full_session_prompt(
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

    pub(super) fn prepare_session_prefix(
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

    pub(super) fn prepare_active_generate(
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

    pub(super) fn step_active_generate(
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

    pub(super) fn finish_active_generate(
        &mut self,
        mut active: ActiveGenerate,
    ) -> anyhow::Result<usize> {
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
    pub(super) fn ensure_generated_kv_current(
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

    pub(super) fn ensure_session_kv_current(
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

    pub(super) fn insert_cached_prefixes(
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

pub(super) struct SessionDecodeLoopBackend<'a> {
    pub(super) session: &'a Session,
    pub(super) kv_model: Option<&'a KvModelInfo>,
    pub(super) kv_cache: &'a mut PagedKvCache,
    pub(super) scheduler: &'a mut Scheduler,
    pub(super) session_id: SessionId,
    pub(super) state: &'a mut EngineSession,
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
pub(super) fn normalize_session_prompt(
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
