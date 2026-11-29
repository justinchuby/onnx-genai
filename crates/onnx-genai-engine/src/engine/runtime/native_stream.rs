//! Commit Native response prefixes before releasing their token events.
use super::*;
use crate::native_decode::{NativeGenerationCursor, NativeQuantumContinuation};
use crate::pipeline::{GenerationBoundary, GenerationCancelled, StreamingGenerationControl};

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
        mut admission_callback: Option<&mut dyn FnMut()>,
        mut callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.workflow.discard_committed_output_publications();
        self.require_workflow_execution_admitted()?;
        self.validate_adapter_request(&request.options)?;
        anyhow::ensure!(
            self.native_session.is_some(),
            "committed decoder streaming requires an available Native decoder participant; select the Native backend or use the declared workflow publication API"
        );
        NativeGenerationCursor::validate(&self.workflow)?;
        let mut options = request.options;
        options.validate()?;
        reject_native_request_speculation(&options)?;
        self.apply_eos_defaults(&mut options)?;
        options.max_context = self.max_context_for_request(&options);
        let prompt = self.tokenize_prompt(&request.prompt)?;
        anyhow::ensure!(
            !prompt.is_empty(),
            "Native streaming requires a nonempty prompt; send text or at least one token ID"
        );
        let chain = self.build_governed_processor_chain(&options, false)?;
        let observer = self.tool_call_observer(&tool_call_policy, &options)?;
        anyhow::ensure!(
            native_speculation_plan(&options, &chain).is_none(),
            "this committed streaming cursor requires a complete single-token authored iteration; select ordinary decoding until the declared speculative block has an admitted streaming commit participant"
        );
        let target = match session_id {
            Some(id) => NativeSessionTarget::Conversation(id),
            None => NativeSessionTarget::CachedRequest(self.default_native_session()?),
        };
        let id = target.id();
        let identity = self.ensure_native_session_dispatchable(id)?;
        let scheduled = self.admit_generate_request_with_scheduler(
            id,
            prompt.len(),
            options.max_new_tokens,
            Priority::Normal,
        )?;
        let budget_cap = scheduled.budget_cap.map(generation_budget_cap);
        options.max_new_tokens = scheduled.max_tokens;
        let admitted_turn = if options.cold_start {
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
        let result = (|| -> anyhow::Result<GenerateResult> {
            self.native_session
                .as_mut()
                .context("Native streaming decoder session is unavailable")?
                .prepare_generation_workspace_preserving_state(&prompt)
                .map(crate::native_decode::accept_eager_workspace_preparation)?;
            let mut quantum = authority.begin_quantum()?;
            let prepared = if options.cold_start {
                let native = self
                    .native_session
                    .as_mut()
                    .context("Native streaming decoder session is unavailable")?;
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
            )?;
            loop {
                let pending = cursor.advance(
                    self.native_session
                        .as_mut()
                        .context("Native streaming decoder session is unavailable")?,
                    &self.workflow,
                    self.tokenizer
                        .as_deref()
                        .context("Native streaming requires the package tokenizer")?,
                    &quantum,
                )?;
                // Materialize the complete replacement while physical rollback
                // remains possible. Previous immutable history stays funded.
                let history = self.admit_native_token_history(
                    pending.prompt_tokens(),
                    pending.generated_tokens(),
                )?;
                let commit = quantum.begin_commit()?;
                turn.take()
                    .context("Native streaming lost its admitted physical quantum")?
                    .commit()
                    .context("commit Native streaming physical state")?;
                let stamp = self.touch_native_session();
                let state = self
                    .native_sessions
                    .get_mut(&id)
                    .expect("the exclusive streaming response retains its admitted session");
                state.tokens = history;
                state.last_access = stamp;
                self.native_active_session = Some(id);
                let committed = pending.commit(commit.finish())?;
                let (events, continuation) = committed.into_parts();
                // Delivery happens after both physical and logical state commit.
                // An error here must never invoke the preceding turn's rollback.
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
                match continuation {
                    NativeQuantumContinuation::Terminal(response) => {
                        let completed = authority.finish_response()?;
                        let mut result = response.complete(&self.workflow, completed)?;
                        result.budget_cap = budget_cap;
                        result.retained_cache_tokens = self
                            .native_session
                            .as_ref()
                            .context("committed Native streaming cache is unavailable")?
                            .current_len();
                        if let Some((boundary, snapshot)) = prepared.semantic_snapshot {
                            self.prefix_cache
                                .insert_snapshot(&prompt[..boundary], snapshot);
                            self.native_recurrent_prefix_stats.stores += 1;
                        }
                        self.evict_native_sessions(id);
                        return Ok(result);
                    }
                    NativeQuantumContinuation::Continue(next) => cursor = next,
                }
                quantum = authority.begin_quantum()?;
                let context = self
                    .native_sessions
                    .get(&id)
                    .context("committed Native streaming session disappeared")?
                    .tokens
                    .clone();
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
                        let reason = if error.downcast_ref::<GenerationCancelled>().is_some() {
                            crate::pipeline::TurnAbortReason::Cancellation
                        } else {
                            crate::pipeline::TurnAbortReason::ExecutionFailure
                        };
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
        request.options.max_new_tokens = tokens;
        request.options.greedy = true;
        request.options.temperature = 0.;
        request.options.stop_on_eos = false;
        request.options.cold_start = cold;
        request
    }
    fn same_physical_state(left: &mut Engine, right: &mut Engine) -> anyhow::Result<()> {
        let left = left.native_session.as_mut().unwrap().snapshot_past()?;
        let right = right.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(left.len(), right.len());
        assert_eq!(left.host_contents(), right.host_contents());
        assert_eq!(left.cpu_kv_snapshot(), right.cpu_kv_snapshot());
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
                        .available(onnx_runtime_memory_api::Tier::Host);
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
}
