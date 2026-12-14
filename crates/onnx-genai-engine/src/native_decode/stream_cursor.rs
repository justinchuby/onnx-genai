//! Resumable Native execution of the existing authored generation loop.
//!
//! A successful advance is still provisional. The Engine owns the physical
//! decoder transaction and must commit it before supplying the matching receipt
//! to release events. An error consumes this cursor: mutable processor state is
//! not claimed to support an unimplemented generic rollback operation.

use super::{NativeDecodeSession, NativeLoopAdapter, NativeLoopState};
use crate::config::{FinishReason, GenerateOptions, GenerateResult, GenerateToken};
use crate::decode_loop::{
    DecodeLoopBackend, DecodeLoopState, PreparedPrompt, finish_result, reached_context_limit,
};
use crate::logits::{ProcessorChain, TokenId};
use crate::pipeline::generation::{
    DECODE_CORE_CONTRACTS, GenerationNodeHost, GenerationRequest, validate_generation_workflow,
    verify_emitted_tokens,
};
use crate::pipeline::{
    CommittedStreamingQuantum, CompletedStreamingResponse, GenerationBoundary,
    PipelineGenerateRequest, PreparedNativePublications, StreamingGenerationControl,
    StreamingQuantum, StreamingQuantumId, ToolCallStagedOutputObserver, WorkflowGenerationCursor,
    WorkflowNodeHost, WorkflowRuntime,
};
use anyhow::Context as _;
use onnx_genai_model_io::Tokenizer;

pub(crate) struct NativeGenerationCursor {
    workflow: Option<WorkflowGenerationCursor>,
    backend: NativeLoopState,
    state: DecodeLoopState,
    options: GenerateOptions,
    chain: ProcessorChain,
    observer: Option<ToolCallStagedOutputObserver>,
    authority: StreamingGenerationControl,
    speculation: Option<crate::native_speculative::NativeSpeculativeExecution>,
    speculative_stats: crate::SpeculativeStats,
    pcm: Option<crate::pipeline::NativePcmPublicationState>,
}
impl std::fmt::Debug for NativeGenerationCursor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NativeGenerationCursor")
            .field("selected_tokens", &self.state.generated_tokens.len())
            .field("has_workflow", &self.workflow.is_some())
            .finish_non_exhaustive()
    }
}

impl NativeGenerationCursor {
    /// Call before Engine preparation mutates its session. A streaming request
    /// must not quietly switch to whole-response buffering on ineligibility.
    pub(crate) fn validate(runtime: &WorkflowRuntime) -> anyhow::Result<()> {
        validate_generation_workflow(runtime.workflow_spec())?;
        WorkflowGenerationCursor::validate_native_publications(runtime)?;
        Ok(())
    }

    /// Establish the owned response state and execute authored setup once.
    /// The Engine supplies an already prepared physical prefix; this method
    /// never resets or rewinds the Native session. Its first transaction must
    /// cover setup too. Cursor eligibility rejects hosted decode/policy work in
    /// setup, and setup token emissions are checked rather than discarded.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start(
        native: &mut NativeDecodeSession,
        runtime: &WorkflowRuntime,
        publication_destination: &WorkflowRuntime,
        tokenizer: &Tokenizer,
        prompt_tokens: Vec<TokenId>,
        pending_tokens: Vec<TokenId>,
        prefix: PreparedPrompt,
        options: GenerateOptions,
        chain: ProcessorChain,
        observer: Option<ToolCallStagedOutputObserver>,
        authority: &StreamingGenerationControl,
        mut speculation: Option<crate::native_speculative::NativeSpeculativeExecution>,
        pcm: Option<crate::pipeline::StreamingPcmOutput>,
    ) -> anyhow::Result<Self> {
        runtime.discard_committed_output_publications();
        Self::validate(runtime)?;
        if let Some(output) = &pcm {
            WorkflowGenerationCursor::validate_selected_pcm(runtime, output)?;
            anyhow::ensure!(
                speculation.is_none(),
                "selected PCM requires the authored per-token workflow; disable speculative execution rather than bypassing waveform production"
            );
        }
        options.validate()?;
        anyhow::ensure!(
            !prompt_tokens.is_empty(),
            "Native streaming requires a nonempty admitted prompt"
        );
        anyhow::ensure!(
            prefix.tokens() <= prompt_tokens.len(),
            "Native streaming prefix exceeds its prompt; retain the Engine's prepared prefix proof"
        );
        anyhow::ensure!(
            native.current_len() == prefix.tokens(),
            "Native streaming physical prefix length {} differs from admitted prefix {}; prepare the session before starting its cursor",
            native.current_len(),
            prefix.tokens()
        );
        anyhow::ensure!(
            !pending_tokens.is_empty() && pending_tokens == prompt_tokens[prefix.tokens()..],
            "Native streaming pending input must be the nonempty suffix after its prepared prefix; preserve the Engine's last-token reevaluation policy"
        );
        authority
            .generation_control()
            .check(GenerationBoundary::BeforeWorkflowNode)?;
        let mut state = DecodeLoopState::new(
            prefix.cached_tokens(),
            options.seed,
            options.top_logprobs,
            chain.allocation_scope().clone(),
        );
        state.clock.prepare_prompt(prefix);
        let mut backend_state = NativeLoopState {
            prompt_tokens,
            pending_tokens,
            // A one-token commit cannot retain speculative physical lookahead.
            // Reuse the Native adapter's ordinary M=1 path, not another backend.
            device_loop_k: 0,
            lookahead: std::collections::VecDeque::new(),
        };
        let request = PipelineGenerateRequest::new(crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(backend_state.prompt_tokens.clone()),
            options: options.clone(),
        });
        let mut speculative_stats = crate::SpeculativeStats::default();
        let workflow = if let Some(execution) = speculation.take() {
            anyhow::ensure!(
                observer.is_none(),
                "ngram-simple streaming does not own a tool-protocol observer; use the ordinary token cursor for tool-aware requests"
            );
            let mut driver = crate::native_speculative::NativeSpeculativeDriver::from_execution(
                native, execution,
            );
            let (workflow, next_state, pending) = driver.start_stream_cursor(
                runtime,
                publication_destination,
                &backend_state.prompt_tokens,
                &options,
                &chain,
                tokenizer,
                state,
                std::mem::take(&mut backend_state.pending_tokens),
                &mut speculative_stats,
                authority.generation_control(),
            )?;
            state = next_state;
            backend_state.pending_tokens = pending;
            speculation = Some(driver.into_execution());
            workflow
        } else {
            let mut backend = NativeLoopAdapter {
                session: native,
                state: &mut backend_state,
                resident: None,
            };
            let mut host = GenerationNodeHost::new(
                &mut backend,
                &mut state,
                &GenerationRequest {
                    control: Some(authority.generation_control()),
                    options: &options,
                    chain: &chain,
                    tokenizer,
                    max_context: options.max_context,
                },
                None,
            );
            let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
            let workflow = WorkflowGenerationCursor::start_native_publications(
                runtime,
                request,
                DECODE_CORE_CONTRACTS,
                &mut hosted,
                publication_destination,
                pcm.as_ref().map(|output| output.name.as_str()),
            )?;
            anyhow::ensure!(
                host.can_suspend(),
                "Native streaming setup left an unread decoder forward; select an authored loop with a complete suspension boundary"
            );
            anyhow::ensure!(
                host.reached_finish().is_none(),
                "Native streaming setup selected a terminal token before its first quantum; move token policy into the declared iteration"
            );
            workflow
        };
        anyhow::ensure!(
            state.generated_tokens.is_empty(),
            "Native streaming setup selected tokens outside its declared quantum; no setup token may be silently dropped"
        );
        verify_emitted_tokens(runtime, &workflow, &state.generated_tokens)?;
        authority
            .generation_control()
            .check(GenerationBoundary::AfterLoopSetup)?;
        Ok(Self {
            workflow: Some(workflow),
            backend: backend_state,
            state,
            options,
            chain,
            observer,
            authority: authority.clone(),
            speculation,
            speculative_stats,
            pcm: pcm.map(crate::pipeline::NativePcmPublicationState::new),
        })
    }

    pub(crate) fn speculative_stats(&self) -> crate::SpeculativeStats {
        self.speculative_stats
    }

    /// Consume the response while advancing exactly one authored iteration.
    /// A pending result exposes only the token IDs needed for Engine history
    /// admission. Events cannot be removed before a matching commit receipt.
    pub(crate) fn advance(
        mut self,
        native: &mut NativeDecodeSession,
        runtime: &WorkflowRuntime,
        tokenizer: &Tokenizer,
        quantum: &StreamingQuantum,
        physical_authority: &crate::engine::NativeTurnOutputAuthority,
    ) -> anyhow::Result<PendingNativeQuantum> {
        anyhow::ensure!(
            quantum.belongs_to(&self.authority),
            "Native streaming quantum belongs to another response; use the cursor's own cancellation/commit authority"
        );
        physical_authority.begin_staging(native)?;
        quantum
            .generation_control()
            .check(GenerationBoundary::BeforeWorkflowNode)?;
        let event_bound = self
            .speculation
            .as_ref()
            .map_or(Ok(1), |execution| execution.event_bound())?;
        let event_bytes = event_bound
            .checked_mul(std::mem::size_of::<GenerateToken>())
            .context("Native batch event capacity overflow; reduce speculative size-m")?;
        let mut event_admission = self
            .chain
            .allocation_scope()
            .reserve_external(event_bytes as u64, crate::ProcessorAllocationRole::Output)?;
        let mut events = Vec::new();
        events.try_reserve_exact(event_bound).context(
            "prepare one local Native token event before decoder execution; free Host headroom",
        )?;
        anyhow::ensure!(
            events.capacity() <= event_bound,
            "Native allocator enlarged event capacity beyond the admitted batch bound; abort before decoder execution"
        );
        event_admission
            .shrink_to((events.capacity() * std::mem::size_of::<GenerateToken>()) as u64);
        self.state
            .generated_tokens
            .try_reserve(event_bound)
            .context("prepare Native response token history before decoder execution")?;
        if let Some(logprobs) = self.state.logprobs.as_mut() {
            logprobs
                .try_reserve(event_bound)
                .context("prepare Native response probability history before decoder execution")?;
        }
        let pcm_turn = if let Some(pcm) = &self.pcm {
            Some(
                pcm.begin(
                    self.workflow
                        .as_mut()
                        .context("selected PCM has no authored workflow cursor")?,
                    runtime,
                )?,
            )
        } else {
            None
        };
        let before = self.state.generated_tokens.len();
        let mut reason;
        if self.state.step >= self.options.max_new_tokens {
            reason = Some(FinishReason::MaxTokens);
        } else {
            let mut collect = |event: GenerateToken| {
                anyhow::ensure!(
                    events.len() < event_bound,
                    "Native streaming iteration exceeded its admitted token-batch width; abort before publication"
                );
                events.push(event);
                Ok(())
            };
            if let Some(execution) = self.speculation.take() {
                let mut driver = crate::native_speculative::NativeSpeculativeDriver::from_execution(
                    native, execution,
                );
                let (state, pending, finish) = driver.advance_stream_cursor(
                    runtime,
                    self.workflow.as_mut().context(
                        "Native speculative workflow was finalized before its next quantum",
                    )?,
                    &self.backend.prompt_tokens,
                    &self.options,
                    &self.chain,
                    tokenizer,
                    self.state,
                    std::mem::take(&mut self.backend.pending_tokens),
                    &mut self.speculative_stats,
                    quantum.generation_control(),
                    &mut collect,
                )?;
                self.state = state;
                self.backend.pending_tokens = pending;
                self.speculation = Some(driver.into_execution());
                reason = finish;
            } else {
                let mut backend = NativeLoopAdapter {
                    session: native,
                    state: &mut self.backend,
                    resident: None,
                };
                if reached_context_limit(backend.context_len(), self.options.max_context) {
                    reason = Some(FinishReason::Length);
                } else {
                    let mut host = GenerationNodeHost::new_with_staged_output_observer(
                        &mut backend,
                        &mut self.state,
                        &GenerationRequest {
                            control: Some(quantum.generation_control()),
                            options: &self.options,
                            chain: &self.chain,
                            tokenizer,
                            max_context: self.options.max_context,
                        },
                        Some(&mut collect),
                        self.observer.as_mut(),
                    );
                    let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
                    let ran = self.workflow.as_mut().context("Native streaming cursor was already finalized; consume each committed continuation once")?.advance(runtime, &mut hosted)?;
                    anyhow::ensure!(
                        host.can_suspend(),
                        "Native streaming iteration left an unread decoder forward; abort this quantum before publishing output"
                    );
                    reason = host.reached_finish();
                    if !ran && reason.is_none() {
                        reason = Some(FinishReason::MaxTokens);
                    }
                }
            }
        }
        anyhow::ensure!(
            self.state.generated_tokens.len() == before + events.len(),
            "Native streaming local event count differs from newly selected token IDs; refuse divergent output before physical commit"
        );
        verify_emitted_tokens(
            runtime,
            self.workflow
                .as_ref()
                .context("Native streaming workflow disappeared before emit verification")?,
            &self.state.generated_tokens,
        )?;
        if reason.is_none() && self.state.step >= self.options.max_new_tokens {
            reason = Some(FinishReason::MaxTokens);
        }
        let pcm = pcm_turn
            .map(|turn| {
                turn.prepare(
                    self.workflow
                        .as_mut()
                        .context("selected PCM lost its authored cursor before preparation")?,
                    runtime,
                )
            })
            .transpose()?;
        let disposition = if let Some(mut finish) = reason {
            // Intermediate tool syntax may be incomplete. Only the actual
            // response boundary performs required-tool/final-envelope checks.
            if let Some(observer) = self.observer.as_mut() {
                observer.finish("Native streaming response terminal", Some(&finish)).context("validate final Native tool protocol before committing the terminal quantum")?;
                if !finish.permits_incomplete_channel() && !observer.committed_calls().is_empty() {
                    finish = FinishReason::ToolCalls;
                }
            }
            if let Some(event) = events.last_mut() {
                event.finish_reason = Some(finish.clone());
            }
            let mut result = finish_result(
                tokenizer,
                &self.state.generated_tokens,
                finish,
                self.state.prefix_cache_hit_len,
                self.state.logprobs.as_deref(),
                &self.options,
                crate::publication_decoder::PublicationContext::from_chain(&self.chain),
            )?;
            result.timings = self.state.clock.snapshot();
            if let Some(observer) = self.observer.as_ref() {
                result.tool_calls = observer.committed_calls();
            }
            let publications = self
                .workflow
                .take()
                .context("Native streaming workflow was already finalized")?
                .finish_native_publications(runtime)?;
            PendingDisposition::Terminal {
                result,
                publications,
            }
        } else {
            PendingDisposition::Continue
        };
        // This is still provisional: require_commit belongs to the Engine's
        // physical participant, after its history and other final state stage.
        quantum
            .generation_control()
            .check(GenerationBoundary::BeforeWorkflowNode)?;
        Ok(PendingNativeQuantum {
            cursor: self,
            events,
            event_admission,
            physical_authority: physical_authority.clone(),
            disposition,
            quantum: quantum.id(),
            pcm,
        })
    }
}

#[must_use = "commit physical Native participants before releasing these staged events"]
pub(crate) struct PendingNativeQuantum {
    cursor: NativeGenerationCursor,
    events: Vec<GenerateToken>,
    event_admission: crate::ProcessorExternalAdmission,
    physical_authority: crate::engine::NativeTurnOutputAuthority,
    disposition: PendingDisposition,
    quantum: StreamingQuantumId,
    pcm: Option<crate::pipeline::PreparedNativePcm>,
}
impl std::fmt::Debug for PendingNativeQuantum {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PendingNativeQuantum")
            .field("quantum", &self.quantum)
            .field("events", &self.events.len())
            .field(
                "terminal",
                &matches!(self.disposition, PendingDisposition::Terminal { .. }),
            )
            .finish()
    }
}
impl PendingNativeQuantum {
    pub(crate) fn speculative_stats(&self) -> crate::SpeculativeStats {
        self.cursor.speculative_stats
    }
    pub(crate) fn generated_tokens(&self) -> &[TokenId] {
        &self.cursor.state.generated_tokens
    }
    pub(crate) fn prompt_tokens(&self) -> &[TokenId] {
        &self.cursor.backend.prompt_tokens
    }
    #[cfg(test)]
    pub(crate) fn is_terminal(&self) -> bool {
        matches!(self.disposition, PendingDisposition::Terminal { .. })
    }
    /// Validate the already admitted complete history while the physical turn
    /// can still roll back. Commit authority is available only on this owner.
    pub(crate) fn prepare_history(
        mut self,
        history: crate::TokenIds,
    ) -> anyhow::Result<PreparedNativeQuantum> {
        let prompt = self.prompt_tokens();
        let generated = self.generated_tokens();
        let expected = prompt
            .len()
            .checked_add(generated.len())
            .context("Native staged history length overflow; reduce the prompt or output limit")?;
        anyhow::ensure!(
            history.len() == expected
                && history.starts_with(prompt)
                && history[prompt.len()..] == *generated,
            "Native staged history does not match its quantum: retained {} tokens, expected {} prompt plus {} generated tokens; prepare the exact admitted history before committing physical state",
            history.len(),
            prompt.len(),
            generated.len()
        );
        let map = match self.cursor.speculation.take() {
            Some(execution) => {
                let (execution, checkpoint) = execution.seal_ngram(history.clone())?;
                self.cursor.speculation = Some(execution);
                checkpoint.map(|checkpoint| {
                    crate::speculative::ngram_checkpoint::PreparedNgramPublication::new(
                        checkpoint,
                        self.physical_authority.clone(),
                    )
                })
            }
            None => None,
        };
        Ok(PreparedNativeQuantum {
            pending: self,
            history,
            map,
        })
    }
}

#[must_use = "commit the matching Native participants before publishing the prepared history or events"]
pub(crate) struct PreparedNativeQuantum {
    pending: PendingNativeQuantum,
    history: crate::TokenIds,
    map: Option<crate::speculative::ngram_checkpoint::PreparedNgramPublication>,
}
impl PreparedNativeQuantum {
    /// Identity checks and owner moves only: every fallible token materializer,
    /// decoder finish and tool parser ran while physical rollback was possible.
    pub(crate) fn commit(
        self,
        receipt: CommittedStreamingQuantum,
        physical: crate::engine::NativeCommittedTurn,
    ) -> anyhow::Result<CommittedNativeQuantum> {
        let mut pending = self.pending;
        if !receipt.belongs_to(&pending.cursor.authority) || receipt.id() != pending.quantum {
            pending.cursor.authority.cancel();
            anyhow::bail!(
                "Native streaming receipt does not match the staged response/quantum; never publish uncommitted or different-response events"
            );
        }
        if !pending.physical_authority.matches(&physical) {
            pending.cursor.authority.cancel();
            anyhow::bail!(
                "Native streaming physical receipt belongs to another turn; commit the exact admitted Native participant before releasing its batch or terminal output"
            );
        }
        let map = self.map.map(|map| map.commit(&physical)).transpose()?;
        let pcm = if let Some(pcm) = pending.pcm.take() {
            let (next, batch) = pcm.commit()?;
            pending.cursor.pcm = Some(next);
            Some(batch)
        } else {
            None
        };
        let continuation = match pending.disposition {
            PendingDisposition::Continue => NativeQuantumContinuation::Continue(pending.cursor),
            PendingDisposition::Terminal {
                result,
                publications,
            } => NativeQuantumContinuation::Terminal(NativeResponseCommit {
                result,
                prepared: publications,
                authority: pending.cursor.authority.clone(),
                quantum: pending.quantum,
            }),
        };
        Ok(CommittedNativeQuantum {
            history: self.history,
            map,
            events: crate::CommittedTokenBatch {
                events: pending.events,
                admission: pending.event_admission,
            },
            continuation,
            pcm,
        })
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "Inline owners keep the prepared publication transition allocation-free after physical commit."
)]
enum PendingDisposition {
    Continue,
    Terminal {
        result: GenerateResult,
        publications: PreparedNativePublications,
    },
}

#[expect(
    clippy::large_enum_variant,
    reason = "Inline owners keep the prepared publication transition allocation-free after physical commit."
)]
pub(crate) enum NativeQuantumContinuation {
    Continue(NativeGenerationCursor),
    Terminal(NativeResponseCommit),
}

#[must_use = "complete the response with its successful response proof before accessing its result"]
pub(crate) struct NativeResponseCommit {
    result: GenerateResult,
    prepared: PreparedNativePublications,
    authority: StreamingGenerationControl,
    quantum: StreamingQuantumId,
}
impl NativeResponseCommit {
    pub(crate) fn complete(
        self,
        runtime: &WorkflowRuntime,
        completed: CompletedStreamingResponse,
    ) -> anyhow::Result<GenerateResult> {
        anyhow::ensure!(
            completed.belongs_to(&self.authority)
                && self.quantum.get().checked_add(1) == Some(completed.committed_quanta()),
            "Native response output completion proof does not match its final quantum; publish only the completed response that owns these outputs"
        );
        self.prepared.publish(runtime)?;
        Ok(self.result)
    }
}

pub(crate) struct CommittedNativeQuantum {
    history: crate::TokenIds,
    map: Option<crate::speculative::ngram_checkpoint::CommittedNgramCheckpoint>,
    continuation: NativeQuantumContinuation,
    events: crate::CommittedTokenBatch,
    pcm: Option<crate::pipeline::CommittedPcmBatch>,
}
impl CommittedNativeQuantum {
    pub(crate) fn into_parts(
        self,
    ) -> (
        crate::TokenIds,
        Option<crate::speculative::ngram_checkpoint::CommittedNgramCheckpoint>,
        crate::CommittedTokenBatch,
        Option<crate::pipeline::CommittedPcmBatch>,
        NativeQuantumContinuation,
    ) {
        (
            self.history,
            self.map,
            self.events,
            self.pcm,
            self.continuation,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Engine, EngineConfig, EngineDecodeBackend, NativeDecodeDevice, ProcessorAllocationScope,
    };

    fn engine() -> anyhow::Result<Engine> {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        Engine::from_dir(
            &path,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
    }
    fn chain(options: &GenerateOptions, tokenizer: &Tokenizer) -> anyhow::Result<ProcessorChain> {
        crate::processors::build_processor_chain(
            options,
            Some(tokenizer),
            false,
            None,
            ProcessorAllocationScope::standalone(64 * 1024 * 1024),
            None,
            None,
        )
    }
    fn commit_pending(
        pending: PendingNativeQuantum,
        quantum: StreamingQuantum,
        native: crate::engine::NativeDecoderTurnParticipant,
    ) -> anyhow::Result<CommittedNativeQuantum> {
        let prepared = prepare_pending_history(pending)?;
        let gate = quantum.begin_commit()?;
        let physical = native.commit()?;
        prepared.commit(gate.finish(), physical)
    }

    fn prepare_pending_history(
        pending: PendingNativeQuantum,
    ) -> anyhow::Result<PreparedNativeQuantum> {
        let history = crate::TokenIds::copy_from_slices(
            pending.cursor.chain.allocation_scope().clone(),
            pending.prompt_tokens(),
            pending.generated_tokens(),
            crate::ProcessorAllocationRole::History,
        )?;
        pending.prepare_history(history)
    }

    fn fresh_cursor(
        engine: &mut Engine,
        options: GenerateOptions,
        authority: &StreamingGenerationControl,
    ) -> anyhow::Result<NativeGenerationCursor> {
        let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
        let prompt = tokenizer.encode("hello")?;
        let chain = chain(&options, &tokenizer)?;
        let native = engine.native_session.as_mut().unwrap();
        native.reset()?;
        NativeGenerationCursor::start(
            native,
            &engine.workflow,
            &engine.workflow,
            &tokenizer,
            prompt.clone(),
            prompt,
            PreparedPrompt::Reused { tokens: 0 },
            options,
            chain,
            None,
            authority,
            None,
            None,
        )
    }

    mod ngram_fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_ngram_decoder.rs"
        ));
    }

    #[test]
    fn native_ngram_map_cursor_verifies_real_blocks_and_publishes_matching_checkpoints()
    -> anyhow::Result<()> {
        let fixture = tempfile::tempdir()?;
        let token = ngram_fixture::build(
            fixture.path(),
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )?;
        let load = || {
            Engine::from_dir(
                fixture.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )
        };
        let prompt = vec![token; 8];
        let options = GenerateOptions {
            max_new_tokens: 9,
            greedy: true,
            temperature: 0.0,
            stop_on_eos: false,
            ..Default::default()
        };
        // The source fixture has a small declared context; the ninth output
        // must fit before comparing the two actual Native generation paths.
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture.path().join("manifest.json"))?)?;
        let capacity = usize::try_from(manifest["max_position_embeddings"].as_u64().unwrap())?;
        ngram_fixture::extend_context(
            fixture.path(),
            capacity.max(prompt.len() + options.max_new_tokens + 3),
        )?;
        let expected = load()?.generate(crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(prompt.clone()),
            options: options.clone(),
        })?;
        assert_eq!(expected.token_ids.as_ref(), vec![token; 9].as_slice());
        for kind in [crate::NgramMapKind::Key, crate::NgramMapKind::KeyFourValues] {
            assert_ngram_map_cursor_matches(
                &mut load()?,
                &prompt,
                &options,
                kind,
                &expected,
                true,
            )?;
        }
        Ok(())
    }

    fn assert_ngram_map_cursor_matches(
        engine: &mut Engine,
        prompt: &[TokenId],
        options: &GenerateOptions,
        kind: crate::NgramMapKind,
        expected: &GenerateResult,
        require_block: bool,
    ) -> anyhow::Result<crate::SpeculativeStats> {
        let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
        let chain = chain(options, &tokenizer)?;
        let history = crate::TokenIds::copy_from_slices(
            chain.allocation_scope().clone(),
            prompt,
            &[],
            crate::ProcessorAllocationRole::History,
        )?;
        let config = crate::NgramMapConfig::new(
            kind,
            crate::NgramKeyWidth::new(1)?,
            crate::NgramDraftWidth::new(2)?,
            crate::NgramMapMinHits::new(1)?,
        );
        let execution = crate::native_speculative::NativeSpeculativeExecution::ngram_map(
            config,
            3,
            chain.allocation_scope().clone(),
            128,
            history,
            None,
        )?;
        let runtime = engine.workflow.iteration_runtime(
            onnx_genai_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
        )?;
        let authority = StreamingGenerationControl::new();
        engine.native_session.as_mut().unwrap().reset()?;
        let mut cursor = NativeGenerationCursor::start(
            engine.native_session.as_mut().unwrap(),
            &runtime,
            &engine.workflow,
            &tokenizer,
            prompt.to_vec(),
            prompt.to_vec(),
            PreparedPrompt::Reused { tokens: 0 },
            options.clone(),
            chain,
            None,
            &authority,
            Some(execution),
            None,
        )?;
        let mut emitted = Vec::new();
        let mut saw_block = false;
        let mut cache: Option<crate::speculative::ngram_checkpoint::CommittedNgramCheckpoint> =
            None;
        let (result, stats) = loop {
            let quantum = authority.begin_quantum()?;
            let native = engine.admit_native_cursor_test_turn()?;
            let identity = native.output_authority().logical_identity();
            let pending = cursor.advance(
                engine.native_session.as_mut().unwrap(),
                &runtime,
                &tokenizer,
                &quantum,
                native.output_authority(),
            )?;
            let stats = pending.speculative_stats();
            let (history, checkpoint, events, _pcm, continuation) =
                commit_pending(pending, quantum, native)?.into_parts();
            let checkpoint =
                checkpoint.expect("a map quantum must retain its committed checkpoint");
            let physical = engine.native_session.as_ref().unwrap();
            assert!(checkpoint.matching_checkpoint(identity, physical).is_some());
            if let Some(previous) = &cache {
                assert!(
                    previous.matching_checkpoint(identity, physical).is_some(),
                    "the prior committed map must remain valid for its decoder and generation"
                );
            }
            cache = Some(checkpoint);
            saw_block |= events.len() > 1;
            emitted.extend(events.into_iter().map(|event| event.token_id));
            assert!(history.starts_with(prompt));
            assert_eq!(&history[prompt.len()..], emitted.as_slice());
            match continuation {
                NativeQuantumContinuation::Continue(next) => cursor = next,
                NativeQuantumContinuation::Terminal(response) => {
                    break (
                        response.complete(&runtime, authority.finish_response()?)?,
                        stats,
                    );
                }
            }
        };
        assert!(cache.is_some());
        if require_block {
            assert!(
                saw_block,
                "{kind:?} must execute a nonempty actual multi-token proposal"
            );
            assert!(
                stats.verification_steps > 0
                    && stats.proposed_tokens > 0
                    && stats.accepted_tokens > 0,
                "{kind:?}: {stats:?}"
            );
        }
        assert!(stats.accepted_tokens <= stats.proposed_tokens);
        assert_eq!(result.token_ids, expected.token_ids);
        assert_eq!(result.text, expected.text);
        assert_eq!(emitted, expected.token_ids.as_ref());
        Ok(stats)
    }

    #[test]
    fn native_ngram_map_keeps_seed_and_bonus_inside_output_and_context_budgets()
    -> anyhow::Result<()> {
        let fixture = tempfile::tempdir()?;
        let ids = ngram_fixture::build_cycle(
            fixture.path(),
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            ["tok22", "tok23", "tok24"],
        )?;
        let prompt = ids.into_iter().cycle().take(18).collect::<Vec<_>>();
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture.path().join("manifest.json"))?)?;
        let capacity = usize::try_from(manifest["max_position_embeddings"].as_u64().unwrap())?;
        ngram_fixture::extend_context(fixture.path(), capacity.max(prompt.len() + 9 + 3))?;
        let load = || {
            Engine::from_dir(
                fixture.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )
        };
        for kind in [crate::NgramMapKind::Key, crate::NgramMapKind::KeyFourValues] {
            let mut verified_nonempty = false;
            for budget in 1usize..=9 {
                for context in [None, Some(prompt.len() + budget)] {
                    let options = GenerateOptions {
                        max_new_tokens: budget,
                        max_context: context,
                        greedy: true,
                        temperature: 0.0,
                        stop_on_eos: false,
                        ..Default::default()
                    };
                    let expected = load()?.generate(crate::GenerateRequest {
                        prompt: crate::GeneratePrompt::TokenIds(prompt.clone()),
                        options: options.clone(),
                    })?;
                    assert_eq!(expected.token_ids.len(), budget);
                    let stats = assert_ngram_map_cursor_matches(
                        &mut load()?,
                        &prompt,
                        &options,
                        kind,
                        &expected,
                        false,
                    )?;
                    assert!(
                        stats.proposed_tokens <= budget.saturating_sub(2),
                        "{kind:?} output={budget} context={context:?}: {stats:?}; reserve the target seed and bonus before drafting"
                    );
                    if budget <= 2 {
                        assert_eq!(
                            stats.verification_steps, 0,
                            "{kind:?}: a seed and bonus leave no speculative capacity"
                        );
                    }
                    verified_nonempty |= stats.proposed_tokens > 0 && stats.accepted_tokens > 0;
                }
            }
            assert!(
                verified_nonempty,
                "{kind:?} cyclic actual Native fixture must verify nonempty drafts"
            );
        }
        Ok(())
    }

    #[test]
    fn native_cursor_history_must_match_before_commit_and_failed_preparation_allows_retry()
    -> anyhow::Result<()> {
        for wrong in 0..3 {
            let mut engine = engine()?;
            let authority = StreamingGenerationControl::new();
            let options = GenerateOptions {
                max_new_tokens: 1,
                stop_on_eos: false,
                ..Default::default()
            };
            let cursor = fresh_cursor(&mut engine, options.clone(), &authority)?;
            let before = engine.native_session.as_ref().unwrap().current_len();
            let native = engine.admit_native_cursor_test_turn()?;
            let quantum = authority.begin_quantum()?;
            let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
            let pending = cursor.advance(
                engine.native_session.as_mut().unwrap(),
                &engine.workflow,
                &tokenizer,
                &quantum,
                native.output_authority(),
            )?;
            let prompt_len = pending.prompt_tokens().len();
            assert!(!pending.generated_tokens().is_empty());
            let mut wrong_tokens = pending.prompt_tokens().to_vec();
            wrong_tokens.extend_from_slice(pending.generated_tokens());
            match wrong {
                0 => {
                    wrong_tokens.pop();
                }
                1 => wrong_tokens[0] = wrong_tokens[0].wrapping_add(1),
                _ => wrong_tokens[prompt_len] = wrong_tokens[prompt_len].wrapping_add(1),
            }
            let history = crate::TokenIds::copy_from_slices(
                pending.cursor.chain.allocation_scope().clone(),
                &wrong_tokens,
                &[],
                crate::ProcessorAllocationRole::History,
            )?;
            let error = pending.prepare_history(history).err().expect(
                "wrong length, prompt or generated suffix must not acquire commit authority",
            );
            assert!(
                error
                    .to_string()
                    .contains("Native staged history does not match its quantum")
            );
            assert!(engine.take_committed_workflow_publications().is_empty());
            native.abort(
                &mut engine,
                crate::pipeline::TurnAbortReason::ExecutionFailure,
            )?;
            assert_eq!(
                engine.native_session.as_ref().unwrap().current_len(),
                before
            );
            drop(quantum);

            let retry = StreamingGenerationControl::new();
            let cursor = fresh_cursor(&mut engine, options, &retry)?;
            let native = engine.admit_native_cursor_test_turn()?;
            let quantum = retry.begin_quantum()?;
            let pending = cursor.advance(
                engine.native_session.as_mut().unwrap(),
                &engine.workflow,
                &tokenizer,
                &quantum,
                native.output_authority(),
            )?;
            let prepared = prepare_pending_history(pending)?;
            let payload = prepared.history.as_ptr();
            let gate = quantum.begin_commit()?;
            let committed = prepared.commit(gate.finish(), native.commit()?)?;
            let (history, _map, events, _pcm, continuation) = committed.into_parts();
            assert_eq!(
                history.as_ptr(),
                payload,
                "commit must move the admitted history, not copy it"
            );
            assert_eq!(events.len(), 1);
            match continuation {
                NativeQuantumContinuation::Terminal(response) => {
                    let result = response.complete(&engine.workflow, retry.finish_response()?)?;
                    assert!(history.ends_with(&result.token_ids));
                }
                NativeQuantumContinuation::Continue(_) => {
                    anyhow::bail!("one-token retry did not finish")
                }
            }
        }
        Ok(())
    }

    #[test]
    fn native_cursor_quanta_preserve_sampled_and_greedy_state_against_the_shared_loop()
    -> anyhow::Result<()> {
        for greedy in [true, false] {
            let mut engine = engine()?;
            let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
            let prompt = tokenizer.encode("hello")?;
            let options = GenerateOptions {
                max_new_tokens: 4,
                stop_on_eos: false,
                greedy,
                temperature: 0.7,
                top_k: 5,
                top_p: 0.9,
                seed: Some(42),
                top_logprobs: Some(2),
                ..Default::default()
            };
            let baseline_chain = chain(&options, &tokenizer)?;
            let mut baseline_events = Vec::new();
            let mut collect = |event| {
                baseline_events.push(event);
                Ok(())
            };
            let baseline = engine
                .native_session
                .as_mut()
                .unwrap()
                .generate_with_callback(
                    &prompt,
                    &options,
                    &baseline_chain,
                    &tokenizer,
                    &engine.workflow,
                    Some(&mut collect),
                )?;
            assert_eq!(baseline.token_ids.len(), 4);
            let authority = StreamingGenerationControl::new();
            let sample_options = options.clone();
            let mut expected_rng = crate::sampling::SamplingRng::new(options.seed);
            let mut cursor = fresh_cursor(&mut engine, options, &authority)?;
            let mut all_events = Vec::new();
            let terminal = loop {
                let quantum = authority.begin_quantum()?;
                let native_turn = engine.admit_native_cursor_test_turn()?;
                let pending = cursor.advance(
                    engine.native_session.as_mut().unwrap(),
                    &engine.workflow,
                    &tokenizer,
                    &quantum,
                    native_turn.output_authority(),
                )?;
                let count = pending.generated_tokens().len();
                assert_eq!(count, all_events.len() + 1);
                assert!(!pending.prompt_tokens().is_empty());
                assert_eq!(
                    engine.native_session.as_ref().unwrap().current_len(),
                    prompt.len() + count - 1,
                    "each quantum must continue the existing physical prefix, not repeat prefill"
                );
                let _ = expected_rng.value_for(&sample_options);
                let mut expected_future = expected_rng.clone();
                let mut actual_future = pending.cursor.state.rng.clone();
                for _ in 0..16 {
                    assert_eq!(
                        actual_future.value_for(&sample_options).to_bits(),
                        expected_future.value_for(&sample_options).to_bits(),
                        "quantum {count} must retain the exact request RNG continuation"
                    );
                }
                // A real admitted Native participant must commit before a
                // matching gate receipt can expose this staged continuation.
                let committed = commit_pending(pending, quantum, native_turn)?;
                let (history, _map, events, _pcm, continuation) = committed.into_parts();
                assert_eq!(history.len(), prompt.len() + count);
                assert!(history.starts_with(&prompt));
                assert_eq!(&history[prompt.len()..], &baseline.token_ids[..count]);
                assert_eq!(events.len(), 1);
                all_events.extend(events);
                match continuation {
                    NativeQuantumContinuation::Terminal(response) => {
                        break response.complete(&engine.workflow, authority.finish_response()?)?;
                    }
                    NativeQuantumContinuation::Continue(next) => cursor = next,
                }
            };
            assert!(authority.finish_response().is_err());
            assert_eq!(terminal.token_ids, baseline.token_ids);
            assert_eq!(terminal.text, baseline.text);
            assert_eq!(terminal.finish_reason, baseline.finish_reason);
            assert_eq!(
                all_events
                    .iter()
                    .map(|event| event.token_id)
                    .collect::<Vec<_>>(),
                baseline_events
                    .iter()
                    .map(|event| event.token_id)
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                all_events
                    .iter()
                    .map(|event| event.text.as_str())
                    .collect::<String>(),
                baseline_events
                    .iter()
                    .map(|event| event.text.as_str())
                    .collect::<String>()
            );
            for (actual, expected) in all_events.iter().zip(&baseline_events) {
                assert_eq!(actual.logprob, expected.logprob);
            }
        }
        Ok(())
    }

    #[test]
    fn native_cursor_staged_events_reject_another_responses_same_numbered_receipt()
    -> anyhow::Result<()> {
        let mut engine = engine()?;
        let authority = StreamingGenerationControl::new();
        let other = StreamingGenerationControl::new();
        let cursor = fresh_cursor(
            &mut engine,
            GenerateOptions {
                max_new_tokens: 1,
                stop_on_eos: false,
                ..Default::default()
            },
            &authority,
        )?;
        let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
        let quantum = authority.begin_quantum()?;
        let native_turn = engine.admit_native_cursor_test_turn()?;
        let pending = cursor.advance(
            engine.native_session.as_mut().unwrap(),
            &engine.workflow,
            &tokenizer,
            &quantum,
            native_turn.output_authority(),
        )?;
        assert!(pending.is_terminal());
        let foreign = other.begin_quantum()?.begin_commit()?.finish();
        assert_eq!(foreign.id(), quantum.id());
        let prepared = prepare_pending_history(pending)?;
        let error = match prepared.commit(foreign, native_turn.commit()?) {
            Ok(_) => anyhow::bail!("another response's receipt exposed uncommitted Native events"),
            Err(error) => error,
        };
        assert!(format!("{error:#}").contains("does not match the staged response/quantum"));
        drop(quantum);
        assert!(authority.is_cancelled());
        Ok(())
    }

    #[test]
    fn native_cursor_requires_matching_physical_commit_receipt_to_release_batch_and_terminal()
    -> anyhow::Result<()> {
        let _requires_physical: fn(
            PreparedNativeQuantum,
            CommittedStreamingQuantum,
            crate::engine::NativeCommittedTurn,
        ) -> anyhow::Result<CommittedNativeQuantum> = PreparedNativeQuantum::commit;
        let mut engine = engine()?;
        let authority = StreamingGenerationControl::new();
        let cursor = fresh_cursor(
            &mut engine,
            GenerateOptions {
                max_new_tokens: 1,
                ..Default::default()
            },
            &authority,
        )?;
        let own = engine.admit_native_cursor_test_turn()?;
        let quantum = authority.begin_quantum()?;
        let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
        let pending = cursor.advance(
            engine.native_session.as_mut().unwrap(),
            &engine.workflow,
            &tokenizer,
            &quantum,
            own.output_authority(),
        )?;
        assert!(pending.is_terminal());
        assert!(
            engine.native_session.as_ref().unwrap().current_len() > 0,
            "must stage actual Native forward output"
        );
        let unrelated = engine.admit_native_cursor_test_turn()?;
        let prepared = prepare_pending_history(pending)?;
        let gate = quantum.begin_commit()?;
        let foreign_receipt = unrelated.commit()?;
        let error = prepared.commit(gate.finish(), foreign_receipt).err().expect(
            "same physical worker plus another successful turn is not the staged turn's authority",
        );
        assert!(
            format!("{error:#}").contains("physical receipt belongs to another turn"),
            "{error:#}"
        );
        assert!(authority.is_cancelled());
        assert!(engine.take_committed_workflow_publications().is_empty());
        own.abort(
            &mut engine,
            crate::pipeline::TurnAbortReason::ExecutionFailure,
        )?;
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
        Ok(())
    }
    #[test]
    fn native_cursor_rejects_precommitted_and_foreign_decoder_authority_before_forward()
    -> anyhow::Result<()> {
        for foreign in [false, true] {
            let mut engine = engine()?;
            let mut other = self::engine()?;
            let authority = StreamingGenerationControl::new();
            let cursor = fresh_cursor(
                &mut engine,
                GenerateOptions {
                    max_new_tokens: 1,
                    ..Default::default()
                },
                &authority,
            )?;
            let turn = if foreign {
                other.admit_native_cursor_test_turn()?
            } else {
                engine.admit_native_cursor_test_turn()?
            };
            let physical_authority = turn.output_authority().clone();
            let _early_receipt = if foreign { None } else { Some(turn.commit()?) };
            let quantum = authority.begin_quantum()?;
            let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
            let Err(error) = cursor.advance(
                engine.native_session.as_mut().unwrap(),
                &engine.workflow,
                &tokenizer,
                &quantum,
                &physical_authority,
            ) else {
                panic!("a committed or foreign physical authority must fail before output staging");
            };
            let text = format!("{error:#}");
            assert!(
                if foreign {
                    text.contains("another physical decoder")
                } else {
                    text.contains("Committed")
                },
                "{text}"
            );
            assert_eq!(
                engine.native_session.as_ref().unwrap().current_len(),
                0,
                "no decoder forward may precede physical-authority validation"
            );
            assert!(engine.take_committed_workflow_publications().is_empty());
        }
        Ok(())
    }

    #[test]
    fn native_cursor_refuses_another_response_gate_before_a_native_forward() -> anyhow::Result<()> {
        let mut engine = engine()?;
        let authority = StreamingGenerationControl::new();
        let other = StreamingGenerationControl::new();
        let cursor = fresh_cursor(
            &mut engine,
            GenerateOptions {
                max_new_tokens: 1,
                ..Default::default()
            },
            &authority,
        )?;
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
        let foreign = other.begin_quantum()?;
        let native_turn = engine.admit_native_cursor_test_turn()?;
        let error = cursor
            .advance(
                engine.native_session.as_mut().unwrap(),
                &engine.workflow,
                engine.tokenizer.as_ref().unwrap(),
                &foreign,
                native_turn.output_authority(),
            )
            .unwrap_err();
        assert!(format!("{error:#}").contains("belongs to another response"));
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
        Ok(())
    }

    #[test]
    fn native_cursor_zero_token_terminal_is_prepared_before_its_receipt() -> anyhow::Result<()> {
        let mut engine = engine()?;
        let authority = StreamingGenerationControl::new();
        let context = engine.tokenizer.as_ref().unwrap().encode("hello")?.len();
        let cursor = fresh_cursor(
            &mut engine,
            GenerateOptions {
                max_new_tokens: 1,
                max_context: Some(context),
                ..Default::default()
            },
            &authority,
        )?;
        let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
        let quantum = authority.begin_quantum()?;
        let native_turn = engine.admit_native_cursor_test_turn()?;
        let pending = cursor.advance(
            engine.native_session.as_mut().unwrap(),
            &engine.workflow,
            &tokenizer,
            &quantum,
            native_turn.output_authority(),
        )?;
        assert!(pending.is_terminal());
        assert!(pending.generated_tokens().is_empty());
        let prepared = prepare_pending_history(pending)?;
        let commit = quantum.begin_commit()?;
        assert!(
            authority.cancel(),
            "cancellation during physical commit must stay latched"
        );
        let physical = native_turn.commit()?;
        let committed = prepared.commit(commit.finish(), physical)?;
        let (_history, _map, events, _pcm, continuation) = committed.into_parts();
        assert!(events.is_empty());
        assert!(matches!(
            continuation,
            NativeQuantumContinuation::Terminal(_)
        ));
        assert!(authority.begin_quantum().is_err());
        assert!(authority.finish_response().is_err());
        assert!(
            engine
                .workflow
                .take_committed_output_publications()
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn native_cursor_keeps_incomplete_tool_syntax_between_committed_quanta() -> anyhow::Result<()> {
        struct SelectedSequence {
            next: usize,
        }
        impl crate::sampling::Sampler for SelectedSequence {
            fn sample(
                &mut self,
                _logits: &[f32],
                context: &crate::logits::ProcessorContext<'_>,
                _scope: &ProcessorAllocationScope,
            ) -> TokenId {
                assert_eq!(
                    context.step, self.next,
                    "the same request selector must survive every reborrow"
                );
                let token = [5, 15, 26][self.next];
                self.next += 1;
                token
            }
            fn name(&self) -> &str {
                "authored-tool-fragment-test-sequence"
            }
        }
        let root = tempfile::tempdir()?;
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-tool-call");
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                std::fs::copy(entry.path(), root.path().join(entry.file_name()))?;
            }
        }
        let tokenizer_path = root.path().join("tokenizer.json");
        let mut tokenizer: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&tokenizer_path)?)?;
        tokenizer["decoder"] = serde_json::json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"}]});
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for (id, text) in [
            (
                5,
                r#"<tool_call>{"id":"call_weather","name":"weather","arguments":"#,
            ),
            (15, r#"{"city":"Paris"}}</tool_call>"#),
        ] {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(id))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            assert!(vocab.insert(text.into(), serde_json::json!(id)).is_none());
        }
        std::fs::write(tokenizer_path, serde_json::to_vec(&tokenizer)?)?;
        let mut engine = Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
        let eos = tokenizer
            .inner()
            .token_to_id("<tool-eos>")
            .expect("fixture EOS");
        assert_eq!(eos, 26);
        let authority = StreamingGenerationControl::new();
        let mut cursor = fresh_cursor(
            &mut engine,
            GenerateOptions {
                max_new_tokens: 4,
                stop_on_eos: true,
                eos_token_id: Some(eos),
                ..Default::default()
            },
            &authority,
        )?;
        cursor.state.custom_sampler = Some(Box::new(SelectedSequence { next: 0 }));
        cursor.observer = Some(ToolCallStagedOutputObserver::new(
            onnx_genai_metadata::ToolProtocol::from_declaration(
                &onnx_genai_metadata::ToolProtocolDeclaration {
                    identity: "tagged-json".into(),
                    version: "v1".into(),
                },
            )?,
            crate::ToolCallPolicy::Required,
            Default::default(),
        ));
        for index in 0..3 {
            let quantum = authority.begin_quantum()?;
            let native_turn = engine.admit_native_cursor_test_turn()?;
            let pending = cursor.advance(
                engine.native_session.as_mut().unwrap(),
                &engine.workflow,
                &tokenizer,
                &quantum,
                native_turn.output_authority(),
            )?;
            assert_eq!(pending.is_terminal(), index == 2);
            let (_history, _map, events, _pcm, continuation) =
                commit_pending(pending, quantum, native_turn)?.into_parts();
            assert_eq!(events.len(), 1);
            assert_eq!(events.events()[0].token_id, [5, 15, 26][index]);
            match continuation {
                NativeQuantumContinuation::Terminal(response) => {
                    let terminal =
                        response.complete(&engine.workflow, authority.finish_response()?)?;
                    assert_eq!(terminal.finish_reason, FinishReason::ToolCalls);
                    assert_eq!(terminal.tool_calls.len(), 1);
                    assert_eq!(terminal.tool_calls[0].name, "weather");
                    assert_eq!(
                        serde_json::from_str::<serde_json::Value>(
                            &terminal.tool_calls[0].arguments
                        )?,
                        serde_json::json!({"city":"Paris"})
                    );
                    return Ok(());
                }
                NativeQuantumContinuation::Continue(next) => cursor = next,
            }
        }
        anyhow::bail!("the explicit terminal fixture never completed")
    }
    fn terminal_publications(
        engine: &mut Engine,
        authority: &StreamingGenerationControl,
    ) -> anyhow::Result<NativeResponseCommit> {
        let cursor = fresh_cursor(
            engine,
            GenerateOptions {
                max_new_tokens: 1,
                temperature: 0.0,
                ..Default::default()
            },
            authority,
        )?;
        let quantum = authority.begin_quantum()?;
        let native_turn = engine.admit_native_cursor_test_turn()?;
        let pending = cursor.advance(
            engine.native_session.as_mut().unwrap(),
            &engine.workflow,
            engine.tokenizer.as_ref().unwrap(),
            &quantum,
            native_turn.output_authority(),
        )?;
        assert!(pending.is_terminal());
        assert!(
            engine
                .workflow
                .take_committed_output_publications()
                .is_empty(),
            "staged finality cannot escape before physical commit"
        );
        let (_history, _map, events, _pcm, continuation) =
            commit_pending(pending, quantum, native_turn)?.into_parts();
        assert_eq!(events.len(), 1);
        assert!(
            engine
                .workflow
                .take_committed_output_publications()
                .is_empty(),
            "a token quantum receipt alone cannot publish response outputs"
        );
        match continuation {
            NativeQuantumContinuation::Terminal(response) => Ok(response),
            NativeQuantumContinuation::Continue(_) => {
                anyhow::bail!("single token fixture did not terminate")
            }
        }
    }

    #[test]
    fn native_response_publications_require_completion_and_clear_stale_frames() -> anyhow::Result<()>
    {
        let mut engine = engine()?;
        let authority = StreamingGenerationControl::new();
        let prepared = terminal_publications(&mut engine, &authority)?;
        prepared.complete(&engine.workflow, authority.finish_response()?)?;
        let publications = engine.workflow.take_committed_output_publications();
        assert!(
            !publications.is_empty(),
            "the fixture must really emit canonical output publications"
        );
        assert!(publications.iter().all(|publication| matches!(
            publication,
            crate::pipeline::WorkflowOutputPublication::Materialized {
                finality: crate::pipeline::OutputFinality::Final,
                ..
            } | crate::pipeline::WorkflowOutputPublication::Event {
                finality: crate::pipeline::OutputFinality::Final,
                ..
            }
        )));
        // Leave a real earlier response queued, then begin and abandon another.
        let authority = StreamingGenerationControl::new();
        terminal_publications(&mut engine, &authority)?
            .complete(&engine.workflow, authority.finish_response()?)?;
        let next = StreamingGenerationControl::new();
        let cursor = fresh_cursor(
            &mut engine,
            GenerateOptions {
                max_new_tokens: 1,
                ..Default::default()
            },
            &next,
        )?;
        drop(cursor);
        assert!(
            engine
                .workflow
                .take_committed_output_publications()
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn native_response_publications_reject_foreign_or_extended_completion() -> anyhow::Result<()> {
        let mut engine = engine()?;
        let authority = StreamingGenerationControl::new();
        let prepared = terminal_publications(&mut engine, &authority)?;
        let foreign = StreamingGenerationControl::new();
        let _receipt = foreign.begin_quantum()?.begin_commit()?.finish();
        let error = prepared
            .complete(&engine.workflow, foreign.finish_response()?)
            .unwrap_err();
        assert!(format!("{error:#}").contains("completion proof does not match"));
        assert!(
            engine
                .workflow
                .take_committed_output_publications()
                .is_empty()
        );
        let authority = StreamingGenerationControl::new();
        let prepared = terminal_publications(&mut engine, &authority)?;
        let _receipt = authority.begin_quantum()?.begin_commit()?.finish();
        let error = prepared
            .complete(&engine.workflow, authority.finish_response()?)
            .unwrap_err();
        assert!(format!("{error:#}").contains("completion proof does not match"));
        assert!(
            engine
                .workflow
                .take_committed_output_publications()
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn native_response_publications_reject_other_worker_and_cancelled_response()
    -> anyhow::Result<()> {
        let mut engine = engine()?;
        let other = self::engine()?;
        let authority = StreamingGenerationControl::new();
        let prepared = terminal_publications(&mut engine, &authority)?;
        let error = prepared
            .complete(&other.workflow, authority.finish_response()?)
            .unwrap_err();
        assert!(format!("{error:#}").contains("another workflow worker"));
        assert!(
            engine
                .workflow
                .take_committed_output_publications()
                .is_empty()
        );
        let authority = StreamingGenerationControl::new();
        let prepared = terminal_publications(&mut engine, &authority)?;
        assert!(authority.cancel());
        assert!(authority.finish_response().is_err());
        drop(prepared);
        assert!(
            engine
                .workflow
                .take_committed_output_publications()
                .is_empty()
        );
        Ok(())
    }
    #[test]
    fn native_publication_admission_distinguishes_local_ordering_from_external_effects()
    -> anyhow::Result<()> {
        let engine = engine()?;
        let workflow = engine.workflow.workflow_spec();
        let compiled = onnx_genai_metadata::lowering::compile_workflow((workflow).view())
            .map_err(anyhow::Error::msg)?;
        assert!(
            !compiled.initial_effects().is_empty(),
            "the fixture must actually contain compiler-generated ordering domains"
        );
        assert!(workflow.effects.is_empty());
        assert!(
            workflow
                .components
                .values()
                .all(|component| component.effects.is_empty())
        );
        NativeGenerationCursor::validate(&engine.workflow)?;
        let mut declared = workflow.clone();
        declared.effects.insert(
            "arbitrary_external_domain".to_owned(),
            onnx_genai_metadata::EffectContract {
                retry: onnx_genai_metadata::EffectRetryClass::Transactional,
                speculation_safety: Default::default(),
            },
        );
        let error =
            WorkflowGenerationCursor::validate_native_external_effects(&declared).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("whole-pass external effect participant")
        );
        declared.effects.clear();
        declared
            .components
            .values_mut()
            .next()
            .context("fixture must contain a real component")?
            .effects
            .push("independent_external_domain".to_owned());
        let error =
            WorkflowGenerationCursor::validate_native_external_effects(&declared).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("whole-pass external effect participant")
        );
        Ok(())
    }
    mod pcm_fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_streaming_pcm.rs"
        ));
    }
    fn pcm_engine() -> anyhow::Result<(tempfile::TempDir, Engine)> {
        let root = tempfile::tempdir()?;
        pcm_fixture::build(
            root.path(),
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            pcm_fixture::Options::default(),
        );
        let engine = Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        Ok((root, engine))
    }
    fn fresh_pcm_cursor(
        engine: &mut Engine,
        steps: usize,
        authority: &StreamingGenerationControl,
    ) -> anyhow::Result<NativeGenerationCursor> {
        let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
        let options = GenerateOptions {
            max_new_tokens: steps,
            stop_on_eos: false,
            temperature: 0.0,
            ..Default::default()
        };
        let chain = chain(&options, &tokenizer)?;
        let pcm = crate::pipeline::StreamingPcmOutput::resolve(
            engine.workflow.workflow_spec(),
            "audio",
            crate::pipeline::AudioOutputFormat::PcmF32Le,
        )?;
        let native = engine.native_session.as_mut().unwrap();
        native.reset()?;
        NativeGenerationCursor::start(
            native,
            &engine.workflow,
            &engine.workflow,
            &tokenizer,
            vec![0],
            vec![0],
            PreparedPrompt::Reused { tokens: 0 },
            options,
            chain,
            None,
            authority,
            None,
            Some(pcm),
        )
    }
    fn pcm_samples(batch: crate::pipeline::CommittedPcmBatch) -> Vec<f32> {
        batch
            .into_iter()
            .flat_map(|audio| {
                audio
                    .bytes
                    .chunks_exact(4)
                    .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                    .collect::<Vec<_>>()
            })
            .collect()
    }
    #[test]
    fn native_pcm_quanta_publish_only_matching_physical_receipts_and_keep_other_outputs_terminal()
    -> anyhow::Result<()> {
        let (_root, mut engine) = pcm_engine()?;
        let authority = StreamingGenerationControl::new();
        let mut cursor = fresh_pcm_cursor(&mut engine, 2, &authority)?;
        let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
        let mut samples = Vec::new();
        for step in 0..2 {
            let quantum = authority.begin_quantum()?;
            let turn = engine.admit_native_cursor_test_turn()?;
            let pending = cursor.advance(
                engine.native_session.as_mut().unwrap(),
                &engine.workflow,
                &tokenizer,
                &quantum,
                turn.output_authority(),
            )?;
            assert!(
                engine.take_committed_workflow_publications().is_empty(),
                "staged output cannot escape before its Native physical receipt"
            );
            let (_history, _map, events, pcm, continuation) =
                commit_pending(pending, quantum, turn)?.into_parts();
            assert_eq!(events.len(), 1);
            samples.extend(pcm_samples(pcm.context("actual PCM participant absent")?));
            assert_eq!(samples, pcm_fixture::expected_f32(1, step + 1));
            assert!(
                engine.take_committed_workflow_publications().is_empty(),
                "complementary response output remains private even after a PCM quantum commits"
            );
            match continuation {
                NativeQuantumContinuation::Continue(next) => {
                    assert_eq!(step, 0);
                    cursor = next;
                }
                NativeQuantumContinuation::Terminal(response) => {
                    assert_eq!(step, 1);
                    let result =
                        response.complete(&engine.workflow, authority.finish_response()?)?;
                    assert_eq!(result.token_ids, vec![1, 1]);
                    assert!(
                        authority.finish_response().is_err(),
                        "a response-success proof cannot publish twice"
                    );
                    let publications = engine.take_committed_workflow_publications();
                    assert!(publications.iter().any(|publication|matches!(publication,crate::pipeline::WorkflowOutputPublication::Materialized{output,..} if output=="summary")));
                    assert!(publications.iter().all(|publication|!matches!(publication,crate::pipeline::WorkflowOutputPublication::Materialized{output,..} if output=="audio")),"response completion must not duplicate separately committed PCM");
                    return Ok(());
                }
            }
        }
        anyhow::bail!("two real Native waveform quanta did not complete")
    }

    #[test]
    fn native_pcm_prepared_payloads_reject_foreign_response_or_turn_without_publication()
    -> anyhow::Result<()> {
        for foreign_response in [true, false] {
            let (_root, mut engine) = pcm_engine()?;
            let authority = StreamingGenerationControl::new();
            let cursor = fresh_pcm_cursor(&mut engine, 1, &authority)?;
            let quantum = authority.begin_quantum()?;
            let own = engine.admit_native_cursor_test_turn()?;
            let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
            let pending = cursor.advance(
                engine.native_session.as_mut().unwrap(),
                &engine.workflow,
                &tokenizer,
                &quantum,
                own.output_authority(),
            )?;
            assert!(
                pending.pcm.is_some(),
                "this negative must stage actual waveform bytes, not merely token events"
            );
            assert!(pending.is_terminal());
            let prepared = prepare_pending_history(pending)?;
            let error = if foreign_response {
                let other = StreamingGenerationControl::new();
                let foreign = other.begin_quantum()?.begin_commit()?.finish();
                match prepared.commit(foreign, own.commit()?) {
                    Ok(_) => anyhow::bail!("foreign response released actual PCM"),
                    Err(error) => error,
                }
            } else {
                let unrelated = engine.admit_native_cursor_test_turn()?;
                let gate = quantum.begin_commit()?;
                let error = match prepared.commit(gate.finish(), unrelated.commit()?) {
                    Ok(_) => anyhow::bail!("foreign physical turn released actual PCM"),
                    Err(error) => error,
                };
                own.abort(
                    &mut engine,
                    crate::pipeline::TurnAbortReason::ExecutionFailure,
                )?;
                error
            };
            let text = format!("{error:#}");
            assert!(
                if foreign_response {
                    text.contains("does not match the staged response/quantum")
                } else {
                    text.contains("physical receipt belongs to another turn")
                },
                "{text}"
            );
            assert!(authority.is_cancelled());
            assert!(engine.take_committed_workflow_publications().is_empty());
        }
        Ok(())
    }
}
