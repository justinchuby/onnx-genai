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

/// Commit-only token publication owned by one native decoder turn.
///
/// Native decode mutates its KV/session participants before it knows whether
/// the whole turn will complete. Holding the externally visible payloads here
/// makes an execution error after any selected token indistinguishable from a
/// turn that produced no output at all. `flush` consumes the journal, so a
/// successful turn cannot publish the same token twice through this authority.
#[cfg(feature = "native-backend")]
struct CommitOnlyTokenStager {
    limit: usize,
    tokens: Vec<crate::config::GenerateToken>,
}

#[cfg(feature = "native-backend")]
impl CommitOnlyTokenStager {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            tokens: Vec::new(),
        }
    }

    fn stage(&mut self, token: crate::config::GenerateToken) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.tokens.len() < self.limit,
            "atomic native output staging exhausted its {}-token admission after buffering {} \
             token(s); generation must not publish output beyond its admitted token budget",
            self.limit,
            self.tokens.len()
        );
        self.tokens
            .try_reserve(1)
            .context("failed to reserve the next atomic native output staging entry")?;
        self.tokens.push(token);
        Ok(())
    }

    /// Reject a divergent internal result before the turn commits. The callback
    /// journal is the exact output the decoder selected, not a reconstruction
    /// from a later result.
    fn validate(&self, result: &GenerateResult) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.tokens.len() == result.token_ids.len(),
            "native generation staged {} token event(s), but returned {} token id(s); refusing \
             to commit divergent output",
            self.tokens.len(),
            result.token_ids.len()
        );
        for (index, (staged, token_id)) in self.tokens.iter().zip(&result.token_ids).enumerate() {
            anyhow::ensure!(
                staged.token_id == *token_id,
                "native generation staged token {} at output index {index}, but returned token \
                 {token_id}; refusing to commit divergent output",
                staged.token_id
            );
        }
        Ok(())
    }

    /// Finish all fallible validation before changing any staged event. The
    /// complete table is built while the Native turn can still abort.
    fn prepare_channels(&mut self, result: &GenerateResult) -> anyhow::Result<()> {
        self.validate(result)?;
        crate::text_publication::validate_channel_fragments(result)?;
        for (index, token) in self.tokens.iter_mut().enumerate() {
            token.channels = result.channel_fragments.get(index).cloned();
        }
        Ok(())
    }

    /// Deliver a committed, immutable journal in original token order.
    ///
    /// A receiver failure here is a post-commit delivery failure, matching the
    /// decoder-turn contract: it cannot turn an already committed result into
    /// an abort after any token may have reached its consumer.
    fn flush(self, callback: Option<&mut GenerateTokenCallback<'_>>) -> anyhow::Result<()> {
        let Some(callback) = callback else {
            return Ok(());
        };
        for token in self.tokens {
            callback(token)?;
        }
        Ok(())
    }
}

#[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
thread_local! {
    static TEST_NATIVE_OUTPUT_STAGE_LIMIT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(all(test, feature = "native-backend"))]
type NativeOwnerAdmissionHook = Box<dyn FnOnce(u64) -> anyhow::Result<()>>;
#[cfg(all(test, feature = "native-backend"))]
thread_local! {
    static TEST_NATIVE_OWNER_ADMISSION: std::cell::RefCell<Option<NativeOwnerAdmissionHook>> =
        const { std::cell::RefCell::new(None) };
}
#[cfg(all(test, feature = "native-backend"))]
pub(super) fn with_native_owner_admission_hook<T>(
    hook: impl FnOnce(u64) -> anyhow::Result<()> + 'static,
    operation: impl FnOnce() -> T,
) -> T {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            TEST_NATIVE_OWNER_ADMISSION.with(|slot| slot.borrow_mut().take());
        }
    }
    TEST_NATIVE_OWNER_ADMISSION.with(|slot| {
        assert!(slot.borrow().is_none(), "owner admission hooks cannot nest");
        *slot.borrow_mut() = Some(Box::new(hook));
    });
    let _clear = Clear;
    operation()
}

#[cfg(feature = "native-backend")]
fn native_output_stage_limit(admitted_limit: usize) -> usize {
    #[cfg(any(test, feature = "test-output-staging"))]
    if let Some(limit) = TEST_NATIVE_OUTPUT_STAGE_LIMIT.with(std::cell::Cell::get) {
        return limit;
    }
    admitted_limit
}

#[cfg(all(test, feature = "native-backend"))]
fn with_native_output_stage_limit_for_test<T>(limit: usize, operation: impl FnOnce() -> T) -> T {
    TEST_NATIVE_OUTPUT_STAGE_LIMIT.with(|stage_limit| {
        let previous = stage_limit.replace(Some(limit));
        let output = operation();
        stage_limit.set(previous);
        output
    })
}

/// Typed baseline for the runtime-owned half of an admitted decoder turn.
///
/// Workflow cells use `TurnTransaction` directly. Decoder sessions cannot be
/// represented as `Value`s: their KV pages, runner bindings, and optional
/// draft session are owned by the engine. This participant uses the same
/// transaction/baseline identities and snapshots every one of those owners
/// before the first mutation.
pub(crate) struct DecoderTurnParticipant {
    turn: crate::pipeline::TurnTransaction,
    tokens: Vec<TokenId>,
    kv_token_count: usize,
    sampled_fastpath_failed: bool,
    speculative_stats: SpeculativeStats,
    connector_stats: ConnectorStats,
    decode: crate::decode::DecodeTurnBaseline,
    draft: Option<DraftTurnParticipant>,
    full_prompt_undo: Option<FullPromptUndo>,
}

struct DraftTurnParticipant {
    tokens: Vec<TokenId>,
    kv_token_count: usize,
    decode: crate::decode::DecodeTurnBaseline,
}

// Full replacement can destroy already committed KV. Keep the original
// decoder owners and a COW page reference until the replacement turn commits.
struct FullPromptUndo {
    target_decode: DecodeState,
    target_pages: SessionId,
    draft: Option<(DecodeState, SessionId)>,
}

fn restore_full_prompt_pages(
    cache: &mut PagedKvCache,
    destination: SessionId,
    backup: SessionId,
) -> anyhow::Result<()> {
    let length = cache
        .len(backup)
        .context("Full prompt rollback lost its retained KV sequence")?;
    let start = cache
        .page_table
        .sequence_start(backup)
        .context("Full prompt rollback lost its retained KV start")?;
    let sink = cache.page_table.sequence_sink_len(backup).unwrap_or(0);
    // Transfer retained references; removing sequence metadata does not free pages.
    let pages = cache.page_table.remove_sequence(backup);
    let discarded = cache.page_table.remove_sequence(destination);
    for page in discarded {
        cache.page_table.free(page);
    }
    // rewind_to adjusts a shared last page's filled metadata. The old bytes
    // stayed protected by COW; restore every retained page extent as well.
    let retained = sink + length.saturating_sub(start.max(sink));
    let page_size = cache.page_table.page_size;
    for (index, id) in pages.iter().enumerate() {
        let filled = retained.saturating_sub(index * page_size).min(page_size);
        if let Some(page) = cache.page_table.pages.get_mut(id) {
            page.filled = page.filled.max(filled);
        }
    }
    // Move the original page-list allocation back instead of growing a new
    // list while handling an execution failure.
    // Recreate all metadata entries removed with the candidate sequence.
    // set_sequence_* update existing entries; they do not insert absent ones.
    cache.page_table.create_sequence(destination);
    cache.page_table.sequences.insert(destination, pages);
    cache.page_table.set_sequence_len(destination, length);
    cache.page_table.set_sequence_start(destination, start);
    cache.page_table.set_sequence_sink_len(destination, sink);
    Ok(())
}

impl DecoderTurnParticipant {
    pub(crate) fn admit(
        transaction: crate::pipeline::TurnTransactionId,
        state: &mut EngineSession,
        speculative_stats: SpeculativeStats,
        connector_stats: ConnectorStats,
    ) -> anyhow::Result<Self> {
        let decode = state
            .decode_state
            .snapshot_turn_baseline(state.kv_token_count)
            .context("cannot admit atomic decoder turn for target state")?;
        let draft = state
            .draft
            .as_mut()
            .map(|draft| {
                Ok::<DraftTurnParticipant, anyhow::Error>(DraftTurnParticipant {
                    tokens: draft.tokens.clone(),
                    kv_token_count: draft.kv_token_count,
                    decode: draft
                        .decode_state
                        .snapshot_turn_baseline(draft.kv_token_count)
                        .context("cannot admit atomic decoder turn for draft state")?,
                })
            })
            .transpose()?;
        Ok(Self {
            turn: crate::pipeline::TurnTransaction::admit_runtime_participant(transaction),
            tokens: state.tokens.clone(),
            kv_token_count: state.kv_token_count,
            sampled_fastpath_failed: state.sampled_fastpath_failed,
            speculative_stats,
            connector_stats,
            decode,
            draft,
            full_prompt_undo: None,
        })
    }

    fn protect_full_prompt(
        &mut self,
        engine: &mut Engine,
        id: SessionId,
        state: &mut EngineSession,
        prompt: &[TokenId],
    ) -> anyhow::Result<()> {
        let materialized = if state.decode_state.has_runner() {
            state.decode_state.runner_len()
        } else {
            state.kv_token_count
        };
        let keep = crate::kv_bridge::common_prefix_len(&state.tokens, prompt)
            .min(materialized)
            .min(prompt.len().saturating_sub(1));
        let draft_rewinds = state.draft.as_ref().is_some_and(|draft| {
            crate::kv_bridge::common_prefix_len(&draft.tokens, prompt).min(keep)
                < draft.kv_token_count
        });
        if keep == materialized && !draft_rewinds {
            return Ok(());
        }
        if state.tokens.is_empty() {
            return Ok(());
        }
        let candidate = state.decode_state.clone_for_session_fork(
            engine.new_target_decode_state()?, state.kv_token_count, "Full prompt target", "ort"
        ).context("Full prompt replacement requires an independently cloneable decoder; use Append or a decoder with owned KV export/import")?;
        let draft_candidate = match (&engine.draft, &state.draft) {
            (Some(model), Some(draft)) => Some(
                draft
                    .decode_state
                    .clone_for_session_fork(
                        DecodeState::new_for_path_with_io(
                            &model.session,
                            &model.decode_path,
                            model.io.as_ref(),
                        )?,
                        draft.kv_token_count,
                        "Full prompt draft",
                        "ort",
                    )
                    .context(
                        "Full prompt replacement requires an independently cloneable draft decoder",
                    )?,
            ),
            (None, None) => None,
            _ => anyhow::bail!(
                "Full prompt replacement cannot change the admitted draft participant topology"
            ),
        };
        let target_pages = engine
            .kv_cache
            .fork(id, engine.kv_cache.len(id)?)
            .context("cannot retain target KV pages before Full prompt replacement")?;
        let draft_pages = match (&mut engine.draft, &state.draft) {
            (Some(model), Some(draft)) => match model
                .kv_cache
                .len(draft.seq)
                .and_then(|length| model.kv_cache.fork(draft.seq, length))
            {
                Ok(seq) => Some(seq),
                Err(error) => {
                    engine.kv_cache.remove(target_pages)?;
                    return Err(error)
                        .context("cannot retain draft KV pages before Full prompt replacement");
                }
            },
            _ => None,
        };
        let target_decode = std::mem::replace(&mut state.decode_state, candidate);
        let draft = match (&mut state.draft, draft_candidate, draft_pages) {
            (Some(state), Some(candidate), Some(seq)) => {
                Some((std::mem::replace(&mut state.decode_state, candidate), seq))
            }
            _ => None,
        };
        self.full_prompt_undo = Some(FullPromptUndo {
            target_decode,
            target_pages,
            draft,
        });
        Ok(())
    }

    pub(crate) fn commit(
        mut self,
        engine: &mut Engine,
    ) -> anyhow::Result<crate::pipeline::TurnTransactionOutcome> {
        if let Some(undo) = self.full_prompt_undo.take() {
            engine.kv_cache.remove(undo.target_pages)?;
            if let Some((_, seq)) = undo.draft {
                engine
                    .draft
                    .as_mut()
                    .context("Full prompt commit lost its draft decoder")?
                    .kv_cache
                    .remove(seq)?;
            }
        }
        Ok(self.turn.commit_runtime_participant()?)
    }

    /// Publish commit-only token output after all decoder participants have
    /// committed. Callback delivery is deliberately outside the turn: a callback
    /// error reports a failed delivery of an already committed result, never an
    /// execution failure that would require retracting an irrevocable publication.
    fn publish_committed_tokens(
        pieces: Option<&crate::TokenTextFragments>,
        result: &GenerateResult,
        token_timings: &[(TokenId, Option<crate::config::GenerationTimings>)],
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<()> {
        let Some(callback) = callback else {
            return Ok(());
        };
        let pieces = pieces.context(
            "committed decoder callback fragments were not admitted before semantic commit",
        )?;
        for (index, (token_id, text)) in result
            .token_ids
            .iter()
            .copied()
            .zip(pieces.iter())
            .enumerate()
        {
            callback(crate::config::GenerateToken {
                channels: result.channel_fragments.get(index).cloned(),
                timings: token_timings.get(index).and_then(|(_, sample)| *sample),
                logprob: result
                    .logprobs
                    .as_ref()
                    .and_then(|values| values.get(index))
                    .cloned(),
                token_id,
                text: text.clone(),
                finish_reason: (index + 1 == result.token_ids.len())
                    .then(|| result.finish_reason.clone()),
            })?;
        }
        Ok(())
    }

    pub(crate) fn abort(
        mut self,
        engine: &mut Engine,
        session_id: SessionId,
        state: &mut EngineSession,
        reason: crate::pipeline::TurnAbortReason,
    ) -> anyhow::Result<crate::pipeline::TurnTransactionOutcome> {
        let full_undo = self.full_prompt_undo.take();
        let restored_full = full_undo.is_some();
        if let Some(undo) = full_undo {
            restore_full_prompt_pages(&mut engine.kv_cache, session_id, undo.target_pages)?;
            state.decode_state = undo.target_decode;
            state.tokens = self.tokens.clone();
            state.kv_token_count = self.kv_token_count;
            match (
                engine.draft.as_mut(),
                state.draft.as_mut(),
                undo.draft,
                self.draft.as_ref(),
            ) {
                (Some(model), Some(state), Some((decode, pages)), Some(baseline)) => {
                    restore_full_prompt_pages(&mut model.kv_cache, state.seq, pages)?;
                    state.decode_state = decode;
                    state.tokens = baseline.tokens.clone();
                    state.kv_token_count = baseline.kv_token_count;
                }
                (None, None, None, None) => {}
                _ => anyhow::bail!("Full prompt rollback lost its admitted draft participant"),
            }
        }
        let session = engine.session.as_deref().context(MISSING_ORT_SESSION)?;
        if !restored_full {
            crate::kv_bridge::restore_decode_turn_baseline(crate::kv_bridge::DecodeTurnRestore {
                session,
                kv_model: engine.kv_model.as_ref(),
                kv_cache: &mut engine.kv_cache,
                seq: session_id,
                tokens: &mut state.tokens,
                decode_state: &mut state.decode_state,
                kv_token_count: &mut state.kv_token_count,
                baseline_tokens: &self.tokens,
                baseline_kv_token_count: self.kv_token_count,
                baseline: &self.decode,
            })
            .context("failed to restore target decoder participant to atomic-turn baseline")?;
        }
        state.sampled_fastpath_failed = self.sampled_fastpath_failed;
        engine.last_speculative_stats = self.speculative_stats;
        engine.connector.restore_stats(self.connector_stats);
        if !restored_full {
            match (engine.draft.as_mut(), state.draft.as_mut(), self.draft) {
                (Some(model), Some(state), Some(baseline)) => {
                    crate::kv_bridge::restore_decode_turn_baseline(
                        crate::kv_bridge::DecodeTurnRestore {
                            session: &model.session,
                            kv_model: model.kv_model.as_ref(),
                            kv_cache: &mut model.kv_cache,
                            seq: state.seq,
                            tokens: &mut state.tokens,
                            decode_state: &mut state.decode_state,
                            kv_token_count: &mut state.kv_token_count,
                            baseline_tokens: &baseline.tokens,
                            baseline_kv_token_count: baseline.kv_token_count,
                            baseline: &baseline.decode,
                        },
                    )
                    .context(
                        "failed to restore draft decoder participant to atomic-turn baseline",
                    )?;
                }
                (None, None, None) => {}
                _ => anyhow::bail!(
                    "cannot abort atomic decoder turn: draft participant topology changed during \
                 execution; retain the admitted draft session until the turn resolves"
                ),
            }
        }
        Ok(self.turn.abort(reason)?)
    }
}

/// Unique physical-turn output authority. Only the Native participant mints
/// these keys and its successful commit creates the matching receipt.
#[cfg(feature = "native-backend")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NativeOutputPhase {
    Open,
    Staged,
    Committed,
    Aborted,
}
#[cfg(feature = "native-backend")]
#[derive(Clone)]
pub(crate) struct NativeTurnOutputAuthority {
    turn: std::rc::Rc<std::cell::Cell<NativeOutputPhase>>,
    physical_origin: std::sync::Arc<()>,
    logical_identity: crate::native_decode::NativeLogicalStateIdentity,
}
#[cfg(feature = "native-backend")]
pub(crate) struct NativeCommittedTurn {
    authority: NativeTurnOutputAuthority,
    _outcome: crate::pipeline::TurnTransactionOutcome,
}
#[cfg(feature = "native-backend")]
impl NativeTurnOutputAuthority {
    pub(crate) fn logical_identity(&self) -> crate::native_decode::NativeLogicalStateIdentity {
        self.logical_identity
    }
    pub(crate) fn physical_origin(&self) -> &std::sync::Arc<()> {
        &self.physical_origin
    }
    pub(crate) fn ensure_native(
        &self,
        native: &crate::native_decode::NativeDecodeSession,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            std::sync::Arc::ptr_eq(&self.physical_origin, native.physical_output_origin()),
            "Native output authority belongs to another physical decoder; advance only the session covered by the admitted Native participant"
        );
        anyhow::ensure!(
            self.turn.get() == NativeOutputPhase::Open,
            "Native output turn is {:?}; stage output exactly once while its physical participant remains uncommitted",
            self.turn.get()
        );
        Ok(())
    }
    pub(crate) fn ensure_rollback_native(
        &self,
        native: &crate::native_decode::NativeDecodeSession,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            std::sync::Arc::ptr_eq(&self.physical_origin, native.physical_output_origin())
                && self.turn.get() == NativeOutputPhase::Aborted,
            "Native rollback requires the aborted turn authority for this exact physical decoder; preserve its admitted checkpoint owner"
        );
        Ok(())
    }
    pub(crate) fn begin_staging(
        &self,
        native: &crate::native_decode::NativeDecodeSession,
    ) -> anyhow::Result<()> {
        self.ensure_native(native)?;
        self.turn.set(NativeOutputPhase::Staged);
        Ok(())
    }
    pub(crate) fn matches(&self, committed: &NativeCommittedTurn) -> bool {
        std::rc::Rc::ptr_eq(&self.turn, &committed.authority.turn)
            && self.turn.get() == NativeOutputPhase::Committed
    }
}
#[cfg(feature = "native-backend")]
enum NativeBufferedExecution {
    Direct(Box<GenerateResult>),
    Speculative(Box<crate::native_speculative::PendingNativeBufferedGeneration>),
}
#[cfg(feature = "native-backend")]
impl std::ops::Deref for NativeBufferedExecution {
    type Target = GenerateResult;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Direct(result) => result,
            Self::Speculative(prepared) => prepared.result(),
        }
    }
}
#[cfg(feature = "native-backend")]
impl std::ops::DerefMut for NativeBufferedExecution {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Direct(result) => result,
            Self::Speculative(prepared) => prepared.result_mut(),
        }
    }
}
#[cfg(feature = "native-backend")]
impl NativeBufferedExecution {
    fn prepare_history(
        self,
        history: crate::TokenIds,
    ) -> anyhow::Result<PreparedNativeBufferedExecution> {
        let output = match self {
            Self::Direct(result) => PreparedNativeBufferedOutput::Direct(result),
            Self::Speculative(pending) => PreparedNativeBufferedOutput::Speculative(Box::new(
                (*pending).prepare_history(&history)?,
            )),
        };
        Ok(PreparedNativeBufferedExecution { output, history })
    }
}
#[cfg(feature = "native-backend")]
enum PreparedNativeBufferedOutput {
    Direct(Box<GenerateResult>),
    Speculative(Box<crate::native_speculative::PreparedNativeBufferedGeneration>),
}
#[cfg(feature = "native-backend")]
struct PreparedNativeBufferedExecution {
    output: PreparedNativeBufferedOutput,
    history: crate::TokenIds,
}
#[cfg(feature = "native-backend")]
impl PreparedNativeBufferedExecution {
    fn complete(
        self,
        committed: NativeCommittedTurn,
    ) -> anyhow::Result<(
        GenerateResult,
        crate::TokenIds,
        Option<crate::speculative::ngram_checkpoint::CommittedNgramCheckpoint>,
    )> {
        let (result, map) = match self.output {
            PreparedNativeBufferedOutput::Direct(result) => (*result, None),
            PreparedNativeBufferedOutput::Speculative(prepared) => {
                (*prepared).complete(committed)?
            }
        };
        Ok((result, self.history, map))
    }
}
/// Contain a Native state operation at a transaction boundary. Provider
/// panics become ordinary rollback errors so every remaining participant and
/// logical-owner poison/recovery path still runs.
#[cfg(feature = "native-backend")]
pub(crate) fn native_state_boundary<T>(
    operation: &str,
    work: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)) {
        Ok(result) => result,
        Err(payload) => {
            let detail = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("non-string panic payload");
            anyhow::bail!(
                "Native {operation} panicked: {detail}; abort the complete owning turn and reload it if state restoration fails"
            )
        }
    }
}

#[cfg(feature = "native-backend")]
pub(crate) struct NativeDecoderTurnParticipant {
    #[cfg(feature = "native-cuda")]
    cuda_owner_swap: Option<CudaOwnerSwapUndo>,
    output_authority: NativeTurnOutputAuthority,
    turn: crate::pipeline::TurnTransaction,
    session_id: SessionId,
    identity: crate::native_decode::NativeLogicalStateIdentity,
    baseline: NativeTurnBaseline,
    node_undo: Option<(
        Vec<crate::native_decode::NativeNodeState>,
        onnx_runtime_memory_governor::MemoryLease,
    )>,
    proposer_undo: Option<super::native_proposer_state::NativeProposerState>,
    speculative_stats: SpeculativeStats,
    connector_stats: ConnectorStats,
}

#[cfg(feature = "native-cuda")]
struct CudaOwnerSwapUndo {
    previous: SessionId,
}

#[cfg(feature = "native-cuda")]
impl CudaOwnerSwapUndo {
    fn publish(
        engine: &mut Engine,
        previous: SessionId,
        target: SessionId,
        candidate: crate::native_decode::NativeDecodeSession,
    ) -> Self {
        let outgoing = engine
            .native_session
            .replace(candidate)
            .expect("admitted decoder");
        engine
            .native_sessions
            .get_mut(&previous)
            .expect("admitted owner")
            .parked_cuda_owner = Some(Box::new(outgoing));
        engine.native_active_session = Some(target);
        Self { previous }
    }

    fn rollback(self, engine: &mut Engine) {
        let outgoing = engine
            .native_sessions
            .get_mut(&self.previous)
            .expect("the admitted turn retains its outgoing logical owner")
            .parked_cuda_owner
            .take()
            .expect("the admitted turn retains its outgoing CUDA decoder");
        engine.native_session = Some(*outgoing);
        engine.native_active_session = Some(self.previous);
    }
}

#[cfg(feature = "native-backend")]
#[derive(Clone, Copy)]
enum NativeSessionTarget {
    /// An implementation cache for a stateless request, not a named conversation.
    CachedRequest(SessionId),
    Conversation(SessionId),
}

#[cfg(feature = "native-backend")]
impl NativeSessionTarget {
    fn id(&self) -> SessionId {
        match self {
            Self::CachedRequest(id) | Self::Conversation(id) => *id,
        }
    }
}

#[cfg(feature = "native-backend")]
struct NativePreparedSessionPrompt {
    prefix: crate::decode_loop::PreparedPrompt,
    semantic_snapshot: Option<(Vec<TokenId>, Arc<NativePrefixSnapshot>)>,
}

#[cfg(feature = "native-backend")]
fn native_semantic_prefix_key(
    native: &crate::native_decode::NativeDecodeSession,
    prefix: &[TokenId],
) -> Vec<TokenId> {
    let mut key = Vec::with_capacity(18 + prefix.len());
    // The trie is engine-local. With file identity disabled the loaded
    // artifact is still bound by the snapshot's unforgeable physical origin.
    let conditioning = native.conditioning_identity();
    for identity in [
        native.state_identity.as_ref(),
        conditioning.as_ref().map(|identity| identity.bytes()),
    ] {
        key.push(u32::from(identity.is_some()));
        if let Some(bytes) = identity {
            key.extend(
                bytes
                    .chunks_exact(4)
                    .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]])),
            );
        }
    }
    key.extend_from_slice(prefix);
    key
}

#[cfg(feature = "native-backend")]
enum NativeTurnBaseline {
    Empty,
    Resident {
        candidate: crate::native_decode::resident::ResidentCandidate,
        length: usize,
    },
    ExactCpu(crate::native_decode::sequence_state::SequenceState),
    CudaPrefix {
        length: usize,
        checkpoint: crate::native_decode::RecurrentStateSnapshot,
        conditioning: crate::native_decode::NativeConditioningCheckpoint,
    },
    PreservedPrefix {
        length: usize,
        host_past: Option<crate::native_decode::NativeHostPastCheckpoint>,
        recurrent: Option<crate::native_decode::RecurrentStateSnapshot>,
        conditioning: crate::native_decode::NativeConditioningCheckpoint,
    },
    Complete {
        snapshot: crate::native_decode::NativePastSnapshot,
        _lease: onnx_runtime_memory_governor::MemoryLease,
    },
}

#[cfg(feature = "native-backend")]
impl NativeTurnBaseline {
    fn len(&self) -> Option<usize> {
        match self {
            Self::Empty => None,
            Self::Resident { length, .. } => Some(*length),
            Self::ExactCpu(boundary) => Some(boundary.position()),
            Self::PreservedPrefix { length, .. } | Self::CudaPrefix { length, .. } => Some(*length),
            Self::Complete { snapshot, .. } => Some(snapshot.len()),
        }
    }
}

#[cfg(feature = "native-backend")]
#[derive(Clone, Copy)]
enum NativeTurnPreparation {
    ResolvePromptPrefix,
    AppendPrefill,
    ResetPhysicalState,
}

#[cfg(feature = "native-backend")]
impl NativeDecoderTurnParticipant {
    pub(crate) fn output_authority(&self) -> &NativeTurnOutputAuthority {
        &self.output_authority
    }

    fn retain_exact_cpu_baseline(
        &mut self,
        engine: &mut Engine,
        prompt: &[TokenId],
        prepared: &mut crate::decode_loop::PreparedPrompt,
    ) -> anyhow::Result<()> {
        use crate::native_decode::sequence_state::{MaterializedPosition, SequenceState};

        if engine.native_active_session != Some(self.session_id)
            || engine.native_proposer.is_some()
            || !matches!(self.baseline, NativeTurnBaseline::PreservedPrefix { .. })
        {
            return Ok(());
        }
        let state = engine
            .native_sessions
            .get(&self.session_id)
            .context("admitted Native continuation lost its logical session; reopen the session")?;
        let native = engine
            .native_session
            .as_mut()
            .context("admitted Native continuation lost its physical decoder; reload the model")?;
        let length = native.current_len();
        if length > 0
            && self.baseline.len() == Some(length)
            && matches!(prepared, crate::decode_loop::PreparedPrompt::Reused { tokens } if *tokens == length)
            && state.ngram_checkpoint.is_none()
            && prompt.len() > length
            && matches!(state.tokens.len().checked_sub(length), Some(0 | 1))
            && native.request_conditioning_matches_materialized()
            && SequenceState::eligible(native)?
            && prompt.starts_with(&state.tokens)
        {
            self.output_authority.ensure_native(native)?;
            let checkpoint = SequenceState::capture(native, state.tokens.clone())?;
            let suffix = checkpoint.continuation(native, MaterializedPosition(length), prompt)?;
            *prepared = crate::decode_loop::PreparedPrompt::Exact {
                tokens: prompt.len() - suffix.len(),
            };
            self.baseline = NativeTurnBaseline::ExactCpu(checkpoint);
        }
        Ok(())
    }

    fn admit(
        engine: &mut Engine,
        target: NativeSessionTarget,
        prompt: &[TokenId],
    ) -> anyhow::Result<Self> {
        Self::admit_preparing(
            engine,
            target,
            prompt,
            NativeTurnPreparation::ResolvePromptPrefix,
        )
    }

    fn admit_reset(
        engine: &mut Engine,
        target: NativeSessionTarget,
        prompt: &[TokenId],
    ) -> anyhow::Result<Self> {
        Self::admit_preparing(
            engine,
            target,
            prompt,
            NativeTurnPreparation::ResetPhysicalState,
        )
    }

    fn admit_preparing(
        engine: &mut Engine,
        target: NativeSessionTarget,
        prompt: &[TokenId],
        preparation: NativeTurnPreparation,
    ) -> anyhow::Result<Self> {
        let session_id = target.id();
        let identity = engine.native_turn_identity(session_id)?;
        if let Some(native) = engine
            .native_session
            .as_ref()
            .filter(|native| native.has_resident_plan())
        {
            let length = native.current_len();
            let owner = engine.native_active_session;
            anyhow::ensure!(
                matches!(target, NativeSessionTarget::Conversation(_))
                    && matches!(preparation, NativeTurnPreparation::ResolvePromptPrefix)
                    && engine.native_proposer.is_none()
                    && (owner == Some(session_id) || (owner.is_none() && length == 0)),
                "trusted Device decoder only supports one named, append-only conversation without speculation; reload the model to change physical owners"
            );
            let tokens = engine.native_sessions[&session_id].tokens.as_slice();
            anyhow::ensure!(
                length < prompt.len() && tokens.get(..length) == prompt.get(..length),
                "trusted Device decoder cannot rewind or replace resident state at position {length}; append to the committed prefix"
            );
            return Ok(Self {
                #[cfg(feature = "native-cuda")]
                cuda_owner_swap: None,
                output_authority: NativeTurnOutputAuthority {
                    turn: std::rc::Rc::new(std::cell::Cell::new(NativeOutputPhase::Open)),
                    physical_origin: native.physical_output_origin().clone(),
                    logical_identity: identity,
                },
                turn: crate::pipeline::TurnTransaction::admit_runtime_participant(
                    engine.workflow.next_turn_transaction_id(),
                ),
                session_id,
                identity,
                baseline: NativeTurnBaseline::Resident {
                    candidate: engine.resident_decoder_state.begin(),
                    length,
                },
                node_undo: None,
                proposer_undo: None,
                speculative_stats: engine.last_speculative_stats,
                connector_stats: engine.connector.stats().clone(),
            });
        }
        #[cfg(feature = "native-cuda")]
        {
            anyhow::ensure!(
                engine.native_sessions[&session_id]
                    .parked_cuda_owner
                    .is_none(),
                "CUDA session {session_id} has a parked decoder; restore its checkpoint or reset the session before generating"
            );
            if let Some(previous) = engine.native_active_session
                && previous != session_id
                && engine.native_default_session != Some(previous)
                && matches!(target, NativeSessionTarget::Conversation(_))
                && engine
                    .native_session
                    .as_ref()
                    .is_some_and(|native| native.supports_independent_cuda_owner())
            {
                anyhow::ensure!(
                    engine.native_sessions[&session_id].tokens.is_empty(),
                    "CUDA session {session_id} has history but no parked decoder; reset it before switching to a fresh physical owner"
                );
                anyhow::ensure!(
                    engine.workflow.native_component_run_count().is_none(),
                    "CUDA owner parking cannot retain auxiliary workflow participants; switch using a standalone decoder"
                );
                anyhow::ensure!(
                    engine.native_proposer.is_none()
                        && engine.draft.is_none()
                        && engine.eagle3.is_none(),
                    "CUDA owner switching cannot retain a shared proposer; close the active session or disable speculation before switching"
                );
                anyhow::ensure!(
                    engine
                        .native_sessions
                        .values()
                        .all(|state| state.parked_cuda_owner.is_none()),
                    "CUDA owner switching supports one parked decoder; close or reset the parked session before switching"
                );
                let mut candidate = engine
                    .native_session
                    .as_ref()
                    .expect("checked governed CUDA owner")
                    .prepare_cuda_owner_candidate()?;
                candidate.bind_logical_state(identity)?;
                let undo = CudaOwnerSwapUndo::publish(engine, previous, session_id, candidate);
                return match Self::admit_preparing(engine, target, prompt, preparation) {
                    Ok(mut turn) => {
                        turn.cuda_owner_swap = Some(undo);
                        Ok(turn)
                    }
                    Err(error) => {
                        undo.rollback(engine);
                        Err(error)
                    }
                };
            }
        }
        let active_before = engine.native_active_session;
        if active_before.is_some()
            && (active_before != Some(session_id)
                || (matches!(target, NativeSessionTarget::CachedRequest(_))
                    && matches!(preparation, NativeTurnPreparation::ResolvePromptPrefix)))
        {
            let native = engine.native_session.as_mut().context(
                "cannot admit Native owner retention: the physical decoder is unavailable; reload the model",
            )?;
            if native.supports_past_snapshots()
                && (active_before != Some(session_id)
                    || native.has_semantic_node_state()?
                    || super::native_proposer_state::NativeProposerState::requires_owner_retention(
                        engine.native_proposer.as_ref(),
                    )?)
            {
                // Conditioning and abort can both reset the decoder. Capture
                // its outgoing owner before either can change that boundary.
                engine.retain_active_native_owner()?;
            }
        }
        let native = engine.native_session.as_mut().context(
            "cannot admit atomic native decoder turn: native decoder session is unavailable",
        )?;
        if active_before == Some(session_id) {
            native.ensure_logical_state(identity)?;
        }
        let baseline = if active_before != Some(session_id)
            || (matches!(target, NativeSessionTarget::CachedRequest(_))
                && matches!(preparation, NativeTurnPreparation::ResolvePromptPrefix))
        {
            NativeTurnBaseline::Empty
        } else {
            let length = native.current_len();
            // Prefix slicing can restore an append, but cannot undo a reset or
            // an overwrite. Generation re-evaluates a fully cached final token.
            let preserves_prefix =
                !matches!(preparation, NativeTurnPreparation::ResetPhysicalState)
                    && native.request_conditioning_matches_materialized()
                    && engine
                        .native_sessions
                        .get(&session_id)
                        .is_some_and(|state| {
                            (prompt.len() > length
                                || matches!(preparation, NativeTurnPreparation::AppendPrefill))
                                && common_prefix_len(&state.tokens, prompt) >= length
                        });
            if length > 0 && !preserves_prefix {
                if !native.supports_past_snapshots() {
                    return Err(PackageExecutionError::NativePromptReplacementUnavailable.into());
                }
                let bytes = native.snapshot_reservation_bytes()?;
                let lease = onnx_runtime_memory_governor::MemoryGovernor::reserve(
                    engine.governor.memory(),
                    onnx_runtime_memory_api::Tier::Host,
                    bytes,
                    Holder::DecoderTurnSnapshot.role(),
                    Holder::DecoderTurnSnapshot.id(),
                )
                .context("reserve host memory for atomic decoder prompt replacement")?;
                NativeTurnBaseline::Complete {
                    snapshot: native
                        .snapshot_past()
                        .context("capture complete native state before prompt replacement")?,
                    _lease: lease,
                }
            } else if preserves_prefix
                && let Some(checkpoint) = native
                    .capture_cuda_turn_checkpoint()
                    .context("capture stable CUDA state before native append")?
            {
                NativeTurnBaseline::CudaPrefix {
                    length,
                    checkpoint,
                    conditioning: native.capture_conditioning_checkpoint(),
                }
            } else {
                let host_past = native.capture_host_past_checkpoint();
                let recurrent = (host_past.is_none() && length > 0 && native.has_recurrent_state())
                    .then(|| native.snapshot_recurrent_state())
                    .transpose()
                    .context("capture non-prefix-sliceable state before native append")?;
                NativeTurnBaseline::PreservedPrefix {
                    length,
                    host_past,
                    recurrent,
                    conditioning: native.capture_conditioning_checkpoint(),
                }
            }
        };
        // Complete boundaries already own these bytes. Prefix-only and cold
        // boundaries still need semantic kernel undo independently of KV length.
        let node_undo = if !matches!(&baseline, NativeTurnBaseline::Complete { .. })
            && (native.supports_past_snapshots()
                || matches!(&baseline, NativeTurnBaseline::CudaPrefix { .. }))
        {
            let bytes = native.node_state_payload_bytes()?;
            if bytes == 0
                && (!matches!(&baseline, NativeTurnBaseline::CudaPrefix { .. })
                    || !native.has_semantic_node_state()?)
            {
                None
            } else {
                let lease = onnx_runtime_memory_governor::MemoryGovernor::reserve(
                    engine.governor.memory(),
                    onnx_runtime_memory_api::Tier::Host,
                    bytes,
                    Holder::DecoderTurnSnapshot.role(),
                    Holder::DecoderTurnSnapshot.id(),
                )
                .context("admit semantic kernel undo before executing a Native turn")?;
                Some((
                    native.capture_node_states(
                        crate::native_decode::NativeSnapshotPurpose::Independent,
                    )?,
                    lease,
                ))
            }
        } else {
            None
        };
        let proposer_undo = (native.supports_past_snapshots()
            || matches!(&baseline, NativeTurnBaseline::CudaPrefix { .. }))
        .then(|| {
            super::native_proposer_state::NativeProposerState::capture(
                engine.native_proposer.as_ref(),
            )
        })
        .transpose()
        .context("admit the complete Native proposer undo boundary before executing a turn")?;
        Ok(Self {
            #[cfg(feature = "native-cuda")]
            cuda_owner_swap: None,
            node_undo,
            proposer_undo,
            turn: crate::pipeline::TurnTransaction::admit_runtime_participant(
                engine.workflow.next_turn_transaction_id(),
            ),
            output_authority: NativeTurnOutputAuthority {
                turn: std::rc::Rc::new(std::cell::Cell::new(NativeOutputPhase::Open)),
                physical_origin: native.physical_output_origin().clone(),
                logical_identity: identity,
            },
            session_id,
            identity,
            baseline,
            speculative_stats: engine.last_speculative_stats,
            connector_stats: engine.connector.stats().clone(),
        })
    }

    pub(crate) fn commit(mut self) -> anyhow::Result<NativeCommittedTurn> {
        anyhow::ensure!(
            matches!(
                self.output_authority.turn.get(),
                NativeOutputPhase::Open | NativeOutputPhase::Staged
            ),
            "Native physical output authority is {:?}; admit a fresh turn instead of committing aborted or already committed state",
            self.output_authority.turn.get()
        );
        let outcome = self.turn.commit_runtime_participant()?;
        if let NativeTurnBaseline::Resident { candidate, .. } = self.baseline {
            candidate.commit();
        }
        self.output_authority.turn.set(NativeOutputPhase::Committed);
        Ok(NativeCommittedTurn {
            authority: self.output_authority,
            _outcome: outcome,
        })
    }

    pub(crate) fn abort(
        mut self,
        engine: &mut Engine,
        reason: crate::pipeline::TurnAbortReason,
    ) -> anyhow::Result<crate::pipeline::TurnTransactionOutcome> {
        self.output_authority.turn.set(NativeOutputPhase::Aborted);
        engine.last_speculative_stats = self.speculative_stats;
        engine.connector.restore_stats(self.connector_stats);
        if let NativeTurnBaseline::Resident { length, .. } = &self.baseline {
            let decoder = engine
                .native_session
                .as_mut()
                .context("trusted Device decoder disappeared during abort; reload the model")?;
            decoder.current_len = *length;
            return Ok(self.turn.abort(reason)?);
        }
        #[cfg(feature = "native-cuda")]
        if let Some(undo) = self.cuda_owner_swap.take() {
            undo.rollback(engine);
            return Ok(self.turn.abort(reason)?);
        }
        let materialized_len = self.baseline.len();
        let cuda_prefix = matches!(&self.baseline, NativeTurnBaseline::CudaPrefix { .. });
        let restore_proposer = |engine: &Engine| {
            native_state_boundary("proposer rollback", || {
                self.proposer_undo.as_ref().map_or(Ok(()), |state| {
                    state.rollback(
                        engine.native_proposer.as_ref(),
                        "Native turn proposer rollback failed",
                    )
                })
            })
        };
        let early_proposer = cuda_prefix.then(|| restore_proposer(engine));
        let restored = native_state_boundary("target rollback", || {
            let native = engine.native_session.as_mut().context(
                "cannot abort atomic native decoder turn: native decoder session is unavailable",
            )?;
            let restored = match self.baseline {
                NativeTurnBaseline::Resident { .. } => {
                    unreachable!("resident abort handled before snapshot rollback")
                }
                NativeTurnBaseline::CudaPrefix {
                    checkpoint,
                    conditioning,
                    ..
                } => {
                    native.ensure_logical_state(self.identity)?;
                    if let Some((saved, _lease)) = &self.node_undo {
                        native.restore_node_states(saved)?;
                    }
                    if early_proposer.as_ref().is_some_and(Result::is_err) {
                        return Ok(());
                    }
                    return native.restore_cuda_turn_checkpoint(&checkpoint, conditioning);
                }
                NativeTurnBaseline::ExactCpu(boundary) => {
                    native.ensure_logical_state(self.identity)?;
                    boundary.restore_aborted_turn(native, &self.output_authority)
                }
                NativeTurnBaseline::PreservedPrefix {
                    length,
                    host_past,
                    recurrent,
                    conditioning,
                } => {
                    native.ensure_logical_state(self.identity)?;
                    native.validate_conditioning_checkpoint(&conditioning)?;
                    let restored = if let Some(checkpoint) = host_past {
                        native.restore_host_past_checkpoint(checkpoint)
                    } else if let Some(snapshot) = &recurrent {
                        native.restore_state_snapshot_at(snapshot, length)
                    } else {
                        native.rewind(length)
                    };
                    restored.and_then(|()| native.restore_conditioning_checkpoint(&conditioning))
                }
                NativeTurnBaseline::Complete { snapshot, _lease } => {
                    native.ensure_logical_state(self.identity)?;
                    native.restore_owned_turn_snapshot(snapshot, &self.output_authority)
                }
                NativeTurnBaseline::Empty => native.reset(),
            };
            restored.and_then(|()| {
                if let Some((saved, _lease)) = &self.node_undo {
                    native.restore_node_states(saved)
                } else {
                    Ok(())
                }
            })
        });
        // Attempt both rollbacks even if one fails. A proposer is separately
        // mutable physical execution state, not a cache of the target's tokens.
        let proposer_restored = early_proposer.unwrap_or_else(|| restore_proposer(engine));
        let restored = match (restored, proposer_restored) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
            (Err(main), Err(proposer)) => Err(main.context(format!(
                "Native proposer rollback also failed: {proposer:#}; reload this model"
            ))),
        };
        if let Err(rollback) = restored {
            engine.native_active_session = None;
            let logical_baseline_lost = materialized_len.is_some();
            if logical_baseline_lost {
                poison_native_generation(
                    &mut engine.native_sessions,
                    self.identity,
                    format!("{rollback:#}"),
                );
            }
            let recovery = native_state_boundary(
                "physical decoder recovery after failed rollback",
                || {
                    engine.native_session.as_mut().context(
                    "cannot recover failed atomic native decoder turn: native decoder session is unavailable",
                )?.reset()
                },
            );
            return match recovery {
                Ok(()) if logical_baseline_lost => Err(rollback.context(format!(
                    "logical session {} generation {} was poisoned and detached; the shared \
                     physical decoder was reset for sibling sessions",
                    self.session_id, self.identity.generation
                ))),
                Ok(()) => Err(rollback.context(
                    "the target logical session was not mutated; the prior physical decoder \
                     generation was reset and detached",
                )),
                Err(recovery) if logical_baseline_lost => Err(rollback.context(format!(
                    "logical session {} generation {} was poisoned and detached; shared physical \
                     decoder recovery also failed: {recovery:#}",
                    self.session_id, self.identity.generation
                ))),
                Err(recovery) => Err(rollback.context(format!(
                    "the target logical session was not mutated, but prior physical decoder \
                     generation recovery also failed: {recovery:#}"
                ))),
            };
        }
        engine.native_active_session = materialized_len.map(|_| self.session_id);
        Ok(self.turn.abort(reason)?)
    }
}

/// Hosted sessions keep executable state in workflow-owned cells.
struct HostedSessions<'a>(&'a mut Engine);

impl SessionLen for HostedSessions<'_> {
    fn logical_len(&self, id: SessionId) -> Option<usize> {
        hosted_logical_len(self.0, id)
    }
}

impl SessionStore for HostedSessions<'_> {
    fn validate_rewind(&self, _id: SessionId, _target: CheckedPosition) -> anyhow::Result<()> {
        // The workflow checks its committed participants before staging any writes.
        Ok(())
    }

    fn rewind(&mut self, id: SessionId, target: CheckedPosition) -> anyhow::Result<()> {
        #[cfg(feature = "native-backend")]
        if self.0.decode_backend == EngineDecodeBackend::Native {
            if target.get() != target.current().get() {
                self.0
                    .workflow
                    .rewind_encoder_session_decoder(&id.to_string(), target.get())?;
                self.0.workflow_sessions.insert(id, target.get());
            }
            return Ok(());
        }
        anyhow::bail!(
            "cannot rewind hosted session {id} from token {} to {}: token rewind requires a supported Native workflow; use a workflow checkpoint or reset the session",
            target.current().get(),
            target.get()
        )
    }

    fn reset(&mut self, id: SessionId) -> anyhow::Result<()> {
        let count = self
            .0
            .workflow_sessions
            .get_mut(&id)
            .context("workflow session disappeared during reset")?;
        self.0.workflow.reset_session_state(&id.to_string())?;
        *count = 0;
        Ok(())
    }

    fn close(&mut self, id: SessionId) -> anyhow::Result<()> {
        self.0.workflow.forget_session(&id.to_string())?;
        self.0.workflow_sessions.remove(&id);
        Ok(())
    }
}

/// The ORT backend as a [`SessionStore`]: a session in `Engine::sessions`, its
/// paged KV sequence, its scheduler entry, and any aligned draft state.
pub(super) struct OrtSessions<'a>(pub(super) &'a mut Engine);

impl SessionLen for OrtSessions<'_> {
    fn logical_len(&self, id: SessionId) -> Option<usize> {
        ort_logical_len(self.0, id)
    }
}

impl SessionStore for OrtSessions<'_> {
    fn validate_rewind(&self, id: SessionId, target: CheckedPosition) -> anyhow::Result<()> {
        let engine = &*self.0;
        let position = target.get();
        // Existence is guaranteed by the shared policy; a vanished session is a
        // no-op here rather than a second not-found path.
        let Some(state) = engine.sessions.get(&id) else {
            return Ok(());
        };
        validate_target_state_rewind_to_len(
            engine.kv_model.as_ref(),
            &engine.kv_cache,
            id,
            state,
            RewindRequest::new(position, RewindRunnerPolicy::RejectRunnerRewind),
        )?;
        if let (Some(draft_model), Some(draft)) = (&engine.draft, &state.draft) {
            let draft_target = position.min(draft.tokens.len());
            validate_draft_state_rewind_to_len(
                draft_model,
                draft,
                RewindRequest::new(draft_target, RewindRunnerPolicy::RejectRunnerRewind),
            )?;
        }
        Ok(())
    }

    fn rewind(&mut self, id: SessionId, target: CheckedPosition) -> anyhow::Result<()> {
        let engine = &mut *self.0;
        let position = target.get();
        engine.scheduler.complete(id);
        let mut state = engine
            .sessions
            .remove(&id)
            .with_context(|| format!("session {id} not found"))?;
        let result = (|| -> anyhow::Result<()> {
            let session = engine.session.as_deref().context(MISSING_ORT_SESSION)?;
            rewind_target_state_to_len(
                session,
                engine.kv_model.as_ref(),
                &mut engine.kv_cache,
                id,
                &mut state,
                RewindRequest::new(position, RewindRunnerPolicy::RejectRunnerRewind),
            )?;
            if let (Some(draft_model), Some(draft)) = (&mut engine.draft, &mut state.draft) {
                let draft_target = position.min(draft.tokens.len());
                rewind_draft_state_to_len(
                    draft_model,
                    draft,
                    RewindRequest::new(draft_target, RewindRunnerPolicy::RejectRunnerRewind),
                )?;
            }
            Ok(())
        })();
        engine.sessions.insert(id, state);
        result
    }

    fn reset(&mut self, id: SessionId) -> anyhow::Result<()> {
        let engine = &mut *self.0;
        engine.scheduler.complete(id);
        engine
            .kv_cache
            .remove(id)
            .map_err(|e| anyhow::anyhow!("Failed to reset KV sequence {id}: {e}"))?;
        engine.kv_cache.page_table.create_sequence(id);
        let decode_state = engine.new_target_decode_state()?;
        let state = engine
            .sessions
            .get_mut(&id)
            .context("session disappeared during reset")?;
        state.tokens.clear();
        state.kv_token_count = 0;
        state.decode_state = decode_state;
        if let (Some(draft_model), Some(draft)) = (&mut engine.draft, &mut state.draft) {
            draft_model
                .kv_cache
                .remove(draft.seq)
                .map_err(|e| anyhow::anyhow!("Failed to reset draft KV sequence: {e}"))?;
            draft.seq = draft_model.kv_cache.create_sequence();
            draft.tokens.clear();
            draft.kv_token_count = 0;
            draft.decode_state = DecodeState::new_for_path_with_io(
                &draft_model.session,
                &draft_model.decode_path,
                draft_model.io.as_ref(),
            )?;
        }
        Ok(())
    }

    fn close(&mut self, id: SessionId) -> anyhow::Result<()> {
        let engine = &mut *self.0;
        engine.scheduler.complete(id);
        let state = engine
            .sessions
            .remove(&id)
            .with_context(|| format!("session {id} not found"))?;
        engine
            .kv_cache
            .remove(id)
            .map_err(|e| anyhow::anyhow!("Failed to remove KV sequence {id}: {e}"))?;
        if let (Some(draft_model), Some(draft)) = (&mut engine.draft, state.draft) {
            draft_model
                .kv_cache
                .remove(draft.seq)
                .map_err(|e| anyhow::anyhow!("Failed to remove draft KV sequence: {e}"))?;
        }
        Ok(())
    }
}

/// The native backend as a [`SessionStore`]: a token history in
/// `Engine::native_sessions` and one in-process decoder that is rewound or reset
/// only while it holds this session's KV (`native_active_session`).
#[cfg(feature = "native-backend")]
struct NativeSessions<'a>(&'a mut Engine);

/// Commit a logical rewind only after any required materialized-state rewind.
///
/// A target at or beyond the decoder cursor removes only unmaterialized logical
/// tokens, so capability checks for a physical CSA/HCA rewind do not apply.
#[cfg(feature = "native-backend")]
fn apply_native_rewind(
    truncate_logical: impl FnOnce(usize),
    logical_target: usize,
    materialized_len: Option<usize>,
    rewind_materialized: impl FnOnce(usize) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    if let Some(current) = materialized_len {
        let target = logical_target.min(current);
        if target < current {
            rewind_materialized(target)?;
        }
    }
    truncate_logical(logical_target);
    Ok(())
}

#[cfg(feature = "native-backend")]
fn poison_native_generation(
    sessions: &mut HashMap<SessionId, NativeSessionState>,
    identity: crate::native_decode::NativeLogicalStateIdentity,
    reason: String,
) -> bool {
    let Some(state) = sessions.get_mut(&identity.session_id) else {
        return false;
    };
    if state.generation != identity.generation {
        return false;
    }
    state.poison = Some(reason);
    true
}

#[cfg(feature = "native-backend")]
fn healthy_native_identity(
    id: SessionId,
    state: &NativeSessionState,
) -> anyhow::Result<crate::native_decode::NativeLogicalStateIdentity> {
    if let Some(reason) = &state.poison {
        anyhow::bail!(
            "native logical session {id} generation {} is poisoned after an atomic rollback \
             failed: {reason}; reset the session to start a clean generation or close it",
            state.generation
        );
    }
    Ok(crate::native_decode::NativeLogicalStateIdentity {
        session_id: id,
        generation: state.generation,
    })
}

#[cfg(feature = "native-backend")]
impl SessionLen for NativeSessions<'_> {
    fn logical_len(&self, id: SessionId) -> Option<usize> {
        native_logical_len(self.0, id)
    }
}

#[cfg(feature = "native-backend")]
impl SessionStore for NativeSessions<'_> {
    fn validate_rewind(&self, id: SessionId, _target: CheckedPosition) -> anyhow::Result<()> {
        self.0.ensure_native_session_dispatchable(id)?;
        // The native decoder validates any required physical move before the
        // logical tail is committed in `rewind`.
        Ok(())
    }

    fn rewind(&mut self, id: SessionId, target: CheckedPosition) -> anyhow::Result<()> {
        let engine = &mut *self.0;
        let identity = engine.ensure_native_session_dispatchable(id)?;
        let position = target.get();
        let state = &engine.native_sessions[&id];
        #[cfg(feature = "native-cuda")]
        anyhow::ensure!(
            state.parked_cuda_owner.is_none(),
            "cannot rewind parked CUDA session {id}; resume it with its checkpoint or reset the session"
        );
        let next_revision = (position < state.tokens.len())
            .then(|| engine.next_native_commit_version(id))
            .transpose()?;
        if engine.native_active_session != Some(id)
            && let Some(boundary) = &state.retained_execution
        {
            anyhow::ensure!(
                position >= boundary.snapshot().len(),
                "cannot rewind dormant Native session {id} to {position}: its exact materialized boundary is {}; restore a checkpoint at the desired position",
                boundary.snapshot().len()
            );
        }
        let materialized_len = if engine.native_active_session == Some(id) {
            engine
                .native_session
                .as_ref()
                .context("native decoder session is unavailable")?
                .ensure_logical_state(identity)?;
            Some(
                engine
                    .native_session
                    .as_ref()
                    .context("native decoder session is unavailable")?
                    .current_len(),
            )
        } else {
            None
        };
        let native_session = &mut engine.native_session;
        let logical_tokens = engine
            .native_sessions
            .get_mut(&id)
            .map(|state| &mut state.tokens);
        apply_native_rewind(
            |target| {
                if let Some(tokens) = logical_tokens {
                    tokens.truncate(target);
                }
            },
            position,
            materialized_len,
            |physical_target| {
                native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?
                    .rewind(physical_target)
            },
        )?;
        let last_access = engine.touch_native_session();
        if let Some(state) = engine.native_sessions.get_mut(&id) {
            state.last_access = last_access;
            if let Some(revision) = next_revision {
                state.commit_version = revision;
                state.ngram_checkpoint = None;
                if materialized_len.is_some_and(|length| position < length) {
                    state.retained_execution = None;
                }
            }
        }
        Ok(())
    }

    fn reset(&mut self, id: SessionId) -> anyhow::Result<()> {
        let engine = &mut *self.0;
        let (identity, next_generation) = {
            let state = engine
                .native_sessions
                .get(&id)
                .with_context(|| format!("session {id} not found"))?;
            (
                crate::native_decode::NativeLogicalStateIdentity {
                    session_id: id,
                    generation: state.generation,
                },
                state
                    .generation
                    .checked_add(1)
                    .with_context(|| format!("native session {id} generation exhausted"))?,
            )
        };
        let was_active = engine.native_active_session == Some(id);
        let owns_physical = engine
            .native_session
            .as_ref()
            .is_some_and(|native| native.owns_logical_state(identity));
        if was_active || owns_physical {
            let native = engine
                .native_session
                .as_mut()
                .context("native decoder session is unavailable")?;
            native.ensure_logical_state_owner(identity)?;
            native
                .reset_semantic_owner()
                .with_context(|| format!("reset physical state for native session {id}"))?;
        }
        let last_access = engine.native_access_counter.saturating_add(1);
        engine.native_access_counter = last_access;
        let state = engine
            .native_sessions
            .get_mut(&id)
            .expect("native session was preflighted before physical reset");
        state.retained_execution = None;
        #[cfg(feature = "native-cuda")]
        {
            state.parked_cuda_owner = None;
        }
        state.tokens.clear();
        state.ngram_checkpoint = None;
        state.last_access = last_access;
        state.generation = next_generation;
        state.commit_version = super::model::NativeSessionCommitVersion::initial();
        state.poison = None;
        if was_active || owns_physical {
            engine.native_active_session = None;
        }
        Ok(())
    }

    fn close(&mut self, id: SessionId) -> anyhow::Result<()> {
        let engine = &mut *self.0;
        let identity = engine
            .native_sessions
            .get(&id)
            .map(|state| crate::native_decode::NativeLogicalStateIdentity {
                session_id: id,
                generation: state.generation,
            })
            .with_context(|| format!("session {id} not found"))?;
        let was_active = engine.native_active_session == Some(id);
        let owns_physical = engine
            .native_session
            .as_ref()
            .is_some_and(|native| native.owns_logical_state(identity));
        if was_active || owns_physical {
            let native = engine
                .native_session
                .as_mut()
                .context("native decoder session is unavailable")?;
            native.ensure_logical_state_owner(identity)?;
            native.reset().with_context(|| {
                format!("retire physical state for closing native session {id}")
            })?;
        }
        engine.native_sessions.remove(&id);
        if was_active || owns_physical {
            engine.native_active_session = None;
        }
        if engine.native_default_session == Some(id) {
            engine.native_default_session = None;
        }
        Ok(())
    }
}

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
            .flatten();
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
        let result = match result {
            Ok(prepared) => {
                let committed = turn.commit()?;
                self.native_sessions
                    .get_mut(&retained)
                    .expect("exclusive Native commit retains its logical owner")
                    .commit_version = next_version;
                let (mut result, history, map) = prepared.complete(committed)?;
                let stamp = self.touch_native_session();
                let state = self
                    .native_sessions
                    .get_mut(&retained)
                    .expect("admitted default cache remains until commit");
                state.tokens = history;
                state.retained_execution = None;
                if let Some(map) = map {
                    state.ngram_checkpoint = Some(map);
                }
                state.last_access = stamp;
                self.native_active_session = Some(retained);
                self.evict_native_sessions(retained);
                result.retained_cache_tokens = self
                    .native_session
                    .as_ref()
                    .context("committed Native cache is absent")?
                    .current_len();
                if let Some(control) = control {
                    control.finish_commit();
                }
                Ok(result)
            }
            Err(error) => {
                if let Some(control) = control {
                    control.abort_commit();
                }
                match turn.abort(
                    self,
                    if error
                        .downcast_ref::<crate::pipeline::GenerationCancelled>()
                        .is_some()
                    {
                        crate::pipeline::TurnAbortReason::Cancellation
                    } else {
                        crate::pipeline::TurnAbortReason::ExecutionFailure
                    },
                ) {
                    Ok(_) => Err(error),
                    Err(rollback) => Err(error.context(format!(
                        "atomic native cold turn failed and its baseline restoration also \
                         failed: {rollback:#}"
                    ))),
                }
            }
        };
        self.scheduler.complete(scheduler_session_id);
        result.and_then(|result| {
            staged_output.flush(callback)?;
            Ok(result)
        })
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
    fn native_turn_identity(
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
                    match result {
                        Ok(mut result) => {
                            turn.commit(self)?;
                            if let Some(control) = &control {
                                control.finish_commit();
                            }
                            if let Err(error) =
                                self.insert_cached_prefixes(session, &state, tokens.len())
                            {
                                tracing::debug!(%error, "prefill committed but optional prefix publication failed");
                            }
                            result.retained_cache_tokens =
                                retained_prefix_cache_tokens(&mut self.prefix_cache, &tokens);
                            Ok(result)
                        }
                        Err(error) => {
                            if let Some(control) = &control {
                                control.abort_commit();
                            }
                            let reason =
                                if error.downcast_ref::<crate::GenerationCancelled>().is_some() {
                                    crate::pipeline::TurnAbortReason::Cancellation
                                } else {
                                    crate::pipeline::TurnAbortReason::ExecutionFailure
                                };
                            if let Err(rollback) = turn.abort(self, session, &mut state, reason) {
                                return Err(error.context(format!("prompt-only decoder transaction failed and baseline restoration also failed: {rollback:#}")));
                            }
                            Err(error)
                        }
                    }
                })();
                self.sessions.insert(session, state);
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
                    native.prefill_prefix(pending)?;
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
            match result {
                Ok((result, history)) => {
                    turn.commit()?;
                    let last_access = self.touch_native_session();
                    let state = self
                        .native_sessions
                        .get_mut(&session)
                        .context("admitted native prefill session disappeared")?;
                    state.tokens = history;
                    state.retained_execution = None;
                    state.last_access = last_access;
                    state.commit_version = next_version;
                    if let Some(control) = control {
                        control.finish_commit();
                    }
                    self.evict_native_sessions(session);
                    Ok(result)
                }
                Err(error) => {
                    if let Some(control) = control {
                        control.abort_commit();
                    }
                    let reason = if error.downcast_ref::<crate::GenerationCancelled>().is_some() {
                        crate::pipeline::TurnAbortReason::Cancellation
                    } else {
                        crate::pipeline::TurnAbortReason::ExecutionFailure
                    };
                    if let Err(rollback) = turn.abort(self, reason) {
                        return Err(error.context(format!("native prompt-only transaction failed and baseline restoration also failed: {rollback:#}")));
                    }
                    Err(error)
                }
            }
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
        let result = match result {
            Ok((result, fragments)) => {
                let _outcome = turn.commit(self)?;
                if let Some(control) = &control {
                    control.finish_commit();
                }
                if !exceeded_context_limit(state.tokens.len(), max_context)
                    && let Err(error) =
                        self.insert_cached_prefixes(session_id, &state, prompt_tokens.len())
                {
                    tracing::debug!(
                        %error,
                        "committed decoder turn could not publish optional prefix-cache state"
                    );
                }
                Ok((result, fragments))
            }
            Err(error) => {
                if let Some(control) = &control {
                    control.abort_commit();
                }
                match turn.abort(
                    self,
                    session_id,
                    &mut state,
                    if error
                        .downcast_ref::<crate::pipeline::GenerationCancelled>()
                        .is_some()
                    {
                        crate::pipeline::TurnAbortReason::Cancellation
                    } else {
                        crate::pipeline::TurnAbortReason::ExecutionFailure
                    },
                ) {
                    Ok(_outcome) => Err(error),
                    Err(rollback) => Err(error.context(format!(
                        "atomic decoder turn failed and its baseline restoration also failed: \
                     {rollback:#}"
                    ))),
                }
            }
        };
        self.sessions.insert(session_id, state);
        self.scheduler.complete(session_id);
        result.and_then(|(result, fragments)| {
            DecoderTurnParticipant::publish_committed_tokens(
                fragments.as_ref(),
                &result,
                &token_timings,
                callback,
            )?;
            Ok(result)
        })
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
                native.prefill_prefix(&prompt_tokens[..boundary])?;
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
            .flatten();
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
            Some(NativeSpeculationKind::Qwen4Mtp | NativeSpeculationKind::DFlash2)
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
        let result = match result {
            Ok(prepared) => {
                let committed = turn.commit()?;
                if resident_dispatch {
                    self.native_active_session = Some(session_id);
                }
                self.native_sessions
                    .get_mut(&session_id)
                    .expect("exclusive Native commit retains its logical owner")
                    .commit_version = next_version;
                let (mut result, history, map) = prepared.complete(committed)?;
                // Staging validation and cancellation must finish before any
                // durable history or retention policy changes. The exclusive
                // engine borrow keeps this admitted session present until here.
                let last_access = self.touch_native_session();
                let state = self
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
                    self.prefix_cache.insert_snapshot(&key, snapshot);
                    self.native_recurrent_prefix_stats.stores += 1;
                }
                if let Some(control) = control {
                    control.finish_commit();
                }
                self.evict_native_sessions(session_id);
                result.retained_cache_tokens = self
                    .native_session
                    .as_ref()
                    .context("committed Native cache is absent")?
                    .current_len();
                Ok(result)
            }
            Err(error) => {
                if let Some(control) = control {
                    control.abort_commit();
                }
                match turn.abort(
                    self,
                    if error
                        .downcast_ref::<crate::pipeline::GenerationCancelled>()
                        .is_some()
                    {
                        crate::pipeline::TurnAbortReason::Cancellation
                    } else {
                        crate::pipeline::TurnAbortReason::ExecutionFailure
                    },
                ) {
                    Ok(_) => Err(error),
                    Err(rollback) => Err(error.context(format!(
                        "atomic native decoder turn failed and its baseline restoration also \
                     failed: {rollback:#}"
                    ))),
                }
            }
        };
        self.scheduler.complete(session_id);
        result.and_then(|result| {
            staged_output.flush(callback)?;
            Ok(result)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_zero_count_rewind_does_not_touch_materialized_state() {
        let mut tokens = (0..10).collect::<Vec<_>>();
        let mut physical_called = false;
        apply_native_rewind(
            |target| tokens.truncate(target),
            10,
            Some(8),
            |_| {
                physical_called = true;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(tokens.len(), 10);
        assert!(!physical_called);
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_logical_tail_can_shrink_without_rewinding_materialized_state() {
        let mut tokens = (0..10).collect::<Vec<_>>();
        let mut physical_called = false;
        apply_native_rewind(
            |target| tokens.truncate(target),
            9,
            Some(8),
            |_| {
                physical_called = true;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(tokens.len(), 9);
        assert!(!physical_called);
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_failed_physical_rewind_is_retryable_without_logical_drift() {
        let mut tokens = (0..10).collect::<Vec<_>>();
        let before = tokens.clone();
        let mut attempts = Vec::new();
        let error = apply_native_rewind(
            |target| tokens.truncate(target),
            7,
            Some(8),
            |target| {
                attempts.push(target);
                anyhow::bail!("synthetic physical refusal")
            },
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "synthetic physical refusal");
        assert_eq!(tokens, before);

        apply_native_rewind(
            |target| tokens.truncate(target),
            7,
            Some(8),
            |target| {
                attempts.push(target);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(attempts, [7, 7]);
        assert_eq!(tokens, (0..7).collect::<Vec<_>>());
    }

    #[cfg(feature = "native-backend")]
    use crate::ProcessorChain;
    use std::path::Path;
    #[cfg(feature = "native-backend")]
    use std::path::PathBuf;

    #[test]
    fn ort_and_native_generation_use_scheduler_admission() {
        assert!(generate_uses_scheduler(EngineDecodeBackend::Ort));
        assert!(generate_uses_scheduler(EngineDecodeBackend::Native));
        assert!(generate_uses_scheduler(EngineDecodeBackend::Auto));
    }

    fn assert_decoder_cancellation_preserves_session(
        make_engine: impl Fn() -> anyhow::Result<Engine>,
        cancel_before_commit: bool,
    ) -> anyhow::Result<()> {
        use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut engine = make_engine()?;
        let session = engine.create_session()?;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
        request.options.max_new_tokens = 1;
        request.options.temperature = 0.0;
        request.options.stop_on_eos = false;
        engine.generate_in_session(session, request.clone())?;
        let baseline = engine.session_token_count(session)?;
        #[cfg(feature = "native-backend")]
        let native_baseline = engine.native_sessions.get(&session).map(|state| {
            (
                state.tokens.clone(),
                state.last_access,
                engine.native_access_counter,
            )
        });
        request.options.max_new_tokens = 4;
        let forwards = Arc::new(AtomicUsize::new(0));
        let observed = forwards.clone();
        let authority = GenerationControl::new();
        let cancellation = authority.clone();
        let control = authority.with_checkpoint(move |boundary| {
            if boundary == GenerationBoundary::AfterDecoderForward {
                let count = observed.fetch_add(1, Ordering::SeqCst) + 1;
                if !cancel_before_commit && count == 2 {
                    assert!(cancellation.cancel());
                }
            }
            if cancel_before_commit && boundary == GenerationBoundary::BeforeSemanticCommit {
                assert!(cancellation.cancel());
            }
            Ok(())
        });
        let mut published = Vec::new();
        let error = engine
            .generate_in_session_with_control_callbacks(
                session,
                request.clone(),
                control,
                None,
                Some(&mut |token| {
                    published.push(token.token_id);
                    Ok(())
                }),
            )
            .expect_err("request cancellation must abort before semantic commit");
        let expected_boundary = if cancel_before_commit {
            GenerationBoundary::BeforeSemanticCommit
        } else {
            GenerationBoundary::AfterDecoderForward
        };
        assert_eq!(
            error
                .downcast_ref::<GenerationCancelled>()
                .map(|error| error.boundary),
            Some(expected_boundary),
            "{error:#}"
        );
        assert_eq!(
            forwards.load(Ordering::SeqCst),
            if cancel_before_commit { 4 } else { 2 }
        );
        assert!(
            published.is_empty(),
            "aborted tokens must never reach the transport"
        );
        assert_eq!(engine.session_token_count(session)?, baseline);
        #[cfg(feature = "native-backend")]
        assert_eq!(
            engine.native_sessions.get(&session).map(|state| (
                state.tokens.clone(),
                state.last_access,
                engine.native_access_counter
            )),
            native_baseline,
            "cancelled native turns must preserve both token history and LRU stamps"
        );
        assert_eq!(engine.scheduler.running_count(), 0);
        let actual = engine.generate_in_session(session, request.clone())?;
        let mut independent = make_engine()?;
        let expected_session = independent.create_session()?;
        let mut warm = request.clone();
        warm.options.max_new_tokens = 1;
        independent.generate_in_session(expected_session, warm)?;
        let expected = independent.generate_in_session(expected_session, request)?;
        assert_eq!(
            actual.token_ids, expected.token_ids,
            "retry must start from the committed baseline"
        );
        Ok(())
    }

    #[test]
    fn request_cancellation_stops_ort_decoder_and_restores_session() -> anyhow::Result<()> {
        for cancel_before_commit in [false, true] {
            assert_decoder_cancellation_preserves_session(
                || {
                    Engine::from_dir(
                        &Path::new(env!("CARGO_MANIFEST_DIR"))
                            .join("../../tests/fixtures/tiny-llm"),
                        crate::fixture_engine_config(),
                    )
                },
                cancel_before_commit,
            )?;
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn request_cancellation_stops_native_decoder_and_restores_session() -> anyhow::Result<()> {
        for cancel_before_commit in [false, true] {
            assert_decoder_cancellation_preserves_session(
                tiny_native_cold_engine,
                cancel_before_commit,
            )?;
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_fim_rejects_unknown_public_additional_stop_tokens() -> anyhow::Result<()> {
        let engine = tiny_native_cold_engine()?;
        let config = FimConfig {
            prefix_token: "hello".into(),
            middle_token: "world".into(),
            suffix_token: "the".into(),
            format: crate::InfillOrder::Psm,
            extra_context_template: None,
            additional_stop_tokens: vec!["missing-explicit-fim-terminator".into()],
        };
        let error = engine
            .fim_options(&config, GenerateOptions::default())
            .unwrap_err();
        let error = error.to_string();
        assert!(
            error.contains("FimConfig.additional_stop_tokens"),
            "{error}"
        );
        assert!(error.contains("missing-explicit-fim-terminator"), "{error}");
        let mut invalid_role = config;
        invalid_role.additional_stop_tokens.clear();
        invalid_role.prefix_token = "missing-explicit-fim-prefix".into();
        let error = engine
            .fim_options(&invalid_role, GenerateOptions::default())
            .unwrap_err()
            .to_string();
        assert!(error.contains("FimConfig.prefix_token"), "{error}");
        assert!(error.contains("missing-explicit-fim-prefix"), "{error}");
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    fn tiny_native_cold_engine() -> anyhow::Result<Engine> {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
        Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
        )
    }

    #[cfg(all(
        feature = "native-backend",
        any(target_os = "linux", target_os = "macos")
    ))]
    #[test]
    fn resident_named_turn_uses_commit_and_abort_boundary() -> anyhow::Result<()> {
        for growing in [false, true] {
            check_resident_named_turn(growing)
                .with_context(|| format!("resident named turn, growing={growing}"))?;
        }
        Ok(())
    }

    #[cfg(all(
        feature = "native-backend",
        any(target_os = "linux", target_os = "macos")
    ))]
    fn check_resident_named_turn(growing: bool) -> anyhow::Result<()> {
        let mut engine = tiny_native_cold_engine()?;
        let (_directory, decoder) =
            crate::native_decode::resident::fixture_decoder(engine.governor(), growing)?;
        engine.native_session = Some(decoder);
        exercise_resident_named_turn(&mut engine, growing)
    }

    #[cfg(all(
        feature = "native-backend",
        any(target_os = "linux", target_os = "macos")
    ))]
    #[test]
    #[ignore = "requires NVIDIA CUDA device 0 and a trusted CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
    fn resident_named_growing_governed_cuda_shared_image() -> anyhow::Result<()> {
        use onnx_runtime_session::{
            plugin_interop::PluginDeviceFactory, plugin_interop::PluginDeviceGeometry,
        };
        let path = std::env::var_os("NXRT_CUDA_PLUGIN_PATH").context(
            "set NXRT_CUDA_PLUGIN_PATH to the separately built CUDA-enabled plugin cdylib",
        )?;
        let library = std::path::PathBuf::from(path)
            .canonicalize()
            .context("resolve NXRT_CUDA_PLUGIN_PATH to an existing trusted CUDA plugin image")?;
        let authority =
            crate::DeviceMemoryAuthority::new(crate::DeviceCompatibilityDomain::Cuda(0), 64 << 20);
        let memory =
            onnx_runtime_ep_api::abi::GovernedDeviceMemory::new(0, Arc::new(authority.clone()))?;
        // SAFETY: the runner supplies the trusted CUDA plugin. Its Cast/Concat
        // path checks concrete output geometry and fences work before readback.
        let trusted = unsafe {
            crate::StrictDevicePluginSpec::new(
                library,
                None,
                "cuda_ep",
                onnx_runtime_ir::DeviceType::Cuda,
                Default::default(),
                PluginDeviceFactory::Governed(memory),
                PluginDeviceGeometry::Symbolic,
            )?
        };
        let directory = tempfile::tempdir()?;
        let mut engine = tiny_native_cold_engine()?;
        engine.native_session = Some(crate::native_decode::resident::load_resident_fixture(
            engine.governor(),
            directory.path(),
            true,
            trusted,
        )?);
        exercise_resident_named_turn(&mut engine, true)?;
        assert!(
            authority.used_bytes() >= 5 * size_of::<f32>() as u64,
            "the five-element committed CUDA owner must remain charged to the supplied Device authority"
        );
        drop(engine);
        // The CUDA release worker may retire allocations after the Engine drops.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let remaining = authority.used_bytes();
            if remaining == 0 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "{remaining} Device bytes remain funded after waiting for CUDA retirement"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        Ok(())
    }

    #[cfg(all(
        feature = "native-backend",
        any(target_os = "linux", target_os = "macos")
    ))]
    fn exercise_resident_named_turn(engine: &mut Engine, growing: bool) -> anyhow::Result<()> {
        use crate::pipeline::{GenerationBoundary, GenerationControl, StreamingGenerationControl};

        let owner = engine.create_session()?;
        let other = engine.create_session()?;
        let request = |token| {
            let mut request = GenerateRequest::new(vec![token]);
            request.options.max_new_tokens = 1;
            request.options.temperature = 0.0;
            request.options.stop_on_eos = false;
            request
        };
        let first = engine.generate_in_session(owner, request(7))?;
        assert_eq!(first.token_ids, [0]);
        assert_eq!(first.retained_cache_tokens, 1);
        for cold_start in [false, true] {
            let mut stateless = request(1);
            stateless.options.cold_start = cold_start;
            let error = engine.generate(stateless).unwrap_err();
            assert!(format!("{error:#}").contains("does not support stateless generation"));
            let error = engine
                .prefill(PrefillRequest {
                    prompt: vec![1].into(),
                    max_context: None,
                    cold_start,
                })
                .unwrap_err();
            assert!(format!("{error:#}").contains("does not support standalone prefill"));
        }
        let error = engine
            .generate_committed_stream_with_tool_policy_callbacks(
                Some(owner),
                request(1),
                ToolCallPolicy::Disabled,
                StreamingGenerationControl::new(),
                None,
                None,
            )
            .unwrap_err();
        assert!(format!("{error:#}").contains("does not support resumable streaming"));
        let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
        let chain = crate::ProcessorChain::new(crate::ProcessorAllocationScope::standalone(64));
        let error = engine
            .generate_native_from_token_ids(&[1], &request(1).options, &chain, &tokenizer)
            .unwrap_err();
        assert!(format!("{error:#}").contains("does not support teacher-forced generation"));
        let error = engine.external_kv_model_path().unwrap_err();
        assert!(format!("{error:#}").contains("does not support external KV"));
        let error = engine
            .generate_with_pipeline_request(crate::pipeline::PipelineGenerateRequest::new(request(
                1,
            )))
            .unwrap_err();
        assert!(format!("{error:#}").contains("does not support pipeline generation"));
        assert!(engine.native_decode_session_mut().is_none());
        assert!(engine.reset_session(owner).is_err());
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
        assert_eq!(engine.session_token_count(owner)?, 2);
        let error = engine.generate_in_session(other, request(1)).unwrap_err();
        assert!(format!("{error:#}").contains("one named, append-only conversation"));
        let error = engine
            .rewind_session_to(owner, SessionPosition::new(0))
            .unwrap_err();
        assert!(format!("{error:#}").contains("cannot rewind resident state"));
        let authority = GenerationControl::new();
        let cancellation = authority.clone();
        let control = authority.with_checkpoint(move |boundary| {
            if boundary == GenerationBoundary::BeforeSemanticCommit {
                assert!(cancellation.cancel());
            }
            Ok(())
        });
        let error = engine
            .generate_in_session_with_control_callbacks(owner, request(9), control, None, None)
            .unwrap_err();
        assert!(
            error
                .downcast_ref::<crate::pipeline::GenerationCancelled>()
                .is_some(),
            "{error:#}"
        );
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
        assert_eq!(engine.session_token_count(owner)?, 2);
        let retry = engine.generate_in_session(owner, request(9))?;
        assert_eq!(retry.token_ids, [0]);
        assert_eq!(retry.retained_cache_tokens, 3);
        if growing {
            let mut over_limit = request(12);
            over_limit.prompt = vec![12, 13].into();
            let error = engine.generate_in_session(owner, over_limit).unwrap_err();
            assert!(
                format!("{error:#}").contains("above its authored maximum"),
                "{error:#}"
            );
            assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 3);
            assert_eq!(engine.session_token_count(owner)?, 4);
            let continued = engine.generate_in_session(owner, request(12))?;
            assert_eq!(continued.retained_cache_tokens, 5);
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn cpu_hybrid_exact_checkpoint_restores_aborted_admitted_turn() -> anyhow::Result<()> {
        use crate::native_decode::{NativeDecodeSession, state_coupled_hybrid_decoder};

        let mut engine = tiny_native_cold_engine()?;
        let id = engine.create_session()?;
        let mut decoder = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())?;
        decoder.decode(&[1, 2], 0)?;
        engine.native_session = Some(decoder);
        engine.native_active_session = Some(id);
        engine
            .native_sessions
            .get_mut(&id)
            .context("new session missing")?
            .tokens = crate::TokenIds::copy_from(
            crate::ProcessorAllocationScope::standalone(64),
            &[1, 2, 4],
            crate::ProcessorAllocationRole::History,
        )?;
        let baseline = engine
            .native_session
            .as_ref()
            .unwrap()
            .host_present_kv("past_key_values.1.key")
            .context("initial append state missing")?;

        let prompt = [1, 2, 4, 5];
        let mut turn = NativeDecoderTurnParticipant::admit(
            &mut engine,
            NativeSessionTarget::Conversation(id),
            &prompt,
        )?;
        let mut prepared = crate::decode_loop::PreparedPrompt::Reused { tokens: 2 };
        turn.retain_exact_cpu_baseline(&mut engine, &prompt, &mut prepared)?;
        assert!(matches!(
            prepared,
            crate::decode_loop::PreparedPrompt::Exact { tokens: 2 }
        ));
        assert!(matches!(turn.baseline, NativeTurnBaseline::ExactCpu(_)));
        engine.native_session.as_mut().unwrap().decode(&[9], 2)?;
        turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
        let decoder = engine.native_session.as_mut().unwrap();
        assert_eq!(decoder.current_len(), 2);
        assert_eq!(
            decoder.host_present_kv("past_key_values.1.key"),
            Some(baseline)
        );
        assert_eq!(engine.native_sessions[&id].tokens.as_slice(), &[1, 2, 4]);
        let mut serial = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())?;
        serial.decode(&[1, 2], 0)?;
        assert_eq!(decoder.decode(&[4], 2)?[0], serial.decode(&[4], 2)?[0]);
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn indentation_stops_commit_real_native_and_reference_decoder_prefixes() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        drop(native_speculative_per_position_fixture(directory.path())?);
        let path = directory.path().join("tokenizer.json");
        let mut tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let vocabulary = tokenizer["model"]["vocab"]
            .as_object_mut()
            .context("fixture vocabulary")?;
        let original = vocabulary
            .iter()
            .find(|(_, id)| **id == serde_json::json!(1))
            .map(|(word, _)| word.clone())
            .context("fixture token 1")?;
        vocabulary.remove(&original);
        vocabulary.insert("head\n bad".into(), serde_json::json!(1));
        if tokenizer["model"]["unk_token"] == original {
            tokenizer["model"]["unk_token"] = serde_json::json!("head\n bad");
        }
        if let Some(tokens) = tokenizer["added_tokens"].as_array_mut() {
            tokens.retain(|token| token["id"] != 1);
        }
        std::fs::write(path, serde_json::to_vec(&tokenizer)?)?;
        for (backend, speculative) in [
            (EngineDecodeBackend::Native, false),
            (EngineDecodeBackend::Native, true),
            (EngineDecodeBackend::Ort, false),
        ] {
            for streaming in [false, true] {
                let mut engine = Engine::from_dir(
                    directory.path(),
                    EngineConfig {
                        decode_backend: backend,
                        native_device: Some(crate::NativeDecodeDevice::Cpu),
                        ..Default::default()
                    },
                )?;
                let mut request = tiny_native_cold_request(speculative);
                request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
                request.options.max_new_tokens = 8;
                request.options.minimum_indent = 2;
                request.options.cold_start = true;
                request.options.num_speculative_tokens = speculative.then_some(4);
                let mut reference = Engine::from_dir(
                    directory.path(),
                    EngineConfig {
                        decode_backend: backend,
                        native_device: Some(crate::NativeDecodeDevice::Cpu),
                        ..Default::default()
                    },
                )?;
                let mut reference_request = request.clone();
                reference_request.options.minimum_indent = 0;
                reference_request.options.max_new_tokens = 3;
                let reference_result = reference.generate(reference_request)?;
                assert_eq!(reference_result.token_ids, [1, 1, 1]);
                let mut delivered = Vec::new();
                let mut callback = |token| {
                    delivered.push(token);
                    Ok(())
                };
                let result = engine.generate_with_callbacks(
                    request.clone(),
                    None,
                    if streaming { Some(&mut callback) } else { None },
                )?;
                assert_eq!(
                    result.token_ids,
                    [1, 1, 1],
                    "{backend:?} speculative={speculative}"
                );
                assert_eq!(result.text, "head\n ");
                assert_eq!(result.finish_reason, FinishReason::IndentationLimit);
                if backend == EngineDecodeBackend::Native {
                    assert_eq!(
                        result.retained_cache_tokens,
                        reference_result.retained_cache_tokens
                    );
                    assert_eq!(
                        engine
                            .native_slot_state()
                            .context("Native indentation prefix")?
                            .materialized_tokens,
                        reference_result.retained_cache_tokens
                    );
                }
                if streaming {
                    assert_eq!(delivered.len(), 3);
                    assert_eq!(
                        delivered.last().unwrap().finish_reason,
                        Some(FinishReason::IndentationLimit)
                    );
                }
                request.options.minimum_indent = 0;
                request.options.max_new_tokens = 2;
                request.options.speculative_mode = None;
                request.options.num_speculative_tokens = None;
                assert_eq!(engine.generate(request)?.token_ids, [1, 1]);
            }
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn prediction_time_limit_commits_real_decoder_output_and_preserves_retry_state()
    -> anyhow::Result<()> {
        use std::time::Duration;
        let directory = tempfile::tempdir()?;
        drop(native_speculative_per_position_fixture(directory.path())?);
        let tokenizer_path = directory.path().join("tokenizer.json");
        let mut tokenizer: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&tokenizer_path)?)?;
        let vocabulary = tokenizer["model"]["vocab"]
            .as_object_mut()
            .context("test WordLevel vocabulary")?;
        let original = vocabulary
            .iter()
            .find(|(_, id)| **id == serde_json::json!(1))
            .map(|(token, _)| token.clone())
            .context("fixture target token 1")?;
        vocabulary.remove(&original);
        vocabulary.insert("\n".into(), serde_json::json!(1));
        if tokenizer["model"]["unk_token"] == original {
            tokenizer["model"]["unk_token"] = serde_json::json!("\n");
        }
        if let Some(tokens) = tokenizer["added_tokens"].as_array_mut() {
            tokens.retain(|token| token["id"] != 1);
        }
        std::fs::write(&tokenizer_path, serde_json::to_vec(&tokenizer)?)?;
        for (backend, speculative) in [
            (EngineDecodeBackend::Native, false),
            (EngineDecodeBackend::Native, true),
            (EngineDecodeBackend::Ort, false),
        ] {
            for streaming in [false, true] {
                let mut engine = Engine::from_dir(
                    directory.path(),
                    EngineConfig {
                        decode_backend: backend,
                        native_device: Some(crate::NativeDecodeDevice::Cpu),
                        ..Default::default()
                    },
                )?;
                let mut request = tiny_native_cold_request(speculative);
                request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
                request.options.max_new_tokens = 8;
                request.options.cold_start = true;
                request.options.num_speculative_tokens = speculative.then_some(2);
                request.options.max_prediction_time =
                    Some(Duration::from_millis(if speculative { 50 } else { 1 }));
                let delay = Duration::from_millis(if speculative { 60 } else { 10 });
                let control = crate::GenerationControl::new().with_checkpoint(move |boundary| {
                    if matches!(
                        boundary,
                        crate::GenerationBoundary::AfterDecoderForward
                            | crate::GenerationBoundary::BeforeProposer
                    ) {
                        std::thread::sleep(delay);
                    }
                    Ok(())
                });
                let mut events = Vec::new();
                let mut callback = |token| {
                    events.push(token);
                    Ok(())
                };
                let result = engine.generate_with_control_callbacks(
                    request.clone(),
                    control,
                    None,
                    if streaming { Some(&mut callback) } else { None },
                )?;
                assert_eq!(
                    result.finish_reason,
                    FinishReason::PredictionTimeLimit,
                    "{backend:?}, speculative={speculative}"
                );
                assert!(
                    result.token_ids.len() >= 2 && result.token_ids.len() < 8,
                    "{result:?}"
                );
                assert!(result.text.contains('\n'));
                assert!(result.token_ids.iter().all(|id| *id == 1));
                assert_eq!(engine.scheduler.running_count(), 0);
                if speculative {
                    assert!(
                        engine.last_speculative_stats().multi_token_accepts > 0,
                        "{:?}",
                        engine.last_speculative_stats()
                    );
                }

                if backend == EngineDecodeBackend::Native {
                    assert_eq!(
                        result.retained_cache_tokens,
                        engine
                            .native_slot_state()
                            .context("Native slot after timed commit")?
                            .materialized_tokens
                    );
                }
                if streaming {
                    assert_eq!(
                        events
                            .iter()
                            .map(|token: &crate::GenerateToken| token.token_id)
                            .collect::<Vec<_>>(),
                        result.token_ids
                    );
                    assert_eq!(
                        events.last().unwrap().finish_reason,
                        Some(FinishReason::PredictionTimeLimit)
                    );
                }
                request.options.max_prediction_time = None;
                request.options.max_new_tokens = 2;
                request.options.speculative_mode = None;
                request.options.num_speculative_tokens = None;
                assert_eq!(engine.generate(request)?.token_ids, vec![1, 1]);
            }
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn prediction_time_limit_stop_observers_trim_unpublished_speculative_kv_before_commit()
    -> anyhow::Result<()> {
        use crate::logits::StopSequence;
        for (stop, fail_repair) in [
            (StopSequence::Tokens(vec![1]), false),
            (StopSequence::Tokens(vec![1]), true),
            (StopSequence::Text("unk".into()), false),
            (StopSequence::Text("unk".into()), true),
        ] {
            let directory = tempfile::tempdir()?;
            let mut engine = native_speculative_per_position_fixture(directory.path())?;
            let mut request = tiny_native_cold_request(true);
            request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
            request.options.max_new_tokens = 8;
            request.options.num_speculative_tokens = Some(2);
            request.options.stop_sequences = vec![stop];
            if fail_repair {
                engine
                    .native_session
                    .as_mut()
                    .context("Native decoder")?
                    .fail_rewind_after_for_test(2);
            }
            let mut events = Vec::new();
            let result = engine.generate_with_callbacks(
                request.clone(),
                None,
                Some(&mut |token| {
                    events.push(token);
                    Ok(())
                }),
            );
            if fail_repair {
                let error =
                    result.expect_err("the stop-prefix rewind must encounter the injected failure");
                assert!(
                    format!("{error:#}").contains("injected native decoder rewind failure"),
                    "{error:#}"
                );
                assert!(events.is_empty());
                assert_eq!(engine.scheduler.running_count(), 0);
                let retry = engine.generate(request)?;
                assert_eq!(retry.token_ids, vec![1]);
                assert_eq!(retry.retained_cache_tokens, 5);
            } else {
                let result = result?;
                assert_eq!(result.token_ids, vec![1]);
                assert_eq!(
                    result.finish_reason,
                    FinishReason::StopSequence { index: 0 }
                );
                assert!(engine.last_speculative_stats().multi_token_accepts > 0);
                assert_eq!(
                    result.retained_cache_tokens, 5,
                    "five prompt tokens remain materialized while the selected stop token stays pending"
                );
                assert_eq!(engine.native_slot_state().unwrap().materialized_tokens, 5);
                assert_eq!(events.len(), 1);
                assert_eq!(events[0].timings, result.timings);
            }
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    fn content_dependent_kv_fixture(source: &str) -> anyhow::Result<String> {
        use onnx_runtime_loader::proto::onnx::{AttributeProto, attribute_proto::AttributeType};
        let mut model = onnx_std::textproto::from_textproto(source)?.to_proto()?;
        let graph = model
            .graph
            .as_mut()
            .context("native cancellation fixture needs a graph")?;
        let cast = graph
            .node
            .iter_mut()
            .find(|node| node.output == ["cast_input_ids"])
            .context("native cancellation fixture needs the input Cast")?;
        anyhow::ensure!(
            cast.op_type == "Cast" && cast.input == ["attention_mask"],
            "native cancellation fixture's Cast no longer consumes attention_mask"
        );
        cast.input = vec!["input_ids".into()];
        for kind in ["key", "value"] {
            let output = format!("present.0.{kind}");
            let node = graph
                .node
                .iter_mut()
                .find(|node| node.output == [output.as_str()])
                .with_context(|| format!("native cancellation fixture needs {output}"))?;
            anyhow::ensure!(
                node.op_type == "Identity" && node.input == ["current_kv"],
                "native cancellation fixture's {output} is no longer the current_kv identity"
            );
            node.op_type = "Concat".into();
            node.input = vec![format!("past_key_values.0.{kind}"), "current_kv".into()];
            node.attribute = vec![AttributeProto {
                name: "axis".into(),
                i: 2,
                r#type: AttributeType::Int as i32,
                ..AttributeProto::default()
            }];
        }
        Ok(onnx_std::textproto::to_textproto(
            &onnx_std::Model::from_proto(model)?,
        )?)
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_content_dependent_kv_fixture_ignores_text_format_whitespace() -> anyhow::Result<()> {
        let source =
            include_str!("../../../../tests/fixtures/tiny-native-engine/model.onnx.textproto");
        let expected = content_dependent_kv_fixture(source)?;
        let lf = source.lines().collect::<Vec<_>>().join("\n");
        for spelling in [
            lf.replace('\n', "\r\n"),
            lf.lines().map(str::trim).collect::<Vec<_>>().join(" "),
        ] {
            assert_eq!(content_dependent_kv_fixture(&spelling)?, expected);
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_cancelled_prompt_replacement_restores_exact_kv_contents() -> anyhow::Result<()> {
        use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
        let directory = tempfile::tempdir()?;
        for name in ["inference_metadata.yaml", "tokenizer.json"] {
            std::fs::copy(source.join(name), directory.path().join(name))?;
        }
        // This fixture's KV must depend on token content; its constant logits
        // alone cannot distinguish an overwritten prefix from the old state.
        let graph = content_dependent_kv_fixture(&std::fs::read_to_string(
            source.join("model.onnx.textproto"),
        )?)?;
        std::fs::write(directory.path().join("model.onnx.textproto"), graph)?;
        let mut engine = Engine::from_dir(
            directory.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
        )?;
        let session = engine.create_session()?;
        let mut request = tiny_native_cold_request(false);
        request.options.max_new_tokens = 1;
        engine.generate_in_session(session, request.clone())?;
        let cache = || "past_key_values.0.key";
        let baseline = engine
            .native_session
            .as_ref()
            .unwrap()
            .host_present_kv(cache())
            .context("warm KV")?;
        assert_eq!(baseline.0, [0.0]);
        let memory = engine.governor.memory().clone();
        let used = || {
            onnx_runtime_memory_governor::MemoryGovernor::used(
                &memory,
                onnx_runtime_memory_api::Tier::Host,
            )
        };
        let before = used();
        let mut append = engine.native_sessions[&session].tokens.to_vec();
        append.push(0);
        let append_turn = NativeDecoderTurnParticipant::admit(
            &mut engine,
            NativeSessionTarget::Conversation(session),
            &append,
        )?;
        assert!(matches!(
            &append_turn.baseline,
            NativeTurnBaseline::PreservedPrefix { .. }
        ));
        assert_eq!(used(), before, "an append must not copy the full KV cache");
        append_turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
        let snapshot_bytes = engine
            .native_session
            .as_mut()
            .unwrap()
            .past_snapshot_bytes()?;
        let replacement_turn = NativeDecoderTurnParticipant::admit(
            &mut engine,
            NativeSessionTarget::Conversation(session),
            &[1],
        )?;
        assert!(matches!(
            &replacement_turn.baseline,
            NativeTurnBaseline::Complete { .. }
        ));
        anyhow::ensure!(
            engine
                .native_session
                .as_ref()
                .unwrap()
                .inference_session()
                .host_tensor_allocator()?
                .host_payload_funding()
                .is_none(),
            "this legacy snapshot-quota fixture requires the ordinary Native target payload profile; add managed-payload charges explicitly when changing its resource profile"
        );
        let complete_charge = match &replacement_turn.baseline {
            NativeTurnBaseline::Complete { snapshot, _lease } => {
                assert_eq!(
                    snapshot.bytes(),
                    snapshot_bytes,
                    "payload inventory semantics remain unchanged"
                );
                snapshot
                    .retained_bytes()?
                    .checked_sub(snapshot.bytes())
                    .and_then(|descriptors| descriptors.checked_add(_lease.bytes()))
                    .context("test complete snapshot charge overflow")?
            }
            _ => anyhow::bail!("replacement fixture requires a complete rollback boundary"),
        };
        assert_eq!(
            used(),
            before + complete_charge,
            "copied descriptors and the explicit legacy payload quota must exactly match actual Host charges before mutation"
        );

        replacement_turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
        assert_eq!(
            used(),
            before,
            "resolved turn must release its snapshot reservation"
        );
        let authority = GenerationControl::new();
        let cancellation = authority.clone();
        let control = authority.with_checkpoint(move |boundary| {
            if boundary == GenerationBoundary::BeforeSemanticCommit {
                assert!(cancellation.cancel());
            }
            Ok(())
        });
        request.prompt = GeneratePrompt::TokenIds(vec![1]);
        request.options.max_new_tokens = 4;
        let error = engine
            .generate_in_session_with_control_callbacks(session, request, control, None, None)
            .expect_err("replacement must cancel before commit");
        assert!(
            error.downcast_ref::<GenerationCancelled>().is_some(),
            "{error:#}"
        );
        assert_eq!(
            engine
                .native_session
                .as_ref()
                .unwrap()
                .host_present_kv(cache())
                .context("restored KV")?,
            baseline,
            "rewinding length alone cannot restore bytes overwritten by prompt replacement"
        );
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    fn compressed_native_engine(directory: &Path, prefix_reusable: bool) -> anyhow::Result<Engine> {
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-deepseek-v4-csa");
        for name in ["inference_metadata.yaml", "model.onnx.textproto"] {
            std::fs::copy(source.join(name), directory.join(name))?;
        }
        let metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(
            source.join("inference_metadata.yaml"),
        )?)?;
        let vocab_size = metadata["package"]["tokenizer"]["vocab_size"]
            .as_u64()
            .context("fixture vocabulary size")?;
        let vocab: serde_json::Map<String, serde_json::Value> = (0..vocab_size)
            .map(|token| (format!("t{token}"), serde_json::json!(token)))
            .collect();
        std::fs::write(
            directory.join("tokenizer.json"),
            serde_json::to_vec(&serde_json::json!({
                "version":"1.0", "truncation":null, "padding":null, "added_tokens":[], "normalizer":null,
                "pre_tokenizer":{"type":"Whitespace"}, "post_processor":null, "decoder":null,
                "model":{"type":"WordLevel", "vocab":vocab, "unk_token":"t0"}
            }))?,
        )?;
        if prefix_reusable {
            let path = directory.join("inference_metadata.yaml");
            let metadata = std::fs::read_to_string(&path)?;
            anyhow::ensure!(
                metadata.contains("prefix_reusable: false"),
                "compressed fixture must declare prefix-reuse authority"
            );
            std::fs::write(
                path,
                metadata.replace("prefix_reusable: false", "prefix_reusable: true"),
            )?;
        }
        Engine::from_dir(
            directory,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
        )
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_compressed_prompt_replacement_cancellation_restores_complete_state()
    -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let mut engine = compressed_native_engine(directory.path(), false)?;
        let session = engine.create_session()?;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 3, 4, 5, 6, 7]));
        request.options.max_new_tokens = 1;
        request.options.temperature = 0.0;
        request.options.stop_on_eos = false;
        request.options.semantic_prefix_len = Some(4);
        engine.generate_in_session(session, request.clone())?;
        assert_eq!(
            engine.native_recurrent_prefix_stats.stores, 0,
            "complete rollback checkpoints must not override a package's prefix_reusable=false contract"
        );
        let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let tokens = engine.native_sessions[&session].tokens.clone();
        let authority = crate::GenerationControl::new();
        let cancel = authority.clone();
        let control = authority.with_checkpoint(move |boundary| {
            if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
                assert!(cancel.cancel());
            }
            Ok(())
        });
        request.prompt = GeneratePrompt::TokenIds(vec![1, 2, 3, 21, 22]);
        request.options.max_new_tokens = 2;
        let mut published = Vec::new();
        let error = engine
            .generate_in_session_with_control_callbacks(
                session,
                request.clone(),
                control,
                None,
                Some(&mut |token| {
                    published.push(token.token_id);
                    Ok(())
                }),
            )
            .expect_err("compressed replacement must cancel at the semantic commit boundary");
        assert!(
            error.downcast_ref::<crate::GenerationCancelled>().is_some(),
            "{error:#}"
        );
        assert!(published.is_empty());
        assert_eq!(
            &(engine.native_sessions[&session].tokens)[..],
            &(tokens)[..]
        );
        let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(restored.len(), baseline.len());
        assert_eq!(
            restored.host_contents(),
            baseline.host_contents(),
            "all compressed records, cursors and partial carries must survive cancellation"
        );
        assert_eq!(engine.scheduler.running_count(), 0);
        assert_eq!(
            engine
                .generate_in_session(session, request.clone())?
                .token_ids
                .len(),
            2
        );
        assert_eq!(engine.generate(request.clone())?.token_ids.len(), 2);
        request.prompt = GeneratePrompt::TokenIds(vec![1, 2, 3, 31, 32]);
        assert_eq!(
            engine.generate(request)?.token_ids.len(),
            2,
            "stateless replacement must reset a non-reusable partial prefix, not attempt an invalid record rewind"
        );
        assert_eq!(engine.native_recurrent_prefix_stats.stores, 0);
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_inplace_prompt_replacement_restores_complete_snapshot() -> anyhow::Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-scalar-gqa");
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
        )?;
        let session = engine.create_session()?;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
        request.options.max_new_tokens = 1;
        request.options.temperature = 0.0;
        request.options.stop_on_eos = false;
        engine.generate_in_session(session, request.clone())?;
        let native = engine.native_session.as_mut().unwrap();
        let baseline = native.snapshot_past()?;
        assert!(
            baseline.cpu_kv_snapshot().is_some(),
            "fixture must exercise an in-place backend"
        );
        let materialized = native.current_len();
        assert!(materialized > 0);
        let tokens = engine.native_sessions[&session].tokens.clone();
        let stamp = engine.native_sessions[&session].last_access;
        let authority = crate::GenerationControl::new();
        let cancel = authority.clone();
        let control = authority.with_checkpoint(move |boundary| {
            if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
                assert!(cancel.cancel());
            }
            Ok(())
        });
        let mut replacement = request.clone();
        replacement.prompt = GeneratePrompt::TokenIds(vec![1]);
        replacement.options.max_new_tokens = 4;
        let error = engine
            .generate_in_session_with_control_callbacks(
                session,
                replacement.clone(),
                control,
                None,
                None,
            )
            .expect_err("cancelled replacement must abort");
        assert!(
            error.downcast_ref::<crate::GenerationCancelled>().is_some(),
            "{error:#}"
        );
        let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(
            restored.cpu_kv_snapshot(),
            baseline.cpu_kv_snapshot(),
            "cancelled replacement must restore every live in-place KV row"
        );
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            materialized
        );
        assert_eq!(
            &(engine.native_sessions[&session].tokens)[..],
            &(tokens)[..]
        );
        assert_eq!(engine.native_sessions[&session].last_access, stamp);
        assert_eq!(engine.scheduler.running_count(), 0);
        replacement.options.max_new_tokens = 1;
        assert_eq!(
            engine
                .generate_in_session(session, replacement)?
                .token_ids
                .len(),
            1
        );
        // Stateless requests own only a discardable implementation cache, so
        // replacing it must keep working even without conversation snapshots.
        assert_eq!(engine.generate(request.clone())?.token_ids.len(), 1);
        request.prompt = GeneratePrompt::TokenIds(vec![1]);
        assert_eq!(engine.generate(request)?.token_ids.len(), 1);
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    fn tiny_native_cold_request(speculative: bool) -> GenerateRequest {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
        request.options.max_new_tokens = 3;
        request.options.temperature = 0.0;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        if speculative {
            request.options.speculative_mode = Some(crate::SpeculativeMode::PromptLookup {
                ngram: 1,
                max_tokens: 2,
            });
        }
        request
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn prompt_progress_failure_does_not_publish_a_provisional_semantic_snapshot()
    -> anyhow::Result<()> {
        use crate::pipeline::GenerationControl;
        let prompt = vec![1, 2, 3, 4, 5, 6, 7];
        for failure_at in [0, 3, prompt.len()] {
            let directory = tempfile::tempdir()?;
            let mut engine = compressed_native_engine(directory.path(), true)?;
            let session = engine.create_session()?;
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.clone()));
            request.options.max_new_tokens = 1;
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            request.options.semantic_prefix_len = Some(3);
            let control = GenerationControl::new().with_prompt_progress(move |progress| {
                if progress.processed == failure_at {
                    anyhow::bail!("injected semantic-prefix progress failure");
                }
                Ok(())
            });
            let error = engine
                .generate_in_session_with_tool_policy_callbacks(
                    session,
                    request.clone(),
                    ToolCallPolicy::Disabled,
                    Some(control),
                    None,
                    None,
                )
                .unwrap_err();
            assert!(
                format!("{error:#}").contains("injected semantic-prefix progress failure"),
                "{error:#}"
            );
            assert_eq!(engine.session_token_count(session)?, 0);
            assert_eq!(engine.scheduler.running_count(), 0);
            assert_eq!(engine.native_recurrent_prefix_stats.stores, 0);
            let key =
                native_semantic_prefix_key(engine.native_session.as_ref().unwrap(), &prompt[..3]);
            assert!(
                engine
                    .prefix_cache
                    .lookup_snapshot::<NativePrefixSnapshot>(&key)
                    .is_none(),
                "an aborted turn must not publish its provisional semantic prefix"
            );
            let retry = engine.generate_in_session(session, request)?;
            assert_eq!(retry.token_ids.len(), 1);
            assert_eq!(retry.prefix_cache_hit_len, 0);
            assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
            assert!(
                engine
                    .prefix_cache
                    .lookup_snapshot::<NativePrefixSnapshot>(&key)
                    .is_some()
            );
            engine.close_session(session)?;
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn prompt_progress_distinguishes_new_semantic_prefill_from_reused_snapshot()
    -> anyhow::Result<()> {
        use crate::pipeline::GenerationControl;
        use std::sync::{Arc, Mutex};
        let directory = tempfile::tempdir()?;
        let mut engine = compressed_native_engine(directory.path(), true)?;
        assert!(engine.prefix_reuse_permitted());
        assert!(
            engine
                .native_session
                .as_ref()
                .unwrap()
                .has_recurrent_state()
        );
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 3, 4, 5, 6, 7]));
        request.options.max_new_tokens = 1;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        request.options.semantic_prefix_len = Some(3);
        let mut results = Vec::new();
        for reused in [false, true] {
            let session = engine.create_session()?;
            let updates = Arc::new(Mutex::new(Vec::new()));
            let sink = updates.clone();
            let control = GenerationControl::new().with_prompt_progress(move |progress| {
                sink.lock().unwrap().push(progress);
                Ok(())
            });
            let result = engine.generate_in_session_with_tool_policy_callbacks(
                session,
                request.clone(),
                ToolCallPolicy::Disabled,
                Some(control),
                None,
                None,
            )?;
            let updates = updates.lock().unwrap();
            assert_eq!(updates.len(), if reused { 2 } else { 3 });
            assert_eq!(updates[0].processed, if reused { 3 } else { 0 });
            for update in updates.iter() {
                assert_eq!(update.total, 7);
                assert_eq!(update.cache, if reused { 3 } else { 0 });
            }
            assert_eq!(updates.last().unwrap().processed, 7);
            if !reused {
                assert_eq!(updates[1].processed, 3);
                assert!(updates[1].elapsed > std::time::Duration::ZERO);
            }
            assert_eq!(result.prefix_cache_hit_len, if reused { 3 } else { 0 });
            let timing = result.timings.unwrap();
            assert_eq!(timing.cached_prompt_tokens, result.prefix_cache_hit_len);
            assert_eq!(timing.prompt_tokens, if reused { 4 } else { 7 });
            assert_eq!(timing.prompt_elapsed, updates.last().unwrap().elapsed);
            results.push(result.token_ids);
        }
        assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
        assert_eq!(engine.native_recurrent_prefix_stats.hits, 1);
        assert_eq!(
            results[0], results[1],
            "restored record partial-carry state must match its freshly evaluated prefix"
        );
        let mut oracle = compressed_native_engine(directory.path(), true)?;
        request.options.semantic_prefix_len = None;
        assert_eq!(oracle.generate(request)?.token_ids, results[0]);
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_semantic_prefix_rejects_foreign_state_and_requires_exact_boundary()
    -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let mut source = compressed_native_engine(directory.path(), true)?;
        let mut destination = compressed_native_engine(directory.path(), true)?;
        let prompt = vec![1, 2, 3, 4, 5, 6, 7];
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.clone()));
        request.options.max_new_tokens = 1;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        request.options.semantic_prefix_len = Some(3);
        let source_owner = source.create_session()?;
        let expected = source
            .generate_in_session(source_owner, request.clone())?
            .token_ids;
        let key = native_semantic_prefix_key(source.native_session.as_ref().unwrap(), &prompt[..3]);
        let (_, foreign) = source
            .prefix_cache
            .lookup_snapshot::<NativePrefixSnapshot>(&key)
            .unwrap();
        destination.prefix_cache.insert_snapshot(&key, foreign);
        let target = destination.create_session()?;
        let error = destination
            .generate_in_session(target, request.clone())
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("original physical owner"),
            "{error:#}"
        );
        assert_eq!(destination.session_token_count(target)?, 0);
        assert_eq!(destination.native_recurrent_prefix_stats.hits, 0);

        request.options.semantic_prefix_len = Some(4);
        let result = destination.generate_in_session(target, request.clone())?;
        assert_eq!(
            result.prefix_cache_hit_len, 0,
            "three tokens cannot supply a four-token boundary"
        );
        assert_eq!(result.token_ids, expected);
        let peer = destination.create_session()?;
        let result = destination.generate_in_session(peer, request)?;
        assert_eq!(result.prefix_cache_hit_len, 4);
        assert_eq!(result.token_ids, expected);
        let mut different =
            GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 0, 4, 5, 6, 7]));
        different.options.max_new_tokens = 1;
        different.options.greedy = true;
        different.options.stop_on_eos = false;
        different.options.semantic_prefix_len = Some(4);
        let peer = destination.create_session()?;
        assert_eq!(
            destination
                .generate_in_session(peer, different)?
                .prefix_cache_hit_len,
            0
        );
        assert_eq!(source.session_token_count(source_owner)?, prompt.len() + 1);
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn prompt_progress_observes_real_forwards_and_precedes_committed_output() -> anyhow::Result<()>
    {
        use crate::pipeline::{GenerationBoundary, GenerationControl};
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicBool, Ordering},
        };
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
            let mut engine = Engine::from_dir(
                &fixture,
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            for cold in [true, false] {
                let updates = Arc::new(Mutex::new(Vec::new()));
                let forward_seen = Arc::new(AtomicBool::new(false));
                let output_seen = Arc::new(AtomicBool::new(false));
                let seen = forward_seen.clone();
                let observed = updates.clone();
                let forwarded = forward_seen.clone();
                let published = output_seen.clone();
                let control = GenerationControl::new()
                    .with_checkpoint(move |boundary| {
                        if boundary == GenerationBoundary::AfterDecoderForward {
                            seen.store(true, Ordering::SeqCst);
                        }
                        Ok(())
                    })
                    .with_prompt_progress(move |progress| {
                        assert!(!published.load(Ordering::SeqCst));
                        assert_eq!(
                            forwarded.load(Ordering::SeqCst),
                            progress.processed == progress.total
                        );
                        observed.lock().unwrap().push(progress);
                        Ok(())
                    });
                let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
                request.options.max_new_tokens = 2;
                request.options.greedy = true;
                request.options.stop_on_eos = false;
                request.options.cold_start = cold;
                let mut callback = |_: crate::config::GenerateToken| {
                    output_seen.store(true, Ordering::SeqCst);
                    Ok(())
                };
                let result = engine.generate_with_tool_policy_callbacks(
                    request,
                    ToolCallPolicy::Disabled,
                    Some(control),
                    None,
                    Some(&mut callback),
                )?;
                let updates = updates.lock().unwrap();
                assert_eq!(updates.len(), 2);
                assert_eq!(updates[0].total, 3);
                assert_eq!(updates[0].cache, result.prefix_cache_hit_len);
                assert_eq!(updates[0].processed, updates[0].cache);
                assert_eq!(updates[0].elapsed, std::time::Duration::ZERO);
                assert_eq!(updates[1].total, 3);
                assert_eq!(updates[1].cache, updates[0].cache);
                assert_eq!(updates[1].processed, 3);
                assert_eq!(updates[1].elapsed, result.timings.unwrap().prompt_elapsed);
                assert!(output_seen.load(Ordering::SeqCst));
            }
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn prompt_progress_observer_failures_abort_without_publishing_tokens_or_history()
    -> anyhow::Result<()> {
        use crate::pipeline::GenerationControl;
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
            for fail_after_forward in [false, true] {
                let mut engine = Engine::from_dir(
                    &fixture,
                    EngineConfig {
                        decode_backend: backend,
                        native_device: Some(crate::NativeDecodeDevice::Cpu),
                        ..Default::default()
                    },
                )?;
                let session = engine.create_session()?;
                let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
                request.options.max_new_tokens = 2;
                request.options.greedy = true;
                request.options.stop_on_eos = false;
                let control = GenerationControl::new().with_prompt_progress(move |progress| {
                    if (progress.processed == progress.total) == fail_after_forward {
                        anyhow::bail!("injected prompt progress receiver failure");
                    }
                    Ok(())
                });
                let mut published = Vec::new();
                let mut callback = |token: crate::config::GenerateToken| {
                    published.push(token.token_id);
                    Ok(())
                };
                let error = engine
                    .generate_in_session_with_tool_policy_callbacks(
                        session,
                        request.clone(),
                        ToolCallPolicy::Disabled,
                        Some(control),
                        None,
                        Some(&mut callback),
                    )
                    .unwrap_err();
                assert!(
                    format!("{error:#}").contains("injected prompt progress receiver failure"),
                    "{error:#}"
                );
                assert!(published.is_empty());
                assert_eq!(engine.session_token_count(session)?, 0);
                assert_eq!(engine.scheduler.running_count(), 0);
                assert_eq!(
                    engine
                        .generate_in_session(session, request)?
                        .token_ids
                        .len(),
                    2
                );
                engine.close_session(session)?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn generation_timings_survive_commit_only_native_and_ort_publication() -> anyhow::Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
            let mut engine = Engine::from_dir(
                &fixture,
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            for cold in [true, false] {
                let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
                request.options.max_new_tokens = 3;
                request.options.greedy = true;
                request.options.stop_on_eos = false;
                request.options.cold_start = cold;
                let mut snapshots = Vec::new();
                let mut callback = |token: crate::config::GenerateToken| {
                    snapshots.push(token.timings);
                    Ok(())
                };
                let result = engine.generate_with_callback(request, Some(&mut callback))?;
                assert_eq!(snapshots.len(), 3);
                assert_eq!(snapshots.last().copied().flatten(), result.timings);
                for (index, sample) in snapshots.into_iter().enumerate() {
                    let sample =
                        sample.context("ordinary decoder must preserve measured token timing")?;
                    assert_eq!(sample.generated_tokens, index + 1);
                    assert_eq!(sample.prompt_tokens + sample.cached_prompt_tokens, 3);
                    assert!(!sample.prompt_elapsed.is_zero());
                    assert!(!sample.generation_elapsed.is_zero());
                    if cold {
                        assert_eq!(sample.cached_prompt_tokens, 0);
                    }
                }
                let last = result.timings.unwrap();
                assert_eq!(last.cached_prompt_tokens, result.prefix_cache_hit_len);
            }
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn generation_cache_reports_materialized_retention_after_cold_and_warm_turns()
    -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let mut engine = native_prefill_content_engine(directory.path(), true)?;
        let mut request = tiny_native_cold_request(false);
        request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 2]);
        request.options.cold_start = true;
        let first = engine.generate(request.clone())?;
        assert_eq!(first.prefix_cache_hit_len, 0);
        assert_eq!(
            first.retained_cache_tokens,
            engine.native_session.as_ref().unwrap().current_len()
        );
        assert!(first.retained_cache_tokens > 0);
        let second = engine.generate(request.clone())?;
        assert_eq!(second.prefix_cache_hit_len, 0);
        assert_eq!(second.token_ids, first.token_ids);
        assert_eq!(second.retained_cache_tokens, first.retained_cache_tokens);
        assert!(engine.native_active_session.is_some());
        request.options.cold_start = false;
        let warm = engine.generate(request)?;
        assert!(warm.prefix_cache_hit_len > 0);
        assert_eq!(warm.token_ids, first.token_ids);
        assert_eq!(
            warm.retained_cache_tokens,
            engine.native_session.as_ref().unwrap().current_len()
        );
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn request_cancellation_stops_cold_native_and_prompt_lookup_without_publication()
    -> anyhow::Result<()> {
        use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
        for speculative in [false, true] {
            let mut engine = tiny_native_cold_engine()?;
            let mut request = tiny_native_cold_request(speculative);
            request.options.cold_start = true;
            let authority = GenerationControl::new();
            let cancellation = authority.clone();
            let boundary = if speculative {
                GenerationBoundary::BeforeWorkflowNode
            } else {
                GenerationBoundary::AfterDecoderForward
            };
            let control = authority.with_checkpoint(move |observed| {
                if observed == boundary {
                    assert!(cancellation.cancel());
                }
                Ok(())
            });
            let mut published = Vec::new();
            let error = engine
                .generate_with_control_callbacks(
                    request.clone(),
                    control,
                    None,
                    Some(&mut |token| {
                        published.push(token.token_id);
                        Ok(())
                    }),
                )
                .expect_err("cancelled cold generation must abort");
            assert!(
                error.downcast_ref::<GenerationCancelled>().is_some(),
                "{error:#}"
            );
            assert!(published.is_empty());
            assert_eq!(engine.scheduler.running_count(), 0);
            let actual = engine.generate(request.clone())?;
            let expected = tiny_native_cold_engine()?.generate(request)?;
            assert_eq!(
                actual.token_ids, expected.token_ids,
                "cancelled cold state leaked into retry"
            );
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    fn native_speculative_per_position_fixture(directory: &Path) -> anyhow::Result<Engine> {
        use onnx_runtime_loader::proto::onnx::{self, AttributeProto, NodeProto, TensorProto};
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
        for file in ["inference_metadata.yaml", "tokenizer.json"] {
            std::fs::copy(source.join(file), directory.join(file))?;
        }
        let mut model = onnx_std::textproto::from_textproto(&std::fs::read_to_string(
            source.join("model.onnx.textproto"),
        )?)?
        .to_proto()?;
        let graph = model.graph.as_mut().context("speculative fixture graph")?;
        let constant = graph
            .node
            .iter_mut()
            .find(|node| node.output == ["logits"])
            .context("fixture logits constant")?;
        constant.output = vec!["base_logits".into()];
        graph.initializer.push(TensorProto {
            name: "vocab_width".into(),
            dims: vec![1],
            data_type: onnx::tensor_proto::DataType::Int64 as i32,
            int64_data: vec![2],
            ..Default::default()
        });
        graph.node.extend([
            NodeProto {
                op_type: "Shape".into(),
                input: vec!["input_ids".into()],
                output: vec!["token_shape".into()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Concat".into(),
                input: vec!["token_shape".into(), "vocab_width".into()],
                output: vec!["logits_shape".into()],
                attribute: vec![AttributeProto {
                    name: "axis".into(),
                    i: 0,
                    r#type: onnx::attribute_proto::AttributeType::Int as i32,
                    ..Default::default()
                }],
                ..Default::default()
            },
            NodeProto {
                op_type: "Expand".into(),
                input: vec!["base_logits".into(), "logits_shape".into()],
                output: vec!["logits".into()],
                ..Default::default()
            },
        ]);
        let output = graph
            .output
            .iter_mut()
            .find(|port| port.name == "logits")
            .context("fixture logits output")?;
        let Some(onnx::type_proto::Value::TensorType(tensor)) =
            output.r#type.as_mut().and_then(|kind| kind.value.as_mut())
        else {
            anyhow::bail!("fixture logits tensor type");
        };
        tensor.shape.as_mut().context("fixture logits shape")?.dim[1].value = Some(
            onnx::tensor_shape_proto::dimension::Value::DimParam("sequence".into()),
        );
        std::fs::write(
            directory.join("model.onnx.textproto"),
            onnx_std::textproto::to_textproto(&onnx_std::Model::from_proto(model)?)?,
        )?;
        // This authored graph emits per-row constants and appends exact cast
        // mask values to KV. It has no sequence reduction or mutable kernel;
        // every retained row is exactly the same under successive one-row calls.
        let metadata_path = directory.join("inference_metadata.yaml");
        let mut metadata: serde_yaml::Value =
            serde_yaml::from_slice(&std::fs::read(&metadata_path)?)?;
        metadata["model"]["target_verification"] =
            serde_yaml::Value::String("prefix_equivalent".into());
        std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
        Engine::from_dir(
            directory,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_speculative_reporting_supports_sequential_last_only_rows_and_rejects_false_batch_proof()
    -> anyhow::Result<()> {
        let mut engine = tiny_native_cold_engine()?;
        let mut request = tiny_native_cold_request(true);
        request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
        request.options.max_new_tokens = 8;
        let mut output = Vec::new();
        let actual = engine.generate_with_callback(
            request.clone(),
            Some(&mut |token| {
                output.push(token.token_id);
                Ok(())
            }),
        )?;
        let mut reference_request = request.clone();
        reference_request.options.speculative_mode = None;
        let expected = tiny_native_cold_engine()?.generate(reference_request)?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(output.as_slice(), actual.token_ids.as_ref());
        assert_eq!(actual.retained_cache_tokens, actual.token_ids.len() + 5 - 1);
        assert_eq!(engine.scheduler.running_count(), 0);

        // A deliberately false batched-row declaration must still reject the
        // real one-row graph before publishing any selected token.
        let mut engine = tiny_native_cold_engine()?;
        engine
            .native_session
            .as_mut()
            .context("Native target")?
            .declare_target_verification(
                onnx_genai_metadata::TargetVerification::PrefixEquivalent,
            )?;
        output.clear();
        let error = engine
            .generate_with_callback(
                request.clone(),
                Some(&mut |token| {
                    output.push(token.token_id);
                    Ok(())
                }),
            )
            .unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("1 logits row(s) for 2 draft tokens"),
            "{message}"
        );
        assert!(message.contains("num_speculative_tokens=1"), "{message}");
        assert!(output.is_empty());
        assert_eq!(engine.scheduler.running_count(), 0);
        request.options.speculative_mode = None;
        assert_eq!(
            engine.generate(request.clone())?.token_ids,
            tiny_native_cold_engine()?.generate(request)?.token_ids
        );
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_speculative_reporting_preserves_multi_token_counts_and_commit_only_delivery()
    -> anyhow::Result<()> {
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicBool, Ordering},
        };
        let directory = tempfile::tempdir()?;
        let mut engine = native_speculative_per_position_fixture(directory.path())?;
        let mut request = tiny_native_cold_request(true);
        request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
        request.options.max_new_tokens = 8;
        let updates = Arc::new(Mutex::new(Vec::new()));
        let published = Arc::new(AtomicBool::new(false));
        let progress = updates.clone();
        let publication = published.clone();
        let control = crate::GenerationControl::new().with_prompt_progress(move |update| {
            assert!(
                !publication.load(Ordering::SeqCst),
                "progress must precede committed output"
            );
            progress.lock().unwrap().push(update);
            Ok(())
        });
        let mut tokens = Vec::new();
        let result = engine.generate_with_control_callbacks(
            request.clone(),
            control,
            None,
            Some(&mut |token| {
                published.store(true, Ordering::SeqCst);
                tokens.push(token);
                Ok(())
            }),
        )?;
        assert!(engine.last_speculative_stats().multi_token_accepts > 0);
        assert_eq!(
            result.token_ids,
            native_speculative_per_position_fixture(directory.path())?
                .generate({
                    request.options.speculative_mode = None;
                    request
                })?
                .token_ids
        );
        assert_eq!(tokens.len(), 8);
        let updates = updates.lock().unwrap();
        assert_eq!(updates.len(), 2);
        assert_eq!(updates[0].processed, 0);
        assert_eq!(updates[1].processed, 5);
        for update in updates.iter() {
            assert_eq!(update.total, 5);
            assert_eq!(update.cache, 0);
        }
        let timing = result.timings.context("native speculative final timing")?;
        assert_eq!(timing.prompt_tokens, 5);
        assert_eq!(timing.cached_prompt_tokens, 0);
        assert_eq!(timing.generated_tokens, 8);
        assert_eq!(timing.speculative, Some(engine.last_speculative_stats()));
        assert!(timing.speculative.unwrap().proposed_tokens > 0);
        assert_eq!(timing.prompt_elapsed, updates[1].elapsed);
        assert!(!timing.prompt_elapsed.is_zero());
        assert!(!timing.generation_elapsed.is_zero());
        for (index, token) in tokens.iter().enumerate() {
            let sample = token.timings.context("native speculative token timing")?;
            assert_eq!(sample.generated_tokens, index + 1);
            let stats = sample
                .speculative
                .context("committed speculative counters")?;
            assert!(stats.proposed_tokens >= stats.accepted_tokens);
            assert!(stats.proposed_tokens <= timing.speculative.unwrap().proposed_tokens);
            if index > 0 {
                let previous = tokens[index - 1].timings.unwrap().speculative.unwrap();
                assert!(stats.proposed_tokens >= previous.proposed_tokens);
                assert!(stats.accepted_tokens >= previous.accepted_tokens);
            }
            assert_eq!(sample.prompt_elapsed, timing.prompt_elapsed);
            if index > 0 {
                assert!(
                    sample.generation_elapsed
                        >= tokens[index - 1].timings.unwrap().generation_elapsed
                );
            }
        }
        assert_eq!(tokens.last().unwrap().timings, result.timings);
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_speculative_reporting_failures_and_phase_cancellation_abort_without_output()
    -> anyhow::Result<()> {
        for at in [0, 3] {
            for cancel in [false, true] {
                let mut engine = tiny_native_cold_engine()?;
                let mut request = tiny_native_cold_request(true);
                request.prompt = GeneratePrompt::TokenIds(vec![1, 1, 1]);
                let authority = crate::GenerationControl::new();
                let cancellation = authority.clone();
                let control = authority.with_prompt_progress(move |update| {
                    if update.processed == at {
                        if cancel {
                            cancellation.cancel();
                        } else {
                            anyhow::bail!("injected speculative progress failure");
                        }
                    }
                    Ok(())
                });
                let mut output = Vec::new();
                let error = engine
                    .generate_with_control_callbacks(
                        request.clone(),
                        control,
                        None,
                        Some(&mut |token| {
                            output.push(token);
                            Ok(())
                        }),
                    )
                    .unwrap_err();
                assert!(output.is_empty());
                assert_eq!(engine.scheduler.running_count(), 0);
                if cancel {
                    assert!(
                        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
                        "{error:#}"
                    );
                } else {
                    assert!(format!("{error:#}").contains("injected speculative progress failure"));
                }
                let retry = engine.generate(request.clone())?;
                let clean = tiny_native_cold_engine()?.generate(request)?;
                assert_eq!(retry.token_ids, clean.token_ids);
                assert_eq!(
                    retry.timings.unwrap().speculative,
                    clean.timings.unwrap().speculative
                );
            }
        }
        for boundary in [
            crate::GenerationBoundary::AfterProposer,
            crate::GenerationBoundary::AfterVerifier,
        ] {
            let mut engine = tiny_native_cold_engine()?;
            let authority = crate::GenerationControl::new();
            let cancellation = authority.clone();
            let control = authority.with_checkpoint(move |at| {
                if at == boundary {
                    cancellation.cancel();
                }
                Ok(())
            });
            let mut output = Vec::new();
            let mut request = tiny_native_cold_request(true);
            request.prompt = GeneratePrompt::TokenIds(vec![1, 1, 1]);
            let error = engine
                .generate_with_control_callbacks(
                    request.clone(),
                    control,
                    None,
                    Some(&mut |token| {
                        output.push(token);
                        Ok(())
                    }),
                )
                .unwrap_err();
            assert!(
                error.downcast_ref::<crate::GenerationCancelled>().is_some(),
                "{error:#}"
            );
            assert!(output.is_empty());
            assert_eq!(engine.scheduler.running_count(), 0);
            let retry = engine.generate(request.clone())?;
            let clean = tiny_native_cold_engine()?.generate(request)?;
            assert_eq!(retry.token_ids, clean.token_ids);
            assert_eq!(
                retry.timings.unwrap().speculative,
                clean.timings.unwrap().speculative
            );
        }
        Ok(())
    }

    /// The callback the server passes here emits `DriverEvent::Token`
    /// immediately. Both routes must therefore retain all callback payloads
    /// until their native turn has committed.
    #[cfg(feature = "native-backend")]
    #[test]
    fn cold_native_and_prompt_lookup_flush_staged_tokens_once_in_order() -> anyhow::Result<()> {
        for (route, speculative) in [("cold native", false), ("native prompt lookup", true)] {
            let mut engine = tiny_native_cold_engine()?;
            let request = tiny_native_cold_request(speculative);
            let mut observed = Vec::new();
            let mut callback = |token: crate::GenerateToken| -> anyhow::Result<()> {
                observed.push(token.token_id);
                Ok(())
            };

            let result = engine.generate_with_callback(request, Some(&mut callback))?;
            assert_eq!(
                observed, result.token_ids,
                "{route} must flush each committed staged token once and in order"
            );
            assert_eq!(
                observed.len(),
                result.token_ids.len(),
                "{route} must neither omit nor duplicate a staged token"
            );
        }
        Ok(())
    }

    /// A one-token staging limit injects an error only after the first native
    /// token has been selected and buffered. It exercises the same public cold
    /// route the server calls, whose callback directly publishes token events.
    #[cfg(feature = "native-backend")]
    #[test]
    fn cold_native_and_prompt_lookup_abort_after_staging_without_publishing_tokens()
    -> anyhow::Result<()> {
        for (route, speculative) in [("cold native", false), ("native prompt lookup", true)] {
            let mut engine = tiny_native_cold_engine()?;
            let request = tiny_native_cold_request(speculative);
            let mut externally_published = Vec::new();
            let mut callback = |token: crate::GenerateToken| -> anyhow::Result<()> {
                externally_published.push(token.token_id);
                Ok(())
            };

            let error = with_native_output_stage_limit_for_test(1, || {
                engine.generate_with_callback(request.clone(), Some(&mut callback))
            })
            .expect_err("{route} must fail when its second staged token exceeds the test limit");
            let message = format!("{error:#}");
            assert!(
                message
                    .contains("output staging exhausted its 1-token admission after buffering 1"),
                "{route} must fail after staging token one, got: {message}"
            );
            assert!(
                externally_published.is_empty(),
                "{route} must not publish a DriverEvent::Token-shaped callback from an aborted turn"
            );
            assert_eq!(
                engine.native_active_session, None,
                "{route} must restore the cold native-session baseline"
            );
            assert_eq!(
                engine
                    .native_session
                    .as_ref()
                    .expect("native engine owns its decode session")
                    .current_len(),
                0,
                "{route} must restore the cold native decoder baseline"
            );

            let mut retry_events = Vec::new();
            let mut retry_callback = |token: crate::GenerateToken| -> anyhow::Result<()> {
                retry_events.push(token.token_id);
                Ok(())
            };
            let retry =
                engine.generate_with_callback(request.clone(), Some(&mut retry_callback))?;
            let mut control = tiny_native_cold_engine()?;
            let expected = control.generate(request)?;
            assert_eq!(
                retry.token_ids, expected.token_ids,
                "{route} retry after an aborted staged turn must be deterministic"
            );
            assert_eq!(
                retry_events, retry.token_ids,
                "{route} retry must publish only its committed stream"
            );
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_poison_is_generation_scoped_and_siblings_keep_dispatching() -> anyhow::Result<()> {
        let mut engine = tiny_native_cold_engine()?;
        let poisoned = engine.create_session()?;
        let sibling = engine.create_session()?;
        let poisoned_identity = engine.ensure_native_session_dispatchable(poisoned)?;
        assert!(poison_native_generation(
            &mut engine.native_sessions,
            poisoned_identity,
            "synthetic rollback failure".to_string(),
        ));

        let request = tiny_native_cold_request(false);
        let sibling_result = engine.generate_in_session(sibling, request.clone())?;
        assert!(!sibling_result.token_ids.is_empty());
        assert_eq!(engine.native_active_session, Some(sibling));
        let sibling_tokens = engine.native_sessions[&sibling].tokens.clone();
        let sibling_access = engine.native_sessions[&sibling].last_access;
        let access_counter = engine.native_access_counter;
        let speculative_stats = engine.last_speculative_stats;
        let connector_stats = engine.connector.stats().clone();

        let refusal = engine
            .generate_in_session(poisoned, request.clone())
            .expect_err("the poisoned logical generation must fail closed");
        let refusal = format!("{refusal:#}");
        assert!(
            refusal.contains(&format!(
                "native logical session {poisoned} generation 1 is poisoned"
            )) && refusal.contains("reset the session"),
            "poison refusal must name the exact repair: {refusal}"
        );
        assert_eq!(engine.native_active_session, Some(sibling));
        assert_eq!(
            &(engine.native_sessions[&sibling].tokens)[..],
            &(sibling_tokens)[..]
        );
        assert_eq!(engine.native_sessions[&sibling].last_access, sibling_access);
        assert_eq!(engine.native_access_counter, access_counter);
        assert_eq!(engine.last_speculative_stats, speculative_stats);
        assert_eq!(engine.connector.stats(), &connector_stats);

        engine.reset_session(poisoned)?;
        let reset = &engine.native_sessions[&poisoned];
        assert_eq!(reset.generation, 2);
        assert!(reset.poison.is_none());
        assert!(reset.tokens.is_empty());
        assert_eq!(
            &(engine.native_sessions[&sibling].tokens)[..],
            &(sibling_tokens)[..]
        );
        let recovered = engine.generate_in_session(poisoned, request)?;
        assert!(!recovered.token_ids.is_empty());
        assert_eq!(engine.native_active_session, Some(poisoned));

        assert!(
            !poison_native_generation(
                &mut engine.native_sessions,
                poisoned_identity,
                "stale generation".to_string(),
            ),
            "a stale generation must not poison the reset session"
        );
        assert!(engine.native_sessions[&poisoned].poison.is_none());

        engine.close_session(poisoned)?;
        assert!(!engine.native_sessions.contains_key(&poisoned));
        assert!(engine.native_sessions.contains_key(&sibling));
        assert!(engine.close_session(poisoned).is_err());

        for cycle in 0..64 {
            let id = engine.create_session()?;
            let identity = engine.ensure_native_session_dispatchable(id)?;
            assert!(poison_native_generation(
                &mut engine.native_sessions,
                identity,
                format!("cycle {cycle}"),
            ));
            engine.close_session(id)?;
            assert_eq!(
                engine.native_sessions.len(),
                1,
                "poison tombstones must leave with their logical session"
            );
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn failed_active_turn_poisons_only_its_logical_generation() -> anyhow::Result<()> {
        let mut engine = tiny_native_cold_engine()?;
        let failed = engine.create_session()?;
        let sibling = engine.create_session()?;
        engine.generate_in_session(failed, tiny_native_cold_request(false))?;
        assert_eq!(engine.native_active_session, Some(failed));

        let mut append = tiny_native_cold_request(false);
        let mut prompt = engine.native_sessions[&failed].tokens.as_slice().to_vec();
        prompt.push(0);
        append.prompt = GeneratePrompt::TokenIds(prompt);
        engine
            .native_session
            .as_mut()
            .context("native decoder")?
            .fail_rewind_after_for_test(0);
        let failure = with_native_output_stage_limit_for_test(1, || {
            engine.generate_in_session(failed, append)
        })
        .expect_err("the active turn's rollback must hit the injected rewind failure");
        let failure = format!("{failure:#}");
        assert!(
            failure.contains("injected native decoder rewind failure")
                && failure.contains(&format!(
                    "logical session {failed} generation 1 was poisoned and detached"
                )),
            "failed rollback must identify the exact logical generation: {failure}"
        );
        assert_eq!(engine.native_active_session, None);
        assert!(
            engine.native_sessions[&failed]
                .poison
                .as_deref()
                .is_some_and(|reason| reason.contains("injected native decoder rewind failure"))
        );

        let sibling_result =
            engine.generate_in_session(sibling, tiny_native_cold_request(false))?;
        assert!(!sibling_result.token_ids.is_empty());
        assert_eq!(engine.native_active_session, Some(sibling));
        let sibling_tokens = engine.native_sessions[&sibling].tokens.clone();
        let sibling_access = engine.native_sessions[&sibling].last_access;
        let access_counter = engine.native_access_counter;
        let refusal = engine
            .generate_in_session(failed, tiny_native_cold_request(false))
            .expect_err("the poisoned generation must refuse a retry before mutation");
        assert!(format!("{refusal:#}").contains(&format!(
            "native logical session {failed} generation 1 is poisoned"
        )));
        assert_eq!(engine.native_active_session, Some(sibling));
        assert_eq!(
            &(engine.native_sessions[&sibling].tokens)[..],
            &(sibling_tokens)[..]
        );
        assert_eq!(engine.native_sessions[&sibling].last_access, sibling_access);
        assert_eq!(engine.native_access_counter, access_counter);

        engine.reset_session(failed)?;
        assert_eq!(engine.native_sessions[&failed].generation, 2);
        assert!(engine.native_sessions[&failed].poison.is_none());
        let retry = engine.generate_in_session(failed, tiny_native_cold_request(false))?;
        assert!(!retry.token_ids.is_empty());
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_reset_and_close_publish_only_after_physical_retirement() -> anyhow::Result<()> {
        let mut engine = tiny_native_cold_engine()?;
        let session = engine.create_session()?;
        engine.native_default_session = Some(session);
        engine.generate_in_session(session, tiny_native_cold_request(false))?;
        assert_eq!(engine.native_active_session, Some(session));

        let before_tokens = engine.native_sessions[&session].tokens.clone();
        let before_generation = engine.native_sessions[&session].generation;
        let before_access = engine.native_sessions[&session].last_access;
        let before_counter = engine.native_access_counter;
        engine
            .native_session
            .as_mut()
            .context("native decoder")?
            .fail_next_reset_for_test();
        let reset = engine
            .reset_session(session)
            .expect_err("injected physical reset must abort logical reset");
        assert!(
            format!("{reset:#}").contains("injected native decoder reset failure"),
            "reset error must retain its physical cause: {reset:#}"
        );
        assert_eq!(
            &(engine.native_sessions[&session].tokens)[..],
            &(before_tokens)[..]
        );
        assert_eq!(
            engine.native_sessions[&session].generation,
            before_generation
        );
        assert_eq!(engine.native_sessions[&session].last_access, before_access);
        assert_eq!(engine.native_access_counter, before_counter);
        assert_eq!(engine.native_active_session, Some(session));
        assert_eq!(engine.native_default_session, Some(session));

        engine.reset_session(session)?;
        assert!(engine.native_sessions[&session].tokens.is_empty());
        assert_eq!(
            engine.native_sessions[&session].generation,
            before_generation + 1
        );
        assert_eq!(engine.native_active_session, None);
        assert_eq!(engine.native_default_session, Some(session));
        engine.reset_session(session)?;
        assert_eq!(
            engine.native_sessions[&session].generation,
            before_generation + 2,
            "repeated reset starts another clean, defined generation"
        );

        engine.generate_in_session(session, tiny_native_cold_request(false))?;
        let before_close_tokens = engine.native_sessions[&session].tokens.clone();
        let before_close_generation = engine.native_sessions[&session].generation;
        let before_close_access = engine.native_sessions[&session].last_access;
        let before_close_counter = engine.native_access_counter;
        engine
            .native_session
            .as_mut()
            .context("native decoder")?
            .fail_next_reset_for_test();
        let close = engine
            .close_session(session)
            .expect_err("injected physical retirement must abort logical close");
        assert!(
            format!("{close:#}").contains("injected native decoder reset failure"),
            "close error must retain its physical cause: {close:#}"
        );
        assert_eq!(
            &(engine.native_sessions[&session].tokens)[..],
            &(before_close_tokens)[..]
        );
        assert_eq!(
            engine.native_sessions[&session].generation,
            before_close_generation
        );
        assert_eq!(
            engine.native_sessions[&session].last_access,
            before_close_access
        );
        assert_eq!(engine.native_access_counter, before_close_counter);
        assert_eq!(engine.native_active_session, Some(session));
        assert_eq!(engine.native_default_session, Some(session));

        engine.close_session(session)?;
        assert!(!engine.native_sessions.contains_key(&session));
        assert_eq!(engine.native_active_session, None);
        assert_eq!(engine.native_default_session, None);
        assert!(engine.close_session(session).is_err());
        Ok(())
    }

    fn prefill_request(tokens: &[TokenId]) -> PrefillRequest {
        PrefillRequest {
            prompt: GeneratePrompt::TokenIds(tokens.to_vec()),
            max_context: None,
            cold_start: false,
        }
    }

    #[test]
    fn generation_cache_prioritized_result_captures_committed_session_state() -> anyhow::Result<()>
    {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Ort,
                ..Default::default()
            },
        )?;
        let session_id = engine.create_session()?;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
        request.options.max_new_tokens = 2;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        let results = engine.drive_prioritized_requests(vec![PrioritizedGenerateRequest {
            session_id,
            request,
            priority: Priority::Normal,
        }])?;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].result.prefix_cache_hit_len, 0);
        let timing = results[0]
            .result
            .timings
            .context("prioritized decoder timing")?;
        assert_eq!(timing.prompt_tokens, 3);
        assert_eq!(timing.generated_tokens, 2);
        assert!(!timing.prompt_elapsed.is_zero());
        let state = &engine.sessions[&session_id];
        assert!(state.kv_token_count >= 3);
        assert_eq!(
            results[0].result.retained_cache_tokens,
            state.kv_token_count
        );
        engine.close_session(session_id)?;
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn prompt_only_progress_reports_actual_work_without_observer_time_or_generated_tokens()
    -> anyhow::Result<()> {
        use std::sync::{Arc, Mutex};
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
            let mut engine = Engine::from_dir(
                &fixture,
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            for cold in [true, false] {
                let updates = Arc::new(Mutex::new(Vec::new()));
                let sink = updates.clone();
                let control =
                    crate::GenerationControl::new().with_prompt_progress(move |progress| {
                        sink.lock().unwrap().push(progress);
                        // Observer work is not model work and must not enter the
                        // accumulated execution time reported by later updates.
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        Ok(())
                    });
                let mut request = prefill_request(&[2, 4, 3]);
                request.cold_start = cold;
                let result = engine.prefill_with_callbacks(request, Some(control), None)?;
                let updates = updates.lock().unwrap();
                assert_eq!(updates.len(), 2);
                let cache = if cold {
                    0
                } else if backend == EngineDecodeBackend::Native {
                    3
                } else {
                    2
                };
                assert_eq!(result.prefix_cache_hit_len, cache);
                assert_eq!(result.timings.cached_prompt_tokens, cache);
                assert_eq!(result.timings.prompt_tokens, 3 - cache);
                assert_eq!(result.timings.generated_tokens, 0);
                assert_eq!(result.timings.generation_elapsed, std::time::Duration::ZERO);
                assert_eq!(updates[0].processed, cache);
                assert_eq!(updates[0].elapsed, std::time::Duration::ZERO);
                assert_eq!(updates[1].processed, 3);
                assert_eq!(updates[1].elapsed, result.timings.prompt_elapsed);
                for progress in updates.iter() {
                    assert_eq!(progress.total, 3);
                    assert_eq!(progress.cache, cache);
                }
                if cache == 3 {
                    assert_eq!(result.timings.prompt_elapsed, std::time::Duration::ZERO);
                } else {
                    assert!(!result.timings.prompt_elapsed.is_zero());
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn prompt_only_progress_observer_error_or_cancel_never_publishes_provisional_cache()
    -> anyhow::Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
            for at in [0, 3] {
                for cancel in [false, true] {
                    let mut engine = Engine::from_dir(
                        &fixture,
                        EngineConfig {
                            decode_backend: backend,
                            native_device: Some(crate::NativeDecodeDevice::Cpu),
                            ..Default::default()
                        },
                    )?;
                    let authority = crate::GenerationControl::new();
                    let cancellation = authority.clone();
                    let control = authority.with_prompt_progress(move |progress| {
                        if progress.processed == at {
                            if cancel {
                                cancellation.cancel();
                            } else {
                                anyhow::bail!("injected prompt-only progress failure");
                            }
                        }
                        Ok(())
                    });
                    let error = engine
                        .prefill_with_callbacks(prefill_request(&[2, 4, 3]), Some(control), None)
                        .unwrap_err();
                    if cancel {
                        assert!(
                            error.downcast_ref::<crate::GenerationCancelled>().is_some(),
                            "{error:#}"
                        );
                    } else {
                        assert!(
                            format!("{error:#}").contains("injected prompt-only progress failure")
                        );
                    }
                    assert_eq!(engine.scheduler.running_count(), 0);
                    let result = engine.prefill(prefill_request(&[2, 4, 3]))?;
                    assert_eq!(
                        result.prefix_cache_hit_len, 0,
                        "failed work must be recomputed: {backend:?}, {at}, {cancel}"
                    );
                    assert_eq!(result.retained_cache_tokens, 3);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn prompt_only_prefill_publishes_real_ort_cache_without_output() -> anyhow::Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: crate::EngineDecodeBackend::Ort,
                ..EngineConfig::default()
            },
        )?;
        let prompt = [2, 4, 3];
        let result = engine.prefill(prefill_request(&prompt))?;
        assert_eq!(
            result,
            PrefillResult {
                timings: result.timings,
                prompt_tokens: 3,
                prefix_cache_hit_len: 0,
                retained_cache_tokens: 3,
            }
        );
        assert!(
            engine.sessions.is_empty(),
            "ephemeral prefill session must be closed"
        );
        assert_eq!(engine.scheduler.running_count(), 0);
        assert_eq!(
            engine
                .prefix_cache
                .lookup_snapshot::<OrtPrefixSnapshot>(&prompt)
                .unwrap()
                .0,
            3,
            "the real evaluated KV must outlive its ephemeral session"
        );
        let snapshot = engine
            .prefix_cache
            .lookup_snapshot::<OrtPrefixSnapshot>(&prompt)
            .unwrap()
            .1;
        assert!(
            snapshot
                .tensors
                .iter()
                .any(|tensor| tensor.bytes.iter().any(|&byte| byte != 0)),
            "this fixture must expose nonzero computed KV bytes"
        );
        // A cache hit must install actual physical state, not just publish a
        // token-match count. No forward is executed by this preparation call.
        let inspection = engine.create_session()?;
        let mut state = engine.sessions.remove(&inspection).unwrap();
        assert_eq!(
            engine.prepare_session_prefix(inspection, &mut state, &prompt)?,
            2
        );
        assert_eq!(state.decode_state.runner_len(), 2);
        let restored = state.decode_state.export_runner_kv()?;
        assert!(!restored.is_empty());
        for (name, tensor) in restored {
            let source = snapshot
                .tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .unwrap();
            assert_eq!(tensor.dtype(), source.dtype);
            let mut strides = vec![1usize; source.shape.len()];
            for axis in (0..strides.len() - 1).rev() {
                strides[axis] = strides[axis + 1] * source.shape[axis + 1] as usize;
            }
            let size = source.dtype.byte_size();
            let mut expected = Vec::new();
            for mut linear in 0..tensor.numel() {
                let mut offset = 0;
                for (axis, &extent) in tensor.shape().iter().enumerate().rev() {
                    offset += (linear % extent as usize) * strides[axis];
                    linear /= extent as usize;
                }
                expected.extend_from_slice(&source.bytes[offset * size..(offset + 1) * size]);
            }
            assert_eq!(
                tensor.to_raw_bytes()?,
                expected,
                "restored physical KV for {name}"
            );
        }
        engine.sessions.insert(inspection, state);
        engine.close_session(inspection)?;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.to_vec()));
        request.options.max_new_tokens = 2;
        request.options.temperature = 0.0;
        request.options.stop_on_eos = false;
        let generated = engine.generate(request.clone())?;
        assert!(generated.prefix_cache_hit_len > 0);
        assert!(generated.retained_cache_tokens >= prompt.len());
        let mut cold = request.clone();
        cold.options.cold_start = true;
        let cold_result = engine.generate(cold)?;
        assert_eq!(cold_result.prefix_cache_hit_len, 0);
        assert!(cold_result.retained_cache_tokens >= prompt.len());
        assert_eq!(cold_result.token_ids, generated.token_ids);
        assert!(engine.generate(request.clone())?.prefix_cache_hit_len > 0);
        let oracle = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: crate::EngineDecodeBackend::Ort,
                ..EngineConfig::default()
            },
        )?
        .generate(request)?;
        assert_eq!(generated.token_ids, oracle.token_ids);
        assert_eq!(generated.text, oracle.text);
        Ok(())
    }

    #[test]
    fn prompt_only_prefill_honors_declared_no_prefix_reuse() -> anyhow::Result<()> {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let directory = tempfile::tempdir()?;
        for name in ["model.onnx.textproto", "tokenizer.json"] {
            std::fs::copy(source.join(name), directory.path().join(name))?;
        }
        let metadata = std::fs::read_to_string(source.join("inference_metadata.yaml"))?
            .replace("prefix_reusable: true", "prefix_reusable: false");
        std::fs::write(directory.path().join("inference_metadata.yaml"), metadata)?;
        let mut engine = Engine::from_dir(
            directory.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Ort,
                ..EngineConfig::default()
            },
        )?;
        let prompt = [2, 4, 3];
        engine.prefill(prefill_request(&prompt))?;
        assert!(
            engine
                .prefix_cache
                .lookup_snapshot::<OrtPrefixSnapshot>(&prompt)
                .is_none()
        );
        assert_eq!(
            engine
                .prefill(prefill_request(&prompt))?
                .prefix_cache_hit_len,
            0
        );
        Ok(())
    }

    #[test]
    fn prompt_only_prefill_cache_restore_budget_shortfall_recomputes_honestly() -> anyhow::Result<()>
    {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let mut engine = Engine::from_dir(
            &source,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Ort,
                ..EngineConfig::default()
            },
        )?;
        let prompt = [2, 4, 3];
        engine.prefill(prefill_request(&prompt))?;
        let memory = engine.governor.memory();
        let available = onnx_runtime_memory_governor::MemoryGovernor::available(
            memory,
            onnx_runtime_memory_api::Tier::Host,
        );
        let _pressure = onnx_runtime_memory_governor::MemoryGovernor::reserve(
            memory,
            onnx_runtime_memory_api::Tier::Host,
            available,
            Holder::OrtPrefixSnapshot.role(),
            Holder::OrtPrefixSnapshot.id(),
        )?;
        let result = engine.prefill(prefill_request(&prompt))?;
        assert_eq!(result.prefix_cache_hit_len, 0);
        assert_eq!(result.prompt_tokens, prompt.len());
        assert_eq!(engine.scheduler.running_count(), 0);
        Ok(())
    }

    #[test]
    fn prompt_only_prefill_cold_start_resets_connector_request_counters() -> anyhow::Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Ort,
                kv_connector: KvConnectorConfig {
                    backend: KvConnectorBackend::LocalTiered(onnx_genai_kv::LocalTieredConfig {
                        chunk_size: 2,
                        page_size: 2,
                        ..Default::default()
                    }),
                    chunk_size: 2,
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        let mut request = prefill_request(&[2, 4, 3, 5]);
        engine.prefill(request.clone())?;
        assert!(engine.last_connector_stats().stores > 0);
        request.cold_start = true;
        engine.prefill(request.clone())?;
        let first_cold = engine.last_connector_stats();
        assert_eq!(first_cold.lookups, 0);
        engine.prefill(request)?;
        assert_eq!(engine.last_connector_stats(), first_cold);
        Ok(())
    }

    #[test]
    fn cancelled_prompt_only_prefill_restores_ort_and_does_not_publish_prefix() -> anyhow::Result<()>
    {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Ort,
                ..EngineConfig::default()
            },
        )?;
        let prompt = [2, 4, 3];
        let authority = crate::GenerationControl::new();
        let cancel = authority.clone();
        let control = authority.with_checkpoint(move |boundary| {
            if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
                cancel.cancel();
            }
            Ok(())
        });
        let error = engine
            .prefill_with_callbacks(prefill_request(&prompt), Some(control), None)
            .unwrap_err();
        assert!(
            error.downcast_ref::<crate::GenerationCancelled>().is_some(),
            "{error:#}"
        );
        assert!(
            engine
                .prefix_cache
                .lookup_snapshot::<OrtPrefixSnapshot>(&prompt)
                .is_none()
        );
        assert!(engine.sessions.is_empty());
        assert_eq!(engine.scheduler.running_count(), 0);
        assert_eq!(
            engine
                .prefill(prefill_request(&prompt))?
                .prefix_cache_hit_len,
            0
        );
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    fn native_prefill_content_engine(directory: &Path, reusable: bool) -> anyhow::Result<Engine> {
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
        let metadata = std::fs::read_to_string(source.join("inference_metadata.yaml"))?;
        let metadata = if reusable {
            metadata
        } else {
            anyhow::ensure!(
                metadata.contains("prefix_reusable: true"),
                "fixture must declare its reuse policy"
            );
            metadata.replace("prefix_reusable: true", "prefix_reusable: false")
        };
        std::fs::write(directory.join("inference_metadata.yaml"), metadata)?;
        std::fs::copy(
            source.join("tokenizer.json"),
            directory.join("tokenizer.json"),
        )?;
        std::fs::write(
            directory.join("model.onnx.textproto"),
            content_dependent_kv_fixture(&std::fs::read_to_string(
                source.join("model.onnx.textproto"),
            )?)?,
        )?;
        Engine::from_dir(
            directory,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn prompt_only_prefill_native_cache_reuses_real_kv_and_recomputes_changed_suffixes()
    -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let mut engine = native_prefill_content_engine(directory.path(), true)?;
        for (tokens, expected, cold) in [
            (vec![4, 5, 6], 0, false),
            (vec![4, 5, 6], 3, false),
            (vec![4, 5, 6, 7, 8], 3, false),
            (vec![4, 5, 9, 10], 2, false),
            (vec![4, 5], 2, false),
            (vec![11, 12, 13], 0, false),
            (vec![11, 12, 13], 0, true),
            (vec![14; 16], 0, false),
            (vec![14; 16], 16, false),
        ] {
            let mut request = prefill_request(&tokens);
            request.cold_start = cold;
            let result = engine.prefill(request.clone())?;
            assert_eq!(result.prompt_tokens, tokens.len());
            assert_eq!(result.retained_cache_tokens, tokens.len());
            assert_eq!(
                result.prefix_cache_hit_len, expected,
                "{tokens:?}, cold={cold}"
            );
            let mut oracle = Engine::from_dir(
                directory.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            request.cold_start = true;
            oracle.prefill(request)?;
            for port in ["past_key_values.0.key", "past_key_values.0.value"] {
                let actual = engine
                    .native_session
                    .as_ref()
                    .unwrap()
                    .host_present_kv(port)
                    .context("materialized native prefill KV")?;
                let expected = oracle
                    .native_session
                    .as_ref()
                    .unwrap()
                    .host_present_kv(port)
                    .context("cold prefill oracle KV")?;
                assert_eq!(actual, expected, "physical KV {port} for {tokens:?}");
            }
            assert_eq!(
                engine.native_session.as_ref().unwrap().current_len(),
                tokens.len()
            );
            assert_eq!(engine.scheduler.running_count(), 0);
        }
        Ok(())
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn prompt_only_prefill_native_cache_honors_policy_and_does_not_reset_a_full_hit()
    -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let mut engine = native_prefill_content_engine(directory.path(), false)?;
        for _ in 0..2 {
            assert_eq!(
                engine
                    .prefill(prefill_request(&[4, 5, 6]))?
                    .prefix_cache_hit_len,
                0
            );
        }
        let directory = tempfile::tempdir()?;
        let mut engine = native_prefill_content_engine(directory.path(), true)?;
        let request = prefill_request(&[4, 5, 6]);
        engine.prefill(request.clone())?;
        engine
            .native_session
            .as_mut()
            .unwrap()
            .fail_next_reset_for_test();
        assert_eq!(engine.prefill(request.clone())?.prefix_cache_hit_len, 3);
        let mut cold = request.clone();
        cold.cold_start = true;
        let error = engine.prefill(cold).unwrap_err();
        assert!(
            format!("{error:#}").contains("injected native decoder reset failure"),
            "{error:#}"
        );
        assert_eq!(engine.scheduler.running_count(), 0);
        assert_eq!(engine.prefill(request)?.prefix_cache_hit_len, 3);
        let other = engine.create_session()?;
        let mut generation = GenerateRequest::new(GeneratePrompt::TokenIds(vec![4, 5, 6]));
        generation.options.max_new_tokens = 1;
        generation.options.temperature = 0.0;
        generation.options.stop_on_eos = false;
        engine.generate_in_session(other, generation)?;
        let other_history = engine.native_sessions[&other].tokens.clone();
        assert_eq!(engine.native_active_session, Some(other));
        assert_eq!(
            engine
                .prefill(prefill_request(&[4, 5, 6]))?
                .prefix_cache_hit_len,
            0,
            "matching logical tokens owned by another physical session cannot count as reuse"
        );
        assert_eq!(
            &(engine.native_sessions[&other].tokens)[..],
            &(other_history)[..]
        );
        assert_eq!(
            engine
                .prefill(prefill_request(&[4, 5, 6]))?
                .prefix_cache_hit_len,
            3
        );
        Ok(())
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn prompt_only_prefill_retains_exact_native_prompt_and_cancellation_is_atomic()
    -> anyhow::Result<()> {
        let mut engine = tiny_native_cold_engine()?;
        let prompt = [0, 0, 0];
        let result = engine.prefill(prefill_request(&prompt))?;
        assert_eq!(result.prompt_tokens, prompt.len());
        let session = engine.native_default_session.unwrap();
        assert_eq!(
            &(engine.native_sessions[&session].tokens)[..],
            &(prompt)[..]
        );
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            prompt.len()
        );
        let access = engine.native_sessions[&session].last_access;
        let authority = crate::GenerationControl::new();
        let cancel = authority.clone();
        let control = authority.with_checkpoint(move |boundary| {
            if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
                cancel.cancel();
            }
            Ok(())
        });
        let error = engine
            .prefill_with_callbacks(prefill_request(&[0, 0]), Some(control), None)
            .unwrap_err();
        assert!(
            error.downcast_ref::<crate::GenerationCancelled>().is_some(),
            "{error:#}"
        );
        assert_eq!(
            &(engine.native_sessions[&session].tokens)[..],
            &(prompt)[..]
        );
        assert_eq!(engine.native_sessions[&session].last_access, access);
        assert_eq!(engine.native_active_session, Some(session));
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            prompt.len()
        );
        assert_eq!(engine.scheduler.running_count(), 0);
        engine.prefill(prefill_request(&prompt))?;
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            prompt.len()
        );
        let mut request = tiny_native_cold_request(false);
        request.prompt = GeneratePrompt::TokenIds(prompt.to_vec());
        let actual = engine.generate(request.clone())?;
        assert_eq!(
            actual.token_ids,
            tiny_native_cold_engine()?.generate(request)?.token_ids
        );
        Ok(())
    }

    #[test]
    fn prompt_only_prefill_refuses_empty_invalid_and_over_context_before_admission()
    -> anyhow::Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let mut engine = Engine::from_dir(&fixture, crate::fixture_engine_config())?;
        for (tokens, limit, field) in [
            (vec![], None, "at least one"),
            (vec![999999], None, "token id"),
            (vec![2, 4, 3], Some(2), "max_context"),
            (vec![2], Some(0), "max_context"),
        ] {
            let mut request = prefill_request(&tokens);
            request.max_context = limit;
            let mut admitted = false;
            let error = engine
                .prefill_with_callbacks(request, None, Some(&mut || admitted = true))
                .unwrap_err();
            assert!(format!("{error:#}").contains(field), "{error:#}");
            assert!(!admitted);
            assert_eq!(engine.scheduler.running_count(), 0);
        }
        Ok(())
    }

    #[test]
    fn aborted_turn_restores_tier_journal_and_preserves_sibling_session() -> anyhow::Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm")
            .canonicalize()?;
        let chunk_size = 2;
        let config = EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            kv_connector: KvConnectorConfig {
                backend: KvConnectorBackend::LocalTiered(onnx_genai_kv::LocalTieredConfig {
                    chunk_size,
                    page_size: chunk_size,
                    ..onnx_genai_kv::LocalTieredConfig::default()
                }),
                isolation: crate::config::KvConnectorIsolation::SharedDomain(
                    "atomic-tier-rollback".to_string(),
                ),
                chunk_size,
                ..KvConnectorConfig::default()
            },
            ..crate::fixture_engine_config()
        };
        let mut engine = Engine::from_dir(&fixture, config)?;
        let prompt = vec![10, 11, 12, 13, 14, 15];
        let mut warm = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.clone()));
        warm.options.max_new_tokens = 1;
        warm.options.temperature = 0.0;
        warm.options.stop_on_eos = false;
        engine.generate(warm)?;
        assert!(engine.last_connector_stats().stores > 0);

        let sibling = engine.create_session()?;
        let mut sibling_request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
        sibling_request.options.max_new_tokens = 1;
        sibling_request.options.temperature = 0.0;
        sibling_request.options.stop_on_eos = false;
        engine.generate_in_session(sibling, sibling_request)?;
        let sibling_len = engine.session_token_count(sibling)?;
        assert!(sibling_len > 0);
        let committed_connector_stats = engine.last_connector_stats();

        engine.prefix_cache = PrefixCache::new();
        let target = engine.create_session()?;
        let mut state = engine
            .sessions
            .remove(&target)
            .context("target session exists")?;
        let turn = DecoderTurnParticipant::admit(
            engine.workflow.next_turn_transaction_id(),
            &mut state,
            engine.last_speculative_stats,
            engine.connector.stats().clone(),
        )?;

        let restored = engine.prepare_session_prefix(target, &mut state, &prompt)?;
        assert!(restored > 0, "the aborted turn must exercise tier restore");
        assert!(
            engine.last_connector_stats().fetched_tokens > 0,
            "tier restore activity must be staged inside the admitted turn"
        );
        assert!(state.kv_token_count > 0);

        turn.abort(
            &mut engine,
            target,
            &mut state,
            crate::pipeline::TurnAbortReason::ExecutionFailure,
        )?;
        assert!(state.tokens.is_empty());
        assert_eq!(state.kv_token_count, 0);
        assert_eq!(engine.kv_cache.len(target)?, 0);
        engine.sessions.insert(target, state);
        assert_eq!(engine.session_token_count(target)?, 0);
        assert_eq!(engine.session_token_count(sibling)?, sibling_len);
        assert_eq!(
            engine.last_connector_stats(),
            committed_connector_stats,
            "an aborted tier restore must not replace the last committed activity journal"
        );

        let mut retry = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.clone()));
        retry.options.max_new_tokens = 2;
        retry.options.temperature = 0.0;
        retry.options.stop_on_eos = false;
        let actual = engine.generate_in_session(target, retry.clone())?;
        let expected =
            Engine::from_dir(&fixture, crate::fixture_engine_config())?.generate(retry)?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(engine.session_token_count(sibling)?, sibling_len);
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn speculative_workspace_rows_follow_the_exact_runtime_plan() {
        let chain = ProcessorChain::new(crate::ProcessorAllocationScope::standalone(
            1024 * 1024 * 1024,
        ));
        let mut options = GenerateOptions {
            greedy: true,
            temperature: 0.0,
            speculative_mode: Some(SpeculativeMode::PromptLookup {
                ngram: 1,
                max_tokens: 4,
            }),
            ..GenerateOptions::default()
        };
        let plan = native_speculation_plan(&options, &chain).unwrap();
        assert_eq!(native_workspace_query_rows(1, Some(&plan), 8, None), 4);
        assert_eq!(native_workspace_query_rows(8, Some(&plan), 8, None), 8);

        options.num_speculative_tokens = Some(1024);
        let widened = native_speculation_plan(&options, &chain).unwrap();
        assert_eq!(widened.width, 1024);
        assert_eq!(native_workspace_query_rows(1, Some(&widened), 1, None), 1);
        assert_eq!(
            native_workspace_query_rows(1, Some(&widened), 8, Some(3)),
            2
        );
        let runtime_width = crate::native_speculative::verification_width(widened.width, 5, 3);
        assert_eq!(
            native_workspace_query_rows(1, Some(&widened), 5, Some(4)),
            1usize.max(runtime_width)
        );

        options.num_speculative_tokens = None;
        options.speculative_mode = Some(SpeculativeMode::Mtp(crate::config::MtpConfig {
            head_model: PathBuf::from("mtp.onnx"),
            target_hidden_output: "hidden".to_string(),
            embedding_weights: PathBuf::from("embedding.bin"),
            lm_head_weights: PathBuf::from("lm_head.bin"),
            vocab_size: 1,
            hidden_size: 1,
            kv_mode: onnx_genai_ort::MtpDraftKvMode::GrowCache,
            num_speculative_tokens: 3,
        }));
        let mtp = native_speculation_plan(&options, &chain).unwrap();
        assert_eq!(mtp.width, 4);
        assert_eq!(native_workspace_query_rows(1, Some(&mtp), 8, None), 4);

        assert_eq!(native_workspace_query_rows(3, None, 8, None), 3);
    }

    /// An engine whose package the interpreter drives, sharing one scheduler.
    ///
    /// `holds_decode_core()` is false here (no `session`, no `native_session`),
    /// so generation takes the no-decode-core branch #1723 introduced and #1900
    /// wired admission into. `budget_bytes` is the whole KV byte budget, which
    /// is what decides whether a request is admitted at all.
    ///
    /// This literal was written out three times across these tests before it
    /// was a helper; every field but the budget was identical in all three, and
    /// a fixture that is copied is a fixture that drifts.
    #[cfg(feature = "native-backend")]
    fn interpreted_engine_with_byte_budget(budget_bytes: u64) -> anyhow::Result<Engine> {
        interpreted_engine_inner(
            budget_bytes,
            crate::pipeline::generation::TestSessionShape::Stateless,
        )
    }

    /// The same fixture over a package that declares session-scoped state.
    ///
    /// `create_session` refuses a package that publishes tokens and declares no
    /// conversation, so a test that opens a session needs one that does. Kept
    /// as a separate constructor rather than a flag on every call site: the
    /// stateless fixture is the right one everywhere a session is not opened,
    /// and the two differ in exactly one declared property.
    #[cfg(feature = "native-backend")]
    fn interpreted_session_engine_with_byte_budget(budget_bytes: u64) -> anyhow::Result<Engine> {
        interpreted_engine_inner(
            budget_bytes,
            crate::pipeline::generation::TestSessionShape::LoopCarriedSession,
        )
    }

    /// An engine whose package carries its conversation as a prompt prefix,
    /// which is the only shape whose turns cost more than the request states.
    #[cfg(feature = "native-backend")]
    fn interpreted_conversation_engine_with_byte_budget(
        budget_bytes: u64,
    ) -> anyhow::Result<Engine> {
        interpreted_engine_inner(
            budget_bytes,
            crate::pipeline::generation::TestSessionShape::PromptPrefixConversation,
        )
    }

    #[cfg(feature = "native-backend")]
    fn interpreted_engine_inner(
        budget_bytes: u64,
        shape: crate::pipeline::generation::TestSessionShape,
    ) -> anyhow::Result<Engine> {
        let tokenizer_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/tokenizer.json")
            .canonicalize()?;
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?;
        let scheduler_config = onnx_genai_scheduler::SchedulerConfig {
            bytes_per_token: Some(10),
            ..onnx_genai_scheduler::SchedulerConfig::default()
        };
        let governor = EngineResourceGovernor::new(
            ResourceLimits::default(),
            false,
            ModelKvConfig::known(10, 1),
            0,
        )?;
        let mut engine = Engine {
            context_limit: None,
            #[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
            native_stream_test_gate: None,
            #[cfg(feature = "workflow-test-support")]
            workflow_selection_test_gate: None,
            session_fork_origin: SessionForkOrigin::new(),
            workflow: Box::new(match shape {
                crate::pipeline::generation::TestSessionShape::Stateless => {
                    crate::pipeline::generation::test_decoder_runtime()?
                }
                crate::pipeline::generation::TestSessionShape::LoopCarriedSession => {
                    crate::pipeline::generation::test_session_decoder_runtime()?
                }
                crate::pipeline::generation::TestSessionShape::PromptPrefixConversation => {
                    crate::pipeline::generation::test_conversation_decoder_runtime()?
                }
            }),
            workflow_sessions: HashMap::new(),
            workflow_session_ids: SharedSessionIds::new(),
            decode_backend: EngineDecodeBackend::Native,
            metadata: InferenceMetadata::default(),
            metadata_hints: MetadataHints::default(),
            kv_cache: PagedKvCache::new(1, 1),
            prefix_cache: PrefixCache::new(),
            kv_model: None,
            decode_path: ModelDecodePath::Generic,
            scheduler: Scheduler::with_byte_budget(
                scheduler_config,
                onnx_genai_scheduler::ByteBudget::new(budget_bytes),
            ),
            governor: Arc::new(governor),
            sessions: HashMap::new(),
            session: None,
            native_session: None,
            resident_decoder_state: Default::default(),
            #[cfg(feature = "native-backend")]
            native_adapters: None,
            weight_placement: None,
            memory_strategy_plan: MemoryStrategyPlan::unknown(0, None, "test engine fixture"),
            native_sessions: HashMap::new(),
            native_active_session: None,
            native_session_ids: SharedSessionIds::new(),
            native_access_counter: 0,
            native_default_session: None,
            native_max_sessions: 8,
            native_recurrent_prefix_stats: RecurrentPrefixCacheStats::default(),
            draft: None,
            ort_mtp: None,
            #[cfg(feature = "native-backend")]
            native_proposer: None,
            proposer_pool: Arc::new(std::sync::Mutex::new(
                crate::speculative::pool::ProposerPool::new(),
            )),
            #[cfg(feature = "native-backend")]
            sidecar_load_context: None,
            eagle3: None,
            tokenizer: Some(Arc::new(tokenizer)),
            fim_config: None,
            num_speculative_tokens: 1,
            speculative_mode: SpeculativeMode::None,
            last_speculative_stats: SpeculativeStats::default(),
            connector: ConnectorBridge::null(),
            _shared_memory_plan: None,
            #[cfg(feature = "native-backend")]
            external_kv_request: None,
            _prepared_model: None,
            _environment: None,
        };
        // This fixture's actual hosted workflow is ORT reference and owns no
        // Native components. Prove the mismatched Native claim is rejected,
        // then use its declared backend for scheduler acceptance/error tests.
        let error = engine.processor_allocation_scope().err().context(
            "a Native claim without loaded Native components must refuse processor allocation",
        )?;
        anyhow::ensure!(
            format!("{error:#}").contains("require loaded Native components"),
            "{error:#}"
        );
        engine.decode_backend = EngineDecodeBackend::Ort;
        Ok(engine)
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_generate_rejects_over_kv_byte_budget_before_backend_run() -> anyhow::Result<()> {
        let mut engine = interpreted_engine_with_byte_budget(10)?;
        // This refusal deliberately requests Native without loading a decoder:
        // the scheduler must reject before touching that unavailable provider.
        engine.decode_backend = EngineDecodeBackend::Native;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1]));
        request.options.max_new_tokens = 1;
        request.options.stop_on_eos = false;

        let mut admitted = false;
        let mut on_admitted = || admitted = true;
        let error = engine
            .generate_with_callbacks(request, Some(&mut on_admitted), None)
            .unwrap_err()
            .to_string();

        assert!(
            error.contains("scheduler admission failed: KV byte budget"),
            "{error}"
        );
        assert!(
            !error.contains("native decoder session is unavailable"),
            "native backend was touched before scheduler admission rejected: {error}"
        );
        assert!(!admitted, "refused requests must not signal admission");
        Ok(())
    }

    /// The reject direction for the fixture the test below accepts.
    ///
    /// That test needs a package declaring `scope: session` state, so it uses a
    /// fixture built to have some. A fixture that grants what it is meant to
    /// test is worth exactly nothing unless the ungranted case is shown to be
    /// refused, and both fixtures come from one builder differing in one flag —
    /// so this pins that the flag is what the refusal turns on.
    ///
    /// It is also the only unit test of the refusal itself. #1892 added the
    /// gate; how it was discovered to be load-bearing is that it silently broke
    /// a test written for something else, which is a slower way to find out.
    #[cfg(feature = "native-backend")]
    #[test]
    fn create_session_refuses_a_package_that_declares_no_conversation() -> anyhow::Result<()> {
        let mut engine = interpreted_engine_with_byte_budget(10)?;
        assert!(!engine.holds_decode_core());

        let error = engine
            .create_session()
            .expect_err("a package publishing tokens with no session state cannot hold a session");

        assert_eq!(
            crate::engine::package_execution_error(&error),
            Some(PackageExecutionError::NoSessionState),
            "the refusal must be the typed one a front end reads for its status code, \
             not prose that happens to say something similar: {error}"
        );
        Ok(())
    }

    /// The cold-call test above exercises `generate_interpreted`; a
    /// continuing workflow session reaches the exact same no-decode-core
    /// branch through [`Engine::generate_in_workflow_session`] instead (the
    /// path a server session-continuation route uses), and must be admitted
    /// through the identical scheduler mechanism rather than skip it because
    /// the request already names a session.
    #[cfg(feature = "native-backend")]
    #[test]
    fn native_generate_in_workflow_session_rejects_over_kv_byte_budget() -> anyhow::Result<()> {
        let mut engine = interpreted_session_engine_with_byte_budget(10)?;

        // No decode core: this engine's sessions are workflow sessions,
        // opened through the same public `create_session` a real caller
        // (e.g. a server session-continuation route) would use.
        assert!(!engine.holds_decode_core());
        let session_id = engine.create_session()?;

        let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest::new(
            GeneratePrompt::TokenIds(vec![1]),
        ));
        request.request.options.max_new_tokens = 1;
        request.request.options.stop_on_eos = false;

        let mut admitted = false;
        let mut on_admitted = || admitted = true;
        let error = engine
            .generate_in_workflow_session(session_id, request, Some(&mut on_admitted), None)
            .unwrap_err()
            .to_string();

        assert!(
            error.contains("scheduler admission failed: KV byte budget"),
            "{error}"
        );
        assert!(
            !error.contains("references unavailable value"),
            "a continuing session must be rejected at admission, not deep inside node \
             execution once an unbound loop value goes missing: {error}"
        );
        assert!(!admitted, "refused requests must not signal admission");
        Ok(())
    }

    /// A continuing turn is admitted for the conversation it carries, not just
    /// for the tokens the request states.
    ///
    /// `generate_with_pipeline_callbacks` reuses the session's own scheduler id
    /// when the request names a live workflow session, and mints a fresh one
    /// otherwise. That choice is not bookkeeping: it is the whole input to the
    /// carry lookup in `admit_interpreted_generate_request`, which adds
    /// `session_prepended_prompt_len` only when the id it was handed is a
    /// session it knows. Under a fresh id the carry silently reads 0 and turn N
    /// of a conversation is admitted as though it were turn 1 -- verbatim the
    /// under-reservation that function's own comment warns about, on exactly
    /// the turns that need the most.
    ///
    /// Nothing caught that. Making the reuse arm unreachable
    /// (`Some(id) if false && ...`) left the whole lib suite green, because the
    /// only other test reaching this branch asserts a *refusal* -- and a
    /// refusal arrives identically under a reused id and a fresh one.
    ///
    /// Both arms open a real session on one engine and differ **only** by
    /// whether that session has heard anything. Not "session vs no session":
    /// that would also change which branch runs, and a refusal could then be
    /// blamed on the path rather than on the prefix. Holding the path fixed is
    /// what makes the carried conversation the sole explanation for the
    /// difference between them.
    #[cfg(feature = "native-backend")]
    #[test]
    fn a_continuing_turn_is_admitted_for_the_conversation_it_carries() -> anyhow::Result<()> {
        // 10 B/token, so this budget holds 3 tokens. A turn stating 1 prompt
        // token and 1 new token needs 2 of them and fits. The same turn on a
        // session already holding 3 tokens needs 5 and cannot.
        let mut engine = interpreted_conversation_engine_with_byte_budget(30)?;
        assert!(!engine.holds_decode_core());

        let fresh = engine.create_session()?;
        let continuing = engine.create_session()?;
        engine
            .workflow
            .seed_session_conversation(&continuing.to_string(), &[7, 8, 9])?;

        // The seed has to be readable through the declaration the scheduler
        // reads, or both arms would cost the same and this test would be
        // pinning the budget rather than the carry.
        assert_eq!(
            engine
                .workflow
                .session_prepended_prompt_len(&continuing.to_string()),
            3,
            "the seeded conversation must be visible to the accounting under test"
        );
        assert_eq!(
            engine
                .workflow
                .session_prepended_prompt_len(&fresh.to_string()),
            0,
            "a session that has heard nothing carries nothing"
        );

        let mut wrong = Vec::new();
        for (label, session_id, refuse) in [
            ("a session that has heard nothing", fresh, false),
            ("a session holding 3 tokens", continuing, true),
        ] {
            let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest::new(
                GeneratePrompt::TokenIds(vec![1]),
            ));
            request.request.options.max_new_tokens = 1;
            request.request.options.stop_on_eos = false;

            let mut admitted = false;
            let mut on_admitted = || admitted = true;
            let error = engine
                .generate_in_workflow_session(session_id, request, Some(&mut on_admitted), None)
                .map(|_| String::from("<generation succeeded>"))
                .unwrap_or_else(|error| error.to_string());
            // The fixture's interpreted decoder cannot finish a generation, so
            // the admitted arm still returns `Err`. Matching the admission
            // refusal specifically is what keeps "was not refused" from being
            // satisfied by any other failure.
            let refused = error.contains("scheduler admission failed: KV byte budget");
            match (refuse, refused) {
                (true, false) => wrong.push(format!(
                    "{label}: a turn whose carried conversation exceeds the budget was \
                     admitted; got: {error}"
                )),
                (false, true) => wrong.push(format!(
                    "{label}: a turn the budget has room for was refused: {error}"
                )),
                _ => {}
            }
            if admitted == refuse {
                wrong.push(format!(
                    "{label}: on_admitted() {} the scheduler {} this turn; generation result: {error}",
                    if admitted {
                        "fired although"
                    } else {
                        "stayed silent although"
                    },
                    if refuse { "refused" } else { "admitted" }
                ));
            }
        }

        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        Ok(())
    }

    /// #2251: the carried prefix is charged from the map that holds it, not
    /// gated on a second map that merely agrees today.
    ///
    /// `admit_interpreted_generate_request` used to gate the carry on
    /// `workflow_sessions` (engine-side, keyed by `SessionId`) while reading
    /// its value from `workflow.worker.session_state` (pipeline-side, keyed by
    /// `(String, cell)`). `session_prepended_prompt_len` is already total --
    /// it returns 0 for a session it does not know -- so when the two maps
    /// agree the gate is redundant, and when they diverge it can only discard
    /// a real prefix and under-reserve. No input exists for which it helps.
    ///
    /// A redundant gate cannot be tested through the agreeing case, which is
    /// why deleting it left the rest of the suite green. This builds the
    /// divergence the gate purported to handle: a conversation still live in
    /// the pipeline while the engine map has forgotten it, which is what any
    /// future close/reset/eviction path that skips `forget_session` leaves
    /// behind. The failure mode is silent -- an admission that should have
    /// been a refusal -- so no existing assertion reaches it.
    ///
    /// Each arm gets its own engine. Sharing one would let the admitted arm's
    /// reservation, which `admit_*` takes and only `complete()` returns, pay
    /// for the other arm's refusal and let this pass with the carry ignored.
    #[cfg(feature = "native-backend")]
    #[test]
    fn a_carried_conversation_is_charged_even_when_the_engine_map_forgot_the_session()
    -> anyhow::Result<()> {
        let mut wrong = Vec::new();
        for (label, seed, refuse) in [
            ("a forgotten session that has heard nothing", &[][..], false),
            ("a forgotten session holding 3 tokens", &[7, 8, 9][..], true),
        ] {
            // 10 B/token, so this budget holds 3 tokens. A turn stating 1
            // prompt token and 1 new token needs 2 and fits; the same turn
            // carrying 3 earlier tokens needs 5 and cannot.
            let mut engine = interpreted_conversation_engine_with_byte_budget(30)?;
            let session_id = engine.create_session()?;
            if !seed.is_empty() {
                engine
                    .workflow
                    .seed_session_conversation(&session_id.to_string(), seed)?;
            }

            // The divergence itself. `create_session` is what put the id in the
            // engine-side map, so this genuinely removes it rather than being a
            // no-op -- asserted below, because a silently-failed removal would
            // send both arms down the agreeing path and pass while proving
            // nothing.
            assert!(
                engine.workflow_sessions.remove(&session_id).is_some(),
                "{label}: the engine-side map must have held the session for removing it to mean \
                 anything"
            );
            assert_eq!(
                engine
                    .workflow
                    .session_prepended_prompt_len(&session_id.to_string()),
                seed.len(),
                "{label}: the conversation must still be readable from the map the carry is read \
                 from, or this arm is not testing the carry"
            );

            let prompt = GeneratePrompt::TokenIds(vec![1]);
            let error = engine
                .admit_interpreted_generate_request(session_id, &prompt, 1)
                .map(|_| String::from("<admitted>"))
                .unwrap_or_else(|error| error.to_string());
            // Matching the budget refusal specifically keeps "was refused"
            // from being satisfied by an unrelated failure.
            let refused = error.contains("scheduler admission failed: KV byte budget");
            match (refuse, refused) {
                (true, false) => wrong.push(format!(
                    "{label}: the carried conversation was not charged, so a turn over budget was \
                     admitted; got: {error}"
                )),
                (false, true) => wrong.push(format!(
                    "{label}: a turn the budget has room for was refused: {error}"
                )),
                _ => {}
            }
        }

        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        Ok(())
    }

    /// The half of #1900 that a rejection test cannot reach: the reservation an
    /// admitted request takes is handed back when it finishes.
    ///
    /// Both tests above assert a *refusal*, and a refusal is equally consistent
    /// with an engine that admits nothing and with one that admits correctly
    /// but never releases. So `scheduler.complete()` on this path was not under
    /// test: deleting that one line left the whole 618-test lib suite green.
    ///
    /// The observable chosen here is the user-visible consequence rather than
    /// the internal counter. On a budget sized for exactly one request, a leak
    /// makes the *second* request fail admission -- the first never let go.
    /// A test that asserts "refused because over budget" and a test that
    /// asserts "not refused, because the previous request released" are
    /// falsified by opposite mutations, which is the point of having both.
    ///
    /// The fixture cannot complete a generation -- its interpreted decoder
    /// wants a KV value no component produces -- so neither call returns `Ok`.
    /// That is exactly the case the release has to survive: `complete()` runs
    /// on the error path too, and a request that admits and then fails must not
    /// strand its bytes.
    #[cfg(feature = "native-backend")]
    #[test]
    fn an_admitted_interpreted_request_releases_its_reservation_for_the_next_one()
    -> anyhow::Result<()> {
        // One prompt token plus one new token at 10 bytes each, and nothing to
        // spare: enough for a single request at a time, never for two at once.
        let mut engine = interpreted_engine_with_byte_budget(20)?;
        assert!(!engine.holds_decode_core());

        let mut refusals = Vec::new();
        let mut admissions = 0usize;
        for _ in 0..2 {
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1]));
            request.options.max_new_tokens = 1;
            request.options.stop_on_eos = false;
            let mut on_admitted = || admissions += 1;
            if let Err(error) =
                engine.generate_with_callbacks(request, Some(&mut on_admitted), None)
            {
                let error = error.to_string();
                if error.contains("scheduler admission failed") {
                    refusals.push(error);
                }
            }
        }

        assert!(
            refusals.is_empty(),
            "a request must not be refused for bytes an earlier finished request still holds: {}",
            refusals.join(" | ")
        );
        assert_eq!(
            admissions, 2,
            "the admission callback fires once per request the scheduler accepted"
        );
        assert_eq!(
            engine.scheduler.running_count(),
            0,
            "no sequence may still be running once every request has finished"
        );
        Ok(())
    }

    /// The accept direction for a tensor-bound request: it is admitted, and it
    /// signals admission exactly once.
    ///
    /// `on_admitted` carries two contracts at that call site. To the server it
    /// means "you may begin streaming": `run_generation`'s success arm never
    /// touches the admission sender (only its error arm does), so this callback
    /// is the *only* thing that ever resolves that oneshot with `Ok` on a
    /// request that succeeds. Drop the call and every successful tensor-bound
    /// request becomes a 500 at the awaiting end while the generation itself
    /// completes perfectly. To the engine it means "the scheduler admitted
    /// this".
    ///
    /// #1964 added this test when those two had come apart: the branch fired
    /// the callback without taking a reservation, so the engine contract was
    /// false and only the server one held. #1891 closed that, and the test is
    /// kept because it now pins *both* -- which is strictly more than it could
    /// pin before, and it is the only guard on the server-facing half.
    ///
    /// The asymmetry #1964 identified is why the obvious falsifier is still the
    /// wrong one. Asserting `!admitted` passes under the change that deletes
    /// the call, and therefore goes green exactly when serving breaks. This
    /// asserts the contract a mutation can actually violate.
    ///
    /// The budget is the load-bearing number: it must leave room, or the
    /// request is now refused and never reaches the callback at all. That is
    /// itself the discriminator between the two behaviours -- shrink it to `1`
    /// and this test passes on the pre-#1891 branch and fails after it, which
    /// is how the fix was verified rather than assumed. Its sibling
    /// [`a_bound_tensor_does_not_exempt_a_request_from_scheduler_admission`]
    /// owns the refuse direction.
    ///
    /// Limitation, stated rather than implied: this fixture's interpreted
    /// decoder cannot complete a generation, so what is pinned is that the
    /// branch signals admission, not that it does so on a run returning `Ok`.
    /// The signal is unconditional and precedes the work, so it is the same
    /// line either way -- but an end-to-end version needs a package the
    /// interpreter can finish, and that fixture does not exist yet.
    #[cfg(feature = "native-backend")]
    #[test]
    fn a_tensor_bound_request_signals_admission_exactly_once() -> anyhow::Result<()> {
        // Room for the request: after #1891 a tensor-bound request takes a real
        // reservation, so a budget that refuses it would never reach the
        // callback this test exists to pin.
        let mut engine = interpreted_engine_with_byte_budget(20)?;
        assert!(!engine.holds_decode_core());

        let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest::new(
            GeneratePrompt::TokenIds(vec![1]),
        ));
        request.request.options.max_new_tokens = 1;
        request.request.options.stop_on_eos = false;
        let request = request.with_input(
            "pixel_values",
            onnx_genai_model_io::Value::from_slice_i64(&[0], &[1])?,
        );

        // Assert the precondition rather than trusting the test's name: a
        // request that lost its inputs takes the prompt path instead, where a
        // different call site signals admission, and this test would then pass
        // for a reason that has nothing to do with binding tensors.
        assert!(
            !request.inputs.is_empty(),
            "this test is only about the branch a tensor-carrying request takes"
        );

        let mut admissions = 0usize;
        {
            let mut on_admitted = || admissions += 1;
            let _ = engine.generate_with_pipeline_callbacks(request, Some(&mut on_admitted), None);
        }

        assert_eq!(
            admissions, 1,
            "a tensor-bound request must signal admission exactly once: the server's \
             admission oneshot has no other resolver on a successful generation"
        );
        Ok(())
    }

    /// #1891's residual, and the one case none of the three tests above can
    /// reach: a request that binds a tensor.
    ///
    /// Every admission test written for #1900/#1904 sends a *prompt*, and
    /// `generate_with_pipeline_callbacks` splits on exactly that -- a request
    /// carrying inputs or component overrides is not prompt-only, takes the
    /// `!prompt_only` branch, and that branch fires `on_admitted()` and runs
    /// the workflow without ever consulting the scheduler. So the byte budget
    /// #1900 wired in is enforced for `generate("hello")` and not for the same
    /// engine, same budget, same prompt plus one bound tensor.
    ///
    /// The control is the point: both arms use one engine constructor and one
    /// budget, and differ only by the tensor. If the fixture simply failed for
    /// its own reasons, or the budget refused everything, both arms would read
    /// the same. They do not, and the arm that differs is the one that skipped
    /// admission.
    ///
    /// The second assertion is the one that cannot be satisfied by a symptom
    /// fix: `on_admitted()` firing when nothing admitted is a lie to whatever
    /// is on the other end of it -- for the server driver that callback is a
    /// oneshot that tells a waiting client "you are in", so it must not be sent
    /// by a path that made no such decision.
    #[cfg(feature = "native-backend")]
    #[test]
    fn a_bound_tensor_does_not_exempt_a_request_from_scheduler_admission() -> anyhow::Result<()> {
        // Same shape as `native_generate_rejects_over_kv_byte_budget_before_backend_run`:
        // one prompt token plus one new token at 10 bytes each needs 20, and
        // this engine has 10. Every arm below is over budget by construction.
        fn over_budget_request() -> crate::pipeline::PipelineGenerateRequest {
            let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest::new(
                GeneratePrompt::TokenIds(vec![1]),
            ));
            request.request.options.max_new_tokens = 1;
            request.request.options.stop_on_eos = false;
            request
        }

        // Both ways a request stops being prompt-only, because a fix that
        // admits bound tensors and forgets overrides leaves the same hole open
        // through the other door. The last arm is the other polarity: three
        // refusals are equally consistent with a path that admits correctly and
        // with one that refuses everything it cannot recognise, and only an arm
        // that must be *accepted* tells those apart.
        fn bound_tensor() -> anyhow::Result<onnx_genai_model_io::Value> {
            Ok(onnx_genai_model_io::Value::from_slice_i64(&[0], &[1])?)
        }
        let arms = vec![
            ("prompt-only (control)", 10u64, true, over_budget_request()),
            (
                "one bound tensor",
                10,
                true,
                over_budget_request().with_input("pixel_values", bound_tensor()?),
            ),
            (
                "one component override",
                10,
                true,
                over_budget_request().with_component_override("decoder", "decoder"),
            ),
            (
                "one bound tensor, inside budget",
                10_000,
                false,
                over_budget_request().with_input("pixel_values", bound_tensor()?),
            ),
        ];

        let mut wrong = Vec::new();
        for (label, budget, refuse, request) in arms {
            let mut engine = interpreted_engine_with_byte_budget(budget)?;
            assert!(!engine.holds_decode_core());
            let mut admitted = false;
            let mut on_admitted = || admitted = true;
            let error = engine
                .generate_with_pipeline_callbacks(request, Some(&mut on_admitted), None)
                .map(|_| String::from("<generation succeeded>"))
                .unwrap_or_else(|error| error.to_string());
            let refused = error.contains("scheduler admission failed: KV byte budget");
            match (refuse, refused) {
                (true, false) => wrong.push(format!(
                    "{label}: over-budget request was not refused at the door; got: {error}"
                )),
                (false, true) => wrong.push(format!(
                    "{label}: a request the budget has room for was refused: {error}"
                )),
                _ => {}
            }
            // The callback reports the decision the scheduler made, so it fires
            // exactly when the request was admitted -- never on a refusal, and
            // never on a path that reached the workflow without asking.
            if admitted == refuse {
                wrong.push(format!(
                    "{label}: on_admitted() {} the scheduler {} this request",
                    if admitted {
                        "fired although"
                    } else {
                        "stayed silent although"
                    },
                    if refuse { "refused" } else { "admitted" }
                ));
            }
        }

        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_backend_batching_capability_reports_single_sequence() -> anyhow::Result<()> {
        let tokenizer_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/tokenizer.json")
            .canonicalize()?;
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?;
        let governor = EngineResourceGovernor::new(
            ResourceLimits::default(),
            false,
            ModelKvConfig::known(10, 1),
            0,
        )?;
        // A native engine reports batch=1 even when the model's KV I/O shape
        // (here StaticCache, which batches under ORT) would otherwise support
        // batching: the cap is a property of the native decode path, not the
        // model. This is the honesty guarantee -- capability is not read off the
        // decode_path alone.
        let mut engine = Engine {
            context_limit: None,
            #[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
            native_stream_test_gate: None,
            #[cfg(feature = "workflow-test-support")]
            workflow_selection_test_gate: None,
            session_fork_origin: SessionForkOrigin::new(),
            workflow: Box::new(crate::pipeline::generation::test_decoder_runtime()?),
            workflow_sessions: HashMap::new(),
            workflow_session_ids: SharedSessionIds::new(),
            decode_backend: EngineDecodeBackend::Native,
            metadata: InferenceMetadata::default(),
            metadata_hints: MetadataHints::default(),
            kv_cache: PagedKvCache::new(1, 1),
            prefix_cache: PrefixCache::new(),
            kv_model: None,
            decode_path: ModelDecodePath::StaticCache { max_len: 16 },
            scheduler: Scheduler::with_byte_budget(
                onnx_genai_scheduler::SchedulerConfig::default(),
                onnx_genai_scheduler::ByteBudget::new(10),
            ),
            governor: Arc::new(governor),
            sessions: HashMap::new(),
            session: None,
            native_session: None,
            resident_decoder_state: Default::default(),
            #[cfg(feature = "native-backend")]
            native_adapters: None,
            weight_placement: None,
            memory_strategy_plan: MemoryStrategyPlan::unknown(0, None, "test engine fixture"),
            native_sessions: HashMap::new(),
            native_active_session: None,
            native_session_ids: SharedSessionIds::new(),
            native_access_counter: 0,
            native_default_session: None,
            native_max_sessions: 8,
            native_recurrent_prefix_stats: RecurrentPrefixCacheStats::default(),
            draft: None,
            ort_mtp: None,
            #[cfg(feature = "native-backend")]
            native_proposer: None,
            proposer_pool: Arc::new(std::sync::Mutex::new(
                crate::speculative::pool::ProposerPool::new(),
            )),
            #[cfg(feature = "native-backend")]
            sidecar_load_context: None,
            eagle3: None,
            tokenizer: Some(Arc::new(tokenizer)),
            fim_config: None,
            num_speculative_tokens: 1,
            speculative_mode: SpeculativeMode::None,
            last_speculative_stats: SpeculativeStats::default(),
            connector: ConnectorBridge::null(),
            _shared_memory_plan: None,
            #[cfg(feature = "native-backend")]
            external_kv_request: None,
            _prepared_model: None,
            _environment: None,
        };

        let capability = engine.batching_capability();
        assert_eq!(
            capability.max_concurrent_sequences(),
            Some(1),
            "native decode path pins batch to 1"
        );
        assert!(!capability.supports_batching());
        assert!(!capability.allows(2));
        assert_eq!(capability.effective_max_batch(4), 1);
        assert!(
            capability.reason().contains("native"),
            "reason must name the backend: {}",
            capability.reason()
        );
        // Tie the reported capability to reality: the native engine cannot
        // actually build a batched manager for more than one sequence.
        assert!(
            engine.continuous_batch_manager(2).is_err(),
            "native backend must not build a >1 continuous batch manager"
        );
        Ok(())
    }
}

/// Validated package end-of-generation roles, including the preferred end of turn.
#[derive(Clone)]
pub(crate) struct EndTokenPolicy {
    eos: Vec<TokenId>,
    eot: Option<TokenId>,
}
impl EndTokenPolicy {
    pub(crate) fn new(eos: Vec<TokenId>, eot: Option<TokenId>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            eot.is_none_or(|id| eos.contains(&id)),
            "eot_token_id must belong to the package eos_token_id set; declare its end-of-turn role in the stop set"
        );
        Ok(Self { eos, eot })
    }
}

/// Apply a model's end tokens to a request.
///
/// The one implementation, shared by the single-row path, the continuous batch
/// manager and static batching. Three copies of this is how a model stops
/// correctly on one route and runs past its end on another — which is
/// unobservable from the API and shows up as a serving-only bug.
pub(crate) fn apply_eos_policy(
    options: &mut GenerateOptions,
    policy: &EndTokenPolicy,
) -> anyhow::Result<()> {
    if let Some(id) = options.eos_token_id {
        if !options.eos_token_ids.contains(&id) {
            options.eos_token_ids.push(id);
        }
    } else if !options.eos_token_ids.is_empty() {
        options.eos_token_id = options.eos_token_ids.first().copied();
    } else {
        options.eos_token_ids.extend_from_slice(&policy.eos);
        options.eos_token_id = options.eos_token_ids.first().copied();
    }
    if let Some(id) = options.eot_token_id {
        anyhow::ensure!(
            options.eos_token_ids.contains(&id),
            "eot_token_id {id} is absent from the effective eos_token_id set; include it in the stop set or omit the override"
        );
    } else {
        options.eot_token_id = policy.eot.filter(|id| options.eos_token_ids.contains(id));
    }
    Ok(())
}

/// The legacy direct decode path cannot be selected.
///
/// There is no flag, mode, or constructor that reaches generation without a
/// declared workflow. That used to be a runtime guard on every decode entry
/// point; it is now a property of the type — [`Engine`] holds one
/// non-optional interpreter, and the loader refuses a package that declares no
/// workflow before an engine exists at all.
///
/// These cases pin the two halves that remain checkable: a package with no
/// workflow does not load, and every constructor presents the workflow the
/// package shipped.
#[cfg(test)]
mod canonical_refusal_tests {
    use crate::{Engine, EngineConfig};
    use std::path::PathBuf;

    fn decoder_package() -> PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm")
    }

    /// A package declaring no workflow is refused at load, naming the fix.
    ///
    /// This is what makes the missing-workflow state unreachable rather than
    /// merely guarded: nothing downstream has to check, because no engine with
    /// that state is ever constructed.
    #[test]
    fn a_package_without_a_workflow_does_not_load() -> anyhow::Result<()> {
        let staging = std::env::current_dir()?.join("target/no-workflow-package");
        let _ = std::fs::remove_dir_all(&staging);
        std::fs::create_dir_all(&staging)?;
        for name in ["model.onnx.textproto", "tokenizer.json"] {
            std::fs::copy(decoder_package().join(name), staging.join(name))?;
        }
        let Err(error) = Engine::from_dir(&staging, EngineConfig::default()) else {
            panic!("a package declaring no pipeline.workflow must not load");
        };
        let message = format!("{error:#}");
        assert!(
            message.contains("pipeline.workflow"),
            "the refusal must name the required workflow: {message}"
        );
        assert!(
            message.contains("inference_metadata.yaml")
                && message.contains("inference_metadata.json"),
            "the refusal must name the accepted metadata files: {message}"
        );
        std::fs::remove_dir_all(&staging)?;
        Ok(())
    }

    /// No public constructor skips the workflow.
    #[test]
    fn every_constructor_presents_the_declared_workflow() -> anyhow::Result<()> {
        for engine in [
            Engine::from_dir(&decoder_package(), crate::fixture_engine_config())?,
            Engine::from_dir_with_session_options(
                &decoder_package(),
                crate::fixture_engine_config(),
                onnx_genai_ort::SessionOptions::default(),
            )?,
        ] {
            let workflow = engine
                .package_workflow()
                .expect("a decoder package always presents its declared workflow");
            assert_eq!(
                onnx_genai_metadata::sole_decoder_component(workflow),
                Some(onnx_genai_metadata::decoder_workflow::DECODER_COMPONENT)
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod end_token_policy_tests {
    use super::*;
    #[test]
    fn preferred_end_of_turn_role_respects_request_eos_overrides() {
        let policy = EndTokenPolicy::new(vec![3, 4], Some(4)).unwrap();
        let mut defaults = GenerateOptions::default();
        apply_eos_policy(&mut defaults, &policy).unwrap();
        assert_eq!(defaults.eos_token_ids, [3, 4]);
        assert_eq!(defaults.eot_token_id, Some(4));
        let mut override_ = GenerateOptions {
            eos_token_id: Some(7),
            ..Default::default()
        };
        apply_eos_policy(&mut override_, &policy).unwrap();
        assert_eq!(override_.eos_token_ids, [7]);
        assert_eq!(override_.eot_token_id, None);
        override_.eot_token_id = Some(4);
        assert!(
            apply_eos_policy(&mut override_, &policy)
                .unwrap_err()
                .to_string()
                .contains("effective eos_token_id")
        );
        assert!(EndTokenPolicy::new(vec![3], Some(4)).is_err());
    }

    #[test]
    fn preserve_tool_protocol_markers_retains_single_token_special_markers_only() {
        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "<": 1,
                    "function=": 2,
                    ">": 3,
                    "<tool_call>": 10,
                    "</tool_call>": 11
                },
                "unk_token": "<unk>"
            },
            "pre_tokenizer": { "type": "Whitespace" },
            "added_tokens": [
                { "id": 10, "content": "<tool_call>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false },
                { "id": 11, "content": "</tool_call>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false }
            ]
        });
        let tokenizer = onnx_genai_model_io::Tokenizer::from_json_bytes(
            &serde_json::to_vec(&tokenizer_json).unwrap(),
            "test-tokenizer.json",
        )
        .unwrap();
        let mut preserved = std::collections::BTreeSet::new();
        preserve_tool_protocol_markers(
            &tokenizer,
            onnx_genai_metadata::ToolProtocol::TaggedFunctionXmlV1,
            &mut preserved,
        )
        .unwrap();
        assert!(
            preserved.contains(&10),
            "missing <tool_call>: {preserved:?}"
        );
        assert!(
            preserved.contains(&11),
            "missing </tool_call>: {preserved:?}"
        );
        assert!(
            !preserved.contains(&1) && !preserved.contains(&2),
            "multi-token markers must not pollute preserved_tokens: {preserved:?}"
        );
    }
}

fn preserve_tool_protocol_markers(
    tokenizer: &onnx_genai_model_io::Tokenizer,
    protocol: onnx_genai_metadata::ToolProtocol,
    preserved: &mut std::collections::BTreeSet<TokenId>,
) -> anyhow::Result<()> {
    for marker in protocol.syntax_markers() {
        let ids = tokenizer.encode_with_options(
            marker,
            onnx_genai_model_io::TokenizationOptions {
                add_special: false,
                parse_special: true,
            },
        )?;
        if let [id] = ids.as_slice()
            && tokenizer.decode_with_special_tokens(&[*id]).ok().as_deref() == Some(*marker)
        {
            preserved.insert(*id);
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "native-backend"))]
mod literal_rollback_tests {
    use super::*;
    mod fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_literal_decoder.rs"
        ));
    }
    #[test]
    fn native_literal_active_budget_failure_restores_kv_and_same_session_retry()
    -> anyhow::Result<()> {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        for (retained_run, short_source) in [(false, false), (false, true), (true, false)] {
            let root = tempfile::tempdir()?;
            let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
            if retained_run {
                fixture::invalid_group(root.path(), &fixtures, false);
            } else {
                fixture::build(root.path(), &fixtures, false);
            }
            let path = root.path().join("tokenizer.json");
            let mut tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
            if short_source {
                // Ensure the active failure is expansion, not the raw-input bound.
                let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
                assert_eq!(vocab.remove("@source@"), Some(serde_json::json!(22)));
                vocab.insert("a".into(), serde_json::json!(22));
                tokenizer["decoder"]["decoders"][2]["pattern"] = serde_json::json!({"String":"a"});
            }
            tokenizer["decoder"]["decoders"][2]["content"] = serde_json::json!("12345678");
            std::fs::write(path, serde_json::to_vec(&tokenizer)?)?;
            let config = EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            };
            let mut engine = Engine::from_dir(root.path(), config.clone())?;
            let session = engine.create_session()?;
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1]));
            request.options.max_new_tokens = if retained_run { 3 } else { 1 };
            request.options.greedy = true;
            request.options.temperature = 0.;
            request.options.stop_on_eos = false;
            request.options.max_constraint_bytes = 4096;
            if !retained_run {
                request
                    .options
                    .logit_bias
                    .insert(22, crate::logits::LogitBias::Add(1000.));
            }
            assert_eq!(
                engine.generate_in_session(session, request.clone())?.text,
                "12345678"
            );
            let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let length = engine.native_session.as_ref().unwrap().current_len();
            let tokens = engine.native_sessions[&session].tokens.clone();
            assert!(
                !before.host_contents().is_empty() || before.cpu_kv_snapshot().is_some(),
                "oracle must contain actual materialized Native KV"
            );
            let forwards = Arc::new(AtomicUsize::new(0));
            let observed = forwards.clone();
            let control = crate::GenerationControl::new().with_checkpoint(move |boundary| {
                if boundary == crate::GenerationBoundary::AfterDecoderForward {
                    observed.fetch_add(1, Ordering::SeqCst);
                }
                Ok(())
            });
            let mut visible = String::new();
            let mut callback = |token: crate::GenerateToken| {
                visible.push_str(&token.text);
                Ok(())
            };
            let mut failing = request.clone();
            failing.options.max_constraint_bytes = 7;
            let error = engine
                .generate_in_session_with_control_callbacks(
                    session,
                    failing,
                    control,
                    None,
                    Some(&mut callback),
                )
                .expect_err("active decoder expansion/run must exceed its explicit buffer");
            if retained_run || short_source {
                assert!(format!("{error:#}").contains("budget"), "{error:#}");
            } else {
                assert!(
                    error.is::<crate::byte_stream::ByteStreamBufferExceeded>(),
                    "raw input delta must retain its typed budget error: {error:#}"
                );
            }
            assert!(
                forwards.load(Ordering::SeqCst) > 0,
                "failure must follow real Native execution/KV advance"
            );
            assert!(
                visible.is_empty(),
                "failed transform must not publish a partial response"
            );
            let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(after.host_contents(), before.host_contents());
            assert_eq!(after.cpu_kv_snapshot(), before.cpu_kv_snapshot());
            drop(after); // The diagnostic copy owns new descriptor/payload backing.

            assert_eq!(
                engine.native_session.as_ref().unwrap().current_len(),
                length
            );
            assert_eq!(
                &(engine.native_sessions[&session].tokens)[..],
                &(tokens)[..]
            );
            assert_eq!(engine.scheduler.running_count(), 0);
            // Failed turns may retain bounded reusable native backing. The
            // contract is restored logical state, no partial publication, and
            // a healthy retry on this same session, not exact ledger equality.
            let recovered = engine.generate_in_session(session, request.clone())?;
            let mut fresh = Engine::from_dir(root.path(), config)?;
            let fresh_session = fresh.create_session()?;
            let expected = fresh.generate_in_session(fresh_session, request)?;
            assert_eq!(recovered.token_ids, expected.token_ids);
            assert_eq!(recovered.text, expected.text);
            assert_eq!(recovered.text, "12345678");
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod native_owner_pressure_tests {
    use super::*;
    fn engine(fixture: &str) -> anyhow::Result<Engine> {
        Engine::from_dir(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures")
                .join(fixture),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
        )
    }
    fn request(tokens: impl AsRef<[TokenId]>, count: usize) -> GenerateRequest {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens.as_ref().to_vec()));
        request.options.session_prompt_mode = crate::SessionPromptMode::Full;
        request.options.max_new_tokens = count;
        request.options.temperature = 0.0;
        request.options.stop_on_eos = false;
        request
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn owner_swap_undo_reinstalls_original_decoder() -> anyhow::Result<()> {
        let mut runtime = engine("tiny-native-engine")?;
        let previous = runtime.create_session()?;
        let target = runtime.create_session()?;
        runtime.generate_in_session(previous, request([1, 2], 1))?;
        let original = runtime
            .native_session
            .as_ref()
            .context("original decoder")?;
        let origin = original.physical_output_origin().clone();
        let length = original.current_len();
        let candidate = engine("tiny-native-engine")?
            .native_session
            .context("candidate decoder")?;
        let undo = CudaOwnerSwapUndo::publish(&mut runtime, previous, target, candidate);
        let mut turn = NativeDecoderTurnParticipant::admit(
            &mut runtime,
            NativeSessionTarget::Conversation(target),
            &[1],
        )?;
        assert!(!std::sync::Arc::ptr_eq(
            turn.output_authority.physical_origin(),
            &origin
        ));
        turn.cuda_owner_swap = Some(undo);
        turn.abort(
            &mut runtime,
            crate::pipeline::TurnAbortReason::ExecutionFailure,
        )?;
        let restored = runtime
            .native_session
            .as_ref()
            .context("restored decoder")?;
        assert!(std::sync::Arc::ptr_eq(
            restored.physical_output_origin(),
            &origin
        ));
        assert_eq!(restored.current_len(), length);
        assert_eq!(runtime.native_active_session, Some(previous));
        assert!(
            runtime.native_sessions[&previous]
                .parked_cuda_owner
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn ordinary_native_load_does_not_silently_select_replay_payload_policy() -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor;
        let engine = engine("tiny-native-engine")?;
        let target = engine
            .native_session
            .as_ref()
            .context("ordinary Native target")?;
        assert!(
            target
                .inference_session()
                .host_tensor_allocator()?
                .host_payload_funding()
                .is_none(),
            "ordinary existing allocation policy must not opt in merely because the backend is Native"
        );
        let memory = engine.governor.memory();
        let process = engine.governor.process_memory_manager();
        let before = (memory.used(Tier::Host), process.process_used(Tier::Host));
        let error = target.validate_historical_host_arena().expect_err("missing actual ordinary Host funding proof must refuse readiness, never mean unmanaged success");
        assert!(
            format!("{error:#}").contains("actual ordinary Host allocator funding proof"),
            "{error:#}"
        );
        assert_eq!(target.current_len(), 0);
        assert_eq!(
            (memory.used(Tier::Host), process.process_used(Tier::Host)),
            before
        );
        Ok(())
    }

    #[test]
    fn native_abort_restore_panic_attempts_proposer_undo_and_poisons_named_none()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor;
        for (poison_head, recovery_fault) in [
            (false, None),
            (true, None),
            (true, Some(false)),
            (true, Some(true)),
        ] {
            let (_fixture, mut engine) =
                crate::engine::native_proposer_state::seeded_native_mtp_test_engine()?;
            let id = engine.create_session()?;
            let mut plain = request([0, 1], 3);
            plain.options.speculative_mode = Some(crate::config::SpeculativeMode::None);
            engine.generate_in_session(id, plain)?;
            let tokens = engine.native_sessions[&id].tokens.clone();
            let generation = engine.native_sessions[&id].generation;
            let version = engine.native_sessions[&id].commit_version;
            let turn = NativeDecoderTurnParticipant::admit_reset(
                &mut engine,
                NativeSessionTarget::Conversation(id),
                &tokens,
            )?;
            assert!(
                matches!(&turn.baseline, NativeTurnBaseline::Complete { .. }),
                "failure must exercise actual owned complete target rollback after materialization"
            );
            let native = engine.native_session.as_mut().context("actual target")?;
            let cursor = native.current_len();
            drop(native.decode(&[0], cursor)?);
            native.panic_past_restores_for_test(2);
            match recovery_fault {
                None => {}
                Some(false) => native.fail_next_reset_for_test(),
                Some(true) => native.panic_next_reset_for_test(),
            }
            let model = engine
                .native_proposer
                .as_ref()
                .and_then(super::super::NativeProposerModel::as_mtp)
                .context("real separate MTP participant")?;
            let head = match &model.session {
                super::super::MtpHeadModel::Native(head) => head.clone(),
                _ => anyhow::bail!("cleanup regression needs actual Native head"),
            };
            if poison_head {
                head.poison_execution_state(
                    "intentional pre-existing proposer rollback refusal".into(),
                )?;
            }
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                turn.abort(
                    &mut engine,
                    crate::pipeline::TurnAbortReason::ExecutionFailure,
                )
            }));
            let error = match caught {
                Ok(Err(error)) => error,
                Ok(Ok(_)) => {
                    anyhow::bail!("actual owned target rollback panic was swallowed as success")
                }
                Err(_) => {
                    anyhow::bail!("target rollback panic bypassed other undo and logical poisoning")
                }
            };
            let detail = format!("{error:#}");
            assert!(
                detail.contains("injected native state restore panic after CPU KV writes"),
                "{detail}"
            );
            assert!(detail.contains("poisoned and detached"), "{detail}");
            if poison_head {
                assert!(
                    detail.contains("Native proposer rollback also failed"),
                    "persistent target panic must not skip the real separately failing proposer undo: {detail}"
                );
            }
            if let Some(panic) = recovery_fault {
                assert!(detail.contains("recovery also failed"), "{detail}");
                assert!(
                    detail.contains(if panic {
                        "injected native decoder reset panic"
                    } else {
                        "injected native decoder reset failure"
                    }),
                    "{detail}"
                );
            }
            drop(error);
            assert!(engine.native_sessions[&id].poison.is_some());
            assert_eq!(engine.native_active_session, None);
            assert_eq!(engine.native_sessions[&id].tokens, tokens);
            assert_eq!(engine.native_sessions[&id].generation, generation);
            assert_eq!(engine.native_sessions[&id].commit_version, version);
            let mut none = request(&tokens, 1);
            none.options.speculative_mode = Some(crate::config::SpeculativeMode::None);
            let rejected = engine.generate_in_session(id, none).unwrap_err();
            assert!(format!("{rejected:#}").contains("poison"), "{rejected:#}");
            drop(rejected);
            let memory = engine.governor.memory().clone();
            let process = engine.governor.process_memory_manager();
            drop((head, tokens, engine));
            assert_eq!(
                memory.used(Tier::Host),
                0,
                "irrecoverable cleanup must keep real owners until final drop, not fake-refund or globally trim them"
            );
            assert_eq!(process.process_used(Tier::Host), 0);
        }
        Ok(())
    }

    #[test]
    fn native_core_fork_advisory_kv_pressure_preserves_ordinary_switch_and_prepared_capsule()
    -> anyhow::Result<()> {
        for fixture in ["tiny-native-engine", "tiny-native-random-state"] {
            let mut engine = engine(fixture)?;
            let source = engine.create_session()?;
            let target = engine.create_session()?;
            engine.generate_in_session(source, request([0], 2))?;
            let tokens = engine.native_sessions[&source].tokens.clone();
            let position = SessionPosition::new(tokens.len());
            let plan = engine.prepare_session_fork(source, position)?;
            let version = engine.native_sessions[&source].commit_version;
            let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let required = engine
                .native_session
                .as_mut()
                .unwrap()
                .has_semantic_node_state()?;
            assert_eq!(required, fixture == "tiny-native-random-state");
            let memory = engine.governor.memory().clone();
            let pressure = super::super::native_session_snapshot::reserve(
                &memory,
                engine.governor.snapshot().host_ram.headroom,
            )?;
            let identity = crate::native_decode::NativeLogicalStateIdentity {
                session_id: target,
                generation: engine.native_sessions[&target].generation,
            };
            let switched = engine.retain_active_native_owner().and_then(|()| {
                engine.prepare_native_semantic_owner(
                    NativeSessionTarget::Conversation(target),
                    identity,
                )
            });
            if required {
                assert!(
                    format!("{:#}", switched.unwrap_err())
                        .contains("admit dormant Native owner state")
                );
                assert_eq!(engine.native_active_session, Some(source));
            } else {
                assert_eq!(switched?, Some(false));
                assert_eq!(engine.native_active_session, Some(target));
                assert!(engine.native_sessions[&source].retained_execution.is_none());
                assert!(
                    engine.prepare_session_fork(source, position).is_err(),
                    "an absent advisory capsule must not be replaced with replay during fork preparation"
                );
            }
            assert_eq!(engine.native_sessions[&source].commit_version, version);
            assert_eq!(
                engine.native_sessions[&source].tokens.as_slice(),
                tokens.as_slice()
            );
            drop(pressure);
            if required {
                let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
                assert_eq!(actual.host_contents(), baseline.host_contents());
                assert_eq!(actual.semantic_contents(), baseline.semantic_contents());
            }
            let child = engine.fork_session(plan)?;
            let expected = engine.generate_in_session(source, request(&tokens, 2))?;
            let actual = engine.generate_in_session(child, request(&tokens, 2))?;
            assert_eq!(actual.token_ids, expected.token_ids);
        }
        Ok(())
    }

    #[test]
    fn native_core_fork_required_owner_admission_failure_preserves_whole_request_boundary()
    -> anyhow::Result<()> {
        use crate::pipeline::StreamingGenerationControl;
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor;
        let original = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-random-state");
        let directory = tempfile::tempdir()?;
        for name in ["model.onnx.textproto", "tokenizer.json"] {
            std::fs::copy(original.join(name), directory.path().join(name))?;
        }
        let mut metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(
            original.join("inference_metadata.yaml"),
        )?)?;
        metadata["model"]["max_sequence_length"] = serde_yaml::Value::Number(1024.into());
        metadata["pipeline"]["workflow"]["inputs"]["package.sequence_capacity"]["default"] =
            serde_yaml::Value::Number(1024.into());
        std::fs::write(
            directory.path().join("inference_metadata.yaml"),
            serde_yaml::to_string(&metadata)?,
        )?;
        fn make_engine(path: &Path) -> anyhow::Result<Engine> {
            Engine::from_dir(
                path,
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    limits: ResourceLimits {
                        host_ram_limit: ResourceLimit::Bytes(1024 * 1024),
                        ..ResourceLimits::default()
                    },
                    ..EngineConfig::default()
                },
            )
        }
        for streaming in [false, true] {
            let mut engine = make_engine(directory.path())?;
            let mut reference = make_engine(directory.path())?;
            let source = engine.create_session()?;
            let target = engine.create_session()?;
            let reference_source = reference.create_session()?;
            let prompt = vec![0; 512];
            engine.generate_in_session(source, request(&prompt, 2))?;
            reference.generate_in_session(reference_source, request(&prompt, 2))?;
            let tokens = engine.native_sessions[&source].tokens.clone();
            let version = engine.native_sessions[&source].commit_version;
            let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let bytes = engine
                .native_session
                .as_mut()
                .unwrap()
                .snapshot_reservation_bytes()?;
            assert!(
                bytes > 1024,
                "fixture must make the dormant boundary larger than the next short request's undo"
            );
            let memory = engine.governor.memory().clone();
            let scope = engine.processor_allocation_scope()?;
            assert_eq!(
                scope.memory_governor().authority_id(Tier::Host),
                memory.authority_id(Tier::Host)
            );
            let host_before = engine.governor.snapshot().host_ram.used;
            let headroom = engine.governor.snapshot().host_ram.headroom;
            let blocker =
                super::super::native_session_snapshot::reserve(&memory, headroom - bytes / 2)?;
            let mut emissions = 0;
            let error = if streaming {
                engine
                    .generate_committed_stream_with_tool_policy_callbacks(
                        Some(target),
                        request([0], 1),
                        ToolCallPolicy::Disabled,
                        StreamingGenerationControl::new(),
                        None,
                        Some(&mut |_event| {
                            emissions += 1;
                            Ok(())
                        }),
                    )
                    .unwrap_err()
            } else {
                engine
                    .generate_in_session(target, request([0], 1))
                    .unwrap_err()
            };
            assert_eq!(
                emissions, 0,
                "denied owner admission must publish no tokens"
            );
            assert!(
                format!("{error:#}").contains("admit dormant Native owner state"),
                "reach the required dormant-owner admission, not an unrelated early quota: {error:#}"
            );
            drop(blocker);
            assert_eq!(
                engine.governor.snapshot().host_ram.used,
                host_before,
                "denied owner admission refunds its temporary Host ledger grants"
            );
            let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(
                actual.len(),
                baseline.len(),
                "a denied owner capture must not enter a cold abort that resets the previous source"
            );
            assert_eq!(actual.host_contents(), baseline.host_contents());
            assert_eq!(actual.semantic_contents(), baseline.semantic_contents());
            assert_eq!(engine.native_active_session, Some(source));
            assert_eq!(
                engine.native_sessions[&source].tokens.as_slice(),
                tokens.as_slice()
            );
            assert_eq!(engine.native_sessions[&source].commit_version, version);
            assert!(engine.native_sessions[&target].tokens.is_empty());
            let expected = reference.generate_in_session(reference_source, request(&tokens, 2))?;
            let actual = engine.generate_in_session(source, request(&tokens, 2))?;
            assert_eq!(actual.token_ids, expected.token_ids);
            engine.generate_in_session(target, request([0], 1))?;
            let continuation = engine.native_sessions[&source].tokens.clone();
            let expected =
                reference.generate_in_session(reference_source, request(&continuation, 2))?;
            let actual = engine.generate_in_session(source, request(&continuation, 2))?;
            assert_eq!(
                actual.token_ids, expected.token_ids,
                "owner admission retries with restored headroom and the source continues independently"
            );
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod channel_delivery_stager_tests {
    use super::*;
    fn text(
        scope: &crate::ProcessorAllocationScope,
        value: &str,
    ) -> anyhow::Result<crate::Utf8Text> {
        crate::Utf8Text::copy_from(scope.clone(), value, crate::ProcessorAllocationRole::Output)
    }
    fn result(scope: &crate::ProcessorAllocationScope) -> anyhow::Result<GenerateResult> {
        Ok(GenerateResult {
            channels: None,
            channel_fragments: Default::default(),
            timings: None,
            text: text(scope, "raw")?,
            preserved_tokens: Default::default(),
            token_ids: crate::TokenIds::copy_from(
                scope.clone(),
                &[4, 5],
                crate::ProcessorAllocationRole::Output,
            )?,
            text_fragments: Default::default(),
            finish_reason: crate::FinishReason::Length,
            tool_calls: Vec::new(),
            prefix_cache_hit_len: 0,
            retained_cache_tokens: 0,
            logprobs: None,
            budget_cap: None,
        })
    }
    #[test]
    fn channel_delivery_is_explicit_and_live_by_default() {
        let chain = crate::ProcessorChain::new(crate::ProcessorAllocationScope::standalone(4096));
        assert!(chain.channel_delivery() == crate::text_publication::ChannelDelivery::Live);
        let staged =
            chain.with_channel_delivery(crate::text_publication::ChannelDelivery::CommitOnly);
        assert!(staged.channel_delivery() == crate::text_publication::ChannelDelivery::CommitOnly);
    }
    fn stager() -> anyhow::Result<CommitOnlyTokenStager> {
        let mut staged = CommitOnlyTokenStager::new(2);
        for token_id in [4, 5] {
            staged.stage(crate::GenerateToken {
                channels: None,
                timings: None,
                logprob: None,
                token_id,
                text: Default::default(),
                finish_reason: None,
            })?;
        }
        Ok(staged)
    }
    #[test]
    fn commit_only_channel_rows_validate_atomically_and_flush_unicode_without_matching()
    -> anyhow::Result<()> {
        let scope = crate::ProcessorAllocationScope::standalone(4096);
        let mut result = result(&scope)?;
        let mut staged = stager()?;
        staged.prepare_channels(&result)?;
        assert!(staged.tokens.iter().all(|token| token.channels.is_none()));
        result.channels = Some(crate::ResponseChannels {
            content: text(&scope, "é新")?,
            reasoning: Default::default(),
            protocol: None,
        });
        result.channel_fragments =
            crate::ChannelTextFragments::produce(1, |_| Ok(crate::ResponseChannels::default()))?;
        assert!(staged.prepare_channels(&result).is_err());
        assert!(staged.tokens.iter().all(|token| token.channels.is_none()));
        result.channel_fragments = crate::ChannelTextFragments::produce(2, |i| {
            Ok(crate::ResponseChannels {
                content: text(&scope, if i == 0 { "" } else { "é新" })?,
                reasoning: Default::default(),
                protocol: None,
            })
        })?;
        staged.prepare_channels(&result)?;
        let mut seen = Vec::new();
        staged.flush(Some(&mut |token| {
            seen.push(token.channels.unwrap().content.as_str().to_owned());
            Ok(())
        }))?;
        assert_eq!(seen, ["", "é新"]);
        Ok(())
    }
    #[test]
    fn commit_only_channel_summary_error_does_not_replace_any_staged_rows() -> anyhow::Result<()> {
        let scope = crate::ProcessorAllocationScope::standalone(4096);
        let mut result = result(&scope)?;
        let mut staged = stager()?;
        result.channels = Some(crate::ResponseChannels::default());
        result.channel_fragments = crate::ChannelTextFragments::produce(2, |_| {
            Ok(crate::ResponseChannels {
                content: text(&scope, "unexpected")?,
                reasoning: Default::default(),
                protocol: None,
            })
        })?;
        assert!(staged.prepare_channels(&result).is_err());
        assert!(staged.tokens.iter().all(|token| token.channels.is_none()));
        result.channel_fragments =
            crate::ChannelTextFragments::produce(2, |_| Ok(Default::default()))?;
        staged.prepare_channels(&result)?;
        assert!(staged.tokens.iter().all(|token| {
            token
                .channels
                .as_ref()
                .is_some_and(|row| row.content.is_empty())
        }));
        Ok(())
    }
}

#[cfg(test)]
mod session_prompt_boundary_tests {
    use super::*;
    use crate::SessionPromptMode;

    #[test]
    fn append_never_guesses_from_a_matching_prefix() -> anyhow::Result<()> {
        assert_eq!(
            normalize_session_prompt(&[1, 2], vec![1, 2, 3], SessionPromptMode::Append)?,
            [1, 2, 1, 2, 3]
        );
        assert_eq!(
            normalize_session_prompt(&[1, 2], vec![3], SessionPromptMode::Append)?,
            [1, 2, 3]
        );
        assert_eq!(
            normalize_session_prompt(&[1, 2], vec![], SessionPromptMode::Append)?,
            [1, 2]
        );
        Ok(())
    }

    #[test]
    fn full_is_authoritative_even_for_a_divergent_shorter_prompt() -> anyhow::Result<()> {
        assert_eq!(
            normalize_session_prompt(&[1, 2, 3], vec![4], SessionPromptMode::Full)?,
            [4]
        );
        assert_eq!(
            normalize_session_prompt(&[1, 2], vec![1, 2], SessionPromptMode::Full)?,
            [1, 2]
        );
        assert_eq!(
            crate::GenerateOptions::default().session_prompt_mode,
            SessionPromptMode::Append
        );
        Ok(())
    }

    #[test]
    fn full_page_transfer_restores_sequence_metadata_before_retry() -> anyhow::Result<()> {
        let mut cache = PagedKvCache::new(4, 8);
        let original = cache.create_sequence();
        cache.append(original, 5)?;
        let backup = cache.fork(original, 5)?;
        assert_ne!(backup, original);
        let pages = cache.page_table.get_sequence(backup).unwrap().to_vec();
        cache.rewind_to(original, 2)?;
        restore_full_prompt_pages(&mut cache, original, backup)?;
        assert_eq!(cache.len(original)?, 5);
        assert_eq!(cache.page_table.sequence_start(original), Some(0));
        assert_eq!(cache.page_table.sequence_sink_len(original), Some(0));
        assert_eq!(cache.page_table.get_sequence(original).unwrap(), pages);
        assert!(cache.page_table.get_sequence(backup).is_none());
        cache.append(original, 1)?;
        assert_eq!(cache.len(original)?, 6);
        Ok(())
    }

    fn ort_kv_bytes(
        state: &DecodeState,
        cache: &PagedKvCache,
        seq: SessionId,
    ) -> anyhow::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        if state.has_runner() {
            let mut tensors = state.export_runner_kv()?;
            tensors.sort_by(|left, right| left.0.cmp(&right.0));
            anyhow::ensure!(
                !tensors.is_empty(),
                "ORT rollback fixture must expose actual runner KV"
            );
            for (name, tensor) in tensors {
                bytes.extend_from_slice(name.as_bytes());
                bytes.extend_from_slice(&tensor.to_raw_bytes()?);
            }
        } else {
            let materialized = cache.materialize_sequence(seq)?;
            anyhow::ensure!(
                !materialized.layers.is_empty(),
                "ORT rollback fixture must expose actual paged KV"
            );
            for layer in materialized.layers {
                for value in layer.key.into_iter().chain(layer.value) {
                    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                }
            }
        }
        anyhow::ensure!(!bytes.is_empty(), "ORT rollback fixture KV bytes are empty");
        Ok(bytes)
    }

    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_full_replacement_restores_target_and_draft_kv_bytes() -> anyhow::Result<()> {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for with_draft in [false, true] {
            let mut engine = Engine::from_dir(
                &root,
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Ort,
                    draft_model: with_draft.then(|| root.clone()),
                    num_speculative_tokens: 2,
                    ..Default::default()
                },
            )?;
            let session = engine.create_session()?;
            let request = |tokens: &[TokenId], mode| {
                let mut request =
                    GenerateRequest::new(crate::GeneratePrompt::TokenIds(tokens.to_vec()));
                request.options.session_prompt_mode = mode;
                request.options.max_new_tokens = 4;
                request.options.greedy = true;
                request.options.temperature = 0.;
                request.options.stop_on_eos = false;
                request
            };
            engine
                .generate_in_session(session, request(&[2, 4, 5, 6], SessionPromptMode::Append))?;
            for (replacement, cancel_turn) in [(&[2, 4][..], false), (&[2, 7, 8][..], true)] {
                let state = &engine.sessions[&session];
                let old_tokens = state.tokens.clone();
                let old_count = state.kv_token_count;
                let old_bytes = ort_kv_bytes(&state.decode_state, &engine.kv_cache, session)?;
                let old_draft = if with_draft {
                    let draft = state
                        .draft
                        .as_ref()
                        .context("actual draft session missing")?;
                    anyhow::ensure!(
                        draft.kv_token_count > 0,
                        "actual draft did not forward before rollback test"
                    );
                    Some((
                        draft.tokens.clone(),
                        draft.kv_token_count,
                        ort_kv_bytes(
                            &draft.decode_state,
                            &engine.draft.as_ref().unwrap().kv_cache,
                            draft.seq,
                        )?,
                    ))
                } else {
                    None
                };
                let control = crate::pipeline::GenerationControl::new();
                let cancel = control.clone();
                let reached = Arc::new(AtomicBool::new(false));
                let witness = reached.clone();
                let control = control.with_checkpoint(move |boundary| {
                    if boundary == crate::pipeline::GenerationBoundary::BeforeSemanticCommit {
                        witness.store(true, Ordering::SeqCst);
                        if cancel_turn {
                            assert!(cancel.cancel());
                        } else {
                            anyhow::bail!("injected Full replacement refusal after actual forward");
                        }
                    }
                    Ok(())
                });
                engine
                    .generate_in_session_with_control_callbacks(
                        session,
                        request(replacement, SessionPromptMode::Full),
                        control,
                        None,
                        None,
                    )
                    .expect_err("replacement must fail after actual forward");
                assert!(
                    reached.load(Ordering::SeqCst),
                    "must reach real precommit after forward"
                );
                let state = &engine.sessions[&session];
                assert_eq!(state.tokens, old_tokens);
                assert_eq!(state.kv_token_count, old_count);
                assert_eq!(
                    ort_kv_bytes(&state.decode_state, &engine.kv_cache, session)?,
                    old_bytes
                );
                if let Some((tokens, count, bytes)) = old_draft {
                    let draft = state.draft.as_ref().unwrap();
                    assert_eq!(draft.tokens, tokens);
                    assert_eq!(draft.kv_token_count, count);
                    assert_eq!(
                        ort_kv_bytes(
                            &draft.decode_state,
                            &engine.draft.as_ref().unwrap().kv_cache,
                            draft.seq
                        )?,
                        bytes
                    );
                }
                let fresh = engine.create_session()?;
                let mut full = old_tokens;
                full.push(9);
                let expected =
                    engine.generate_in_session(fresh, request(&full, SessionPromptMode::Full))?;
                let actual = engine
                    .generate_in_session(session, request(&[9], SessionPromptMode::Append))?;
                assert_eq!(
                    actual.token_ids, expected.token_ids,
                    "healthy continuation after restoring actual KV"
                );
                engine.close_session(fresh)?;
            }
        }
        Ok(())
    }
}
