use crate::engine::runtime::*;
use crate::engine::*;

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
pub(crate) enum NativeBufferedExecution {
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
    pub(crate) fn prepare_history(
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
pub(crate) struct PreparedNativeBufferedExecution {
    output: PreparedNativeBufferedOutput,
    history: crate::TokenIds,
}
#[cfg(feature = "native-backend")]
impl PreparedNativeBufferedExecution {
    pub(crate) fn complete(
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
    pub(crate) cuda_owner_swap: Option<CudaOwnerSwapUndo>,
    pub(crate) output_authority: NativeTurnOutputAuthority,
    turn: crate::pipeline::TurnTransaction,
    session_id: SessionId,
    pub(crate) identity: crate::native_decode::NativeLogicalStateIdentity,
    pub(crate) baseline: NativeTurnBaseline,
    node_undo: Option<(
        Vec<crate::native_decode::NativeNodeState>,
        nxrt_memory_governor::MemoryLease,
    )>,
    proposer_undo: Option<crate::engine::native_proposer_state::NativeProposerState>,
    speculative_stats: SpeculativeStats,
    connector_stats: ConnectorStats,
}

#[cfg(feature = "native-cuda")]
pub(crate) struct CudaOwnerSwapUndo {
    pub(crate) previous: SessionId,
}

#[cfg(feature = "native-cuda")]
impl CudaOwnerSwapUndo {
    pub(crate) fn publish(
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
pub(crate) enum NativeSessionTarget {
    /// An implementation cache for a stateless request, not a named conversation.
    CachedRequest(SessionId),
    Conversation(SessionId),
}

#[cfg(feature = "native-backend")]
impl NativeSessionTarget {
    pub(crate) fn id(&self) -> SessionId {
        match self {
            Self::CachedRequest(id) | Self::Conversation(id) => *id,
        }
    }
}

#[cfg(feature = "native-backend")]
pub(crate) struct NativePreparedSessionPrompt {
    pub(crate) prefix: crate::decode_loop::PreparedPrompt,
    pub(crate) semantic_snapshot: Option<(Vec<TokenId>, Arc<NativePrefixSnapshot>)>,
}

#[cfg(feature = "native-backend")]
pub(crate) fn native_semantic_prefix_key(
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
pub(crate) enum NativeTurnBaseline {
    Empty,
    Resident {
        candidate: crate::native_decode::resident::ResidentCandidate,
        length: usize,
        restore_cursor: Option<usize>,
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
        _lease: nxrt_memory_governor::MemoryLease,
    },
}

#[cfg(feature = "native-backend")]
impl NativeTurnBaseline {
    pub(crate) fn resident_restore_cursor(&self) -> Option<usize> {
        match self {
            Self::Resident { restore_cursor, .. } => *restore_cursor,
            _ => None,
        }
    }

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
pub(crate) enum NativeTurnPreparation {
    ResolvePromptPrefix,
    AppendPrefill,
    ResetPhysicalState,
}

#[cfg(feature = "native-backend")]
impl NativeDecoderTurnParticipant {
    pub(crate) fn output_authority(&self) -> &NativeTurnOutputAuthority {
        &self.output_authority
    }

    pub(crate) fn retain_exact_cpu_baseline(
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

    pub(crate) fn admit(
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

    pub(crate) fn admit_reset(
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

    pub(crate) fn admit_preparing(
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
            let transient = matches!(target, NativeSessionTarget::CachedRequest(_))
                && native.supports_resident_stateless();
            anyhow::ensure!(
                engine.native_proposer.is_none()
                    && (transient
                        || matches!(target, NativeSessionTarget::Conversation(_))
                            && matches!(preparation, NativeTurnPreparation::ResolvePromptPrefix)
                            && (owner == Some(session_id) || (owner.is_none() && length == 0))),
                "trusted Device decoder only supports one named, append-only conversation without speculation; reload the model to change physical owners"
            );
            let tokens = engine.native_sessions[&session_id].tokens.as_slice();
            anyhow::ensure!(
                transient
                    || (length < prompt.len() && tokens.get(..length) == prompt.get(..length)),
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
                    candidate: if transient {
                        crate::native_decode::resident::ResidentState::default().begin()
                    } else {
                        engine.resident_decoder_state.begin()
                    },
                    length: if transient { 0 } else { length },
                    restore_cursor: transient.then_some(length),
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
                    || crate::engine::native_proposer_state::NativeProposerState::requires_owner_retention(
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
                let lease = nxrt_memory_governor::MemoryGovernor::reserve(
                    engine.governor.memory(),
                    nxrt_memory_api::Tier::Host,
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
                let lease = nxrt_memory_governor::MemoryGovernor::reserve(
                    engine.governor.memory(),
                    nxrt_memory_api::Tier::Host,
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
            crate::engine::native_proposer_state::NativeProposerState::capture(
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
        if let NativeTurnBaseline::Resident {
            length,
            restore_cursor,
            ..
        } = &self.baseline
        {
            let decoder = engine
                .native_session
                .as_mut()
                .context("trusted Device decoder disappeared during abort; reload the model")?;
            decoder.current_len = restore_cursor.unwrap_or(*length);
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
