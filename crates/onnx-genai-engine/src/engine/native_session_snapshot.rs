//! Complete owned Native captures and model-bound state files. Transport path
//! admission remains above the engine; opaque captures cannot cross engines.

use super::*;
use onnx_runtime_memory_api::Tier;
use onnx_runtime_memory_governor::{MemoryGovernor, MemoryLease};

/// Reusable exact checkpoint for one named Native session and reset epoch.
/// The immutable boundary is tied to its original physical decoder.
#[derive(Clone)]
pub struct NativeSessionCheckpoint {
    pub(super) origin: SessionForkOrigin,
    pub(super) source: SessionId,
    pub(super) epoch: u64,
    pub(super) revision: super::model::NativeSessionCommitVersion,
    pub(super) tokens: TokenIds,
    pub(super) boundary: NativeCheckpointBoundary,
    pub(super) ngram: Option<crate::speculative::ngram_checkpoint::CommittedNgramCheckpoint>,
}

#[derive(Clone)]
pub(super) enum NativeCheckpointBoundary {
    Host(super::model::NativeRetainedExecution),
    Cuda(std::rc::Rc<crate::native_decode::NativeCudaSessionBoundary>),
}

impl std::fmt::Debug for NativeSessionCheckpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeSessionCheckpoint")
            .field("source", &self.source)
            .field("epoch", &self.epoch)
            .field("revision", &self.revision)
            .field("position", &self.position())
            .field("materialized_tokens", &self.materialized_token_count())
            .finish_non_exhaustive()
    }
}

impl NativeSessionCheckpoint {
    /// Named session that owns this checkpoint.
    pub fn session_id(&self) -> SessionId {
        self.source
    }

    /// Committed logical position, including a pending sampled token if present.
    pub fn position(&self) -> SessionPosition {
        SessionPosition::new(self.tokens.len())
    }

    /// Number of tokens actually evaluated at this boundary.
    pub fn materialized_token_count(&self) -> usize {
        match &self.boundary {
            NativeCheckpointBoundary::Host(boundary) => boundary.snapshot().len(),
            NativeCheckpointBoundary::Cuda(boundary) => boundary.len(),
        }
    }
}

/// An owned committed Native session boundary, including live KV rows,
/// recurrent/convolution state, compressed-state cursors/carries, hidden
/// conditioning, and authoritative logical tokens. The physical cursor can lag
/// logical history by a selected token and is retained independently.
///
/// This is an engine-local capability, not a portable file format. Restore
/// consumes it and rejects a different engine instance or generation before
/// touching the destination. Capture and rollback copies are memory-admitted.
pub struct NativeSessionSnapshot {
    pub(super) origin: SessionForkOrigin,
    pub(super) source: SessionId,
    pub(super) tokens: TokenIds,
    pub(super) state: crate::native_decode::NativePastSnapshot,
    pub(super) proposer: super::native_proposer_state::NativeProposerState,
}

/// Logical history and executable cursor are independent in a saved file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeStateFileSummary {
    pub logical_tokens: usize,
    pub materialized_tokens: usize,
    pub bytes: u64,
}

/// A file was rejected before live decoder state publication. Resource errors
/// remain in the source chain so transports can distinguish overload from bad input.
#[derive(Debug, thiserror::Error)]
#[error("Native state file was rejected before publication: {0}")]
pub struct NativeStateFileReadError(String);

impl std::fmt::Debug for NativeSessionSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeSessionSnapshot")
            .field("source", &self.source)
            .field("logical_tokens", &self.tokens.len())
            .field("materialized_tokens", &self.state.len())
            .field("state_bytes", &self.state_bytes())
            .finish_non_exhaustive()
    }
}

impl NativeSessionSnapshot {
    pub fn source(&self) -> SessionId {
        self.source
    }

    pub fn logical_token_count(&self) -> usize {
        self.tokens.len()
    }

    pub fn materialized_token_count(&self) -> usize {
        self.state.len()
    }

    pub fn state_bytes(&self) -> anyhow::Result<u64> {
        self.state.retained_bytes()?.checked_add(self.proposer.bytes()?)
            .context("complete Native capture byte count overflow; reduce target/proposer state before capturing")
    }
}

#[cfg(test)]
type InstallationObserver = Box<dyn Fn(&'static str)>;
#[cfg(test)]
thread_local! {
    static INSTALLATION_OBSERVER: std::cell::RefCell<Option<InstallationObserver>> = const { std::cell::RefCell::new(None) };
}
#[cfg(test)]
pub(super) struct InstallationObserverGuard(std::marker::PhantomData<std::rc::Rc<()>>);
#[cfg(test)]
impl Drop for InstallationObserverGuard {
    fn drop(&mut self) {
        INSTALLATION_OBSERVER.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}
#[cfg(test)]
pub(super) fn observe_installation(
    callback: impl Fn(&'static str) + 'static,
) -> anyhow::Result<InstallationObserverGuard> {
    INSTALLATION_OBSERVER.with(|slot| {
        anyhow::ensure!(
            slot.borrow().is_none(),
            "Native installation observer is already active on this test thread"
        );
        *slot.borrow_mut() = Some(Box::new(callback));
        Ok(InstallationObserverGuard(std::marker::PhantomData))
    })
}
#[cfg(test)]
fn installation_phase(phase: &'static str) {
    INSTALLATION_OBSERVER.with(|slot| {
        if let Some(callback) = slot.borrow().as_ref() {
            callback(phase);
        }
    });
}

impl Engine {
    fn require_active_cuda_checkpoint_owner(&self, session: SessionId) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.native_active_session == Some(session),
            "cannot use a CUDA checkpoint for dormant session {session}: the shared decoder \
             can only restore into its original active physical generation; use a host-state \
             executor if the conversation must be switched out and restored exactly"
        );
        Ok(())
    }

    /// Capture the exact committed boundary of an active or retained dormant
    /// Native conversation. CUDA checkpoints require the active owner and
    /// fully allocated single-row bindings. Missing state is never replayed.
    pub fn checkpoint_native_session(
        &mut self,
        session: SessionId,
    ) -> anyhow::Result<NativeSessionCheckpoint> {
        self.require_native_snapshot_backend()?;
        anyhow::ensure!(
            self.native_default_session != Some(session),
            "cannot checkpoint the private Native default cache; create and use a named conversation"
        );
        let position = self.session_token_count(session)?;
        if self
            .native_session
            .as_ref()
            .is_some_and(|native| !native.supports_past_snapshots())
        {
            self.require_active_cuda_checkpoint_owner(session)?;
            anyhow::ensure!(
                self.native_proposer.is_none() && self.draft.is_none() && self.eagle3.is_none(),
                "cannot checkpoint CUDA session {session} with separately owned proposer state; disable the proposer or use a supported host checkpoint"
            );
            let logical = self
                .native_sessions
                .get(&session)
                .with_context(|| format!("CUDA checkpoint session {session} is missing"))?;
            require_healthy(session, logical)?;
            let native = self
                .native_session
                .as_mut()
                .expect("CUDA checkpoint decoder was admitted");
            let identity = crate::native_decode::NativeLogicalStateIdentity {
                session_id: session,
                generation: logical.generation,
            };
            anyhow::ensure!(
                native.current_len() <= position,
                "cannot checkpoint CUDA session {session}: the physical cursor exceeds its logical history; reset the session"
            );
            let boundary = native.capture_cuda_session_boundary(identity)?;
            return Ok(NativeSessionCheckpoint {
                origin: self.session_fork_origin,
                source: session,
                epoch: logical.generation,
                revision: logical.commit_version,
                tokens: logical.tokens.clone(),
                boundary: NativeCheckpointBoundary::Cuda(std::rc::Rc::new(boundary)),
                ngram: logical.ngram_checkpoint.clone(),
            });
        }
        Ok(self.plan_native_checkpoint(session, SessionPosition::new(position))?)
    }

    /// Restore on the original decoder and named session, without consuming
    /// the checkpoint. A successful restore invalidates pending fork plans,
    /// not other compatible checkpoints from the same reset epoch. CUDA
    /// requires the original session to remain active with unchanged binding
    /// capacity and matching conditioning; it does not copy through the host.
    pub fn restore_native_session_checkpoint(
        &mut self,
        checkpoint: &NativeSessionCheckpoint,
    ) -> anyhow::Result<()> {
        self.require_native_snapshot_backend()?;
        let target = checkpoint.source;
        anyhow::ensure!(
            checkpoint.origin == self.session_fork_origin,
            "cannot restore Native checkpoint for session {target}: it belongs to a different engine; restore on the original engine"
        );
        let logical = self.native_sessions.get(&target).with_context(|| {
            format!("cannot restore Native checkpoint: session {target} was closed or evicted; capture a new checkpoint on a live session")
        })?;
        require_healthy(target, logical)?;
        anyhow::ensure!(
            logical.generation == checkpoint.epoch,
            "cannot restore Native checkpoint for session {target}: reset epoch {} no longer matches {}; capture a new checkpoint after reset",
            checkpoint.epoch,
            logical.generation
        );
        let next_revision = self.next_native_commit_version(target)?;
        #[cfg(feature = "native-cuda")]
        if let NativeCheckpointBoundary::Cuda(boundary) = &checkpoint.boundary
            && logical.parked_cuda_owner.is_some()
        {
            let previous = self.native_active_session;
            anyhow::ensure!(
                previous.is_none_or(|id| self.native_sessions.contains_key(&id))
                    && (previous.is_none() || self.native_session.is_some()),
                "cannot resume CUDA checkpoint for session {target}: the outgoing physical owner is unavailable; reload the model"
            );
            let tokens = checkpoint.tokens.clone();
            let ngram = checkpoint.ngram.clone();
            let logical = self
                .native_sessions
                .get_mut(&target)
                .expect("validated session");
            let parked = logical
                .parked_cuda_owner
                .as_mut()
                .expect("validated parked owner");
            let identity = crate::native_decode::NativeLogicalStateIdentity {
                session_id: target,
                generation: checkpoint.epoch,
            };
            if let Err(error) = parked.restore_cuda_session_boundary(identity, boundary) {
                if parked.cuda_state_restore_poisoned() {
                    logical.poison = Some(format!("{error:#}"));
                }
                return Err(error.context(format!(
                    "restore parked CUDA checkpoint for session {target}"
                )));
            }
            let incoming = logical
                .parked_cuda_owner
                .take()
                .expect("restored parked decoder");
            let outgoing = self.native_session.replace(*incoming);
            if let Some(previous) = previous.filter(|&id| self.native_default_session != Some(id)) {
                self.native_sessions
                    .get_mut(&previous)
                    .expect("validated outgoing session")
                    .parked_cuda_owner = outgoing.map(Box::new);
            }
            let stamp = self.touch_native_session();
            let logical = self
                .native_sessions
                .get_mut(&target)
                .expect("validated session");
            logical.tokens = tokens;
            logical.ngram_checkpoint = ngram;
            logical.commit_version = next_revision;
            logical.last_access = stamp;
            self.native_active_session = Some(target);
            return Ok(());
        }
        if matches!(&checkpoint.boundary, NativeCheckpointBoundary::Cuda(_)) {
            self.require_active_cuda_checkpoint_owner(target)?;
        }
        let tokens = checkpoint.tokens.clone();
        let ngram = checkpoint.ngram.clone();
        let native = self.native_session.as_mut().context(
            "cannot restore Native checkpoint: the original decoder is unavailable; reload the model and capture a new checkpoint",
        )?;
        match &checkpoint.boundary {
            NativeCheckpointBoundary::Host(boundary) => {
                boundary.prepare_host_cut(native, tokens.len())?;
                native.validate_past_snapshot(boundary.snapshot())?;
                self.install_native_physical_boundary(target, boundary.proposer(), |native| {
                    boundary.restore_exact(native)
                })?;
            }
            NativeCheckpointBoundary::Cuda(boundary) => {
                let identity = crate::native_decode::NativeLogicalStateIdentity {
                    session_id: target,
                    generation: checkpoint.epoch,
                };
                if let Err(error) = native.restore_cuda_session_boundary(identity, boundary) {
                    if native.cuda_state_restore_poisoned() {
                        self.native_sessions
                            .get_mut(&target)
                            .expect("admitted checkpoint owner")
                            .poison = Some(format!("{error:#}"));
                        self.native_active_session = None;
                    }
                    return Err(
                        error.context(format!("restore CUDA checkpoint for session {target}"))
                    );
                }
            }
        }
        let stamp = self.touch_native_session();
        let logical = self
            .native_sessions
            .get_mut(&target)
            .expect("admitted checkpoint owner");
        logical.tokens = tokens;
        logical.retained_execution = None;
        logical.ngram_checkpoint = ngram;
        logical.commit_version = next_revision;
        logical.last_access = stamp;
        self.native_active_session = Some(target);
        Ok(())
    }

    /// Copy the committed executable state of the currently materialized
    /// Native conversation. Inactive histories cannot masquerade as KV state:
    /// generate in the conversation before capturing it. Device-owned
    /// state is rejected rather than copied implicitly to the host.
    ///
    /// This operation does not change history, access stamps, or decoder state.
    pub fn capture_native_session(
        &mut self,
        session: SessionId,
    ) -> anyhow::Result<NativeSessionSnapshot> {
        self.require_native_snapshot_backend()?;
        super::native_proposer_state::NativeProposerState::require_supported(
            self.native_proposer.as_ref(),
        )?;
        let logical = self.native_sessions.get(&session).with_context(|| {
            format!(
                "cannot capture native session {session}: session not found; create a session first"
            )
        })?;
        require_healthy(session, logical)?;
        anyhow::ensure!(
            self.native_active_session == Some(session),
            "cannot capture native session {session}: its executable state is not materialized; generate in this session before saving it"
        );
        let native = self.native_session.as_mut().context(
            "cannot capture native session: native decoder is unavailable; reload the model",
        )?;
        anyhow::ensure!(
            native.supports_past_snapshots(),
            "cannot capture native session {session}: state is device-owned; select a host-state executor or implement an explicit device snapshot participant"
        );
        anyhow::ensure!(
            native.current_len() <= logical.tokens.len(),
            "cannot capture native session {session}: physical cursor {} exceeds logical history {}; reset this session before saving it",
            native.current_len(),
            logical.tokens.len()
        );
        // Logical history is an immutable shared owner, not another payload copy.
        let bytes = native.snapshot_reservation_bytes()?;
        let lease = reserve(self.governor.memory(), bytes).with_context(|| {
            format!("reserve complete state capture for native session {session}")
        })?;
        let mut state = native.snapshot_past().with_context(|| {
            format!("capture complete executable state of native session {session}")
        })?;
        state.retain_snapshot_lease(lease);
        Ok(NativeSessionSnapshot {
            origin: self.session_fork_origin,
            source: session,
            tokens: logical.tokens.clone(),
            state,
            proposer: super::native_proposer_state::NativeProposerState::capture(
                self.native_proposer.as_ref(),
            )?,
        })
    }

    /// Install a complete saved boundary into an existing Native session.
    /// The source may have been reset, advanced, or closed since capture.
    /// All admission precedes writes, and an execution failure restores the
    /// previous physical state before returning. If that rollback also fails,
    /// affected logical generations are poisoned until explicitly reset.
    pub fn restore_native_session(
        &mut self,
        target: SessionId,
        snapshot: NativeSessionSnapshot,
    ) -> anyhow::Result<()> {
        self.require_native_snapshot_backend()?;
        anyhow::ensure!(
            snapshot.origin == self.session_fork_origin,
            "cannot restore native session {target}: snapshot belongs to a different engine instance or generation; capture state on the engine that owns the destination"
        );
        let logical = self.native_sessions.get(&target)
            .with_context(|| format!("cannot restore native session {target}: destination session not found; create the destination first"))?;
        require_healthy(target, logical)?;
        let next_revision = self.next_native_commit_version(target)?;
        self.install_native_physical_state(target, snapshot.state, snapshot.proposer)?;
        let stamp = self.native_access_counter.saturating_add(1);
        let logical = self
            .native_sessions
            .get_mut(&target)
            .expect("exclusive restore admission retains destination");
        logical.tokens = snapshot.tokens;
        logical.retained_execution = None;
        logical.ngram_checkpoint = None;
        logical.commit_version = next_revision;
        logical.last_access = stamp;
        self.native_access_counter = stamp;
        self.native_active_session = Some(target);
        // Host-only admission makes bind infallible: there is no device owner
        // registry to update. The public owner is committed only after writes.
        Ok(())
    }

    pub(super) fn install_native_physical_state(
        &mut self,
        target: SessionId,
        state: crate::native_decode::NativePastSnapshot,
        proposer: super::native_proposer_state::NativeProposerState,
    ) -> anyhow::Result<()> {
        self.install_native_physical_boundary(target, &proposer, move |native| {
            native.restore_owned_past_snapshot(state)
        })
    }

    fn install_native_physical_boundary(
        &mut self,
        target: SessionId,
        proposer: &super::native_proposer_state::NativeProposerState,
        install: impl FnOnce(&mut crate::native_decode::NativeDecodeSession) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        proposer.validate(self.native_proposer.as_ref())?;
        #[cfg(test)]
        installation_phase("before-proposer-undo-capture");
        let proposer_undo =
            super::native_proposer_state::NativeProposerState::capture_install_boundary(
                self.native_proposer.as_ref(),
            )?;
        #[cfg(test)]
        installation_phase("after-proposer-undo-capture");
        let previous_owner = self.native_active_session;
        let native = self.native_session.as_mut().context(
            "cannot restore native session: native decoder is unavailable; reload the model",
        )?;
        anyhow::ensure!(
            native.supports_past_snapshots(),
            "cannot restore native session {target}: state is device-owned; select the original host-state executor"
        );
        // Captures are opaque and engine-bound, so geometry and ports cannot
        // be supplied by a caller. Capacity only grows within this decoder.
        // Keep a full undo even when another conversation currently owns it.
        let retain_previous_owner = previous_owner.is_some_and(|id| id != target);
        if retain_previous_owner {
            anyhow::ensure!(
                previous_owner.is_some_and(|id| self.native_sessions.contains_key(&id)),
                "cannot retain the previous Native owner: its logical state is missing; reset or reload before restoring another conversation"
            );
        }
        let undo = if !retain_previous_owner
            && native.current_len() == 0
            && !native.has_semantic_node_state()?
        {
            None
        } else {
            let lease = reserve(
                self.governor.memory(),
                native.installation_undo_reservation_bytes()?,
            )
            .with_context(|| {
                format!("reserve rollback state before restoring native session {target}")
            })?;
            Some((
                native.snapshot_installation_undo().with_context(|| {
                    format!("reserve rollback state descriptors and capture the complete boundary before restoring native session {target}")
                })?,
                lease,
            ))
        };
        #[cfg(test)]
        installation_phase("after-target-undo-capture");
        if let Err(error) =
            install(native).and_then(|()| proposer.restore(self.native_proposer.as_ref()))
        {
            #[cfg(test)]
            installation_phase("installation-failed-before-rollback");
            let main_rollback = match undo {
                Some((state, lease)) => {
                    let result = native.restore_owned_past_snapshot(state);
                    // The private copied rows/codecs are consumed; preserve the
                    // original live funding and release their temporary quota.
                    drop(lease);
                    result
                }
                None => native.reset(),
            };
            #[cfg(test)]
            installation_phase("after-target-rollback");
            let proposer_rollback = proposer_undo.rollback(
                self.native_proposer.as_ref(),
                "Native state installation proposer rollback failed",
            );
            #[cfg(test)]
            installation_phase("after-proposer-rollback");
            let rollback = match (main_rollback, proposer_rollback) {
                (Ok(()), Ok(())) => Ok(()),
                (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
                (Err(main), Err(proposer)) => {
                    Err(main.context(format!("proposer rollback also failed: {proposer:#}")))
                }
            };
            if let Err(rollback) = rollback {
                let reason = format!(
                    "restore native session {target} failed: {error:#}; rollback also failed: {rollback:#}"
                );
                for id in [Some(target), self.native_active_session]
                    .into_iter()
                    .flatten()
                {
                    if let Some(state) = self.native_sessions.get_mut(&id) {
                        state.poison = Some(reason.clone());
                    }
                }
                self.native_active_session = None;
                return Err(error.context(format!("native state restore rollback failed: {rollback:#}; reset affected sessions or reload the model")));
            }
            return Err(error.context(format!("restore native session {target}; previous state was restored; retry with a fresh capture")));
        }
        // The already-admitted undo is the dormant owner's exact boundary on
        // success. Retain it rather than replaying its stochastic history later.
        if retain_previous_owner
            && let Some(previous) = previous_owner
            && let Some((snapshot, lease)) = undo
        {
            let previous = self
                .native_sessions
                .get_mut(&previous)
                .expect("exclusive restore admission retains the previous logical owner");
            previous.retained_execution = Some(super::model::NativeRetainedExecution::new(
                snapshot,
                proposer_undo,
                Some(lease),
                native.physical_output_origin().clone(),
            ));
        }
        Ok(())
    }

    /// Write a bounded, checksummed Native state file. The writer must be
    /// staged/atomically published by the transport; an I/O error can leave a
    /// partial output. Load with `native_state_files=Required` to enable identity.
    pub fn write_native_session_state(
        &mut self,
        session: SessionId,
        writer: &mut impl std::io::Write,
        mut limits: crate::native_decode::NativeStateFileLimits,
    ) -> anyhow::Result<NativeStateFileSummary> {
        self.require_native_snapshot_backend()?;
        self.require_native_file_participants()?;
        self
            .native_session
            .as_ref()
            .and_then(|s| s.state_identity)
            .context(
                "Native state files are disabled; reload with EngineConfig.native_state_files=Required",
            )?;
        if let Some(context) = self.effective_max_context(&GenerateOptions::default()) {
            limits.max_tokens = limits.max_tokens.min(context);
        }
        let capture = self.capture_native_session(session)?;
        let bytes = self.write_native_boundary(
            &capture.state,
            &capture.proposer,
            &capture.tokens,
            writer,
            limits,
        )?;
        Ok(NativeStateFileSummary {
            logical_tokens: capture.tokens.len(),
            materialized_tokens: capture.state.len(),
            bytes,
        })
    }

    /// Verify and restore a complete state file from the same model package,
    /// including across engine instances/restarts. Admission and checksum
    /// validation complete before the transactional restore touches live state.
    pub fn restore_native_session_state(
        &mut self,
        target: SessionId,
        reader: &mut impl std::io::Read,
        limits: crate::native_decode::NativeStateFileLimits,
    ) -> anyhow::Result<NativeStateFileSummary> {
        self.require_native_snapshot_backend()?;
        let logical = self.native_sessions.get(&target)
            .with_context(|| format!("cannot read state for native session {target}: destination not found; create it first"))?;
        require_healthy(target, logical)?;
        let decoded = self.read_native_file(reader, limits)?;
        let report = NativeStateFileSummary {
            logical_tokens: decoded.tokens.len(),
            materialized_tokens: decoded.state.len(),
            bytes: decoded.encoded_bytes,
        };
        let history = self.admit_native_token_history(
            self.processor_allocation_scope()?,
            &decoded.tokens,
            &[],
        )?;
        let pending_history = crate::generation_payload::PendingTokenIds::new(history.clone());
        self.restore_native_session(
            target,
            NativeSessionSnapshot {
                origin: self.session_fork_origin,
                source: target,
                tokens: history,
                state: decoded.state,
                proposer: decoded.proposer,
            },
        )?;
        decoded.publication.commit();
        drop(pending_history.publish());
        Ok(report)
    }

    pub(super) fn read_native_file(
        &self,
        reader: &mut impl std::io::Read,
        mut limits: crate::native_decode::NativeStateFileLimits,
    ) -> anyhow::Result<super::native_portable::DecodedNativeBoundary> {
        if let Some(context) = self.effective_max_context(&GenerateOptions::default()) {
            limits.max_tokens = limits.max_tokens.min(context);
        }
        self.read_complete_native_boundary(reader, limits)
            .map_err(|error| {
                let reason = error.to_string();
                error.context(NativeStateFileReadError(reason))
            })
    }

    pub(super) fn require_native_file_participants(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.draft.is_none() && self.eagle3.is_none(),
            "Native complete portable files require independently owned Native proposer codecs; reload the auxiliary graph through its Native participant instead of an ORT Draft/Eagle session"
        );
        super::native_proposer_state::NativeProposerState::require_portable_supported(
            self.native_proposer.as_ref(),
        )
    }

    pub(super) fn require_native_snapshot_backend(&self) -> anyhow::Result<()> {
        self.require_workflow_execution_admitted()?;
        anyhow::ensure!(
            self.holds_decode_core() && self.decode_backend == EngineDecodeBackend::Native,
            "complete native session capture/restore requires the Native decoder backend; load the model with backend=native"
        );
        Ok(())
    }
}

fn require_healthy(session: SessionId, state: &NativeSessionState) -> anyhow::Result<()> {
    anyhow::ensure!(
        state.poison.is_none(),
        "cannot snapshot/restore native session {session} generation {}: previous rollback failed: {}; reset this session or reload the model",
        state.generation,
        state.poison.as_deref().unwrap_or("")
    );
    Ok(())
}

pub(super) fn reserve(governor: &dyn MemoryGovernor, bytes: u64) -> anyhow::Result<MemoryLease> {
    MemoryGovernor::reserve(
        governor,
        Tier::Host,
        bytes,
        Holder::NativeSessionSnapshot.role(),
        Holder::NativeSessionSnapshot.id(),
    )
    .map_err(anyhow::Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "native-cuda")]
    #[test]
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires a CUDA device; enable gpu-tests to execute"
    )]
    fn parked_cuda_restore_fence_failure_quarantines_only_parked_owner() -> anyhow::Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-scalar-gqa");
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
                native_decode_batch: Some(1),
                ..EngineConfig::default()
            },
        )?;
        let parked = engine.create_session()?;
        let peer = engine.create_session()?;
        engine.generate_in_session(parked, request([0, 1], 4))?;
        let checkpoint = engine.checkpoint_native_session(parked)?;
        let checkpoint_len = engine.session_token_count(parked)?;
        let mut append = request([2], 2);
        append.options.session_prompt_mode = crate::SessionPromptMode::Append;
        engine.generate_in_session(parked, append)?;
        assert!(engine.session_token_count(parked)? > checkpoint_len);
        engine.generate_in_session(peer, request([2, 3], 4))?;
        let revision = engine.native_sessions[&parked].commit_version;
        let stamp = engine.native_sessions[&parked].last_access;
        let tokens = engine.native_sessions[&parked].tokens.clone();
        let peer_revision = engine.native_sessions[&peer].commit_version;
        let peer_before = engine
            .native_cuda_debug_stats()
            .context("active CUDA peer")?;

        for undo_fails in [false, true] {
            let error = {
                let _fault = crate::native_decode::fail_cuda_fixed_completion(undo_fails);
                engine
                    .restore_native_session_checkpoint(&checkpoint)
                    .expect_err("injected post-write commit fence failure must refuse restore")
            };
            let message = format!("{error:#}");
            assert!(
                message.contains("commit CUDA state restore: injected CUDA completion failure"),
                "{message}"
            );
            assert_eq!(
                message.contains("undo CUDA state restore: injected CUDA completion failure"),
                undo_fails,
                "{message}"
            );
            let state = &engine.native_sessions[&parked];
            assert_eq!(state.poison.is_some(), undo_fails);
            assert_eq!(state.commit_version, revision);
            assert_eq!(state.last_access, stamp);
            assert_eq!(state.tokens, tokens);
            assert_eq!(
                state
                    .parked_cuda_owner
                    .as_ref()
                    .context("parked decoder was not swapped")?
                    .cuda_state_restore_poisoned(),
                undo_fails
            );
            assert_eq!(engine.native_active_session, Some(peer));
            assert_eq!(engine.native_sessions[&peer].commit_version, peer_revision);
            let current = engine
                .native_cuda_debug_stats()
                .context("unchanged CUDA peer")?;
            assert_eq!(current.device_ptrs, peer_before.device_ptrs);
            assert_eq!(current.logical_len, peer_before.logical_len);
            assert_eq!(current.graph, peer_before.graph);
        }

        let retry = engine
            .restore_native_session_checkpoint(&checkpoint)
            .expect_err("the poisoned checkpoint owner must not be reused");
        assert!(
            format!("{retry:#}").contains("previous rollback failed"),
            "{retry:#}"
        );
        let retry = engine
            .generate_in_session(parked, request([0, 1], 1))
            .err()
            .expect("generation must not reuse a poisoned owner");
        assert!(format!("{retry:#}").contains("poison"), "{retry:#}");
        assert_eq!(engine.native_active_session, Some(peer));
        Ok(())
    }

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

    fn assert_same_physical(
        engine: &mut Engine,
        expected: &crate::native_decode::NativePastSnapshot,
    ) -> anyhow::Result<()> {
        let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual.host_contents(), expected.host_contents());
        assert_eq!(actual.cpu_kv_snapshot(), expected.cpu_kv_snapshot());
        Ok(())
    }

    #[test]
    fn cuda_checkpoint_admission_refuses_dormant_owner_without_clobbering_active_state()
    -> anyhow::Result<()> {
        // Exercise the same logical owner gate on a real Native engine without
        // pretending that the CPU executor supplies CUDA device state.
        let mut engine = engine("tiny-native-random-state")?;
        let source = engine.create_session()?;
        let sibling = engine.create_session()?;
        engine.generate_in_session(source, request([0], 3))?;
        engine.require_active_cuda_checkpoint_owner(source)?;
        engine.generate_in_session(sibling, request([0], 2))?;
        let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let source_revision = engine.native_sessions[&source].commit_version;
        let sibling_revision = engine.native_sessions[&sibling].commit_version;
        let access_counter = engine.native_access_counter;

        let error = engine
            .require_active_cuda_checkpoint_owner(source)
            .expect_err("dormant CUDA admission cannot reset or claim a different live owner");
        assert!(
            error
                .to_string()
                .contains(&format!("dormant session {source}"))
        );
        engine.require_active_cuda_checkpoint_owner(sibling)?;
        assert_eq!(engine.native_active_session, Some(sibling));
        assert_eq!(
            engine.native_sessions[&source].commit_version,
            source_revision
        );
        assert_eq!(
            engine.native_sessions[&sibling].commit_version,
            sibling_revision
        );
        assert_eq!(engine.native_access_counter, access_counter);
        assert_same_physical(&mut engine, &before)
    }

    #[test]
    fn native_session_position_truncates_live_history_without_restoring_saved_state()
    -> anyhow::Result<()> {
        let mut engine = engine("tiny-native-engine")?;
        let source = engine.create_session()?;
        assert_eq!(engine.session_position(source)?, SessionPosition::new(0));
        engine.generate_in_session(source, request([0, 0], 2))?;
        let saved_position = engine.session_position(source)?;
        let saved = engine.checkpoint_native_session(source)?;
        assert_eq!(saved_position, saved.position());

        engine.rewind_session_to(source, SessionPosition::new(1))?;
        let mut append = request([1], 3);
        append.options.session_prompt_mode = crate::SessionPromptMode::Append;
        engine.generate_in_session(source, append)?;
        let live_history = engine.native_sessions[&source].tokens.clone();
        assert!(live_history.len() > saved_position.get());

        engine.rewind_session_to(source, saved_position)?;
        assert_eq!(engine.session_position(source)?, saved_position);
        assert_eq!(
            engine.native_sessions[&source].tokens,
            live_history[..saved_position.get()]
        );
        assert_ne!(engine.native_sessions[&source].tokens, saved.tokens);

        engine.restore_native_session_checkpoint(&saved)?;
        assert_eq!(engine.session_position(source)?, saved_position);
        assert_eq!(engine.native_sessions[&source].tokens, saved.tokens);
        let NativeCheckpointBoundary::Host(boundary) = &saved.boundary else {
            panic!("CPU checkpoint fixture must own a host boundary");
        };
        assert_same_physical(&mut engine, boundary.snapshot())
    }

    #[test]
    fn native_session_checkpoint_reuses_active_and_dormant_exact_boundaries() -> anyhow::Result<()>
    {
        let mut engine = engine("tiny-native-random-state")?;
        let source = engine.create_session()?;
        let sibling = engine.create_session()?;
        engine.generate_in_session(source, request([0], 2))?;
        let active = engine.checkpoint_native_session(source)?;
        assert_eq!(active.session_id(), source);
        assert_eq!(
            active.materialized_token_count() + 1,
            active.position().get()
        );
        engine.generate_in_session(sibling, request([0], 3))?;
        let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let dormant = engine.checkpoint_native_session(source)?;
        assert_eq!(engine.native_active_session, Some(sibling));
        assert_same_physical(&mut engine, &before)?;
        let fork = engine.prepare_session_fork(source, dormant.position())?;
        let fork = engine.fork_session(fork)?;
        assert_eq!(engine.native_active_session, Some(sibling));
        let mut plan = Some(engine.prepare_session_fork(source, dormant.position())?);

        let continuation = request(active.tokens.clone(), 3);
        let fork_result = engine.generate_in_session(fork, continuation.clone())?;
        let NativeCheckpointBoundary::Host(active_boundary) = &active.boundary else {
            panic!("CPU checkpoint fixture must own a host boundary");
        };
        let mut expected = None;
        for checkpoint in [&dormant, &active, &dormant] {
            engine.restore_native_session_checkpoint(checkpoint)?;
            if let Some(plan) = plan.take() {
                assert!(matches!(
                    engine.fork_session(plan),
                    Err(crate::SessionForkError::StalePlan { .. })
                ));
            }
            assert_eq!(engine.native_sessions[&source].generation, active.epoch);
            assert_same_physical(&mut engine, active_boundary.snapshot())?;
            let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(
                actual.semantic_contents(),
                active_boundary.snapshot().semantic_contents()
            );
            let result = engine.generate_in_session(source, continuation.clone())?;
            assert_eq!(result.token_ids, fork_result.token_ids);
            assert_eq!(
                expected.get_or_insert_with(|| result.token_ids.clone()),
                &result.token_ids
            );
        }
        Ok(())
    }

    #[test]
    fn native_session_checkpoint_rejects_mismatched_host_cut_before_install() -> anyhow::Result<()>
    {
        let mut engine = engine("tiny-native-engine")?;
        let source = engine.create_session()?;
        let sibling = engine.create_session()?;
        engine.generate_in_session(source, request([0], 2))?;
        let checkpoint = engine.checkpoint_native_session(source)?;
        engine.generate_in_session(sibling, request([0], 5))?;
        let mut mismatched = checkpoint.clone();
        mismatched.tokens = engine.native_sessions[&sibling].tokens.clone();
        let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let revision = engine.native_sessions[&source].commit_version;
        engine.native_sessions.get_mut(&source).unwrap().tokens = mismatched.tokens.clone();
        let capture_error = engine
            .checkpoint_native_session(source)
            .expect_err("retained Host graph must identify the same cut at capture too");
        assert!(
            format!("{capture_error:#}").contains("at most one pending sampled token"),
            "{capture_error:#}"
        );
        engine.native_sessions.get_mut(&source).unwrap().tokens = checkpoint.tokens.clone();
        let error = engine
            .restore_native_session_checkpoint(&mismatched)
            .expect_err("saved Host graph must identify the same cut as its logical history");
        assert!(
            format!("{error:#}").contains("at most one pending sampled token"),
            "{error:#}"
        );
        assert_eq!(engine.native_active_session, Some(sibling));
        assert_eq!(engine.native_sessions[&source].commit_version, revision);
        assert_same_physical(&mut engine, &before)?;
        engine.restore_native_session_checkpoint(&checkpoint)?;
        Ok(())
    }

    #[test]
    fn native_session_checkpoint_refuses_foreign_reset_and_closed_owners_before_writes()
    -> anyhow::Result<()> {
        let mut source_engine = engine("tiny-native-random-state")?;
        let source = source_engine.create_session()?;
        source_engine.generate_in_session(source, request([0], 2))?;
        let saved = source_engine.checkpoint_native_session(source)?;
        let mut foreign = engine("tiny-native-random-state")?;
        let foreign_owner = foreign.create_session()?;
        foreign.generate_in_session(foreign_owner, request([0], 3))?;
        let before = foreign.native_session.as_mut().unwrap().snapshot_past()?;
        assert!(
            foreign
                .restore_native_session_checkpoint(&saved)
                .unwrap_err()
                .to_string()
                .contains("different engine")
        );
        assert_same_physical(&mut foreign, &before)?;

        source_engine.reset_session(source)?;
        let sibling = source_engine.create_session()?;
        source_engine.generate_in_session(sibling, request([0], 3))?;
        let before = source_engine
            .native_session
            .as_mut()
            .unwrap()
            .snapshot_past()?;
        assert!(
            source_engine
                .restore_native_session_checkpoint(&saved)
                .unwrap_err()
                .to_string()
                .contains("reset epoch")
        );
        source_engine.close_session(source)?;
        assert!(
            source_engine
                .restore_native_session_checkpoint(&saved)
                .unwrap_err()
                .to_string()
                .contains("closed or evicted")
        );
        assert_eq!(source_engine.native_active_session, Some(sibling));
        assert_same_physical(&mut source_engine, &before)?;
        let after = source_engine
            .native_session
            .as_mut()
            .unwrap()
            .snapshot_past()?;
        assert_eq!(after.semantic_contents(), before.semantic_contents());
        Ok(())
    }

    #[test]
    fn native_session_snapshot_roundtrip_restores_real_state_and_pending_token()
    -> anyhow::Result<()> {
        let mut hidden_verified = false;
        for fixture in [
            "tiny-native-engine",
            "tiny-native-scalar-gqa",
            "tiny-mtp-full",
        ] {
            let mut engine = engine(fixture)?;
            let source = engine.create_session()?;
            engine.generate_in_session(source, request(vec![0], 3))?;
            let original = engine.native_sessions[&source].tokens.clone();
            let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let hidden = engine
                .native_session
                .as_ref()
                .unwrap()
                .primary_conditioning()
                .map(<[f32]>::to_vec);
            hidden_verified |= hidden.is_some();
            let capture = engine.capture_native_session(source)?;
            assert_eq!(capture.source(), source);
            assert_eq!(capture.logical_token_count(), original.len());
            assert_eq!(capture.materialized_token_count(), baseline.len());
            assert!(
                capture.materialized_token_count() < capture.logical_token_count(),
                "sampled final token must remain pending across restore"
            );
            assert!(capture.state_bytes()? > 0);
            let continuation = request(original.clone(), 3);
            let expected = engine.generate_in_session(source, continuation.clone())?;
            let target = engine.create_session()?;
            engine.restore_native_session(target, capture)?;
            assert_same_physical(&mut engine, &baseline)?;
            assert_eq!(
                engine
                    .native_session
                    .as_ref()
                    .unwrap()
                    .primary_conditioning(),
                hidden.as_deref()
            );
            assert_eq!(
                &(engine.native_sessions[&target].tokens)[..],
                &(original)[..]
            );
            assert_eq!(engine.native_active_session, Some(target));
            assert_eq!(engine.native_sessions[&target].generation, 1);
            assert_eq!(
                engine.generate_in_session(target, continuation)?.token_ids,
                expected.token_ids
            );
            // Source and destination do not alias mutable state.
            assert_eq!(
                engine.native_sessions[&source].tokens.len(),
                original.len() + 3
            );
            engine.reset_session(target)?;
            assert_eq!(
                engine.native_sessions[&source].tokens.len(),
                original.len() + 3
            );
        }
        assert!(
            hidden_verified,
            "roundtrip fixtures must exercise retained hidden conditioning"
        );
        Ok(())
    }

    #[test]
    fn native_session_snapshot_roundtrip_restores_recurrent_participants() -> anyhow::Result<()> {
        let mut engine = super::super::tests::native_prefix_snapshot_test_engine()?;
        let source = engine.create_session()?;
        engine.generate_in_session(source, request(vec![1, 2, 3], 2))?;
        assert!(
            engine
                .native_session
                .as_ref()
                .unwrap()
                .has_recurrent_state()
        );
        let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let tokens = engine.native_sessions[&source].tokens.clone();
        let checkpoint = engine.checkpoint_native_session(source)?;
        let capture = engine.capture_native_session(source)?;
        let expected = engine.generate_in_session(source, request(tokens.clone(), 2))?;
        engine.restore_native_session(source, capture)?;
        assert_same_physical(&mut engine, &baseline)?;
        assert_eq!(&(engine.native_sessions[&source].tokens)[..], &(tokens)[..]);
        let sibling = engine.create_session()?;
        engine.generate_in_session(sibling, request([1, 2, 3], 1))?;
        engine.restore_native_session_checkpoint(&checkpoint)?;
        assert_same_physical(&mut engine, &baseline)?;
        let actual = engine.generate_in_session(source, request(tokens, 2))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        Ok(())
    }

    #[test]
    fn native_session_snapshot_restores_compressed_cursors_and_partial_carries()
    -> anyhow::Result<()> {
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-deepseek-v4-csa");
        let directory = tempfile::tempdir()?;
        for name in ["inference_metadata.yaml", "model.onnx.textproto"] {
            std::fs::copy(source.join(name), directory.path().join(name))?;
        }
        let metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(
            source.join("inference_metadata.yaml"),
        )?)?;
        let count = metadata["package"]["tokenizer"]["vocab_size"]
            .as_u64()
            .context("compressed fixture vocabulary size")?;
        let vocabulary: serde_json::Map<String, serde_json::Value> = (0..count)
            .map(|id| (format!("t{id}"), serde_json::json!(id)))
            .collect();
        std::fs::write(
            directory.path().join("tokenizer.json"),
            serde_json::to_vec(
                &serde_json::json!({"version":"1.0", "truncation":null, "padding":null,
                "added_tokens":[], "normalizer":null, "pre_tokenizer":{"type":"Whitespace"},
                "post_processor":null, "decoder":null,
                "model":{"type":"WordLevel", "vocab":vocabulary, "unk_token":"t0"}}),
            )?,
        )?;
        let mut engine = Engine::from_dir(
            directory.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
        )?;
        let session = engine.create_session()?;
        engine.generate_in_session(session, request(vec![1, 2, 3, 4, 5, 6, 7], 1))?;
        assert!(
            !engine
                .native_session
                .as_ref()
                .unwrap()
                .compressed_record_state()?
                .is_empty()
        );
        let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let tokens = engine.native_sessions[&session].tokens.clone();
        let capture = engine.capture_native_session(session)?;
        let expected = engine
            .generate_in_session(session, request(tokens.clone(), 3))?
            .token_ids;
        engine.restore_native_session(session, capture)?;
        assert_same_physical(&mut engine, &baseline)?;
        assert_eq!(
            &(engine.native_sessions[&session].tokens)[..],
            &(tokens)[..]
        );
        assert_eq!(
            engine
                .generate_in_session(session, request(tokens, 3))?
                .token_ids,
            expected
        );
        Ok(())
    }

    #[test]
    fn native_session_snapshot_memory_denial_is_nonmutating() -> anyhow::Result<()> {
        let mut engine = engine("tiny-native-engine")?;
        let source = engine.create_session()?;
        engine.generate_in_session(source, request(vec![0], 3))?;
        let memory = engine.governor.memory().clone();
        let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let tokens = engine.native_sessions[&source].tokens.clone();
        let stamp = engine.native_access_counter;
        let guard = reserve(&memory, engine.governor.snapshot().host_ram.headroom)?;
        let error = engine.capture_native_session(source).unwrap_err();
        assert!(format!("{error:#}").contains("reserve complete state capture"));
        assert_eq!(&(engine.native_sessions[&source].tokens)[..], &(tokens)[..]);
        assert_eq!(engine.native_access_counter, stamp);
        drop(guard);
        // The diagnostic snapshot is itself a newly admitted copy. Release
        // intentional pressure before the unchanged exact-byte oracle.
        assert_same_physical(&mut engine, &baseline)?;
        let capture = engine.capture_native_session(source)?;
        let guard = reserve(&memory, engine.governor.snapshot().host_ram.headroom)?;
        let error = engine.restore_native_session(source, capture).unwrap_err();
        assert!(format!("{error:#}").contains("reserve rollback state"));
        assert_eq!(&(engine.native_sessions[&source].tokens)[..], &(tokens)[..]);
        assert_eq!(engine.native_access_counter, stamp);
        drop(guard);
        // The diagnostic snapshot is itself a newly admitted copy. Release
        // intentional pressure before the unchanged exact-byte oracle.
        assert_same_physical(&mut engine, &baseline)?;
        Ok(())
    }

    #[test]
    fn native_session_snapshot_survives_source_reset_and_close() -> anyhow::Result<()> {
        let mut engine = engine("tiny-native-engine")?;
        let source = engine.create_session()?;
        engine.generate_in_session(source, request(vec![0], 2))?;
        let capture = engine.capture_native_session(source)?;
        let tokens = engine.native_sessions[&source].tokens.clone();
        engine.reset_session(source)?;
        engine.close_session(source)?;
        let target = engine.create_session()?;
        engine.restore_native_session(target, capture)?;
        assert_eq!(&(engine.native_sessions[&target].tokens)[..], &(tokens)[..]);
        engine.generate_in_session(target, request(tokens, 2))?;
        Ok(())
    }

    #[test]
    fn native_session_snapshot_rejects_inactive_missing_and_foreign_before_mutation()
    -> anyhow::Result<()> {
        let mut a = engine("tiny-native-engine")?;
        let mut b = engine("tiny-native-engine")?;
        let source = a.create_session()?;
        let target = b.create_session()?;
        assert_eq!(source, target, "exercise colliding public session IDs");
        let inactive = a.capture_native_session(source).unwrap_err();
        assert!(inactive.to_string().contains("generate in this session"));
        a.generate_in_session(source, request(vec![0], 2))?;
        b.generate_in_session(target, request(vec![1], 3))?;
        let before = b.native_session.as_mut().unwrap().snapshot_past()?;
        let tokens = b.native_sessions[&target].tokens.clone();
        let stamp = b.native_access_counter;
        let error = b
            .restore_native_session(target, a.capture_native_session(source)?)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("different engine instance or generation")
        );
        assert_same_physical(&mut b, &before)?;
        assert_eq!(&(b.native_sessions[&target].tokens)[..], &(tokens)[..]);
        assert_eq!(b.native_access_counter, stamp);
        a.advance_session_fork_generation_for_test();
        // A snapshot becomes stale when the engine ownership generation changes.
        let old = a.capture_native_session(source)?;
        a.advance_session_fork_generation_for_test();
        assert!(
            a.restore_native_session(source, old)
                .unwrap_err()
                .to_string()
                .contains("different engine instance or generation")
        );
        b.close_session(target)?;
        assert!(
            b.capture_native_session(target)
                .unwrap_err()
                .to_string()
                .contains("session not found")
        );
        Ok(())
    }

    #[test]
    fn native_session_snapshot_lease_accounts_capture_and_releases_on_drop() -> anyhow::Result<()> {
        let mut engine = engine("tiny-native-engine")?;
        let source = engine.create_session()?;
        engine.generate_in_session(source, request(vec![0], 3))?;
        let used = || MemoryGovernor::used(engine.governor.memory(), Tier::Host);
        let before = used();
        let stamp = engine.native_access_counter;
        let capture = engine.capture_native_session(source)?;
        assert!(
            std::ptr::eq(
                capture.tokens.as_slice().as_ptr(),
                engine.native_sessions[&source].tokens.as_slice().as_ptr()
            ),
            "snapshot must share the funded logical-history owner without copying"
        );
        assert_eq!(
            MemoryGovernor::used(engine.governor.memory(), Tier::Host) - before,
            capture.state_bytes()?
        );
        assert_eq!(engine.native_access_counter, stamp);
        drop(capture);
        assert_eq!(
            MemoryGovernor::used(engine.governor.memory(), Tier::Host),
            before
        );
        Ok(())
    }

    #[test]
    fn native_session_snapshot_restore_failure_rolls_back_other_live_owner() -> anyhow::Result<()> {
        let mut engine = engine("tiny-native-scalar-gqa")?;
        let source = engine.create_session()?;
        engine.generate_in_session(source, request(vec![0], 2))?;
        let capture = engine.capture_native_session(source)?;
        let target = engine.create_session()?;
        engine.generate_in_session(target, request(vec![1], 4))?;
        let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let tokens = engine.native_sessions[&target].tokens.clone();
        let generation = engine.native_sessions[&target].generation;
        let stamp = engine.native_access_counter;
        let inactive = engine.create_session()?;
        engine
            .native_session
            .as_mut()
            .unwrap()
            .fail_past_restores_for_test(1);
        let error = engine
            .restore_native_session(inactive, capture)
            .unwrap_err();
        assert!(format!("{error:#}").contains("after CPU KV writes"));
        assert_same_physical(&mut engine, &before)?;
        assert_eq!(engine.native_active_session, Some(target));
        assert_eq!(&(engine.native_sessions[&target].tokens)[..], &(tokens)[..]);
        assert_eq!(engine.native_sessions[&target].generation, generation);
        assert_eq!(
            engine.native_access_counter,
            stamp + 1,
            "only create_session touched access"
        );
        assert!(engine.native_sessions[&inactive].tokens.is_empty());
        assert_eq!(engine.native_sessions[&inactive].generation, 1);
        engine.generate_in_session(target, request(tokens, 1))?;
        Ok(())
    }

    #[test]
    fn native_session_snapshot_failed_undo_poisons_only_affected_sessions() -> anyhow::Result<()> {
        let mut engine = engine("tiny-native-scalar-gqa")?;
        let source = engine.create_session()?;
        engine.generate_in_session(source, request(vec![0], 2))?;
        let checkpoint = engine.checkpoint_native_session(source)?;
        let capture = engine.capture_native_session(source)?;
        let target = engine.create_session()?;
        engine.generate_in_session(target, request(vec![1], 4))?;
        engine
            .native_session
            .as_mut()
            .unwrap()
            .fail_past_restores_for_test(2);
        let error = engine.restore_native_session(source, capture).unwrap_err();
        assert!(format!("{error:#}").contains("rollback failed"));
        assert_eq!(engine.native_active_session, None);
        assert!(
            engine
                .restore_native_session_checkpoint(&checkpoint)
                .unwrap_err()
                .to_string()
                .contains("previous rollback failed")
        );
        for session in [source, target] {
            assert!(engine.native_sessions[&session].poison.is_some());
            assert!(
                engine
                    .generate_in_session(session, request(vec![0], 1))
                    .is_err()
            );
            engine.reset_session(session)?;
            assert!(engine.native_sessions[&session].poison.is_none());
        }
        engine.generate_in_session(source, request(vec![0], 1))?;
        Ok(())
    }
}
