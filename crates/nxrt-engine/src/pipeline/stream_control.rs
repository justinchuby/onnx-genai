//! Cancellation and commit authority for a response with multiple atomic quanta.
//! This owns no decoder state: the caller must commit or restore its physical
//! participants before resolving a gate. An abandoned gate closes the response.

use super::{GenerationBoundary, GenerationCancelled, GenerationControl};
use std::sync::{Arc, Mutex, MutexGuard};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamingQuantumId(u64);
impl StreamingQuantumId {
    pub fn get(self) -> u64 {
        self.0
    }
}
impl std::fmt::Display for StreamingQuantumId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(formatter)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum StreamingControlError {
    #[error(
        "cannot convert a generation control with {owners} existing handles to streaming; convert the unique control before cloning cancellation handles"
    )]
    SharedControl { owners: usize },
    #[error(
        "generation control is already a streaming handle; retain its existing streaming authority"
    )]
    AlreadyStreaming,
    #[error(
        "cannot convert generation control from lifecycle state {state} to streaming; create the streaming authority before semantic commit"
    )]
    SourceAlreadyCommitting { state: u8 },
    #[error(
        "streaming quantum {quantum} is still executing or committing; resolve it before starting another quantum or completing the response"
    )]
    QuantumInFlight { quantum: StreamingQuantumId },
    #[error(
        "streaming response has already completed; do not start another quantum or publish a second terminal result"
    )]
    ResponseCompleted,
    #[error(
        "streaming quantum identity range is exhausted; finish this response before starting a new one"
    )]
    QuantumIdExhausted,
    #[error(
        "a streaming host cannot commit the whole request through GenerationControl; use its unique StreamingQuantum::begin_commit gate"
    )]
    WholeResponseCommitUnavailable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Ready,
    Executing(StreamingQuantumId),
    Committing(StreamingQuantumId),
    Completed,
}
#[derive(Debug)]
struct State {
    phase: Phase,
    cancelled: bool,
    next_id: u64,
    committed: u64,
}
#[derive(Clone, Debug)]
pub(super) struct StreamingControlHandle(Arc<Mutex<State>>);
impl StreamingControlHandle {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
    pub(super) fn cancel(&self) -> bool {
        let mut state = self.state();
        if state.phase == Phase::Completed || state.cancelled {
            return false;
        }
        // Even a quantum that already won commit must not erase cancellation:
        // it can finish, but a subsequent quantum cannot start.
        state.cancelled = true;
        true
    }
    pub(super) fn resolved_observation(&self) -> Option<bool> {
        let state = self.state();
        match state.phase {
            Phase::Committing(_) | Phase::Completed => Some(false),
            _ if state.cancelled => Some(true),
            _ => None,
        }
    }
    pub(super) fn delivery_cancelled(&self) -> bool {
        self.state().cancelled
    }
    pub(super) fn execution_cancelled(&self) -> bool {
        let state = self.state();
        state.cancelled && !matches!(state.phase, Phase::Committing(_) | Phase::Completed)
    }
    fn abandon(&self, id: StreamingQuantumId) {
        let mut state = self.state();
        if matches!(state.phase, Phase::Executing(current) | Phase::Committing(current) if current == id)
        {
            // Dropping a gate must never authorize continuing after an unknown
            // physical outcome. Pre-allocation denial should precede admission.
            state.cancelled = true;
            state.phase = Phase::Ready;
        }
    }
}

#[derive(Clone, Debug)]
pub struct StreamingGenerationControl {
    control: GenerationControl,
    shared: StreamingControlHandle,
}
impl StreamingGenerationControl {
    pub fn new() -> Self {
        GenerationControl::new()
            .into_streaming()
            .expect("a fresh generation control is exclusively owned and active")
    }
    pub(super) fn from_generation_control(
        mut control: GenerationControl,
    ) -> Result<Self, StreamingControlError> {
        if control.streaming.is_some() {
            return Err(StreamingControlError::AlreadyStreaming);
        }
        let owners = Arc::strong_count(&control.state);
        if owners != 1 {
            return Err(StreamingControlError::SharedControl { owners });
        }
        let initial = control.state.load(std::sync::atomic::Ordering::Acquire);
        if !matches!(
            initial,
            super::GENERATION_ACTIVE | super::GENERATION_CANCELLED
        ) {
            return Err(StreamingControlError::SourceAlreadyCommitting { state: initial });
        }
        let shared = StreamingControlHandle(Arc::new(Mutex::new(State {
            phase: Phase::Ready,
            cancelled: initial == super::GENERATION_CANCELLED,
            next_id: 0,
            committed: 0,
        })));
        control.streaming = Some(shared.clone());
        Ok(Self { control, shared })
    }
    /// All clones of this typed bridge cancel through the same quantum state.
    /// It retains the original checkpoints, prompt observer and external probe.
    /// It cannot be used for a whole-response semantic commit.
    pub fn generation_control(&self) -> &GenerationControl {
        &self.control
    }
    pub fn cancel(&self) -> bool {
        self.shared.cancel()
    }
    pub fn is_cancelled(&self) -> bool {
        self.shared.state().cancelled
    }
    pub fn begin_quantum(&self) -> anyhow::Result<StreamingQuantum> {
        self.control.check(GenerationBoundary::BeforeWorkflowNode)?;
        let mut state = self.shared.state();
        if state.cancelled {
            return Err(GenerationCancelled {
                boundary: GenerationBoundary::BeforeWorkflowNode,
            }
            .into());
        }
        match state.phase {
            Phase::Ready => {}
            Phase::Completed => return Err(StreamingControlError::ResponseCompleted.into()),
            Phase::Executing(quantum) | Phase::Committing(quantum) => {
                return Err(StreamingControlError::QuantumInFlight { quantum }.into());
            }
        }
        let id = StreamingQuantumId(state.next_id);
        state.next_id = state
            .next_id
            .checked_add(1)
            .ok_or(StreamingControlError::QuantumIdExhausted)?;
        state.phase = Phase::Executing(id);
        Ok(StreamingQuantum {
            authority: self.clone(),
            id,
            resolved: false,
        })
    }
    /// Complete the response once, only between resolved quanta. The returned
    /// non-cloneable proof authorizes one successful terminal publication.
    pub fn finish_response(&self) -> anyhow::Result<CompletedStreamingResponse> {
        self.control
            .check(GenerationBoundary::BeforeSemanticCommit)?;
        let mut state = self.shared.state();
        if state.cancelled {
            return Err(GenerationCancelled {
                boundary: GenerationBoundary::BeforeSemanticCommit,
            }
            .into());
        }
        match state.phase {
            Phase::Ready => {
                state.phase = Phase::Completed;
                Ok(CompletedStreamingResponse {
                    committed_quanta: state.committed,
                    authority: self.shared.clone(),
                })
            }
            Phase::Completed => Err(StreamingControlError::ResponseCompleted.into()),
            Phase::Executing(quantum) | Phase::Committing(quantum) => {
                Err(StreamingControlError::QuantumInFlight { quantum }.into())
            }
        }
    }
}
impl Default for StreamingGenerationControl {
    fn default() -> Self {
        Self::new()
    }
}

/// Unique executing quantum. Dropping it closes the response without a commit.
#[derive(Debug)]
pub struct StreamingQuantum {
    authority: StreamingGenerationControl,
    id: StreamingQuantumId,
    resolved: bool,
}
impl StreamingQuantum {
    pub fn id(&self) -> StreamingQuantumId {
        self.id
    }
    pub fn belongs_to(&self, authority: &StreamingGenerationControl) -> bool {
        Arc::ptr_eq(&self.authority.shared.0, &authority.shared.0)
    }
    pub fn generation_control(&self) -> &GenerationControl {
        self.authority.generation_control()
    }
    /// Consume the executing gate to linearize against request cancellation.
    /// No physical state or output may commit if this returns an error.
    pub fn begin_commit(mut self) -> anyhow::Result<StreamingQuantumCommit> {
        self.generation_control()
            .check(GenerationBoundary::BeforeSemanticCommit)?;
        {
            let mut state = self.authority.shared.state();
            if state.cancelled {
                return Err(GenerationCancelled {
                    boundary: GenerationBoundary::BeforeSemanticCommit,
                }
                .into());
            }
            assert_eq!(state.phase, Phase::Executing(self.id));
            state.phase = Phase::Committing(self.id);
        }
        self.resolved = true;
        Ok(StreamingQuantumCommit {
            authority: self.authority.clone(),
            id: self.id,
            resolved: false,
        })
    }
}
impl Drop for StreamingQuantum {
    fn drop(&mut self) {
        if !self.resolved {
            self.authority.shared.abandon(self.id);
        }
    }
}

/// Unique commit winner. Request cancellation is latched for the next quantum;
/// it cannot revoke this winner. Resolve physical participants before finish.
#[derive(Debug)]
pub struct StreamingQuantumCommit {
    authority: StreamingGenerationControl,
    id: StreamingQuantumId,
    resolved: bool,
}
impl StreamingQuantumCommit {
    pub fn id(&self) -> StreamingQuantumId {
        self.id
    }
    pub fn generation_control(&self) -> &GenerationControl {
        self.authority.generation_control()
    }
    pub fn finish(mut self) -> CommittedStreamingQuantum {
        {
            let mut state = self.authority.shared.state();
            assert_eq!(state.phase, Phase::Committing(self.id));
            state.phase = Phase::Ready;
            state.committed += 1;
        }
        self.resolved = true;
        CommittedStreamingQuantum {
            id: self.id,
            authority: self.authority.shared.clone(),
        }
    }
}
impl Drop for StreamingQuantumCommit {
    fn drop(&mut self) {
        if !self.resolved {
            self.authority.shared.abandon(self.id);
        }
    }
}

/// A non-cloneable receipt; creating it requires the unique commit winner.
#[derive(Debug)]
pub struct CommittedStreamingQuantum {
    id: StreamingQuantumId,
    authority: StreamingControlHandle,
}
impl CommittedStreamingQuantum {
    pub fn id(&self) -> StreamingQuantumId {
        self.id
    }
    pub fn belongs_to(&self, authority: &StreamingGenerationControl) -> bool {
        Arc::ptr_eq(&self.authority.0, &authority.shared.0)
    }
}
#[derive(Debug)]
pub struct CompletedStreamingResponse {
    committed_quanta: u64,
    authority: StreamingControlHandle,
}
impl CompletedStreamingResponse {
    pub fn committed_quanta(&self) -> u64 {
        self.committed_quanta
    }
    pub fn belongs_to(&self, authority: &StreamingGenerationControl) -> bool {
        Arc::ptr_eq(&self.authority.0, &authority.shared.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Barrier,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn cancellation_before_commit_cannot_create_a_publication_receipt() {
        let control = StreamingGenerationControl::new();
        let quantum = control.begin_quantum().unwrap();
        let cancellation = quantum.generation_control().clone();
        assert!(cancellation.cancel());
        assert!(!control.cancel());
        let error = quantum.begin_commit().unwrap_err();
        assert!(error.downcast_ref::<GenerationCancelled>().is_some());
        assert!(control.begin_quantum().is_err());
        assert!(control.finish_response().is_err());
        assert_eq!(control.shared.state().committed, 0);
    }

    #[test]
    fn cancellation_during_commit_is_latched_without_revoking_the_winner() {
        let control = StreamingGenerationControl::new();
        let quantum = control.begin_quantum().unwrap();
        let commit = quantum.begin_commit().unwrap();
        assert!(control.generation_control().cancel());
        assert!(control.is_cancelled());
        commit
            .generation_control()
            .check(GenerationBoundary::BeforeOutputPublication)
            .unwrap();
        let receipt = commit.finish();
        assert_eq!(receipt.id().get(), 0);
        assert_eq!(control.shared.state().committed, 1);
        assert!(control.begin_quantum().is_err());
        assert!(control.finish_response().is_err());
    }

    #[test]
    fn only_one_quantum_can_execute_and_a_response_completes_once() {
        let control = StreamingGenerationControl::new();
        for expected in 0..3 {
            let quantum = control.begin_quantum().unwrap();
            assert_eq!(quantum.id().get(), expected);
            assert!(control.begin_quantum().is_err());
            assert!(control.finish_response().is_err());
            let commit = quantum.begin_commit().unwrap();
            assert!(control.begin_quantum().is_err());
            assert_eq!(commit.finish().id().get(), expected);
        }
        assert_eq!(control.finish_response().unwrap().committed_quanta(), 3);
        assert!(control.finish_response().is_err());
        assert!(control.begin_quantum().is_err());
        assert!(!control.cancel());
    }

    #[test]
    fn dropping_either_unresolved_gate_closes_the_response_without_publication() {
        for after_begin_commit in [false, true] {
            let control = StreamingGenerationControl::new();
            let quantum = control.begin_quantum().unwrap();
            if after_begin_commit {
                drop(quantum.begin_commit().unwrap());
            } else {
                drop(quantum);
            }
            assert!(control.is_cancelled());
            assert!(control.begin_quantum().is_err());
            assert!(control.finish_response().is_err());
            assert_eq!(control.shared.state().committed, 0);
        }
    }

    #[test]
    fn quantum_commit_and_cancellation_share_one_linearization_state() {
        for _ in 0..128 {
            let control = StreamingGenerationControl::new();
            let quantum = control.begin_quantum().unwrap();
            let barrier = Arc::new(Barrier::new(2));
            let commit_barrier = barrier.clone();
            let commit = std::thread::spawn(move || {
                commit_barrier.wait();
                quantum.begin_commit().map(StreamingQuantumCommit::finish)
            });
            let cancellation = control.generation_control().clone();
            let cancel = std::thread::spawn(move || {
                barrier.wait();
                cancellation.cancel()
            });
            let receipt = commit.join().unwrap();
            assert!(cancel.join().unwrap());
            assert!(control.is_cancelled());
            assert_eq!(control.shared.state().committed, u64::from(receipt.is_ok()));
            if let Err(error) = receipt {
                assert!(error.downcast_ref::<GenerationCancelled>().is_some());
            }
            assert!(control.begin_quantum().is_err());
            assert!(control.finish_response().is_err());
        }
    }

    #[test]
    fn streaming_bridge_preserves_one_checkpoint_call_and_original_probe() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        let probe = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let observed = probe.clone();
        let control =
            GenerationControl::from_cancellation_probe(move || observed.load(Ordering::Acquire))
                .with_checkpoint(move |_| {
                    seen.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
                .into_streaming()
                .unwrap();
        let quantum = control.begin_quantum().unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        quantum
            .generation_control()
            .check(GenerationBoundary::AfterDecoderForward)
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(
            quantum.generation_control().begin_commit().is_err(),
            "the old one-shot gate must not be usable through a streaming bridge"
        );
        probe.store(true, Ordering::Release);
        let error = quantum.begin_commit().unwrap_err();
        assert!(error.downcast_ref::<GenerationCancelled>().is_some());
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn checkpoint_failure_is_preserved_and_does_not_authorize_a_commit() {
        let control = GenerationControl::new()
            .with_checkpoint(|boundary| {
                if boundary == GenerationBoundary::BeforeSemanticCommit {
                    anyhow::bail!("fixture semantic checkpoint failed");
                }
                Ok(())
            })
            .into_streaming()
            .unwrap();
        let quantum = control.begin_quantum().unwrap();
        let error = quantum.begin_commit().unwrap_err();
        assert!(format!("{error:#}").contains("fixture semantic checkpoint failed"));
        assert_eq!(control.shared.state().committed, 0);
        assert!(control.begin_quantum().is_err());
    }

    #[test]
    fn checkpoint_can_cancel_through_the_bridge_without_holding_the_state_lock() {
        let cancellation = Arc::new(Mutex::new(None::<GenerationControl>));
        let target = cancellation.clone();
        let control = GenerationControl::new()
            .with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::BeforeSemanticCommit {
                    assert!(target.lock().unwrap().as_ref().unwrap().cancel());
                }
                Ok(())
            })
            .into_streaming()
            .unwrap();
        *cancellation.lock().unwrap() = Some(control.generation_control().clone());
        let quantum = control.begin_quantum().unwrap();
        let error = quantum.begin_commit().unwrap_err();
        assert!(error.downcast_ref::<GenerationCancelled>().is_some());
        assert_eq!(control.shared.state().committed, 0);
        // Break the fixture-only callback/bridge reference cycle explicitly.
        cancellation.lock().unwrap().take();
    }

    #[test]
    fn committed_delivery_checkpoint_failure_does_not_retract_the_quantum() {
        let control = GenerationControl::new()
            .with_checkpoint(|boundary| {
                anyhow::ensure!(
                    boundary != GenerationBoundary::BeforeOutputPublication,
                    "delivery receiver rejected the committed quantum"
                );
                Ok(())
            })
            .into_streaming()
            .unwrap();
        let receipt = control
            .begin_quantum()
            .unwrap()
            .begin_commit()
            .unwrap()
            .finish();
        let error = control
            .generation_control()
            .observe_after_commit(GenerationBoundary::BeforeOutputPublication)
            .unwrap_err();
        assert!(error.to_string().contains("delivery receiver rejected"));
        assert_eq!(receipt.id().get(), 0);
        assert_eq!(control.shared.state().committed, 1);
        assert!(!control.is_cancelled());
    }

    #[test]
    fn delivery_probe_observes_cancellation_after_commit_wins() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let probe = cancelled.clone();
        let control =
            GenerationControl::from_cancellation_probe(move || probe.load(Ordering::Acquire))
                .into_streaming()
                .unwrap();
        let commit = control.begin_quantum().unwrap().begin_commit().unwrap();
        cancelled.store(true, Ordering::Release);
        assert!(
            control
                .generation_control()
                .observe_after_commit(GenerationBoundary::BeforeOutputPublication)
                .unwrap()
        );
        let receipt = commit.finish();
        assert_eq!(receipt.id().get(), 0);
        assert!(control.is_cancelled());
        assert!(control.begin_quantum().is_err());
        assert!(control.finish_response().is_err());

        let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let probe = closed.clone();
        let control =
            GenerationControl::from_cancellation_probe(move || probe.load(Ordering::Acquire))
                .into_streaming()
                .unwrap();
        let completed = control.finish_response().unwrap();
        closed.store(true, Ordering::Release);
        assert!(
            control
                .generation_control()
                .observe_after_commit(GenerationBoundary::BeforeOutputPublication)
                .unwrap()
        );
        assert_eq!(completed.committed_quanta(), 0);
        assert!(
            !control.cancel(),
            "delivery cancellation cannot revoke a completed response"
        );
    }

    #[test]
    fn conversion_rejects_old_cloned_handles_and_preserves_prior_cancellation() {
        let original = GenerationControl::new();
        let previous = original.clone();
        assert!(matches!(
            original.into_streaming(),
            Err(StreamingControlError::SharedControl { owners: 2 })
        ));
        assert!(previous.cancel());
        let converted = previous.into_streaming().unwrap();
        assert!(converted.is_cancelled());
        assert!(converted.begin_quantum().is_err());
        let original = GenerationControl::new();
        assert!(original.begin_commit().unwrap());
        assert!(matches!(
            original.into_streaming(),
            Err(StreamingControlError::SourceAlreadyCommitting { .. })
        ));
    }
}
