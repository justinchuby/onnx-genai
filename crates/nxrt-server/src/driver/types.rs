#[cfg(feature = "native-backend")]
use std::thread;
#[cfg(feature = "native-backend")]
use std::time::Instant;
use std::{sync::Arc, time::Duration};

use anyhow::Context;
use nxrt_engine::{
    BatchingCapability, EmbeddingOptions, EncodedAudio, EngineGovernorError, FimConfig,
    GenerationControl, GovernorSnapshot, OrtEngineWorkerFactory, ResourceLimit,
    SchedulerAdmissionError, ToolCallPolicy,
};
use nxrt_engine::{
    Engine, GenerateOptions, GenerateRequest, GenerateResult, GenerateToken, SessionId, TokenId,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

use crate::image_generation::{ImageExecutionRequest, ProducedImage};
use crate::lease::SessionLeaseGuard;
use crate::metrics::GenerationMetrics;
#[cfg(feature = "native-backend")]
use crate::worker::ModelInstanceId;
use crate::worker::{
    SessionCloseAccounting, SessionPlacement, SessionPlacementReservation, WorkerId,
    WorkerStatusSnapshot, WorkerTurnGuard, WorkerUnavailable,
};
#[cfg(test)]
use crate::worker::{WorkerHandle, WorkerPool};
use crate::world_model::{ProducedWorldOutput, WorldExecutionRequest};
use nxrt_engine::multimodal::MultimodalInput;

#[cfg(feature = "native-backend")]
use super::*;

/// The wire request's publication mode, carried independently of callbacks.
/// A token callback is also used to collect buffered results and cannot select
/// the transaction or cancellation strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GenerationDelivery {
    Buffered,
    Streaming,
}
impl GenerationDelivery {
    pub(crate) fn from_stream(stream: bool) -> Self {
        if stream {
            Self::Streaming
        } else {
            Self::Buffered
        }
    }
}

pub(super) const DRIVER_OUTPUT_BUFFER: usize = 16;
pub(super) const MICROBATCH_MIN_WAIT: Duration = Duration::from_millis(2);
pub(super) const MICROBATCH_MAX_WAIT: Duration = Duration::from_millis(12);
pub(super) const MICROBATCH_SETTLE_WAIT: Duration = Duration::from_millis(1);
pub(super) const MICROBATCH_POLL_WAIT: Duration = Duration::from_micros(250);

pub(crate) enum OwnerEngineWorkerFactory {
    Ort(Arc<OrtEngineWorkerFactory>),
    NativeCpu(Box<nxrt_engine::NativeCpuEngineWorkerFactory>),
    Serial { reason: String },
}
impl OwnerEngineWorkerFactory {
    pub(super) fn build_worker(&self) -> anyhow::Result<Engine> {
        match self {
            Self::Ort(factory) => factory.build_worker(),
            Self::NativeCpu(factory) => factory.build_worker(),
            Self::Serial { reason } => {
                anyhow::bail!("this profile admits one owner: {reason}; use --parallel 1")
            }
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct PoolBackingReport {
    pub(crate) retained_payload_bytes: u64,
    pub(crate) startup_readiness_payload_bytes: u64,
    // Addressable Vec payload grants do not establish physical allocator/RSS
    // facts. Opaque channel/Arc/runtime metadata and OS stacks stay unknown.
    pub(super) physical_bytes: Option<u64>,
    pub(super) opaque_runtime_bytes: Option<u64>,
}
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct WorkerPolicyResolution {
    pub(crate) requested: crate::ParallelWorkerCount,
    pub(crate) resolved: usize,
    pub(crate) reason: String,
    pub(crate) backing: Option<PoolBackingReport>,
}
impl WorkerPolicyResolution {
    pub(super) fn resolve(
        requested: crate::ParallelWorkerCount,
        factory: Option<&OwnerEngineWorkerFactory>,
    ) -> anyhow::Result<Self> {
        let (independent_owners, reason) = match factory {
            Some(OwnerEngineWorkerFactory::Ort(_)) => (true, "ORT reference owners share admitted immutable sessions and own distinct mutable runtime state".to_owned()),
            Some(OwnerEngineWorkerFactory::NativeCpu(_)) => (true,"Native CPU owners load independent engines and charge each allocation to the canonical server quota; no shared KV or shared-weight claim".to_owned()),
            Some(OwnerEngineWorkerFactory::Serial { reason }) => (false,reason.clone()),
            None => (false,"one independently owned executor was explicitly requested".to_owned()),
        };
        let resolved = match requested {
            crate::ParallelWorkerCount::Auto => {
                if independent_owners {
                    requested.get()
                } else {
                    1
                }
            }
            crate::ParallelWorkerCount::Fixed(count) => {
                anyhow::ensure!(
                    count.get() == 1 || independent_owners,
                    "--parallel {} requires independent owner capability that this profile does not declare: {reason}; use --parallel 1",
                    count.get()
                );
                count.get()
            }
        };
        Ok(Self {
            requested,
            resolved,
            reason,
            backing: None,
        })
    }
}

/// The serialized workflow, as an operator-facing summary.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WorkflowFacts {
    pub(crate) components: usize,
    pub(crate) graph_components: usize,
    pub(crate) declares_generation_loop: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct WorkerRuntimeStatus {
    pub(crate) parallel_policy: WorkerPolicyResolution,
    pub(crate) worker: WorkerStatusSnapshot,
    pub(crate) kv: nxrt_engine::KvTelemetrySnapshot,
}

/// Server-facing summary of an engine's batching capability, combining the
/// engine's structural [`BatchingCapability`] with the operator's requested
/// `--max-batch` and the width that actually took effect.
#[derive(Debug, Clone)]
pub(crate) struct BatchingReport {
    /// Whether the decode path can advance more than one sequence per step.
    pub(crate) supported: bool,
    /// The `--max-batch` width the operator asked for (or the default).
    pub(crate) requested_max_batch: usize,
    /// The width that actually takes effect after clamping to what the decode
    /// path can honor.
    pub(crate) effective_max_batch: usize,
    /// Operator-facing reason string naming the backend / decode path.
    pub(crate) reason: String,
}

impl BatchingReport {
    pub(super) fn from_capability(capability: &BatchingCapability, requested: usize) -> Self {
        Self {
            supported: capability.supports_batching(),
            requested_max_batch: requested,
            effective_max_batch: capability.effective_max_batch(requested),
            reason: capability.reason().to_string(),
        }
    }

    /// A placeholder report for registry test doubles that drive no engine.
    #[cfg(test)]
    pub(crate) fn single_sequence_stub() -> Self {
        Self {
            supported: false,
            requested_max_batch: 1,
            effective_max_batch: 1,
            reason: "test stub handle: no engine, single-sequence".to_string(),
        }
    }
}

/// Receiver lifetime cancels provisional prompt work through its control probe.
pub(crate) struct SubmittedPrefill {
    pub(crate) worker: WorkerId,
    pub(crate) admission: oneshot::Receiver<Result<(), DriverFailure>>,
    pub(crate) progress: DriverEventReceiver,
    pub(crate) result: oneshot::Receiver<Result<nxrt_engine::PrefillResult, DriverFailure>>,
}

/// A child placement awaiting registry publication. Its acknowledgement keeps
/// the worker's actual source lease alive. Dropping this value closes the
/// unpublished child on that worker, independently of async route cancellation.
#[must_use = "commit registry publication or cancel/drop the unpublished child"]
pub(crate) struct SessionForkPublication {
    pub(super) placement: SessionPlacement,
    pub(super) acknowledgement: std::sync::mpsc::SyncSender<()>,
    pub(super) completion: oneshot::Receiver<anyhow::Result<ForkPublicationOutcome>>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ForkPublicationOutcome {
    Published,
    Cancelled,
}
impl SessionForkPublication {
    pub(crate) fn placement(&self) -> SessionPlacement {
        self.placement
    }
    pub(crate) async fn commit(self) -> anyhow::Result<()> {
        self.finish(ForkPublicationOutcome::Published).await
    }
    pub(crate) async fn cancel(self) -> anyhow::Result<()> {
        self.finish(ForkPublicationOutcome::Cancelled).await
    }
    pub(super) async fn finish(self, expected: ForkPublicationOutcome) -> anyhow::Result<()> {
        let Self {
            acknowledgement,
            completion,
            ..
        } = self;
        match expected {
            ForkPublicationOutcome::Published => acknowledgement.send(()).map_err(|_| anyhow::anyhow!("fork worker stopped before registry publication acknowledgement; remove the unpublished child binding and retry on a live model"))?,
            ForkPublicationOutcome::Cancelled => drop(acknowledgement),
        }
        let actual = completion.await.context("fork worker stopped before completing child publication or cleanup; reload the model and retry")??;
        anyhow::ensure!(
            actual == expected,
            "fork worker completed {actual:?} while caller requested {expected:?}; reload the model before retrying publication"
        );
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub(crate) enum SpeculativeControlOp {
    Status,
    Switch(nxrt_engine::SpeculativeMode),
    Attach {
        kind: nxrt_engine::SpeculativeSidecarKind,
        path: std::path::PathBuf,
        activate: Option<nxrt_engine::SpeculativeMode>,
    },
    Detach {
        kind: nxrt_engine::SpeculativeSidecarKind,
    },
}

pub(crate) enum GenerationMedia {
    Tensors(MultimodalInput),
    #[cfg(feature = "native-backend")]
    WindowedCpu(Box<nxrt_engine::multimodal::windowed_image::PreparedWindowedChatImage>),
}

pub(crate) enum DriverCommand {
    Shutdown,
    SpeculativeControl {
        operation: SpeculativeControlOp,
        response: oneshot::Sender<anyhow::Result<nxrt_engine::SpeculativePoolStatus>>,
    },
    Realtime(crate::realtime::RealtimeCommand),
    Slot {
        operation: crate::slots::SlotOperation,
        response: oneshot::Sender<anyhow::Result<serde_json::Value>>,
        _permit: OwnedSemaphorePermit,
    },
    CreateSession {
        reservation: SessionPlacementReservation,
        acknowledgement: std::sync::mpsc::Receiver<()>,
        response: tokio::sync::oneshot::Sender<anyhow::Result<SessionId>>,
    },
    ForkSession {
        source: SessionLeaseGuard,
        position: nxrt_engine::SessionPosition,
        reservation: SessionPlacementReservation,
        acknowledgement: std::sync::mpsc::Receiver<()>,
        publication_done: oneshot::Sender<anyhow::Result<ForkPublicationOutcome>>,
        response: tokio::sync::oneshot::Sender<anyhow::Result<SessionId>>,
    },
    CloseSession {
        lease: SessionLeaseGuard,
        accounting: SessionCloseAccounting,
        response: tokio::sync::oneshot::Sender<anyhow::Result<()>>,
    },
    #[cfg(feature = "native-backend")]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "worker relocation has no serving placement trigger yet"
        )
    )]
    ExportWorkflowSession {
        source: SessionLeaseGuard,
        limits: nxrt_engine::WorkflowStateFileLimits,
        response: oneshot::Sender<anyhow::Result<(SessionLeaseGuard, std::fs::File)>>,
    },
    #[cfg(feature = "native-backend")]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "worker relocation has no serving placement trigger yet"
        )
    )]
    ImportWorkflowSession {
        source: SessionLeaseGuard,
        registry: crate::session::SessionRegistry,
        client_id: String,
        reservation: SessionPlacementReservation,
        model_instance: ModelInstanceId,
        file: std::fs::File,
        limits: nxrt_engine::WorkflowStateFileLimits,
        response: oneshot::Sender<anyhow::Result<(SessionLeaseGuard, SessionPlacement)>>,
    },
    SessionTokenCount {
        session_id: SessionId,
        response: tokio::sync::oneshot::Sender<anyhow::Result<usize>>,
    },
    /// Tokens this session will put in front of the next turn's prompt.
    SessionPrefillCarry {
        session_id: SessionId,
        response: tokio::sync::oneshot::Sender<anyhow::Result<nxrt_engine::SessionPrefillCarry>>,
    },
    /// Generate, from whatever the request carried.
    ///
    /// One command, because there is one runtime beneath it. A session id is
    /// the conversation this request continues; `input` is the application
    /// tensors it arrived with (an image, an audio window). Either may be
    /// absent, and neither says anything about what kind of package is loaded —
    /// which is the point: a route no longer has to know.
    Generate {
        session_id: Option<SessionId>,
        /// The exclusive turn lease this generation holds, for a session-bound
        /// turn. It travels with the command rather than being released by the
        /// submitting task, so every way this command can end — accepted and
        /// run, never accepted because the channel closed, dropped because the
        /// worker stopped — releases the lease by dropping the guard.
        lease: Option<SessionLeaseGuard>,
        request: Box<GenerateRequest>,
        tool_call_policy: ToolCallPolicy,
        delivery_mode: GenerationDelivery,
        input: Option<GenerationMedia>,
        admission: oneshot::Sender<Result<(), DriverFailure>>,
        events: DriverEventSender,
        permit: WorkerPermit,
    },
    #[cfg(feature = "native-backend")]
    StreamSpeech {
        request: Box<GenerateRequest>,
        audio_output: String,
        format: nxrt_engine::AudioOutputFormat,
        authority: nxrt_engine::pipeline::StreamingGenerationControl,
        admission: oneshot::Sender<Result<nxrt_engine::pipeline::AudioStreamFormat, DriverFailure>>,
        events: mpsc::Sender<SpeechEvent>,
        permit: WorkerPermit,
    },
    SynthesizeSpeech {
        request: Box<GenerateRequest>,
        audio_output: String,
        format: nxrt_engine::AudioOutputFormat,
        reply: oneshot::Sender<anyhow::Result<EncodedAudio>>,
        permit: WorkerPermit,
    },
    GenerateImage {
        request: Box<ImageExecutionRequest>,
        reply: oneshot::Sender<anyhow::Result<ProducedImage>>,
        permit: WorkerPermit,
        track_metrics: bool,
    },
    RunWorldWorkflow {
        request: Box<WorldExecutionRequest>,
        reply: oneshot::Sender<anyhow::Result<ProducedWorldOutput>>,
        permit: WorkerPermit,
    },
    GenerateFim {
        tokens: Vec<u32>,
        fim_config: FimConfig,
        options: Box<GenerateOptions>,
        delivery_mode: GenerationDelivery,
        admission: oneshot::Sender<Result<(), DriverFailure>>,
        events: DriverEventSender,
        permit: WorkerPermit,
    },
    Prefill {
        request: nxrt_engine::PrefillRequest,
        admission: oneshot::Sender<Result<(), DriverFailure>>,
        control: GenerationControl,
        reply: oneshot::Sender<Result<nxrt_engine::PrefillResult, DriverFailure>>,
        permit: WorkerPermit,
    },
    Transcribe {
        request: Box<nxrt_engine::transcription::PreparedTranscription>,
        reply: oneshot::Sender<anyhow::Result<nxrt_engine::transcription::TranscriptionResult>>,
        permit: WorkerPermit,
    },
    Decide {
        request: Box<nxrt_engine::decision::PreparedDecision>,
        reply: oneshot::Sender<anyhow::Result<nxrt_engine::decision::DecisionResult>>,
        permit: WorkerPermit,
    },
    DecideBatch {
        request: Box<nxrt_engine::decision::DecisionBatchRequest>,
        control: GenerationControl,
        reply: oneshot::Sender<anyhow::Result<nxrt_engine::decision::DecisionBatchResult>>,
        permit: WorkerPermit,
    },
    ScorePair {
        pair: Box<nxrt_engine::ranking::PreparedRerankingPair>,
        reply: oneshot::Sender<anyhow::Result<nxrt_engine::ranking::RerankingScore>>,
        permit: WorkerPermit,
    },
    Embed {
        input_ids: Vec<TokenId>,
        options: EmbeddingOptions,
        reply: tokio::sync::oneshot::Sender<anyhow::Result<Vec<f32>>>,
        permit: WorkerPermit,
    },
    #[cfg(test)]
    ResourceSnapshot(tokio::sync::oneshot::Sender<anyhow::Result<GovernorSnapshot>>),
    #[cfg(test)]
    MemoryPlanHoldings(
        tokio::sync::oneshot::Sender<Vec<(&'static str, nxrt_memory_api::Tier, u64)>>,
    ),
    SetVramLimit {
        limit: ResourceLimit,
        reply: tokio::sync::oneshot::Sender<
            anyhow::Result<Result<GovernorSnapshot, EngineGovernorError>>,
        >,
    },
    #[cfg(test)]
    BarrierGenerate {
        session_id: SessionId,
        barrier: Arc<std::sync::Barrier>,
        request: Box<GenerateRequest>,
        response: std::sync::mpsc::SyncSender<anyhow::Result<GenerateResult>>,
    },
    #[cfg(test)]
    Block {
        entered: std::sync::mpsc::SyncSender<()>,
        release: std::sync::mpsc::Receiver<()>,
    },
    #[cfg(test)]
    Panic,
}

#[derive(Debug)]
pub(crate) enum DriverEvent {
    PromptProgress(nxrt_engine::pipeline::PromptProgress),
    Token(GenerateToken),
    WorkflowPublications(Vec<serde_json::Value>),
    Finished(GenerateResult),
    Error(DriverFailure),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DriverFailureKind {
    Internal,
    InvalidRequest,
    MemoryOverload,
    WorkerUnavailable,
    /// The caller asked the loaded package for something it cannot serve as
    /// asked. Carried as the engine's own type so a status code never depends
    /// on the wording of a message.
    PackageExecution(nxrt_engine::PackageExecutionError),
}

#[derive(Debug, Clone)]
pub(crate) struct DriverFailure {
    pub(crate) message: String,
    pub(crate) kind: DriverFailureKind,
}

/// Queue item and route-visible frame are distinct: one slot owns an entire
/// committed block, while the receiver retains its funding during SSE framing.
// Keep frames inline in the bounded queue to avoid an extra allocation per token.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub(crate) enum QueuedDriverEvent {
    Frame(DriverEvent),
    #[cfg(feature = "native-backend")]
    Batch(nxrt_engine::CommittedTokenBatch),
}
impl From<DriverEvent> for QueuedDriverEvent {
    fn from(frame: DriverEvent) -> Self {
        Self::Frame(frame)
    }
}
#[derive(Clone)]
pub(crate) struct DriverEventSender(pub(super) mpsc::Sender<QueuedDriverEvent>);
impl DriverEventSender {
    pub(crate) fn try_send(
        &self,
        event: impl Into<QueuedDriverEvent>,
    ) -> Result<(), mpsc::error::TrySendError<Box<QueuedDriverEvent>>> {
        // Keep the entire failed queue owner available for retry without a
        // large Result stack slot; boxing does not unwrap or release its grant.
        self.0.try_send(event.into()).map_err(|error| match error {
            mpsc::error::TrySendError::Full(event) => {
                mpsc::error::TrySendError::Full(Box::new(event))
            }
            mpsc::error::TrySendError::Closed(event) => {
                mpsc::error::TrySendError::Closed(Box::new(event))
            }
        })
    }
    #[cfg(test)]
    pub(crate) async fn send(
        &self,
        event: DriverEvent,
    ) -> Result<(), mpsc::error::SendError<Box<QueuedDriverEvent>>> {
        self.0
            .send(event.into())
            .await
            .map_err(|error| mpsc::error::SendError(Box::new(error.0)))
    }
    pub(crate) fn is_closed(&self) -> bool {
        self.0.is_closed()
    }
    #[cfg(test)]
    pub(crate) async fn closed(&self) {
        self.0.closed().await;
    }
}
pub(crate) struct DriverEventReceiver {
    pub(super) receiver: mpsc::Receiver<QueuedDriverEvent>,
    pub(super) pending: Option<nxrt_engine::CommittedTokenEvents>,
}
impl DriverEventReceiver {
    pub(super) fn pending_token(&mut self) -> Option<DriverEvent> {
        let token = self.pending.as_mut().and_then(Iterator::next);
        if token.is_none() {
            self.pending = None;
        }
        token.map(DriverEvent::Token)
    }
    pub(crate) async fn recv(&mut self) -> Option<DriverEvent> {
        loop {
            if let Some(token) = self.pending_token() {
                return Some(token);
            }
            match self.receiver.recv().await? {
                QueuedDriverEvent::Frame(frame) => return Some(frame),
                #[cfg(feature = "native-backend")]
                QueuedDriverEvent::Batch(batch) => self.pending = Some(batch.into_iter()),
            }
        }
    }
    pub(crate) fn blocking_recv(&mut self) -> Option<DriverEvent> {
        loop {
            if let Some(token) = self.pending_token() {
                return Some(token);
            }
            match self.receiver.blocking_recv()? {
                QueuedDriverEvent::Frame(frame) => return Some(frame),
                #[cfg(feature = "native-backend")]
                QueuedDriverEvent::Batch(batch) => self.pending = Some(batch.into_iter()),
            }
        }
    }
    #[cfg(test)]
    pub(crate) fn try_recv(&mut self) -> Result<DriverEvent, mpsc::error::TryRecvError> {
        loop {
            if let Some(token) = self.pending_token() {
                return Ok(token);
            }
            match self.receiver.try_recv()? {
                QueuedDriverEvent::Frame(frame) => return Ok(frame),
                #[cfg(feature = "native-backend")]
                QueuedDriverEvent::Batch(batch) => self.pending = Some(batch.into_iter()),
            }
        }
    }
}
pub(crate) fn driver_event_channel(capacity: usize) -> (DriverEventSender, DriverEventReceiver) {
    let (sender, receiver) = mpsc::channel(capacity);
    (
        DriverEventSender(sender),
        DriverEventReceiver {
            receiver,
            pending: None,
        },
    )
}

#[cfg(feature = "native-backend")]
pub(super) struct NativeBatchSink {
    pub(super) events: DriverEventSender,
    pub(super) metrics: std::sync::Arc<std::sync::Mutex<GenerationMetrics>>,
}
#[cfg(feature = "native-backend")]
pub(super) struct NativeBatchPermit {
    pub(super) permit: mpsc::OwnedPermit<QueuedDriverEvent>,
    pub(super) metrics: std::sync::Arc<std::sync::Mutex<GenerationMetrics>>,
}
#[cfg(feature = "native-backend")]
impl nxrt_engine::TokenBatchPermit for NativeBatchPermit {
    fn publish(self: Box<Self>, batch: nxrt_engine::CommittedTokenBatch) {
        if !batch.is_empty() {
            self.metrics
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .token();
        }
        self.permit.send(QueuedDriverEvent::Batch(batch));
    }
}
#[cfg(feature = "native-backend")]
impl nxrt_engine::TokenBatchSink for NativeBatchSink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn nxrt_engine::TokenBatchPermit>> {
        let deadline = Instant::now() + DELIVERY_GRACE;
        loop {
            match self.events.0.clone().try_reserve_owned() {
                Ok(permit) => {
                    return Ok(Box::new(NativeBatchPermit {
                        permit,
                        metrics: self.metrics.clone(),
                    }));
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    return Err(DriverDeliveryError::Disconnected.into());
                }
                Err(mpsc::error::TrySendError::Full(_)) if Instant::now() >= deadline => {
                    return Err(DriverDeliveryError::Stalled.into());
                }
                Err(mpsc::error::TrySendError::Full(_)) => thread::sleep(DELIVERY_RETRY_INTERVAL),
            }
        }
    }
}

#[cfg(feature = "native-backend")]
pub(crate) enum SpeechEvent {
    Batch(nxrt_engine::pipeline::CommittedPcmBatch),
    Error(DriverFailure),
    Finished,
}

/// Owns cancellation and the driver until the raw response body is dropped.
/// One pending batch iterator may coexist with the bounded channel.
#[cfg(feature = "native-backend")]
pub(crate) struct DriverSpeechStream {
    pub(super) receiver: mpsc::Receiver<SpeechEvent>,
    pub(super) pending:
        Option<<nxrt_engine::pipeline::CommittedPcmBatch as IntoIterator>::IntoIter>,
    pub(super) admission:
        Option<oneshot::Receiver<Result<nxrt_engine::pipeline::AudioStreamFormat, DriverFailure>>>,
    pub(super) authority: nxrt_engine::pipeline::StreamingGenerationControl,
    pub(super) _driver: EngineDriver,
    pub(super) enqueue_pending: bool,
}
#[cfg(feature = "native-backend")]
impl Drop for DriverSpeechStream {
    fn drop(&mut self) {
        self.authority.cancel();
        if self.enqueue_pending {
            crate::metrics::generation_queue_cancelled();
        }
    }
}
#[cfg(feature = "native-backend")]
impl DriverSpeechStream {
    pub(crate) async fn admitted(
        &mut self,
    ) -> Result<nxrt_engine::pipeline::AudioStreamFormat, GenerateSubmitError> {
        self.admission
            .take()
            .ok_or_else(|| {
                GenerateSubmitError::Failed(DriverFailure::internal(
                    "speech admission already consumed",
                ))
            })?
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?
            .map_err(GenerateSubmitError::Failed)
    }
    pub(crate) async fn next_audio(&mut self) -> Result<Option<EncodedAudio>, DriverFailure> {
        loop {
            if let Some(pending) = &mut self.pending {
                for audio in pending.by_ref() {
                    if !audio.bytes.is_empty() {
                        return Ok(Some(audio));
                    }
                }
                self.pending = None;
            }
            match self.receiver.recv().await {
                Some(SpeechEvent::Batch(batch)) => self.pending = Some(batch.into_iter()),
                Some(SpeechEvent::Error(error)) => return Err(error),
                Some(SpeechEvent::Finished) => return Ok(None),
                None => {
                    return Err(DriverFailure::internal(
                        "speech worker closed before reporting completion",
                    ));
                }
            }
        }
    }
}
#[cfg(feature = "native-backend")]
pub(super) struct NativePcmSink {
    pub(super) events: mpsc::Sender<SpeechEvent>,
}
#[cfg(feature = "native-backend")]
pub(super) struct NativePcmPermit {
    pub(super) permit: mpsc::OwnedPermit<SpeechEvent>,
}
#[cfg(feature = "native-backend")]
impl nxrt_engine::pipeline::PcmBatchPermit for NativePcmPermit {
    fn publish(self: Box<Self>, batch: nxrt_engine::pipeline::CommittedPcmBatch) {
        self.permit.send(SpeechEvent::Batch(batch));
    }
}
#[cfg(feature = "native-backend")]
impl nxrt_engine::pipeline::PcmBatchSink for NativePcmSink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn nxrt_engine::pipeline::PcmBatchPermit>> {
        let deadline = Instant::now() + DELIVERY_GRACE;
        loop {
            match self.events.clone().try_reserve_owned() {
                Ok(permit) => return Ok(Box::new(NativePcmPermit { permit })),
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    return Err(DriverDeliveryError::Disconnected.into());
                }
                Err(mpsc::error::TrySendError::Full(_)) if Instant::now() >= deadline => {
                    return Err(DriverDeliveryError::Stalled.into());
                }
                Err(mpsc::error::TrySendError::Full(_)) => thread::sleep(DELIVERY_RETRY_INTERVAL),
            }
        }
    }
}
#[cfg(feature = "native-backend")]
pub(super) fn deliver_speech_event(events: &mpsc::Sender<SpeechEvent>, mut event: SpeechEvent) {
    let deadline = Instant::now() + DELIVERY_GRACE;
    loop {
        match events.try_send(event) {
            Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => return,
            Err(mpsc::error::TrySendError::Full(_)) if Instant::now() >= deadline => return,
            Err(mpsc::error::TrySendError::Full(returned)) => {
                event = returned;
                thread::sleep(DELIVERY_RETRY_INTERVAL);
            }
        }
    }
}

#[cfg(feature = "native-backend")]
#[derive(Debug, thiserror::Error)]
pub(crate) enum WorkflowMigrationError {
    #[error("migration refused before publication; no placement change was made: {0:#}")]
    Refused(#[source] anyhow::Error),
    #[error(
        "destination {destination:?} is committed but source {source_placement:?} retirement failed; use the destination and do not retry migration: {error:#}"
    )]
    RetirementFailed {
        destination: SessionPlacement,
        source_placement: SessionPlacement,
        #[source]
        error: anyhow::Error,
    },
    #[error(
        "migration publication could not be confirmed; inspect placement before retrying: {0:#}"
    )]
    Uncertain(#[source] anyhow::Error),
}

#[cfg(feature = "native-backend")]
pub(super) fn migration_ack<T>(
    result: Result<anyhow::Result<T>, oneshot::error::RecvError>,
) -> Result<T, WorkflowMigrationError> {
    result
        .context("destination worker did not acknowledge publication")
        .map_err(WorkflowMigrationError::Uncertain)?
        .map_err(WorkflowMigrationError::Refused)
}

pub(crate) struct DriverGeneration {
    pub(crate) worker: WorkerId,
    pub(crate) admission: oneshot::Receiver<Result<(), DriverFailure>>,
    pub(crate) events: DriverEventReceiver,
}

pub(super) struct PendingSessionCreation {
    pub(super) worker: WorkerId,
    pub(super) acknowledgement: std::sync::mpsc::SyncSender<()>,
    pub(super) response: oneshot::Receiver<anyhow::Result<SessionId>>,
}

impl std::fmt::Display for DriverFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for DriverFailure {}

impl DriverFailure {
    pub(crate) fn internal(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind: DriverFailureKind::Internal,
        }
    }

    pub(crate) fn from_engine_error(error: &anyhow::Error) -> Self {
        if error
            .chain()
            .any(|cause| cause.is::<crate::shutdown::ServerStopping>())
        {
            return Self {
                message: error.to_string(),
                kind: DriverFailureKind::WorkerUnavailable,
            };
        }
        if error
            .chain()
            .any(|source| source.is::<nxrt_preprocess::image::InvalidEncodedImage>())
        {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        #[cfg(feature = "native-backend")]
        if error.chain().any(|source| {
            source.is::<nxrt_engine::multimodal::windowed_image::WindowedImageKvLimitExceeded>()
        }) {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if error
            .chain()
            .any(|source| source.is::<nxrt_engine::ProcessorConfigurationError>())
        {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if error
            .chain()
            .any(|source| source.is::<nxrt_engine::ContextLimitError>())
        {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if let Some(prefix) = error
            .chain()
            .find_map(|source| source.downcast_ref::<nxrt_engine::ConstraintPrefixError>())
        {
            return Self {
                message: prefix.to_string(),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if error.is::<nxrt_engine::decision::DecisionPreparationError>() {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if let Some(limit) = error.chain().find_map(|source| {
            source.downcast_ref::<nxrt_engine::decision::DecisionInputLimitError>()
        }) {
            return Self {
                message: limit.to_string(),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if let Some(limit) = error.chain().find_map(|source| {
            source.downcast_ref::<nxrt_engine::transcription::TranscriptionLimitError>()
        }) {
            return Self {
                message: limit.to_string(),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        let memory_overload = nxrt_engine::decoded_text_resource_limit(error)
            || error.chain().any(|source| {
                matches!(
                    source.downcast_ref::<SchedulerAdmissionError>(),
                    Some(SchedulerAdmissionError::ByteBudget { .. })
                ) || matches!(
                    source.downcast_ref::<nxrt_memory_api::MemoryError>(),
                    Some(
                        nxrt_memory_api::MemoryError::TierExhausted { .. }
                            | nxrt_memory_api::MemoryError::CapacityUnavailable { .. },
                    )
                )
            });
        let capability = nxrt_engine::package_execution_error(error);
        Self {
            // Anyhow's Display shows only the outermost context, which for a
            // decode failure is the generic "forward pass failed" wrapper. The
            // alternate form keeps the whole chain, and this message is the
            // only thing the client ever sees.
            message: match &capability {
                // A capability refusal already says exactly what happened; the
                // chain would add the interpreter frames it happened in, which
                // are not the caller's business.
                Some(capability) => capability.to_string(),
                None => format!("{error:#}"),
            },
            kind: match (capability, memory_overload) {
                (Some(capability), _) => DriverFailureKind::PackageExecution(capability),
                (None, true) => DriverFailureKind::MemoryOverload,
                (None, false) => DriverFailureKind::Internal,
            },
        }
    }

    fn from_worker_unavailable(error: WorkerUnavailable) -> Self {
        Self {
            message: error.to_string(),
            kind: DriverFailureKind::WorkerUnavailable,
        }
    }
}

#[derive(Debug)]
pub(crate) enum GenerateSubmitError {
    Overloaded,
    DriverStopped,
    Failed(DriverFailure),
}

pub(super) fn generate_submit_worker_error(error: WorkerUnavailable) -> GenerateSubmitError {
    match error {
        WorkerUnavailable::Busy(_) => GenerateSubmitError::Overloaded,
        WorkerUnavailable::Failed(_) | WorkerUnavailable::ForeignInstance { .. } => {
            GenerateSubmitError::Failed(DriverFailure::from_worker_unavailable(error))
        }
        WorkerUnavailable::Unknown { .. } | WorkerUnavailable::Stopped(_) => {
            GenerateSubmitError::DriverStopped
        }
    }
}

pub(super) struct DriverRoute {
    pub(super) admission: Option<oneshot::Sender<Result<(), DriverFailure>>>,
    pub(super) events: DriverEventSender,
    pub(super) _permit: WorkerPermit,
    /// Held for as long as the row is: a route that is retired, rejected, or
    /// abandoned mid-stream drops it, and the session is leasable again.
    pub(super) _lease: Option<SessionLeaseGuard>,
    pub(super) metrics: GenerationMetrics,
}

pub(super) struct PendingGeneration {
    pub(super) request: GenerateRequest,
    pub(super) tool_call_policy: ToolCallPolicy,
    pub(super) delivery_mode: GenerationDelivery,
    pub(super) lease: Option<SessionLeaseGuard>,
    pub(super) admission: oneshot::Sender<Result<(), DriverFailure>>,
    pub(super) events: DriverEventSender,
    pub(super) permit: WorkerPermit,
}

pub(crate) struct WorkerPermit {
    pub(super) _admission: OwnedSemaphorePermit,
    pub(super) _turn: WorkerTurnGuard,
    pub(super) execution_request: nxrt_engine::execution_metrics::ExecutionRequest,
}

impl WorkerPermit {
    pub(super) fn new(
        admission: OwnedSemaphorePermit,
        turn: WorkerTurnGuard,
        metrics: &Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
    ) -> Self {
        Self {
            _admission: admission,
            _turn: turn,
            execution_request: metrics.queued(),
        }
    }

    pub(super) fn start(&mut self) {
        if let Err(error) = self.execution_request.start() {
            tracing::error!(%error, "execution metrics coverage unavailable");
        }
    }
    #[cfg(test)]
    pub(crate) fn untracked(admission: OwnedSemaphorePermit) -> Self {
        let (commands, _rx) = mpsc::channel(1);
        let pool = WorkerPool::single(WorkerHandle::detached(WorkerId::PRIMARY, commands));
        Self::new(
            admission,
            pool.reserve_turn(WorkerId::PRIMARY)
                .expect("detached test worker is reachable"),
            &Arc::new(Default::default()),
        )
    }
}

#[derive(Clone, Copy)]
pub(super) struct MicrobatchAdmission<'a> {
    pub(super) stopping: &'a std::sync::atomic::AtomicBool,
    pub(super) max_queue_depth: usize,
    pub(super) generation_capacity: &'a Semaphore,
    pub(super) worker_count: usize,
}
