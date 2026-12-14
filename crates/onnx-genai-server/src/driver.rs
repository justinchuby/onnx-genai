use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

use anyhow::Context;
use onnx_genai_engine::{
    BatchingCapability, ContinuousBatchAdmission, ContinuousBatchEvent, ContinuousBatchHandle,
    ContinuousBatchManager, EmbeddingOptions, EncodedAudio, EngineGovernorError,
    EngineMemoryAccounting, FimConfig, GenerationControl, GovernorSnapshot, KvNotApplicable,
    KvTelemetry, MemoryStrategyPlan, OrtEngineWorkerFactory, PipelineGenerateRequest,
    ResourceLimit, SchedulerAdmissionError, ToolCallPolicy,
};
use onnx_genai_engine::{
    Engine, GenerateOptions, GenerateRequest, GenerateResult, GenerateToken, SessionId, TokenId,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

use crate::image_generation::{ImageExecutionRequest, ProducedImage};
use crate::lease::{ModelKey, ModelSessionPlacement, SessionLeaseGuard};
use crate::metrics::GenerationMetrics;
use crate::worker::ModelInstanceId;
use crate::worker::{
    SessionCloseAccounting, SessionPlacement, SessionPlacementReservation, WorkerHandle, WorkerId,
    WorkerPool, WorkerStartError, WorkerStatusSnapshot, WorkerTurnGuard, WorkerUnavailable,
};
use crate::worker_backing::WorkerBacking;
use crate::world_model::{ProducedTensor, ProducedWorldOutput, WorldExecutionRequest};
use onnx_genai_engine::multimodal::MultimodalInput;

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

const DRIVER_OUTPUT_BUFFER: usize = 16;
const MICROBATCH_MIN_WAIT: Duration = Duration::from_millis(2);
const MICROBATCH_MAX_WAIT: Duration = Duration::from_millis(12);
const MICROBATCH_SETTLE_WAIT: Duration = Duration::from_millis(1);
const MICROBATCH_POLL_WAIT: Duration = Duration::from_micros(250);

pub(crate) enum OwnerEngineWorkerFactory {
    Ort(Arc<OrtEngineWorkerFactory>),
    NativeCpu(Box<onnx_genai_engine::NativeCpuEngineWorkerFactory>),
    Serial { reason: String },
}
impl OwnerEngineWorkerFactory {
    fn build_worker(&self) -> anyhow::Result<Engine> {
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
    physical_bytes: Option<u64>,
    opaque_runtime_bytes: Option<u64>,
}
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct WorkerPolicyResolution {
    pub(crate) requested: crate::ParallelWorkerCount,
    pub(crate) resolved: usize,
    pub(crate) reason: String,
    pub(crate) backing: Option<PoolBackingReport>,
}
impl WorkerPolicyResolution {
    fn resolve(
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

#[derive(Clone)]
pub(crate) struct EngineDriver {
    stopping: Arc<std::sync::atomic::AtomicBool>,
    /// The owner threads that execute the model. Every command
    /// names the worker it must reach rather than assuming there is only one.
    pub(crate) workers: WorkerPool,
    pub(crate) parallel_policy: WorkerPolicyResolution,
    execution_metrics: Arc<onnx_genai_engine::execution_metrics::ExecutionMetrics>,
    pub(crate) adapters: Option<Arc<crate::lora::LoraState>>,
    pub(crate) native_slots: Arc<WorkerBacking<Option<Arc<crate::slots::NativeSlot>>>>,
    /// Which model this engine was loaded as, bound once by
    /// [`ModelHandle::new`](crate::registry::ModelHandle::new).
    ///
    /// The routing layer's lease and session maps span every loaded model, and
    /// a placement is only unique within one engine, so every key they build
    /// has to name the model too. Reading that name off the driver — rather
    /// than off whatever id the caller was carrying — is what makes the key a
    /// caller cannot get wrong.
    pub(crate) model: ModelKey,
    pub(crate) generation_capacity: Arc<Semaphore>,
    pub(crate) generation_capacity_size: u32,
    /// Lock-free mirror of the KV page pool, readable during a generation.
    pub(crate) kv_telemetry: Arc<KvTelemetry>,
    /// Latest engine-ledger snapshot, readable without a driver-thread round trip.
    pub(crate) resource_snapshot: Arc<Mutex<Option<GovernorSnapshot>>>,
    pub(crate) memory_strategy_plan: Arc<MemoryStrategyPlan>,
    /// Live model-wide device/host/disk ledgers shared by every worker.
    pub(crate) memory_accounting: Option<EngineMemoryAccounting>,
    /// Honest, decode-path-sourced batching report for this engine, resolved at
    /// startup. Surfaced over `/v1/resources` and `/v1/debug/kv` so an operator
    /// sees `batch_supported=false` / effective max batch = 1 directly instead of
    /// inferring it from a debug-level "using per-request engine path" log line.
    pub(crate) batching: Arc<BatchingReport>,
    /// What the loaded package's serialized workflow says, read once at
    /// startup. Facts about the document, not about which executor runs it.
    pub(crate) workflow_facts: WorkflowFacts,
    pub(crate) runtime_sampling: bool,
    /// Actual loaded owner fact, not the requested backend or workflow shape.
    #[cfg(feature = "native-backend")]
    pub(crate) has_native_decode_session: bool,
    /// Exact mode resolved by the loaded owner, not inferred from CLI defaults.
    pub(crate) speculation: crate::speculation::ResolvedSpeculation,
    pub(crate) reranking: Option<Arc<onnx_genai_metadata::task_profiles::RerankingContract>>,
    pub(crate) decision: Option<Arc<onnx_genai_metadata::decision::DecisionContract>>,
    pub(crate) transcription:
        Option<Arc<onnx_genai_metadata::transcription::TranscriptionContract>>,
    pub(crate) realtime: Option<Arc<onnx_genai_metadata::realtime::RealtimeContract>>,
    /// One lock-free KV mirror per worker. The legacy aggregate fields continue
    /// to report worker 0; debug/status expose this full list.
    pub(crate) worker_kv_telemetry: Arc<WorkerBacking<Arc<KvTelemetry>>>,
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
    pub(crate) kv: onnx_genai_engine::KvTelemetrySnapshot,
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
    fn from_capability(capability: &BatchingCapability, requested: usize) -> Self {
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
    pub(crate) result: oneshot::Receiver<Result<onnx_genai_engine::PrefillResult, DriverFailure>>,
}

/// A child placement awaiting registry publication. Its acknowledgement keeps
/// the worker's actual source lease alive. Dropping this value closes the
/// unpublished child on that worker, independently of async route cancellation.
#[must_use = "commit registry publication or cancel/drop the unpublished child"]
pub(crate) struct SessionForkPublication {
    placement: SessionPlacement,
    acknowledgement: std::sync::mpsc::SyncSender<()>,
    completion: oneshot::Receiver<anyhow::Result<ForkPublicationOutcome>>,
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
    async fn finish(self, expected: ForkPublicationOutcome) -> anyhow::Result<()> {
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
    Switch(onnx_genai_engine::SpeculativeMode),
    Attach {
        kind: onnx_genai_engine::SpeculativeSidecarKind,
        path: std::path::PathBuf,
        activate: Option<onnx_genai_engine::SpeculativeMode>,
    },
    Detach {
        kind: onnx_genai_engine::SpeculativeSidecarKind,
    },
}

pub(crate) enum DriverCommand {
    Shutdown,
    SpeculativeControl {
        operation: SpeculativeControlOp,
        response: oneshot::Sender<anyhow::Result<onnx_genai_engine::SpeculativePoolStatus>>,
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
        position: onnx_genai_engine::SessionPosition,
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
        limits: onnx_genai_engine::WorkflowStateFileLimits,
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
        limits: onnx_genai_engine::WorkflowStateFileLimits,
        response: oneshot::Sender<anyhow::Result<(SessionLeaseGuard, SessionPlacement)>>,
    },
    SessionTokenCount {
        session_id: SessionId,
        response: tokio::sync::oneshot::Sender<anyhow::Result<usize>>,
    },
    /// Tokens this session will put in front of the next turn's prompt.
    SessionPrefillCarry {
        session_id: SessionId,
        response:
            tokio::sync::oneshot::Sender<anyhow::Result<onnx_genai_engine::SessionPrefillCarry>>,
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
        input: Option<MultimodalInput>,
        admission: oneshot::Sender<Result<(), DriverFailure>>,
        events: DriverEventSender,
        permit: WorkerPermit,
    },
    #[cfg(feature = "native-backend")]
    StreamSpeech {
        request: Box<GenerateRequest>,
        audio_output: String,
        format: onnx_genai_engine::AudioOutputFormat,
        authority: onnx_genai_engine::pipeline::StreamingGenerationControl,
        admission:
            oneshot::Sender<Result<onnx_genai_engine::pipeline::AudioStreamFormat, DriverFailure>>,
        events: mpsc::Sender<SpeechEvent>,
        permit: WorkerPermit,
    },
    SynthesizeSpeech {
        request: Box<GenerateRequest>,
        audio_output: String,
        format: onnx_genai_engine::AudioOutputFormat,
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
        request: onnx_genai_engine::PrefillRequest,
        admission: oneshot::Sender<Result<(), DriverFailure>>,
        control: GenerationControl,
        reply: oneshot::Sender<Result<onnx_genai_engine::PrefillResult, DriverFailure>>,
        permit: WorkerPermit,
    },
    Transcribe {
        request: Box<onnx_genai_engine::transcription::PreparedTranscription>,
        reply:
            oneshot::Sender<anyhow::Result<onnx_genai_engine::transcription::TranscriptionResult>>,
        permit: WorkerPermit,
    },
    Decide {
        request: Box<onnx_genai_engine::decision::PreparedDecision>,
        reply: oneshot::Sender<anyhow::Result<onnx_genai_engine::decision::DecisionResult>>,
        permit: WorkerPermit,
    },
    DecideBatch {
        request: Box<onnx_genai_engine::decision::DecisionBatchRequest>,
        control: GenerationControl,
        reply: oneshot::Sender<anyhow::Result<onnx_genai_engine::decision::DecisionBatchResult>>,
        permit: WorkerPermit,
    },
    ScorePair {
        pair: Box<onnx_genai_engine::ranking::PreparedRerankingPair>,
        reply: oneshot::Sender<anyhow::Result<onnx_genai_engine::ranking::RerankingScore>>,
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
        tokio::sync::oneshot::Sender<Vec<(&'static str, onnx_runtime_memory_api::Tier, u64)>>,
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
    PromptProgress(onnx_genai_engine::pipeline::PromptProgress),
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
    PackageExecution(onnx_genai_engine::PackageExecutionError),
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
    Batch(onnx_genai_engine::CommittedTokenBatch),
}
impl From<DriverEvent> for QueuedDriverEvent {
    fn from(frame: DriverEvent) -> Self {
        Self::Frame(frame)
    }
}
#[derive(Clone)]
pub(crate) struct DriverEventSender(mpsc::Sender<QueuedDriverEvent>);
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
    receiver: mpsc::Receiver<QueuedDriverEvent>,
    pending: Option<onnx_genai_engine::CommittedTokenEvents>,
}
impl DriverEventReceiver {
    fn pending_token(&mut self) -> Option<DriverEvent> {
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
struct NativeBatchSink {
    events: DriverEventSender,
    metrics: std::sync::Arc<std::sync::Mutex<GenerationMetrics>>,
}
#[cfg(feature = "native-backend")]
struct NativeBatchPermit {
    permit: mpsc::OwnedPermit<QueuedDriverEvent>,
    metrics: std::sync::Arc<std::sync::Mutex<GenerationMetrics>>,
}
#[cfg(feature = "native-backend")]
impl onnx_genai_engine::TokenBatchPermit for NativeBatchPermit {
    fn publish(self: Box<Self>, batch: onnx_genai_engine::CommittedTokenBatch) {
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
impl onnx_genai_engine::TokenBatchSink for NativeBatchSink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn onnx_genai_engine::TokenBatchPermit>> {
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
    Batch(onnx_genai_engine::pipeline::CommittedPcmBatch),
    Error(DriverFailure),
    Finished,
}

/// Owns cancellation and the driver until the raw response body is dropped.
/// One pending batch iterator may coexist with the bounded channel.
#[cfg(feature = "native-backend")]
pub(crate) struct DriverSpeechStream {
    receiver: mpsc::Receiver<SpeechEvent>,
    pending: Option<<onnx_genai_engine::pipeline::CommittedPcmBatch as IntoIterator>::IntoIter>,
    admission: Option<
        oneshot::Receiver<Result<onnx_genai_engine::pipeline::AudioStreamFormat, DriverFailure>>,
    >,
    authority: onnx_genai_engine::pipeline::StreamingGenerationControl,
    _driver: EngineDriver,
    enqueue_pending: bool,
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
    ) -> Result<onnx_genai_engine::pipeline::AudioStreamFormat, GenerateSubmitError> {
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
struct NativePcmSink {
    events: mpsc::Sender<SpeechEvent>,
}
#[cfg(feature = "native-backend")]
struct NativePcmPermit {
    permit: mpsc::OwnedPermit<SpeechEvent>,
}
#[cfg(feature = "native-backend")]
impl onnx_genai_engine::pipeline::PcmBatchPermit for NativePcmPermit {
    fn publish(self: Box<Self>, batch: onnx_genai_engine::pipeline::CommittedPcmBatch) {
        self.permit.send(SpeechEvent::Batch(batch));
    }
}
#[cfg(feature = "native-backend")]
impl onnx_genai_engine::pipeline::PcmBatchSink for NativePcmSink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn onnx_genai_engine::pipeline::PcmBatchPermit>> {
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
fn deliver_speech_event(events: &mpsc::Sender<SpeechEvent>, mut event: SpeechEvent) {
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
fn migration_ack<T>(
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

struct PendingSessionCreation {
    worker: WorkerId,
    acknowledgement: std::sync::mpsc::SyncSender<()>,
    response: oneshot::Receiver<anyhow::Result<SessionId>>,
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
            .any(|source| source.is::<onnx_genai_preprocess::image::InvalidEncodedImage>())
        {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if error
            .chain()
            .any(|source| source.is::<onnx_genai_engine::ProcessorConfigurationError>())
        {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if error
            .chain()
            .any(|source| source.is::<onnx_genai_engine::ContextLimitError>())
        {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if let Some(prefix) = error
            .chain()
            .find_map(|source| source.downcast_ref::<onnx_genai_engine::ConstraintPrefixError>())
        {
            return Self {
                message: prefix.to_string(),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if error.is::<onnx_genai_engine::decision::DecisionPreparationError>() {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if let Some(limit) = error.chain().find_map(|source| {
            source.downcast_ref::<onnx_genai_engine::decision::DecisionInputLimitError>()
        }) {
            return Self {
                message: limit.to_string(),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if let Some(limit) = error.chain().find_map(|source| {
            source.downcast_ref::<onnx_genai_engine::transcription::TranscriptionLimitError>()
        }) {
            return Self {
                message: limit.to_string(),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        let memory_overload = onnx_genai_engine::decoded_text_resource_limit(error)
            || error.chain().any(|source| {
                matches!(
                    source.downcast_ref::<SchedulerAdmissionError>(),
                    Some(SchedulerAdmissionError::ByteBudget { .. })
                ) || matches!(
                    source.downcast_ref::<onnx_runtime_memory_api::MemoryError>(),
                    Some(
                        onnx_runtime_memory_api::MemoryError::TierExhausted { .. }
                            | onnx_runtime_memory_api::MemoryError::CapacityUnavailable { .. },
                    )
                )
            });
        let capability = onnx_genai_engine::package_execution_error(error);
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

fn generate_submit_worker_error(error: WorkerUnavailable) -> GenerateSubmitError {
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

struct DriverRoute {
    admission: Option<oneshot::Sender<Result<(), DriverFailure>>>,
    events: DriverEventSender,
    _permit: WorkerPermit,
    /// Held for as long as the row is: a route that is retired, rejected, or
    /// abandoned mid-stream drops it, and the session is leasable again.
    _lease: Option<SessionLeaseGuard>,
    metrics: GenerationMetrics,
}

struct PendingGeneration {
    request: GenerateRequest,
    tool_call_policy: ToolCallPolicy,
    delivery_mode: GenerationDelivery,
    lease: Option<SessionLeaseGuard>,
    admission: oneshot::Sender<Result<(), DriverFailure>>,
    events: DriverEventSender,
    permit: WorkerPermit,
}

pub(crate) struct WorkerPermit {
    _admission: OwnedSemaphorePermit,
    _turn: WorkerTurnGuard,
    execution_request: onnx_genai_engine::execution_metrics::ExecutionRequest,
}

impl WorkerPermit {
    fn new(
        admission: OwnedSemaphorePermit,
        turn: WorkerTurnGuard,
        metrics: &Arc<onnx_genai_engine::execution_metrics::ExecutionMetrics>,
    ) -> Self {
        Self {
            _admission: admission,
            _turn: turn,
            execution_request: metrics.queued(),
        }
    }

    fn start(&mut self) {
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
struct MicrobatchAdmission<'a> {
    stopping: &'a std::sync::atomic::AtomicBool,
    max_queue_depth: usize,
    generation_capacity: &'a Semaphore,
    worker_count: usize,
}

/// State constructed, used, and destroyed entirely inside one worker thread.
///
/// `DropProbe` is `()` in production. Tests use the final field to observe that
/// the preceding `Engine` has already been dropped on the worker thread.
struct EngineWorkerState<DropProbe> {
    stopping: Arc<std::sync::atomic::AtomicBool>,
    native_slot: Option<Arc<crate::slots::NativeSlot>>,
    engine: Engine,
    commands: Option<mpsc::Receiver<DriverCommand>>,
    continuous_batch_supported: bool,
    max_batch: usize,
    max_queue_depth: usize,
    generation_capacity: Arc<Semaphore>,
    resource_snapshot: Arc<Mutex<Option<GovernorSnapshot>>>,
    worker_count: usize,
    _not_send: std::marker::PhantomData<std::rc::Rc<()>>,
    _drop_probe: DropProbe,
    _execution_observation: onnx_genai_engine::execution_metrics::WorkerObservation,
}

struct EngineWorkerReady {
    adapters: Option<Arc<crate::lora::LoraState>>,
    native_slot: Option<Arc<crate::slots::NativeSlot>>,
    batching: Arc<BatchingReport>,
    kv_telemetry: Arc<KvTelemetry>,
    resource_snapshot: Arc<Mutex<Option<GovernorSnapshot>>>,
    memory_strategy_plan: Arc<MemoryStrategyPlan>,
    memory_accounting: Option<EngineMemoryAccounting>,
    workflow_facts: WorkflowFacts,
    runtime_sampling: bool,
    #[cfg(feature = "native-backend")]
    has_native_decode_session: bool,
    speculation: crate::speculation::ResolvedSpeculation,
    reranking: Option<Arc<onnx_genai_metadata::task_profiles::RerankingContract>>,
    decision: Option<Arc<onnx_genai_metadata::decision::DecisionContract>>,
    transcription: Option<Arc<onnx_genai_metadata::transcription::TranscriptionContract>>,
    realtime: Option<Arc<onnx_genai_metadata::realtime::RealtimeContract>>,
}

/// Owned scheduling and observation authority installed on an engine worker.
struct WorkerPoolStorage {
    handles: WorkerBacking<Arc<WorkerHandle>>,
    ready: WorkerBacking<EngineWorkerReady>,
    telemetry: WorkerBacking<Arc<KvTelemetry>>,
    slots: WorkerBacking<Option<Arc<crate::slots::NativeSlot>>>,
    report: PoolBackingReport,
}
impl WorkerPoolStorage {
    fn allocate(engine: &Engine, count: usize) -> anyhow::Result<Self> {
        let scope = engine.external_host_allocation_scope().context(
            "obtain the loaded Engine's canonical Host/process scope for serving metadata",
        )?;
        // Admit the complete real backing cohort before allocating any of it.
        let handles = WorkerBacking::admit(&scope, count, "worker handle table")?;
        let ready = WorkerBacking::admit(&scope, count, "worker readiness table")?;
        let telemetry = WorkerBacking::admit(&scope, count, "worker KV observation table")?;
        let slots = WorkerBacking::admit(&scope, count, "physical Native slot table")?;
        let retained_payload_bytes = handles
            .bytes()
            .checked_add(telemetry.bytes())
            .and_then(|bytes| bytes.checked_add(slots.bytes()))
            .context("worker pool retained payload arithmetic overflow; reduce --parallel")?;
        let report = PoolBackingReport {
            retained_payload_bytes,
            startup_readiness_payload_bytes: ready.bytes(),
            physical_bytes: None,
            opaque_runtime_bytes: None,
        };
        Ok(Self {
            handles: handles.allocate()?,
            ready: ready.allocate()?,
            telemetry: telemetry.allocate()?,
            slots: slots.allocate()?,
            report,
        })
    }
}
struct StartingWorkers(Option<WorkerBacking<Arc<WorkerHandle>>>, ModelInstanceId);
impl StartingWorkers {
    fn push(&mut self, worker: Arc<WorkerHandle>) -> anyhow::Result<()> {
        if let Err(error) = self
            .0
            .as_mut()
            .expect("startup backing retained until commit")
            .push(Arc::clone(&worker))
        {
            worker.shutdown();
            return Err(error);
        }
        Ok(())
    }
    fn commit(mut self) -> WorkerPool {
        WorkerPool::new(self.0.take().expect("startup backing commits once"), self.1)
    }
}
impl Drop for StartingWorkers {
    fn drop(&mut self) {
        if let Some(handles) = self.0.take()
            && !handles.is_empty()
        {
            WorkerPool::new(handles, self.1).shutdown();
        }
    }
}

struct EngineWorkerConfig {
    stopping: Arc<std::sync::atomic::AtomicBool>,
    max_batch: usize,
    max_queue_depth: usize,
    generation_capacity: Arc<Semaphore>,
    worker_count: usize,
    observation: onnx_genai_engine::execution_metrics::ExecutionObservation,
}

fn prepare_engine_worker<DropProbe>(
    mut engine: Engine,
    rx: mpsc::Receiver<DriverCommand>,
    drop_probe: DropProbe,
    config: EngineWorkerConfig,
) -> anyhow::Result<(EngineWorkerState<DropProbe>, EngineWorkerReady)> {
    let EngineWorkerConfig {
        stopping,
        max_batch,
        max_queue_depth,
        generation_capacity,
        worker_count,
        observation,
    } = config;
    let embedding_service = engine.embedding_adapter_service()?;
    let adapters = engine
        .adapter_service()
        .or(embedding_service)
        .map(|contract| {
            crate::lora::LoraState::new(
                contract,
                crate::lora::AdapterCapabilities {
                    generation: engine.adapter_service().is_some(),
                    sessions: engine.adapter_service().is_some()
                        && engine.supports_adapter_sessions(),
                    embeddings: embedding_service.is_some(),
                },
                engine.startup_adapter_selection(),
            )
        })
        .transpose()?;
    let transcription =
        onnx_genai_metadata::transcription::transcription_contract(engine.metadata())
            .map_err(anyhow::Error::msg)?
            .map(Arc::new);
    let decision =
        onnx_genai_metadata::decision::decision_contract(engine.metadata())?.map(Arc::new);
    let realtime = onnx_genai_metadata::realtime::realtime_contract(engine.metadata())
        .map_err(anyhow::Error::msg)?
        .map(Arc::new);
    let reranking =
        onnx_genai_metadata::task_profiles::reranking_contract(engine.metadata())?.map(Arc::new);
    let batching = Arc::new(BatchingReport::from_capability(
        &engine.batching_capability(),
        max_batch,
    ));
    let effective_max_batch = batching.effective_max_batch;
    let continuous_batch_supported = engine.continuous_batch_manager(effective_max_batch).is_ok();
    let memory_accounting = Some(engine.governor().memory_accounting());
    let kv_telemetry = Arc::new(KvTelemetry::default());
    if engine.attach_kv_telemetry(Arc::clone(&kv_telemetry)) {
        kv_telemetry.set_applicable();
    } else {
        kv_telemetry.set_not_applicable(KvNotApplicable::CacheCannotPage);
    }
    let memory_strategy_plan = Arc::new(engine.memory_strategy_plan().clone());
    let workflow_facts = WorkflowFacts {
        components: engine.workflow_component_count(),
        graph_components: engine.workflow_graph_component_count(),
        declares_generation_loop: engine.workflow_declares_generation_loop(),
    };
    let resource_snapshot = Arc::new(Mutex::new(Some(engine.resource_snapshot())));
    let runtime_sampling = engine.supports_runtime_sampling();
    #[cfg(feature = "native-backend")]
    let has_native_decode_session = engine.decode_backend()
        == onnx_genai_engine::EngineDecodeBackend::Native
        && engine.has_native_decode_session();
    let speculation =
        crate::speculation::ResolvedSpeculation::from_mode(engine.resolved_speculative_mode());
    #[cfg(feature = "native-backend")]
    let native_slot = crate::slots::NativeSlot::from_engine(&engine);
    #[cfg(not(feature = "native-backend"))]
    let native_slot = None;
    let ready = EngineWorkerReady {
        adapters,
        native_slot: native_slot.clone(),
        batching,
        kv_telemetry,
        resource_snapshot: Arc::clone(&resource_snapshot),
        memory_strategy_plan,
        memory_accounting,
        workflow_facts,
        runtime_sampling,
        #[cfg(feature = "native-backend")]
        has_native_decode_session,
        speculation,
        reranking,
        decision,
        transcription,
        realtime,
    };
    Ok((
        EngineWorkerState {
            stopping,
            native_slot,
            engine,
            commands: Some(rx),
            continuous_batch_supported,
            max_batch: effective_max_batch,
            max_queue_depth,
            generation_capacity,
            resource_snapshot,
            worker_count,
            _not_send: std::marker::PhantomData,
            _drop_probe: drop_probe,
            _execution_observation: observation.enter_worker(),
        },
        ready,
    ))
}

fn worker_start_error(error: WorkerStartError<anyhow::Error>) -> anyhow::Error {
    match error {
        WorkerStartError::ThreadSpawn(error) => {
            anyhow::Error::new(error).context("failed to spawn engine worker thread")
        }
        WorkerStartError::Initialization(error) => {
            error.context("engine worker initialization failed")
        }
        WorkerStartError::InitializationPanicked(message) => {
            anyhow::anyhow!("engine worker initialization panicked: {message}")
        }
        WorkerStartError::InitializationChannelClosed => {
            anyhow::anyhow!("engine worker exited before reporting initialization")
        }
    }
}

impl EngineDriver {
    /// Construct the complete detached registry fixture inside the driver owner.
    /// It has a closed command channel and zero admission capacity, so it cannot
    /// claim execution support; its fresh observation authority is never shared
    /// with another fixture. Keep the authority field private to this module.
    #[cfg(test)]
    pub(crate) fn detached_registry_stub() -> Self {
        let (tx, _rx) = mpsc::channel(1);
        EngineDriver {
            execution_metrics: Arc::new(Default::default()),
            adapters: None,
            native_slots: Arc::new(WorkerBacking::for_test(vec![])),
            parallel_policy: WorkerPolicyResolution::resolve(crate::ParallelWorkerCount::ONE, None)
                .unwrap(),
            reranking: None,
            decision: None,
            transcription: None,
            realtime: None,
            runtime_sampling: false,
            #[cfg(feature = "native-backend")]
            has_native_decode_session: false,
            speculation: crate::speculation::ResolvedSpeculation::None,
            workflow_facts: crate::driver::WorkflowFacts {
                components: 0,
                graph_components: 0,
                declares_generation_loop: false,
            },
            // A pool of one detached worker: a command channel with no engine
            // thread behind it, so shutting it down joins nothing.
            workers: crate::worker::WorkerPool::single(crate::worker::WorkerHandle::detached(
                crate::worker::WorkerId::PRIMARY,
                tx,
            )),
            model: crate::lease::ModelKey::new(""),
            stopping: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            generation_capacity: Arc::new(Semaphore::new(0)),
            generation_capacity_size: 0,
            // A test double drives no engine, so there is no pool to
            // mirror. Left in the default `Unknown` state rather than
            // asserted not-applicable: nothing here has determined a
            // decode path, and "pending" is the only claim that holds.
            kv_telemetry: Default::default(),
            worker_kv_telemetry: Arc::new(WorkerBacking::for_test(vec![Default::default()])),
            resource_snapshot: Default::default(),
            memory_strategy_plan: Arc::new(onnx_genai_engine::MemoryStrategyPlan::unknown(
                0,
                None,
                "registry test stub",
            )),
            memory_accounting: None,
            // A stub drives no engine, so it advertises the honest "no
            // batching" report used by every non-batching backend.
            batching: Arc::new(crate::driver::BatchingReport::single_sequence_stub()),
        }
    }

    /// Start one worker and construct its engine inside that OS thread.
    ///
    /// The construction closure may return a small, `Send`-safe payload derived
    /// from the engine for the surrounding model handle. The engine itself
    /// never crosses the thread boundary.
    pub(crate) fn start<Ready, Build>(
        build_engine: Build,
        max_batch: usize,
        max_queue_depth: usize,
        execution_metrics: Arc<onnx_genai_engine::execution_metrics::ExecutionMetrics>,
    ) -> anyhow::Result<(Self, Ready)>
    where
        Ready: Send + 'static,
        Build: FnOnce() -> anyhow::Result<(Engine, Ready)> + Send + 'static,
    {
        Self::start_inner(
            move || {
                let (engine, ready) = build_engine()?;
                Ok((engine, ready, None))
            },
            crate::ParallelWorkerCount::ONE,
            max_batch,
            max_queue_depth,
            (),
            Arc::new(|_| Ok(())),
            execution_metrics,
        )
    }

    /// Start an opt-in pool whose first worker loads the shared immutable ORT
    /// resources and whose remaining workers construct only worker-local state
    /// from that factory.
    pub(crate) fn start_workers<Ready, Build>(
        build_engine: Build,
        worker_policy: crate::ParallelWorkerCount,
        max_batch: usize,
        max_queue_depth: usize,
        execution_metrics: Arc<onnx_genai_engine::execution_metrics::ExecutionMetrics>,
    ) -> anyhow::Result<(Self, Ready)>
    where
        Ready: Send + 'static,
        Build: FnOnce() -> anyhow::Result<(Engine, Ready, Arc<OwnerEngineWorkerFactory>)>
            + Send
            + 'static,
    {
        Self::start_inner(
            move || {
                let (engine, ready, factory) = build_engine()?;
                Ok((engine, ready, Some(factory)))
            },
            worker_policy,
            max_batch,
            max_queue_depth,
            (),
            Arc::new(|_| Ok(())),
            execution_metrics,
        )
    }

    fn start_inner<Ready, Build, DropProbe>(
        build_engine: Build,
        worker_policy: crate::ParallelWorkerCount,
        max_batch: usize,
        max_queue_depth: usize,
        drop_probe: DropProbe,
        before_additional_worker: Arc<dyn Fn(WorkerId) -> anyhow::Result<()> + Send + Sync>,
        execution_metrics: Arc<onnx_genai_engine::execution_metrics::ExecutionMetrics>,
    ) -> anyhow::Result<(Self, Ready)>
    where
        Ready: Send + 'static,
        Build: FnOnce() -> anyhow::Result<(Engine, Ready, Option<Arc<OwnerEngineWorkerFactory>>)>
            + Send
            + 'static,
        DropProbe: Send + 'static,
    {
        anyhow::ensure!(
            max_queue_depth > 0 && max_queue_depth <= Semaphore::MAX_PERMITS,
            "max_queue_depth {max_queue_depth} is outside Tokio's supported nonzero admission range; choose 1..={}",
            Semaphore::MAX_PERMITS
        );
        worker_policy.get().checked_mul(max_queue_depth).context("--parallel multiplied by max_queue_depth overflows queued command capacity; reduce workers or queue depth")?;
        let model_instance = ModelInstanceId::allocate()?;
        let (commands, rx) = mpsc::channel(max_queue_depth);
        let stopping = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let primary_stopping = stopping.clone();
        let generation_capacity = Arc::new(Semaphore::new(max_queue_depth));
        let driver_capacity = generation_capacity.clone();
        let worker_id = WorkerId::PRIMARY;
        let primary_metrics = Arc::clone(&execution_metrics);
        let (worker, (ready_payload, factory, worker_ready, parallel_policy, storage)) =
            WorkerHandle::spawn(
                worker_id,
                format!("onnx-genai-batch-driver-{worker_id}"),
                commands,
                move || -> anyhow::Result<_> {
                    let (engine, ready_payload, factory) = build_engine().with_context(|| {
                        format!("failed to construct engine on worker {worker_id}")
                    })?;
                    let mut parallel_policy =
                        WorkerPolicyResolution::resolve(worker_policy, factory.as_deref())?;
                    let worker_count = parallel_policy.resolved;
                    let storage = WorkerPoolStorage::allocate(&engine, worker_count)?;
                    parallel_policy.backing = Some(storage.report.clone());
                    let (state, worker_ready) = prepare_engine_worker(
                        engine,
                        rx,
                        drop_probe,
                        EngineWorkerConfig {
                            stopping: primary_stopping,
                            max_batch,
                            max_queue_depth,
                            generation_capacity: driver_capacity,
                            worker_count,
                            observation:
                                onnx_genai_engine::execution_metrics::ExecutionObservation::Enabled(
                                    primary_metrics,
                                ),
                        },
                    )?;
                    Ok((
                        state,
                        (
                            ready_payload,
                            factory,
                            worker_ready,
                            parallel_policy,
                            storage,
                        ),
                    ))
                },
                run_engine_driver,
            )
            .map_err(worker_start_error)
            .with_context(|| format!("failed to start engine worker {worker_id}"))?;
        let worker_count = parallel_policy.resolved;
        let WorkerPoolStorage {
            handles,
            ready: mut worker_readies,
            telemetry: mut telemetry_backing,
            slots: mut slot_backing,
            report: _,
        } = storage;
        let mut worker_handles = StartingWorkers(Some(handles), model_instance);
        worker_handles.push(worker)?;
        worker_readies.push(worker_ready)?;
        if worker_count > 1 {
            let factory = factory.ok_or_else(|| {
                anyhow::anyhow!(
                    "owner-thread worker factory was not returned for requested worker count {worker_count}"
                )
            })?;
            for index in 1..worker_count {
                let worker_id = WorkerId::new(index);
                let (commands, rx) = mpsc::channel(max_queue_depth);
                let factory = Arc::clone(&factory);
                let driver_capacity = Arc::clone(&generation_capacity);
                let before_additional_worker = Arc::clone(&before_additional_worker);
                let worker_metrics = Arc::clone(&execution_metrics);
                let worker_stopping = stopping.clone();
                let started = WorkerHandle::spawn(
                    worker_id,
                    format!("onnx-genai-batch-driver-{worker_id}"),
                    commands,
                    move || -> anyhow::Result<_> {
                        before_additional_worker(worker_id)?;
                        let engine = factory.build_worker().with_context(|| {
                            format!("failed to construct engine on worker {worker_id}")
                        })?;
                        prepare_engine_worker(
                            engine,
                            rx,
                            (),
                            EngineWorkerConfig {
                                stopping: worker_stopping,
                                max_batch, max_queue_depth, generation_capacity: driver_capacity, worker_count,
                                observation: onnx_genai_engine::execution_metrics::ExecutionObservation::Enabled(worker_metrics),
                            },
                        )
                    },
                    run_engine_driver,
                )
                .map_err(worker_start_error)
                .with_context(|| format!("failed to start engine worker {worker_id}"));
                match started {
                    Ok((worker, ready)) => {
                        worker_handles.push(worker)?;
                        worker_readies.push(ready)?;
                    }
                    Err(error) => {
                        drop(worker_handles);
                        return Err(error.context(format!(
                            "owner-thread worker-pool startup was rolled back after {index} of \
                             {worker_count} worker(s) became ready; reduce --parallel to fit the canonical server memory quota or increase that quota"
                        )));
                    }
                }
            }
        }
        let first_ready = worker_readies
            .first()
            .expect("at least one worker reported ready");
        for (index, ready) in worker_readies.iter().enumerate().skip(1) {
            #[cfg(feature = "native-backend")]
            let native_owner_differs =
                ready.has_native_decode_session != first_ready.has_native_decode_session;
            #[cfg(not(feature = "native-backend"))]
            let native_owner_differs = false;
            if native_owner_differs
                || ready.batching.supported != first_ready.batching.supported
                || ready.batching.effective_max_batch != first_ready.batching.effective_max_batch
                || ready.decision != first_ready.decision
                || ready.reranking != first_ready.reranking
                || ready.speculation != first_ready.speculation
                || ready.workflow_facts.components != first_ready.workflow_facts.components
                || ready.workflow_facts.graph_components
                    != first_ready.workflow_facts.graph_components
            {
                drop(worker_handles);
                anyhow::bail!(
                    "engine worker {index} resolved capabilities that differ from worker 0; \
                     all workers were shut down and the model was not loaded"
                );
            }
        }
        tracing::info!(
            batch_supported = first_ready.batching.supported,
            requested_max_batch = first_ready.batching.requested_max_batch,
            effective_max_batch = first_ready.batching.effective_max_batch,
            reason = %first_ready.batching.reason,
            "resolved batching capability",
        );
        for ready in worker_readies.iter() {
            telemetry_backing.push(Arc::clone(&ready.kv_telemetry))?;
            slot_backing.push(ready.native_slot.clone())?;
        }
        let worker_kv_telemetry = Arc::new(telemetry_backing);
        let native_slots = Arc::new(slot_backing);
        let first_ready = worker_readies.remove_first()?;
        let workers = worker_handles.commit();
        if let Err(error) = workers.bind_stopping(stopping.clone()) {
            workers.shutdown();
            return Err(error);
        }
        tracing::info!(workers = workers.len(), "engine worker pool started",);
        Ok((
            Self {
                // Rebound by `ModelHandle::new`, which is the first thing that
                // knows the id this engine was loaded as.
                model: ModelKey::new(""),
                stopping,
                workers,
                parallel_policy,
                execution_metrics,
                adapters: first_ready.adapters,
                native_slots,
                generation_capacity,
                generation_capacity_size: u32::try_from(max_queue_depth).unwrap_or(u32::MAX),
                kv_telemetry: Arc::clone(&first_ready.kv_telemetry),
                resource_snapshot: first_ready.resource_snapshot,
                memory_strategy_plan: first_ready.memory_strategy_plan,
                memory_accounting: first_ready.memory_accounting,
                batching: first_ready.batching,
                workflow_facts: first_ready.workflow_facts,
                runtime_sampling: first_ready.runtime_sampling,
                #[cfg(feature = "native-backend")]
                has_native_decode_session: first_ready.has_native_decode_session,
                speculation: first_ready.speculation,
                reranking: first_ready.reranking,
                decision: first_ready.decision,
                transcription: first_ready.transcription,
                realtime: first_ready.realtime,
                worker_kv_telemetry,
            },
            ready_payload,
        ))
    }

    #[cfg(test)]
    fn start_with_drop_probe<Ready, Build, DropProbe>(
        build_engine: Build,
        max_batch: usize,
        max_queue_depth: usize,
        drop_probe: DropProbe,
        execution_metrics: Arc<onnx_genai_engine::execution_metrics::ExecutionMetrics>,
    ) -> anyhow::Result<(Self, Ready)>
    where
        Ready: Send + 'static,
        Build: FnOnce() -> anyhow::Result<(Engine, Ready)> + Send + 'static,
        DropProbe: Send + 'static,
    {
        Self::start_inner(
            move || {
                let (engine, ready) = build_engine()?;
                Ok((engine, ready, None))
            },
            crate::ParallelWorkerCount::ONE,
            max_batch,
            max_queue_depth,
            drop_probe,
            Arc::new(|_| Ok(())),
            execution_metrics,
        )
    }

    /// Stop every worker and wait for the engine to be destroyed.
    ///
    /// Idempotent. **Blocking**: callers on an async task must go through
    /// `spawn_blocking`, because this waits for the worker to finish whatever
    /// it is running. When it returns, the engine's ORT sessions, KV pages, and
    /// device allocations have been released on the thread that created them,
    /// and later commands report the stopped owner with a reload remedy.
    pub(crate) fn request_shutdown(&self) {
        self.stopping
            .store(true, std::sync::atomic::Ordering::Release);
        self.generation_capacity.close();
        self.workers.request_shutdown();
    }
    pub(crate) fn join_shutdown(&self) {
        self.workers.join_shutdown();
    }
    pub(crate) fn shutdown(&self) {
        self.request_shutdown();
        self.join_shutdown();
    }

    /// The sender for a session-bound command, addressed to the worker that
    /// owns the session's state.
    fn session_commands(
        &self,
        session: SessionPlacement,
    ) -> Result<mpsc::Sender<DriverCommand>, WorkerUnavailable> {
        self.workers.validate_placement(session)?;
        self.workers.sender_for(session.worker)
    }

    /// The sender for a command bound to no session.
    fn primary_commands(&self) -> Result<mpsc::Sender<DriverCommand>, WorkerUnavailable> {
        self.workers.primary_sender()
    }

    fn reserve_stateless_command(
        &self,
    ) -> Result<(mpsc::Sender<DriverCommand>, WorkerPermit), GenerateSubmitError> {
        self.reserve_command_on(None)
            .map(|(_, commands, permit)| (commands, permit))
    }

    fn reserve_command_on(
        &self,
        selected: Option<WorkerId>,
    ) -> Result<(WorkerId, mpsc::Sender<DriverCommand>, WorkerPermit), GenerateSubmitError> {
        let (worker, turn) = match selected {
            Some(worker) => (
                worker,
                self.workers
                    .reserve_turn(worker)
                    .map_err(generate_submit_worker_error)?,
            ),
            None => self
                .workers
                .reserve_stateless_turn()
                .map_err(generate_submit_worker_error)?,
        };
        let admission = self
            .generation_capacity
            .clone()
            .try_acquire_owned()
            .map_err(|_| GenerateSubmitError::Overloaded)?;
        let commands = self
            .workers
            .sender_for(worker)
            .map_err(generate_submit_worker_error)?;
        Ok((
            worker,
            commands,
            WorkerPermit::new(admission, turn, &self.execution_metrics),
        ))
    }

    pub(crate) fn worker_statuses(&self) -> Vec<WorkerRuntimeStatus> {
        self.workers
            .statuses()
            .into_iter()
            .enumerate()
            .map(|(index, worker)| WorkerRuntimeStatus {
                parallel_policy: self.parallel_policy.clone(),
                worker,
                kv: self.worker_kv_telemetry[index].snapshot(),
            })
            .collect()
    }

    /// What the loaded package's serialized workflow declares.
    pub(crate) fn workflow_facts(&self) -> WorkflowFacts {
        self.workflow_facts
    }

    /// The KV page pool mirror.
    ///
    /// Deliberately not a command round-trip. `/metrics` and `/v1/resources`
    /// must answer while the driver thread is inside an inline generation, and
    /// a command could not be serviced until that generation finished -- which
    /// is precisely when the pool is worth reading.
    pub(crate) fn kv_telemetry(&self) -> &Arc<KvTelemetry> {
        &self.kv_telemetry
    }

    /// The resolved, decode-path-sourced batching report for this engine.
    pub(crate) fn batching(&self) -> &BatchingReport {
        &self.batching
    }

    /// Bind this engine to the id it was loaded as.
    ///
    /// Called once, by [`ModelHandle::new`](crate::registry::ModelHandle::new),
    /// which is the only constructor of a routable model. Everything that keys
    /// a session or a lease reads the model from here, so the handle's id and
    /// the driver's are the same string by construction rather than by
    /// convention.
    pub(crate) fn bind_model(&mut self, id: &str) {
        self.model = ModelKey::new(id);
    }

    /// The model whose sessions this engine owns.
    pub(crate) fn validate_session_binding(
        &self,
        binding: &ModelSessionPlacement,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            binding.model() == &self.model,
            "session belongs to model '{}' and cannot be continued on model '{}'",
            binding.model(),
            self.model
        );
        self.workers
            .validate_placement(binding.placement())
            .map_err(anyhow::Error::new)
    }

    /// A conversation in *this* engine, as the globally unique key the routing
    /// layer's maps use.
    pub(crate) fn binding(&self, placement: SessionPlacement) -> ModelSessionPlacement {
        ModelSessionPlacement::new(self.model.clone(), placement)
    }

    /// Open an engine session and report where it lives.
    ///
    /// The placement, not the bare id, is what a caller stores: an engine
    /// session id means nothing away from the worker that issued it.
    pub(crate) async fn create_session(&self) -> anyhow::Result<SessionPlacement> {
        self.create_session_on(None).await
    }

    pub(crate) async fn create_session_on(
        &self,
        worker: Option<WorkerId>,
    ) -> anyhow::Result<SessionPlacement> {
        let pending = self.enqueue_session_creation_on(worker).await?;
        let engine_session_id = pending
            .response
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))??;
        pending
            .acknowledgement
            .send(())
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        Ok(SessionPlacement::new(
            pending.worker,
            engine_session_id,
            self.workers.model_instance(),
        ))
    }

    /// Fork a session on its owning worker while holding the source lease.
    pub(crate) async fn fork_session(
        &self,
        source: SessionLeaseGuard,
        position: onnx_genai_engine::SessionPosition,
    ) -> anyhow::Result<SessionForkPublication> {
        anyhow::ensure!(
            source.model() == &self.model,
            "session lease for model '{}' cannot be forked on model '{}'",
            source.model(),
            self.model,
        );
        self.validate_session_binding(source.binding())?;
        let placement = source.placement();
        let reservation = self
            .workers
            .reserve_session_on(placement.worker)
            .map_err(anyhow::Error::new)?;
        let (response, rx) = tokio::sync::oneshot::channel();
        let (publication_done, completed) = oneshot::channel();
        let (acknowledgement, acknowledgement_rx) = std::sync::mpsc::sync_channel(1);
        self.workers
            .sender_for(placement.worker)
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::ForkSession {
                source,
                position,
                reservation,
                acknowledgement: acknowledgement_rx,
                publication_done,
                response,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        let child = rx
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))??;
        Ok(SessionForkPublication {
            placement: SessionPlacement::new(
                placement.worker,
                child,
                self.workers.model_instance(),
            ),
            acknowledgement,
            completion: completed,
        })
    }

    async fn enqueue_session_creation_on(
        &self,
        worker: Option<WorkerId>,
    ) -> anyhow::Result<PendingSessionCreation> {
        let reservation = match worker {
            Some(worker) => self.workers.reserve_session_on(worker),
            None => self.workers.reserve_session_placement(),
        }
        .map_err(anyhow::Error::new)?;
        let worker = reservation.worker();
        let (response, rx) = tokio::sync::oneshot::channel();
        let (acknowledgement, acknowledgement_rx) = std::sync::mpsc::sync_channel(1);
        self.workers
            .sender_for(worker)
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::CreateSession {
                reservation,
                acknowledgement: acknowledgement_rx,
                response,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        Ok(PendingSessionCreation {
            worker,
            acknowledgement,
            response: rx,
        })
    }

    /// Close a session, under the lease that proves no turn is in flight on it.
    ///
    /// Taking the guard by value rather than a placement is the point: closing
    /// a conversation is a mutation, and a close that raced a live turn would
    /// destroy the state that turn is mid-way through writing. The lease is
    /// released when this returns, and never before the engine has answered.
    /// Query or mutate the Engine's hot-switchable speculative proposer pool
    /// (zero trunk reload).
    pub(crate) async fn speculative_control(
        &self,
        operation: SpeculativeControlOp,
    ) -> anyhow::Result<onnx_genai_engine::SpeculativePoolStatus> {
        if !matches!(operation, SpeculativeControlOp::Status) && self.workers.len() > 1 {
            anyhow::bail!(
                "model-wide speculative pool mutations require --parallel 1 (model '{}' runs {} independent workers); use per-request \"speculative\" overrides or restart with --parallel 1",
                self.model,
                self.workers.len()
            );
        }
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.primary_commands()
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::SpeculativeControl {
                operation,
                response: tx,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        rx.await
            .map_err(|_| anyhow::anyhow!("engine driver dropped speculative control reply"))?
    }

    pub(crate) async fn close_session(&self, lease: SessionLeaseGuard) -> anyhow::Result<()> {
        self.enqueue_session_close(lease)
            .await?
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?
    }

    /// Relocate an idle portable workflow through the existing worker queues.
    /// Once queued, the relocation owns its lease even if the caller disconnects.
    #[cfg(feature = "native-backend")]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "serving preemption only changes KV residency on the current worker"
        )
    )]
    pub(crate) async fn migrate_workflow_session(
        &self,
        registry: crate::session::SessionRegistry,
        client_id: String,
        target: WorkerId,
        limits: onnx_genai_engine::WorkflowStateFileLimits,
    ) -> Result<SessionPlacement, WorkflowMigrationError> {
        self.migrate_workflow_session_with_retirement(
            registry,
            client_id,
            target,
            limits,
            async |driver, lease| driver.close_session(lease).await,
        )
        .await
    }

    #[cfg(feature = "native-backend")]
    async fn migrate_workflow_session_with_retirement<F>(
        &self,
        registry: crate::session::SessionRegistry,
        client_id: String,
        target: WorkerId,
        limits: onnx_genai_engine::WorkflowStateFileLimits,
        retire: impl FnOnce(Self, SessionLeaseGuard) -> F + Send + 'static,
    ) -> Result<SessionPlacement, WorkflowMigrationError>
    where
        F: std::future::Future<Output = anyhow::Result<()>> + Send,
    {
        let driver = self.clone();
        tokio::spawn(async move {
            let (from, imported) = async {
            let binding = registry.inspect_placement(&client_id)?.context("migration source is not bound; create the serving session first")?;
            driver.validate_session_binding(&binding)?;
            let source = registry.acquire(binding.clone(), &client_id)?;
            let from = source.placement();
            anyhow::ensure!(from.worker != target, "migration must target a different serving worker");
            let reservation = driver.workers.reserve_session_on(target)?;
            let destination = driver.workers.sender_for(target)?;
            let (response, exported) = oneshot::channel();
            driver.session_commands(from)?.send(DriverCommand::ExportWorkflowSession {
                source, limits, response,
            }).await.map_err(|_| anyhow::anyhow!("source worker stopped before exporting the migration capsule"))?;
            let (source, file) = exported.await.context("source worker did not acknowledge workflow export")??;
            let (response, imported) = oneshot::channel();
            destination.send(DriverCommand::ImportWorkflowSession {
                source, registry, client_id, reservation,
                model_instance: driver.workers.model_instance(), file, limits, response,
            }).await.map_err(|_| anyhow::anyhow!("destination worker stopped before receiving the capsule; source was not retired"))?;
            Ok((from, imported))
            }.await.map_err(WorkflowMigrationError::Refused)?;
            let (source, placement) = migration_ack(imported.await)?;
            retire(driver, source).await.map_err(|error| WorkflowMigrationError::RetirementFailed {
                destination: placement,
                source_placement: from,
                error,
            })?;
            Ok(placement)
        }).await.context("serving workflow migration task stopped").map_err(WorkflowMigrationError::Uncertain)?
    }

    async fn enqueue_session_close(
        &self,
        lease: SessionLeaseGuard,
    ) -> anyhow::Result<oneshot::Receiver<anyhow::Result<()>>> {
        anyhow::ensure!(
            lease.model() == &self.model,
            "session lease for model '{}' cannot be closed on model '{}'",
            lease.model(),
            self.model,
        );
        self.validate_session_binding(lease.binding())?;
        let session = lease.placement();
        let accounting = self
            .workers
            .worker(session.worker)?
            .session_close_accounting();
        let (response, rx) = tokio::sync::oneshot::channel();
        self.session_commands(session)
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::CloseSession {
                lease,
                accounting,
                response,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        Ok(rx)
    }

    /// Tokens attended ahead of the prompt and the subset re-prefilled.
    pub(crate) async fn session_prefill_carry(
        &self,
        session: SessionPlacement,
    ) -> anyhow::Result<onnx_genai_engine::SessionPrefillCarry> {
        let (response, rx) = tokio::sync::oneshot::channel();
        self.session_commands(session)
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::SessionPrefillCarry {
                session_id: session.engine_session_id,
                response,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        rx.await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?
    }

    pub(crate) async fn session_token_count(
        &self,
        session: SessionPlacement,
    ) -> anyhow::Result<usize> {
        let (response, rx) = tokio::sync::oneshot::channel();
        self.session_commands(session)
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::SessionTokenCount {
                session_id: session.engine_session_id,
                response,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        rx.await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?
    }

    /// Submit one generation, whatever the package shape.
    ///
    /// The runtime resolves how to execute it, so a route no longer chooses
    /// between a text command and a pipeline command: it passes the session it
    /// has (ignored by a workflow package, which owns no engine sessions) and
    /// the multimodal attachments it has (ignored by a decoder package, which
    /// takes its prompt from the request).
    ///
    /// A session-bound turn arrives holding its exclusive lease, taken by the
    /// routing layer before this call. Nothing here can take it: by the time a
    /// command is being built the caller has already occupied a queue slot, and
    /// a refusal decided here would be a refusal decided too late.
    pub(crate) async fn submit_generation(
        &self,
        session: Option<SessionLeaseGuard>,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        input: Option<MultimodalInput>,
        delivery_mode: GenerationDelivery,
        selected_worker: Option<WorkerId>,
    ) -> Result<DriverGeneration, GenerateSubmitError> {
        self.generate_on(
            session,
            request,
            tool_call_policy,
            input,
            delivery_mode,
            selected_worker,
        )
        .await
    }

    pub(crate) async fn generate_on(
        &self,
        session: Option<SessionLeaseGuard>,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        input: Option<MultimodalInput>,
        delivery_mode: GenerationDelivery,
        selected_worker: Option<WorkerId>,
    ) -> Result<DriverGeneration, GenerateSubmitError> {
        // HTTP chat and completion requests carry their complete rendered prompt,
        // including when a named session or slot supplies reusable decoder state.
        request.options.session_prompt_mode = onnx_genai_engine::SessionPromptMode::Full;
        if let Some(lease) = session.as_ref() {
            self.validate_session_binding(lease.binding())
                .map_err(|error| {
                    GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error))
                })?;
        }
        self.apply_adapter_defaults(&mut request).map_err(|error| {
            GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error))
        })?;
        // A session-bound generation goes to the worker holding its KV state;
        // a stateless one goes to the worker that serves unbound work.
        debug_assert!(
            session
                .as_ref()
                .is_none_or(|lease| lease.model() == &self.model),
            "a turn's lease names the engine it runs on",
        );
        let placement = session.as_ref().map(SessionLeaseGuard::placement);
        if let (Some(slot), Some(placement)) = (selected_worker, placement)
            && slot != placement.worker
        {
            return Err(GenerateSubmitError::Failed(
                DriverFailure::from_engine_error(&anyhow::anyhow!(
                    "id_slot={} conflicts with this session's owner slot {}; retain its slot or start a new session",
                    slot.index(),
                    placement.worker.index()
                )),
            ));
        }
        let (worker, turn) = match placement {
            Some(placement) => (
                placement.worker,
                self.workers
                    .reserve_turn(placement.worker)
                    .map_err(generate_submit_worker_error)?,
            ),
            None => match selected_worker {
                Some(worker) => (
                    worker,
                    self.workers
                        .reserve_turn(worker)
                        .map_err(generate_submit_worker_error)?,
                ),
                None => self
                    .workers
                    .reserve_stateless_turn()
                    .map_err(generate_submit_worker_error)?,
            },
        };
        let admission_permit = self
            .generation_capacity
            .clone()
            .try_acquire_owned()
            .map_err(|_| GenerateSubmitError::Overloaded)?;
        let permit = WorkerPermit::new(admission_permit, turn, &self.execution_metrics);
        let commands = self
            .workers
            .sender_for(worker)
            .map_err(generate_submit_worker_error)?;
        let (events, rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        let (admission, admission_rx) = oneshot::channel();
        crate::metrics::generation_queued();
        // The guard moves into the command, and the command moves into `send`.
        // A send that fails hands both back on this task, where the guard drops
        // and the session is immediately leasable again — no release call to
        // forget on the one exit path that never reaches the worker.
        if commands
            .send(DriverCommand::Generate {
                delivery_mode,
                session_id: placement.map(|placement| placement.engine_session_id),
                lease: session,
                request: Box::new(request),
                tool_call_policy,
                input,
                admission,
                events,
                permit,
            })
            .await
            .is_err()
        {
            crate::metrics::generation_queue_cancelled();
            return Err(GenerateSubmitError::DriverStopped);
        }
        Ok(DriverGeneration {
            worker,
            admission: admission_rx,
            events: rx,
        })
    }

    /// Run a small generation while blocking the calling thread. Used only by
    /// startup and the administrative warmup path, never request generation.
    fn apply_adapter_defaults(&self, request: &mut GenerateRequest) -> anyhow::Result<()> {
        if request.options.adapter_selection.is_none()
            && let Some(adapters) = &self.adapters
        {
            request.options.adapter_selection = Some(adapters.selection(None)?);
        }
        Ok(())
    }

    pub(crate) fn warmup(&self, mut request: GenerateRequest) -> anyhow::Result<()> {
        self.apply_adapter_defaults(&mut request)?;
        let (worker, turn) = self
            .workers
            .reserve_stateless_turn()
            .map_err(anyhow::Error::new)?;
        let admission_permit = self
            .generation_capacity
            .clone()
            .try_acquire_owned()
            .map_err(|_| anyhow::anyhow!("generation capacity exceeded"))?;
        let permit = WorkerPermit::new(admission_permit, turn, &self.execution_metrics);
        let (events, mut receiver) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        let (admission, _admission_rx) = oneshot::channel();
        let command = DriverCommand::Generate {
            delivery_mode: GenerationDelivery::Buffered,
            session_id: None,
            lease: None,
            request: Box::new(request),
            tool_call_policy: ToolCallPolicy::Disabled,
            input: None,
            admission,
            events,
            permit,
        };
        self.workers
            .sender_for(worker)
            .map_err(anyhow::Error::new)?
            .blocking_send(command)
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        while let Some(event) = receiver.blocking_recv() {
            match event {
                DriverEvent::Token(_) => {}
                DriverEvent::PromptProgress(_) => {}
                DriverEvent::WorkflowPublications(_) => {}
                DriverEvent::Finished(_) => return Ok(()),
                DriverEvent::Error(error) => anyhow::bail!(error.message),
            }
        }
        anyhow::bail!("generation stream ended before result")
    }

    pub(crate) async fn transcribe(
        &self,
        request: onnx_genai_engine::transcription::PreparedTranscription,
    ) -> Result<onnx_genai_engine::transcription::TranscriptionResult, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, response) = oneshot::channel();
        commands
            .send(DriverCommand::Transcribe {
                request: Box::new(request),
                reply,
                permit,
            })
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?;
        response
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?
            .map_err(|error| GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error)))
    }

    pub(crate) async fn decide(
        &self,
        request: onnx_genai_engine::decision::PreparedDecision,
    ) -> Result<onnx_genai_engine::decision::DecisionResult, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, response) = oneshot::channel();
        commands
            .send(DriverCommand::Decide {
                request: Box::new(request),
                reply,
                permit,
            })
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?;
        response
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?
            .map_err(|error| GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error)))
    }

    pub(crate) async fn decide_batch(
        &self,
        request: onnx_genai_engine::decision::DecisionBatchRequest,
    ) -> Result<onnx_genai_engine::decision::DecisionBatchResult, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, response) = oneshot::channel();
        let control = GenerationControl::new();
        struct CancelDecision(GenerationControl);
        impl Drop for CancelDecision {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }
        // Closing the actual HTTP future cancels queued or active work through
        // the same control observed at every workflow-node boundary.
        let _cancel = CancelDecision(control.clone());
        commands
            .send(DriverCommand::DecideBatch {
                request: Box::new(request),
                control,
                reply,
                permit,
            })
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?;
        response
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?
            .map_err(|error| GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error)))
    }

    pub(crate) async fn score_pair(
        &self,
        pair: onnx_genai_engine::ranking::PreparedRerankingPair,
    ) -> Result<onnx_genai_engine::ranking::RerankingScore, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, response) = oneshot::channel();
        commands
            .send(DriverCommand::ScorePair {
                pair: Box::new(pair),
                reply,
                permit,
            })
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?;
        response
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?
            .map_err(|error| GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error)))
    }

    #[cfg(feature = "native-backend")]
    pub(crate) async fn stream_speech(
        &self,
        request: GenerateRequest,
        audio_output: String,
        format: onnx_genai_engine::AudioOutputFormat,
    ) -> Result<DriverSpeechStream, GenerateSubmitError> {
        if !self.has_native_decode_session {
            return Err(GenerateSubmitError::Failed(DriverFailure {
                message: format!(
                    "speech output '{audio_output}' cannot use stream=true because this loaded owner has no actual Native decoder owner; use stream=false or load a package with a supported Native decoder"
                ),
                kind: DriverFailureKind::InvalidRequest,
            }));
        }
        let (commands, permit) = self.reserve_stateless_command()?;
        let (admission, response) = oneshot::channel();
        let (events, receiver) = mpsc::channel(DRIVER_OUTPUT_BUFFER);
        let authority = onnx_genai_engine::pipeline::StreamingGenerationControl::new();
        // Construct the cancellation owner before enqueueing: dropping a pending
        // HTTP future also cancels a command waiting for its worker.
        crate::metrics::generation_queued();
        let mut stream = DriverSpeechStream {
            receiver,
            pending: None,
            admission: Some(response),
            authority: authority.clone(),
            _driver: self.clone(),
            enqueue_pending: true,
        };
        if commands
            .send(DriverCommand::StreamSpeech {
                request: Box::new(request),
                audio_output,
                format,
                authority,
                admission,
                events,
                permit,
            })
            .await
            .is_err()
        {
            return Err(GenerateSubmitError::DriverStopped);
        }
        stream.enqueue_pending = false;
        Ok(stream)
    }

    pub(crate) async fn synthesize_speech(
        &self,
        request: GenerateRequest,
        audio_output: String,
        format: onnx_genai_engine::AudioOutputFormat,
    ) -> Result<EncodedAudio, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, response) = oneshot::channel();
        crate::metrics::generation_queued();
        if commands
            .send(DriverCommand::SynthesizeSpeech {
                request: Box::new(request),
                audio_output,
                format,
                reply,
                permit,
            })
            .await
            .is_err()
        {
            crate::metrics::generation_queue_cancelled();
            return Err(GenerateSubmitError::DriverStopped);
        }
        response
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?
            .map_err(|error| GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error)))
    }

    pub(crate) async fn generate_image(
        &self,
        request: ImageExecutionRequest,
    ) -> Result<anyhow::Result<ProducedImage>, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, receiver) = oneshot::channel();
        crate::metrics::generation_queued();
        if commands
            .send(DriverCommand::GenerateImage {
                request: Box::new(request),
                reply,
                permit,
                track_metrics: true,
            })
            .await
            .is_err()
        {
            crate::metrics::generation_queue_cancelled();
            return Err(GenerateSubmitError::DriverStopped);
        }
        receiver
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)
    }

    pub(crate) async fn run_world_workflow(
        &self,
        request: WorldExecutionRequest,
    ) -> Result<anyhow::Result<ProducedWorldOutput>, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, receiver) = oneshot::channel();
        crate::metrics::generation_queued();
        if commands
            .send(DriverCommand::RunWorldWorkflow {
                request: Box::new(request),
                reply,
                permit,
            })
            .await
            .is_err()
        {
            crate::metrics::generation_queue_cancelled();
            return Err(GenerateSubmitError::DriverStopped);
        }
        receiver
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)
    }

    pub(crate) fn warmup_image(&self, request: ImageExecutionRequest) -> anyhow::Result<()> {
        let (commands, permit) = self
            .reserve_stateless_command()
            .map_err(|error| match error {
                GenerateSubmitError::Overloaded => anyhow::anyhow!("generation capacity exceeded"),
                GenerateSubmitError::DriverStopped => anyhow::anyhow!("engine driver stopped"),
                GenerateSubmitError::Failed(failure) => anyhow::anyhow!(failure.message),
            })?;
        let (reply, receiver) = oneshot::channel();
        commands
            .blocking_send(DriverCommand::GenerateImage {
                request: Box::new(request),
                reply,
                permit,
                track_metrics: false,
            })
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        receiver
            .blocking_recv()
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))??;
        Ok(())
    }

    pub(crate) async fn prefill_on(
        &self,
        request: onnx_genai_engine::PrefillRequest,
        selected: Option<WorkerId>,
    ) -> Result<SubmittedPrefill, GenerateSubmitError> {
        let (worker, commands, permit) = self.reserve_command_on(selected)?;
        let (events, progress) = driver_event_channel(16);
        let control = generation_control_for_events(&events);
        let (reply, result) = oneshot::channel();
        let (admission, admitted) = oneshot::channel();
        commands
            .send(DriverCommand::Prefill {
                request,
                admission,
                control,
                reply,
                permit,
            })
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?;
        Ok(SubmittedPrefill {
            worker,
            admission: admitted,
            progress,
            result,
        })
    }

    pub(crate) async fn generate_fim_on(
        &self,
        tokens: Vec<u32>,
        fim_config: FimConfig,
        options: GenerateOptions,
        delivery_mode: GenerationDelivery,
        selected_worker: Option<WorkerId>,
    ) -> Result<DriverGeneration, GenerateSubmitError> {
        let (worker, turn) = match selected_worker {
            Some(worker) => (
                worker,
                self.workers
                    .reserve_turn(worker)
                    .map_err(generate_submit_worker_error)?,
            ),
            None => self
                .workers
                .reserve_stateless_turn()
                .map_err(generate_submit_worker_error)?,
        };
        let admission = self
            .generation_capacity
            .clone()
            .try_acquire_owned()
            .map_err(|_| GenerateSubmitError::Overloaded)?;
        let permit = WorkerPermit::new(admission, turn, &self.execution_metrics);
        let commands = self
            .workers
            .sender_for(worker)
            .map_err(generate_submit_worker_error)?;

        let (events, rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        let (admission, admission_rx) = oneshot::channel();
        crate::metrics::generation_queued();
        if commands
            .send(DriverCommand::GenerateFim {
                delivery_mode,
                tokens,
                fim_config,
                options: Box::new(options),
                admission,
                events,
                permit,
            })
            .await
            .is_err()
        {
            crate::metrics::generation_queue_cancelled();
            return Err(GenerateSubmitError::DriverStopped);
        }
        Ok(DriverGeneration {
            worker,
            admission: admission_rx,
            events: rx,
        })
    }

    pub(crate) async fn embed(
        &self,
        input_ids: Vec<TokenId>,
        options: EmbeddingOptions,
    ) -> anyhow::Result<Vec<f32>> {
        self.enqueue_embedding(input_ids, options)
            .await?
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?
    }

    async fn enqueue_embedding(
        &self,
        input_ids: Vec<TokenId>,
        options: EmbeddingOptions,
    ) -> anyhow::Result<oneshot::Receiver<anyhow::Result<Vec<f32>>>> {
        let (worker, turn) = self
            .workers
            .reserve_stateless_turn()
            .map_err(anyhow::Error::new)?;
        let admission = Arc::clone(&self.generation_capacity)
            .acquire_owned()
            .await
            .map_err(|_| anyhow::anyhow!("engine admission semaphore closed"))?;
        let permit = WorkerPermit::new(admission, turn, &self.execution_metrics);
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.workers
            .sender_for(worker)
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::Embed {
                input_ids,
                options,
                reply,
                permit,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        Ok(rx)
    }

    pub(crate) async fn resource_snapshot(&self) -> anyhow::Result<GovernorSnapshot> {
        let mut snapshot = self
            .resource_snapshot
            .lock()
            .expect("resource snapshot mirror lock poisoned")
            .clone()
            .ok_or_else(|| anyhow::anyhow!("resource governor is not available for this model"))?;
        if let Some(accounting) = &self.memory_accounting {
            accounting.refresh_snapshot(&mut snapshot);
        }
        Ok(snapshot)
    }

    pub(crate) fn memory_strategy_plan(&self) -> Arc<MemoryStrategyPlan> {
        Arc::clone(&self.memory_strategy_plan)
    }

    pub(crate) async fn set_vram_limit(
        &self,
        limit: ResourceLimit,
    ) -> anyhow::Result<Result<GovernorSnapshot, EngineGovernorError>> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.primary_commands()
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::SetVramLimit { limit, reply })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        let mut result = rx
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))??;
        if let Ok(snapshot) = &mut result
            && let Some(accounting) = &self.memory_accounting
        {
            accounting.refresh_snapshot(snapshot);
        }
        Ok(result)
    }
}

fn run_engine_driver<DropProbe>(mut worker: EngineWorkerState<DropProbe>) {
    let commands = worker
        .commands
        .take()
        .expect("engine worker command receiver is present");
    // Which driver runs is a capability question the engine answers: a package
    // whose decode path can advance several rows per forward pass gets the
    // continuous-batch driver, and everything else — including a package whose
    // components own separate caches — gets the per-request one. Neither driver
    // asks what kind of package it holds.
    if worker.continuous_batch_supported {
        tracing::info!(
            max_batch = worker.max_batch,
            "continuous batch driver enabled"
        );
        run_static_engine_driver(
            &mut worker.engine,
            commands,
            worker.max_batch,
            MicrobatchAdmission {
                stopping: worker.stopping.as_ref(),
                max_queue_depth: worker.max_queue_depth,
                generation_capacity: &worker.generation_capacity,
                worker_count: worker.worker_count,
            },
            &worker.resource_snapshot,
        );
    } else {
        tracing::info!(
            batch_supported = false,
            effective_max_batch = 1,
            "continuous batch driver disabled; using per-request engine path (single-sequence decode)"
        );
        run_fallback_engine_driver(
            &mut worker.engine,
            commands,
            &worker.stopping,
            &worker.resource_snapshot,
            worker.native_slot.as_ref(),
        );
    }
}

fn reject_shutdown_command(command: DriverCommand) {
    let failure = DriverFailure {
        message: crate::shutdown::ServerStopping.to_string(),
        kind: DriverFailureKind::WorkerUnavailable,
    };
    match command {
        DriverCommand::Generate {
            admission, events, ..
        } => {
            crate::metrics::generation_queue_cancelled();
            let _ = admission.send(Err(failure.clone()));
            let _ = events.try_send(DriverEvent::Error(failure));
        }
        #[cfg(feature = "native-backend")]
        DriverCommand::StreamSpeech {
            admission, events, ..
        } => {
            crate::metrics::generation_queue_cancelled();
            let _ = admission.send(Err(failure.clone()));
            let _ = events.try_send(SpeechEvent::Error(failure));
        }
        _ => {}
    }
}

fn run_fallback_engine_driver(
    engine: &mut Engine,
    mut rx: mpsc::Receiver<DriverCommand>,
    stopping: &Arc<std::sync::atomic::AtomicBool>,
    resource_snapshot: &Mutex<Option<GovernorSnapshot>>,
    slot: Option<&Arc<crate::slots::NativeSlot>>,
) {
    while let Some(command) = rx.blocking_recv() {
        if stopping.load(std::sync::atomic::Ordering::Acquire) {
            rx.close();
            reject_shutdown_command(command);
            while let Ok(command) = rx.try_recv() {
                reject_shutdown_command(command);
            }
            break;
        }
        let mut completion = slot.map(crate::slots::NativeSlot::begin);
        handle_driver_command(engine, command, &mut completion);
        // Covers closed consumers and commands with owner-side handshakes.
        // Published terminal paths already completed this guard, so this is a no-op.
        publish_slot_completion(engine, &mut completion);
        refresh_resource_snapshot(resource_snapshot, engine);
    }
}

fn run_static_engine_driver(
    engine: &mut Engine,
    mut rx: mpsc::Receiver<DriverCommand>,
    max_batch: usize,
    batch_admission: MicrobatchAdmission<'_>,
    resource_snapshot: &Mutex<Option<GovernorSnapshot>>,
) {
    let stopping = batch_admission.stopping;
    // The current ContinuousBatchManager API accepts GenerateRequest only.
    // X-Session-Id requests keep using the driver's per-request engine path so
    // persistent engine KV/session semantics are preserved until the manager
    // grows a SessionId-aware submit API.
    let mut deferred = std::collections::VecDeque::new();
    loop {
        while let Ok(command) = rx.try_recv() {
            match command {
                command @ DriverCommand::Generate {
                    session_id: None,
                    input: None,
                    ..
                } => deferred.push_back(command),
                command => deferred.push_back(command),
            }
        }

        if stopping.load(std::sync::atomic::Ordering::Acquire) {
            rx.close();
            for command in deferred.drain(..) {
                reject_shutdown_command(command);
            }
            while let Ok(command) = rx.try_recv() {
                reject_shutdown_command(command);
            }
            return;
        }
        let Some(first) = deferred.pop_front().or_else(|| rx.blocking_recv()) else {
            break;
        };

        // A retained sender can wake an idle worker after the first stop check.
        // Recheck before dispatching any command, including slot/realtime work.
        if stopping.load(std::sync::atomic::Ordering::Acquire) {
            rx.close();
            reject_shutdown_command(first);
            for command in deferred.drain(..) {
                reject_shutdown_command(command);
            }
            while let Ok(command) = rx.try_recv() {
                reject_shutdown_command(command);
            }
            return;
        }

        match first {
            DriverCommand::Generate {
                delivery_mode,
                session_id: None,
                lease,
                request,
                tool_call_policy,
                input: None,
                admission,
                events,
                permit,
            } if !tool_call_policy.observes_output() => {
                run_static_batch_until_idle(
                    engine,
                    &mut rx,
                    &mut deferred,
                    max_batch,
                    batch_admission,
                    resource_snapshot,
                    PendingGeneration {
                        delivery_mode,
                        request: *request,
                        tool_call_policy,
                        lease,
                        admission,
                        events,
                        permit,
                    },
                );
                refresh_resource_snapshot(resource_snapshot, engine);
            }
            command => {
                handle_driver_command(engine, command, &mut None);
                refresh_resource_snapshot(resource_snapshot, engine);
            }
        }
    }
}

fn refresh_resource_snapshot(resource_snapshot: &Mutex<Option<GovernorSnapshot>>, engine: &Engine) {
    *resource_snapshot
        .lock()
        .expect("resource snapshot mirror lock poisoned") = Some(engine.resource_snapshot());
}

fn run_static_batch_until_idle(
    engine: &mut Engine,
    rx: &mut mpsc::Receiver<DriverCommand>,
    deferred: &mut VecDeque<DriverCommand>,
    max_batch: usize,
    admission: MicrobatchAdmission<'_>,
    resource_snapshot: &Mutex<Option<GovernorSnapshot>>,
    first: PendingGeneration,
) {
    let stopping = admission.stopping;
    let mut initial = vec![first];

    let started = Instant::now();
    let hard_deadline = started + MICROBATCH_MAX_WAIT;
    let mut soft_deadline = started + MICROBATCH_MIN_WAIT;
    let mut saw_pending_sibling = false;
    loop {
        let mut accepted = 0_usize;
        while initial.len() < max_batch {
            match deferred.pop_front() {
                Some(DriverCommand::Generate {
                    delivery_mode,
                    session_id: None,
                    lease,
                    request,
                    tool_call_policy,
                    input: None,
                    admission,
                    events,
                    permit,
                }) if !tool_call_policy.observes_output() => {
                    initial.push(PendingGeneration {
                        delivery_mode,
                        request: *request,
                        tool_call_policy,
                        lease,
                        admission,
                        events,
                        permit,
                    });
                    accepted += 1;
                }
                Some(command) => {
                    deferred.push_front(command);
                    break;
                }
                None => break,
            }
        }
        while initial.len() < max_batch {
            match rx.try_recv() {
                Ok(DriverCommand::Generate {
                    delivery_mode,
                    session_id: None,
                    lease,
                    request,
                    tool_call_policy,
                    input: None,
                    admission,
                    events,
                    permit,
                }) if !tool_call_policy.observes_output() => {
                    initial.push(PendingGeneration {
                        delivery_mode,
                        request: *request,
                        tool_call_policy,
                        lease,
                        admission,
                        events,
                        permit,
                    });
                    accepted += 1;
                }
                Ok(command) => deferred.push_back(command),
                Err(_) => break,
            }
        }
        if accepted > 0 {
            let settle_deadline = Instant::now() + MICROBATCH_SETTLE_WAIT;
            soft_deadline = soft_deadline.max(settle_deadline.min(hard_deadline));
        }
        if initial.len() >= max_batch {
            break;
        }

        let expected_this_batch = if admission.worker_count == 1 {
            // Preserve the pre-sharding batching heuristic byte-for-byte for
            // the default configuration.
            let in_flight = admission
                .max_queue_depth
                .saturating_sub(admission.generation_capacity.available_permits());
            let deferred_permit_holders = deferred_permit_holder_count(deferred);
            in_flight
                .saturating_sub(deferred_permit_holders)
                .min(max_batch)
        } else {
            // The global admission semaphore also counts turns assigned to
            // other workers. They must never influence this worker's batch.
            initial.len()
        };
        // Re-evaluated every iteration rather than latched: a sibling that was
        // expected and then drained (or was never batchable to begin with)
        // must stop holding this request at the hard deadline. Latching meant
        // one transient over-count pinned a lone request to the slow path for
        // the rest of the window.
        saw_pending_sibling = expected_this_batch > initial.len();
        if saw_pending_sibling {
            soft_deadline = hard_deadline;
        }

        let now = Instant::now();
        if now >= hard_deadline {
            break;
        }
        let step = admission_step(
            initial.len(),
            expected_this_batch,
            accepted,
            deferred.is_empty(),
            now >= soft_deadline,
        );
        if step == AdmissionStep::Admit {
            break;
        }
        let deadline = if step == AdmissionStep::WaitForSibling {
            hard_deadline
        } else {
            soft_deadline
        };
        let sleep_for = deadline
            .saturating_duration_since(now)
            .min(MICROBATCH_POLL_WAIT);
        if sleep_for.is_zero() {
            thread::yield_now();
        } else {
            thread::sleep(sleep_for);
        }
    }

    if stopping.load(std::sync::atomic::Ordering::Acquire) {
        for pending in initial {
            crate::metrics::generation_queue_cancelled();
            let failure = DriverFailure {
                message: crate::shutdown::ServerStopping.to_string(),
                kind: DriverFailureKind::WorkerUnavailable,
            };
            let _ = pending.admission.send(Err(failure.clone()));
            let _ = pending.events.try_send(DriverEvent::Error(failure));
        }
        return;
    }
    if initial.len() == 1 && !saw_pending_sibling {
        let pending = initial
            .pop()
            .expect("the first generation request was queued");
        run_generation(engine, &mut None, None, None, pending);
        return;
    }

    let formed_batch = if saw_pending_sibling || initial.len() > 1 {
        max_batch
    } else {
        initial.len().max(1).min(max_batch)
    };
    let mut manager = match engine.continuous_batch_manager(formed_batch) {
        Ok(manager) => manager,
        Err(err) => {
            crate::metrics::generation_queue_cancelled();
            for pending in initial {
                let failure =
                    DriverFailure::internal(format!("continuous batch setup failed: {err}"));
                let _ = pending.admission.send(Err(failure.clone()));
                let _ = pending.events.try_send(DriverEvent::Error(failure));
            }
            return;
        }
    };
    let mut routes: HashMap<usize, DriverRoute> = HashMap::new();
    let mut abandoned = HashMap::new();
    let mut reported_occupancy = onnx_genai_engine::BatchOccupancy::default();
    for pending in initial {
        submit_to_continuous_manager(&mut manager, &mut routes, &mut abandoned, pending);
    }

    loop {
        if stopping.load(std::sync::atomic::Ordering::Acquire) {
            for &id in routes.keys().chain(abandoned.keys()) {
                if let Err(error) = manager.cancel(ContinuousBatchHandle { id }) {
                    tracing::error!(%error, "cancel active batch row during server shutdown");
                }
            }
            for (_, mut route) in routes.drain().chain(abandoned.drain()) {
                let failure = DriverFailure {
                    message: crate::shutdown::ServerStopping.to_string(),
                    kind: DriverFailureKind::WorkerUnavailable,
                };
                if let Some(admission) = route.admission.take() {
                    let _ = admission.send(Err(failure.clone()));
                }
                let _ = route.events.try_send(DriverEvent::Error(failure));
            }
            return;
        }
        while routes.len() + abandoned.len() < manager.max_batch() {
            match deferred.pop_front() {
                Some(DriverCommand::Generate {
                    delivery_mode,
                    session_id: None,
                    lease,
                    request,
                    tool_call_policy,
                    input: None,
                    admission,
                    events,
                    permit,
                }) if !tool_call_policy.observes_output() => {
                    submit_to_continuous_manager(
                        &mut manager,
                        &mut routes,
                        &mut abandoned,
                        PendingGeneration {
                            delivery_mode,
                            request: *request,
                            tool_call_policy,
                            lease,
                            admission,
                            events,
                            permit,
                        },
                    );
                }
                Some(command) => {
                    deferred.push_front(command);
                    break;
                }
                None => break,
            }
        }
        while let Ok(command) = rx.try_recv() {
            match command {
                DriverCommand::Generate {
                    delivery_mode,
                    session_id: None,
                    lease,
                    request,
                    tool_call_policy,
                    input: None,
                    admission,
                    events,
                    permit,
                } => {
                    if tool_call_policy.observes_output() {
                        deferred.push_back(DriverCommand::Generate {
                            delivery_mode,
                            session_id: None,
                            lease,
                            request,
                            tool_call_policy,
                            input: None,
                            admission,
                            events,
                            permit,
                        });
                    } else if routes.len() + abandoned.len() < manager.max_batch() {
                        submit_to_continuous_manager(
                            &mut manager,
                            &mut routes,
                            &mut abandoned,
                            PendingGeneration {
                                delivery_mode,
                                request: *request,
                                tool_call_policy,
                                lease,
                                admission,
                                events,
                                permit,
                            },
                        );
                    } else {
                        deferred.push_back(DriverCommand::Generate {
                            delivery_mode,
                            session_id: None,
                            lease,
                            request,
                            tool_call_policy,
                            input: None,
                            admission,
                            events,
                            permit,
                        });
                    }
                }
                // MUST stay above the catch-all: anything this returns `None`
                // for has been answered, and anything it hands back is parked
                // until the batch drains.
                command => {
                    if let Some(deferred_command) =
                        handle_or_defer_during_batch(resource_snapshot, command)
                    {
                        deferred.push_back(deferred_command);
                    }
                }
            }
        }

        cancel_abandoned_pending_admissions(&mut manager, &mut routes);
        manager.admit_pending();
        route_continuous_admissions(manager.poll_admissions(), &mut routes);
        if let Err(err) = manager.step() {
            let mut failure = DriverFailure::from_engine_error(&err);
            failure.message = format!("continuous batch generation failed: {err:#}");
            for (_, mut route) in routes.drain() {
                if let Some(sender) = route.admission.take() {
                    let _ = sender.send(Err(failure.clone()));
                }
                let _ = route.events.try_send(DriverEvent::Error(DriverFailure {
                    message: failure.message.clone(),
                    kind: failure.kind.clone(),
                }));
            }
            reported_occupancy = publish_batch_occupancy(manager.occupancy(), reported_occupancy);
            break;
        }
        route_continuous_admissions(manager.poll_admissions(), &mut routes);
        route_continuous_events(manager.poll(), &mut routes, &mut abandoned);
        reported_occupancy = publish_batch_occupancy(manager.occupancy(), reported_occupancy);
        if manager.is_idle() {
            // Ending the batch's declared pass is what reconciles its emit with
            // the tokens its executor committed, row by row. Doing it here
            // rather than dropping the manager is what keeps that check on the
            // path this server actually takes.
            //
            // The failure is *logged*, not routed: by the time the batch is
            // idle every route has been removed by the terminal event that
            // retired it, so there is nobody left to tell. What the log says is
            // that the tokens this batch already delivered are not the tokens
            // its declared workflow published — which is an operator-facing
            // fact about the build, not a per-request error.
            if let Err(err) = manager.drain() {
                tracing::error!(
                    error = %format!("{err:#}"),
                    steps = reported_occupancy.steps,
                    "the continuous batch's declared emit disagrees with the tokens its                      executor committed"
                );
            }
            break;
        }
    }
    tracing::info!(
        steps = reported_occupancy.steps,
        rows_advanced = reported_occupancy.rows_advanced,
        peak_rows = reported_occupancy.max_rows_in_step,
        max_batch = reported_occupancy.max_batch,
        mean_rows_per_step = reported_occupancy.mean_rows_per_step(),
        "continuous batch group drained"
    );
}

/// Publish the forwards issued since the last report to the process metrics.
///
/// The manager reports cumulative occupancy for its own lifetime, but the
/// registry accumulates across batch groups, so only the delta is added.
fn publish_batch_occupancy(
    current: onnx_genai_engine::BatchOccupancy,
    reported: onnx_genai_engine::BatchOccupancy,
) -> onnx_genai_engine::BatchOccupancy {
    crate::metrics::batch_forwards_observed(
        current.steps.saturating_sub(reported.steps),
        current.rows_advanced.saturating_sub(reported.rows_advanced),
        current.max_rows_in_step,
        current.max_batch,
    );
    current
}

/// What the admission loop should do this iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdmissionStep {
    /// Stop collecting and run what has been gathered.
    Admit,
    /// A sibling is outstanding; keep waiting until the hard deadline.
    WaitForSibling,
    /// Nothing is outstanding but the settle window has not closed.
    WaitToSettle,
}

/// Decide whether to keep collecting arrivals or admit what we have.
///
/// Extracted from the loop so the decision is testable without a live engine:
/// the loop needs a real driver thread, but this is a pure function of the
/// counts, and it is where both scheduling regressions lived.
fn admission_step(
    collected: usize,
    expected_this_batch: usize,
    accepted_this_iteration: usize,
    deferred_is_empty: bool,
    settled: bool,
) -> AdmissionStep {
    // Re-derived every iteration rather than latched. A sibling that was
    // expected and then drained (or was never batchable) must stop holding this
    // request, otherwise one transient over-count pins a lone request to the
    // slow path for the rest of the window.
    if expected_this_batch > collected {
        return AdmissionStep::WaitForSibling;
    }
    // Nothing arriving, nothing outstanding: genuinely solo, so admit now
    // rather than sleeping out the settle window. Waiting here added that delay
    // to the first token of every solo generation on a batching-capable engine,
    // which is the opposite of what a solo fast path is for.
    if accepted_this_iteration == 0 && deferred_is_empty {
        return AdmissionStep::Admit;
    }
    if settled {
        AdmissionStep::Admit
    } else {
        AdmissionStep::WaitToSettle
    }
}

/// How many deferred commands are holding a `generation_capacity` permit.
///
/// This is subtracted from the in-flight count to estimate how many *other*
/// requests are still arriving, so it must match the set of commands that
/// actually take a permit — every one of `generate`, `generate_pipeline`,
/// `generate_fim`, `render_images`, `synthesize_speech`, and `embed` does.
///
/// Counting only the text-generation commands understated the deferred total,
/// which inflated `expected_this_batch` and latched `saw_pending_sibling` for a
/// sibling that did not exist. A lone request then waited out the hard deadline
/// and ran through the continuous-batch path by itself — the slow path this
/// admission logic exists to avoid.
fn deferred_permit_holder_count(deferred: &VecDeque<DriverCommand>) -> usize {
    deferred
        .iter()
        .filter(|command| {
            #[cfg(feature = "native-backend")]
            if matches!(command, DriverCommand::StreamSpeech { .. }) {
                return true;
            }
            matches!(
                command,
                DriverCommand::Generate { .. }
                    | DriverCommand::GenerateImage { .. }
                    | DriverCommand::RunWorldWorkflow { .. }
                    | DriverCommand::GenerateFim { .. }
                    | DriverCommand::SynthesizeSpeech { .. }
                    | DriverCommand::Embed { .. }
                    | DriverCommand::ScorePair { .. }
                    | DriverCommand::Decide { .. }
                    | DriverCommand::Transcribe { .. }
                    | DriverCommand::Prefill { .. }
            )
        })
        .count()
}

/// Decides what the static-batch loop does with a command that is not a new
/// generation: `None` means it was answered here and now, `Some` means it is
/// parked until the batch drains.
///
/// Read-only observability must be answered here. `/v1/resources` exists to
/// report on a running batch, so deferring its snapshot makes it readable only
/// when there is no batch left to report on -- the request appears to hang for
/// the entire duration of every in-flight generation.
///
/// Commands that *reconfigure* engine state are deferred until the batch drains by design.
/// Only read-only observability is answered immediately here.
pub(crate) fn handle_or_defer_during_batch(
    _resource_snapshot: &Mutex<Option<GovernorSnapshot>>,
    command: DriverCommand,
) -> Option<DriverCommand> {
    match command {
        // The variant itself is `#[cfg(test)]`: in production `/v1/resources`
        // reads the same mirror directly rather than routing through the driver.
        #[cfg(test)]
        DriverCommand::ResourceSnapshot(reply) => {
            // Served from the mirror, not from `&Engine`: during a batch the
            // engine is mutably borrowed by the ContinuousBatchManager, and the
            // point of answering here rather than deferring is that
            // `/v1/resources` must not appear to hang until every in-flight
            // generation completes. The mirror is the same value that endpoint
            // serves elsewhere, refreshed by `refresh_resource_snapshot`.
            let snapshot = _resource_snapshot
                .lock()
                .ok()
                .and_then(|guard| guard.clone());
            if let Some(snapshot) = snapshot {
                let _ = reply.send(Ok(snapshot));
                return None;
            }
            // No mirror yet: defer rather than fabricate one.
            Some(DriverCommand::ResourceSnapshot(reply))
        }
        other => Some(other),
    }
}

fn submit_to_continuous_manager(
    manager: &mut ContinuousBatchManager<'_>,
    routes: &mut HashMap<usize, DriverRoute>,
    abandoned: &mut HashMap<usize, DriverRoute>,
    pending: PendingGeneration,
) {
    let PendingGeneration {
        delivery_mode: _delivery_mode,
        mut request,
        tool_call_policy,
        lease,
        admission,
        events,
        permit,
    } = pending;
    request.options.execution_ticket = Some(permit.execution_request.ticket());
    // The continuous manager retains its declared per-row publication and
    // cancellation semantics. Carrying the wire mode to this boundary does not
    // make it a Native per-quantum streaming executor.
    debug_assert!(!tool_call_policy.observes_output());
    match manager.submit(request) {
        Ok(handle) => {
            routes.insert(
                handle.id,
                DriverRoute {
                    admission: Some(admission),
                    events,
                    _permit: permit,
                    // The row now owns the lease: whichever way it is retired —
                    // finished, rejected, or abandoned by a disconnected client —
                    // the route is dropped and the session becomes leasable again.
                    _lease: lease,
                    metrics: GenerationMetrics::start(),
                },
            );
            route_continuous_admissions(manager.poll_admissions(), routes);
            route_continuous_events(manager.poll(), routes, abandoned);
        }
        Err(err) => {
            crate::metrics::generation_queue_cancelled();
            let failure = DriverFailure::from_engine_error(&err);
            let _ = admission.send(Err(failure.clone()));
            let _ = events.try_send(DriverEvent::Error(failure));
        }
    }
}

fn route_continuous_admissions(
    admissions: Vec<ContinuousBatchAdmission>,
    routes: &mut HashMap<usize, DriverRoute>,
) {
    for admission in admissions {
        match admission {
            ContinuousBatchAdmission::Assigned { handle } => {
                if let Some(route) = routes.get_mut(&handle.id)
                    && let Some(sender) = route.admission.take()
                {
                    let _ = sender.send(Ok(()));
                }
            }
            ContinuousBatchAdmission::Rejected { handle, error } => {
                let Some(mut route) = routes.remove(&handle.id) else {
                    continue;
                };
                let failure = DriverFailure::from_engine_error(&error);
                if let Some(sender) = route.admission.take() {
                    let _ = sender.send(Err(failure.clone()));
                }
                let _ = route.events.try_send(DriverEvent::Error(failure));
            }
        }
    }
}

fn cancel_abandoned_pending_admissions(
    manager: &mut ContinuousBatchManager<'_>,
    routes: &mut HashMap<usize, DriverRoute>,
) {
    let cancelled = routes
        .iter()
        .filter_map(|(&id, route)| {
            route
                .admission
                .as_ref()
                .is_some_and(oneshot::Sender::is_closed)
                .then_some(id)
                .filter(|_| route.events.is_closed())
        })
        .collect::<Vec<_>>();
    for id in cancelled {
        if manager.cancel_pending(ContinuousBatchHandle { id }) {
            routes.remove(&id);
            crate::metrics::generation_queue_cancelled();
        }
    }
}

fn route_continuous_events(
    events: Vec<ContinuousBatchEvent>,
    routes: &mut HashMap<usize, DriverRoute>,
    abandoned: &mut HashMap<usize, DriverRoute>,
) {
    for event in events {
        match event {
            ContinuousBatchEvent::Token { handle, token } => {
                // A *disconnected* consumer loses its route immediately: the driver
                // keeps stepping every other row while the manager retires the
                // abandoned one. A consumer that is merely behind gets backpressure
                // instead — dropping its route would discard the tokens it has not
                // read yet along with the terminal event, turning a live request
                // into a truncated stream once the bounded channel filled up.
                let delivery_failed = if let Some(route) = routes.get_mut(&handle.id) {
                    route.metrics.token();
                    deliver_driver_event(&route.events, DriverEvent::Token(token), DELIVERY_GRACE)
                        .is_err()
                } else {
                    false
                };
                if delivery_failed && let Some(route) = routes.remove(&handle.id) {
                    abandoned.insert(handle.id, route);
                }
            }
            ContinuousBatchEvent::Finished { handle, result } => {
                if let Some(mut route) = routes.remove(&handle.id) {
                    route
                        .metrics
                        .result(result.token_ids.len(), result.prefix_cache_hit_len);
                    // The terminal event must reach the consumer even when the
                    // channel is momentarily full; losing it closes the stream and
                    // the caller reports "generation stream ended before result".
                    let events = route.events.clone();
                    drop(route);
                    let _ = deliver_driver_event(
                        &events,
                        DriverEvent::Finished(result),
                        DELIVERY_GRACE,
                    );
                } else if let Some(mut route) = abandoned.remove(&handle.id) {
                    route
                        .metrics
                        .result(result.token_ids.len(), result.prefix_cache_hit_len);
                }
            }
            ContinuousBatchEvent::Aborted {
                handle,
                outcome,
                error,
            } => {
                let failure = DriverFailure::internal(format!(
                    "generation turn aborted to its committed baseline ({outcome:?}): {error}"
                ));
                if let Some(mut route) = routes.remove(&handle.id) {
                    if let Some(sender) = route.admission.take() {
                        let _ = sender.send(Err(failure.clone()));
                    }
                    let _ = deliver_driver_event(
                        &route.events,
                        DriverEvent::Error(failure),
                        DELIVERY_GRACE,
                    );
                }
                abandoned.remove(&handle.id);
            }
        }
    }
}

fn publish_slot_completion(engine: &Engine, completion: &mut Option<crate::slots::SlotExecution>) {
    if let Some(completion) = completion {
        completion.finish(engine);
    }
}
fn complete_driver_reply<T, P>(
    engine: &Engine,
    completion: &mut Option<crate::slots::SlotExecution>,
    reply: oneshot::Sender<T>,
    result: T,
    permit: P,
) {
    publish_slot_completion(engine, completion);
    drop(permit);
    let _ = reply.send(result);
}
fn handle_driver_command(
    engine: &mut Engine,
    mut command: DriverCommand,
    completion: &mut Option<crate::slots::SlotExecution>,
) {
    #[cfg(feature = "native-backend")]
    if let DriverCommand::StreamSpeech {
        authority, events, ..
    } = &command
        && (authority.is_cancelled() || events.is_closed())
    {
        crate::metrics::generation_queue_cancelled();
        publish_slot_completion(engine, completion);
        return;
    }
    #[cfg(feature = "native-backend")]
    if let DriverCommand::StreamSpeech {
        request, permit, ..
    } = &mut command
    {
        permit.start();
        request.options.execution_ticket = Some(permit.execution_request.ticket());
    }
    match &mut command {
        DriverCommand::Generate { permit, .. }
        | DriverCommand::GenerateFim { permit, .. }
        | DriverCommand::Prefill { permit, .. }
        | DriverCommand::Transcribe { permit, .. }
        | DriverCommand::Decide { permit, .. }
        | DriverCommand::ScorePair { permit, .. }
        | DriverCommand::Embed { permit, .. }
        | DriverCommand::GenerateImage { permit, .. }
        | DriverCommand::RunWorldWorkflow { permit, .. }
        | DriverCommand::SynthesizeSpeech { permit, .. } => permit.start(),
        _ => {}
    }
    match &mut command {
        DriverCommand::Generate {
            request, permit, ..
        } => request.options.execution_ticket = Some(permit.execution_request.ticket()),
        DriverCommand::GenerateFim {
            options, permit, ..
        } => options.execution_ticket = Some(permit.execution_request.ticket()),
        _ => {}
    }
    let _phase = onnx_genai_engine::execution_metrics::phase_for_worker_command(match &command {
        #[cfg(feature = "native-backend")]
        DriverCommand::StreamSpeech { .. } => {
            onnx_genai_engine::execution_metrics::ExecutionClass::Multimodal
        }
        DriverCommand::Prefill { .. }
        | DriverCommand::Embed { .. }
        | DriverCommand::Decide { .. }
        | DriverCommand::ScorePair { .. } => {
            onnx_genai_engine::execution_metrics::ExecutionClass::Prompt
        }
        DriverCommand::Transcribe { .. }
        | DriverCommand::GenerateImage { .. }
        | DriverCommand::RunWorldWorkflow { .. }
        | DriverCommand::SynthesizeSpeech { .. } => {
            onnx_genai_engine::execution_metrics::ExecutionClass::Multimodal
        }
        _ => onnx_genai_engine::execution_metrics::ExecutionClass::Unclassified,
    });
    match command {
        DriverCommand::Shutdown => {}
        DriverCommand::Realtime(command) => command.run(engine),
        DriverCommand::Slot {
            operation,
            response,
            _permit,
        } => {
            if !response.is_closed() {
                let result = operation.run(engine);
                complete_driver_reply(engine, completion, response, result, _permit);
            }
        }
        DriverCommand::CreateSession {
            reservation,
            acknowledgement,
            response,
        } => {
            let session_id = match engine.create_session() {
                Ok(session_id) => session_id,
                Err(error) => {
                    let _ = response.send(Err(error));
                    return;
                }
            };
            let committed = match reservation.commit() {
                Ok(committed) => committed,
                Err(error) => {
                    let _ = engine.close_session(session_id);
                    let _ = response.send(Err(anyhow::Error::new(error)));
                    return;
                }
            };
            if response.send(Ok(session_id)).is_err() || acknowledgement.recv().is_err() {
                let _ = engine.close_session(session_id);
                return;
            }
            committed.persist();
        }
        DriverCommand::ForkSession {
            source,
            position,
            reservation,
            acknowledgement,
            publication_done,
            response,
        } => {
            let held_source = source;
            let plan = match engine
                .prepare_session_fork(held_source.placement().engine_session_id, position)
            {
                Ok(plan) => plan,
                Err(error) => {
                    drop(held_source);
                    let _ = response.send(Err(anyhow::Error::new(error)));
                    return;
                }
            };
            let child = match engine.fork_session(plan) {
                Ok(child) => child,
                Err(error) => {
                    drop(held_source);
                    let _ = response.send(Err(anyhow::Error::new(error)));
                    return;
                }
            };
            let committed = match reservation.commit() {
                Ok(committed) => committed,
                Err(error) => {
                    let _ = engine.close_session(child);
                    drop(held_source);
                    let _ = response.send(Err(anyhow::Error::new(error)));
                    return;
                }
            };
            if response.send(Ok(child)).is_err() || acknowledgement.recv().is_err() {
                let closed = engine.close_session(child).with_context(|| format!("could not close unpublished fork child {child}; reload this model to discard the unreachable child before retrying"));
                if closed.is_ok() {
                    drop(committed);
                } else {
                    committed.persist();
                }
                drop(held_source);
                let _ = publication_done.send(closed.map(|()| ForkPublicationOutcome::Cancelled));
                return;
            }
            committed.persist();
            drop(held_source);
            let _ = publication_done.send(Ok(ForkPublicationOutcome::Published));
        }
        DriverCommand::SpeculativeControl {
            operation,
            response,
        } => {
            let outcome = match operation {
                SpeculativeControlOp::Status => Ok(engine.speculative_pool_status()),
                SpeculativeControlOp::Switch(mode) => engine.set_active_speculative_mode(mode),
                SpeculativeControlOp::Attach {
                    kind,
                    path,
                    activate,
                } => engine.attach_speculative_sidecar_and_activate(kind, &path, activate),
                SpeculativeControlOp::Detach { kind } => engine.detach_speculative_sidecar(kind),
            };
            let _ = response.send(outcome);
        }
        DriverCommand::CloseSession {
            lease,
            accounting,
            response,
        } => {
            let held_lease = lease;
            let result = engine.close_session(held_lease.placement().engine_session_id);
            if result.is_ok() {
                accounting.session_closed();
            }
            drop(held_lease);
            complete_driver_reply(engine, completion, response, result, ());
        }
        #[cfg(feature = "native-backend")]
        DriverCommand::ExportWorkflowSession {
            source,
            limits,
            response,
        } => {
            let result = (|| {
                use std::io::Seek;
                let mut file =
                    tempfile::tempfile().context("open private workflow migration scratch file")?;
                engine.write_workflow_session_state(
                    source.placement().engine_session_id,
                    &mut file,
                    limits,
                )?;
                file.rewind()
                    .context("rewind workflow migration capsule before transfer")?;
                Ok((source, file))
            })();
            complete_driver_reply(engine, completion, response, result, ());
        }
        #[cfg(feature = "native-backend")]
        DriverCommand::ImportWorkflowSession {
            source,
            registry,
            client_id,
            reservation,
            model_instance,
            mut file,
            limits,
            response,
        } => {
            let result = (|| {
                let worker = reservation.worker();
                let committed = reservation.commit()?;
                let session = engine
                    .create_session()
                    .context("create destination workflow session")?;
                let placement = SessionPlacement::new(worker, session, model_instance);
                let binding = ModelSessionPlacement::new(source.model().clone(), placement);
                let publication = (|| {
                    engine.restore_workflow_session_state(session, &mut file, limits)?;
                    registry.publish_migration(&client_id, &source, binding)
                })();
                if let Err(error) = publication {
                    if let Err(close) = engine.close_session(session) {
                        committed.persist();
                        return Err(close.context(format!("migration publication refused ({error:#}); could not discard unpublished destination session {session}; reload the destination worker")));
                    }
                    return Err(error);
                }
                committed.persist();
                Ok((source, placement))
            })();
            complete_driver_reply(engine, completion, response, result, ());
        }
        DriverCommand::SessionTokenCount {
            session_id,
            response,
        } => {
            let result = engine.session_token_count(session_id);
            complete_driver_reply(engine, completion, response, result, ());
        }
        DriverCommand::SessionPrefillCarry {
            session_id,
            response,
        } => {
            let result = engine.session_prefill_carry(session_id);
            complete_driver_reply(engine, completion, response, result, ());
        }
        DriverCommand::Generate {
            delivery_mode,
            session_id,
            lease,
            request,
            tool_call_policy,
            input,
            admission,
            events,
            permit,
        } => run_generation(
            engine,
            completion,
            session_id,
            input,
            PendingGeneration {
                delivery_mode,
                request: *request,
                tool_call_policy,
                lease,
                admission,
                events,
                permit,
            },
        ),
        DriverCommand::GenerateFim {
            delivery_mode,
            tokens,
            fim_config,
            options,
            admission,
            events,
            permit,
        } => run_fim_generation(
            engine,
            completion,
            tokens,
            fim_config,
            *options,
            delivery_mode,
            (admission, events, permit),
        ),
        // Speech and image are workflow outputs: the package either declares
        // one with the right role or it does not, and the runtime says which.
        // Refusing them up front by package kind would have been a guess about
        // the same question the workflow already answers.
        #[cfg(feature = "native-backend")]
        DriverCommand::StreamSpeech {
            request,
            audio_output,
            format,
            authority,
            admission,
            events,
            permit,
        } => {
            let metrics = GenerationMetrics::start();
            let mut admission = Some(admission);
            let mut on_admission = |info: &onnx_genai_engine::pipeline::AudioStreamFormat| {
                if let Some(sender) = admission.take() {
                    let _ = sender.send(Ok(info.clone()));
                }
            };
            let mut sink = NativePcmSink {
                events: events.clone(),
            };
            let cancellation = authority.clone();
            let result = engine.generate_committed_pcm_stream(
                *request,
                &audio_output,
                format,
                authority,
                Some(&mut on_admission),
                &mut sink,
            );
            // Release the worker before publishing a terminal result, so retry
            // observes the same owner as available after the body completes.
            publish_slot_completion(engine, completion);
            drop(permit);
            drop(metrics);
            match result {
                Ok(_) => deliver_speech_event(&events, SpeechEvent::Finished),
                Err(error) => {
                    if cancellation.is_cancelled()
                        || error.chain().any(|cause| cause.is::<DriverDeliveryError>())
                    {
                        tracing::debug!(output = %audio_output, error = %format!("{error:#}"), "PCM speech delivery stopped");
                    } else {
                        tracing::warn!(output = %audio_output, error = %format!("{error:#}"), "PCM speech generation failed");
                    }
                    let failure = DriverFailure::from_engine_error(&error);
                    if let Some(sender) = admission.take() {
                        let _ = sender.send(Err(failure.clone()));
                    }
                    deliver_speech_event(&events, SpeechEvent::Error(failure));
                }
            }
        }
        DriverCommand::SynthesizeSpeech {
            request,
            audio_output,
            format,
            reply,
            permit,
        } => {
            let _permit = permit;
            let result = engine
                .run_generation_outputs(PipelineGenerateRequest::new(*request))
                .and_then(|outputs| engine.encode_audio_output(&outputs, &audio_output, format));
            complete_driver_reply(engine, completion, reply, result, _permit);
        }
        DriverCommand::GenerateImage {
            request,
            reply,
            permit: _permit,
            track_metrics,
        } => {
            let _metrics = track_metrics.then(GenerationMetrics::start);
            let result = (|| {
                let outputs = engine.run_pipeline_outputs(request.into_pipeline()?)?;
                let image = engine
                    .structured_output_for_role(
                        &outputs,
                        onnx_genai_engine::pipeline::WorkflowOutputRole::Image,
                    )
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "workflow completed without emitting its declared image output"
                        )
                    })?;
                Ok(ProducedImage {
                    values: image.to_vec_f32_lossy()?,
                    shape: image.shape().to_vec(),
                })
            })();
            complete_driver_reply(engine, completion, reply, result, (_permit, _metrics));
        }
        DriverCommand::RunWorldWorkflow {
            request,
            reply,
            permit: _permit,
        } => {
            let _metrics = GenerationMetrics::start();
            let result = (|| {
                let workflow_name = request.workflow_name.clone();
                let image_name = request.image_output_name.clone();
                let video_name = request.video_output_name.clone();
                let audio_name = request.audio_output_name.clone();
                let action_name = request.action_output_name.clone();
                let outputs = engine.run_named_pipeline_outputs(
                    workflow_name.as_deref(),
                    request.into_pipeline()?,
                )?;
                let extract = |name: Option<String>| -> anyhow::Result<Option<ProducedTensor>> {
                    let Some(name) = name else {
                        return Ok(None);
                    };
                    let Some(value) = engine.structured_output_for_name(&outputs, &name) else {
                        return Ok(None);
                    };
                    Ok(Some(ProducedTensor {
                        values: value.to_vec_f32_lossy()?,
                        shape: value.shape().to_vec(),
                    }))
                };
                Ok(ProducedWorldOutput {
                    image: extract(image_name)?,
                    video: extract(video_name)?,
                    audio: extract(audio_name)?,
                    action: extract(action_name)?,
                })
            })();
            complete_driver_reply(engine, completion, reply, result, (_permit, _metrics));
        }
        DriverCommand::Prefill {
            request,
            admission,
            control,
            reply,
            permit: _permit,
        } => {
            let mut admission = Some(admission);
            let result = engine
                .prefill_with_callbacks(
                    request,
                    Some(control),
                    Some(&mut || {
                        if let Some(sender) = admission.take() {
                            let _ = sender.send(Ok(()));
                        }
                    }),
                )
                .map_err(|error| DriverFailure::from_engine_error(&error));
            let rejected = admission.zip(result.as_ref().err().cloned());
            if let Ok(result) = &result {
                crate::metrics::add_prompt_tokens(result.prompt_tokens);
            }
            complete_driver_reply(engine, completion, reply, result, _permit);
            if let Some((sender, failure)) = rejected {
                let _ = sender.send(Err(failure));
            }
        }
        DriverCommand::Transcribe {
            request,
            reply,
            permit: _permit,
        } => {
            if !reply.is_closed() {
                let result = engine.transcribe(*request);
                complete_driver_reply(engine, completion, reply, result, _permit);
            }
        }
        DriverCommand::Decide {
            request,
            reply,
            permit: _permit,
        } => {
            if !reply.is_closed() {
                let result = engine.decide(*request);
                if let Ok(result) = &result {
                    crate::metrics::add_prompt_tokens(result.prompt_tokens());
                }
                complete_driver_reply(engine, completion, reply, result, _permit);
            }
        }
        DriverCommand::DecideBatch {
            request,
            control,
            reply,
            permit: _permit,
        } => {
            if !reply.is_closed() {
                let result = engine.decide_batch_with_control(*request, control);
                if let Ok(result) = &result {
                    crate::metrics::add_prompt_tokens(result.prompt_tokens());
                }
                complete_driver_reply(engine, completion, reply, result, _permit);
            }
        }
        DriverCommand::ScorePair {
            pair,
            reply,
            permit: _permit,
        } => {
            if !reply.is_closed() {
                let result = engine.score_reranking_pair(*pair);
                if let Ok(score) = &result {
                    crate::metrics::add_prompt_tokens(score.prompt_tokens);
                }
                complete_driver_reply(engine, completion, reply, result, _permit);
            }
        }
        DriverCommand::Embed {
            input_ids,
            options,
            reply,
            permit: _permit,
        } => {
            let result = engine.embed_with_options(&input_ids, options);
            complete_driver_reply(engine, completion, reply, result, _permit);
        }
        #[cfg(test)]
        DriverCommand::ResourceSnapshot(reply) => {
            let result = Ok(engine.resource_snapshot());
            complete_driver_reply(engine, completion, reply, result, ());
        }
        #[cfg(test)]
        DriverCommand::MemoryPlanHoldings(reply) => {
            let _ = reply.send(engine.governor().leased_breakdown());
        }
        DriverCommand::SetVramLimit { limit, reply } => {
            let result = engine
                .set_vram_limit(limit)
                .map(|_| engine.resource_snapshot());
            complete_driver_reply(engine, completion, reply, Ok(result), ());
        }
        #[cfg(test)]
        DriverCommand::BarrierGenerate {
            session_id,
            barrier,
            request,
            response,
        } => {
            barrier.wait();
            let result = engine.generate_in_session(session_id, *request);
            publish_slot_completion(engine, completion);
            let _ = response.send(result);
        }
        #[cfg(test)]
        DriverCommand::Block { entered, release } => {
            let _ = entered.send(());
            let _ = release.recv();
        }
        #[cfg(test)]
        DriverCommand::Panic => panic!("injected worker failure"),
    }
}

/// How long a consumer may hold up the driver before it counts as stalled.
///
/// The driver serves every generation — batched rows and solo requests alike —
/// from one thread, so a consumer that stops reading holds up everyone behind
/// it. Two bounds pin this value. It must be far longer than the microseconds
/// an awake receiver needs to drain a `DRIVER_OUTPUT_BUFFER`-sized burst, so a
/// consumer that is merely *behind* is never mistaken for a dead one. And it
/// must stay well inside the time a caller is willing to wait for an unrelated
/// request, because abandoning a consumer that has genuinely stopped reading is
/// what preserves the guarantee that no single route can wedge the driver.
const DELIVERY_GRACE: Duration = Duration::from_secs(1);

/// How often to retry a full channel while waiting out the grace period.
const DELIVERY_RETRY_INTERVAL: Duration = Duration::from_millis(1);

/// Deliver a driver event, waiting briefly for capacity instead of dropping the
/// route the moment its channel is full.
///
/// `try_send` alone cannot tell "the consumer went away" from "the consumer is
/// briefly behind", and the bounded channel holds only `DRIVER_OUTPUT_BUFFER`
/// events. Treating a full buffer as a disconnect aborted every generation
/// longer than the buffer — "stream receiver closed: no available capacity" —
/// while the client was still connected and reading, and then dropped the
/// terminal event into that same full buffer, so the caller was told
/// "generation stream ended before result" instead of what actually went wrong.
///
/// Driver generation runs on a dedicated OS thread, never on the async runtime,
/// so waiting here parks that one thread rather than stalling the reactor. The
/// wait is bounded by `grace` so a consumer that has genuinely stopped reading
/// still loses its route and cannot wedge other rows.
fn deliver_driver_event(
    events: &DriverEventSender,
    event: DriverEvent,
    grace: Duration,
) -> Result<(), DriverDeliveryError> {
    let mut pending = match events.try_send(event) {
        Ok(()) => return Ok(()),
        Err(mpsc::error::TrySendError::Full(event)) => event,
        Err(mpsc::error::TrySendError::Closed(_)) => {
            return Err(DriverDeliveryError::Disconnected);
        }
    };
    let deadline = Instant::now() + grace;
    loop {
        if Instant::now() >= deadline {
            return Err(DriverDeliveryError::Stalled);
        }
        thread::sleep(DELIVERY_RETRY_INTERVAL);
        pending = match events.try_send(*pending) {
            Ok(()) => return Ok(()),
            Err(mpsc::error::TrySendError::Full(event)) => event,
            Err(mpsc::error::TrySendError::Closed(_)) => {
                return Err(DriverDeliveryError::Disconnected);
            }
        };
    }
}

/// Deliver one event to a single request's own output channel.
///
/// The solo paths own their channel outright and have nothing to report a
/// typed stall to, so they take the default grace and surface either failure as
/// an ordinary error that ends the generation.
fn deliver_event(events: &DriverEventSender, event: DriverEvent) -> anyhow::Result<()> {
    deliver_driver_event(events, event, DELIVERY_GRACE).map_err(anyhow::Error::new)
}

#[cfg(test)]
mod image_metrics_tests {
    use std::path::PathBuf;

    use super::*;
    use crate::state::AppState;

    #[tokio::test]
    async fn failed_image_execution_restores_pending_metric() {
        let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/comfyui_workflows/txt2img_sd15");
        let state = AppState::load(&model_dir, Some("image-metrics-error".to_string())).unwrap();
        let handle = state
            .registry
            .resolve("image-metrics-error")
            .unwrap()
            .unwrap();
        let baseline = crate::metrics::snapshot().pending_requests;

        // Omitting the required application-owned negative-prompt input makes
        // the workflow fail after the image command starts.
        let result = handle
            .engine
            .generate_image(ImageExecutionRequest {
                request: GenerateRequest {
                    prompt: onnx_genai_engine::GeneratePrompt::TokenIds(vec![2, 3]),
                    options: GenerateOptions {
                        max_new_tokens: 1,
                        seed: Some(1),
                        ..GenerateOptions::default()
                    },
                },
                inputs: Vec::new(),
            })
            .await
            .expect("image command submitted");

        assert!(
            result.is_err(),
            "malformed image workflow request must fail"
        );
        assert_eq!(crate::metrics::snapshot().pending_requests, baseline);
    }
}

/// Why a driver event could not be handed to its consumer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DriverDeliveryError {
    /// The receiver was dropped.
    Disconnected,
    /// The receiver is still alive but stopped draining within the grace period.
    Stalled,
}

impl std::fmt::Display for DriverDeliveryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disconnected => formatter.write_str("stream receiver closed"),
            Self::Stalled => {
                formatter.write_str("stream consumer stalled: output buffer stayed full")
            }
        }
    }
}

impl std::error::Error for DriverDeliveryError {}

/// Run one generation, from whatever the request carried.
///
/// One function, because there is one runtime beneath it. A session id names
/// the conversation to continue and the engine resolves what continues it; the
/// bound tensors are what the request arrived with, and a request carrying them
/// is bound as a workflow request because that is the only way to deliver them.
/// Neither branch asks what kind of package is loaded.
fn generation_control_for_events(events: &DriverEventSender) -> GenerationControl {
    let cancellation_events = events.clone();
    let progress_events = events.clone();
    // Shutdown withdraws admission and rejects queued commands. An already
    // admitted turn drains; its real receiver still governs cancellation.
    GenerationControl::from_cancellation_probe(move || cancellation_events.is_closed())
        .with_prompt_progress(move |progress| {
            deliver_event(&progress_events, DriverEvent::PromptProgress(progress))
        })
}

fn run_generation(
    engine: &mut Engine,
    completion: &mut Option<crate::slots::SlotExecution>,
    session_id: Option<SessionId>,
    input: Option<MultimodalInput>,
    pending: PendingGeneration,
) {
    let PendingGeneration {
        delivery_mode,
        request,
        tool_call_policy,
        lease,
        admission,
        events,
        permit,
    } = pending;
    let metrics = GenerationMetrics::start();
    let bound = match input
        .map(|input| {
            input.bind(
                PipelineGenerateRequest::new(request.clone())
                    .with_tool_call_policy(tool_call_policy.clone()),
            )
        })
        .transpose()
    {
        Ok(bound) => bound,
        Err(error) => {
            let failure = DriverFailure::internal(format!("{error:#}"));
            publish_slot_completion(engine, completion);
            drop(permit);
            let _ = admission.send(Err(failure.clone()));
            let _ = events.try_send(DriverEvent::Error(failure));
            return;
        }
    };
    // Tensor-bound requests keep their declared workflow transaction. Plain
    // Native streams select a committed decoder cursor explicitly below.
    let _ = delivery_mode; // Also consumed by reference-only feature builds.
    let generation_control = generation_control_for_events(&events);
    let bound = bound.map(|request| request.with_generation_control(generation_control.clone()));
    let mut admission = Some(admission);
    let metrics = std::sync::Arc::new(std::sync::Mutex::new(metrics));
    let mut callback = |token: GenerateToken| -> anyhow::Result<()> {
        metrics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .token();
        deliver_event(&events, DriverEvent::Token(token))
    };
    let result = {
        let mut admitted = || {
            if let Some(sender) = admission.take() {
                let _ = sender.send(Ok(()));
            }
        };
        match (bound, session_id) {
            // A request carrying tensors is still a request in a conversation.
            // Dropping the session here would lose every `scope: session` cell
            // the package declares — silently, since the generation still
            // succeeds — which is exactly the multimodal multi-turn case
            // sessions were opened up for.
            (Some(bound), session) => {
                let bound = match session {
                    Some(session) => bound.with_session_id(session.to_string()),
                    None => bound,
                };
                #[cfg(feature = "native-backend")]
                {
                    if matches!(delivery_mode, GenerationDelivery::Streaming) {
                        // The bound request retains the cancellation control.
                        // Drop its other owner before the runtime converts it
                        // into the exclusive committed-stream authority.
                        drop(generation_control);
                        engine.generate_with_pipeline_stream_callbacks(
                            bound,
                            Some(&mut admitted),
                            Some(&mut callback),
                            &mut NativeBatchSink {
                                events: events.clone(),
                                metrics: metrics.clone(),
                            },
                        )
                    } else {
                        engine.generate_with_pipeline_callbacks(
                            bound,
                            Some(&mut admitted),
                            Some(&mut callback),
                        )
                    }
                }
                #[cfg(not(feature = "native-backend"))]
                {
                    engine.generate_with_pipeline_callbacks(
                        bound,
                        Some(&mut admitted),
                        Some(&mut callback),
                    )
                }
            }
            #[cfg(feature = "native-backend")]
            (None, session)
                if matches!(delivery_mode, GenerationDelivery::Streaming)
                    && engine.has_native_decode_session() =>
            {
                generation_control
                    .into_streaming()
                    .map_err(anyhow::Error::from)
                    .and_then(|authority| {
                        engine.generate_committed_batches_with_tool_policy_sink(
                            session,
                            request,
                            tool_call_policy,
                            authority,
                            Some(&mut admitted),
                            &mut NativeBatchSink {
                                events: events.clone(),
                                metrics: metrics.clone(),
                            },
                        )
                    })
            }
            (None, Some(session_id)) => engine.generate_in_session_with_tool_policy_callbacks(
                session_id,
                request,
                tool_call_policy,
                Some(generation_control),
                Some(&mut admitted),
                Some(&mut callback),
            ),
            (None, None) => engine.generate_with_tool_policy_callbacks(
                request,
                tool_call_policy,
                Some(generation_control),
                Some(&mut admitted),
                Some(&mut callback),
            ),
        }
    };
    // Commit the readable owner state before any terminal channel can wake a client.
    publish_slot_completion(engine, completion);
    // The engine has committed whatever this turn wrote to the session, so the
    // conversation is consistent and the next turn may take the lease. Released
    // *before* the terminal event rather than after this function returns: a
    // client that reads "finished" and immediately sends the next turn would
    // otherwise race the guard's drop and be told its own completed turn is
    // still in flight. A turn admitted at this instant still runs after this
    // one — the worker that would run it is this thread, and it is here.
    drop(lease);
    // Completion also makes admission capacity available before the client can
    // observe its terminal event and immediately submit another request.
    drop(permit);
    match result {
        Ok(result) => {
            metrics
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .result(result.token_ids.len(), result.prefix_cache_hit_len);
            let publications = engine.take_committed_workflow_publications();
            if !publications.is_empty() {
                let encoded = publications
                    .iter()
                    .map(crate::sse::buffered_workflow_publication)
                    .collect::<anyhow::Result<Vec<_>>>();
                match encoded {
                    Ok(encoded) => {
                        let _ = deliver_event(&events, DriverEvent::WorkflowPublications(encoded));
                    }
                    Err(error) => {
                        let _ = deliver_event(
                            &events,
                            DriverEvent::Error(DriverFailure::internal(format!(
                                "committed workflow output serialization failed after semantic \
                                 commit: {error:#}; the committed turn remains durable and will \
                                 not be replayed"
                            ))),
                        );
                        return;
                    }
                }
            }
            let _ = deliver_event(&events, DriverEvent::Finished(result));
        }
        Err(err) => {
            let failure = DriverFailure::from_engine_error(&err);
            if let Some(sender) = admission.take() {
                let _ = sender.send(Err(failure.clone()));
            }
            let _ = deliver_event(&events, DriverEvent::Error(failure));
        }
    }
}

fn run_fim_generation(
    engine: &mut Engine,
    completion: &mut Option<crate::slots::SlotExecution>,
    tokens: Vec<u32>,
    fim_config: FimConfig,
    options: GenerateOptions,
    delivery_mode: GenerationDelivery,
    delivery: (
        oneshot::Sender<Result<(), DriverFailure>>,
        DriverEventSender,
        WorkerPermit,
    ),
) {
    let _ = delivery_mode; // Reference-only builds retain their existing strategy.
    let (admission, events, permit) = delivery;
    let mut metrics = GenerationMetrics::start();
    let mut admission = Some(admission);
    let control = generation_control_for_events(&events);
    let mut callback = |token| {
        metrics.token();
        deliver_event(&events, DriverEvent::Token(token))
    };
    let result = {
        let mut admitted = || {
            if let Some(sender) = admission.take() {
                let _ = sender.send(Ok(()));
            }
        };
        let request = GenerateRequest {
            prompt: onnx_genai_engine::GeneratePrompt::TokenIds(tokens),
            options,
        };
        #[cfg(feature = "native-backend")]
        {
            if matches!(delivery_mode, GenerationDelivery::Streaming)
                && engine.has_native_decode_session()
            {
                control
                    .into_streaming()
                    .map_err(anyhow::Error::from)
                    .and_then(|authority| {
                        engine.generate_fim_committed_stream_with_callbacks(
                            request,
                            &fim_config,
                            authority,
                            Some(&mut admitted),
                            Some(&mut callback),
                        )
                    })
            } else {
                engine.generate_fim_request_with_config_and_callbacks(
                    request,
                    &fim_config,
                    Some(control),
                    Some(&mut admitted),
                    Some(&mut callback),
                )
            }
        }
        #[cfg(not(feature = "native-backend"))]
        {
            engine.generate_fim_request_with_config_and_callbacks(
                request,
                &fim_config,
                Some(control),
                Some(&mut admitted),
                Some(&mut callback),
            )
        }
    };
    publish_slot_completion(engine, completion);
    drop(permit);
    match result {
        Ok(result) => {
            metrics.result(result.token_ids.len(), result.prefix_cache_hit_len);
            let _ = deliver_event(&events, DriverEvent::Finished(result));
        }
        Err(err) => {
            let failure = DriverFailure::from_engine_error(&err);
            if let Some(sender) = admission.take() {
                let _ = sender.send(Err(failure.clone()));
            }
            let _ = deliver_event(&events, DriverEvent::Error(failure));
        }
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    struct IsSend<T: ?Sized>(std::marker::PhantomData<T>);
    trait SendFallback {
        const VALUE: bool = false;
    }
    impl<T: ?Sized> SendFallback for IsSend<T> {}
    #[allow(dead_code)]
    impl<T: ?Sized + Send> IsSend<T> {
        const VALUE: bool = true;
    }

    struct EngineDropThread(std::sync::mpsc::SyncSender<thread::ThreadId>);

    impl Drop for EngineDropThread {
        fn drop(&mut self) {
            let _ = self.0.send(thread::current().id());
        }
    }

    async fn block_worker(driver: &EngineDriver) -> std::sync::mpsc::SyncSender<()> {
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        driver
            .workers
            .primary_sender()
            .unwrap()
            .send(DriverCommand::Block {
                entered: entered_tx,
                release: release_rx,
            })
            .await
            .unwrap();
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker entered blocking command");
        release_tx
    }

    async fn wait_for_prior_commands(driver: &EngineDriver) {
        let release = block_worker(driver).await;
        release.send(()).unwrap();
    }

    #[test]
    fn engine_worker_state_is_structurally_not_send() {
        const {
            assert!(
                !IsSend::<EngineWorkerState<()>>::VALUE,
                "engine worker state must not cross threads"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn two_ort_workers_run_distinct_sessions_concurrently_with_colliding_local_ids() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let model_directory =
            onnx_genai_model_io::ModelDirectory::load(&model_dir).expect("resolve tiny fixture");
        let config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
            ..onnx_genai_engine::EngineConfig::default()
        };
        let build_config = config.clone();
        let (driver, ()) = EngineDriver::start_workers(
            move || {
                let engine = Engine::from_dir(&model_dir, build_config.clone())?;
                let factory = Arc::new(
                    engine
                        .ort_worker_factory(model_directory, build_config)
                        .expect("CPU ORT session supports concurrent Run"),
                );
                Ok((engine, (), Arc::new(OwnerEngineWorkerFactory::Ort(factory))))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            Arc::new(Default::default()),
        )
        .expect("start two ORT workers");

        let first = driver.create_session().await.expect("first session");
        let second = driver.create_session().await.expect("second session");
        assert_eq!(first.worker, WorkerId::new(0));
        assert_eq!(second.worker, WorkerId::new(1));
        assert_eq!(
            first.engine_session_id, second.engine_session_id,
            "worker-local session ids may collide; placement keeps them distinct"
        );

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut request =
            GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![1]));
        request.options.max_new_tokens = 2;
        request.options.stop_on_eos = false;
        let (first_tx, first_rx) = std::sync::mpsc::sync_channel(1);
        let (second_tx, second_rx) = std::sync::mpsc::sync_channel(1);
        driver
            .workers
            .sender_for(first.worker)
            .unwrap()
            .send(DriverCommand::BarrierGenerate {
                session_id: first.engine_session_id,
                barrier: Arc::clone(&barrier),
                request: Box::new(request.clone()),
                response: first_tx,
            })
            .await
            .unwrap();
        driver
            .workers
            .sender_for(second.worker)
            .unwrap()
            .send(DriverCommand::BarrierGenerate {
                session_id: second.engine_session_id,
                barrier,
                request: Box::new(request),
                response: second_tx,
            })
            .await
            .unwrap();

        let deadline = Duration::from_secs(10);
        assert!(
            first_rx
                .recv_timeout(deadline)
                .expect("worker 0 crossed the barrier")
                .is_ok()
        );
        assert!(
            second_rx
                .recv_timeout(deadline)
                .expect("worker 1 crossed the barrier")
                .is_ok()
        );
        driver.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn w2_resource_snapshot_tracks_worker1_host_release_without_worker0_command() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let model_directory =
            onnx_genai_model_io::ModelDirectory::load(&model_dir).expect("resolve tiny fixture");
        let config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
            ..onnx_genai_engine::EngineConfig::default()
        };
        let build_config = config.clone();
        let (driver, ()) = EngineDriver::start_workers(
            move || {
                let engine = Engine::from_dir(&model_dir, build_config.clone())?;
                let factory = Arc::new(
                    engine
                        .ort_worker_factory(model_directory, build_config)
                        .expect("CPU ORT session supports concurrent Run"),
                );
                Ok((engine, (), Arc::new(OwnerEngineWorkerFactory::Ort(factory))))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            Arc::new(Default::default()),
        )
        .expect("start two ORT workers");

        let mut worker0_at_ready = driver
            .resource_snapshot
            .lock()
            .unwrap()
            .clone()
            .expect("worker 0 readiness snapshot");
        let backing = driver.parallel_policy.backing.as_ref().unwrap().clone();
        worker0_at_ready.host_ram.used = worker0_at_ready
            .host_ram
            .used
            .checked_sub(backing.startup_readiness_payload_bytes)
            .unwrap();
        let both_workers = driver.resource_snapshot().await.unwrap();
        assert!(
            both_workers.host_ram.used > worker0_at_ready.host_ram.used,
            "worker 1 KV allocation must appear without a worker 0 refresh: worker0={}, live={}",
            worker0_at_ready.host_ram.used,
            both_workers.host_ram.used,
        );

        driver
            .workers
            .sender_for(WorkerId::new(1))
            .unwrap()
            .send(DriverCommand::Panic)
            .await
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while driver.worker_statuses()[1].worker.health != crate::worker::WorkerHealth::Failed {
            assert!(Instant::now() < deadline, "worker 1 did not report failure");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        let after_worker1_failure = driver.resource_snapshot().await.unwrap();
        assert_eq!(
            after_worker1_failure.host_ram.used, worker0_at_ready.host_ram.used,
            "worker 1 KV release must disappear without executing a worker 0 command",
        );

        driver.shutdown();
        let after_teardown = driver.resource_snapshot().await.unwrap();
        assert_eq!(
            after_teardown.host_ram.used, backing.retained_payload_bytes,
            "only the actual live driver metadata may remain funded after Engines stop"
        );
        assert_eq!(after_teardown.vram.used, 0);
        let accounting = driver.memory_accounting.clone().unwrap();
        drop(driver);
        assert_eq!(
            accounting.host_snapshot().used,
            0,
            "final driver metadata destruction must refund its real backing"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn one_worker_failure_loses_only_its_sessions() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let model_directory =
            onnx_genai_model_io::ModelDirectory::load(&model_dir).expect("resolve tiny fixture");
        let config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
            ..onnx_genai_engine::EngineConfig::default()
        };
        let build_config = config.clone();
        let (driver, ()) = EngineDriver::start_workers(
            move || {
                let engine = Engine::from_dir(&model_dir, build_config.clone())?;
                let factory = Arc::new(
                    engine
                        .ort_worker_factory(model_directory, build_config)
                        .expect("CPU ORT session supports concurrent Run"),
                );
                Ok((engine, (), Arc::new(OwnerEngineWorkerFactory::Ort(factory))))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            Arc::new(Default::default()),
        )
        .expect("start two ORT workers");
        let lost = driver.create_session().await.expect("worker 0 session");
        let survivor = driver.create_session().await.expect("worker 1 session");

        driver
            .workers
            .sender_for(lost.worker)
            .unwrap()
            .send(DriverCommand::Panic)
            .await
            .unwrap();
        let timeout = Instant::now() + Duration::from_secs(5);
        loop {
            if driver.worker_statuses()[0].worker.health == crate::worker::WorkerHealth::Failed {
                break;
            }
            assert!(Instant::now() < timeout, "worker 0 did not report failure");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(
            driver.worker_statuses()[0].worker.live_sessions,
            0,
            "failed-worker placements are invalidated"
        );
        let leases = crate::lease::SessionLeases::with_shards(1);
        let lease = leases
            .acquire(driver.binding(lost), "lost-session")
            .expect("the failed worker cannot strand the routing lease");
        assert!(matches!(
            driver
                .generate_on(
                    Some(lease),
                    warmup_request(),
                    ToolCallPolicy::Disabled,
                    None,
                    GenerationDelivery::Buffered,
                    None,
                )
                .await,
            Err(GenerateSubmitError::Failed(DriverFailure {
                kind: DriverFailureKind::WorkerUnavailable,
                ..
            }))
        ));

        let lost_error = driver
            .session_token_count(lost)
            .await
            .expect_err("the failed worker's session is lost");
        assert!(
            lost_error
                .to_string()
                .contains("sessions placed on this worker"),
            "{lost_error:#}"
        );
        assert!(
            driver.session_token_count(survivor).await.is_ok(),
            "worker 1 remains available"
        );
        let replacement = driver
            .create_session()
            .await
            .expect("healthy worker accepts");
        assert_eq!(replacement.worker, WorkerId::new(1));
        driver.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelled_session_and_embedding_calls_finish_worker_owned_cleanup() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let (driver, ()) = EngineDriver::start(
            move || {
                Ok((
                    Engine::from_dir(&model_dir, onnx_genai_engine::EngineConfig::default())?,
                    (),
                ))
            },
            1,
            8,
            Arc::new(Default::default()),
        )
        .expect("load tiny fixture");

        // Cancellation after enqueue drops the acknowledgement and response.
        // The worker creates, closes, and releases the pending reservation.
        let create_release = block_worker(&driver).await;
        let pending_create = driver.enqueue_session_creation_on(None).await.unwrap();
        drop(pending_create);
        create_release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);

        // Even after the response was delivered, ownership is not transferred
        // until the submitting future sends its non-awaiting acknowledgement.
        let mut delivered_create = driver.enqueue_session_creation_on(None).await.unwrap();
        (&mut delivered_create.response).await.unwrap().unwrap();
        drop(delivered_create);
        wait_for_prior_commands(&driver).await;
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);

        // A close command owns both the exclusive lease and its accounting.
        // Dropping the response receiver cannot admit another turn early or
        // leave the live-session count behind.
        let session = driver.create_session().await.unwrap();
        let leases = crate::lease::SessionLeases::with_shards(1);
        let binding = driver.binding(session);
        let lease = leases.acquire(binding.clone(), "cancel-close").unwrap();
        let close_release = block_worker(&driver).await;
        let close_response = driver.enqueue_session_close(lease).await.unwrap();
        drop(close_response);
        assert!(leases.is_held(&binding));
        close_release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert!(!leases.is_held(&binding));
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);

        // Embedding admission and turn accounting travel with the queued work.
        // They stay charged after the caller disconnects and release only once
        // the worker has actually attempted the embedding.
        let embed_release = block_worker(&driver).await;
        let embed_response = driver
            .enqueue_embedding(vec![1], EmbeddingOptions::default())
            .await
            .unwrap();
        drop(embed_response);
        assert_eq!(driver.generation_capacity.available_permits(), 7);
        assert_eq!(driver.worker_statuses()[0].worker.active_turns, 1);
        embed_release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert_eq!(driver.generation_capacity.available_permits(), 8);
        assert_eq!(driver.worker_statuses()[0].worker.active_turns, 0);

        driver.shutdown();
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn portable_native_workflow_missing_ack_is_uncertain() {
        let (response, imported) = oneshot::channel::<anyhow::Result<()>>();
        drop(response);
        assert!(matches!(
            migration_ack(imported.await),
            Err(WorkflowMigrationError::Uncertain(_))
        ));
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn portable_native_workflow_migrates_between_two_real_serving_workers()
    -> anyhow::Result<()> {
        verify_portable_workflow_migration(false).await
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn portable_native_workflow_retirement_failure_keeps_destination() -> anyhow::Result<()> {
        verify_portable_workflow_migration(true).await
    }

    #[cfg(feature = "native-backend")]
    async fn verify_portable_workflow_migration(fail_retirement: bool) -> anyhow::Result<()> {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decoder");
        let config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            native_state_files: onnx_genai_engine::NativeStateFilePolicy::Required,
            ..Default::default()
        };
        let provider = Arc::new(crate::state::ServerMemoryAuthorities::new(
            config.limits.vram_limit,
        ));
        let (driver, ()) = EngineDriver::start_workers(
            move || {
                let engine = Engine::from_dir_with_memory_authority_provider(
                    &path,
                    config.clone(),
                    provider.clone(),
                )?;
                let factory = engine.native_cpu_worker_factory(path, config, provider)?;
                Ok((
                    engine,
                    (),
                    Arc::new(OwnerEngineWorkerFactory::NativeCpu(Box::new(factory))),
                ))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            Arc::new(Default::default()),
        )?;
        let first = driver.create_session_on(Some(WorkerId::PRIMARY)).await?;
        let second = driver.create_session_on(Some(WorkerId::new(1))).await?;
        assert_ne!(first.worker, second.worker);
        assert_eq!(driver.session_token_count(first).await?, 0);
        assert_eq!(driver.session_token_count(second).await?, 0);
        let registry = crate::session::SessionRegistry::new(2);
        let binding = driver.binding(first);
        registry.insert("moving".into(), binding.clone())?;
        registry.insert("control".into(), driver.binding(second))?;
        async fn turn(
            driver: &EngineDriver,
            registry: &crate::session::SessionRegistry,
            id: &str,
            prompt: Vec<u32>,
        ) -> anyhow::Result<Vec<u32>> {
            let lease = registry.acquire(registry.get(id)?.context("missing test session")?, id)?;
            let mut request =
                GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(prompt));
            request.options.max_new_tokens = 2;
            request.options.stop_on_eos = false;
            let mut generation = driver
                .generate_on(
                    Some(lease),
                    request,
                    ToolCallPolicy::Disabled,
                    None,
                    GenerationDelivery::Buffered,
                    None,
                )
                .await
                .map_err(|error| anyhow::anyhow!("submit workflow turn: {error:?}"))?;
            generation.admission.await??;
            while let Some(event) = generation.events.recv().await {
                match event {
                    DriverEvent::Finished(result) => {
                        return Ok(result.token_ids.into_iter().collect());
                    }
                    DriverEvent::Error(error) => return Err(error.into()),
                    _ => {}
                }
            }
            anyhow::bail!("worker did not report completion")
        }
        let mut prompt = vec![1];
        let prefix = turn(&driver, &registry, "moving", prompt.clone()).await?;
        assert_eq!(
            prefix,
            turn(&driver, &registry, "control", prompt.clone()).await?
        );
        prompt.extend(prefix);
        prompt.push(1);
        assert!(matches!(
            driver
                .migrate_workflow_session(
                    registry.clone(),
                    "moving".into(),
                    second.worker,
                    onnx_genai_engine::WorkflowStateFileLimits {
                        max_bytes: 1,
                        ..Default::default()
                    },
                )
                .await,
            Err(WorkflowMigrationError::Refused(_))
        ));
        assert_eq!(registry.inspect_placement("moving")?, Some(binding.clone()));
        let count = driver.session_token_count(first).await?;
        assert!(count > 0);
        let (response, imported) = oneshot::channel();
        driver
            .workers
            .sender_for(second.worker)?
            .send(DriverCommand::ImportWorkflowSession {
                source: registry.acquire(binding.clone(), "moving")?,
                registry: registry.clone(),
                client_id: "moving".into(),
                reservation: driver.workers.reserve_session_on(second.worker)?,
                model_instance: driver.workers.model_instance(),
                file: tempfile::tempfile()?,
                limits: Default::default(),
                response,
            })
            .await
            .map_err(|_| anyhow::anyhow!("destination worker stopped before refusal test"))?;
        assert!(matches!(
            migration_ack(imported.await),
            Err(WorkflowMigrationError::Refused(_))
        ));
        assert_eq!(registry.inspect_placement("moving")?, Some(binding.clone()));
        assert_eq!(driver.session_token_count(first).await?, count);
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 1);
        let moved = if fail_retirement {
            let error = driver
                .migrate_workflow_session_with_retirement(
                    registry.clone(),
                    "moving".into(),
                    second.worker,
                    Default::default(),
                    move |_, lease| async move {
                        assert_eq!(lease.placement(), first);
                        anyhow::bail!("injected source retirement failure")
                    },
                )
                .await
                .expect_err("source retirement was refused");
            assert!(error.to_string().contains("do not retry migration"));
            let WorkflowMigrationError::RetirementFailed {
                destination,
                source_placement,
                error,
            } = error
            else {
                anyhow::bail!("expected a committed destination, got {error:#}");
            };
            assert_eq!(source_placement, first);
            assert_eq!(destination.worker, second.worker);
            assert_eq!(error.to_string(), "injected source retirement failure");
            assert_eq!(driver.session_token_count(first).await?, count);
            destination
        } else {
            driver
                .migrate_workflow_session(
                    registry.clone(),
                    "moving".into(),
                    second.worker,
                    Default::default(),
                )
                .await?
        };
        assert_eq!(
            registry.inspect_placement("moving")?,
            Some(driver.binding(moved))
        );
        assert!(matches!(
            registry.acquire(binding, "moving"),
            Err(onnx_genai_engine::PackageExecutionError::SessionPlacementChanged { .. })
        ));
        assert_eq!(driver.session_token_count(moved).await?, count);
        assert_eq!(
            turn(&driver, &registry, "moving", prompt.clone()).await?,
            turn(&driver, &registry, "control", prompt).await?
        );
        assert_eq!(
            driver.worker_statuses()[0].worker.live_sessions,
            usize::from(fail_retirement)
        );
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 2);
        driver.shutdown();
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn i32_max_owners_are_refused_by_real_host_backing_before_additional_workers() {
        use onnx_genai_engine::MemoryAuthorityProvider;
        use onnx_runtime_memory_api::Tier;
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-scalar-gqa");
        let mut config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            ..Default::default()
        };
        config.limits.host_ram_limit = ResourceLimit::Bytes(32 * 1024 * 1024);
        let provider = Arc::new(crate::state::ServerMemoryAuthorities::new(
            config.limits.vram_limit,
        ));
        let manager = provider.process_memory_manager();
        let additions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = additions.clone();
        let error = match EngineDriver::start_inner(
            move || {
                let engine = Engine::from_dir_with_memory_authority_provider(
                    &path,
                    config.clone(),
                    provider.clone(),
                )?;
                let factory = engine.native_cpu_worker_factory(path, config, provider)?;
                Ok((
                    engine,
                    (),
                    Some(Arc::new(OwnerEngineWorkerFactory::NativeCpu(Box::new(
                        factory,
                    )))),
                ))
            },
            crate::ParallelWorkerCount::new(i32::MAX as usize).unwrap(),
            1,
            1,
            (),
            Arc::new(move |_| {
                observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            }),
            Arc::new(Default::default()),
        ) {
            Ok(_) => {
                panic!("giant owner layout must not allocate outside the canonical Host budget")
            }
            Err(error) => format!("{error:#}"),
        };
        assert!(
            error.contains("worker handle table") && error.contains("--parallel"),
            "{error}"
        );
        assert_eq!(additions.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert_eq!(
            manager.process_used(Tier::Host),
            0,
            "failed pre-allocation cohort must refund every reservation and primary Engine"
        );
    }

    #[test]
    fn queued_command_product_and_tokio_capacity_refuse_before_engine_construction() {
        for depth in [0, usize::MAX, Semaphore::MAX_PERMITS] {
            let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let observed = called.clone();
            let result = EngineDriver::start_inner(
                move || -> anyhow::Result<(Engine, (), Option<Arc<OwnerEngineWorkerFactory>>)> {
                    observed.store(true, std::sync::atomic::Ordering::SeqCst);
                    anyhow::bail!("engine construction must not run for invalid queue layout")
                },
                crate::ParallelWorkerCount::new(i32::MAX as usize).unwrap(),
                1,
                depth,
                (),
                Arc::new(|_| Ok(())),
                Arc::new(Default::default()),
            );
            assert!(result.is_err());
            assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
        }
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_partial_startup_joins_owner_and_releases_canonical_memory() {
        use onnx_genai_engine::MemoryAuthorityProvider;
        use onnx_runtime_memory_api::Tier;
        let package = crate::tests::external_weight_mtp_worker_fixture();
        let path = package.path().to_path_buf();
        let config = crate::tests::explicit_native_mtp_worker_config(&path);
        let provider = Arc::new(crate::state::ServerMemoryAuthorities::new(
            config.limits.vram_limit,
        ));
        let manager = provider.process_memory_manager();
        let observed = manager.clone();
        let caller = thread::current().id();
        let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);
        let error = match EngineDriver::start_inner(
            move || {
                let engine = Engine::from_dir_with_memory_authority_provider(
                    &path,
                    config.clone(),
                    provider.clone(),
                )?;
                let factory = engine.native_cpu_worker_factory(path, config, provider)?;
                Ok((
                    engine,
                    (),
                    Some(Arc::new(OwnerEngineWorkerFactory::NativeCpu(Box::new(
                        factory,
                    )))),
                ))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            EngineDropThread(dropped_tx),
            Arc::new(move |_| {
                anyhow::ensure!(
                    observed.process_used(Tier::Host) > 0,
                    "the first Native owner must really allocate before the injected failure"
                );
                anyhow::bail!("injected additional Native owner failure")
            }),
            Arc::new(Default::default()),
        ) {
            Ok(_) => panic!("additional owner failure must roll back startup"),
            Err(error) => error,
        };
        assert!(
            format!("{error:#}").contains("startup was rolled back after 1 of 2"),
            "{error:#}"
        );
        assert_ne!(
            dropped_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("the ready owner must be joined"),
            caller
        );
        assert_eq!(
            manager.process_used(Tier::Host),
            0,
            "rollback must release Native allocations on their actual owner"
        );
    }

    #[test]
    fn partial_worker_startup_rolls_back_and_joins_ready_workers() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let model_directory =
            onnx_genai_model_io::ModelDirectory::load(&model_dir).expect("resolve tiny fixture");
        let config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
            ..onnx_genai_engine::EngineConfig::default()
        };
        let build_config = config.clone();
        let caller = thread::current().id();
        let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);

        let error = match EngineDriver::start_inner(
            move || {
                let engine = Engine::from_dir(&model_dir, build_config.clone())?;
                let factory = Arc::new(
                    engine
                        .ort_worker_factory(model_directory, build_config)
                        .expect("CPU ORT session supports concurrent Run"),
                );
                Ok((
                    engine,
                    (),
                    Some(Arc::new(OwnerEngineWorkerFactory::Ort(factory))),
                ))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            EngineDropThread(dropped_tx),
            Arc::new(|worker| {
                anyhow::ensure!(
                    worker != WorkerId::new(1),
                    "injected worker startup failure"
                );
                Ok(())
            }),
            Arc::new(Default::default()),
        ) {
            Ok(_) => panic!("the injected second-worker failure must abort pool startup"),
            Err(error) => error,
        };

        assert!(
            format!("{error:#}").contains("startup was rolled back after 1 of 2"),
            "{error:#}"
        );
        assert_ne!(
            dropped_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("ready worker was shut down and joined"),
            caller,
            "the first engine must be destroyed on its owner thread"
        );
    }

    fn pending_route() -> (
        DriverRoute,
        oneshot::Receiver<Result<(), DriverFailure>>,
        DriverEventReceiver,
    ) {
        let (admission, admission_rx) = oneshot::channel();
        let (events, events_rx) = driver_event_channel(1);
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        (
            DriverRoute {
                admission: Some(admission),
                events,
                _permit: WorkerPermit::untracked(permit),
                _lease: None,
                metrics: GenerationMetrics::start(),
            },
            admission_rx,
            events_rx,
        )
    }

    #[test]
    fn typed_context_refusals_are_client_errors_without_reclassifying_backend_or_memory() {
        for error in [
            onnx_genai_engine::ContextLimitError::ExceededPrompt {
                maximum: 16,
                prompt_tokens: 16,
            },
            onnx_genai_engine::ContextLimitError::UnsupportedPolicy {
                reason: "graph-owned loop".into(),
            },
            onnx_genai_engine::ContextLimitError::AmbiguousHistory { carried_tokens: 15 },
        ] {
            let wrapped =
                anyhow::Error::new(error).context("prepare actual interpreted generation");
            assert_eq!(
                DriverFailure::from_engine_error(&wrapped).kind,
                DriverFailureKind::InvalidRequest
            );
        }
        let backend = anyhow::anyhow!("Native Gather input index100 exceeds actual data extent1")
            .context("execute Native component");
        assert_eq!(
            DriverFailure::from_engine_error(&backend).kind,
            DriverFailureKind::Internal
        );
        let memory = anyhow::Error::new(onnx_runtime_memory_api::MemoryError::TierExhausted {
            tier: "host",
            requested: 4096,
            used: 8192,
            limit: 8192,
            available: 0,
            role: onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
        })
        .context("prepare context-capped Native workspace");
        assert_eq!(
            DriverFailure::from_engine_error(&memory).kind,
            DriverFailureKind::MemoryOverload
        );
    }

    #[test]
    fn malformed_image_is_client_error_but_backend_preprocessing_is_internal() {
        let processor =
            onnx_genai_preprocess::image::ImagePreprocessor::from_input(&[1, 3, 2, 2]).unwrap();
        let error = processor
            .preprocess_encoded([b"not an image".as_slice()])
            .unwrap_err();
        let grouped = anyhow::Error::new(
            onnx_genai_preprocess::batching::EncoderBatchingError::InvalidMedia { source: error },
        )
        .context("execute image adapter");
        assert_eq!(
            DriverFailure::from_engine_error(&grouped).kind,
            DriverFailureKind::InvalidRequest
        );
        let internal = anyhow::Error::new(
            onnx_genai_preprocess::batching::EncoderBatchingError::Preprocessing {
                detail: "backend output contract mismatch".into(),
            },
        );
        assert_eq!(
            DriverFailure::from_engine_error(&internal).kind,
            DriverFailureKind::Internal
        );
    }

    #[tokio::test]
    async fn continuous_admission_waits_for_row_assignment_not_queue_insertion() {
        let (route, mut admission_rx, mut events_rx) = pending_route();
        let mut routes = HashMap::from([(7, route)]);

        assert!(matches!(
            admission_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert!(events_rx.try_recv().is_err(), "no token is required");

        route_continuous_admissions(
            vec![ContinuousBatchAdmission::Assigned {
                handle: ContinuousBatchHandle { id: 7 },
            }],
            &mut routes,
        );

        assert!(admission_rx.await.unwrap().is_ok());
        assert!(events_rx.try_recv().is_err(), "headers precede first token");
    }

    #[tokio::test]
    async fn continuous_row_failure_rejects_before_headers_without_memory_misclassification() {
        let (route, admission_rx, mut events_rx) = pending_route();
        let mut routes = HashMap::from([(9, route)]);

        route_continuous_admissions(
            vec![ContinuousBatchAdmission::Rejected {
                handle: ContinuousBatchHandle { id: 9 },
                error: anyhow::anyhow!("row assignment failed"),
            }],
            &mut routes,
        );

        let failure = admission_rx.await.unwrap().unwrap_err();
        assert_eq!(failure.kind, DriverFailureKind::Internal);
        assert!(routes.is_empty());
        assert!(matches!(
            events_rx.recv().await,
            Some(DriverEvent::Error(DriverFailure {
                kind: DriverFailureKind::Internal,
                ..
            }))
        ));
    }

    #[test]
    fn governed_capacity_failures_are_memory_overload() {
        let memory_error: anyhow::Error = SchedulerAdmissionError::ByteBudget {
            request_id: 1,
            seq_id: 2,
            prompt_tokens: 10,
            max_tokens: 20,
            bytes_per_token: 1024,
            requested: 30_720,
            minimum_required: 11_264,
            used: 4096,
            limit: 8192,
            available: 4096,
            shortfall: 7168,
            running: 1,
            max_batch_size: 32,
        }
        .into();
        assert_eq!(
            DriverFailure::from_engine_error(&memory_error).kind,
            DriverFailureKind::MemoryOverload
        );
        let workspace_error: anyhow::Error = onnx_runtime_memory_api::MemoryError::TierExhausted {
            tier: "device",
            requested: 4096,
            used: 8192,
            limit: 8192,
            available: 0,
            role: onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
        }
        .into();
        assert_eq!(
            DriverFailure::from_engine_error(&workspace_error).kind,
            DriverFailureKind::MemoryOverload
        );
        let mapped_physical_error: anyhow::Error =
            onnx_runtime_memory_api::MemoryError::CapacityUnavailable {
                tier: "device",
                requested: 4096,
                available: 0,
                role: onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
                detail: "cuMemMap could not grow the physical handle pool".into(),
                // Shaped the way the allocator actually reports this: the
                // governor's refusal is carried whole, so classification must
                // not depend on the wording of `detail`.
                source: Some(Box::new(
                    onnx_runtime_memory_api::MemoryError::TierExhausted {
                        tier: "device",
                        requested: 4096,
                        used: 0,
                        limit: 0,
                        available: 0,
                        role: onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
                    },
                )),
            }
            .into();
        assert_eq!(
            DriverFailure::from_engine_error(&mapped_physical_error).kind,
            DriverFailureKind::MemoryOverload
        );
        let invalid_error: anyhow::Error = onnx_runtime_memory_api::MemoryError::InvalidRequest {
            tier: "device",
            requested: 1,
            reason: "invalid allocation range",
        }
        .into();
        assert_eq!(
            DriverFailure::from_engine_error(&invalid_error).kind,
            DriverFailureKind::Internal
        );

        let batch_error: anyhow::Error = SchedulerAdmissionError::BatchFull {
            running: 32,
            max_batch_size: 32,
        }
        .into();
        assert_eq!(
            DriverFailure::from_engine_error(&batch_error).kind,
            DriverFailureKind::Internal
        );
    }

    #[test]
    fn actual_process_capacity_refusal_preserves_typed_source_and_memory_overload()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryLimits, ProcessMemoryManager,
        };
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 0,
            ..ProcessMemoryLimits::UNLIMITED
        })?;
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64,
            0,
        )));
        let authority = manager.register_authority(
            DeviceKey::HOST,
            "HTTP process-capacity fixture",
            Arc::new(()),
            governor.clone(),
        )?;
        let holder = manager.register_holder(&authority, "response payload", None)?;
        let source = manager
            .reserve_external_capacity(&authority, &holder, Tier::Host, MemoryRole::KvCache, 4)
            .expect_err("zero process quota must refuse a real capacity transaction");
        let error =
            anyhow::Error::new(source).context("prepare response payload before publication");
        assert!(error.chain().any(|cause| cause.is::<MemoryError>()));
        let failure = DriverFailure::from_engine_error(&error);
        assert_eq!(failure.kind, DriverFailureKind::MemoryOverload);
        assert!(failure.message.contains("host"), "{}", failure.message);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(governor.used(Tier::Host), 0);
        assert!(manager.snapshot()?.external_capacities.is_empty());
        manager.set_process_limit(Tier::Host, 4)?;
        let retry = manager.reserve_external_capacity(
            &authority,
            &holder,
            Tier::Host,
            MemoryRole::KvCache,
            4,
        )?;
        assert_eq!(manager.process_used(Tier::Host), 4);
        drop(retry);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(governor.used(Tier::Host), 0);
        Ok(())
    }

    #[tokio::test]
    async fn resource_snapshot_uses_mirror_even_when_command_queue_is_full() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let engine = Engine::from_dir(&model_dir, onnx_genai_engine::EngineConfig::default())
            .expect("load tiny fixture");
        let snapshot = engine.resource_snapshot();
        let (commands, _rx) = mpsc::channel(1);
        let (reply, _reply_rx) = tokio::sync::oneshot::channel();
        commands
            .try_send(DriverCommand::ResourceSnapshot(reply))
            .expect("fill command queue");
        let driver = EngineDriver {
            adapters: None,
            native_slots: Arc::new(WorkerBacking::for_test(vec![])),
            parallel_policy: WorkerPolicyResolution::resolve(crate::ParallelWorkerCount::ONE, None)
                .unwrap(),
            reranking: None,
            decision: None,
            transcription: None,
            realtime: None,
            runtime_sampling: false,
            #[cfg(feature = "native-backend")]
            has_native_decode_session: false,
            speculation: crate::speculation::ResolvedSpeculation::None,
            workflow_facts: crate::driver::WorkflowFacts {
                components: 0,
                graph_components: 0,
                declares_generation_loop: false,
            },
            workers: WorkerPool::single(WorkerHandle::detached(WorkerId::PRIMARY, commands)),
            execution_metrics: Arc::new(Default::default()),
            model: ModelKey::new("stub"),
            stopping: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            generation_capacity: Arc::new(Semaphore::new(1)),
            generation_capacity_size: 1,
            kv_telemetry: Arc::new(KvTelemetry::default()),
            worker_kv_telemetry: Arc::new(WorkerBacking::for_test(vec![Arc::new(
                KvTelemetry::default(),
            )])),
            resource_snapshot: Arc::new(Mutex::new(Some(snapshot.clone()))),
            memory_strategy_plan: Arc::new(engine.memory_strategy_plan().clone()),
            memory_accounting: None,
            batching: Arc::new(BatchingReport::from_capability(
                &engine.batching_capability(),
                1,
            )),
        };

        assert_eq!(driver.resource_snapshot().await.unwrap(), snapshot);
    }

    /// A real declared audio tensor must reach the tensor-bound arm and resolve
    /// its admission sender with Ok before the server publishes headers. Passing
    /// None for that arm's callback leaves the sender to the failure/drop path;
    /// merely checking that the receiver resolves would miss the regression.
    #[tokio::test]
    async fn a_tensor_bound_request_is_told_it_was_admitted() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
        let mut engine = Engine::from_dir(
            &model_dir,
            onnx_genai_engine::EngineConfig {
                decode_backend: if cfg!(feature = "native-backend") {
                    onnx_genai_engine::EngineDecodeBackend::Native
                } else {
                    onnx_genai_engine::EngineDecodeBackend::Ort
                },
                #[cfg(feature = "native-backend")]
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
        .expect("load declared audio decoder fixture");
        let directory = onnx_genai_model_io::PipelineModelDirectory::load_if_declared(
            &model_dir,
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )
        .unwrap()
        .unwrap();
        let spec = onnx_genai_engine::multimodal::build(&directory)
            .unwrap()
            .audio
            .unwrap();
        let make_input = || {
            MultimodalInput::from_samples(
                &spec,
                &[0.0f32; 512],
                16_000,
                onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
            )
            .expect("preprocess the fixture's explicitly declared audio input")
        };
        let probe = make_input()
            .bind(PipelineGenerateRequest::new(GenerateRequest::new(
                onnx_genai_engine::GeneratePrompt::TokenIds(vec![1]),
            )))
            .unwrap();
        assert_eq!(probe.inputs.len(), 1);
        assert!(probe.inputs.contains_key("request.audio_features"));
        let input = make_input();

        let mut request =
            GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![1]));
        request.options.max_new_tokens = 1;
        request.options.stop_on_eos = false;

        let (admission, admission_rx) = oneshot::channel();
        let (events, mut events_rx) = driver_event_channel(64);
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();

        run_generation(
            &mut engine,
            &mut None,
            None,
            Some(input),
            PendingGeneration {
                delivery_mode: GenerationDelivery::Buffered,
                request,
                tool_call_policy: ToolCallPolicy::Disabled,
                lease: None,
                admission,
                events,
                permit: WorkerPermit::untracked(permit),
            },
        );

        let admitted = admission_rx
            .await
            .expect("the admission sender must be resolved, not dropped");
        if let Err(failure) = admitted {
            panic!(
                "a tensor-bound request that the scheduler admitted must be told so, \
                 got Err({failure:?}): this oneshot is what the server waits on before \
                 sending headers, and the bound arm's `Some(&mut admitted)` is its only \
                 resolver on success"
            );
        }
        let mut finished = 0;
        while let Some(event) = events_rx.recv().await {
            match event {
                DriverEvent::Finished(result) => {
                    assert_eq!(result.token_ids.len(), 1);
                    finished += 1;
                }
                DriverEvent::Error(failure) => {
                    panic!("declared audio generation failed: {failure:?}")
                }
                _ => {}
            }
        }
        assert_eq!(
            finished, 1,
            "admitted real audio generation must finish once"
        );
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_slot_state_and_capacity_are_committed_before_terminal_replies() {
        let model = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        let mut engine = Engine::from_dir(
            &model,
            onnx_genai_engine::EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
        .unwrap();
        let slot = crate::slots::NativeSlot::from_engine(&engine).unwrap();
        let capacity = Arc::new(Semaphore::new(1));
        let mut completion = Some(slot.begin());
        let (admission, _admission_rx) = oneshot::channel();
        let (events, mut receiver) = driver_event_channel(64);
        let mut request =
            GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![0]));
        request.options.max_new_tokens = 3;
        request.options.temperature = 0.0;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        run_generation(
            &mut engine,
            &mut completion,
            None,
            None,
            PendingGeneration {
                delivery_mode: GenerationDelivery::Buffered,
                request,
                tool_call_policy: ToolCallPolicy::Disabled,
                lease: None,
                admission,
                events,
                permit: WorkerPermit::untracked(Arc::clone(&capacity).try_acquire_owned().unwrap()),
            },
        );
        let mut finished = false;
        while let Ok(event) = receiver.try_recv() {
            match event {
                DriverEvent::Finished(_) => finished = true,
                DriverEvent::Error(error) => panic!("{}", error.message),
                _ => {}
            }
        }
        assert!(finished);
        // The guard remains alive and the fallback-loop epilogue has NOT run.
        let snapshot = slot.snapshot().unwrap();
        assert!(snapshot.n_past > 1);
        assert!(!snapshot.is_processing);
        assert_eq!(
            snapshot.n_past,
            engine.native_slot_state().unwrap().materialized_tokens
        );
        assert_eq!(capacity.available_permits(), 1);
        let before = snapshot.n_past;
        completion = Some(slot.begin());
        let (response, mut reply) = oneshot::channel();
        handle_driver_command(
            &mut engine,
            DriverCommand::Slot {
                operation: crate::slots::SlotOperation::Erase,
                response,
                _permit: Arc::clone(&capacity).try_acquire_owned().unwrap(),
            },
            &mut completion,
        );
        let result = reply.try_recv().unwrap().unwrap();
        assert_eq!(result["n_erased"], before);
        let snapshot = slot.snapshot().unwrap();
        assert_eq!(snapshot.n_past, 0);
        assert!(!snapshot.is_processing);
        assert_eq!(capacity.available_permits(), 1);
    }
    #[test]
    fn native_cold_and_prompt_lookup_abort_without_driver_token_or_finished_events() {
        fn pending(
            request: GenerateRequest,
        ) -> (
            PendingGeneration,
            oneshot::Receiver<Result<(), DriverFailure>>,
            DriverEventReceiver,
        ) {
            let (admission, admission_rx) = oneshot::channel();
            let (events, events_rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
            let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
            (
                PendingGeneration {
                    delivery_mode: GenerationDelivery::Buffered,
                    request,
                    tool_call_policy: ToolCallPolicy::Disabled,
                    lease: None,
                    admission,
                    events,
                    permit: WorkerPermit::untracked(permit),
                },
                admission_rx,
                events_rx,
            )
        }

        for (route, speculative) in [("cold native", false), ("native prompt lookup", true)] {
            let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-native-engine");
            let mut engine = Engine::from_dir(
                &model_dir,
                onnx_genai_engine::EngineConfig {
                    decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..onnx_genai_engine::EngineConfig::default()
                },
            )
            .expect("load native test fixture");
            let mut request =
                GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![0]));
            request.options.max_new_tokens = 3;
            request.options.temperature = 0.0;
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            if speculative {
                request.options.speculative_mode =
                    Some(onnx_genai_engine::SpeculativeMode::PromptLookup {
                        ngram: 1,
                        max_tokens: 2,
                    });
            }

            // The test hook fails only when the second selected token attempts
            // to enter the commit-only journal, so token one was already staged.
            engine.set_native_output_staging_limit_for_test(Some(1));
            let (pending_generation, mut admission_rx, mut events_rx) = pending(request.clone());
            run_generation(&mut engine, &mut None, None, None, pending_generation);
            assert!(
                admission_rx
                    .try_recv()
                    .expect("admitted native generation must resolve admission")
                    .is_ok(),
                "{route} must report scheduler admission before executing"
            );
            let mut saw_error = false;
            while let Ok(event) = events_rx.try_recv() {
                match event {
                    DriverEvent::Error(failure) => {
                        assert!(!saw_error, "{route} duplicated its terminal error");
                        saw_error = true;
                        assert!(
                            failure.message.contains(
                                "output staging exhausted its 1-token admission after buffering 1"
                            ),
                            "{route} must fail after staging token one: {}",
                            failure.message
                        );
                    }
                    DriverEvent::PromptProgress(_) => assert!(
                        !saw_error,
                        "{route} emitted progress after its terminal error"
                    ),
                    DriverEvent::Token(token) => panic!(
                        "{route} leaked DriverEvent::Token({}) from an aborted turn",
                        token.token_id
                    ),
                    DriverEvent::WorkflowPublications(_) => {
                        panic!("{route} leaked workflow publications from an aborted turn")
                    }
                    DriverEvent::Finished(_) => {
                        panic!("{route} leaked a success completion from an aborted turn")
                    }
                }
            }
            assert!(
                saw_error,
                "aborted generation must report its terminal error"
            );

            engine.set_native_output_staging_limit_for_test(None);
            let (pending_generation, mut admission_rx, mut events_rx) = pending(request);
            run_generation(&mut engine, &mut None, None, None, pending_generation);
            assert!(
                admission_rx
                    .try_recv()
                    .expect("retry admission must resolve")
                    .is_ok(),
                "{route} retry must be admitted"
            );
            let mut tokens = Vec::new();
            let mut finished = None;
            let mut progress = Vec::new();
            let mut samples = Vec::new();
            while let Ok(event) = events_rx.try_recv() {
                match event {
                    DriverEvent::Token(token) => {
                        assert_eq!(
                            progress.len(),
                            2,
                            "{route} must report prompt before committed tokens"
                        );
                        samples.push(token.timings.expect("committed token timing"));
                        tokens.push(token.token_id);
                    }
                    DriverEvent::PromptProgress(update) => {
                        assert!(tokens.is_empty());
                        progress.push(update);
                    }
                    DriverEvent::WorkflowPublications(_) => {}
                    DriverEvent::Finished(result) => finished = Some(result),
                    DriverEvent::Error(failure) => {
                        panic!("{route} deterministic retry failed: {}", failure.message)
                    }
                }
            }
            let finished = finished.expect("{route} retry must publish success completion");
            assert_eq!(
                tokens, finished.token_ids,
                "{route} retry token event order"
            );
            assert_eq!(tokens, vec![1, 1, 1], "{route} retry must be deterministic");
            assert_eq!(progress[0].processed, 0);
            assert_eq!(progress[1].processed, 1);
            assert_eq!(
                samples
                    .iter()
                    .map(|sample| sample.generated_tokens)
                    .collect::<Vec<_>>(),
                vec![1, 2, 3]
            );
            assert_eq!(finished.timings, samples.last().copied());
            let timing = finished.timings.unwrap();
            let wire = crate::timings::render(timing);
            if speculative {
                let stats = timing.speculative.expect("verified prompt-lookup counters");
                assert_eq!(stats, engine.last_speculative_stats());
                assert!(stats.proposed_tokens > 0);
                assert_eq!(wire["draft_n"], stats.proposed_tokens);
                assert_eq!(wire["draft_n_accepted"], stats.accepted_tokens);
                assert!(
                    samples
                        .iter()
                        .filter_map(|sample| sample.speculative)
                        .all(|sample| sample.proposed_tokens <= stats.proposed_tokens)
                );
            } else {
                assert!(timing.speculative.is_none());
                assert!(wire.get("draft_n").is_none());
                assert!(wire.get("draft_n_accepted").is_none());
            }
            assert_eq!(
                finished.timings.unwrap().prompt_elapsed,
                progress[1].elapsed
            );
        }
    }

    /// Shutting a driver down destroys the engine on the thread that owns it,
    /// before the call returns — and says so the same way twice.
    #[tokio::test]
    async fn shutdown_joins_the_engine_worker_and_is_idempotent() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let caller_thread = thread::current().id();
        let (constructed_tx, constructed_rx) = std::sync::mpsc::sync_channel(1);
        let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);
        let (driver, ()) = EngineDriver::start_with_drop_probe(
            move || {
                constructed_tx
                    .send(thread::current().id())
                    .expect("record construction thread");
                Ok((
                    Engine::from_dir(&model_dir, onnx_genai_engine::EngineConfig::default())?,
                    (),
                ))
            },
            1,
            2,
            EngineDropThread(dropped_tx),
            Arc::new(Default::default()),
        )
        .expect("load tiny fixture on worker");
        let construction_thread = constructed_rx
            .recv()
            .expect("worker reports construction thread");
        assert_ne!(
            construction_thread, caller_thread,
            "the engine must be constructed on the worker, not the caller"
        );
        assert_eq!(driver.workers.len(), 1, "phase one runs a pool of one");
        let worker = Arc::clone(driver.workers.primary());
        assert!(worker.is_running());

        // A session is opened on, and named by, the pool's only worker.
        let session = driver.create_session().await.expect("open session");
        assert_eq!(session.worker, WorkerId::PRIMARY);
        let leases = crate::lease::SessionLeases::with_shards(1);
        let lease = leases
            .acquire(driver.binding(session), "sess-shutdown")
            .expect("an idle session is leasable");
        driver.close_session(lease).await.expect("close session");

        driver.shutdown();
        assert!(worker.is_joined(), "shutdown must join the worker thread");
        assert!(!worker.is_running());
        assert_eq!(
            dropped_rx.recv().expect("record engine teardown thread"),
            construction_thread,
            "the engine must be destroyed on the thread that constructed it",
        );

        // Idempotent: a second shutdown neither panics nor waits on anything.
        driver.shutdown();
        assert!(worker.is_joined());

        // And every command now fails the way a stopped driver always has.
        let error = driver
            .create_session()
            .await
            .expect_err("a stopped driver opens no sessions");
        assert_eq!(
            error.to_string(),
            "engine driver stopped for worker 0; reload the model before submitting another request"
        );
        assert!(matches!(
            driver
                .generate_on(
                    None,
                    warmup_request(),
                    ToolCallPolicy::Disabled,
                    None,
                    GenerationDelivery::Buffered,
                    None,
                )
                .await,
            Err(GenerateSubmitError::DriverStopped)
        ));
        assert!(matches!(
            driver.session_token_count(session).await,
            Err(error) if matches!(error.downcast_ref::<WorkerUnavailable>(), Some(WorkerUnavailable::Stopped(worker)) if *worker == WorkerId::PRIMARY)
                && error.to_string() == "engine driver stopped for worker 0; reload the model before submitting another request"
        ));
    }

    #[test]
    fn initialization_panic_is_returned_as_a_driver_start_error() {
        let error = match EngineDriver::start(
            || -> anyhow::Result<(Engine, ())> {
                panic!("fixture engine initializer panicked");
            },
            1,
            1,
            Arc::new(Default::default()),
        ) {
            Ok(_) => panic!("a panicked initializer must not produce a driver"),
            Err(error) => format!("{error:#}"),
        };

        assert!(
            error.contains("failed to start engine worker 0")
                && error.contains("engine worker initialization panicked")
                && error.contains("fixture engine initializer panicked"),
            "panic must retain worker and initialization context: {error}",
        );
    }

    /// A session-bound command addressed to a worker the pool does not have is
    /// refused by name, not routed to whichever worker happens to exist.
    #[tokio::test]
    async fn a_session_on_an_unknown_worker_is_refused() {
        let (commands, _rx) = mpsc::channel(1);
        let driver = EngineDriver {
            adapters: None,
            native_slots: Arc::new(WorkerBacking::for_test(vec![])),
            parallel_policy: WorkerPolicyResolution::resolve(crate::ParallelWorkerCount::ONE, None)
                .unwrap(),
            reranking: None,
            decision: None,
            transcription: None,
            realtime: None,
            runtime_sampling: false,
            #[cfg(feature = "native-backend")]
            has_native_decode_session: false,
            speculation: crate::speculation::ResolvedSpeculation::None,
            workflow_facts: WorkflowFacts {
                components: 0,
                graph_components: 0,
                declares_generation_loop: false,
            },
            workers: WorkerPool::single(WorkerHandle::detached(WorkerId::PRIMARY, commands)),
            execution_metrics: Arc::new(Default::default()),
            model: ModelKey::new("stub"),
            stopping: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            generation_capacity: Arc::new(Semaphore::new(1)),
            generation_capacity_size: 1,
            kv_telemetry: Arc::new(KvTelemetry::default()),
            worker_kv_telemetry: Arc::new(WorkerBacking::for_test(vec![Arc::new(
                KvTelemetry::default(),
            )])),
            resource_snapshot: Arc::new(Mutex::new(None)),
            memory_strategy_plan: Arc::new(onnx_genai_engine::MemoryStrategyPlan::unknown(
                0,
                None,
                "driver test stub",
            )),
            memory_accounting: None,
            batching: Arc::new(BatchingReport::single_sequence_stub()),
        };
        let elsewhere = SessionPlacement::new(WorkerId::new(4), 1, driver.workers.model_instance());

        let leases = crate::lease::SessionLeases::with_shards(1);
        let lease = leases
            .acquire(driver.binding(elsewhere), "sess-elsewhere")
            .expect("a lease is taken before the worker is even consulted");
        let error = driver
            .close_session(lease)
            .await
            .expect_err("worker 4 is not in a pool of one");
        assert_eq!(
            error.to_string(),
            "engine worker 4 is not in this pool (1 worker(s) loaded)"
        );
        assert!(
            !leases.is_held(&driver.binding(elsewhere)),
            "a close that failed still gave the lease back"
        );
    }

    /// A turn that never reaches a worker leaves nothing leased.
    ///
    /// The guard travels *inside* the command, which is what makes every
    /// terminal path release it without a release call to remember. This pins
    /// the two exits that never reach the engine at all: a full admission
    /// gate, and a send onto a channel whose worker is gone. Leaking either
    /// would make the session permanently unusable — every later turn on it
    /// would be refused 409 forever, with no turn in flight to justify it.
    #[tokio::test]
    async fn a_turn_that_never_reaches_a_worker_releases_its_lease() {
        let (commands, rx) = mpsc::channel(1);
        let driver = EngineDriver {
            adapters: None,
            native_slots: Arc::new(WorkerBacking::for_test(vec![])),
            parallel_policy: WorkerPolicyResolution::resolve(crate::ParallelWorkerCount::ONE, None)
                .unwrap(),
            reranking: None,
            decision: None,
            transcription: None,
            realtime: None,
            runtime_sampling: false,
            #[cfg(feature = "native-backend")]
            has_native_decode_session: false,
            speculation: crate::speculation::ResolvedSpeculation::None,
            workflow_facts: WorkflowFacts {
                components: 0,
                graph_components: 0,
                declares_generation_loop: false,
            },
            workers: WorkerPool::single(WorkerHandle::detached(WorkerId::PRIMARY, commands)),
            execution_metrics: Arc::new(Default::default()),
            model: ModelKey::new("stub"),
            stopping: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            // One permit, so the second acquisition below finds the gate shut.
            generation_capacity: Arc::new(Semaphore::new(1)),
            generation_capacity_size: 1,
            kv_telemetry: Arc::new(KvTelemetry::default()),
            worker_kv_telemetry: Arc::new(WorkerBacking::for_test(vec![Arc::new(
                KvTelemetry::default(),
            )])),
            resource_snapshot: Arc::new(Mutex::new(None)),
            memory_strategy_plan: Arc::new(onnx_genai_engine::MemoryStrategyPlan::unknown(
                0,
                None,
                "driver test stub",
            )),
            memory_accounting: None,
            batching: Arc::new(BatchingReport::single_sequence_stub()),
        };
        let session = SessionPlacement::new(WorkerId::PRIMARY, 7, driver.workers.model_instance());
        let leases = crate::lease::SessionLeases::with_shards(1);

        // 1. Refused by the admission gate, before a command is ever built.
        let hog = Arc::clone(&driver.generation_capacity)
            .try_acquire_owned()
            .expect("the only permit");
        let lease = leases
            .acquire(driver.binding(session), "sess-overloaded")
            .expect("an idle session is leasable");
        assert!(leases.is_held(&driver.binding(session)));
        assert!(matches!(
            driver
                .generate_on(
                    Some(lease),
                    warmup_request(),
                    ToolCallPolicy::Disabled,
                    None,
                    GenerationDelivery::Buffered,
                    None,
                )
                .await,
            Err(GenerateSubmitError::Overloaded)
        ));
        assert!(
            !leases.is_held(&driver.binding(session)),
            "a turn refused admission is not a turn in flight"
        );
        drop(hog);

        // 2. Accepted by the gate, then handed to a worker that is gone.
        drop(rx);
        let lease = leases
            .acquire(driver.binding(session), "sess-stopped")
            .expect("still leasable");
        assert!(matches!(
            driver
                .generate_on(
                    Some(lease),
                    warmup_request(),
                    ToolCallPolicy::Disabled,
                    None,
                    GenerationDelivery::Buffered,
                    None,
                )
                .await,
            Err(GenerateSubmitError::DriverStopped)
        ));
        assert_eq!(
            leases.held(),
            0,
            "a stopped driver leaves no session leased forever"
        );

        // And the session is ordinary again: the refusals cost it nothing.
        drop(
            leases
                .acquire(driver.binding(session), "sess-after")
                .expect("leasable after both refusals"),
        );
    }

    fn warmup_request() -> GenerateRequest {
        GenerateRequest {
            prompt: onnx_genai_engine::GeneratePrompt::TokenIds(vec![0]),
            options: GenerateOptions {
                max_new_tokens: 1,
                ..GenerateOptions::default()
            },
        }
    }

    /// A lone request with nothing else outstanding must be admitted at once.
    ///
    /// This is the regression that made the "solo fast path" not fast: the loop
    /// had no exit for this case except the settle deadline, so every solo
    /// generation on a batching-capable engine paid MICROBATCH_MIN_WAIT of
    /// first-token latency before taking a path that was supposed to skip the
    /// batching machinery entirely.
    #[test]
    fn a_solo_request_is_admitted_without_waiting_to_settle() {
        assert_eq!(
            admission_step(1, 1, 0, true, false),
            AdmissionStep::Admit,
            "a solo request must not wait out the settle window"
        );
    }

    /// The same request must still be admitted once the window has closed.
    #[test]
    fn a_solo_request_is_admitted_after_the_settle_window_too() {
        assert_eq!(admission_step(1, 1, 0, true, true), AdmissionStep::Admit);
    }

    /// An outstanding sibling holds the batch open to the hard deadline.
    #[test]
    fn an_outstanding_sibling_holds_the_batch_open() {
        assert_eq!(
            admission_step(1, 2, 0, true, false),
            AdmissionStep::WaitForSibling
        );
        assert_eq!(
            admission_step(1, 2, 0, true, true),
            AdmissionStep::WaitForSibling,
            "a sibling outranks the settle deadline"
        );
    }

    /// A sibling that stops being outstanding must release the request.
    ///
    /// `saw_pending_sibling` used to latch, so a single transient over-count
    /// pinned a lone request to the slow continuous-batch path for the rest of
    /// the admission window even after the supposed sibling had drained.
    #[test]
    fn a_sibling_that_drains_stops_holding_the_batch() {
        assert_eq!(
            admission_step(1, 2, 0, true, false),
            AdmissionStep::WaitForSibling
        );
        // Next iteration: the sibling is gone.
        assert_eq!(
            admission_step(1, 1, 0, true, false),
            AdmissionStep::Admit,
            "the decision must be re-derived, not latched"
        );
    }

    /// Having just accepted an arrival, wait briefly for its neighbours.
    #[test]
    fn a_fresh_arrival_waits_out_the_settle_window() {
        assert_eq!(
            admission_step(2, 2, 1, true, false),
            AdmissionStep::WaitToSettle,
            "an arrival suggests more may be in flight"
        );
        assert_eq!(
            admission_step(2, 2, 1, true, true),
            AdmissionStep::Admit,
            "but only until the window closes"
        );
    }

    /// Queued commands mean more work is available, so do not admit early.
    #[test]
    fn queued_commands_prevent_the_early_solo_exit() {
        assert_eq!(
            admission_step(1, 1, 0, false, false),
            AdmissionStep::WaitToSettle,
            "a non-empty deferred queue is not a solo request"
        );
    }
}

#[cfg(test)]
mod driver_delivery_tests {
    fn fixture_text(text: &str) -> onnx_genai_engine::Utf8Text {
        onnx_genai_engine::Utf8Text::copy_from(
            onnx_genai_engine::ProcessorAllocationScope::standalone(text.len() as u64),
            text,
            onnx_genai_engine::ProcessorAllocationRole::Output,
        )
        .unwrap()
    }

    use super::*;
    use onnx_genai_engine::FinishReason;

    fn token(id: u32) -> GenerateToken {
        GenerateToken {
            channels: None,
            timings: None,
            logprob: None,
            token_id: id,
            text: fixture_text(&format!("t{id}")),
            finish_reason: None,
        }
    }

    fn result(tokens: usize) -> GenerateResult {
        GenerateResult {
            channels: None,
            channel_fragments: Default::default(),
            timings: None,
            retained_cache_tokens: 0,
            text_fragments: onnx_genai_engine::TokenTextFragments::empty(),
            preserved_tokens: Default::default(),
            text: fixture_text("done"),
            token_ids: onnx_genai_engine::TokenIds::copy_from(
                onnx_genai_engine::ProcessorAllocationScope::standalone(
                    u64::try_from(tokens.checked_mul(4).unwrap()).unwrap(),
                ),
                &(0..tokens as u32).collect::<Vec<_>>(),
                onnx_genai_engine::ProcessorAllocationRole::Output,
            )
            .unwrap(),
            finish_reason: FinishReason::EosToken,
            tool_calls: Vec::new(),
            prefix_cache_hit_len: 0,
            logprobs: None,
            budget_cap: None,
        }
    }

    /// The defect: a generation longer than the output buffer aborted, and the
    /// terminal event was then dropped into the same full buffer, so the client
    /// was told the stream ended rather than what happened. A single request
    /// owns its channel, so the driver must wait for capacity instead.
    #[test]
    fn a_generation_longer_than_the_output_buffer_still_delivers_every_event() {
        let (events, mut rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        let produced = DRIVER_OUTPUT_BUFFER * 3;
        let sender = thread::spawn(move || {
            for _ in 0..produced {
                deliver_event(&events, DriverEvent::Token(token(0)))
                    .expect("a live receiver must accept every token");
            }
            deliver_event(&events, DriverEvent::Finished(result(0)))
                .expect("the terminal event must not be dropped for a full buffer");
        });

        let mut tokens = 0;
        let mut finished = false;
        while let Some(event) = rx.blocking_recv() {
            match event {
                DriverEvent::Token(_) => tokens += 1,
                DriverEvent::PromptProgress(_) => {}
                DriverEvent::WorkflowPublications(_) => {}
                DriverEvent::Finished(_) => {
                    finished = true;
                    break;
                }
                DriverEvent::Error(error) => panic!("unexpected failure: {}", error.message),
            }
        }
        sender.join().expect("sender thread panicked");
        assert_eq!(tokens, produced);
        assert!(finished, "the result must reach the caller");
    }

    /// A receiver that is genuinely gone must still be reported, so a
    /// disconnected client stops the generation instead of blocking it forever.
    #[test]
    fn a_dropped_receiver_is_reported_as_a_closed_stream() {
        let (events, rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        drop(rx);
        let error = deliver_event(&events, DriverEvent::Token(token(0)))
            .expect_err("a dropped receiver cannot accept events");
        assert!(error.to_string().contains("stream receiver closed"));
    }

    /// Waiting for capacity must stay bounded. These paths run on the driver's
    /// one dedicated thread, so a consumer that holds its receiver but never
    /// reads it has to be abandoned, or every later request waits behind it.
    /// It is reported as stalled, not as closed, because those differ.
    #[test]
    fn a_receiver_that_never_reads_is_abandoned_within_the_budget() {
        let (events, _held) = driver_event_channel(1);
        deliver_event(&events, DriverEvent::Token(token(0))).expect("the first event fits");

        let started = Instant::now();
        let error = deliver_event(&events, DriverEvent::Token(token(0)))
            .expect_err("a receiver that never reads cannot be waited on forever");
        let waited = started.elapsed();

        assert!(error.to_string().contains("stream consumer stalled"));
        assert!(waited >= DELIVERY_GRACE, "gave up too early: {waited:?}");
        assert!(
            waited < DELIVERY_GRACE * 3,
            "held the driver far past the budget: {waited:?}"
        );
    }

    fn route(capacity: usize) -> (DriverRoute, DriverEventReceiver) {
        let (events, events_rx) = driver_event_channel(capacity);
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        (
            DriverRoute {
                admission: None,
                events,
                _permit: WorkerPermit::untracked(permit),
                _lease: None,
                metrics: GenerationMetrics::start(),
            },
            events_rx,
        )
    }

    #[tokio::test]
    async fn full_channel_applies_backpressure_instead_of_failing() {
        // Regression: a generation longer than the bounded channel used to abort
        // with "stream receiver closed: no available capacity" even though the
        // consumer was alive and reading.
        let (events, mut events_rx) = driver_event_channel(2);
        let producer = tokio::task::spawn_blocking(move || {
            for id in 0..8 {
                deliver_driver_event(&events, DriverEvent::Token(token(id)), DELIVERY_GRACE)
                    .expect("live consumer must not be treated as disconnected");
            }
        });

        let mut seen = Vec::new();
        while let Some(DriverEvent::Token(token)) = events_rx.recv().await {
            seen.push(token.token_id);
        }
        producer.await.unwrap();
        assert_eq!(seen, (0..8).collect::<Vec<_>>(), "no token may be dropped");
    }

    #[tokio::test]
    async fn dropped_consumer_reports_disconnect() {
        let (events, events_rx) = driver_event_channel(1);
        drop(events_rx);
        let failed = tokio::task::spawn_blocking(move || {
            deliver_driver_event(&events, DriverEvent::Token(token(0)), DELIVERY_GRACE).is_err()
        })
        .await
        .unwrap();
        assert!(
            failed,
            "a closed channel must surface as a delivery failure"
        );
    }

    #[tokio::test]
    async fn slow_batch_consumer_keeps_route_and_receives_terminal_event() {
        let handle = ContinuousBatchHandle { id: 7 };
        let (driver_route, mut events_rx) = route(2);
        let mut routes = HashMap::from([(handle.id, driver_route)]);
        let mut abandoned = HashMap::new();

        let mut events: Vec<_> = (0..6)
            .map(|id| ContinuousBatchEvent::Token {
                handle,
                token: token(id),
            })
            .collect();
        events.push(ContinuousBatchEvent::Finished {
            handle,
            result: result(6),
        });

        let routing = tokio::task::spawn_blocking(move || {
            route_continuous_events(events, &mut routes, &mut abandoned);
            (routes.len(), abandoned.len())
        });

        let mut tokens = Vec::new();
        let mut finished = false;
        while let Some(event) = events_rx.recv().await {
            match event {
                DriverEvent::Token(token) => tokens.push(token.token_id),
                DriverEvent::PromptProgress(_) => {}
                DriverEvent::WorkflowPublications(_) => {}
                DriverEvent::Finished(_) => finished = true,
                DriverEvent::Error(error) => panic!("unexpected failure: {error:?}"),
            }
        }

        let (live, abandoned) = routing.await.unwrap();
        assert_eq!(tokens, (0..6).collect::<Vec<_>>());
        assert!(finished, "the terminal event must survive a full channel");
        assert_eq!(abandoned, 0, "a reading consumer must not be abandoned");
        assert_eq!(live, 0, "the finished route is retired, not abandoned");
    }

    #[tokio::test]
    async fn aborted_continuous_turn_publishes_only_an_error() {
        let handle = ContinuousBatchHandle { id: 13 };
        let (driver_route, mut events_rx) = route(2);
        let mut routes = HashMap::from([(handle.id, driver_route)]);
        let mut abandoned = HashMap::new();

        route_continuous_events(
            vec![ContinuousBatchEvent::Aborted {
                handle,
                outcome: onnx_genai_engine::pipeline::TurnTransactionOutcome::AbortToBaseline {
                    transaction: onnx_genai_engine::pipeline::TurnTransactionId(3),
                    baseline: onnx_genai_engine::pipeline::TurnBaselineId(3),
                    reason: onnx_genai_engine::pipeline::TurnAbortReason::ExecutionFailure,
                    streams: Vec::new(),
                },
                error: "injected later execution failure".to_string(),
            }],
            &mut routes,
            &mut abandoned,
        );

        match events_rx.recv().await {
            Some(DriverEvent::Error(failure)) => assert!(
                failure
                    .message
                    .contains("aborted to its committed baseline")
                    && failure.message.contains("injected later execution failure"),
                "abort error must preserve actionable turn context: {}",
                failure.message
            ),
            Some(DriverEvent::Token(token)) => {
                panic!("aborted turn leaked DriverEvent::Token({})", token.token_id)
            }
            Some(DriverEvent::PromptProgress(_)) => {}
            Some(DriverEvent::WorkflowPublications(_)) => {
                panic!("aborted turn leaked committed workflow publications")
            }
            Some(DriverEvent::Finished(_)) => {
                panic!("aborted turn leaked a success completion")
            }
            None => panic!("aborted turn must publish an error"),
        }
        assert!(
            events_rx.recv().await.is_none(),
            "aborted turn must not publish token or success completion after its error"
        );
        assert!(routes.is_empty(), "aborted route must be retired");
        assert!(
            abandoned.is_empty(),
            "aborted route must not remain retained"
        );
    }

    #[tokio::test]
    async fn stalled_consumer_is_abandoned_after_the_grace_period() {
        // A consumer that stops draining entirely must lose its route so it
        // cannot hold up the rows batched alongside it.
        let handle = ContinuousBatchHandle { id: 11 };
        let (driver_route, _held_rx) = route(1);
        let mut routes = HashMap::from([(handle.id, driver_route)]);
        let mut abandoned = HashMap::new();

        let elapsed = tokio::task::spawn_blocking(move || {
            let started = Instant::now();
            route_continuous_events(
                (0..4)
                    .map(|id| ContinuousBatchEvent::Token {
                        handle,
                        token: token(id),
                    })
                    .collect(),
                &mut routes,
                &mut abandoned,
            );
            (started.elapsed(), routes.len(), abandoned.len())
        })
        .await
        .unwrap();

        let (duration, live, abandoned) = elapsed;
        assert_eq!(live, 0, "a stalled route is dropped");
        assert_eq!(abandoned, 1);
        assert!(
            duration < DELIVERY_GRACE * 3,
            "the driver must not wait out the grace period once per token, took {duration:?}"
        );
    }

    #[tokio::test]
    async fn disconnected_batch_consumer_is_abandoned() {
        let handle = ContinuousBatchHandle { id: 3 };
        let (driver_route, events_rx) = route(4);
        drop(events_rx);
        let mut routes = HashMap::from([(handle.id, driver_route)]);
        let mut abandoned = HashMap::new();

        route_continuous_events(
            vec![ContinuousBatchEvent::Token {
                handle,
                token: token(0),
            }],
            &mut routes,
            &mut abandoned,
        );

        assert!(routes.is_empty(), "a dead consumer loses its route");
        assert_eq!(abandoned.len(), 1);
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod native_batch_queue_tests {
    use super::*;
    use onnx_genai_engine::TokenBatchSink;
    #[test]
    fn native_batch_queue_reservation_refuses_full_and_closed_receivers_before_commit() {
        let (events, receiver) = driver_event_channel(1);
        events
            .try_send(DriverEvent::Error(DriverFailure::internal(
                "held queue fixture",
            )))
            .unwrap();
        crate::metrics::generation_queued();
        let metrics = std::sync::Arc::new(std::sync::Mutex::new(GenerationMetrics::start()));
        let mut sink = NativeBatchSink {
            events: events.clone(),
            metrics: metrics.clone(),
        };
        let before = Instant::now();
        let error = sink
            .reserve()
            .err()
            .expect("a full bounded queue cannot provide a commit permit");
        assert!(
            error.downcast_ref::<DriverDeliveryError>().is_some(),
            "{error:#}"
        );
        assert!(
            error.to_string().contains("stream consumer stalled"),
            "{error:#}"
        );
        assert!(before.elapsed() >= DELIVERY_GRACE);
        drop(receiver);
        let before = Instant::now();
        let error = sink
            .reserve()
            .err()
            .expect("a closed receiver cannot reserve a batch slot");
        assert!(
            error.to_string().contains("stream receiver closed"),
            "{error:#}"
        );
        assert!(before.elapsed() < DELIVERY_GRACE);
    }
    mod fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_ngram_decoder.rs"
        ));
    }
    fn actual_ngram_engine(root: &std::path::Path) -> anyhow::Result<Engine> {
        Engine::from_dir(
            root,
            onnx_genai_engine::EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                speculative_mode: onnx_genai_engine::SpeculativeMode::NgramSimple(
                    onnx_genai_engine::NgramSimpleConfig::new(1, 3, 1)?,
                ),
                limits: onnx_genai_engine::ResourceLimits {
                    host_ram_limit: onnx_genai_engine::ResourceLimit::Bytes(32 * 1024 * 1024),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
    }
    struct CaptureSink {
        batches: Arc<Mutex<Vec<onnx_genai_engine::CommittedTokenBatch>>>,
        control: onnx_genai_engine::pipeline::StreamingGenerationControl,
    }
    struct CapturePermit {
        batches: Arc<Mutex<Vec<onnx_genai_engine::CommittedTokenBatch>>>,
        control: onnx_genai_engine::pipeline::StreamingGenerationControl,
    }
    impl onnx_genai_engine::TokenBatchPermit for CapturePermit {
        fn publish(self: Box<Self>, batch: onnx_genai_engine::CommittedTokenBatch) {
            let mut batches = self.batches.lock().unwrap();
            assert!(
                batches.is_empty() && batches.capacity() >= 1,
                "test sink must reserve its whole owner slot before commit"
            );
            batches.push(batch);
            drop(batches);
            self.control.cancel();
        }
    }
    impl TokenBatchSink for CaptureSink {
        fn reserve(&mut self) -> anyhow::Result<Box<dyn onnx_genai_engine::TokenBatchPermit>> {
            Ok(Box::new(CapturePermit {
                batches: self.batches.clone(),
                control: self.control.clone(),
            }))
        }
    }
    fn actual_committed_batch() -> anyhow::Result<(
        onnx_genai_engine::CommittedTokenBatch,
        onnx_genai_engine::EngineMemoryAccounting,
    )> {
        let root = tempfile::tempdir()?;
        let cycle = fixture::build_cycle(
            root.path(),
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            ["tok22", "tok23", "tok24", "tok25"],
        )?;
        let mut engine = actual_ngram_engine(root.path())?;
        let accounting = engine.governor().memory_accounting();
        let control = onnx_genai_engine::pipeline::StreamingGenerationControl::new();
        let batches = Arc::new(Mutex::new(Vec::with_capacity(1)));
        let mut sink = CaptureSink {
            batches: batches.clone(),
            control: control.clone(),
        };
        let mut request = GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(
            cycle
                .iter()
                .copied()
                .cycle()
                .take(2 * cycle.len())
                .collect(),
        ));
        request.options.max_new_tokens = 6;
        request.options.greedy = true;
        request.options.temperature = 0.;
        request.options.stop_on_eos = false;
        let error = engine
            .generate_committed_batches_with_tool_policy_sink(
                None,
                request,
                ToolCallPolicy::Disabled,
                control,
                None,
                &mut sink,
            )
            .expect_err("cancel only after the actual first multi-token physical commit");
        assert!(
            error
                .downcast_ref::<onnx_genai_engine::pipeline::GenerationCancelled>()
                .is_some(),
            "{error:#}"
        );
        assert!(engine.last_speculative_stats().verification_steps > 0);
        let batch = batches.lock().unwrap().remove(0);
        assert_eq!(batch.len(), 4);
        assert_eq!(
            batch
                .events()
                .iter()
                .map(|event| event.token_id)
                .collect::<Vec<_>>(),
            vec![cycle[0], cycle[1], cycle[2], cycle[3]]
        );
        drop(engine);
        assert!(
            accounting.host_snapshot().used > 0,
            "the real output owner must outlive its engine"
        );
        Ok((batch, accounting))
    }
    fn native_sink(events: DriverEventSender) -> NativeBatchSink {
        crate::metrics::generation_queued();
        NativeBatchSink {
            events,
            metrics: Arc::new(Mutex::new(GenerationMetrics::start())),
        }
    }
    #[test]
    fn native_batch_queue_first_token_drop_releases_actual_unread_owner_and_capacity()
    -> anyhow::Result<()> {
        let (batch, accounting) = actual_committed_batch()?;
        let before = accounting.host_snapshot().used;
        let (events, mut receiver) = driver_event_channel(1);
        let mut sink = native_sink(events.clone());
        let permit = sink.reserve()?;
        assert_eq!(
            events.0.capacity(),
            0,
            "the actual queue position must be reserved before physical publication"
        );
        permit.publish(batch);
        let token = match receiver.try_recv()? {
            DriverEvent::Token(token) => token,
            other => anyhow::bail!("batch receiver exposed an unexpected frame: {other:?}"),
        };
        assert!(!token.text.is_empty());
        drop(token);
        let retained = accounting.host_snapshot().used;
        assert!(
            retained > 0 && retained < before,
            "unread records and actual vector backing stay funded after the first record is released"
        );
        assert_eq!(
            events.0.capacity(),
            1,
            "one queue slot represents a whole accepted owner, not four fake callbacks"
        );
        drop(receiver);
        assert_eq!(
            accounting.host_snapshot().used,
            0,
            "dropping a partial SSE consumer must release every unread output/backing grant"
        );
        Ok(())
    }
    #[test]
    fn native_batch_queue_reserved_publish_survives_close_and_refunds_after_receiver_drop()
    -> anyhow::Result<()> {
        for dropped in [false, true] {
            let (batch, accounting) = actual_committed_batch()?;
            let (events, mut receiver) = driver_event_channel(1);
            let mut sink = native_sink(events.clone());
            let permit = sink.reserve()?;
            if dropped {
                drop(receiver);
                permit.publish(batch);
                drop(sink);
                drop(events);
            } else {
                receiver.receiver.close();
                assert!(sink.reserve().is_err(), "closing rejects new reservations");
                permit.publish(batch);
                assert!(
                    matches!(receiver.try_recv()?, DriverEvent::Token(_)),
                    "the existing permit can still transfer the already committed batch"
                );
                drop(receiver);
            }
            assert_eq!(
                accounting.host_snapshot().used,
                0,
                "reserved publication on a closed channel must eventually destroy the actual backing, not strand its funding"
            );
        }
        Ok(())
    }
    #[test]
    fn native_batch_queue_reservation_returns_on_actual_advance_error_and_same_engine_retries()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let token = fixture::build(
            root.path(),
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )?;
        let mut engine = actual_ngram_engine(root.path())?;
        let accounting = engine.governor().memory_accounting();
        let (events, mut receiver) = driver_event_channel(1);
        let mut sink = native_sink(events.clone());
        let observed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let forwards = observed.clone();
        let queue = events.clone();
        let control = GenerationControl::new()
            .with_checkpoint(move |boundary| {
                if boundary == onnx_genai_engine::pipeline::GenerationBoundary::AfterDecoderForward
                {
                    assert_eq!(
                        queue.0.capacity(),
                        0,
                        "the real NativeBatchSink permit must precede actual decoder execution"
                    );
                    forwards.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    anyhow::bail!(
                        "injected real Native advance error with reserved queue capacity"
                    );
                }
                Ok(())
            })
            .into_streaming()?;
        let mut request =
            GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![token; 6]));
        request.options.max_new_tokens = 6;
        request.options.greedy = true;
        request.options.temperature = 0.;
        request.options.stop_on_eos = false;
        let error = engine
            .generate_committed_batches_with_tool_policy_sink(
                None,
                request.clone(),
                ToolCallPolicy::Disabled,
                control,
                None,
                &mut sink,
            )
            .expect_err("actual advance error must drop its precommit queue permit");
        assert!(
            format!("{error:#}").contains("injected real Native advance error"),
            "{error:#}"
        );
        assert_eq!(observed.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(events.0.capacity(), 1);
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
        assert_eq!(
            engine.native_slot_state().unwrap().materialized_tokens,
            0,
            "failed first quantum must restore the cached physical baseline"
        );
        request.options.max_new_tokens = 1;
        let result = engine.generate_committed_batches_with_tool_policy_sink(
            None,
            request,
            ToolCallPolicy::Disabled,
            onnx_genai_engine::pipeline::StreamingGenerationControl::new(),
            None,
            &mut sink,
        )?;
        assert_eq!(result.token_ids.as_ref(), &[token]);
        assert!(matches!(receiver.try_recv()?, DriverEvent::Token(_)));
        drop(receiver);
        drop(result);
        drop(engine);
        assert_eq!(accounting.host_snapshot().used, 0);
        Ok(())
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod native_fork_publication_tests {
    use super::*;

    #[tokio::test]
    async fn driver_fork_retains_source_lease_until_registry_publication_or_cleanup()
    -> anyhow::Result<()> {
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-random-state");
        let state = crate::AppState::load_with_config(
            &directory,
            Some("native-fork-lease".into()),
            crate::ServerConfig {
                parallel: crate::ParallelWorkerCount::ONE,
                engine_config: onnx_genai_engine::EngineConfig {
                    decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        let handle = state
            .registry
            .resolve("native-fork-lease")?
            .context("test model is loaded")?;
        let source = handle.engine.create_session().await?;
        let binding = handle.engine.binding(source);
        assert!(
            state
                .sessions
                .insert("source".into(), binding.clone())?
                .is_none()
        );
        let lease = state.sessions.acquire(binding.clone(), "source")?;
        let publication = handle
            .engine
            .fork_session(lease, onnx_genai_engine::SessionPosition::new(0))
            .await?;
        assert!(
            state.sessions.acquire(binding.clone(), "source").is_err(),
            "the worker must retain its actual source lease while the publication acknowledgement remains pending"
        );
        let child = publication.placement();
        drop(publication);
        assert!(
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                handle.engine.session_token_count(child)
            )
            .await?
            .is_err(),
            "dropping unpublished output must make the owning worker close the child before its next command, even without an async route cleanup future"
        );
        let source_lease = state.sessions.take_for_close("source")?;
        handle.engine.close_session(source_lease).await?;
        Ok(())
    }
}
