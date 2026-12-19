use std::sync::{Arc, Mutex};

use anyhow::Context;
use nxrt_engine::{
    EmbeddingOptions, EncodedAudio, EngineGovernorError, EngineMemoryAccounting, FimConfig,
    GenerationControl, GovernorSnapshot, KvNotApplicable, KvTelemetry, MemoryStrategyPlan,
    ResourceLimit, ToolCallPolicy,
};
use nxrt_engine::{Engine, GenerateOptions, GenerateRequest, TokenId};
use tokio::sync::{Semaphore, mpsc, oneshot};

use crate::image_generation::{ImageExecutionRequest, ProducedImage};
use crate::lease::{ModelKey, ModelSessionPlacement, SessionLeaseGuard};
use crate::worker::ModelInstanceId;
use crate::worker::{
    SessionPlacement, WorkerHandle, WorkerId, WorkerPool, WorkerStartError, WorkerUnavailable,
};
use crate::worker_backing::WorkerBacking;
use crate::world_model::{ProducedWorldOutput, WorldExecutionRequest};
use nxrt_engine::multimodal::MultimodalInput;

#[cfg(test)]
mod tests;
mod types;
mod worker_loop;

#[cfg(feature = "test-support")]
pub use types::DriverCommand;
#[cfg(not(feature = "test-support"))]
pub(crate) use types::DriverCommand;
pub(crate) use types::OwnerEngineWorkerFactory;
#[allow(unused_imports)]
pub use types::QueuedDriverEvent;
use types::*;
pub use types::{
    BatchingReport, DriverEvent, DriverEventReceiver, DriverEventSender, DriverFailure,
    DriverFailureKind, DriverGeneration, ForkPublicationOutcome, GenerateSubmitError,
    GenerationDelivery, GenerationMedia, PoolBackingReport, SessionForkPublication,
    SpeculativeControlOp, SubmittedPrefill, WorkerPermit, WorkerPolicyResolution,
    WorkerRuntimeStatus, WorkflowFacts, driver_event_channel,
};
#[cfg(feature = "native-backend")]
pub use types::{DriverSpeechStream, SpeechEvent, WorkflowMigrationError};
#[allow(unused_imports)]
#[cfg(feature = "test-support")]
pub use worker_loop::handle_or_defer_during_batch;
use worker_loop::*;

#[derive(Clone)]
pub struct EngineDriver {
    stopping: Arc<std::sync::atomic::AtomicBool>,
    /// The owner threads that execute the model. Every command
    /// names the worker it must reach rather than assuming there is only one.
    pub(crate) workers: WorkerPool,
    pub parallel_policy: WorkerPolicyResolution,
    execution_metrics: Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
    pub adapters: Option<Arc<crate::lora::LoraState>>,
    pub(crate) native_slots: Arc<WorkerBacking<Option<Arc<crate::slots::NativeSlot>>>>,
    /// Which model this engine was loaded as, bound once by
    /// [`ModelHandle::new`](crate::registry::ModelHandle::new).
    ///
    /// The routing layer's lease and session maps span every loaded model, and
    /// a placement is only unique within one engine, so every key they build
    /// has to name the model too. Reading that name off the driver — rather
    /// than off whatever id the caller was carrying — is what makes the key a
    /// caller cannot get wrong.
    pub model: ModelKey,
    pub generation_capacity: Arc<Semaphore>,
    pub generation_capacity_size: u32,
    /// Lock-free mirror of the KV page pool, readable during a generation.
    pub kv_telemetry: Arc<KvTelemetry>,
    /// Latest engine-ledger snapshot, readable without a driver-thread round trip.
    pub resource_snapshot: Arc<Mutex<Option<GovernorSnapshot>>>,
    pub memory_strategy_plan: Arc<MemoryStrategyPlan>,
    /// Live model-wide device/host/disk ledgers shared by every worker.
    pub memory_accounting: Option<EngineMemoryAccounting>,
    /// Honest, decode-path-sourced batching report for this engine, resolved at
    /// startup. Surfaced over `/v1/resources` and `/v1/debug/kv` so an operator
    /// sees `batch_supported=false` / effective max batch = 1 directly instead of
    /// inferring it from a debug-level "using per-request engine path" log line.
    pub batching: Arc<BatchingReport>,
    /// What the loaded package's serialized workflow says, read once at
    /// startup. Facts about the document, not about which executor runs it.
    pub workflow_facts: WorkflowFacts,
    pub runtime_sampling: bool,
    /// Actual loaded owner fact, not the requested backend or workflow shape.
    #[cfg(feature = "native-backend")]
    pub has_native_decode_session: bool,
    /// Exact mode resolved by the loaded owner, not inferred from CLI defaults.
    pub speculation: crate::speculation::ResolvedSpeculation,
    pub reranking: Option<Arc<nxrt_metadata::task_profiles::RerankingContract>>,
    pub decision: Option<Arc<nxrt_metadata::decision::DecisionContract>>,
    pub transcription: Option<Arc<nxrt_metadata::transcription::TranscriptionContract>>,
    pub realtime: Option<Arc<nxrt_metadata::realtime::RealtimeContract>>,
    /// One lock-free KV mirror per worker. The legacy aggregate fields continue
    /// to report worker 0; debug/status expose this full list.
    worker_kv_telemetry: Arc<WorkerBacking<Arc<KvTelemetry>>>,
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
    _execution_observation: nxrt_engine::execution_metrics::WorkerObservation,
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
    reranking: Option<Arc<nxrt_metadata::task_profiles::RerankingContract>>,
    decision: Option<Arc<nxrt_metadata::decision::DecisionContract>>,
    transcription: Option<Arc<nxrt_metadata::transcription::TranscriptionContract>>,
    realtime: Option<Arc<nxrt_metadata::realtime::RealtimeContract>>,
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
    observation: nxrt_engine::execution_metrics::ExecutionObservation,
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
                Some(engine.adapter_cache_max_entries()),
            )
        })
        .transpose()?;
    let transcription = nxrt_metadata::transcription::transcription_contract(engine.metadata())
        .map_err(anyhow::Error::msg)?
        .map(Arc::new);
    let decision = nxrt_metadata::decision::decision_contract(engine.metadata())?.map(Arc::new);
    let realtime = nxrt_metadata::realtime::realtime_contract(engine.metadata())
        .map_err(anyhow::Error::msg)?
        .map(Arc::new);
    let reranking =
        nxrt_metadata::task_profiles::reranking_contract(engine.metadata())?.map(Arc::new);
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
        == nxrt_engine::EngineDecodeBackend::Native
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
    #[cfg(any(test, feature = "test-support"))]
    pub fn detached_registry_stub() -> Self {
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
            memory_strategy_plan: Arc::new(nxrt_engine::MemoryStrategyPlan::unknown(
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
    pub fn start<Ready, Build>(
        build_engine: Build,
        max_batch: usize,
        max_queue_depth: usize,
        execution_metrics: Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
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
        execution_metrics: Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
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
        execution_metrics: Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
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
                                nxrt_engine::execution_metrics::ExecutionObservation::Enabled(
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
                                max_batch,
                                max_queue_depth,
                                generation_capacity: driver_capacity,
                                worker_count,
                                observation:
                                    nxrt_engine::execution_metrics::ExecutionObservation::Enabled(
                                        worker_metrics,
                                    ),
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
        execution_metrics: Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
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
    pub fn request_shutdown(&self) {
        self.stopping
            .store(true, std::sync::atomic::Ordering::Release);
        self.generation_capacity.close();
        self.workers.request_shutdown();
    }
    pub fn join_shutdown(&self) {
        self.workers.join_shutdown();
    }
    pub fn shutdown(&self) {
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

    pub fn worker_statuses(&self) -> Vec<WorkerRuntimeStatus> {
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
    pub fn workflow_facts(&self) -> WorkflowFacts {
        self.workflow_facts
    }

    /// The KV page pool mirror.
    ///
    /// Deliberately not a command round-trip. `/metrics` and `/v1/resources`
    /// must answer while the driver thread is inside an inline generation, and
    /// a command could not be serviced until that generation finished -- which
    /// is precisely when the pool is worth reading.
    pub fn kv_telemetry(&self) -> &Arc<KvTelemetry> {
        &self.kv_telemetry
    }

    /// The resolved, decode-path-sourced batching report for this engine.
    pub fn batching(&self) -> &BatchingReport {
        &self.batching
    }

    /// Bind this engine to the id it was loaded as.
    ///
    /// Called once, by [`ModelHandle::new`](crate::registry::ModelHandle::new),
    /// which is the only constructor of a routable model. Everything that keys
    /// a session or a lease reads the model from here, so the handle's id and
    /// the driver's are the same string by construction rather than by
    /// convention.
    pub fn bind_model(&mut self, id: &str) {
        self.model = ModelKey::new(id);
    }

    /// The model whose sessions this engine owns.
    pub fn validate_session_binding(&self, binding: &ModelSessionPlacement) -> anyhow::Result<()> {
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
    pub fn binding(&self, placement: SessionPlacement) -> ModelSessionPlacement {
        ModelSessionPlacement::new(self.model.clone(), placement)
    }

    /// Open an engine session and report where it lives.
    ///
    /// The placement, not the bare id, is what a caller stores: an engine
    /// session id means nothing away from the worker that issued it.
    pub async fn create_session(&self) -> anyhow::Result<SessionPlacement> {
        self.create_session_on(None).await
    }

    pub async fn create_session_on(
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
    pub async fn fork_session(
        &self,
        source: SessionLeaseGuard,
        position: nxrt_engine::SessionPosition,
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
    pub async fn speculative_control(
        &self,
        operation: SpeculativeControlOp,
    ) -> anyhow::Result<nxrt_engine::SpeculativePoolStatus> {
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

    pub async fn close_session(&self, lease: SessionLeaseGuard) -> anyhow::Result<()> {
        self.enqueue_session_close(lease)
            .await?
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?
    }

    /// Relocate an idle portable workflow through the existing worker queues.
    /// Once queued, the relocation owns its lease even if the caller disconnects.
    #[cfg(feature = "native-backend")]
    pub async fn migrate_workflow_session(
        &self,
        registry: crate::session::SessionRegistry,
        client_id: String,
        target: WorkerId,
        limits: nxrt_engine::WorkflowStateFileLimits,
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
        limits: nxrt_engine::WorkflowStateFileLimits,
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
    pub async fn session_prefill_carry(
        &self,
        session: SessionPlacement,
    ) -> anyhow::Result<nxrt_engine::SessionPrefillCarry> {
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

    pub async fn session_token_count(&self, session: SessionPlacement) -> anyhow::Result<usize> {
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
    pub async fn generate_on(
        &self,
        session: Option<SessionLeaseGuard>,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        input: Option<MultimodalInput>,
        delivery_mode: GenerationDelivery,
        selected_worker: Option<WorkerId>,
    ) -> Result<DriverGeneration, GenerateSubmitError> {
        self.submit_generation(
            session,
            request,
            tool_call_policy,
            input.map(GenerationMedia::Tensors),
            delivery_mode,
            selected_worker,
        )
        .await
    }

    pub async fn submit_generation(
        &self,
        session: Option<SessionLeaseGuard>,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        input: Option<GenerationMedia>,
        delivery_mode: GenerationDelivery,
        selected_worker: Option<WorkerId>,
    ) -> Result<DriverGeneration, GenerateSubmitError> {
        // HTTP chat and completion requests carry their complete rendered prompt,
        // including when a named session or slot supplies reusable decoder state.
        request.options.session_prompt_mode = nxrt_engine::SessionPromptMode::Full;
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

    pub fn warmup(&self, mut request: GenerateRequest) -> anyhow::Result<()> {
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

    pub async fn transcribe(
        &self,
        request: nxrt_engine::transcription::PreparedTranscription,
    ) -> Result<nxrt_engine::transcription::TranscriptionResult, GenerateSubmitError> {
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

    pub async fn decide(
        &self,
        request: nxrt_engine::decision::PreparedDecision,
    ) -> Result<nxrt_engine::decision::DecisionResult, GenerateSubmitError> {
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

    pub async fn decide_batch(
        &self,
        request: nxrt_engine::decision::DecisionBatchRequest,
    ) -> Result<nxrt_engine::decision::DecisionBatchResult, GenerateSubmitError> {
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

    pub async fn score_pair(
        &self,
        pair: nxrt_engine::ranking::PreparedRerankingPair,
    ) -> Result<nxrt_engine::ranking::RerankingScore, GenerateSubmitError> {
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
    pub async fn stream_speech(
        &self,
        request: GenerateRequest,
        audio_output: String,
        format: nxrt_engine::AudioOutputFormat,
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
        let authority = nxrt_engine::pipeline::StreamingGenerationControl::new();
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

    pub async fn synthesize_speech(
        &self,
        request: GenerateRequest,
        audio_output: String,
        format: nxrt_engine::AudioOutputFormat,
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

    pub async fn generate_image(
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

    pub async fn run_world_workflow(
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

    pub fn warmup_image(&self, request: ImageExecutionRequest) -> anyhow::Result<()> {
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

    pub async fn prefill_on(
        &self,
        request: nxrt_engine::PrefillRequest,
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

    pub async fn generate_fim_on(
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

    pub async fn embed(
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

    pub async fn resource_snapshot(&self) -> anyhow::Result<GovernorSnapshot> {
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

    pub fn memory_strategy_plan(&self) -> Arc<MemoryStrategyPlan> {
        Arc::clone(&self.memory_strategy_plan)
    }

    pub async fn set_vram_limit(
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

impl EngineDriver {
    /// Count actual independent owners, regardless of decoder row width.
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }
    pub fn model_instance(&self) -> ModelInstanceId {
        self.workers.model_instance()
    }
    pub fn check_primary(&self) -> Result<(), WorkerUnavailable> {
        self.workers.primary_sender().map(drop)
    }
    /// Slots that support serial native state operations.
    pub fn slot_ids(&self) -> impl Iterator<Item = WorkerId> + '_ {
        self.native_slots
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| slot.as_ref().map(|_| WorkerId::new(i)))
    }
    pub fn slot_index(&self, worker: WorkerId) -> Option<usize> {
        self.native_slots
            .get(worker.index())?
            .as_ref()
            .map(|_| worker.index())
    }
    #[cfg(feature = "test-support")]
    pub fn test_workers(&self) -> &WorkerPool {
        &self.workers
    }
    #[cfg(feature = "test-support")]
    pub fn test_slots(&self) -> &[Option<Arc<crate::slots::NativeSlot>>] {
        &self.native_slots
    }
}
