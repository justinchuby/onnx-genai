//! Background model-transfer lifecycle and llama-server management events.
use crate::{
    model_cache::{ModelCache, PendingTransfer, TransferOutcome},
    model_hub::{HubClient, HubModel, HubProgress},
    registry::ModelRegistry,
    routes::ApiError,
};
use anyhow::Context;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, Weak},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, broadcast, watch};

#[derive(Clone)]
pub(crate) struct ModelManager(Arc<Inner>);
#[derive(Clone)]
pub(crate) struct WeakModelManager(Weak<Inner>);
impl WeakModelManager {
    pub(crate) fn upgrade(&self) -> Option<ModelManager> {
        self.0.upgrade().map(ModelManager)
    }
}
struct Inner {
    cache: ModelCache,
    registry: ModelRegistry,
    hub: HubClient,
    permits: Arc<Semaphore>,

    cache_operations: tokio::sync::Mutex<()>,
    transfer_completions: Mutex<Vec<watch::Receiver<bool>>>,
    operations: tokio::sync::Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>>,
    events: broadcast::Sender<ManagementEvent>,
}
pub(crate) struct TransferJob {
    request: HubModel,
    plan: Arc<crate::model_hub::DownloadPlan>,
    existing_sidecars: Vec<crate::model_hub::SidecarKind>,
    state: Mutex<JobState>,
    progress: Mutex<ProgressState>,
}
#[derive(Default)]
struct ProgressState {
    files: BTreeMap<String, FileProgress>,
    version: u64,
    done: u64,
    total: u64,
}
#[derive(Clone)]
pub(crate) enum ManagementEvent {
    Protocol(Value),
    Progress(Arc<TransferJob>),
}
impl ManagementEvent {
    pub(crate) fn materialize(&self, seen: &mut HashMap<String, u64>) -> Option<Value> {
        match self {
            Self::Protocol(value) => {
                if (matches!(
                    value["event"].as_str(),
                    Some("model_remove" | "download_finished")
                ) || (value["event"] == "model_status"
                    && value["data"]["status"] == "downloading"))
                    && let Some(model) = value["model"].as_str()
                {
                    seen.remove(model);
                }
                Some(value.clone())
            }
            Self::Progress(job) => {
                let progress = lock(&job.progress);
                if seen.get(job.id()) == Some(&progress.version) {
                    return None;
                }
                seen.insert(job.id().into(), progress.version);
                Some(
                    json!({"model":job.id(),"event":"download_progress","data":{"progress":progress.files,"done":progress.done,"total":progress.total}}),
                )
            }
        }
    }
}
#[derive(Clone, serde::Serialize)]
struct FileProgress {
    done: u64,
    total: u64,
}
enum JobState {
    Running {
        pause: watch::Sender<bool>,
        done: watch::Receiver<bool>,
    },
    Incomplete {
        transfer: PendingTransfer,
        error: Option<String>,
    },
    Transition,
    Removed,
    RecoveryRequired(String),
}
#[derive(Debug, Clone)]
pub(crate) struct TransferSnapshot {
    pub(crate) id: String,
    pub(crate) running: bool,
    pub(crate) error: Option<String>,
    pub(crate) sidecars: Option<Vec<crate::model_hub::SidecarKind>>,
    pub(crate) incomplete_sidecars: Option<Vec<crate::model_hub::SidecarKind>>,
}
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
fn internal(error: impl std::fmt::Display) -> ApiError {
    ApiError::internal(error.to_string())
}
impl ModelManager {
    pub(crate) fn new(
        cache: ModelCache,
        registry: ModelRegistry,
        pending: Vec<PendingTransfer>,
        downloads: usize,
    ) -> anyhow::Result<Self> {
        Self::with_hub(cache, registry, pending, downloads, HubClient::new()?)
    }
    fn with_hub(
        cache: ModelCache,
        registry: ModelRegistry,
        pending: Vec<PendingTransfer>,
        downloads: usize,
        hub: HubClient,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            downloads > 0 && downloads <= Semaphore::MAX_PERMITS,
            "model download concurrency must be 1..={}",
            Semaphore::MAX_PERMITS
        );
        let (events, _) = broadcast::channel(64);
        let manager = Self(Arc::new(Inner {
            cache,
            registry,
            hub,
            permits: Arc::new(Semaphore::new(downloads)),
            cache_operations: tokio::sync::Mutex::new(()),
            transfer_completions: Mutex::new(Vec::new()),
            operations: tokio::sync::Mutex::new(HashMap::new()),
            events,
        }));
        for transfer in pending {
            let job = Arc::new(TransferJob {
                plan: Arc::clone(transfer.plan()),
                existing_sidecars: manager
                    .0
                    .cache
                    .published(transfer.id())?
                    .and_then(|p| p.artifacts().cloned())
                    .map(|a| a.sidecars.into_iter().map(|s| s.kind).collect())
                    .unwrap_or_default(),
                request: transfer.plan().model().clone(),
                state: Mutex::new(JobState::Incomplete {
                    transfer,
                    error: None,
                }),
                progress: Mutex::new(ProgressState::default()),
            });
            manager.0.registry.register_transfer(job, None)?;
        }
        manager
            .0
            .registry
            .bind_model_manager(WeakModelManager(Arc::downgrade(&manager.0)))?;
        Ok(manager)
    }
    async fn operation(&self, id: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut guards = self.0.operations.lock().await;
        if let Some(guard) = guards.get(id).and_then(Weak::upgrade) {
            return guard;
        }
        guards.retain(|_, guard| guard.strong_count() > 0);
        let guard = Arc::new(tokio::sync::Mutex::new(()));
        guards.insert(id.into(), Arc::downgrade(&guard));
        guard
    }
    fn event(&self, event: &str, model: &str, data: Value) {
        let _ = self.0.events.send(ManagementEvent::Protocol(
            json!({"model":model,"event":event,"data":data}),
        ));
    }
    pub(crate) fn subscribe(&self) -> broadcast::Receiver<ManagementEvent> {
        self.0.events.subscribe()
    }
    pub(crate) fn has_transfer(&self, id: &str) -> Result<bool, ApiError> {
        let id = self.0.registry.managed_operation_id(id).map_err(internal)?;
        Ok(self.0.registry.transfer(&id).map_err(internal)?.is_some())
    }
    pub(crate) fn ensure_catalog_ready(&self) -> Result<(), ApiError> {
        self.0
            .registry
            .ensure_running()
            .map_err(|error| ApiError::unavailable(error.to_string()))?;
        self.0.cache.ensure_ready().map_err(|error| {
            ApiError::unavailable(format!("model cache catalog requires recovery: {error:#}"))
        })
    }
    pub(crate) fn initial_events(&self) -> Result<Vec<Value>, ApiError> {
        let mut events = Vec::new();
        for job in self.0.registry.transfers().map_err(internal)? {
            let snapshot = job.snapshot();
            events.push(json!({"event":"model_status","model":snapshot.id,"data":{"status":if snapshot.running {"downloading"} else {"incomplete"}}}));
            let progress = lock(&job.progress);
            if !progress.files.is_empty() {
                events.push(json!({"event":"download_progress","model":job.id(),"data":{"progress":progress.files,"done":progress.done,"total":progress.total}}));
            }
        }
        Ok(events)
    }
    fn permit(&self) -> Result<OwnedSemaphorePermit, ApiError> {
        Arc::clone(&self.0.permits).try_acquire_owned().map_err(|_|ApiError::too_many_requests("model download concurrency is full; pause an active download or retry after it finishes"))
    }
    pub(crate) async fn start(&self, request: HubModel) -> Result<(), ApiError> {
        self.start_reserved(request, None).await
    }
    /// An opaque file-selection id can only be resumed from a known typed
    /// record. Never reverse-engineer a repository/file from its display key.
    pub(crate) fn request_from_wire(
        &self,
        id: String,
        revision: Option<String>,
        sidecars: Option<Vec<String>>,
    ) -> Result<HubModel, ApiError> {
        let known = match self.0.registry.cached_request(&id).map_err(internal)? {
            Some(known) => Some(known),
            None => self
                .0
                .registry
                .transfer(&id)
                .map_err(internal)?
                .map(|job| job.request().clone()),
        };
        let request =
            if let Some(known) = known.filter(|known| known.file().is_some() && known.id() == id) {
                let known = if let Some(revision) = revision {
                    known.with_revision(revision)
                } else {
                    Ok(known)
                };
                known.and_then(|known| {
                    if sidecars.is_some() {
                        known.with_sidecars(sidecars)
                    } else {
                        Ok(known)
                    }
                })
            } else {
                HubModel::new(id, revision.unwrap_or_else(|| "main".into()))
                    .and_then(|model| model.with_sidecars(sidecars))
            };
        request.map_err(|error| ApiError::invalid_request(format!("{error:#}")))
    }
    async fn start_reserved(
        &self,
        request: HubModel,
        reservation: Option<Arc<crate::registry::RemotePresetSource>>,
    ) -> Result<(), ApiError> {
        let held = self.operation(request.id()).await.lock_owned().await;
        let manager = self.clone();
        tokio::spawn(async move {
            let _held = held;
            let _cache_operation = manager.0.cache_operations.lock().await;
            manager.start_inner(request, reservation).await
        })
        .await
        .map_err(|error| internal(format!("model download admission task stopped: {error}")))?
    }
    pub(crate) fn resolve_startup_local_path(
        &self,
        path: &std::path::Path,
    ) -> anyhow::Result<std::path::PathBuf> {
        self.0.cache.resolve_configured_path(path)
    }

    /// Startup owns the waiter until publication or a recoverable terminal
    /// failure; it never binds HTTP with a transfer still running.
    pub(crate) async fn download_for_startup(
        &self,
        request: HubModel,
    ) -> anyhow::Result<Arc<crate::model_cache::PublishedPackage>> {
        self.download_and_wait(request, None).await
    }
    pub(crate) async fn download_for_preset(
        &self,
        reservation: Arc<crate::registry::RemotePresetSource>,
    ) -> anyhow::Result<Arc<crate::model_cache::PublishedPackage>> {
        self.download_and_wait(reservation.request().clone(), Some(reservation))
            .await
    }
    async fn download_and_wait(
        &self,
        request: HubModel,
        reservation: Option<Arc<crate::registry::RemotePresetSource>>,
    ) -> anyhow::Result<Arc<crate::model_cache::PublishedPackage>> {
        let id = request.id().to_owned();
        self.start_reserved(request, reservation).await.map_err(anyhow::Error::new).with_context(|| format!("resolve model download '{id}'; fix the source or retry with the same cache to resume"))?;
        if let Some(job) = self.0.registry.transfer(&id)? {
            let wait = {
                let state = lock(&job.state);
                match &*state {
                    JobState::Running { done, .. } => Some(done.clone()),
                    _ => None,
                }
            };
            if let Some(mut done) = wait {
                done.wait_for(|finished| *finished).await.context("model download worker stopped; restart with the same cache to recover the persisted transfer")?;
            }
            if let Some(job) = self.0.registry.transfer(&id)? {
                let snapshot = job.snapshot();
                return Err(anyhow::Error::new(ApiError::unavailable(format!(
                    "model download '{id}' did not publish: {}; fix the source and retry with the same cache to resume",
                    snapshot
                        .error
                        .as_deref()
                        .unwrap_or("download is paused or requires cache recovery")
                ))));
            }
        }
        self.0.registry.cached_packages()?.into_iter().find(|package| package.id() == id).ok_or_else(|| anyhow::Error::new(ApiError::unavailable(format!("managed source '{id}' was cancelled or completed without a published cache owner; retry the load to resolve its configured source, or restart to recover the catalog"))))
    }

    async fn start_inner(
        &self,
        request: HubModel,
        reservation: Option<Arc<crate::registry::RemotePresetSource>>,
    ) -> Result<(), ApiError> {
        self.ensure_catalog_ready()?;
        if let Some(job) = self.0.registry.transfer(request.id()).map_err(internal)? {
            if job.request != request {
                return Err(ApiError::conflict(
                    "an incomplete download for this model uses another revision, hf-file or sidecar selection; cancel it before changing the source",
                ));
            }
            let state = lock(&job.state);
            if let JobState::Running { done, .. } = &*state {
                if done.has_changed().is_err() {
                    return Err(ApiError::conflict(
                        "download worker stopped unexpectedly; restart the server to recover this persisted transfer",
                    ));
                }
                return Ok(());
            }
            drop(state);
            self.0.cache.ensure_can_grow().map_err(|error| {
                ApiError::too_many_requests(format!("resume model download: {error:#}"))
            })?;
            let permit = self.permit()?;
            let mut state = lock(&job.state);
            let previous = std::mem::replace(&mut *state, JobState::Transition);
            let transfer = match previous {
                JobState::Incomplete { transfer, .. } => transfer,
                JobState::RecoveryRequired(message) => {
                    let error = ApiError::conflict(message.clone());
                    *state = JobState::RecoveryRequired(message);
                    return Err(error);
                }
                other => {
                    *state = other;
                    return Err(ApiError::conflict(
                        "model download changed state; refresh /models and retry",
                    ));
                }
            };
            self.launch(Arc::clone(&job), transfer, permit, &mut state)?;
            return Ok(());
        }
        let sources = self.0.registry.cached_packages().map_err(internal)?;
        let cached = sources
            .iter()
            .find(|package| package.id() == request.id())
            .cloned();
        if self
            .0
            .registry
            .contains_available(request.id())
            .map_err(internal)?
        {
            if let Some(cached) = self
                .0
                .registry
                .cached_request(request.id())
                .map_err(internal)?
            {
                let cached_preset = sources
                    .iter()
                    .find(|package| package.id() == request.id())
                    .is_some_and(|package| package.plan().is_preset());
                if cached.revision_identity() != request.revision_identity()
                    && !(cached_preset && cached.same_repository_revision(&request))
                {
                    return Err(ApiError::conflict(
                        "this cached model uses another revision or hf-file selection; delete it before changing the source",
                    ));
                }
                if sources
                    .iter()
                    .find(|package| package.id() == request.id())
                    .is_some_and(|p| p.plan().is_executable() || p.plan().is_preset())
                {
                    return Ok(());
                }
            } else if !self
                .0
                .registry
                .authorizes_remote_download(&request, reservation.as_ref())
                .map_err(internal)?
            {
                return Err(ApiError::conflict(
                    "model id belongs to an operator-configured source; choose another id or remove that configuration first",
                ));
            }
        }
        if cached
            .as_ref()
            .is_some_and(|package| package.plan().covers_request(&request))
        {
            return Ok(());
        }
        self.0.cache.ensure_can_grow().map_err(|error| {
            ApiError::too_many_requests(format!("admit new model data: {error:#}"))
        })?;
        let permit = self.permit()?;
        let mut stopping = self.0.registry.stop_receiver();
        self.0
            .registry
            .ensure_running()
            .map_err(|error| ApiError::unavailable(error.to_string()))?;
        let resolved = tokio::select! {
            biased;
            _ = stopping.changed() => return Err(ApiError::unavailable(crate::shutdown::ServerStopping.to_string())),
            result = async { if let Some(old) = cached.as_ref() {
            self.0
                .hub
                .plan_at_commit(
                    request.clone(),
                    self.0.cache.hub_limits(),
                    Some(old.plan().commit()),
                )
                .await
        } else {
            self.0
                .hub
                .plan(request.clone(), self.0.cache.hub_limits())
                .await
        } } => result,
        };
        let plan = resolved.map_err(|error| {
            if error
                .downcast_ref::<reqwest::Error>()
                .is_some_and(|error| error.status().is_none_or(|status| status.is_server_error()))
            {
                ApiError::unavailable(format!("resolve Hub model '{}': {error:#}", request.id()))
            } else {
                ApiError::invalid_request(format!(
                    "resolve Hub model '{}': {error:#}",
                    request.id()
                ))
            }
        })?;
        let existing_sidecars = cached
            .as_ref()
            .and_then(|p| p.artifacts())
            .map(|a| a.sidecars.iter().map(|s| s.kind).collect())
            .unwrap_or_default();
        let plan = if let Some(old) = cached {
            plan.augment(old.plan(), self.0.cache.hub_limits())
                .map_err(|error| {
                    ApiError::invalid_request(format!("augment cached GGUF artifacts: {error:#}"))
                })?
        } else {
            plan
        };
        let cache = self.0.cache.clone();
        let transfer = tokio::task::spawn_blocking(move || cache.begin_seeded(plan, &sources))
            .await
            .map_err(|error| internal(format!("create durable model transfer task: {error}")))?
            .map_err(|error| {
                if error.is::<crate::model_cache::CacheQuota>() {
                    ApiError::too_many_requests(format!("admit model download: {error:#}"))
                } else {
                    ApiError::invalid_request(format!("admit model download: {error:#}"))
                }
            })?;
        let job = Arc::new(TransferJob {
            plan: Arc::clone(transfer.plan()),
            existing_sidecars,
            request,
            state: Mutex::new(JobState::Transition),
            progress: Mutex::new(ProgressState::default()),
        });
        if let Err(rejected) = self
            .0
            .registry
            .register_transfer(Arc::clone(&job), reservation.as_ref())
        {
            match tokio::task::spawn_blocking(move || transfer.cancel()).await {
                Ok(Ok(())) => {
                    return Err(ApiError::conflict(format!(
                        "model download registration rejected: {rejected:#}; the unregistered stage was cancelled and its quota refunded; release active cache owners and retry"
                    )));
                }
                Ok(Err(failure)) => {
                    return Err(ApiError::conflict(format!(
                        "model download registration rejected: {rejected:#}; stage cleanup failed: {:#}; the durable stage and quota are retained for recovery; repair cache permissions and restart before retrying",
                        failure.cause
                    )));
                }
                Err(error) => {
                    return Err(ApiError::conflict(format!(
                        "model download registration rejected: {rejected:#}; stage cleanup task stopped: {error}; restart to recover the durable stage before retrying"
                    )));
                }
            }
        }
        {
            let mut state = lock(&job.state);
            self.launch(Arc::clone(&job), transfer, permit, &mut state)?;
        }
        Ok(())
    }
    fn launch(
        &self,
        job: Arc<TransferJob>,
        transfer: PendingTransfer,
        permit: OwnedSemaphorePermit,
        state: &mut JobState,
    ) -> Result<(), ApiError> {
        if self.0.registry.is_stopping() {
            *state = JobState::Incomplete {
                transfer,
                error: None,
            };
            return Err(ApiError::unavailable(
                crate::shutdown::ServerStopping.to_string(),
            ));
        }
        // Frontends aggregate per-file totals. Publish the complete plan before
        // any byte event, so total size cannot grow as later files start.
        {
            let mut progress = lock(&job.progress);
            for (name, total) in transfer.plan().files() {
                let url = self.0.hub.file_url(transfer.plan(), name);
                progress
                    .files
                    .entry(url.to_string())
                    .or_insert(FileProgress { done: 0, total });
            }
            progress.total = transfer.plan().bytes();
        }
        let (pause, mut control) = watch::channel(false);
        let (done, completion) = watch::channel(false);
        {
            let mut operations = lock(&self.0.transfer_completions);
            operations.retain(|completion| !*completion.borrow());
            operations.push(completion.clone());
        }
        *state = JobState::Running {
            pause,
            done: completion,
        };
        self.event(
            "model_status",
            job.request.id(),
            json!({"status":"downloading"}),
        );
        let manager = self.clone();
        tokio::spawn(async move {
            async {
            let _permit = permit;
            let outcome = transfer
                .run(&manager.0.hub, &mut control, |progress| {
                    manager.progress(&job, progress)
                })
                .await;
            let outcome = match outcome {
                TransferOutcome::Complete(complete) if manager.0.registry.is_stopping() => TransferOutcome::Paused(complete.into_pending()),
                TransferOutcome::Complete(complete) => {
                    match tokio::task::spawn_blocking(move || complete.publish()).await {
                        Ok(Ok(package)) => {
                            match manager
                                .0
                                .registry
                                .register_cached(package, Some(Arc::clone(&job)))
                                .await
                            {
                                Ok(()) => {
                                    *lock(&job.state) = JobState::Removed;
                                    manager.event("download_finished", job.request.id(), json!({}));
                                    manager.event("models_reload", "*", json!({}));
                                    drop(_permit);
                                    return;
                                }
                                Err(failure) => {
                                    tracing::error!(model=job.request.id(),error=%failure,"published model could not be registered; restart to recover the committed cache entry");
                                    *lock(&job.state)=JobState::RecoveryRequired("cache publication committed but registration failed; restart the server to recover the published entry".into());
                                    manager.event(
                                        "download_failed",
                                        job.request.id(),
                                        json!({"message":format!("{failure:#}")}),
                                    );
                                    drop(_permit);
                                    return;
                                }
                            }
                        }
                        Ok(Err(failure))
                            if failure
                                .cause
                                .is::<crate::model_cache::ArtifactCommitPending>() =>
                        {
                            let message = format!("{:#}", failure.cause);
                            *lock(&job.state) = JobState::RecoveryRequired(message.clone());
                            manager.event(
                                "download_failed",
                                job.request.id(),
                                json!({"message":message}),
                            );
                            drop(_permit);
                            return;
                        }
                        Ok(Err(failure)) => TransferOutcome::Failed(failure),
                        Err(error) => {
                            tracing::error!(model=job.request.id(),%error,"publication task stopped; restart to recover the durable cache record");
                            *lock(&job.state)=JobState::RecoveryRequired("publication task stopped; restart to recover the durable cache record".into());
                            manager.event("download_failed",job.request.id(),json!({"message":"publication task stopped; restart to recover the durable cache record"}));
                            return;
                        }
                    }
                }
                other => other,
            };
            match outcome {
                TransferOutcome::Paused(transfer) => {
                    *lock(&job.state) = JobState::Incomplete {
                        transfer,
                        error: None,
                    };
                    manager.event("download_failed", job.request.id(), json!({"stopped":true}));
                }
                TransferOutcome::Failed(failure) => {
                    let message = format!("{:#}", failure.cause);
                    *lock(&job.state) = JobState::Incomplete {
                        transfer: failure.transfer,
                        error: Some(message.clone()),
                    };
                    manager.event(
                        "download_failed",
                        job.request.id(),
                        json!({"message":message}),
                    );
                }
                TransferOutcome::Complete(_) => unreachable!("publication handled above"),
            }
            manager.event(
                "model_status",
                job.request.id(),
                json!({"status":"incomplete"}),
            );
            drop(_permit);
            }.await;
            // Completion means all worker-owned resource capabilities have
            // been released, not merely that its last event was enqueued.
            drop(job);
            drop(manager);
            let _ = done.send(true);
        });
        Ok(())
    }
    fn progress(&self, job: &Arc<TransferJob>, state: HubProgress<'_>) {
        let mut progress = lock(&job.progress);
        if let Some(file) = progress.files.get_mut(state.url) {
            file.done = state.done;
            file.total = state.total;
        } else {
            progress.files.insert(
                state.url.into(),
                FileProgress {
                    done: state.done,
                    total: state.total,
                },
            );
        }
        progress.done = state.package_bytes;
        progress.total = state.package_total;
        progress.version = progress.version.wrapping_add(1);
        drop(progress);
        let _ = self
            .0
            .events
            .send(ManagementEvent::Progress(Arc::clone(job)));
    }
    pub(crate) fn request_shutdown(&self) -> anyhow::Result<()> {
        self.0.permits.close();
        for job in self.0.registry.transfers()? {
            if let JobState::Running { pause, .. } = &*lock(&job.state) {
                pause.send_replace(true);
            }
        }
        Ok(())
    }
    pub(crate) async fn finish_shutdown(&self) -> anyhow::Result<()> {
        // Detached management mutations retain these existing per-id guards.
        let operations = self
            .0
            .operations
            .lock()
            .await
            .values()
            .filter_map(Weak::upgrade)
            .collect::<Vec<_>>();
        for operation in operations {
            let _settled = operation.lock().await;
        }
        let _cache_settled = self.0.cache_operations.lock().await;
        self.request_shutdown()?;
        // JobState can already be Incomplete/Removed before its worker drops
        // backing. Await the original launch witness, not its current status.
        let completions = lock(&self.0.transfer_completions).clone();
        for mut completion in completions {
            completion
                .wait_for(|done| *done)
                .await
                .context("model transfer ended without its backing-owner teardown witness")?;
        }
        lock(&self.0.transfer_completions).clear();
        Ok(())
    }

    pub(crate) async fn pause(&self, id: &str) -> Result<bool, ApiError> {
        let id = self.0.registry.managed_operation_id(id).map_err(internal)?;
        let guard = self.operation(&id).await;
        let _held = guard.lock().await;
        self.pause_inner(&id).await
    }
    async fn pause_inner(&self, id: &str) -> Result<bool, ApiError> {
        let Some(job) = self.0.registry.transfer(id).map_err(internal)? else {
            return Ok(false);
        };
        let wait = {
            match &*lock(&job.state) {
                JobState::Running { pause, done } => {
                    let _ = pause.send(true);
                    Some(done.clone())
                }
                JobState::Incomplete { .. } => None,
                JobState::Transition => {
                    return Err(ApiError::conflict(
                        "model download is changing state; refresh and retry",
                    ));
                }
                JobState::Removed => return Ok(false),
                JobState::RecoveryRequired(message) => {
                    return Err(ApiError::conflict(message.clone()));
                }
            }
        };
        if let Some(mut done) = wait {
            done.wait_for(|finished|*finished).await.map_err(|_|ApiError::internal("download worker stopped unexpectedly; restart to recover its persisted transfer"))?;
        }
        self.has_transfer(id)
    }
    pub(crate) async fn delete_sidecar(
        &self,
        id: &str,
        kind: crate::model_hub::SidecarKind,
    ) -> Result<(), ApiError> {
        let manager = self.clone();
        let id = id.to_owned();
        tokio::spawn(async move {
            let _cache_operation = manager.0.cache_operations.lock().await;
            manager
                .0
                .registry
                .remove_sidecar(manager.0.cache.clone(), id, kind)
                .await
                .map_err(|error| {
                    ApiError::conflict(format!("delete shared GGUF sidecar: {error:#}"))
                })?;
            manager.event("models_reload", "*", json!({}));
            Ok(())
        })
        .await
        .map_err(|e| internal(format!("sidecar deletion task stopped: {e}")))?
    }
    pub(crate) async fn delete(&self, id: &str) -> Result<(), ApiError> {
        let id = self.0.registry.managed_operation_id(id).map_err(internal)?;
        let guard = self.operation(&id).await;
        let held = guard.lock_owned().await;
        // An admitted delete outlives its HTTP waiter, just like registry deletion.
        let manager = self.clone();
        tokio::spawn(async move {
            let _held = held;
            let _cache_operation = manager.0.cache_operations.lock().await;
            manager.delete_inner(&id).await
        })
        .await
        .map_err(|error| internal(format!("model deletion task stopped: {error}")))?
    }
    async fn delete_inner(&self, id: &str) -> Result<(), ApiError> {
        self.ensure_catalog_ready()?;
        self.pause_inner(id).await?;
        let job = self.0.registry.transfer(id).map_err(internal)?;
        let cancelled_transfer = job.is_some();
        if let Some(job) = job {
            let previous = {
                let mut state = lock(&job.state);
                std::mem::replace(&mut *state, JobState::Transition)
            };
            match previous {
                JobState::Incomplete {
                    transfer,
                    error: previous_error,
                } => {
                    match tokio::task::spawn_blocking(move || transfer.cancel())
                        .await
                        .map_err(|error| internal(format!("cancel model download task: {error}")))?
                    {
                        Ok(()) => {
                            *lock(&job.state) = JobState::Removed;
                            self.0
                                .registry
                                .unregister_transfer(&job)
                                .map_err(internal)?;
                            if let Some(old) = self.0.cache.published(id).map_err(internal)? {
                                self.0
                                    .registry
                                    .register_cached(old, None)
                                    .await
                                    .map_err(internal)?;
                            }
                        }
                        Err(failure) => {
                            *lock(&job.state) = JobState::Incomplete {
                                transfer: failure.transfer,
                                error: previous_error,
                            };
                            return Err(internal(format!(
                                "cancel model download: {:#}",
                                failure.cause
                            )));
                        }
                    }
                }
                other => {
                    *lock(&job.state) = other;
                    return Err(ApiError::conflict(
                        "download changed state during deletion; refresh /models and retry",
                    ));
                }
            }
        }
        if cancelled_transfer && self.0.registry.is_remote_preset(id).map_err(internal)? {
            self.event("model_status", id, json!({"status":"unloaded"}));
            self.event("models_reload", "*", json!({}));
            return Ok(());
        }
        self.0
            .registry
            .remove_cached(self.0.cache.clone(), id.into())
            .await
            .map_err(|error| ApiError::conflict(format!("delete model '{id}': {error:#}")))?;
        self.event("model_remove", id, json!({}));
        self.event("models_reload", "*", json!({}));
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn into_test_hub(self, hub: HubClient) -> Self {
        let mut inner = Arc::try_unwrap(self.0)
            .unwrap_or_else(|_| panic!("startup dependency injection precedes manager sharing"));
        inner.hub = hub;
        let manager = Self(Arc::new(inner));
        manager
            .0
            .registry
            .bind_model_manager(WeakModelManager(Arc::downgrade(&manager.0)))
            .unwrap();
        manager
    }
    #[cfg(test)]
    pub(crate) fn with_test_hub(
        cache: ModelCache,
        registry: ModelRegistry,
        pending: Vec<PendingTransfer>,
        downloads: usize,
        hub: HubClient,
    ) -> Self {
        Self::with_hub(cache, registry, pending, downloads, hub).unwrap()
    }
}

impl TransferJob {
    pub(crate) fn request(&self) -> &HubModel {
        &self.request
    }
    pub(crate) fn is_executable(&self) -> bool {
        self.plan.is_executable()
    }
    pub(crate) fn artifacts(&self) -> Option<&crate::model_hub::GgufArtifacts> {
        self.plan.artifacts()
    }
    pub(crate) fn conflicts_with_files(
        &self,
        plan: &crate::model_hub::DownloadPlan,
        names: &std::collections::BTreeSet<String>,
    ) -> bool {
        self.plan.same_source(plan) && self.plan.files().any(|(name, _)| names.contains(name))
    }
    pub(crate) fn id(&self) -> &str {
        self.request.id()
    }
    pub(crate) fn snapshot(&self) -> TransferSnapshot {
        let (running, error) = match &*lock(&self.state) {
            JobState::Running { done, .. } => {
                let failed = done.has_changed().is_err();
                (!failed,failed.then(||"download worker stopped unexpectedly; restart the server to recover its persisted transfer".into()))
            }
            JobState::Incomplete { error, .. } => (false, error.clone()),
            JobState::RecoveryRequired(message) => (false, Some(message.clone())),
            JobState::Transition | JobState::Removed => (false, None),
        };
        TransferSnapshot {
            sidecars: self.artifacts().map(|_| self.existing_sidecars.clone()),
            incomplete_sidecars: self.artifacts().map(|a| {
                a.sidecars
                    .iter()
                    .map(|s| s.kind)
                    .filter(|kind| !self.existing_sidecars.contains(kind))
                    .collect()
            }),
            id: self.id().into(),
            running,
            error,
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "native-backend")]
    mod paired_hub_http_tests {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/model_management/paired_hub_http_tests.rs"
        ));
    }
    use super::*;
    #[cfg(feature = "native-backend")]
    use crate::model_hub::tests::variant_hub;
    use crate::model_hub::tests::{Transfer, hub};
    use axum::{
        Router,
        body::{Body, BodyDataStream},
        http::{Request, StatusCode},
    };
    use tokio_stream::StreamExt;
    use tower::ServiceExt;
    #[tokio::test]
    async fn shutdown_settles_real_transfer_backing_even_after_its_status_changes() {
        let root = tempfile::tempdir().unwrap();
        let (client, server) = hub(Transfer::Slow).await;
        let original = state(root.path(), client);
        let router = crate::app(original.clone());
        let mut feed = Feed::open(router.clone()).await;
        assert_eq!(
            call(router.clone(), "POST", "/models", request()).await.0,
            StatusCode::OK
        );
        feed.until(|event| {
            event["event"] == "download_progress"
                && event["data"]["progress"].as_object().is_some_and(|files| {
                    files.iter().any(|(url, file)| {
                        url.ends_with("/tokenizer.json")
                            && file["done"].as_u64().unwrap() > 0
                            && file["done"].as_u64().unwrap() < file["total"].as_u64().unwrap()
                    })
                })
        })
        .await;
        let manager = original.model_manager.clone().unwrap();
        let completion = lock(&manager.0.transfer_completions)
            .last()
            .unwrap()
            .clone();
        assert!(
            !*completion.borrow(),
            "the real transfer must still own its backing before stop"
        );
        let handles = original.registry.begin_shutdown().unwrap();
        assert!(handles.is_empty());
        manager.request_shutdown().unwrap();
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            manager.finish_shutdown(),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(
            *completion.borrow(),
            "shutdown returned before the original task's actual owner-drop witness"
        );
        assert!(lock(&manager.0.transfer_completions).is_empty());
        assert_eq!(
            call(router.clone(), "POST", "/models", request()).await.0,
            StatusCode::SERVICE_UNAVAILABLE
        );
        drop(feed);
        drop(router);
        drop(manager);
        drop(original);
        server.abort();
    }
    fn state(root: &std::path::Path, hub: HubClient) -> crate::AppState {
        state_with_model_limit(root, hub, 128)
    }
    fn state_with_model_limit(
        root: &std::path::Path,
        hub: HubClient,
        models: usize,
    ) -> crate::AppState {
        let defaults = crate::ServerConfig::default();
        state_with_cache_limits(
            root,
            hub,
            crate::model_cache::CacheLimits {
                bytes: defaults.model_cache_max_bytes.get(),
                files: defaults.model_cache_max_files.get(),
                models,
            },
        )
    }
    fn state_with_cache_limits(
        root: &std::path::Path,
        hub: HubClient,
        limits: crate::model_cache::CacheLimits,
    ) -> crate::AppState {
        let mut state = crate::AppState::load_from_specs(
            Vec::new(),
            crate::ServerConfig {
                model_cache_dir: Some(root.into()),
                enable_model_management_endpoints: true,
                model_cache_max_models: std::num::NonZeroUsize::new(limits.models).unwrap(),
                model_cache_max_bytes: std::num::NonZeroU64::new(limits.bytes).unwrap(),
                model_cache_max_files: std::num::NonZeroUsize::new(limits.files).unwrap(),
                model_downloads: std::num::NonZeroUsize::new(1).unwrap(),
                ..Default::default()
            },
        )
        .unwrap();
        let old = state.model_manager.take().unwrap();
        state.model_manager = Some(ModelManager::with_test_hub(
            old.0.cache.clone(),
            state.registry.clone(),
            Vec::new(),
            1,
            hub,
        ));
        state
    }
    async fn reopen_with_cache_limits(
        root: &std::path::Path,
        hub: HubClient,
        limits: crate::model_cache::CacheLimits,
    ) -> crate::AppState {
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                match crate::AppState::load_from_specs(
                    Vec::new(),
                    crate::ServerConfig {
                        model_cache_dir: Some(root.into()),
                        enable_model_management_endpoints: true,
                        model_cache_max_bytes: std::num::NonZeroU64::new(limits.bytes).unwrap(),
                        model_cache_max_files: std::num::NonZeroUsize::new(limits.files).unwrap(),
                        model_cache_max_models: std::num::NonZeroUsize::new(limits.models).unwrap(),
                        ..Default::default()
                    },
                ) {
                    Ok(mut state) => {
                        let old = state.model_manager.take().unwrap();
                        state.model_manager = Some(ModelManager::with_test_hub(
                            old.0.cache.clone(),
                            state.registry.clone(),
                            Vec::new(),
                            1,
                            hub.clone(),
                        ));
                        break state;
                    }
                    Err(error) => {
                        assert!(format!("{error:#}").contains("another server"), "{error:#}");
                        tokio::task::yield_now().await;
                    }
                }
            }
        })
        .await
        .expect("old HTTP owners release their cache lock before cleanup-only startup")
    }
    fn primary_snapshots(
        root: &std::path::Path,
    ) -> BTreeMap<std::path::PathBuf, (Vec<u8>, Option<u64>)> {
        let mut result = BTreeMap::new();
        for directory in std::fs::read_dir(root).unwrap() {
            let directory = directory.unwrap();
            if !directory
                .file_name()
                .to_string_lossy()
                .starts_with("package-")
            {
                continue;
            }
            for name in [
                "model-Q4_K_M-00001-of-00002.gguf",
                "model-Q4_K_M-00002-of-00002.gguf",
                "model-Q8_0.gguf",
            ] {
                let path = directory.path().join(name);
                if !path.exists() {
                    continue;
                }
                #[cfg(unix)]
                let inode = {
                    use std::os::unix::fs::MetadataExt;
                    Some(std::fs::metadata(&path).unwrap().ino())
                };
                #[cfg(not(unix))]
                let inode = None;
                result.insert(path.clone(), (std::fs::read(path).unwrap(), inode));
            }
        }
        result
    }
    async fn call(router: Router, method: &str, path: &str, body: Value) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 2 * 1024 * 1024)
            .await
            .unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }
    struct Feed {
        body: BodyDataStream,
        buffer: Vec<u8>,
    }
    impl Feed {
        async fn open(router: Router) -> Self {
            let response = router
                .oneshot(
                    Request::builder()
                        .uri("/models/sse")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            Self {
                body: response.into_body().into_data_stream(),
                buffer: Vec::new(),
            }
        }
        async fn until(&mut self, predicate: impl Fn(&Value) -> bool) -> Vec<Value> {
            let mut values = Vec::new();
            let result = tokio::time::timeout(std::time::Duration::from_secs(10), async {
                loop {
                    if let Some(index) = self.buffer.windows(2).position(|part| part == b"\n\n") {
                        let frame = self.buffer.drain(..index + 2).collect::<Vec<_>>();
                        let frame = std::str::from_utf8(&frame).unwrap();
                        if let Some(data) =
                            frame.lines().find_map(|line| line.strip_prefix("data: "))
                        {
                            let value: Value = serde_json::from_str(data).unwrap();
                            let done = predicate(&value);
                            values.push(value);
                            if done {
                                return std::mem::take(&mut values);
                            }
                        }
                    } else {
                        let chunk = self
                            .body
                            .next()
                            .await
                            .expect("SSE connection ended")
                            .unwrap();
                        self.buffer.extend_from_slice(&chunk);
                        assert!(
                            self.buffer.len() < 1024 * 1024,
                            "fixture SSE frame must remain bounded"
                        );
                    }
                }
            })
            .await;
            result.unwrap_or_else(|error| {
                panic!(
                    "expected management event before timeout: {error}; observed events: {values:?}"
                )
            })
        }
    }
    fn request() -> Value {
        json!({"model":"owner/package","sidecars":[]})
    }
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn http_package_variant_identity_covers_progress_load_inference_and_independent_deletion()
    {
        let root = tempfile::tempdir().unwrap();
        let (client, trace, server) =
            variant_hub("onnx_genai_workflows/decision", true, true, None).await;
        let router = crate::app(state(root.path(), client));
        let mut feed = Feed::open(router.clone()).await;
        for id in ["owner/package:small", "owner/package:other"] {
            let (status, value) = call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":id,"sidecars":[]}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{id}: {value}");
            let events = feed
                .until(|event| {
                    (event["event"] == "download_finished" || event["event"] == "download_failed")
                        && event["model"] == id
                })
                .await;
            assert_eq!(
                events.last().unwrap()["event"],
                "download_finished",
                "{id} actual transfer events: {events:?}"
            );
            let progress = events
                .iter()
                .filter(|event| event["event"] == "download_progress" && event["model"] == id)
                .collect::<Vec<_>>();
            assert!(!progress.is_empty(), "{events:?}");
            for event in progress {
                let files = event["data"]["progress"].as_object().unwrap();
                assert_eq!(files.len(), 6);
                assert!(
                    files.keys().all(|url| !url.contains("/large/")
                        && !url.contains(":small")
                        && !url.contains(":other")),
                    "{event}"
                );
                assert_eq!(
                    files
                        .values()
                        .map(|file| file["total"].as_u64().unwrap())
                        .sum::<u64>(),
                    event["data"]["total"].as_u64().unwrap()
                );
            }
        }
        let (_, models) = call(router.clone(), "GET", "/v1/models", Value::Null).await;
        assert_eq!(models["data"].as_array().unwrap().len(), 2);
        for (id, text, expected) in [
            ("owner/package:small", "hello", "a"),
            ("owner/package:other", "world", "b"),
        ] {
            let (status, value) =
                call(router.clone(), "POST", "/models/load", json!({"model":id})).await;
            assert_eq!(status, StatusCode::OK, "{id}: {value}");
            let encoded = id.replace('/', "%2F").replace(':', "%3A");
            let (status, props) = call(
                router.clone(),
                "GET",
                &format!("/props?model={encoded}"),
                Value::Null,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{props}");
            assert!(
                props["chat_template"]
                    .as_str()
                    .unwrap()
                    .contains("messages[0].content"),
                "{props}"
            );
            assert_eq!(
                props["nxrt_capabilities"]["managed_model_formats"],
                json!([
                    "nxrt_package",
                    "ort_model_package",
                    "gguf_artifact_set",
                    "llama_server_preset",
                    "repository_file_artifact_set"
                ])
            );
            let (status,answer) = call(router.clone(),"POST","/v1/systemone",json!({"model":id,"state":text,"questions":{
                "select":{"type":"choice","instructions":"the","criteria":{"a":"hello","b":"world"}}
            }})).await;
            assert_eq!(status, StatusCode::OK, "{answer}");
            assert_eq!(answer["model"], id);
            assert_eq!(answer["answers"]["select"]["choice"], expected);
            let (status, value) = call(
                router.clone(),
                "DELETE",
                &format!("/models?model={encoded}"),
                Value::Null,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{value}");
            feed.until(|event| event["event"] == "model_remove" && event["model"] == id)
                .await;
            let (_, models) = call(router.clone(), "GET", "/models", Value::Null).await;
            if id.ends_with(":small") {
                assert_eq!(models["data"].as_array().unwrap().len(), 1);
                assert_eq!(models["data"][0]["id"], "owner/package:other");
                assert_eq!(models["data"][0]["in_cache"], true);
            } else {
                assert!(models["data"].as_array().unwrap().is_empty());
            }
        }
        assert!(
            trace
                .lock()
                .unwrap()
                .iter()
                .all(|path| !path.contains("/large/"))
        );
        assert_eq!(
            std::fs::read_dir(root.path()).unwrap().count(),
            1,
            "only the stable cache lock remains"
        );
        server.abort();
    }

    #[tokio::test]
    async fn http_download_stream_load_native_inference_and_delete_form_one_workflow() {
        let root = tempfile::tempdir().unwrap();
        let (client, server) = hub(Transfer::Valid).await;
        let state = state(root.path(), client);
        let router = crate::app(state);
        let (_, props) = call(router.clone(), "GET", "/props", Value::Null).await;
        assert_eq!(props["role"], "router");
        assert_eq!(props["nxrt_capabilities"]["model_management"], true);
        assert_eq!(
            props["nxrt_capabilities"]["managed_model_formats"],
            json!([
                "nxrt_package",
                "ort_model_package",
                "gguf_artifact_set",
                "llama_server_preset",
                "repository_file_artifact_set"
            ])
        );
        assert_eq!(props["nxrt_capabilities"]["server_tools"], false);
        let mut feed = Feed::open(router.clone()).await;
        let (status, ack) = call(router.clone(), "POST", "/models", request()).await;
        assert_eq!(status, StatusCode::OK, "{ack}");
        assert_eq!(ack, json!({"success":true}));
        let events = feed
            .until(|event| event["event"] == "download_finished")
            .await;
        let progress = events
            .iter()
            .filter(|event| event["event"] == "download_progress")
            .collect::<Vec<_>>();
        assert!(!progress.is_empty(), "{events:?}");
        for event in progress {
            let files = event["data"]["progress"].as_object().unwrap();
            assert_eq!(
                files.len(),
                3,
                "every event includes the complete file plan"
            );
            assert_eq!(
                files
                    .values()
                    .map(|file| file["total"].as_u64().unwrap())
                    .sum::<u64>(),
                event["data"]["total"].as_u64().unwrap(),
                "the frontend's per-file sum must equal the package total"
            );
            for (url, file) in files {
                assert!(url.contains(&format!("/resolve/{}/", "a".repeat(40))));
                assert!(file["done"].as_u64().unwrap() <= file["total"].as_u64().unwrap());
            }
        }
        let (status, models) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(models["data"][0]["in_cache"], true);
        assert_eq!(models["data"][0]["can_remove"], true);
        assert_eq!(models["data"][0]["source"], "cache");
        let (status, error) = call(
            router.clone(),
            "POST",
            "/models",
            json!({"model":"owner/package","revision":"another"}),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{error}");
        let (status, reply) = call(
            router.clone(),
            "POST",
            "/models/load",
            json!({"model":"owner/package"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let (status,answer)=call(router.clone(),"POST","/v1/systemone",json!({"model":"owner/package","state":"hello","questions":{"x":{"type":"noul","instructions":"the","criteria":{"false":"hello","true":"world"}}}})).await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        let probability = answer["answers"]["x"]["noul"].as_f64().unwrap();
        assert!(probability > 0.2 && probability < 0.3, "{answer}");
        assert_eq!(answer["usage"]["output_tokens"], 0);
        let (status, reply) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fpackage",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let (_, models) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert!(models["data"].as_array().unwrap().is_empty());
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
        feed.until(|event| event["event"] == "model_remove").await;
        server.abort();
    }
    #[tokio::test]
    async fn http_failed_download_retries_its_original_commit_without_resolving_the_branch_again() {
        let root = tempfile::tempdir().unwrap();
        let (client, server) = hub(Transfer::FailOnce).await;
        let router = crate::app(state(root.path(), client));
        let mut feed = Feed::open(router.clone()).await;
        assert_eq!(
            call(router.clone(), "POST", "/models", request()).await.0,
            StatusCode::OK
        );
        let events = feed
            .until(|event| event["event"] == "download_failed")
            .await;
        assert!(
            events.last().unwrap()["data"]["message"]
                .as_str()
                .unwrap()
                .contains("ended at")
        );
        let (_, models) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(models["data"][0]["status"]["value"], "incomplete");
        assert_eq!(models["data"][0]["in_cache"], false);
        let (status, error) = call(
            router.clone(),
            "POST",
            "/models/load",
            json!({"model":"owner/package"}),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
        let (status,error)=call(router.clone(),"POST","/v1/systemone",json!({"model":"owner/package","state":"hello","questions":{"x":{"type":"noul","instructions":"the"}}})).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
        let (status, error) = call(
            router.clone(),
            "POST",
            "/models",
            json!({"model":"owner/package","revision":"another"}),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{error}");
        assert_eq!(
            call(router.clone(), "POST", "/models", request()).await.0,
            StatusCode::OK
        );
        // The mock changes main to an unavailable commit on a second metadata request.
        feed.until(|event| event["event"] == "download_finished")
            .await;
        assert_eq!(
            call(
                router,
                "DELETE",
                "/models?model=owner%2Fpackage",
                Value::Null
            )
            .await
            .0,
            StatusCode::OK
        );
        server.abort();
    }
    #[tokio::test]
    async fn http_pause_restart_and_resume_preserve_incomplete_downloads() {
        let root = tempfile::tempdir().unwrap();
        let (client, server) = hub(Transfer::Slow).await;
        let original = state(root.path(), client);
        let router = crate::app(original.clone());
        let mut feed = Feed::open(router.clone()).await;
        assert_eq!(
            call(router.clone(), "POST", "/models", request()).await.0,
            StatusCode::OK
        );
        feed.until(|event| {
            event["event"] == "download_progress"
                && event["data"]["progress"].as_object().is_some_and(|files| {
                    files.iter().any(|(url, file)| {
                        url.ends_with("/tokenizer.json")
                            && file["done"].as_u64().unwrap() > 0
                            && file["done"].as_u64().unwrap() < file["total"].as_u64().unwrap()
                    })
                })
        })
        .await;
        let (status, error) = call(
            router.clone(),
            "POST",
            "/models",
            json!({"model":"owner/another","sidecars":[]}),
        )
        .await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{error}");
        let (status, reply) = call(
            router.clone(),
            "POST",
            "/models/unload",
            json!({"model":"owner/package"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let events = feed
            .until(|event| event["event"] == "download_failed")
            .await;
        assert_eq!(events.last().unwrap()["data"]["stopped"], true);
        drop(feed);
        drop(router);
        drop(original);
        server.abort();
        let (client, server) = hub(Transfer::Valid).await;
        let mut client = Some(client);
        // The old SSE owner releases its state asynchronously after the body closes.
        let recovered = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                match crate::AppState::load_from_specs(
                    Vec::new(),
                    crate::ServerConfig {
                        model_cache_dir: Some(root.path().into()),
                        enable_model_management_endpoints: true,
                        ..Default::default()
                    },
                ) {
                    Ok(mut recovered) => {
                        let old = recovered.model_manager.take().unwrap();
                        recovered.model_manager = Some(ModelManager::with_test_hub(
                            old.0.cache.clone(),
                            recovered.registry.clone(),
                            Vec::new(),
                            2,
                            client.take().unwrap(),
                        ));
                        break recovered;
                    }
                    Err(error) => {
                        assert!(format!("{error:#}").contains("another server"), "{error:#}");
                        tokio::task::yield_now().await;
                    }
                }
            }
        })
        .await
        .expect("old state releases the process lock");
        let router = crate::app(recovered);
        let (_, models) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(models["data"][0]["status"]["value"], "incomplete");
        let mut feed = Feed::open(router.clone()).await;
        assert_eq!(
            call(router.clone(), "POST", "/models", request()).await.0,
            StatusCode::OK
        );
        feed.until(|event| event["event"] == "download_finished")
            .await;
        assert_eq!(
            call(
                router,
                "DELETE",
                "/models?model=owner%2Fpackage",
                Value::Null
            )
            .await
            .0,
            StatusCode::OK
        );
        server.abort();
    }
    #[tokio::test]
    async fn http_cache_opt_in_and_unsupported_sources_fail_before_work() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision");
        let router = crate::app(crate::AppState::load(&fixture, None).unwrap());
        assert_eq!(
            call(router, "POST", "/models", request()).await.0,
            StatusCode::FORBIDDEN
        );
        let root = tempfile::tempdir().unwrap();
        let (client, server) = hub(Transfer::Valid).await;
        let router = crate::app(state(root.path(), client));
        for body in [
            json!({"model":"../escape"}),
            json!({"model":"https://host/repo"}),
            json!({"model":"owner/package:Q4"}),
        ] {
            assert_eq!(
                call(router.clone(), "POST", "/models", body).await.0,
                StatusCode::BAD_REQUEST
            );
        }
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/package","sidecars":["mmproj"]})
            )
            .await
            .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(
                router,
                "DELETE",
                "/models?model=owner%2Fpackage&sidecar=mmproj",
                Value::Null
            )
            .await
            .0,
            StatusCode::CONFLICT
        );
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
        server.abort();
    }
    #[tokio::test]
    async fn http_cache_quota_rejects_before_creating_a_transfer() {
        let root = tempfile::tempdir().unwrap();
        let (hub, server) = hub(Transfer::Valid).await;
        let mut state = crate::AppState::load_from_specs(
            Vec::new(),
            crate::ServerConfig {
                model_cache_dir: Some(root.path().into()),
                enable_model_management_endpoints: true,
                model_cache_max_files: std::num::NonZeroUsize::new(3).unwrap(),
                ..Default::default()
            },
        )
        .unwrap();
        let old = state.model_manager.take().unwrap();
        state.model_manager = Some(ModelManager::with_test_hub(
            old.0.cache.clone(),
            state.registry.clone(),
            Vec::new(),
            1,
            hub,
        ));
        let router = crate::app(state);
        let (status, error) = call(router.clone(), "POST", "/models", request()).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("quota exhausted")
        );
        let (_, models) = call(router, "GET", "/models", Value::Null).await;
        assert!(models["data"].as_array().unwrap().is_empty());
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
        server.abort();
    }
    #[tokio::test]
    async fn configured_models_cannot_alias_or_be_deleted_as_managed_cache_files() {
        let root = tempfile::tempdir().unwrap();
        let config = crate::ServerConfig {
            model_cache_dir: Some(root.path().into()),
            ..Default::default()
        };
        let spec = crate::ModelSpec {
            preset: None,
            package_variant: None,
            id: "configured".into(),
            path: root.path().join("future").into(),
            eager: false,
            warmup: false,
            pinned: false,
        };
        let error = crate::AppState::load_from_specs(vec![spec], config.clone())
            .err()
            .expect("configured cache aliases must fail before loading");
        assert!(
            error.to_string().contains("inside the managed cache"),
            "{error:#}"
        );
        let external = tempfile::tempdir().unwrap();
        std::fs::write(external.path().join("operator-data"), "keep").unwrap();
        let state = crate::AppState::load_from_specs(
            vec![crate::ModelSpec {
                preset: None,
                package_variant: None,
                id: "configured".into(),
                path: external.path().into(),
                eager: false,
                warmup: false,
                pinned: false,
            }],
            config,
        )
        .unwrap();
        let router = crate::app(state);
        let (status, error) = call(router, "DELETE", "/models?model=configured", Value::Null).await;
        assert_eq!(status, StatusCode::CONFLICT, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("operator-configured")
        );
        assert_eq!(
            std::fs::read_to_string(external.path().join("operator-data")).unwrap(),
            "keep"
        );
    }
    #[tokio::test]
    async fn http_gguf_default_explicit_sidecars_augmentation_shared_delete_and_cache_only_load() {
        let root = tempfile::tempdir().unwrap();
        let (hub, trace, server) = crate::model_hub::gguf::fixture().await;
        let router = crate::app(state(root.path(), hub));
        let mut feed = Feed::open(router.clone()).await;
        for body in [
            json!({"model":"owner/gguf:Q4_K_M","sidecars":[]}),
            json!({"model":"owner/gguf:Q8_0"}),
        ] {
            let id = body["model"].as_str().unwrap().to_owned();
            let (status, value) = call(router.clone(), "POST", "/models", body).await;
            assert_eq!(status, StatusCode::OK, "{value}");
            let events = feed
                .until(|event| event["event"] == "download_finished" && event["model"] == id)
                .await;
            assert!(
                events
                    .iter()
                    .any(|event| event["event"] == "download_progress"),
                "{events:?}"
            );
        }
        let (_, value) = call(router.clone(), "GET", "/models", Value::Null).await;
        let models = value["data"].as_array().unwrap();
        let q4 = models
            .iter()
            .find(|m| m["id"] == "owner/gguf:Q4_K_M")
            .unwrap();
        let q8 = models
            .iter()
            .find(|m| m["id"] == "owner/gguf:Q8_0")
            .unwrap();
        assert_eq!(q4["sidecars"], json!([]));
        assert_eq!(q8["sidecars"], json!(["mmproj"]));
        assert_eq!(q4["executable"], false);
        assert_eq!(q4["in_cache"], true);
        assert!(q4.get("architecture").is_none());
        let (status, value) = call(
            router.clone(),
            "POST",
            "/models/load",
            json!({"model":"owner/gguf:Q4_K_M"}),
        )
        .await;
        // The transfer/ownership fixture deliberately stores GGUF-prefixed
        // non-model bytes. Real source-group framing now identifies their
        // malformed header before any provider load, not a missing executor.
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
        assert_eq!(value["error"]["type"], "invalid_request_error");
        let message = value["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("invalid cached GGUF header")
                && message.contains("unsupported GGUF version 1769107501")
                && message.contains("restore the complete original little-endian source group")
                && message.contains("use little-endian v2 or v3"),
            "{value}"
        );
        let before = trace.lock().unwrap().clone();
        let (status, value) = call(
            router.clone(),
            "POST",
            "/models",
            json!({"model":"owner/gguf:Q4_K_M","sidecars":["mmproj","mtp"]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{value}");
        feed.until(|event| {
            event["event"] == "download_finished" && event["model"] == "owner/gguf:Q4_K_M"
        })
        .await;
        let after = trace.lock().unwrap().clone();
        let added = &after[before.len()..];
        assert!(
            added.iter().any(|p| p.ends_with("mtp-Q4_K_M.gguf")),
            "{added:?}"
        );
        assert!(
            added
                .iter()
                .any(|p| p.ends_with(&format!("revision/{}", "a".repeat(40)))),
            "{added:?}"
        );
        assert!(
            !added.iter().any(
                |p| p.contains("/resolve/") && (p.contains("model-Q4") || p.contains("mmproj"))
            ),
            "base and shared projector must be copied without network: {added:?}"
        );
        let (status, value) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fgguf%3AQ4_K_M&sidecar=mmproj",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{value}");
        let (_, value) = call(router.clone(), "GET", "/models", Value::Null).await;
        for model in value["data"].as_array().unwrap() {
            assert!(
                !model["sidecars"]
                    .as_array()
                    .unwrap()
                    .contains(&json!("mmproj")),
                "{value}"
            );
        }
        let (status, value) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fgguf%3AQ4_K_M",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{value}");
        let (_, value) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(value["data"].as_array().unwrap().len(), 1);
        assert_eq!(value["data"][0]["id"], "owner/gguf:Q8_0");
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf","sidecars":["unknown"]})
            )
            .await
            .0,
            StatusCode::BAD_REQUEST
        );
        drop(feed);
        drop(router);
        server.abort();
    }
    #[tokio::test]
    async fn http_gguf_unrelated_transfer_allows_sidecar_delete_and_both_survive_restart_resume() {
        async fn reopen(root: &std::path::Path, hub: HubClient) -> crate::AppState {
            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                loop {
                    match crate::AppState::load_from_specs(
                        Vec::new(),
                        crate::ServerConfig {
                            model_cache_dir: Some(root.into()),
                            enable_model_management_endpoints: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(mut state) => {
                            let old = state.model_manager.take().unwrap();
                            state.model_manager = Some(ModelManager::with_test_hub(
                                old.0.cache.clone(),
                                state.registry.clone(),
                                Vec::new(),
                                1,
                                hub.clone(),
                            ));
                            break state;
                        }
                        Err(error) => {
                            assert!(format!("{error:#}").contains("another server"), "{error:#}");
                            tokio::task::yield_now().await;
                        }
                    }
                }
            })
            .await
            .expect("closed HTTP/SSE owners release the old cache lock")
        }
        let root = tempfile::tempdir().unwrap();
        let (hub, trace, gate, server) =
            crate::model_hub::gguf::fixture_with_unrelated_transfer().await;
        let router = crate::app(state(root.path(), hub.clone()));
        let mut feed = Feed::open(router.clone()).await;
        let stable = json!({"model":"owner/gguf:Q4_K_M"});
        assert_eq!(
            call(router.clone(), "POST", "/models", stable).await.0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_finished").await;
        let other = json!({"model":"owner/other:Q8_0","sidecars":[]});
        assert_eq!(
            call(router.clone(), "POST", "/models", other.clone())
                .await
                .0,
            StatusCode::OK
        );
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                if trace.lock().unwrap().iter().any(|p| {
                    p.starts_with("/owner/other/resolve/") && p.ends_with("model-Q8_0.gguf")
                }) {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("unrelated actual HTTP payload request reaches its barrier");
        feed.until(|e| {
            e["event"] == "download_progress"
                && e["model"] == "owner/other:Q8_0"
                && e["data"]["done"].as_u64().is_some_and(|done| done > 0)
        })
        .await;
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(
            catalog["data"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["id"] == "owner/other:Q8_0")
                .unwrap()["status"]["value"],
            "downloading"
        );
        let (status, value) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fgguf%3AQ4_K_M&sidecar=mmproj",
            Value::Null,
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "unrelated immutable source must not block stable sidecar deletion: {value}"
        );
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models/unload",
                json!({"model":"owner/other:Q8_0"})
            )
            .await
            .0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_failed" && e["model"] == "owner/other:Q8_0")
            .await;
        drop(feed);
        drop(router);
        let router = crate::app(reopen(root.path(), hub.clone()).await);
        let mut feed = Feed::open(router.clone()).await;
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        let entries = catalog["data"].as_array().unwrap();
        assert_eq!(
            entries
                .iter()
                .find(|m| m["id"] == "owner/gguf:Q4_K_M")
                .unwrap()["sidecars"],
            json!([])
        );
        assert_eq!(
            entries
                .iter()
                .find(|m| m["id"] == "owner/other:Q8_0")
                .unwrap()["status"]["value"],
            "incomplete"
        );
        gate.add_permits(1);
        assert_eq!(
            call(router.clone(), "POST", "/models", other).await.0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_finished" && e["model"] == "owner/other:Q8_0")
            .await;
        assert!(
            trace
                .lock()
                .unwrap()
                .iter()
                .any(|p| p.starts_with("range:bytes=")),
            "persisted unrelated prefix must resume using actual HTTP Range"
        );
        drop(feed);
        drop(router);
        let router = crate::app(reopen(root.path(), hub).await);
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"].as_array().unwrap().len(), 2);
        for model in catalog["data"].as_array().unwrap() {
            assert_eq!(model["in_cache"], true);
            assert_eq!(model["sidecars"], json!([]));
            assert_eq!(model["executable"], false);
        }
        drop(router);
        server.abort();
    }
    #[tokio::test]
    async fn http_gguf_same_source_sidecar_transfer_conflicts_without_mutating_cached_selection() {
        let root = tempfile::tempdir().unwrap();
        let (hub, trace, gate, server) =
            crate::model_hub::gguf::fixture_with_related_transfer().await;
        gate.add_permits(1);
        let router = crate::app(state(root.path(), hub));
        let mut feed = Feed::open(router.clone()).await;
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf:Q4_K_M"})
            )
            .await
            .0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_finished").await;
        assert_eq!(gate.forget_permits(1), 1);
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf:Q8_0"})
            )
            .await
            .0,
            StatusCode::OK
        );
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                if trace
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|p| p.contains("/resolve/") && p.ends_with("model-Q8_0.gguf"))
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("related transfer reaches actual HTTP payload barrier");
        let (status, value) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fgguf%3AQ4_K_M&sidecar=mmproj",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{value}");
        assert!(
            value.to_string().contains("same repository/commit/file"),
            "{value}"
        );
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(
            catalog["data"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["id"] == "owner/gguf:Q4_K_M")
                .unwrap()["sidecars"],
            json!(["mmproj"])
        );
        gate.add_permits(1);
        feed.until(|e| e["event"] == "download_finished" && e["model"] == "owner/gguf:Q8_0")
            .await;
        assert_eq!(
            call(
                router.clone(),
                "DELETE",
                "/models?model=owner%2Fgguf%3AQ4_K_M&sidecar=mmproj",
                Value::Null
            )
            .await
            .0,
            StatusCode::OK
        );
        drop(feed);
        drop(router);
        server.abort();
    }
    #[tokio::test]
    async fn http_gguf_registration_owner_rejection_refunds_stage_and_same_process_retry_succeeds()
    {
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = crate::model_hub::gguf::fixture().await;
        let state = state_with_model_limit(root.path(), hub, 2);
        let registry = state.registry.clone();
        let router = crate::app(state);
        let mut feed = Feed::open(router.clone()).await;
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf:Q4_K_M"})
            )
            .await
            .0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_finished").await;
        let owner = registry.cached_packages().unwrap().pop().unwrap();
        let request = json!({"model":"owner/gguf:Q4_K_M","sidecars":["mtp"]});
        let (status, value) = call(router.clone(), "POST", "/models", request.clone()).await;
        assert_eq!(status, StatusCode::CONFLICT, "{value}");
        assert!(value.to_string().contains("quota refunded"), "{value}");
        assert!(
            !std::fs::read_dir(root.path()).unwrap().any(|e| e
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".nxrt-stage-")),
            "rejected registration must remove its unregistered durable stage"
        );
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"][0]["sidecars"], json!(["mmproj"]));
        drop(owner);
        let (status, value) = call(router.clone(), "POST", "/models", request).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "with model limit2, retry requires both the old stage name and quota to have been released: {value}"
        );
        feed.until(|e| e["event"] == "download_finished").await;
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf:Q8_0"})
            )
            .await
            .0,
            StatusCode::OK,
            "a second model proves completed augmentation released its old model credit"
        );
        feed.until(|e| e["event"] == "download_finished" && e["model"] == "owner/gguf:Q8_0")
            .await;
        drop(feed);
        drop(router);
        drop(registry);
        server.abort();
    }

    #[tokio::test]
    async fn http_gguf_draft_only_restart_load_refusal_and_last_sidecar_delete_remove_catalog_entry()
     {
        async fn reopen(root: &std::path::Path, hub: HubClient) -> crate::AppState {
            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                loop {
                    match crate::AppState::load_from_specs(
                        Vec::new(),
                        crate::ServerConfig {
                            model_cache_dir: Some(root.into()),
                            enable_model_management_endpoints: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(mut state) => {
                            let old = state.model_manager.take().unwrap();
                            state.model_manager = Some(ModelManager::with_test_hub(
                                old.0.cache.clone(),
                                state.registry.clone(),
                                Vec::new(),
                                1,
                                hub.clone(),
                            ));
                            break state;
                        }
                        Err(error) => {
                            assert!(format!("{error:#}").contains("another server"), "{error:#}");
                            tokio::task::yield_now().await;
                        }
                    }
                }
            })
            .await
            .expect("old HTTP/SSE owners release the cache before restart")
        }
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = crate::model_hub::gguf::fixture().await;
        let router = crate::app(state(root.path(), hub.clone()));
        let mut feed = Feed::open(router.clone()).await;
        for (repo, sidecars) in [
            ("draft", json!(["mtp"])),
            ("drafts", json!(["mtp", "dflash"])),
        ] {
            let id = format!("owner/{repo}:Q8_0");
            let (status, value) = call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":id,"sidecars":sidecars}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "draft-only {id}: {value}");
            feed.until(|e| e["event"] == "download_finished" && e["model"] == id)
                .await;
        }
        drop(feed);
        drop(router);
        let state = reopen(root.path(), hub.clone()).await;
        for package in state.registry.cached_packages().unwrap() {
            assert!(package.artifacts().unwrap().primary.is_empty());
            assert!(!package.artifacts().unwrap().sidecars.is_empty());
        }
        let router = crate::app(state);
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"].as_array().unwrap().len(), 2);
        for model in catalog["data"].as_array().unwrap() {
            assert_eq!(model["executable"], false);
            assert!(model.get("architecture").is_none());
        }
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models/load",
                json!({"model":"owner/draft:Q8_0"})
            )
            .await
            .0,
            StatusCode::NOT_IMPLEMENTED
        );
        assert_eq!(
            call(
                router.clone(),
                "DELETE",
                "/models?model=owner%2Fdraft%3AQ8_0&sidecar=mtp",
                Value::Null
            )
            .await
            .0,
            StatusCode::OK
        );
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models/load",
                json!({"model":"owner/draft:Q8_0"})
            )
            .await
            .0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call(
                router.clone(),
                "DELETE",
                "/models?model=owner%2Fdrafts%3AQ8_0&sidecar=mtp",
                Value::Null
            )
            .await
            .0,
            StatusCode::OK
        );
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"].as_array().unwrap().len(), 1);
        assert_eq!(catalog["data"][0]["sidecars"], json!(["dflash"]));
        drop(router);
        let router = crate::app(reopen(root.path(), hub.clone()).await);
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"][0]["sidecars"], json!(["dflash"]));
        assert_eq!(
            call(
                router.clone(),
                "DELETE",
                "/models?model=owner%2Fdrafts%3AQ8_0&sidecar=dflash",
                Value::Null
            )
            .await
            .0,
            StatusCode::OK
        );
        drop(router);
        let router = crate::app(reopen(root.path(), hub).await);
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"], json!([]));
        assert!(!std::fs::read_dir(root.path()).unwrap().any(|e| {
            let name = e.unwrap().file_name();
            let name = name.to_string_lossy();
            name.starts_with("package-")
                || name.starts_with(".nxrt-stage-")
                || name.starts_with(".nxrt-trash-")
        }));
        drop(router);
        server.abort();
    }
    #[tokio::test]
    async fn http_gguf_cached_post_is_idempotent_under_one_model_quota_and_retained_owner() {
        let root = tempfile::tempdir().unwrap();
        let (hub, trace, server) = crate::model_hub::gguf::fixture().await;
        let state = state_with_model_limit(root.path(), hub, 1);
        let registry = state.registry.clone();
        let router = crate::app(state);
        let mut feed = Feed::open(router.clone()).await;
        let initial = json!({"model":"owner/gguf:Q4_K_M"});
        assert_eq!(
            call(router.clone(), "POST", "/models", initial.clone())
                .await
                .0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_finished").await;
        let owner = registry.cached_packages().unwrap().pop().unwrap();
        let before = trace.lock().unwrap().clone();
        for body in [
            initial.clone(),
            initial,
            json!({"model":"owner/gguf:Q4_K_M","sidecars":[]}),
            json!({"model":"owner/gguf:Q4_K_M","sidecars":["mmproj"]}),
        ] {
            let (status, value) = call(router.clone(), "POST", "/models", body).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "a satisfied request must not replace its retained owner or reserve a second model: {value}"
            );
        }
        let current = registry.cached_packages().unwrap().pop().unwrap();
        assert!(Arc::ptr_eq(&owner, &current));
        drop(current);
        assert_eq!(
            *trace.lock().unwrap(),
            before,
            "idempotent POST must not resolve metadata or re-fetch payload"
        );
        assert!(!std::fs::read_dir(root.path()).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".nxrt-stage-")
        }));
        let (status, value) = call(
            router.clone(),
            "POST",
            "/models",
            json!({"model":"owner/gguf:Q4_K_M","sidecars":["mtp"]}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "a real new sidecar still requires staging peak capacity: {value}"
        );
        assert!(
            !trace.lock().unwrap()[before.len()..]
                .iter()
                .any(|p| p.contains("/resolve/") && p.ends_with(".gguf"))
        );
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf:Q4_K_M","revision":"another"})
            )
            .await
            .0,
            StatusCode::CONFLICT
        );
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"][0]["sidecars"], json!(["mmproj"]));
        drop(owner);
        drop(feed);
        drop(router);
        drop(registry);
        server.abort();
    }

    #[tokio::test]
    async fn http_gguf_known_missing_optional_coverage_is_persisted_and_idempotent_after_restart() {
        let root = tempfile::tempdir().unwrap();
        let (hub, trace, server) = crate::model_hub::gguf::fixture().await;
        let router = crate::app(state_with_model_limit(root.path(), hub.clone(), 1));
        let mut feed = Feed::open(router.clone()).await;
        let body = json!({"model":"owner/noprojector:Q4_K_M","sidecars":["mmproj","eagle3"]});
        assert_eq!(
            call(router.clone(), "POST", "/models", body.clone())
                .await
                .0,
            StatusCode::OK
        );
        feed.until(|e| e["event"] == "download_finished").await;
        drop(feed);
        drop(router);
        let state = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                match crate::AppState::load_from_specs(
                    Vec::new(),
                    crate::ServerConfig {
                        model_cache_dir: Some(root.path().into()),
                        enable_model_management_endpoints: true,
                        model_cache_max_models: std::num::NonZeroUsize::new(1).unwrap(),
                        ..Default::default()
                    },
                ) {
                    Ok(mut state) => {
                        let old = state.model_manager.take().unwrap();
                        state.model_manager = Some(ModelManager::with_test_hub(
                            old.0.cache.clone(),
                            state.registry.clone(),
                            Vec::new(),
                            1,
                            hub.clone(),
                        ));
                        break state;
                    }
                    Err(error) => {
                        assert!(format!("{error:#}").contains("another server"), "{error:#}");
                        tokio::task::yield_now().await;
                    }
                }
            }
        })
        .await
        .expect("initial HTTP/SSE owners release their cache lock");
        let owner = state.registry.cached_packages().unwrap().pop().unwrap();
        let artifacts = owner.artifacts().unwrap();
        assert!(artifacts.sidecars.is_empty());
        assert_eq!(
            artifacts.resolved_sidecars,
            [
                crate::model_hub::SidecarKind::Mmproj,
                crate::model_hub::SidecarKind::Dflash,
                crate::model_hub::SidecarKind::Eagle3,
                crate::model_hub::SidecarKind::Dspark,
            ]
            .into_iter()
            .collect()
        );
        let router = crate::app(state);
        let before = trace.lock().unwrap().clone();
        for request in [
            body,
            json!({"model":"owner/noprojector:Q4_K_M"}),
            json!({"model":"owner/noprojector:Q4_K_M","sidecars":[]}),
            json!({"model":"owner/noprojector:Q4_K_M","sidecars":["eagle3"]}),
            json!({"model":"owner/noprojector:Q4_K_M","sidecars":["dspark"]}),
        ] {
            let (status, value) = call(router.clone(), "POST", "/models", request).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "known absence at this immutable commit is resolved coverage, not missing cache data: {value}"
            );
        }
        assert_eq!(
            *trace.lock().unwrap(),
            before,
            "persisted missing-kind proof must avoid a new Hub request"
        );
        let (status, value) = call(
            router.clone(),
            "POST",
            "/models",
            json!({"model":"owner/noprojector:Q4_K_M","sidecars":["mtp"]}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "a previously unresolved actual draft is not covered: {value}"
        );
        assert!(!std::fs::read_dir(root.path()).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".nxrt-stage-")
        }));
        drop(owner);
        drop(router);
        server.abort();
    }

    #[tokio::test]
    async fn model_management_routes_require_explicit_policy_opt_in() {
        let root = tempfile::tempdir().unwrap();
        let disabled = crate::AppState::load_from_specs(
            Vec::new(),
            crate::ServerConfig {
                model_cache_dir: Some(root.path().into()),
                enable_admin_endpoints: false,
                enable_model_management_endpoints: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(disabled.model_manager.is_some());
        let disabled_router = crate::app(disabled);
        for path in ["/models/load", "/models/unload"] {
            let response = disabled_router
                .clone()
                .oneshot(
                    axum::http::Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("content-type", "application/json")
                        .body(axum::body::Body::from(r#"{"model":"missing"}"#))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::NOT_FOUND,
                "{path} must not be registered when both enable_admin_endpoints and enable_model_management_endpoints are false"
            );
        }
        drop(disabled_router);

        let enabled = crate::AppState::load_from_specs(
            Vec::new(),
            crate::ServerConfig {
                model_cache_dir: Some(root.path().into()),
                enable_admin_endpoints: false,
                enable_model_management_endpoints: true,
                ..Default::default()
            },
        )
        .unwrap();
        let enabled_router = crate::app(enabled);
        let (status, body) = call(
            enabled_router,
            "POST",
            "/models/load",
            json!({"model": "missing"}),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("missing"),
            "explicitly enabled /models/load must reach the handler: {body}"
        );
    }
    #[tokio::test]
    async fn http_gguf_sidecar_cleanup_preserves_primary_inodes_at_one_model_and_near_byte_quota() {
        for models in [1, 2] {
            let root = tempfile::tempdir().unwrap();
            let (hub, trace, server) = crate::model_hub::gguf::fixture_for_cleanup_capacity().await;
            let plan = hub
                .plan(
                    HubModel::new("owner/gguf:Q4_K_M".into(), "main".into()).unwrap(),
                    crate::model_hub::HubLimits {
                        bytes: u64::MAX,
                        files: 100,
                    },
                )
                .await
                .unwrap();
            let limits = crate::model_cache::CacheLimits {
                bytes: plan.bytes() + plan.encode().unwrap().len() as u64 + 64,
                files: 100,
                models,
            };
            let router = crate::app(state_with_cache_limits(root.path(), hub, limits));
            let mut feed = Feed::open(router.clone()).await;
            assert_eq!(
                call(
                    router.clone(),
                    "POST",
                    "/models",
                    json!({"model":"owner/gguf:Q4_K_M"})
                )
                .await
                .0,
                StatusCode::OK
            );
            feed.until(|e| e["event"] == "download_finished").await;
            let before = primary_snapshots(root.path());
            assert_eq!(before.len(), 2);
            assert!(before.values().all(|(bytes, _)| bytes.len() == 1024 * 1024));
            let draft = json!({"model":"owner/draft:Q8_0","sidecars":["mtp"]});
            assert_eq!(
                call(router.clone(), "POST", "/models", draft.clone())
                    .await
                    .0,
                StatusCode::TOO_MANY_REQUESTS,
                "the live byte/model quota is full before cleanup"
            );
            let requests = trace.lock().unwrap().clone();
            let (status, value) = call(
                router.clone(),
                "DELETE",
                "/models?model=owner%2Fgguf%3AQ4_K_M&sidecar=mmproj",
                Value::Null,
            )
            .await;
            assert_eq!(
                status,
                StatusCode::OK,
                "cleanup must not reserve another model or duplicate the 2 MiB primary: {value}"
            );
            assert_eq!(
                primary_snapshots(root.path()),
                before,
                "primary bytes, paths and Unix inodes must be unchanged"
            );
            assert_eq!(
                *trace.lock().unwrap(),
                requests,
                "cleanup must not fetch retained data"
            );
            assert!(!std::fs::read_dir(root.path()).unwrap().any(|e| {
                e.unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".nxrt-stage-")
            }));
            let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
            assert_eq!(catalog["data"][0]["sidecars"], json!([]));
            let (status, value) = call(router.clone(), "POST", "/models", draft).await;
            if models == 1 {
                assert_eq!(
                    call(
                        router.clone(),
                        "POST",
                        "/models",
                        json!({"model":"owner/gguf:Q4_K_M","sidecars":["mtp"]})
                    )
                    .await
                    .0,
                    StatusCode::TOO_MANY_REQUESTS,
                    "real sidecar augmentation still requires its full temporary model credit"
                );
                assert_eq!(
                    status,
                    StatusCode::TOO_MANY_REQUESTS,
                    "new data still requires a second model slot: {value}"
                );
            } else {
                assert_eq!(
                    status,
                    StatusCode::OK,
                    "released sidecar byte credit must admit new data: {value}"
                );
                feed.until(|e| {
                    e["event"] == "download_finished" && e["model"] == "owner/draft:Q8_0"
                })
                .await;
            }
            assert_eq!(primary_snapshots(root.path()), before);
            drop(feed);
            drop(router);
            server.abort();
        }
    }
    #[tokio::test]
    async fn http_gguf_cleanup_after_tighter_model_file_and_byte_quotas_keeps_both_cached_quants() {
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = crate::model_hub::gguf::fixture().await;
        let router = crate::app(state(root.path(), hub.clone()));
        let mut feed = Feed::open(router.clone()).await;
        for id in ["owner/gguf:Q4_K_M", "owner/gguf:Q8_0"] {
            assert_eq!(
                call(router.clone(), "POST", "/models", json!({"model":id}))
                    .await
                    .0,
                StatusCode::OK
            );
            feed.until(|e| e["event"] == "download_finished" && e["model"] == id)
                .await;
        }
        let before = primary_snapshots(root.path());
        assert_eq!(before.len(), 3);
        drop(feed);
        drop(router);
        let tight = crate::model_cache::CacheLimits {
            bytes: 1,
            files: 1,
            models: 1,
        };
        let router = crate::app(reopen_with_cache_limits(root.path(), hub.clone(), tight).await);
        let (status, value) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fgguf%3AQ4_K_M&sidecar=mmproj",
            Value::Null,
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "owned cleanup participants must not be limited to the tightened model quota: {value}"
        );
        assert_eq!(primary_snapshots(root.path()), before);
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"].as_array().unwrap().len(), 2);
        assert!(
            catalog["data"]
                .as_array()
                .unwrap()
                .iter()
                .all(|m| m["sidecars"] == json!([]))
        );
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/gguf:Q4_K_M","sidecars":[]})
            )
            .await
            .0,
            StatusCode::OK,
            "zero-growth cache hit remains available above admission quotas"
        );
        assert_eq!(
            call(
                router.clone(),
                "POST",
                "/models",
                json!({"model":"owner/draft:Q8_0","sidecars":["mtp"]})
            )
            .await
            .0,
            StatusCode::TOO_MANY_REQUESTS,
            "new payloads remain blocked until usage is within current quotas"
        );
        drop(router);
        let router = crate::app(reopen_with_cache_limits(root.path(), hub, tight).await);
        let (_, catalog) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(catalog["data"].as_array().unwrap().len(), 2);
        assert!(
            catalog["data"]
                .as_array()
                .unwrap()
                .iter()
                .all(|m| m["sidecars"] == json!([]))
        );
        assert_eq!(primary_snapshots(root.path()), before);
        drop(router);
        server.abort();
    }
}
