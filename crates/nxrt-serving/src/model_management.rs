//! Background model-transfer lifecycle and catalog events.
/// Model acquisition and catalog failures independent of the transport.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("{message}")]
pub struct ModelError {
    pub kind: ModelErrorKind,
    pub message: String,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelErrorKind {
    InvalidRequest,
    Unavailable,
    Capacity,
    Conflict,
    Internal,
}
impl ModelError {
    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self {
            kind: ModelErrorKind::InvalidRequest,
            message: message.into(),
        }
    }
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self {
            kind: ModelErrorKind::Unavailable,
            message: message.into(),
        }
    }
    pub fn too_many_requests(message: impl Into<String>) -> Self {
        Self {
            kind: ModelErrorKind::Capacity,
            message: message.into(),
        }
    }
    pub fn conflict(message: impl Into<String>) -> Self {
        Self {
            kind: ModelErrorKind::Conflict,
            message: message.into(),
        }
    }
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            kind: ModelErrorKind::Internal,
            message: message.into(),
        }
    }
}

use crate::{
    model_cache::{ModelCache, PendingTransfer, TransferOutcome},
    model_hub::{HubClient, HubModel, HubProgress},
    registry::ModelRegistry,
};
use anyhow::Context;

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, Weak},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, broadcast, watch};

#[derive(Clone)]
pub struct ModelManager(Arc<Inner>);
#[derive(Clone)]
pub struct WeakModelManager(Weak<Inner>);
impl WeakModelManager {
    pub fn upgrade(&self) -> Option<ModelManager> {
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
pub struct TransferJob {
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
/// Transfer notifications are coalescible. A subscriber may defer reading
/// the latest byte counters until its delivery or reporting interval.
#[derive(Clone)]
pub enum ManagementEvent {
    Changed { model: String, change: ModelChange },
    Progress(Arc<TransferJob>),
    CatalogChanged,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelChange {
    Downloading,
    Incomplete,
    Unloaded,
    Removed,
    DownloadFinished,
    Paused,
    DownloadFailed(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct FileProgress {
    pub done: u64,
    pub total: u64,
}

/// Borrowed view of a consistent progress sample.
pub struct ProgressSample<'a> {
    pub files: &'a BTreeMap<String, FileProgress>,
    pub done: u64,
    pub total: u64,
}
impl TransferJob {
    /// Project a progress sample only when this transfer has advanced.
    /// The callback runs under the progress lock and should return promptly.
    pub fn sample_progress<T>(
        &self,
        seen: &mut HashMap<String, u64>,
        project: impl FnOnce(ProgressSample<'_>) -> T,
    ) -> Option<T> {
        let progress = lock(&self.progress);
        if seen.get(self.id()) == Some(&progress.version) {
            return None;
        }
        seen.insert(self.id().to_owned(), progress.version);
        Some(project(ProgressSample {
            files: &progress.files,
            done: progress.done,
            total: progress.total,
        }))
    }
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
pub struct TransferSnapshot {
    pub id: String,
    pub running: bool,
    pub error: Option<String>,
    pub sidecars: Option<Vec<crate::model_hub::SidecarKind>>,
    pub incomplete_sidecars: Option<Vec<crate::model_hub::SidecarKind>>,
}
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
fn internal(error: impl std::fmt::Display) -> ModelError {
    ModelError::internal(error.to_string())
}
impl ModelManager {
    pub fn new(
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
    fn change(&self, model: &str, change: ModelChange) {
        let _ = self.0.events.send(ManagementEvent::Changed {
            model: model.into(),
            change,
        });
    }
    fn catalog_changed(&self) {
        let _ = self.0.events.send(ManagementEvent::CatalogChanged);
    }
    pub fn subscribe(&self) -> broadcast::Receiver<ManagementEvent> {
        self.0.events.subscribe()
    }
    pub fn has_transfer(&self, id: &str) -> Result<bool, ModelError> {
        let id = self.0.registry.managed_operation_id(id).map_err(internal)?;
        Ok(self.0.registry.transfer(&id).map_err(internal)?.is_some())
    }
    pub fn ensure_catalog_ready(&self) -> Result<(), ModelError> {
        self.0
            .registry
            .ensure_running()
            .map_err(|error| ModelError::unavailable(error.to_string()))?;
        self.0.cache.ensure_ready().map_err(|error| {
            ModelError::unavailable(format!("model cache catalog requires recovery: {error:#}"))
        })
    }
    pub fn initial_events(&self) -> Result<Vec<ManagementEvent>, ModelError> {
        let mut events = Vec::new();
        for job in self.0.registry.transfers().map_err(internal)? {
            let snapshot = job.snapshot();
            events.push(ManagementEvent::Changed {
                model: snapshot.id,
                change: if snapshot.running {
                    ModelChange::Downloading
                } else {
                    ModelChange::Incomplete
                },
            });
            if !lock(&job.progress).files.is_empty() {
                events.push(ManagementEvent::Progress(job));
            }
        }
        Ok(events)
    }
    fn permit(&self) -> Result<OwnedSemaphorePermit, ModelError> {
        Arc::clone(&self.0.permits).try_acquire_owned().map_err(|_|ModelError::too_many_requests("model download concurrency is full; pause an active download or retry after it finishes"))
    }
    pub async fn start(&self, request: HubModel) -> Result<(), ModelError> {
        self.start_reserved(request, None).await
    }
    /// An opaque file-selection id can only be resumed from a known typed
    /// record. Never reverse-engineer a repository/file from its display key.
    pub fn resolve_download(
        &self,
        id: String,
        revision: Option<String>,
        sidecars: Option<Vec<String>>,
    ) -> Result<HubModel, ModelError> {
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
        request.map_err(|error| ModelError::invalid_request(format!("{error:#}")))
    }
    async fn start_reserved(
        &self,
        request: HubModel,
        reservation: Option<Arc<crate::registry::RemotePresetSource>>,
    ) -> Result<(), ModelError> {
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
    pub fn resolve_startup_local_path(
        &self,
        path: &std::path::Path,
    ) -> anyhow::Result<std::path::PathBuf> {
        self.0.cache.resolve_configured_path(path)
    }

    /// Startup owns the waiter until publication or a recoverable terminal
    /// failure; it never binds HTTP with a transfer still running.
    pub async fn download_for_startup(
        &self,
        request: HubModel,
    ) -> anyhow::Result<Arc<crate::model_cache::PublishedPackage>> {
        self.download_and_wait(request, None).await
    }
    pub async fn download_for_preset(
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
                return Err(anyhow::Error::new(ModelError::unavailable(format!(
                    "model download '{id}' did not publish: {}; fix the source and retry with the same cache to resume",
                    snapshot
                        .error
                        .as_deref()
                        .unwrap_or("download is paused or requires cache recovery")
                ))));
            }
        }
        self.0.registry.cached_packages()?.into_iter().find(|package| package.id() == id).ok_or_else(|| anyhow::Error::new(ModelError::unavailable(format!("managed source '{id}' was cancelled or completed without a published cache owner; retry the load to resolve its configured source, or restart to recover the catalog"))))
    }

    async fn start_inner(
        &self,
        request: HubModel,
        reservation: Option<Arc<crate::registry::RemotePresetSource>>,
    ) -> Result<(), ModelError> {
        self.ensure_catalog_ready()?;
        if let Some(job) = self.0.registry.transfer(request.id()).map_err(internal)? {
            if job.request != request {
                return Err(ModelError::conflict(
                    "an incomplete download for this model uses another revision, hf-file or sidecar selection; cancel it before changing the source",
                ));
            }
            let state = lock(&job.state);
            if let JobState::Running { done, .. } = &*state {
                if done.has_changed().is_err() {
                    return Err(ModelError::conflict(
                        "download worker stopped unexpectedly; restart the server to recover this persisted transfer",
                    ));
                }
                return Ok(());
            }
            drop(state);
            self.0.cache.ensure_can_grow().map_err(|error| {
                ModelError::too_many_requests(format!("resume model download: {error:#}"))
            })?;
            let permit = self.permit()?;
            let mut state = lock(&job.state);
            let previous = std::mem::replace(&mut *state, JobState::Transition);
            let transfer = match previous {
                JobState::Incomplete { transfer, .. } => transfer,
                JobState::RecoveryRequired(message) => {
                    let error = ModelError::conflict(message.clone());
                    *state = JobState::RecoveryRequired(message);
                    return Err(error);
                }
                other => {
                    *state = other;
                    return Err(ModelError::conflict(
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
                    return Err(ModelError::conflict(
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
                return Err(ModelError::conflict(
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
            ModelError::too_many_requests(format!("admit new model data: {error:#}"))
        })?;
        let permit = self.permit()?;
        let mut stopping = self.0.registry.stop_receiver();
        self.0
            .registry
            .ensure_running()
            .map_err(|error| ModelError::unavailable(error.to_string()))?;
        let resolved = tokio::select! {
            biased;
            _ = stopping.changed() => return Err(ModelError::unavailable(crate::shutdown::ServerStopping.to_string())),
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
                ModelError::unavailable(format!("resolve Hub model '{}': {error:#}", request.id()))
            } else {
                ModelError::invalid_request(format!(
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
                    ModelError::invalid_request(format!("augment cached GGUF artifacts: {error:#}"))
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
                    ModelError::too_many_requests(format!("admit model download: {error:#}"))
                } else {
                    ModelError::invalid_request(format!("admit model download: {error:#}"))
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
                    return Err(ModelError::conflict(format!(
                        "model download registration rejected: {rejected:#}; the unregistered stage was cancelled and its quota refunded; release active cache owners and retry"
                    )));
                }
                Ok(Err(failure)) => {
                    return Err(ModelError::conflict(format!(
                        "model download registration rejected: {rejected:#}; stage cleanup failed: {:#}; the durable stage and quota are retained for recovery; repair cache permissions and restart before retrying",
                        failure.cause
                    )));
                }
                Err(error) => {
                    return Err(ModelError::conflict(format!(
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
    ) -> Result<(), ModelError> {
        if self.0.registry.is_stopping() {
            *state = JobState::Incomplete {
                transfer,
                error: None,
            };
            return Err(ModelError::unavailable(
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
        self.change(job.request.id(), ModelChange::Downloading);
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
                                    manager.change(job.request.id(), ModelChange::DownloadFinished);
                                    manager.catalog_changed();
                                    drop(_permit);
                                    return;
                                }
                                Err(failure) => {
                                    tracing::error!(model=job.request.id(),error=%failure,"published model could not be registered; restart to recover the committed cache entry");
                                    *lock(&job.state)=JobState::RecoveryRequired("cache publication committed but registration failed; restart the server to recover the published entry".into());
                                    manager.change(job.request.id(), ModelChange::DownloadFailed(format!("{failure:#}")));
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
                            manager.change(job.request.id(), ModelChange::DownloadFailed(message));
                            drop(_permit);
                            return;
                        }
                        Ok(Err(failure)) => TransferOutcome::Failed(failure),
                        Err(error) => {
                            tracing::error!(model=job.request.id(),%error,"publication task stopped; restart to recover the durable cache record");
                            *lock(&job.state)=JobState::RecoveryRequired("publication task stopped; restart to recover the durable cache record".into());
                            manager.change(job.request.id(), ModelChange::DownloadFailed("publication task stopped; restart to recover the durable cache record".to_owned()));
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
                    manager.change(job.request.id(), ModelChange::Paused);
                }
                TransferOutcome::Failed(failure) => {
                    let message = format!("{:#}", failure.cause);
                    *lock(&job.state) = JobState::Incomplete {
                        transfer: failure.transfer,
                        error: Some(message.clone()),
                    };
                    manager.change(job.request.id(), ModelChange::DownloadFailed(message));
                }
                TransferOutcome::Complete(_) => unreachable!("publication handled above"),
            }
            manager.change(job.request.id(), ModelChange::Incomplete);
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
    pub fn request_shutdown(&self) -> anyhow::Result<()> {
        self.0.permits.close();
        for job in self.0.registry.transfers()? {
            if let JobState::Running { pause, .. } = &*lock(&job.state) {
                pause.send_replace(true);
            }
        }
        Ok(())
    }
    pub async fn finish_shutdown(&self) -> anyhow::Result<()> {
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

    pub async fn pause(&self, id: &str) -> Result<bool, ModelError> {
        let id = self.0.registry.managed_operation_id(id).map_err(internal)?;
        let guard = self.operation(&id).await;
        let _held = guard.lock().await;
        self.pause_inner(&id).await
    }
    async fn pause_inner(&self, id: &str) -> Result<bool, ModelError> {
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
                    return Err(ModelError::conflict(
                        "model download is changing state; refresh and retry",
                    ));
                }
                JobState::Removed => return Ok(false),
                JobState::RecoveryRequired(message) => {
                    return Err(ModelError::conflict(message.clone()));
                }
            }
        };
        if let Some(mut done) = wait {
            done.wait_for(|finished|*finished).await.map_err(|_|ModelError::internal("download worker stopped unexpectedly; restart to recover its persisted transfer"))?;
        }
        self.has_transfer(id)
    }
    pub async fn delete_sidecar(
        &self,
        id: &str,
        kind: crate::model_hub::SidecarKind,
    ) -> Result<(), ModelError> {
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
                    ModelError::conflict(format!("delete shared GGUF sidecar: {error:#}"))
                })?;
            manager.catalog_changed();
            Ok(())
        })
        .await
        .map_err(|e| internal(format!("sidecar deletion task stopped: {e}")))?
    }
    pub async fn delete(&self, id: &str) -> Result<(), ModelError> {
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
    async fn delete_inner(&self, id: &str) -> Result<(), ModelError> {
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
                    return Err(ModelError::conflict(
                        "download changed state during deletion; refresh /models and retry",
                    ));
                }
            }
        }
        if cancelled_transfer && self.0.registry.is_remote_preset(id).map_err(internal)? {
            self.change(id, ModelChange::Unloaded);
            self.catalog_changed();
            return Ok(());
        }
        self.0
            .registry
            .remove_cached(self.0.cache.clone(), id.into())
            .await
            .map_err(|error| ModelError::conflict(format!("delete model '{id}': {error:#}")))?;
        self.change(id, ModelChange::Removed);
        self.catalog_changed();
        Ok(())
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn into_test_hub(self, hub: HubClient) -> Self {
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
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_test_hub(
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
    pub fn request(&self) -> &HubModel {
        &self.request
    }
    pub fn is_executable(&self) -> bool {
        self.plan.is_executable()
    }
    pub fn artifacts(&self) -> Option<&crate::model_hub::GgufArtifacts> {
        self.plan.artifacts()
    }
    pub fn conflicts_with_files(
        &self,
        plan: &crate::model_hub::DownloadPlan,
        names: &std::collections::BTreeSet<String>,
    ) -> bool {
        self.plan.same_source(plan) && self.plan.files().any(|(name, _)| names.contains(name))
    }
    pub fn id(&self) -> &str {
        self.request.id()
    }
    pub fn snapshot(&self) -> TransferSnapshot {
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

#[cfg(any(test, feature = "test-support"))]
impl ModelManager {
    pub fn cache_for_test(&self) -> ModelCache {
        self.0.cache.clone()
    }
    pub fn transfer_completions_for_test(&self) -> Vec<watch::Receiver<bool>> {
        lock(&self.0.transfer_completions).clone()
    }
}
