use onnx_genai_engine::response_template;
use std::{
    collections::HashMap,
    fmt,
    path::PathBuf,
    sync::{
        Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::Context;
use onnx_genai_engine::FimConfig;
use onnx_genai_engine::{
    GenerateOptions, GeneratePrompt, GenerateRequest, multimodal::MultimodalSpecs,
};
use onnx_genai_metadata::GenerationDefaults;
use onnx_genai_model_io::{ChatTemplate, Tokenizer};

use crate::{
    driver::EngineDriver,
    image_generation::ImagePipelineSpec,
    models_config::ModelSpec,
    state::{ServerConfig, ServerMemoryAuthorities, build_handle_with_authorities},
    tool_protocol::ToolProtocol,
};

/// Policy used to choose which loaded model to evict when the loaded-model cap is
/// exceeded.  Only least-recently-used is implemented today; the enum exists so
/// future policies can be added without changing call sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EvictionPolicy {
    /// Evict the loaded model with the smallest `last_request_at`.
    #[default]
    Lru,
}

/// All per-model state bundled together.
///
/// Wrapped in `Arc` inside `ModelRegistry` so that route handlers can hold a
/// cheap clone of the pointer while the registry itself is also cheaply cloned
/// by Axum's `State` extractor.
pub(crate) struct ModelHandle {
    pub(crate) id: String,
    /// Source admitted for this loaded incarnation, independent of its alias.
    pub(crate) model_path: Arc<std::path::Path>,
    pub(crate) output_constraint: Option<crate::OutputConstraintDefault>,
    pub(crate) engine: EngineDriver,
    pub(crate) tokenizer: Arc<Tokenizer>,
    pub(crate) chat_template: Option<Arc<ChatTemplate>>,
    /// The exact declared tool protocol, resolved at package admission.  The
    /// adapter itself remains server-owned.
    pub(crate) tool_protocol: Option<ToolProtocol>,
    /// Retained solely to make an absent declaration actionable at request
    /// admission; it is not used to rediscover or guess a protocol.
    pub(crate) tool_protocol_metadata_path: Option<PathBuf>,
    pub(crate) model_max_context: Option<usize>,
    /// The model author's declared generation defaults (`do_sample`,
    /// `temperature`, `top_p`, `top_k`), or `None` when the package declares
    /// none or is a pipeline (whose sampling is governed by its plan, not a
    /// single decoder's `search` block). Resolved into every request's
    /// `GenerateOptions` so a model that ships `do_sample: true` samples by
    /// default instead of being forced greedy, matching the CLI.
    pub(crate) generation_defaults: Option<GenerationDefaults>,
    pub(crate) fim_config: Option<FimConfig>,
    /// Declared image/audio input contracts, or `None` for a single decoder
    /// graph. Shared with the CLI so both front ends admit the same inputs.
    pub(crate) multimodal: Option<MultimodalSpecs>,
    pub(crate) speech: Option<crate::speech::SpeechCapability>,
    pub(crate) image_pipeline: Option<ImagePipelineSpec>,
    pub(crate) world_model: Option<crate::world_model::WorldModelSpec>,
    pub(crate) response_template: Option<Arc<response_template::ResponseTemplate>>,
    /// Epoch-millisecond timestamp of the last call to `ModelRegistry::resolve`.
    /// Initialised to construction time; updated on every resolve for LRU eviction.
    pub(crate) last_request_at: AtomicU64,
    /// Set only after a warmup generation completes successfully.
    warmed: AtomicBool,
    warmup_lock: std::sync::Mutex<()>,
    /// Last: the admitted source/cache outlives every serving consumer.
    pub(crate) prepared_model: Option<Arc<onnx_genai_engine::PreparedModel>>,
}

/// Everything needed to construct a [`ModelHandle`].
///
/// A struct rather than a long positional argument list: the fields are mostly
/// optional and same-typed, so positional construction was easy to get wrong.
pub(crate) struct ModelHandleParts {
    pub(crate) id: String,
    pub(crate) model_path: Arc<std::path::Path>,
    pub(crate) engine: EngineDriver,
    pub(crate) tokenizer: Arc<Tokenizer>,
    pub(crate) chat_template: Option<Arc<ChatTemplate>>,
    pub(crate) response_template: Option<Arc<response_template::ResponseTemplate>>,
    pub(crate) tool_protocol: Option<ToolProtocol>,
    pub(crate) tool_protocol_metadata_path: Option<PathBuf>,
    pub(crate) model_max_context: Option<usize>,
    pub(crate) generation_defaults: Option<GenerationDefaults>,
    pub(crate) fim_config: Option<FimConfig>,
    pub(crate) multimodal: Option<MultimodalSpecs>,
    pub(crate) speech: Option<crate::speech::SpeechCapability>,
    pub(crate) image_pipeline: Option<ImagePipelineSpec>,
    pub(crate) world_model: Option<crate::world_model::WorldModelSpec>,
}

impl ModelHandle {
    pub(crate) fn new(parts: ModelHandleParts) -> Self {
        let ModelHandleParts {
            id,
            model_path,
            mut engine,
            tokenizer,
            chat_template,
            response_template,
            tool_protocol,
            tool_protocol_metadata_path,
            model_max_context,
            generation_defaults,
            fim_config,
            multimodal,
            speech,
            image_pipeline,
            world_model,
        } = parts;
        // The only place a routable model gets its id, so it is also the only
        // place the engine learns which model's sessions it owns. Everything
        // that keys a session or a lease reads it back off the driver, which is
        // why the two can never disagree.
        engine.bind_model(&id);
        Self {
            id,
            model_path,
            output_constraint: None,
            prepared_model: None,
            engine,
            tokenizer,
            chat_template,
            tool_protocol,
            tool_protocol_metadata_path,
            model_max_context,
            generation_defaults,
            fim_config,
            multimodal,
            speech,
            image_pipeline,
            world_model,
            response_template,
            last_request_at: AtomicU64::new(now_millis()),
            warmed: AtomicBool::new(false),
            warmup_lock: std::sync::Mutex::new(()),
        }
    }

    /// Stop this model's engine worker and wait for it to exit.
    ///
    /// **Blocking.** The engine is thread-affine: its ORT sessions, KV pages,
    /// and device allocations are destroyed on the worker thread that created
    /// them, and this is the call that makes that destruction ordered with
    /// respect to the caller instead of merely eventual.
    fn shutdown(&self) {
        self.engine.shutdown();
    }

    /// Run one deterministic generation matching the loaded model's output
    /// contract to initialize lazy runtime allocations.
    fn warmup(&self) -> anyhow::Result<Duration> {
        if self.warmed.load(Ordering::Acquire) {
            return Ok(Duration::ZERO);
        }
        let _guard = self
            .warmup_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("model warmup lock poisoned"))?;
        if self.warmed.load(Ordering::Acquire) {
            return Ok(Duration::ZERO);
        }
        let started = Instant::now();
        if let Some(image_pipeline) = &self.image_pipeline {
            let request = image_pipeline.warmup_request(&self.tokenizer, self.model_max_context)?;
            self.engine.warmup_image(request)?;
        } else {
            let prompt = self
                .tokenizer
                .encode("warmup")
                .context("failed to tokenize warmup prompt")?;
            self.engine.warmup(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(prompt),
                options: GenerateOptions {
                    max_new_tokens: 1,
                    max_context: self.model_max_context,
                    ..GenerateOptions::default()
                },
            })?;
        }
        self.warmed.store(true, Ordering::Release);
        Ok(started.elapsed())
    }
}

/// Current registry authority, not a constructor progress journal or backing-release claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModelLifecycle {
    Unloaded,
    Loading,
    Loaded,
}
impl ModelLifecycle {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Unloaded => "unloaded",
            Self::Loading => "loading",
            Self::Loaded => "loaded",
        }
    }
}
/// An effective registry removal/cancellation; pending constructors retain their completion owners.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnloadOutcome {
    RemovedReady,
    CancelledPreparing,
}

/// Loaded/available status for a single model, returned by the admin listing.
#[derive(Debug, Clone)]
pub(crate) struct ModelStatus {
    pub(crate) id: String,
    pub(crate) lifecycle: ModelLifecycle,
    pub(crate) executable: bool,
    pub(crate) cached: bool,
    pub(crate) artifacts: Option<crate::model_hub::GgufArtifacts>,
    pub(crate) transfer: Option<crate::model_management::TransferSnapshot>,
    pub(crate) is_default: bool,
    /// `last_request_at` (epoch millis) if the model is currently loaded.
    pub(crate) last_request_at: Option<u64>,
}

/// A configured path never grants managed-cache deletion authority.
#[derive(Clone)]
enum Registration {
    Configured(ModelSpec),
    Preset {
        spec: ModelSpec,
        package: Option<Arc<crate::model_cache::PublishedPackage>>,
        // Preserve a cached source shadowed by an operator's router preset.
        cached_source: Option<Arc<crate::model_cache::PublishedPackage>>,
        deduplicate: bool,
    },
    RemotePreset {
        source: Arc<RemotePresetSource>,
        publication: RemotePublication,
        cached_source: Option<Arc<crate::model_cache::PublishedPackage>>,
    },
    Cached(Arc<crate::model_cache::PublishedPackage>),
    Transfer(Arc<crate::model_management::TransferJob>),
}

/// A router declaration is not an executable package or an admitted transfer.
/// Only the registry creates this reservation; the manager validates it against
/// the still-registered declaration before starting a download.
pub(crate) struct RemotePresetSource {
    id: String,
    request: crate::model_hub::HubModel,
    runtime: crate::ModelPresetRuntime,
    deduplicate: bool,
}
impl RemotePresetSource {
    pub(crate) fn request(&self) -> &crate::model_hub::HubModel {
        &self.request
    }
}
#[derive(Clone)]
enum RemotePublication {
    Pending,
    Transfer(Arc<crate::model_management::TransferJob>),
    Published(Arc<crate::model_cache::PublishedPackage>),
}

impl Registration {
    fn pins_managed_files(
        &self,
        plan: &crate::model_hub::DownloadPlan,
        names: &std::collections::BTreeSet<String>,
    ) -> bool {
        let shares = |package: &Arc<crate::model_cache::PublishedPackage>| {
            package.plan().same_source(plan)
                && package.plan().files().any(|(name, _)| names.contains(name))
        };
        match self {
            Self::Preset {
                package,
                cached_source,
                ..
            } => package.as_ref().is_some_and(shares) || cached_source.as_ref().is_some_and(shares),
            Self::RemotePreset {
                publication,
                cached_source,
                ..
            } => {
                matches!(publication, RemotePublication::Published(package) if shares(package))
                    || cached_source.as_ref().is_some_and(shares)
            }
            _ => false,
        }
    }
    fn spec(&self) -> anyhow::Result<ModelSpec> {
        match self {
            Self::Configured(spec) | Self::Preset { spec, .. } => Ok(spec.clone()),
            Self::Cached(package) => package.executable_spec(),
            Self::RemotePreset {
                source,
                publication: RemotePublication::Published(package),
                ..
            } => {
                let mut spec = package.executable_spec()?;
                spec.id = source.id.clone();
                spec.warmup = source.runtime.warmup;
                spec.preset = Some(source.runtime.clone());
                Ok(spec)
            }
            Self::RemotePreset { source, .. } => Err(anyhow::Error::new(
                crate::routes::ApiError::unavailable(format!(
                    "remote preset '{}' is unresolved or was cancelled while loading; retry /models/load or inference to resolve its managed source",
                    source.id
                )),
            )),
            Self::Transfer(job) => Err(ModelDownloadPending {
                model: job.id().into(),
            }
            .into()),
        }
    }
    fn package(&self) -> Option<Arc<crate::model_cache::PublishedPackage>> {
        match self {
            Self::Configured(_) | Self::Transfer(_) => None,
            Self::Cached(package)
            | Self::Preset {
                package: Some(package),
                ..
            } => Some(Arc::clone(package)),
            Self::Preset { package: None, .. } => None,
            Self::RemotePreset {
                publication: RemotePublication::Published(package),
                ..
            } => Some(Arc::clone(package)),
            Self::RemotePreset { .. } => None,
        }
    }
}
#[derive(Debug, thiserror::Error)]
#[error(
    "model '{model}' has an incomplete download; wait for completion or POST /models to resume it before inference"
)]
pub(crate) struct ModelDownloadPending {
    model: String,
}
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct ModelLoadObserver(
    pub(crate) Arc<dyn Fn(onnx_genai_engine::ModelLoadPhase) + Send + Sync>,
);
#[cfg(test)]
impl std::fmt::Debug for ModelLoadObserver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ModelLoadObserver")
    }
}

/// Mutation cannot forget to invalidate an in-progress model construction.
/// Only immutable map access dereferences; every writable operation cancels
/// the previous ticket before changing or borrowing its registration.
#[derive(Default)]
struct Registrations {
    entries: HashMap<String, Registration>,
    loading: HashMap<String, onnx_genai_engine::ModelLoadControl>,
}
impl std::ops::Deref for Registrations {
    type Target = HashMap<String, Registration>;
    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}
impl Registrations {
    fn cancel_load(&mut self, id: &str) -> bool {
        if let Some(control) = self.loading.remove(id) {
            control.cancel();
            true
        } else {
            false
        }
    }
    fn insert(&mut self, id: String, value: Registration) -> Option<Registration> {
        self.cancel_load(&id);
        self.entries.insert(id, value)
    }
    fn remove(&mut self, id: &str) -> Option<Registration> {
        self.cancel_load(id);
        self.entries.remove(id)
    }
    fn get_mut(&mut self, id: &str) -> Option<&mut Registration> {
        self.cancel_load(id);
        self.entries.get_mut(id)
    }
    fn begin_load(
        &mut self,
        id: &str,
        control: onnx_genai_engine::ModelLoadControl,
    ) -> anyhow::Result<onnx_genai_engine::ModelLoadControl> {
        anyhow::ensure!(
            self.entries.contains_key(id),
            "model '{id}' registration was removed before preparation; register its source and retry"
        );
        self.cancel_load(id);
        self.loading.insert(id.into(), control.clone());
        Ok(control)
    }
    fn finish_load(
        &mut self,
        id: &str,
        control: &onnx_genai_engine::ModelLoadControl,
    ) -> anyhow::Result<()> {
        control.check(onnx_genai_engine::ModelLoadPhase::RegistryPublication)?;
        anyhow::ensure!(
            self.loading
                .get(id)
                .is_some_and(|current| current.is_same_load(control))
                && self.entries.contains_key(id),
            "model '{id}' source registration changed during construction; the unregistered candidate was not published, retry against the current source"
        );
        self.loading.remove(id);
        Ok(())
    }
}
// A concrete constructor supervisor remains owned until its actual blocking
// initialization and rejected candidate teardown have completed.
struct LoadOperation {
    control: onnx_genai_engine::ModelLoadControl,
    done: tokio::sync::watch::Receiver<bool>,
}
/// Dropping an async load waiter is an explicit cancellation policy. The
/// blocking constructor retains the same ticket and observes its checkpoints.
struct LoadWaiter {
    control: onnx_genai_engine::ModelLoadControl,
    published: bool,
}
impl Drop for LoadWaiter {
    fn drop(&mut self) {
        if !self.published {
            self.control.cancel();
        }
    }
}

/// Cold rollback owns exactly the original ticket, never a replacement load or ready handle.
struct LoadAttemptGuard {
    inner: Arc<RwLock<RegistryInner>>,
    id: String,
    control: onnx_genai_engine::ModelLoadControl,
    published: bool,
}
impl Drop for LoadAttemptGuard {
    fn drop(&mut self) {
        if self.published {
            return;
        }
        self.control.cancel();
        let mut inner = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        if inner
            .available
            .loading
            .get(&self.id)
            .is_some_and(|current| current.is_same_load(&self.control))
        {
            inner.available.loading.remove(&self.id);
        }
    }
}

/// Mutable interior of the registry, guarded by a single `RwLock`.
struct RegistryInner {
    startup_defaults: Option<crate::ModelPresetRuntime>,
    source_defaults: crate::startup_source::SourceOverrides,
    cached_defaults: HashMap<String, crate::ModelPresetRuntime>,
    /// Currently loaded models, keyed by id.
    models: HashMap<String, Arc<ModelHandle>>,
    retired: Vec<crate::worker::WorkerExitWitness>,
    /// Loaded ids in insertion order (first load wins for each id).
    order: Vec<String>,
    /// Id of the default model.  Set once at construction and never overwritten,
    /// even if the model is later unloaded (it is lazily reloaded on demand).
    default_id: Option<String>,
    /// Every configured spec, whether currently loaded or not.  Populated fully
    /// at startup so that lazy / unloaded models can be (re)loaded on demand.
    available: Registrations,
}

#[derive(Debug)]
pub(crate) struct RegistryError;

impl fmt::Display for RegistryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("registry lock poisoned")
    }
}

impl std::error::Error for RegistryError {}

#[derive(Debug)]
pub(crate) enum WarmupError {
    Registry(RegistryError),
    NotLoaded,
    Failed(anyhow::Error),
}

impl fmt::Display for WarmupError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Registry(error) => error.fmt(formatter),
            Self::NotLoaded => formatter.write_str("model is not loaded"),
            Self::Failed(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for WarmupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Registry(error) => Some(error),
            Self::NotLoaded => None,
            Self::Failed(error) => error.source(),
        }
    }
}

/// Registry of models, providing runtime load / unload / lazy-load with LRU
/// eviction.
///
/// The registry is a cheaply-cloneable shared handle: cloning it clones a few
/// `Arc`s, so `AppState` (and therefore every Axum request) shares one registry.
/// All mutable state lives behind `Arc<RwLock<RegistryInner>>`.
///
/// **Locking discipline:** model preparation and the wait for worker readiness
/// happen outside the lock. Lazy loading waits from `tokio::task::spawn_blocking`,
/// while `Engine::from_dir` itself runs on the new owner worker. The `RwLock` is
/// held only for short synchronous map mutations and never across an `.await`.
#[derive(Clone)]
pub(crate) struct ModelRegistry {
    load_operations: Arc<std::sync::Mutex<Vec<LoadOperation>>>,
    stopping: tokio::sync::watch::Sender<bool>,
    inner: Arc<RwLock<RegistryInner>>,
    /// Server configuration needed to (re)build handles at runtime: engine
    /// config, queue depth, the loaded-model cap and the eviction policy.
    config: Arc<ServerConfig>,
    /// Per-id load guards, ensuring two concurrent requests for the same lazy id
    /// build the model only once; the second waiter observes the first result.
    load_locks: Arc<tokio::sync::Mutex<HashMap<String, std::sync::Weak<tokio::sync::Mutex<()>>>>>,
    policy_lock: Arc<tokio::sync::RwLock<()>>,
    authority_provider: Arc<ServerMemoryAuthorities>,
    manager: Arc<std::sync::Mutex<Option<crate::model_management::WeakModelManager>>>,
}

fn package_satisfies_remote(
    package: &crate::model_cache::PublishedPackage,
    request: &crate::model_hub::HubModel,
) -> bool {
    package.plan().covers_request(request)
        || (package.plan().is_executable()
            && package.request().revision_identity() == request.revision_identity())
}

fn transfer_for_registration<'a>(
    registration: &'a Registration,
    inner: &'a RegistryInner,
) -> Option<&'a Arc<crate::model_management::TransferJob>> {
    match registration {
        Registration::Transfer(job)
        | Registration::RemotePreset {
            publication: RemotePublication::Transfer(job),
            ..
        } => Some(job),
        Registration::RemotePreset {
            source,
            publication: RemotePublication::Pending,
            ..
        } => match inner.available.get(source.request.id()) {
            Some(
                Registration::Transfer(job)
                | Registration::RemotePreset {
                    publication: RemotePublication::Transfer(job),
                    ..
                },
            ) => Some(job),
            _ => None,
        },
        _ => None,
    }
}

fn remote_download_authorized(
    inner: &RegistryInner,
    request: &crate::model_hub::HubModel,
    reservation: Option<&Arc<RemotePresetSource>>,
) -> bool {
    let Some(reservation) = reservation else {
        return false;
    };
    reservation.request == *request
        && matches!(inner.available.get(&reservation.id), Some(Registration::RemotePreset { source, .. }) if Arc::ptr_eq(source, reservation))
        && matches!(inner.available.get(request.id()), Some(Registration::RemotePreset { source, .. }) if source.request == *request)
}

impl ModelRegistry {
    pub(crate) fn bind_model_manager(
        &self,
        manager: crate::model_management::WeakModelManager,
    ) -> anyhow::Result<()> {
        *self.manager.lock().map_err(|_| {
            anyhow::anyhow!("model manager binding lock is poisoned; restart the server")
        })? = Some(manager);
        Ok(())
    }

    pub(crate) fn is_remote_preset(&self, id: &str) -> Result<bool, RegistryError> {
        Ok(matches!(
            self.read()?.available.get(id),
            Some(Registration::RemotePreset { .. })
        ))
    }
    pub(crate) fn managed_operation_id(&self, id: &str) -> Result<String, RegistryError> {
        let inner = self.read()?;
        Ok(inner
            .available
            .get(id)
            .and_then(|registration| transfer_for_registration(registration, &inner))
            .map_or_else(|| id.to_owned(), |job| job.id().to_owned()))
    }

    pub(crate) fn authorizes_remote_download(
        &self,
        request: &crate::model_hub::HubModel,
        reservation: Option<&Arc<RemotePresetSource>>,
    ) -> Result<bool, RegistryError> {
        let inner = self.read()?;
        Ok(remote_download_authorized(&inner, request, reservation))
    }

    pub(crate) fn register_remote_preset(
        &self,
        id: String,
        request: crate::model_hub::HubModel,
        runtime: crate::ModelPresetRuntime,
        deduplicate: bool,
    ) -> anyhow::Result<()> {
        let source = Arc::new(RemotePresetSource {
            id: id.clone(),
            request,
            runtime,
            deduplicate,
        });
        let mut inner = self.write()?;
        let (mut publication, cached_source) = match inner.available.get(&id) {
            Some(Registration::RemotePreset {
                source: current, ..
            }) if current.request == source.request
                && current.runtime == source.runtime
                && current.deduplicate == source.deduplicate =>
            {
                return Ok(());
            }
            None => (RemotePublication::Pending, None),
            Some(Registration::Cached(package)) => {
                let publication = if package_satisfies_remote(package, &source.request) {
                    RemotePublication::Published(Arc::clone(package))
                } else {
                    RemotePublication::Pending
                };
                (publication, Some(Arc::clone(package)))
            }
            Some(Registration::Transfer(job)) if job.request() == &source.request => {
                (RemotePublication::Transfer(Arc::clone(job)), None)
            }
            _ => anyhow::bail!(
                "remote preset id '{id}' conflicts with another configured source or a different incomplete transfer; choose a distinct section name or cancel the conflicting transfer"
            ),
        };
        if matches!(publication, RemotePublication::Pending)
            && let Some(Registration::Cached(package)) = inner.available.get(source.request.id())
            && package_satisfies_remote(package, &source.request)
        {
            publication = RemotePublication::Published(Arc::clone(package));
        }
        if inner.default_id.is_none()
            || (source.deduplicate && inner.default_id.as_deref() == Some(source.request.id()))
        {
            inner.default_id = Some(id.clone());
        }
        inner.available.insert(
            id,
            Registration::RemotePreset {
                source,
                publication,
                cached_source,
            },
        );
        Ok(())
    }

    async fn resolve_remote_before_load(&self, id: &str) -> anyhow::Result<()> {
        let source = match self.registration_for(id)? {
            Some(Registration::RemotePreset {
                publication: RemotePublication::Published(_),
                ..
            }) => return Ok(()),
            Some(Registration::RemotePreset { source, .. }) => source,
            _ => return Ok(()),
        };
        let manager = self.manager.lock().map_err(|_| anyhow::anyhow!("model manager binding lock is poisoned; restart the server"))?.as_ref().and_then(|manager| manager.upgrade()).ok_or_else(|| anyhow::anyhow!("remote preset '{id}' needs a live managed downloader; configure --model-cache-dir and restart"))?;
        // Publication takes the source id's load_guard. Do not hold any load
        // guard or registry lock while waiting for metadata, quota or HTTP.
        let package = manager
            .download_for_preset(Arc::clone(&source))
            .await
            .with_context(|| format!("resolve remote preset '{id}' before loading"))?;
        self.publish_remote_preset_source(id, &source, package)
    }

    fn publish_remote_preset_source(
        &self,
        id: &str,
        source: &Arc<RemotePresetSource>,
        package: Arc<crate::model_cache::PublishedPackage>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            package_satisfies_remote(&package, &source.request),
            "remote preset '{id}' resolved a different immutable source selection; keep its original source or delete the conflicting cache entry"
        );
        let mut inner = self.write()?;
        // Concurrent resolvers may finish after the first caller has started
        // construction. Publication of this unchanged declaration is idempotent;
        // do not take a mutable registration borrow that cancels its load ticket.
        match inner.available.get(id) {
            Some(Registration::RemotePreset {
                source: current,
                publication,
                ..
            }) if Arc::ptr_eq(current, source) => {
                if matches!(publication, RemotePublication::Published(_)) {
                    return Ok(());
                }
            }
            _ => anyhow::bail!(
                "remote preset '{id}' changed while its download completed; retry against the current catalog"
            ),
        }
        let Some(Registration::RemotePreset {
            publication,
            cached_source,
            ..
        }) = inner.available.get_mut(id)
        else {
            anyhow::bail!(
                "remote preset '{id}' changed while its download completed; retry against the current catalog"
            )
        };
        if package.id() == id {
            *cached_source = Some(Arc::clone(&package));
        }
        *publication = RemotePublication::Published(package);
        Ok(())
    }

    pub(crate) fn aggregate_growth_metrics(
        &self,
    ) -> anyhow::Result<Option<onnx_genai_engine::MappedGrowthMetrics>> {
        self.authority_provider.aggregate_growth_metrics()
    }

    fn config_for_load(&self) -> anyhow::Result<ServerConfig> {
        let mut config = (*self.config).clone();
        config.engine_config.limits.vram_limit = self.authority_provider.configured_limit()?;
        Ok(config)
    }

    /// Reconfigure the process-wide device policy and every loaded engine.
    ///
    /// The server exposes one unqualified VRAM flag, so this applies to all
    /// device compatibility domains. A failed shrink is rejected by the
    /// provider before either current ledgers or future-load policy changes.
    pub(crate) async fn set_vram_limit(
        &self,
        limit: onnx_genai_engine::ResourceLimit,
    ) -> anyhow::Result<Option<onnx_genai_engine::GovernorSnapshot>> {
        let _policy = self.policy_lock.write().await;
        if !self.config.engine_config.allow_runtime_override {
            return Err(onnx_genai_engine::EngineGovernorError::RuntimeOverrideDisabled.into());
        }
        let old_limit = self.authority_provider.configured_limit()?;
        let handles = self.read()?.models.values().cloned().collect::<Vec<_>>();
        if handles.is_empty() {
            self.authority_provider.reconfigure_limit(limit)?;
            return Ok(None);
        }
        // Drain and hold every admission permit so no request can consume
        // newly exposed headroom between provider commit and per-engine commit.
        let mut admission_guards = Vec::with_capacity(handles.len());
        for handle in &handles {
            admission_guards.push(
                Arc::clone(&handle.engine.generation_capacity)
                    .acquire_many_owned(handle.engine.generation_capacity_size)
                    .await
                    .map_err(|_| anyhow::anyhow!("engine admission semaphore closed"))?,
            );
        }
        self.authority_provider.reconfigure_limit(limit)?;
        let mut latest = None;
        let mut updated = Vec::new();
        for handle in handles {
            match handle.engine.set_vram_limit(limit).await {
                Ok(Ok(snapshot)) => {
                    latest = Some(snapshot);
                    updated.push(handle);
                }
                Ok(Err(error)) => {
                    let _ = self.authority_provider.reconfigure_limit(old_limit);
                    for updated_handle in updated {
                        let _ = updated_handle.engine.set_vram_limit(old_limit).await;
                    }
                    return Err(error.into());
                }
                Err(error) => {
                    let _ = self.authority_provider.reconfigure_limit(old_limit);
                    for updated_handle in updated {
                        let _ = updated_handle.engine.set_vram_limit(old_limit).await;
                    }
                    return Err(error);
                }
            }
        }
        Ok(latest)
    }

    pub(crate) async fn aggregate_resource_snapshot(
        &self,
    ) -> anyhow::Result<Option<onnx_genai_engine::GovernorSnapshot>> {
        let handle = self.read()?.models.values().next().cloned();
        let Some(handle) = handle else {
            return Ok(None);
        };
        let mut snapshot = handle.engine.resource_snapshot().await?;
        if let Some((used, limit, headroom)) = self.authority_provider.aggregate_vram()? {
            snapshot.vram.used = used;
            snapshot.vram.limit = limit;
            snapshot.vram.headroom = headroom;
            // Keep `resolved_limits.vram_bytes` honest: it is the resolved device
            // (VRAM) capacity limit, which stays `None` when the device capacity
            // could not be measured (#947). The aggregate authority ceiling on a
            // device-less box is a host-RAM-derived advisory bound (surfaced via
            // `vram.limit`), not a measured VRAM capacity, so do not relabel it
            // as one. Only refresh it when a real device capacity was resolved.
            if snapshot.resolved_limits.vram_bytes.is_some() {
                snapshot.resolved_limits.vram_bytes = Some(limit);
            }
        }
        Ok(Some(snapshot))
    }

    pub(crate) fn any_loaded(&self) -> Result<Option<Arc<ModelHandle>>, RegistryError> {
        Ok(self.read()?.models.values().next().cloned())
    }

    pub(crate) fn memory_strategy_plans(
        &self,
    ) -> Result<Vec<(String, Arc<onnx_genai_engine::MemoryStrategyPlan>)>, RegistryError> {
        Ok(self
            .read()?
            .models
            .iter()
            .map(|(id, handle)| (id.clone(), handle.engine.memory_strategy_plan()))
            .collect())
    }

    pub(crate) fn worker_statuses(
        &self,
    ) -> Result<Vec<(String, crate::driver::WorkerRuntimeStatus)>, RegistryError> {
        let inner = self.read()?;
        let mut model_ids = inner.models.keys().cloned().collect::<Vec<_>>();
        model_ids.sort();
        Ok(model_ids
            .into_iter()
            .flat_map(|model_id| {
                inner.models[&model_id]
                    .engine
                    .worker_statuses()
                    .into_iter()
                    .map(move |status| (model_id.clone(), status))
            })
            .collect())
    }

    /// Build a registry from a list of specs, loading the eager ones immediately.
    ///
    /// All specs (eager or not) are recorded in `available`.  Eager specs are also
    /// built and inserted into `models`; non-eager specs are left for lazy loading.
    /// The first spec in the list becomes the default model.
    ///
    /// This is a **blocking** constructor (it builds eager models synchronously)
    /// and is only called at startup.
    pub(crate) fn from_sources(
        specs: &[ModelSpec],
        cached: Vec<Arc<crate::model_cache::PublishedPackage>>,
        config: ServerConfig,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !specs.is_empty() || !cached.is_empty() || config.model_cache_dir.is_some(),
            "at least one model source is required; configure a model or enable a managed cache"
        );
        let mut available = HashMap::new();
        for spec in specs {
            available.insert(spec.id.clone(), Registration::Configured(spec.clone()));
        }
        for package in cached {
            anyhow::ensure!(
                !available.contains_key(package.id()),
                "cached model '{}' conflicts with an operator-configured model; choose a different configured id or a separate cache",
                package.id()
            );
            available.insert(package.id().into(), Registration::Cached(package));
        }
        let default_id = specs.first().map(|spec| spec.id.clone()).or_else(|| {
            available
                .iter()
                .filter(|(_, source)| match source {
                    Registration::Cached(package) => package.is_executable(),
                    _ => true,
                })
                .map(|(id, _)| id)
                .min()
                .cloned()
        });
        let inner = RegistryInner {
            startup_defaults: None,
            source_defaults: Default::default(),
            cached_defaults: HashMap::new(),
            models: HashMap::new(),
            retired: Vec::new(),
            order: Vec::new(),
            default_id,
            available: Registrations {
                entries: available,
                loading: HashMap::new(),
            },
        };
        let authority_provider = Arc::new(ServerMemoryAuthorities::new(
            config.engine_config.limits.vram_limit,
        ));
        let registry = Self {
            load_operations: Arc::new(std::sync::Mutex::new(Vec::new())),
            stopping: tokio::sync::watch::channel(false).0,
            inner: Arc::new(RwLock::new(inner)),
            config: Arc::new(config.clone()),
            load_locks: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            policy_lock: Arc::new(tokio::sync::RwLock::new(())),
            authority_provider,
            manager: Arc::new(std::sync::Mutex::new(None)),
        };
        for spec in specs.iter().filter(|s| s.eager) {
            tracing::info!(id = %spec.id, path = %spec.path.display(), "loading model");
            let handle = build_handle_with_authorities(
                spec,
                &config,
                Arc::clone(&registry.authority_provider),
            )
            .with_context(|| {
                format!(
                    "failed to load model '{}' from '{}'",
                    spec.id,
                    spec.path.display()
                )
            })?;
            registry.write()?.insert_loaded(Arc::new(handle));
            if spec.warmup {
                let warmup_registry = registry.clone();
                let warmup_id = spec.id.clone();
                std::thread::spawn(move || warmup_registry.warmup(&warmup_id))
                    .join()
                    .map_err(|_| anyhow::anyhow!("model warmup thread panicked"))?
                    .with_context(|| format!("failed to warm model '{}'", spec.id))?;
            }
        }
        Ok(registry)
    }

    /// Resolve an already-loaded handle by name, updating `last_request_at`.
    ///
    /// - **Empty / whitespace** — falls back to the default model.
    /// - **Non-empty** — looks up the exact id.
    ///
    /// Returns `None` if the target is not currently loaded (either unknown or a
    /// lazy/unloaded model).  Callers wanting lazy loading use
    /// `routes::resolve_model`, which falls through to [`ModelRegistry::load`].
    pub(crate) fn resolve(
        &self,
        requested: &str,
    ) -> Result<Option<Arc<ModelHandle>>, RegistryError> {
        let handle = self.lookup_loaded(requested)?;
        if let Some(handle) = &handle {
            handle
                .last_request_at
                .store(now_millis(), Ordering::Relaxed);
        }
        Ok(handle)
    }

    /// Inspect committed state without counting UI polling as an inference use
    /// for the eviction policy. Resolution and introspection share this lookup.
    pub(crate) fn lookup_loaded(
        &self,
        requested: &str,
    ) -> Result<Option<Arc<ModelHandle>>, RegistryError> {
        let inner = self.read()?;
        let id = if requested.trim().is_empty() {
            inner.default_id.as_deref()
        } else {
            Some(requested)
        };
        Ok(id.and_then(|id| inner.models.get(id)).cloned())
    }

    /// Llama discovery and live controls select a model when the catalogue is
    /// plural or its default has not loaded. Inspect under one read lock; never
    /// load a model or update its inference-use timestamp for discovery/control.
    pub(crate) fn is_router(&self) -> Result<bool, RegistryError> {
        let inner = self.read()?;
        Ok(inner.available.len() > 1
            || inner
                .default_id
                .as_ref()
                .is_none_or(|id| !inner.models.contains_key(id)))
    }

    pub(crate) fn set_startup_source_defaults(
        &self,
        defaults: crate::startup_source::SourceOverrides,
    ) -> anyhow::Result<()> {
        self.write()?.source_defaults = defaults;
        Ok(())
    }
    pub(crate) fn select_startup_default(&self, id: &str) -> anyhow::Result<()> {
        let mut inner = self.write()?;
        anyhow::ensure!(
            inner.available.contains_key(id),
            "startup default model '{id}' is absent; register the selected source before choosing its default"
        );
        inner.default_id = Some(id.to_owned());
        Ok(())
    }
    fn materialize_cached_source_policy(&self, id: &str) -> anyhow::Result<()> {
        let (package, defaults, runtime) = {
            let inner = self.read()?;
            if inner.source_defaults.is_empty() {
                return Ok(());
            }
            let Some(Registration::Cached(package)) = inner.available.get(id) else {
                return Ok(());
            };
            if package.plan().is_preset() {
                return Ok(());
            }
            (
                Arc::clone(package),
                inner.source_defaults.clone(),
                inner
                    .cached_defaults
                    .get(id)
                    .cloned()
                    .or_else(|| inner.startup_defaults.clone())
                    .unwrap_or_default(),
            )
        };
        let request = defaults.apply(package.request().clone())?;
        if request == *package.request()
            || (package.plan().is_executable() && request.file() == package.request().file())
            || (request.id() == package.id() && package.plan().covers_request(&request))
        {
            return Ok(());
        }
        self.register_remote_preset(id.to_owned(), request, runtime, false)
    }

    pub(crate) fn set_startup_defaults(
        &self,
        runtime: crate::ModelPresetRuntime,
    ) -> anyhow::Result<()> {
        self.write()?.startup_defaults = Some(runtime);
        Ok(())
    }
    pub(crate) fn set_cached_startup_defaults(
        &self,
        id: &str,
        runtime: crate::ModelPresetRuntime,
    ) -> anyhow::Result<()> {
        self.write()?.cached_defaults.insert(id.into(), runtime);
        Ok(())
    }

    /// Register an operator preset without losing the managed package owner.
    /// Cached source deletion remains blocked while any preset owns its assets.
    pub(crate) fn register_startup_preset(
        &self,
        spec: ModelSpec,
        package: Option<Arc<crate::model_cache::PublishedPackage>>,
        deduplicate: bool,
    ) -> anyhow::Result<()> {
        let mut inner = self.write()?;
        let cached_source = match inner.available.get(&spec.id) {
            Some(Registration::Cached(current)) => Some(Arc::clone(current)),
            None => None,
            _ => anyhow::bail!(
                "preset id '{}' conflicts with another configured source or transfer; choose a distinct section name",
                spec.id
            ),
        };
        let source_id = package.as_ref().map(|package| package.id().to_owned());
        if inner.default_id.is_none() || (deduplicate && inner.default_id == source_id) {
            inner.default_id = Some(spec.id.clone());
        }
        inner.available.insert(
            spec.id.clone(),
            Registration::Preset {
                spec,
                package,
                cached_source,
                deduplicate,
            },
        );
        Ok(())
    }

    /// Returns `true` if `id` is a configured model (loaded or not).
    pub(crate) fn contains_available(&self, id: &str) -> Result<bool, RegistryError> {
        Ok(self.read()?.available.contains_key(id))
    }

    pub(crate) fn cached_packages(
        &self,
    ) -> Result<Vec<Arc<crate::model_cache::PublishedPackage>>, RegistryError> {
        Ok(self
            .read()?
            .available
            .values()
            .filter_map(|source| match source {
                Registration::Cached(package) => Some(Arc::clone(package)),
                Registration::Preset {
                    cached_source: Some(package),
                    ..
                }
                | Registration::RemotePreset {
                    cached_source: Some(package),
                    ..
                } => Some(Arc::clone(package)),
                _ => None,
            })
            .collect())
    }
    pub(crate) fn cached_request(
        &self,
        id: &str,
    ) -> Result<Option<crate::model_hub::HubModel>, RegistryError> {
        Ok(match self.read()?.available.get(id) {
            Some(Registration::Cached(package)) => Some(package.request().clone()),
            Some(
                Registration::Preset {
                    cached_source: Some(package),
                    ..
                }
                | Registration::RemotePreset {
                    cached_source: Some(package),
                    ..
                },
            ) => Some(package.request().clone()),
            _ => None,
        })
    }
    /// Returns the ids of all currently loaded models in insertion order.
    #[cfg(test)]
    pub(crate) fn ids(&self) -> Result<Vec<String>, RegistryError> {
        Ok(self.read()?.order.clone())
    }

    /// Returns the id of the default model, or `None` if none is configured.
    pub(crate) fn default_id(&self) -> Result<Option<String>, RegistryError> {
        Ok(self.read()?.default_id.clone())
    }

    /// Snapshot of every configured model with its loaded/available status,
    /// ordered by configured id for determinism.
    /// Current authority for a single acknowledgement, using the same classifier as listings/SSE.
    pub(crate) fn lifecycle(&self, id: &str) -> Result<ModelLifecycle, RegistryError> {
        Ok(self.read()?.lifecycle(id))
    }

    pub(crate) fn statuses(&self) -> Result<Vec<ModelStatus>, RegistryError> {
        let inner = self.read()?;
        let default = inner.default_id.as_deref();
        let hidden: std::collections::HashSet<&str> = inner
            .available
            .values()
            .filter_map(|registration| match registration {
                Registration::Preset {
                    spec,
                    package: Some(package),
                    deduplicate: true,
                    ..
                } if spec.id != package.id() => Some(package.id()),
                Registration::RemotePreset {
                    source,
                    publication: RemotePublication::Published(package),
                    ..
                } if source.deduplicate && source.id != package.id() => Some(package.id()),
                _ => None,
            })
            .collect();
        let mut statuses: Vec<ModelStatus> = inner
            .available
            .keys()
            .filter(|id| !hidden.contains(id.as_str()))
            .map(|id| {
                let loaded = inner.models.get(id);
                let active_transfer = inner
                    .available
                    .get(id)
                    .and_then(|registration| transfer_for_registration(registration, &inner));
                ModelStatus {
                    id: id.clone(),
                    executable: match inner.available.get(id) {
                        Some(Registration::Configured(_) | Registration::Preset { .. }) => true,
                        Some(Registration::Cached(package)) => package.is_executable(),
                        Some(Registration::Transfer(job)) => job.is_executable(),
                        Some(Registration::RemotePreset {
                            publication: RemotePublication::Published(package),
                            ..
                        }) => package.is_executable(),
                        Some(Registration::RemotePreset { .. }) | None => false,
                    },
                    lifecycle: inner.lifecycle(id),
                    cached: matches!(inner.available.get(id), Some(Registration::Cached(_))),
                    artifacts: match inner.available.get(id) {
                        Some(
                            Registration::Cached(package)
                            | Registration::RemotePreset {
                                publication: RemotePublication::Published(package),
                                ..
                            },
                        ) => package.artifacts().cloned(),
                        Some(
                            Registration::Transfer(job)
                            | Registration::RemotePreset {
                                publication: RemotePublication::Transfer(job),
                                ..
                            },
                        ) => job.artifacts().cloned(),
                        _ => active_transfer.and_then(|job| job.artifacts().cloned()),
                    },
                    transfer: active_transfer.map(|job| job.snapshot()),
                    is_default: default == Some(id.as_str()),
                    last_request_at: loaded.map(|h| h.last_request_at.load(Ordering::Relaxed)),
                }
            })
            .collect();
        statuses.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(statuses)
    }

    pub(crate) fn is_stopping(&self) -> bool {
        *self.stopping.borrow()
    }
    pub(crate) fn stop_receiver(&self) -> tokio::sync::watch::Receiver<bool> {
        self.stopping.subscribe()
    }
    pub(crate) fn ensure_running(&self) -> anyhow::Result<()> {
        if self.is_stopping() {
            return Err(crate::shutdown::ServerStopping.into());
        }
        Ok(())
    }
    pub(crate) fn begin_shutdown(&self) -> anyhow::Result<Vec<Arc<ModelHandle>>> {
        let inner = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        self.stopping.send_replace(true);
        for operation in self
            .load_operations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
        {
            operation.control.cancel();
        }
        for control in inner.available.loading.values() {
            control.cancel();
        }
        let drivers = inner.models.values().cloned().collect::<Vec<_>>();
        let retired = inner.retired.clone();
        drop(inner);
        for driver in &drivers {
            driver.engine.request_shutdown();
        }
        for owner in retired {
            owner.request_shutdown();
        }
        Ok(drivers)
    }

    pub(crate) async fn finish_shutdown_retired(&self) -> anyhow::Result<()> {
        let owners = self
            .inner
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .retired
            .clone();
        for owner in owners {
            owner.wait().await?;
        }
        self.inner
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .retired
            .retain(|owner| !owner.is_complete());
        Ok(())
    }

    /// Load (or return the already-loaded) model for `id`.
    ///
    /// Model preparation and the blocking wait for the owner's ready handshake
    /// run on a blocking thread pool; engine construction runs on the owner
    /// worker itself. The registry lock is only taken for the brief insert +
    /// eviction critical section afterwards. A per-id async guard serialises
    /// concurrent loads of the same id so the model is built only once.
    pub(crate) async fn load(&self, id: &str) -> anyhow::Result<Arc<ModelHandle>> {
        self.ensure_running()?;
        if let Some(model) = self.get_loaded(id)? {
            return Ok(model);
        }
        let control = onnx_genai_engine::ModelLoadControl::uncancelled();
        let (completion, done) = tokio::sync::watch::channel(false);
        {
            // Enrollment and the stop barrier use the same registry lock.
            let _registry = self.read()?;
            self.ensure_running()?;
            let mut operations = self
                .load_operations
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            operations.retain(|operation| !*operation.done.borrow());
            operations.push(LoadOperation {
                control: control.clone(),
                done,
            });
        }
        let registry = self.clone();
        let name = id.to_owned();
        let actual_control = control.clone();
        let supervisor = tokio::spawn(async move {
            let result = registry.load_owned(&name, actual_control).await;
            completion.send_replace(true);
            result
        });
        let mut waiter = LoadWaiter {
            control,
            published: false,
        };
        let result = supervisor
            .await
            .context("model constructor supervisor panicked")?;
        waiter.published = true;
        result
    }
    pub(crate) async fn finish_shutdown_loads(&self) -> anyhow::Result<()> {
        let completions = {
            let operations = self
                .load_operations
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            operations
                .iter()
                .map(|operation| operation.done.clone())
                .collect::<Vec<_>>()
        };
        for mut completion in completions {
            completion
                .wait_for(|done| *done)
                .await
                .context("model constructor supervisor ended without its owner teardown witness")?;
        }
        self.load_operations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        Ok(())
    }
    async fn load_owned(
        &self,
        id: &str,
        supplied_control: onnx_genai_engine::ModelLoadControl,
    ) -> anyhow::Result<Arc<ModelHandle>> {
        self.ensure_running()?;
        supplied_control.check(onnx_genai_engine::ModelLoadPhase::OpenSource)?;
        self.materialize_cached_source_policy(id)?;
        // Fast path: already loaded.
        if let Some(handle) = self.get_loaded(id)? {
            return Ok(handle);
        }
        // Reject unknown ids before allocating a per-id guard. Resolve the spec
        // only after that guard, so a waiting load cannot resurrect a removed
        // registration or open a superseded package path.
        anyhow::ensure!(self.contains_available(id)?, "unknown model id '{id}'");

        self.resolve_remote_before_load(id).await?;

        // Serialise concurrent Engine loads only after remote publication.
        let guard = self.load_guard(id).await;
        let _held = guard.lock().await;
        supplied_control.check(onnx_genai_engine::ModelLoadPhase::OpenSource)
            .with_context(||format!("model '{id}' load waiter was cancelled after its per-id guard; retry with a fresh request"))?;

        // Re-check after acquiring the guard: another waiter may have loaded it.
        if let Some(handle) = self.get_loaded(id)? {
            return Ok(handle);
        }
        let _policy = self.policy_lock.read().await;
        supplied_control
            .check(onnx_genai_engine::ModelLoadPhase::OpenSource)
            .with_context(|| {
                format!("model '{id}' load waiter was cancelled while awaiting source policy; retry with a fresh request")
            })?;
        let (registration, mut attempt) = {
            let mut inner = self.write()?;
            let registration = inner.available.get(id).cloned().ok_or_else(|| {
                anyhow::anyhow!(
                    "model '{id}' was removed while waiting to load; register its source and retry"
                )
            })?;
            self.ensure_running()?;
            let control = inner.available.begin_load(id, supplied_control)?;
            let attempt = LoadAttemptGuard {
                inner: Arc::clone(&self.inner),
                id: id.to_owned(),
                control,
                published: false,
            };
            (registration, attempt)
        };
        let control = attempt.control.clone();
        #[cfg(test)]
        let control = match &self.config.model_load_observer {
            Some(observer) => control.with_phase_observer(Arc::clone(&observer.0)),
            None => control,
        };
        attempt.control = control.clone();
        let mut spec = registration
            .spec()
            .with_context(|| format!("resolve executable source for model '{id}'"))?;
        if spec.preset.is_none() {
            let inner = self.read()?;
            spec.preset = inner
                .cached_defaults
                .get(id)
                .cloned()
                .or_else(|| inner.startup_defaults.clone());
        }

        if let Some(package) = registration.package() {
            package.apply_source_defaults(&mut spec);
        }
        let config = self.config_for_load()?;
        let authority_provider = Arc::clone(&self.authority_provider);
        let spec_for_build = spec.clone();
        let package = registration.package();
        tracing::info!(id = %spec.id, path = %spec.path.display(), "lazy-loading model");
        let handle = tokio::task::spawn_blocking(move || {
            // The blocking task retains its backing; the waiter's Drop cancels
            // this same ticket, so checkpoints prevent later publication.
            let handle = crate::state::build_handle_with_authorities_and_control(
                &spec_for_build,
                &config,
                authority_provider,
                control,
            )?;
            if let Some(package) = package
                && let Err(error) = handle.engine.workers.bind_cached_package(&package)
            {
                // This candidate is not in the registry/retirement index yet.
                // Finish its real owner threads before the supervisor can
                // publish its constructor-completion witness.
                handle.shutdown();
                return Err(error).context("bind cached package to newly built model workers");
            }
            Ok::<_, anyhow::Error>(handle)
        })
        .await
        .context("model load task panicked")?
        .with_context(|| {
            format!(
                "failed to load model '{}' from '{}'",
                spec.id,
                spec.path.display()
            )
        })?;
        let handle = Arc::new(handle);

        // Insert + evict under the write lock (no await held).
        let publication = (|| -> anyhow::Result<_> {
            let mut inner = self.write()?;
            self.ensure_running()?;
            if let Some(prepared) = &handle.prepared_model {
                prepared.checkpoint(onnx_genai_engine::ModelLoadPhase::RegistryPublication)?;
            }
            inner.available.finish_load(id, &attempt.control)?;
            inner.insert_loaded(Arc::clone(&handle));
            attempt.published = true;
            Ok(inner.enforce_eviction(self.config.max_loaded_models, id))
        })();
        let evicted = match publication {
            Ok(evicted) => evicted,
            Err(error) => {
                // A fully built candidate still owns real worker threads even
                // when its final publication ticket was cancelled.
                tokio::task::spawn_blocking(move || handle.shutdown())
                    .await
                    .context("join rejected model candidate workers")?;
                return Err(error);
            }
        };
        // Stopping an evicted engine waits for its worker, so it happens off the
        // async executor and outside the registry lock.
        if !evicted.is_empty() {
            tokio::task::spawn_blocking(move || release_handles(evicted))
                .await
                .context("model eviction task panicked")?;
        }
        if spec.warmup {
            let registry = self.clone();
            let warmup_id = id.to_owned();
            tokio::task::spawn_blocking(move || registry.warmup(&warmup_id))
                .await
                .context("model warmup task panicked")?
                .map_err(anyhow::Error::new)
                .with_context(|| format!("failed to warm model '{id}'"))?;
        }
        Ok(handle)
    }

    /// Warm a currently loaded model. Unknown and unloaded models return an
    /// error; a successfully warmed model returns a zero duration on repeats.
    pub(crate) fn warmup(&self, id: &str) -> Result<Duration, WarmupError> {
        self.get_loaded(id)
            .map_err(WarmupError::Registry)?
            .ok_or(WarmupError::NotLoaded)?
            .warmup()
            .map_err(WarmupError::Failed)
    }

    /// Unload a model: drop its handle from `models`/`order` but keep the spec in
    /// `available` so it can be lazily reloaded.  In-flight requests that already
    /// hold an `Arc<ModelHandle>` keep the engine alive until they finish.
    ///
    /// When this call holds the last reference, it waits for the engine worker
    /// to stop, so the ORT sessions and device memory are gone before it
    /// returns rather than at some unobservable later moment.
    ///
    /// **Blocking**, for that reason: an async caller must go through
    /// `spawn_blocking`.
    ///
    /// Acknowledges either a removed ready model or a revoked preparing ticket.
    /// Cancellation does not claim that the constructor's backing has already exited.
    /// A genuinely idle id remains an actionable not-loaded error.
    pub(crate) fn unload(&self, id: &str) -> anyhow::Result<UnloadOutcome> {
        // The write lock is released before the join: waiting for a generation
        // to finish while holding it would stall every other model's requests.
        let (unloaded, cancelled) = {
            let mut inner = self.write()?;
            let cancelled = inner.available.cancel_load(id);
            (inner.remove_loaded(id), cancelled)
        };
        match unloaded {
            Some(handle) => {
                release_handle(handle);
                tracing::info!(id = %id, "unloaded model");
                Ok(UnloadOutcome::RemovedReady)
            }
            None if cancelled => Ok(UnloadOutcome::CancelledPreparing),
            None => anyhow::bail!(
                "model '{id}' is not loaded and has no preparing ticket to cancel; load a registered model before unloading"
            ),
        }
    }

    fn get_loaded(&self, id: &str) -> Result<Option<Arc<ModelHandle>>, RegistryError> {
        Ok(self.read()?.models.get(id).map(Arc::clone))
    }

    fn registration_for(&self, id: &str) -> Result<Option<Registration>, RegistryError> {
        Ok(self.read()?.available.get(id).cloned())
    }

    pub(crate) fn register_transfer(
        &self,
        job: Arc<crate::model_management::TransferJob>,
        reservation: Option<&Arc<RemotePresetSource>>,
    ) -> anyhow::Result<()> {
        let mut inner = self.write()?;
        self.ensure_running()?;
        anyhow::ensure!(
            match inner.available.get(job.id()) {
                None => true,
                Some(Registration::Cached(package)) =>
                    package.artifacts().is_some() && Arc::strong_count(package) == 1,
                Some(Registration::RemotePreset {
                    publication: RemotePublication::Pending,
                    cached_source,
                    ..
                }) =>
                    remote_download_authorized(&inner, job.request(), reservation)
                        && cached_source
                            .as_ref()
                            .is_none_or(|package| Arc::strong_count(package) == 1),
                _ => false,
            },
            "model '{}' is already registered or retains active cache owners; release active owners and refresh /models before starting another source",
            job.id()
        );
        if let Some(Registration::RemotePreset { publication, .. }) =
            inner.available.get_mut(job.id())
        {
            *publication = RemotePublication::Transfer(job);
        } else {
            inner
                .available
                .insert(job.id().into(), Registration::Transfer(job));
        }
        Ok(())
    }
    pub(crate) fn transfer(
        &self,
        id: &str,
    ) -> Result<Option<Arc<crate::model_management::TransferJob>>, RegistryError> {
        Ok(match self.read()?.available.get(id) {
            Some(Registration::Transfer(job))
            | Some(Registration::RemotePreset {
                publication: RemotePublication::Transfer(job),
                ..
            }) => Some(Arc::clone(job)),
            _ => None,
        })
    }
    pub(crate) fn transfers(
        &self,
    ) -> Result<Vec<Arc<crate::model_management::TransferJob>>, RegistryError> {
        Ok(self
            .read()?
            .available
            .values()
            .filter_map(|source| match source {
                Registration::Transfer(job)
                | Registration::RemotePreset {
                    publication: RemotePublication::Transfer(job),
                    ..
                } => Some(Arc::clone(job)),
                _ => None,
            })
            .collect())
    }
    pub(crate) fn unregister_transfer(
        &self,
        job: &Arc<crate::model_management::TransferJob>,
    ) -> anyhow::Result<()> {
        let mut inner = self.write()?;
        anyhow::ensure!(
            matches!(inner.available.get(job.id()),Some(Registration::Transfer(current) | Registration::RemotePreset { publication: RemotePublication::Transfer(current), .. }) if Arc::ptr_eq(current,job)),
            "model '{}' changed registration during transfer removal; refresh /models and retry",
            job.id()
        );
        if let Some(Registration::RemotePreset { publication, .. }) =
            inner.available.get_mut(job.id())
        {
            *publication = RemotePublication::Pending;
        } else {
            inner.available.remove(job.id());
        }
        Ok(())
    }
    pub(crate) async fn register_cached(
        &self,
        package: Arc<crate::model_cache::PublishedPackage>,
        transfer: Option<Arc<crate::model_management::TransferJob>>,
    ) -> Result<(), crate::model_cache::CacheOperationError> {
        let id = package.id().to_owned();
        let guard = self.load_guard(&id).await;
        let _held = guard.lock().await;
        let result = (|| -> anyhow::Result<()> {
            let mut inner = self.write()?;
            self.ensure_running()?;
            anyhow::ensure!(
                match (inner.available.get(&id), transfer.as_ref()) {
                    (None, None) => true,
                    (
                        Some(Registration::RemotePreset {
                            publication: RemotePublication::Pending,
                            ..
                        }),
                        None,
                    ) => true,
                    (
                        Some(
                            Registration::Transfer(current)
                            | Registration::RemotePreset {
                                publication: RemotePublication::Transfer(current),
                                ..
                            },
                        ),
                        Some(expected),
                    ) => Arc::ptr_eq(current, expected),
                    _ => false,
                },
                "model '{id}' is already registered; delete its managed cache entry or choose a different model identifier"
            );
            if inner.default_id.is_none() && package.is_executable() {
                inner.default_id = Some(id.clone());
            }
            if let Some(Registration::RemotePreset {
                source,
                publication,
                cached_source,
            }) = inner.available.get_mut(&id)
            {
                *publication = if package_satisfies_remote(&package, &source.request) {
                    RemotePublication::Published(Arc::clone(&package))
                } else {
                    RemotePublication::Pending
                };
                *cached_source = Some(Arc::clone(&package));
            } else {
                inner
                    .available
                    .insert(id, Registration::Cached(Arc::clone(&package)));
            }
            Ok(())
        })();
        result.map_err(|cause| crate::model_cache::CacheOperationError { package, cause })
    }

    pub(crate) async fn remove_sidecar(
        &self,
        cache: crate::model_cache::ModelCache,
        id: String,
        kind: crate::model_hub::SidecarKind,
    ) -> anyhow::Result<()> {
        let registry = self.clone();
        tokio::task::spawn_blocking(move || {
            let mut inner=registry.write()?;
            let Some(Registration::Cached(target))=inner.available.get(&id) else {anyhow::bail!("model '{id}' is not a managed cached artifact set; download its GGUF artifacts before deleting a sidecar")};
            let Some(artifacts)=target.artifacts() else {anyhow::bail!("model '{id}' has no independently removable artifact sidecar roles; preserve authored executable assets, or delete an unused cached preset as a whole")};
            let Some(sidecar)=artifacts.sidecars.iter().find(|s|s.kind==kind) else {return Ok(())};
            let removed=sidecar.files.iter().cloned().collect::<std::collections::BTreeSet<_>>();
            for source in inner.available.values() {
                if let Registration::Transfer(job) | Registration::RemotePreset { publication: RemotePublication::Transfer(job), .. }=source && job.conflicts_with_files(target.plan(),&removed) {
                    anyhow::bail!("sidecar deletion for '{id}' conflicts with incomplete transfer '{}' sharing the same repository/commit/file; finish or cancel that transfer and retry",job.id());
                }
            }
            anyhow::ensure!(!inner.available.values().any(|source| source.pins_managed_files(target.plan(), &removed)), "shared sidecar deletion for '{id}' conflicts with a configured preset retaining these repository/commit/file assets; remove that preset and release its owners before deleting the sidecar");
            let mut affected=Vec::new();
            for source in inner.available.values() {
                if let Registration::Cached(package)=source && package.artifacts().is_some() && package.plan().same_source(target.plan()) && package.plan().files().any(|(name,_)|removed.contains(name)) {
                    anyhow::ensure!(Arc::strong_count(package)==1,"model '{}' still has active cache owners; finish active requests before deleting its shared sidecar",package.id());
                    affected.push(Arc::clone(package));
                }
            }
            let replacements=cache.shrink_artifacts(&affected,&removed)?;
            for package in replacements.published {inner.available.insert(package.id().into(),Registration::Cached(package));}
            for id in replacements.removed {inner.available.remove(&id);}
            Ok(())
        }).await.context("shared sidecar deletion task stopped; restart to recover any durable transaction")?
    }

    pub(crate) async fn remove_cached(
        &self,
        cache: crate::model_cache::ModelCache,
        id: String,
    ) -> anyhow::Result<()> {
        if !self.contains_available(&id)? {
            return Ok(());
        }
        let held = self.load_guard(&id).await.lock_owned().await;
        let registry = self.clone();
        // Once admitted, mutation and cleanup finish even if the HTTP waiter
        // disconnects. The blocking task owns the per-model guard throughout.
        tokio::task::spawn_blocking(move || {
            let _held = held;
            registry.remove_cached_owned(&cache, &id)
        })
        .await
        .context("cached model removal task panicked")?
    }
    fn remove_cached_owned(
        &self,
        cache: &crate::model_cache::ModelCache,
        id: &str,
    ) -> anyhow::Result<()> {
        let (package, handle) = {
            let mut inner = self.write()?;
            match inner.available.get(id) {
                None => return Ok(()),
                Some(
                    Registration::Configured(_)
                    | Registration::Preset { .. }
                    | Registration::RemotePreset { .. },
                ) => anyhow::bail!(
                    "model '{id}' is operator-configured and is not owned by the model cache; use /models/unload to release it, and edit the model configuration to remove it"
                ),
                Some(Registration::Cached(_)) => {}
                Some(Registration::Transfer(_)) => anyhow::bail!(
                    "model '{id}' still has an incomplete transfer; pause and cancel it through /models before removing the cached source"
                ),
            }
            let Some(Registration::Cached(package)) = inner.available.remove(id) else {
                unreachable!("checked cached registration under exclusive lock")
            };
            (package, inner.remove_loaded(id))
        };
        if let Some(handle) = handle {
            // Deletion explicitly stops the instance, unlike an ordinary
            // unload that may let retained request handles finish later.
            handle.shutdown();
        }
        if let Err(failure) = cache.remove(package) {
            self.write()?
                .available
                .insert(id.into(), Registration::Cached(failure.package));
            return Err(failure.cause.context(format!(
                "remove cached model '{id}'; its registration was restored"
            )));
        }
        let mut inner = self.write()?;
        if inner.default_id.as_deref() == Some(id) {
            inner.default_id = inner
                .available
                .iter()
                .filter(|(_, source)| match source {
                    Registration::Configured(_)
                    | Registration::Preset { .. }
                    | Registration::RemotePreset { .. } => true,
                    Registration::Cached(package) => package.is_executable(),
                    Registration::Transfer(_) => false,
                })
                .map(|(id, _)| id)
                .min()
                .cloned();
        }
        Ok(())
    }

    fn read(&self) -> Result<RwLockReadGuard<'_, RegistryInner>, RegistryError> {
        self.inner.read().map_err(|_| RegistryError)
    }

    fn write(&self) -> Result<RwLockWriteGuard<'_, RegistryInner>, RegistryError> {
        self.inner.write().map_err(|_| RegistryError)
    }

    /// Get-or-create the per-id async load guard.
    async fn load_guard(&self, id: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut locks = self.load_locks.lock().await;
        if let Some(guard) = locks.get(id).and_then(std::sync::Weak::upgrade) {
            return guard;
        }
        locks.retain(|_, guard| guard.strong_count() > 0);
        let guard = Arc::new(tokio::sync::Mutex::new(()));
        locks.insert(id.into(), Arc::downgrade(&guard));
        guard
    }
}

impl Drop for ModelRegistry {
    /// Tear the node down the way an unload does, one model at a time.
    ///
    /// The last registry clone owns every loaded model, so this is where a
    /// server shutdown destroys them: each engine is stopped and joined, and
    /// its device memory released on the worker thread that allocated it,
    /// before the process moves on. Runs only for the final clone — a route
    /// handler dropping its `AppState` clone unloads nothing.
    fn drop(&mut self) {
        if Arc::strong_count(&self.inner) != 1 {
            return;
        }
        let handles = {
            let mut inner = self.inner.write().unwrap_or_else(PoisonError::into_inner);
            inner.order.clear();
            inner.models.drain().map(|(_, handle)| handle).collect()
        };
        release_handles(handles);
    }
}

impl RegistryInner {
    fn lifecycle(&self, id: &str) -> ModelLifecycle {
        if self.models.contains_key(id) {
            ModelLifecycle::Loaded
        } else if self
            .available
            .loading
            .get(id)
            .is_some_and(|ticket| !ticket.is_cancelled())
        {
            ModelLifecycle::Loading
        } else {
            ModelLifecycle::Unloaded
        }
    }

    /// Insert a loaded handle, appending to `order` if the id is new.  Never
    /// changes `default_id` (registration and removal own that policy).
    fn insert_loaded(&mut self, handle: Arc<ModelHandle>) {
        let id = handle.id.clone();
        if !self.models.contains_key(&id) {
            self.order.push(id.clone());
        }
        self.models.insert(id, handle);
    }

    /// Remove a loaded handle from `models` and `order`, returning it so the
    /// caller can stop its worker outside the lock.  The spec stays in
    /// `available` for later reloads.
    fn remove_loaded(&mut self, id: &str) -> Option<Arc<ModelHandle>> {
        let removed = self.models.remove(id)?;
        self.retired.retain(|owner| !owner.is_complete());
        self.retired.extend(removed.engine.workers.exit_witnesses());
        self.order.retain(|existing| existing != id);
        Some(removed)
    }

    /// Evict least-recently-used models until `models.len() <= max`.
    ///
    /// The model currently being loaded (`loading_id`) is never evicted, and the
    /// default model is only evicted as a last resort.  Because eviction only
    /// runs when `len > max` and `max >= 1`, the registry never drops below one
    /// loaded model.
    ///
    /// Returns the evicted handles so the caller can stop their workers once the
    /// registry lock is released.
    fn enforce_eviction(
        &mut self,
        max_loaded: Option<usize>,
        loading_id: &str,
    ) -> Vec<Arc<ModelHandle>> {
        let mut evicted = Vec::new();
        let Some(max) = max_loaded else {
            return evicted;
        };
        while self.models.len() > max {
            let Some(victim) = self.pick_lru_victim(loading_id) else {
                break;
            };
            tracing::info!(id = %victim, "evicting model (LRU)");
            evicted.extend(self.remove_loaded(&victim));
        }
        evicted
    }

    /// Choose the LRU victim, excluding `loading_id` and preferring non-default
    /// models.  Returns `None` if nothing else is evictable.
    fn pick_lru_victim(&self, loading_id: &str) -> Option<String> {
        let default = self.default_id.as_deref();
        // Prefer evicting a non-default model.
        let non_default = self
            .models
            .iter()
            .filter(|(id, _)| id.as_str() != loading_id && Some(id.as_str()) != default)
            .min_by_key(|(_, h)| h.last_request_at.load(Ordering::Relaxed))
            .map(|(id, _)| id.clone());
        if non_default.is_some() {
            return non_default;
        }
        // Fall back to evicting the default only if it is the sole candidate.
        self.models
            .iter()
            .filter(|(id, _)| id.as_str() != loading_id)
            .min_by_key(|(_, h)| h.last_request_at.load(Ordering::Relaxed))
            .map(|(id, _)| id.clone())
    }
}

/// Stop the engine behind a handle the registry has just dropped, if nobody
/// else still holds it.
///
/// A request that is mid-generation holds its own `Arc<ModelHandle>`; stopping
/// that engine now would abort a caller's live response. In that case the
/// handle is simply released: the worker still shuts itself down and destroys
/// the engine on its own thread when the last in-flight request finishes — what
/// is lost is only the ordering guarantee, which no caller is waiting on.
///
/// **Blocking** in the common case, where this is the last owner.
fn release_handle(handle: Arc<ModelHandle>) {
    let id = handle.id.clone();
    match Arc::into_inner(handle) {
        Some(handle) => {
            handle.shutdown();
            tracing::debug!(id = %id, "engine worker stopped and joined");
        }
        None => tracing::debug!(
            id = %id,
            "engine still serving in-flight requests; it will stop when they finish",
        ),
    }
}

fn release_handles(handles: Vec<Arc<ModelHandle>>) {
    for handle in handles {
        release_handle(handle);
    }
}

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
impl ModelRegistry {
    /// Build an empty registry for unit tests (no models, no available specs).
    pub(crate) fn new_for_test() -> Self {
        Self {
            load_operations: Arc::new(std::sync::Mutex::new(Vec::new())),
            stopping: tokio::sync::watch::channel(false).0,
            inner: Arc::new(RwLock::new(RegistryInner {
                startup_defaults: None,
                source_defaults: Default::default(),
                cached_defaults: HashMap::new(),
                models: HashMap::new(),
                retired: Vec::new(),
                order: Vec::new(),
                default_id: None,
                available: Registrations::default(),
            })),
            config: Arc::new(ServerConfig::default()),
            load_locks: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            policy_lock: Arc::new(tokio::sync::RwLock::new(())),
            manager: Arc::new(std::sync::Mutex::new(None)),
            authority_provider: Arc::new(ServerMemoryAuthorities::new(
                ServerConfig::default().engine_config.limits.vram_limit,
            )),
        }
    }

    /// Insert a pre-built handle directly, setting it as default if it is the
    /// first inserted.  Mirrors the old `insert` used by ordering tests.
    pub(crate) fn insert_for_test(&self, handle: Arc<ModelHandle>) {
        let mut inner = self.inner.write().unwrap();
        if inner.default_id.is_none() {
            inner.default_id = Some(handle.id.clone());
        }
        inner.insert_loaded(handle);
    }

    pub(crate) fn poison_for_test(&self) {
        let inner = Arc::clone(&self.inner);
        let _ = std::thread::spawn(move || {
            let _guard = inner.write().expect("test registry lock must be available");
            panic!("poison registry lock for HTTP error test");
        })
        .join();
    }

    /// Enforce eviction directly (used by eviction unit tests).
    pub(crate) fn enforce_eviction_for_test(&self, max_loaded: Option<usize>, loading_id: &str) {
        let evicted = {
            let mut inner = self.inner.write().unwrap();
            inner.enforce_eviction(max_loaded, loading_id)
        };
        release_handles(evicted);
    }

    /// Replace the default model's `fim_config` in place (test-only helper).
    pub(crate) fn set_default_fim_config(&self, fim_config: Option<FimConfig>) {
        let mut inner = self.inner.write().unwrap();
        let id = inner
            .default_id
            .clone()
            .expect("registry must have a default model");
        let old_arc = inner.models.remove(&id).expect("default model must exist");
        let old = Arc::try_unwrap(old_arc)
            .unwrap_or_else(|_| panic!("unique handle ownership during test setup"));
        let new_handle = Arc::new(ModelHandle { fim_config, ..old });
        inner.models.insert(id, new_handle);
    }

    pub(crate) fn is_warmed_for_test(&self, id: &str) -> bool {
        self.inner
            .read()
            .unwrap()
            .models
            .get(id)
            .is_some_and(|handle| handle.warmed.load(Ordering::Acquire))
    }
}

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, sync::Arc};

    use super::*;
    use crate::driver::EngineDriver;

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn bare_gguf_unload_and_waiter_cancellation_cannot_publish_stale_candidates() {
        for disconnect in [false, true] {
            let source = tempfile::tempdir().unwrap();
            let path = source.path().join("model.gguf");
            std::fs::write(&path, crate::tests::prepared_gguf::source_bytes()).unwrap();
            let (reached_tx, reached_rx) = tokio::sync::oneshot::channel();
            let reached = Arc::new(std::sync::Mutex::new(Some(reached_tx)));
            let released = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
            let release = Arc::clone(&released);
            let mut policy = crate::tests::prepared_gguf::config();
            policy.model_load_observer = Some(ModelLoadObserver(Arc::new(move |phase| {
                if phase == onnx_genai_engine::ModelLoadPhase::ParseMetadata {
                    if let Some(sender) = reached.lock().unwrap().take() {
                        let _ = sender.send(());
                    }
                    let (lock, ready) = &*release;
                    let mut open = lock.lock().unwrap();
                    while !*open {
                        open = ready.wait(open).unwrap();
                    }
                }
            })));
            let state = crate::AppState::load_from_specs(
                vec![ModelSpec {
                    preset: None,
                    id: "bare".into(),
                    path: path.into(),
                    package_variant: None,
                    eager: false,
                    warmup: false,
                }],
                policy,
            )
            .unwrap();
            let registry = state.registry.clone();
            let loading = registry.clone();
            let mut load = Some(tokio::spawn(async move { loading.load("bare").await }));
            tokio::time::timeout(Duration::from_secs(30), reached_rx)
                .await
                .unwrap()
                .unwrap();
            if disconnect {
                let load = load.take().unwrap();
                load.abort();
                assert!(matches!(load.await, Err(error) if error.is_cancelled()));
            } else {
                assert_eq!(
                    registry.unload("bare").unwrap(),
                    UnloadOutcome::CancelledPreparing
                );
            }
            let (lock, ready) = &*released;
            *lock.lock().unwrap() = true;
            ready.notify_all();
            if !disconnect {
                assert!(load.take().unwrap().await.unwrap().is_err());
            }
            let manager = onnx_genai_engine::MemoryAuthorityProvider::process_memory_manager(
                &*registry.authority_provider,
            );
            tokio::time::timeout(Duration::from_secs(30), async {
                loop {
                    if manager.snapshot().unwrap().process_used == [0, 0, 0] {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            assert!(registry.lookup_loaded("bare").unwrap().is_none());
            let handle = registry.load("bare").await.unwrap();
            assert_eq!(handle.id, "bare");
            registry.unload("bare").unwrap();
            drop(handle);
        }
    }

    async fn cached_fixture() -> (
        tempfile::TempDir,
        crate::model_cache::ModelCache,
        Arc<crate::model_cache::PublishedPackage>,
        tokio::task::JoinHandle<()>,
    ) {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = crate::model_cache::ModelCache::open(
            root.path(),
            crate::model_cache::CacheLimits {
                bytes: 4 * 1024 * 1024,
                files: 32,
                models: 2,
            },
        )
        .unwrap();
        let (client, task) =
            crate::model_hub::tests::hub(crate::model_hub::tests::Transfer::Valid).await;
        let plan = client
            .plan(
                crate::model_hub::HubModel::new("owner/package".into(), "main".into()).unwrap(),
                cache.hub_limits(),
            )
            .await
            .unwrap();
        let package = crate::model_cache::tests::complete(&cache, &client, plan).await;
        (root, cache, package, task)
    }
    #[tokio::test]
    async fn cached_models_stop_their_workers_before_deleting_their_files() {
        let (_root, cache, package, task) = cached_fixture().await;
        let path = package
            .executable_spec()
            .expect("executable package fixture")
            .path;
        let registry = ModelRegistry::new_for_test();
        registry.register_cached(package, None).await.unwrap();
        let handle = registry.load("owner/package").await.unwrap();
        registry
            .remove_cached(cache, "owner/package".into())
            .await
            .unwrap();
        assert!(
            handle
                .engine
                .workers
                .sender_for(crate::worker::WorkerId::PRIMARY)
                .is_err()
        );
        assert!(
            handle
                .engine
                .workers
                .worker(crate::worker::WorkerId::PRIMARY)
                .unwrap()
                .is_joined()
        );
        drop(handle);
        assert!(!path.exists());
        assert!(!registry.contains_available("owner/package").unwrap());
        assert!(registry.default_id().unwrap().is_none());
        task.abort();
    }
    #[tokio::test]
    async fn cached_model_delete_failure_restores_the_available_registration() {
        let (_root, cache, package, task) = cached_fixture().await;
        let other = tempfile::tempdir().unwrap();
        let (wrong_cache, _, _) = crate::model_cache::ModelCache::open(
            other.path(),
            crate::model_cache::CacheLimits {
                bytes: 4 * 1024 * 1024,
                files: 32,
                models: 2,
            },
        )
        .unwrap();
        let registry = ModelRegistry::new_for_test();
        registry.register_cached(package, None).await.unwrap();
        let error = registry
            .remove_cached(wrong_cache, "owner/package".into())
            .await
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("different cache"),
            "{error:#}"
        );
        assert!(registry.contains_available("owner/package").unwrap());
        let handle = registry.load("owner/package").await.unwrap();
        drop(handle);
        registry
            .remove_cached(cache, "owner/package".into())
            .await
            .unwrap();
        task.abort();
    }
    #[tokio::test]
    async fn cached_model_delete_never_removes_operator_configured_paths() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("operator-data"), "keep").unwrap();
        let registry = ModelRegistry::from_sources(
            &[ModelSpec {
                preset: None,
                package_variant: None,
                id: "configured".into(),
                path: root.path().into(),
                eager: false,
                warmup: false,
            }],
            Vec::new(),
            ServerConfig::default(),
        )
        .unwrap();
        let cache_root = tempfile::tempdir().unwrap();
        let (cache, _, _) = crate::model_cache::ModelCache::open(
            cache_root.path(),
            crate::model_cache::CacheLimits {
                bytes: 4 * 1024 * 1024,
                files: 32,
                models: 2,
            },
        )
        .unwrap();
        let error = registry
            .remove_cached(cache, "configured".into())
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("operator-configured"),
            "{error:#}"
        );
        assert!(registry.contains_available("configured").unwrap());
        assert_eq!(
            std::fs::read_to_string(root.path().join("operator-data")).unwrap(),
            "keep"
        );
    }

    #[test]
    fn repeated_remote_source_publication_preserves_active_load_but_replacement_cancels_it() {
        use crate::model_cache::gguf_execution_tests as fixture;
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) =
            crate::model_cache::ModelCache::open(root.path(), fixture::limits()).unwrap();
        let files = [("model.gguf", fixture::MODEL)];
        let package = fixture::publish(
            &cache,
            fixture::plan(&["model.gguf"], &[], &[], &files),
            &files,
        );
        let registry = ModelRegistry::new_for_test();
        let id = "remote-publication";
        registry
            .register_remote_preset(
                id.into(),
                package.request().clone(),
                Default::default(),
                false,
            )
            .unwrap();
        let source = match registry.registration_for(id).unwrap().unwrap() {
            Registration::RemotePreset { source, .. } => source,
            _ => panic!("remote declaration was replaced"),
        };
        registry
            .publish_remote_preset_source(id, &source, Arc::clone(&package))
            .unwrap();
        let control = onnx_genai_engine::ModelLoadControl::uncancelled();
        registry
            .write()
            .unwrap()
            .available
            .begin_load(id, control.clone())
            .unwrap();
        registry
            .publish_remote_preset_source(id, &source, Arc::clone(&package))
            .unwrap();
        control
            .check(onnx_genai_engine::ModelLoadPhase::LoadSession)
            .unwrap();
        assert!(
            registry
                .read()
                .unwrap()
                .available
                .loading
                .get(id)
                .unwrap()
                .is_same_load(&control)
        );
        assert!(Arc::ptr_eq(
            &registry
                .registration_for(id)
                .unwrap()
                .unwrap()
                .package()
                .unwrap(),
            &package
        ));
        registry.write().unwrap().available.insert(
            id.into(),
            Registration::Configured(ModelSpec {
                preset: None,
                package_variant: None,
                id: id.into(),
                path: PathBuf::from("replacement-source").into(),
                eager: false,
                warmup: false,
            }),
        );
        assert!(
            control
                .check(onnx_genai_engine::ModelLoadPhase::LoadSession)
                .is_err()
        );
        let replacement_control = onnx_genai_engine::ModelLoadControl::uncancelled();
        registry
            .write()
            .unwrap()
            .available
            .begin_load(id, replacement_control.clone())
            .unwrap();
        let error = registry
            .publish_remote_preset_source(id, &source, package)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("changed while its download completed"),
            "{error:#}"
        );
        replacement_control
            .check(onnx_genai_engine::ModelLoadPhase::LoadSession)
            .unwrap();
        assert!(matches!(
            registry.registration_for(id).unwrap(),
            Some(Registration::Configured(_))
        ));
    }

    #[tokio::test]
    async fn lazy_load_rechecks_registration_after_waiting_for_its_guard() {
        let registry = ModelRegistry::new_for_test();
        registry.write().unwrap().available.insert(
            "removed".into(),
            Registration::Configured(ModelSpec {
                preset: None,
                package_variant: None,
                id: "removed".into(),
                path: PathBuf::from("must-not-be-opened").into(),
                eager: false,
                warmup: false,
            }),
        );
        let guard = registry.load_guard("removed").await;
        let held = guard.lock().await;
        let mut load = Box::pin(registry.load("removed"));
        std::future::poll_fn(|cx| {
            assert!(std::future::Future::poll(load.as_mut(), cx).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while Arc::strong_count(&guard) < 2 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("supervised load must reach the held per-id guard before removal");
        registry.write().unwrap().available.remove("removed");
        drop(held);
        let error = load
            .await
            .err()
            .expect("removed registration must fail before opening its old path");
        assert!(
            error.to_string().contains("removed while waiting"),
            "{error:#}"
        );
    }

    /// Build a minimal `ModelHandle` stub backed by the tiny-llm tokenizer fixture.
    /// The stub has a dead command channel (no engine thread); it is only used to
    /// exercise registry ordering / eviction — never for actual generation.
    fn stub_handle(id: &str, tokenizer: Arc<Tokenizer>) -> Arc<ModelHandle> {
        stub_handle_at(id, tokenizer, now_millis())
    }

    fn stub_handle_at(
        id: &str,
        tokenizer: Arc<Tokenizer>,
        last_request_at: u64,
    ) -> Arc<ModelHandle> {
        Arc::new(ModelHandle {
            output_constraint: None,
            id: id.to_string(),
            model_path: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm")
                .into(),
            engine: EngineDriver::detached_registry_stub(),
            tokenizer,
            chat_template: None,
            tool_protocol: None,
            tool_protocol_metadata_path: None,
            model_max_context: None,
            generation_defaults: None,
            fim_config: None,
            multimodal: None,
            speech: None,
            image_pipeline: None,
            world_model: None,
            response_template: None,
            last_request_at: AtomicU64::new(last_request_at),
            warmed: AtomicBool::new(false),
            warmup_lock: std::sync::Mutex::new(()),
            prepared_model: None,
        })
    }

    #[test]
    fn registry_does_not_infer_speech_capability_from_adapter_files_alone() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("inference_metadata.yaml"),
            "pipeline:\n  workflow:\n    components:\n      prompt:\n        contract:\n          id: onnx-genai.text-assembly\n        implementation:\n          artifact: speech_processor.json\n",
        )
        .expect("metadata");
        std::fs::write(
            dir.path().join("speech_processor.json"),
            r#"{"max_input_tokens":1,"max_output_units":1,"segments":[{"literal":"x"}]}"#,
        )
        .expect("processor");

        let handle = ModelHandle::new(ModelHandleParts {
            id: "adapter-only".to_string(),
            model_path: dir.path().into(),
            engine: EngineDriver::detached_registry_stub(),
            tokenizer: load_tokenizer(),
            chat_template: None,
            response_template: None,
            tool_protocol: None,
            tool_protocol_metadata_path: None,
            model_max_context: None,
            generation_defaults: None,
            fim_config: None,
            multimodal: None,
            speech: None,
            image_pipeline: None,
            world_model: None,
        });

        assert!(
            handle.speech.is_none(),
            "registry must require the loader's compatible audio-output decision"
        );
    }

    fn load_tokenizer() -> Arc<Tokenizer> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/tokenizer.json");
        Arc::new(Tokenizer::from_file(&path).expect("load test tokenizer"))
    }

    #[test]
    fn registry_insertion_order_is_deterministic() {
        let tokenizer = load_tokenizer();
        let ids = ["gamma", "alpha", "delta", "beta", "epsilon"];

        let registry = ModelRegistry::new_for_test();
        for id in &ids {
            registry.insert_for_test(stub_handle(id, Arc::clone(&tokenizer)));
        }

        let resolved = registry
            .resolve("")
            .expect("registry lock must be available")
            .expect("resolve empty should succeed");
        assert_eq!(resolved.id, "gamma");
        assert_eq!(registry.default_id().unwrap().as_deref(), Some("gamma"));
        assert_eq!(registry.ids().unwrap(), ids);
    }

    #[tokio::test]
    async fn production_load_path_shares_device_authority_and_metrics_ledger() {
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let specs = vec![
            ModelSpec {
                preset: None,
                package_variant: None,
                id: "first".to_string(),
                path: model_dir.clone().into(),
                eager: true,
                warmup: false,
            },
            ModelSpec {
                preset: None,
                package_variant: None,
                id: "second".to_string(),
                path: model_dir.into(),
                eager: true,
                warmup: false,
            },
        ];
        let registry =
            ModelRegistry::from_sources(&specs, Vec::new(), ServerConfig::default()).unwrap();
        let first = registry.resolve("first").unwrap().unwrap();
        let second = registry.resolve("second").unwrap().unwrap();
        let first_accounting = first.engine.memory_accounting.as_ref().unwrap().clone();
        let second_accounting = second.engine.memory_accounting.as_ref().unwrap().clone();

        assert_eq!(
            first_accounting.device_authority_id(),
            second_accounting.device_authority_id()
        );
        let aggregate_used = first_accounting.device_snapshot().used;
        assert!(aggregate_used > 0);
        assert_eq!(
            first.engine.resource_snapshot().await.unwrap().vram.used,
            aggregate_used
        );
        assert_eq!(
            second.engine.resource_snapshot().await.unwrap().vram.used,
            aggregate_used
        );

        drop(first);
        registry.unload("first").unwrap();
        for _ in 0..100 {
            if first_accounting.device_snapshot().used < aggregate_used {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(first_accounting.device_snapshot().used < aggregate_used);
        assert!(first_accounting.device_snapshot().used > 0);
        assert_eq!(
            second.engine.resource_snapshot().await.unwrap().vram.used,
            first_accounting.device_snapshot().used
        );
        let metrics_snapshot = registry
            .aggregate_resource_snapshot()
            .await
            .unwrap()
            .unwrap();
        let live_device = first_accounting.device_snapshot();
        assert_eq!(metrics_snapshot.vram.used, live_device.used);
        assert_eq!(metrics_snapshot.vram.limit, live_device.limit);
        assert_eq!(metrics_snapshot.vram.headroom, live_device.headroom);
    }

    #[tokio::test]
    async fn runtime_limit_update_applies_to_future_lazy_loads() {
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let specs = vec![
            ModelSpec {
                preset: None,
                package_variant: None,
                id: "eager".to_string(),
                path: model_dir.clone().into(),
                eager: true,
                warmup: false,
            },
            ModelSpec {
                preset: None,
                package_variant: None,
                id: "lazy".to_string(),
                path: model_dir.into(),
                eager: false,
                warmup: false,
            },
        ];
        let mut config = ServerConfig::default();
        config.engine_config.allow_runtime_override = true;
        let registry = ModelRegistry::from_sources(&specs, Vec::new(), config).unwrap();
        let new_limit = onnx_genai_engine::ResourceLimit::Bytes(7 << 30);
        let snapshot = registry.set_vram_limit(new_limit).await.unwrap().unwrap();
        let effective_limit = snapshot.vram.limit;

        let lazy = registry.load("lazy").await.unwrap();
        assert_eq!(
            lazy.engine.resource_snapshot().await.unwrap().vram.limit,
            effective_limit
        );
        assert_eq!(
            registry.authority_provider.configured_limit().unwrap(),
            new_limit
        );
    }

    #[tokio::test]
    async fn failed_runtime_shrink_preserves_policy_and_ledger_limit() {
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let specs = vec![ModelSpec {
            preset: None,
            package_variant: None,
            id: "model".to_string(),
            path: model_dir.into(),
            eager: true,
            warmup: false,
        }];
        let mut config = ServerConfig::default();
        config.engine_config.allow_runtime_override = true;
        let registry = ModelRegistry::from_sources(&specs, Vec::new(), config).unwrap();
        let old_policy = registry.authority_provider.configured_limit().unwrap();
        let handle = registry.resolve("model").unwrap().unwrap();
        let before = handle.engine.resource_snapshot().await.unwrap();

        let error = registry
            .set_vram_limit(onnx_genai_engine::ResourceLimit::Bytes(1))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("cannot satisfy lowered resource limit"),
            "expected a limit-rejection error, got: {error}"
        );
        let after = handle.engine.resource_snapshot().await.unwrap();
        assert_eq!(after.vram.limit, before.vram.limit);
        assert_eq!(after.vram.used, before.vram.used);
        assert_eq!(
            registry.authority_provider.configured_limit().unwrap(),
            old_policy
        );
    }

    #[tokio::test]
    async fn runtime_limit_update_with_no_loaded_models_applies_to_future_load() {
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let specs = vec![
            ModelSpec {
                preset: None,
                package_variant: None,
                id: "eager".to_string(),
                path: model_dir.clone().into(),
                eager: true,
                warmup: false,
            },
            ModelSpec {
                preset: None,
                package_variant: None,
                id: "lazy".to_string(),
                path: model_dir.into(),
                eager: false,
                warmup: false,
            },
        ];
        let mut config = ServerConfig::default();
        config.engine_config.allow_runtime_override = true;
        let registry = ModelRegistry::from_sources(&specs, Vec::new(), config).unwrap();
        registry.unload("eager").unwrap();
        let new_limit = onnx_genai_engine::ResourceLimit::Bytes(7 << 30);

        assert!(registry.set_vram_limit(new_limit).await.unwrap().is_none());
        assert_eq!(
            registry.authority_provider.configured_limit().unwrap(),
            new_limit
        );
        let lazy = registry.load("lazy").await.unwrap();
        assert_eq!(
            lazy.engine.resource_snapshot().await.unwrap().vram.limit,
            7 << 30
        );
    }

    #[test]
    fn registry_reinsert_does_not_duplicate_order() {
        let tokenizer = load_tokenizer();
        let registry = ModelRegistry::new_for_test();
        registry.insert_for_test(stub_handle("x", Arc::clone(&tokenizer)));
        registry.insert_for_test(stub_handle("x", Arc::clone(&tokenizer)));
        registry.insert_for_test(stub_handle("y", Arc::clone(&tokenizer)));

        assert_eq!(registry.ids().unwrap(), vec!["x", "y"]);
        assert_eq!(registry.default_id().unwrap().as_deref(), Some("x"));
    }

    /// Eviction must remove the least-recently-used **non-default** model first.
    #[test]
    fn eviction_picks_least_recently_used_non_default() {
        let tokenizer = load_tokenizer();
        let registry = ModelRegistry::new_for_test();
        // default = "a" (oldest timestamp), "b" newest, "c" middle.
        registry.insert_for_test(stub_handle_at("a", Arc::clone(&tokenizer), 100));
        registry.insert_for_test(stub_handle_at("b", Arc::clone(&tokenizer), 300));
        registry.insert_for_test(stub_handle_at("c", Arc::clone(&tokenizer), 200));

        // Cap at 2 while "loading" b; the LRU non-default ("c") must be evicted,
        // even though the default "a" has an older timestamp.
        registry.enforce_eviction_for_test(Some(2), "b");

        let mut ids = registry.ids().unwrap();
        ids.sort();
        assert_eq!(ids, vec!["a", "b"], "LRU non-default 'c' should be evicted");
    }

    /// Eviction must never drop below one model and only evicts the default as a
    /// last resort.
    #[test]
    fn eviction_never_evicts_below_one_and_spares_default() {
        let tokenizer = load_tokenizer();
        let registry = ModelRegistry::new_for_test();
        registry.insert_for_test(stub_handle_at("a", Arc::clone(&tokenizer), 100)); // default
        registry.insert_for_test(stub_handle_at("b", Arc::clone(&tokenizer), 300));

        // Cap at 1 while loading "b": the only evictable candidate is default "a".
        registry.enforce_eviction_for_test(Some(1), "b");
        assert_eq!(
            registry.ids().unwrap(),
            vec!["b"],
            "default evicted as last resort"
        );
    }

    #[test]
    fn unload_removes_from_models_but_reports_missing_when_absent() {
        let tokenizer = load_tokenizer();
        let registry = ModelRegistry::new_for_test();
        registry.insert_for_test(stub_handle("a", Arc::clone(&tokenizer)));
        registry.insert_for_test(stub_handle("b", Arc::clone(&tokenizer)));

        registry.unload("b").expect("unload loaded model");
        assert_eq!(registry.ids().unwrap(), vec!["a"]);
        // Unloading an id that is not loaded is an error (mapped to 404).
        assert!(registry.unload("b").is_err());
    }

    /// Unloading a real model stops its engine worker and waits for it, so the
    /// engine is destroyed on its owner thread before the call returns.
    #[tokio::test]
    async fn unload_stops_and_joins_the_engine_worker() {
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let specs = vec![ModelSpec {
            preset: None,
            package_variant: None,
            id: "tiny".to_string(),
            path: model_dir.into(),
            eager: true,
            warmup: false,
        }];
        let registry =
            ModelRegistry::from_sources(&specs, Vec::new(), ServerConfig::default()).unwrap();
        // Keep the worker addressable without keeping the *handle* alive: the
        // registry must be the last owner for the unload to be able to join.
        let worker = {
            let handle = registry.resolve("tiny").unwrap().unwrap();
            Arc::clone(handle.engine.workers.primary())
        };
        assert!(worker.is_running());

        registry.unload("tiny").expect("unload loaded model");

        assert!(
            worker.is_joined(),
            "unload must join the engine worker before returning",
        );
        assert!(!worker.is_running());
        assert_eq!(registry.ids().unwrap(), Vec::<String>::new());
        // The spec stays available, so the model can be lazily reloaded.
        assert!(registry.contains_available("tiny").unwrap());
    }

    #[test]
    fn dropping_the_last_registry_joins_the_engine_worker() {
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let specs = vec![ModelSpec {
            preset: None,
            package_variant: None,
            id: "tiny".to_string(),
            path: model_dir.into(),
            eager: true,
            warmup: false,
        }];
        let registry =
            ModelRegistry::from_sources(&specs, Vec::new(), ServerConfig::default()).unwrap();
        let worker = {
            let handle = registry.resolve("tiny").unwrap().unwrap();
            Arc::clone(handle.engine.workers.primary())
        };

        drop(registry);

        assert!(
            worker.is_joined(),
            "dropping the last registry must wait for engine teardown",
        );
        assert!(!worker.is_running());
    }

    /// An unload racing an in-flight request does not tear the engine out from
    /// under it: the worker keeps running for whoever still holds the handle.
    #[tokio::test]
    async fn unload_leaves_an_in_flight_engine_running() {
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let specs = vec![ModelSpec {
            preset: None,
            package_variant: None,
            id: "tiny".to_string(),
            path: model_dir.into(),
            eager: true,
            warmup: false,
        }];
        let registry =
            ModelRegistry::from_sources(&specs, Vec::new(), ServerConfig::default()).unwrap();
        let in_flight = registry.resolve("tiny").unwrap().unwrap();

        registry.unload("tiny").expect("unload loaded model");

        let worker = in_flight.engine.workers.primary();
        assert!(!worker.is_joined());
        assert!(
            worker.is_running(),
            "an engine still serving a request must keep answering it",
        );
        assert!(in_flight.engine.create_session().await.is_ok());
    }

    #[test]
    fn poisoned_lock_returns_an_error() {
        let registry = ModelRegistry::new_for_test();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = registry.inner.write().expect("new lock must be available");
            panic!("poison registry lock");
        }));

        assert_eq!(
            registry
                .resolve("")
                .err()
                .expect("poisoned lock must fail")
                .to_string(),
            "registry lock poisoned"
        );
    }
    #[cfg(feature = "native-backend")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn native_workers_and_models_share_preload_host_disk_books_but_servers_are_isolated() {
        use onnx_genai_engine::MemoryAuthorityProvider;
        use onnx_runtime_memory_api::{MemoryRole, Tier};
        let package = crate::tests::external_weight_mtp_worker_fixture();
        let path = package.path().to_path_buf();
        let make_config = || {
            let mut config = ServerConfig {
                parallel: crate::ParallelWorkerCount::new(2).unwrap(),
                engine_config: crate::tests::explicit_native_mtp_worker_config(&path),
                ..Default::default()
            };
            config.engine_config.limits.host_ram_limit =
                onnx_genai_engine::ResourceLimit::Bytes(32 * 1024 * 1024);
            config.engine_config.limits.disk_spill_limit =
                Some(onnx_genai_engine::ResourceLimit::Bytes(1024 * 1024));
            config
        };
        let spec = |id: &str| ModelSpec {
            preset: None,
            id: id.into(),
            path: path.clone().into(),
            package_variant: None,
            eager: false,
            warmup: false,
        };
        let registry =
            ModelRegistry::from_sources(&[spec("alpha"), spec("beta")], Vec::new(), make_config())
                .unwrap();
        // The authority exists before any planning/model payload is opened.
        let canonical = registry
            .authority_provider
            .host_authority(32 * 1024 * 1024, 1024 * 1024)
            .unwrap();
        let manager = registry.authority_provider.process_memory_manager();
        let alpha = registry.load("alpha").await.unwrap();
        let a = alpha.engine.memory_accounting.as_ref().unwrap().clone();
        assert_eq!(alpha.engine.native_slots.len(), 2);
        assert!(alpha.engine.native_slots.iter().all(Option::is_some));
        assert_eq!(a.host_authority_id(), canonical.host_authority_id());
        assert_eq!(a.disk_authority_id(), canonical.disk_authority_id());
        let weights = |manager: &onnx_runtime_memory_governor::ProcessMemoryManager| {
            manager
                .snapshot()
                .unwrap()
                .external_capacities
                .iter()
                .filter(|allocation| {
                    allocation.tier == Tier::Host && allocation.role == MemoryRole::Weights
                })
                .map(|allocation| allocation.bytes)
                .sum::<u64>()
        };
        let two_weights = weights(&manager);
        assert!(
            two_weights > 0,
            "two Native MTP owners must load real governed CPU weights"
        );
        let beta = registry.load("beta").await.unwrap();
        let b = beta.engine.memory_accounting.as_ref().unwrap().clone();
        assert_eq!(b.host_authority_id(), a.host_authority_id());
        assert_eq!(b.disk_authority_id(), a.disk_authority_id());
        assert_eq!(
            weights(&manager),
            two_weights.checked_mul(2).unwrap(),
            "four independently loaded CPU owners must charge the actual managed weight copies"
        );
        let snapshot = manager.snapshot().unwrap();
        assert!(
            snapshot
                .allocations
                .iter()
                .filter(|allocation| allocation.tier == Tier::Host)
                .all(
                    |allocation| allocation.memory_authority == Some(canonical.host_authority_id())
                ),
            "Native planning, weights and runtime backing must use the original Host books"
        );
        for external in snapshot
            .external_capacities
            .iter()
            .filter(|allocation| allocation.tier == Tier::Host)
        {
            let authority = snapshot
                .authority_snapshots
                .iter()
                .find(|authority| authority.authority == external.authority)
                .unwrap();
            assert_eq!(
                authority.memory_authority,
                Some(canonical.host_authority_id())
            );
        }
        let both = a.host_snapshot().used;
        assert_eq!(both, b.host_snapshot().used);
        let mut plan_holders = Vec::new();
        for handle in [&alpha, &beta] {
            for worker in 0..handle.engine.worker_statuses().len() {
                let (reply, received) = tokio::sync::oneshot::channel();
                handle
                    .engine
                    .workers
                    .sender_for(crate::worker::WorkerId::new(worker))
                    .unwrap()
                    .send(crate::driver::DriverCommand::MemoryPlanHoldings(reply))
                    .await
                    .unwrap();
                plan_holders.extend(
                    received
                        .await
                        .unwrap()
                        .into_iter()
                        .filter(|(_, tier, _)| *tier == Tier::Host),
                );
            }
        }
        // load.rs reserves the full declared Native context up front; this is
        // future KV capacity, not currently materialized process backing.
        assert_eq!(plan_holders.len(), 4);
        assert!(
            plan_holders.iter().all(
                |(holder, tier, bytes)| *holder == "native decode KV tensors"
                    && *tier == Tier::Host
                    && *bytes > 0
            ),
            "unexpected non-process Host charge: {plan_holders:?}"
        );
        let kv_capacity = plan_holders
            .iter()
            .try_fold(0_u64, |sum, (_, _, bytes)| sum.checked_add(*bytes))
            .unwrap();
        assert_eq!(
            both,
            manager
                .process_used(Tier::Host)
                .checked_add(kv_capacity)
                .unwrap(),
            "canonical Host includes exactly actual process-owned payload plus each real owner's declared full-context KV reservation"
        );
        assert_eq!(
            registry
                .aggregate_resource_snapshot()
                .await
                .unwrap()
                .unwrap()
                .host_ram
                .used,
            both,
            "shared Host books must be read once, not summed once per model/worker"
        );
        let independent =
            ModelRegistry::from_sources(&[spec("gamma")], Vec::new(), make_config()).unwrap();
        let gamma = independent.load("gamma").await.unwrap();
        let c = gamma.engine.memory_accounting.as_ref().unwrap().clone();
        assert_ne!(a.host_authority_id(), c.host_authority_id());
        assert_ne!(a.disk_authority_id(), c.disk_authority_id());
        assert!(c.host_snapshot().used > 0);
        drop(gamma);
        let retiring = independent.clone();
        tokio::task::spawn_blocking(move || retiring.unload("gamma"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(c.host_snapshot().used, 0);
        assert_eq!(
            a.host_snapshot().used,
            both,
            "another server cannot release this server's owners"
        );
        drop(alpha);
        let retiring = registry.clone();
        tokio::task::spawn_blocking(move || retiring.unload("alpha"))
            .await
            .unwrap()
            .unwrap();
        assert!(b.host_snapshot().used > 0 && b.host_snapshot().used < both);
        drop(beta);
        let retiring = registry.clone();
        tokio::task::spawn_blocking(move || retiring.unload("beta"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(a.host_snapshot().used, 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod shutdown_load_tests {
    use super::*;
    #[tokio::test]
    async fn shutdown_cancels_real_native_load_and_its_same_model_waiter_without_publication() {
        for disconnected in [false, true] {
            check_shutdown_load(disconnected).await;
        }
    }
    async fn check_shutdown_load(disconnected: bool) {
        struct Release(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);
        impl Drop for Release {
            fn drop(&mut self) {
                let (lock, ready) = &*self.0;
                *lock.lock().unwrap() = true;
                ready.notify_all();
            }
        }
        let source = tempfile::tempdir().unwrap();
        let model = source.path().join("model.gguf");
        std::fs::write(&model, crate::tests::prepared_gguf::source_bytes()).unwrap();
        let released = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let _release_on_unwind = Release(released.clone());
        let gate = released.clone();
        let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = attempts.clone();
        let (reached, reached_rx) = tokio::sync::oneshot::channel();
        let reached = Arc::new(std::sync::Mutex::new(Some(reached)));
        let mut config = crate::tests::prepared_gguf::config();
        config.model_load_observer = Some(ModelLoadObserver(Arc::new(move |phase| {
            if phase == onnx_genai_engine::ModelLoadPhase::ParseMetadata {
                observed.fetch_add(1, Ordering::SeqCst);
                if let Some(sender) = reached.lock().unwrap().take() {
                    let _ = sender.send(());
                }
                let (lock, ready) = &*gate;
                let mut open = lock.lock().unwrap();
                while !*open {
                    open = ready.wait(open).unwrap();
                }
            }
        })));
        let state = crate::AppState::load_from_specs(
            vec![ModelSpec {
                preset: None,
                id: "stopping-load".into(),
                path: model.into(),
                package_variant: None,
                eager: false,
                warmup: false,
            }],
            config,
        )
        .unwrap();
        let first = state.registry.clone();
        let mut first = Some(tokio::spawn(
            async move { first.load("stopping-load").await },
        ));
        tokio::time::timeout(std::time::Duration::from_secs(30), reached_rx)
            .await
            .unwrap()
            .unwrap();
        if disconnected {
            let waiter = first.take().unwrap();
            waiter.abort();
            assert!(matches!(waiter.await, Err(error) if error.is_cancelled()));
        }
        let second = state.registry.clone();
        let second = tokio::spawn(async move { second.load("stopping-load").await });
        tokio::task::yield_now().await;
        let held = state.registry.begin_shutdown().unwrap();
        assert!(held.is_empty());
        let (lock, ready) = &*released;
        *lock.lock().unwrap() = true;
        ready.notify_all();
        if let Some(first) = first {
            assert!(
                tokio::time::timeout(std::time::Duration::from_secs(30), first)
                    .await
                    .unwrap()
                    .unwrap()
                    .is_err()
            );
        }
        state.registry.finish_shutdown_loads().await.unwrap();
        assert!(
            tokio::time::timeout(std::time::Duration::from_secs(30), second)
                .await
                .unwrap()
                .unwrap()
                .is_err()
        );
        assert_eq!(
            attempts.load(Ordering::SeqCst),
            1,
            "same-model waiter restarted a cancelled constructor"
        );
        assert!(
            state.registry.resolve("stopping-load").unwrap().is_none(),
            "cancelled candidate became routable"
        );
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod detached_exit_tests {
    use super::*;
    struct Release(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);
    impl Drop for Release {
        fn drop(&mut self) {
            let (lock, wake) = &*self.0;
            *lock.lock().unwrap() = true;
            wake.notify_all();
        }
    }
    #[tokio::test]
    async fn dead_model_handle_still_waits_for_actual_native_worker_backing_exit() {
        let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let release = Release(gate.clone());
        let callback = gate.clone();
        let (reached, reached_rx) = tokio::sync::oneshot::channel();
        let reached = std::sync::Mutex::new(Some(reached));
        let mut engine_config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            ..Default::default()
        };
        engine_config.set_native_stream_test_gate(Some(
            onnx_genai_engine::test_support::NativeStreamTestGate::new(move |_, _| {
                if let Some(sender) = reached.lock().unwrap().take() {
                    let _ = sender.send(());
                }
                let (lock, wake) = &*callback;
                let (open, timeout) = wake
                    .wait_timeout_while(
                        lock.lock().unwrap(),
                        std::time::Duration::from_secs(10),
                        |open| !*open,
                    )
                    .unwrap();
                assert!(
                    *open && !timeout.timed_out(),
                    "actual Native stream release timed out"
                );
            }),
        ));
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        let state = crate::AppState::load_with_config(
            &root,
            Some("detached-native".into()),
            crate::ServerConfig {
                parallel: crate::ParallelWorkerCount::ONE,
                engine_config,
                ..Default::default()
            },
        )
        .unwrap();
        let model = state.registry.resolve("detached-native").unwrap().unwrap();
        let weak = Arc::downgrade(&model);
        let generation = model
            .engine
            .generate_on(
                None,
                onnx_genai_engine::GenerateRequest {
                    prompt: onnx_genai_engine::GeneratePrompt::TokenIds(vec![0]),
                    options: onnx_genai_engine::GenerateOptions {
                        max_new_tokens: 8,
                        stop_on_eos: false,
                        ..Default::default()
                    },
                },
                onnx_genai_engine::ToolCallPolicy::Disabled,
                None,
                crate::driver::GenerationDelivery::Streaming,
                None,
            )
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(10), reached_rx)
            .await
            .unwrap()
            .unwrap();
        state.registry.unload("detached-native").unwrap();
        drop(model);
        assert!(weak.upgrade().is_none());
        let witness = state.registry.inner.read().unwrap().retired[0].clone();
        assert!(witness.is_detached());
        assert!(!witness.is_complete());
        assert!(state.registry.begin_shutdown().unwrap().is_empty());
        let registry = state.registry.clone();
        let completion = registry.finish_shutdown_retired();
        tokio::pin!(completion);
        let pending = std::future::poll_fn(|context| {
            std::task::Poll::Ready(
                std::future::Future::poll(completion.as_mut(), context).is_pending(),
            )
        })
        .await;
        assert!(pending, "live Native engine cannot be treated as completed");
        drop(release);
        tokio::time::timeout(std::time::Duration::from_secs(10), completion)
            .await
            .unwrap()
            .unwrap();
        assert!(witness.is_complete());
        drop(generation); // Original event consumer stayed alive throughout cancellation/exit.
    }
}

#[cfg(test)]
mod gguf_role_execution_tests {
    use super::*;
    use crate::model_cache::{
        ModelCache,
        gguf_execution_tests::{MODEL, limits, plan, publish},
    };
    #[test]
    fn executable_gguf_still_requires_coverage_of_new_sidecar_roles() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let files = [("model-Q8_0.gguf", MODEL)];
        let package = publish(&cache, plan(&[files[0].0], &[], &[], &files), &files);
        assert!(package.is_executable());
        let request = package
            .request()
            .clone()
            .with_sidecars(Some(vec!["eagle3".into()]))
            .unwrap();
        assert!(!package.plan().covers_request(&request));
        assert!(
            !package_satisfies_remote(&package, &request),
            "executable GGUF must still augment its actual requested artifact roles"
        );
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod lifecycle_tests;
