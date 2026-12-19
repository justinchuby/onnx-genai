use crate::{EvictionPolicy, ModelSpec};
use nxrt_engine::EngineConfig;
#[cfg(test)]
use nxrt_engine::FimConfig;
#[cfg(feature = "native-backend")]
pub use nxrt_serving::state::parse_native_device;
pub use nxrt_serving::state::{ParallelWorkerCount, parse_kv_cache_dtype};
#[cfg(test)]
pub use nxrt_serving::state::{ServerMemoryAuthorities, build_handle_with_authorities};
use nxrt_serving::{Runtime, RuntimeConfig};
use std::{path::Path, sync::Arc};
#[derive(Clone)]
pub struct AppState {
    pub runtime: Runtime,
    pub(crate) replays: crate::replay::ReplayRegistry,
    pub(crate) video_jobs: crate::video_jobs::VideoJobStore,
    pub(crate) config: HttpConfig,
}

/// Only HTTP policy is stored alongside the shared runtime. Inference
/// limits and metrics have a single owner even after a model reload.
#[derive(Clone)]
pub(crate) struct HttpConfig {
    pub(crate) endpoint_metrics: bool,
    pub(crate) sse_ping_interval: crate::SsePingInterval,
    pub(crate) api_keys: crate::ApiKeys,
    pub(crate) cors: crate::CorsPolicy,
    pub(crate) node_id: String,
    pub(crate) endpoint_props: bool,
    pub(crate) enable_admin_endpoints: bool,
    pub(crate) enable_debug_endpoints: bool,
    pub(crate) enable_model_management_endpoints: bool,
}
impl std::ops::Deref for AppState {
    type Target = Runtime;
    fn deref(&self) -> &Runtime {
        &self.runtime
    }
}
#[cfg(test)]
impl std::ops::DerefMut for AppState {
    fn deref_mut(&mut self) -> &mut Runtime {
        &mut self.runtime
    }
}
/// Resolve a default node identifier for the §34 cluster router's node-status
/// contract. This is a NODE-level id, independent of any loaded model.
///
/// Resolution order: the host's name (`HOSTNAME`/`COMPUTERNAME`), else a stable
/// random `node-<hex>` id generated from the OS CSPRNG. Never derived from a model.
pub fn default_node_id() -> String {
    if let Some(host) = std::env::var_os("HOSTNAME")
        .or_else(|| std::env::var_os("COMPUTERNAME"))
        .and_then(|value| value.into_string().ok())
    {
        let host = host.trim();
        if !host.is_empty() {
            return host.to_string();
        }
    }
    let mut bytes = [0_u8; 8];
    if getrandom::fill(&mut bytes).is_ok() {
        return format!("node-{}", hex(&bytes));
    }
    "node".to_string()
}

fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    #[cfg(test)]
    pub(crate) model_load_observer: Option<crate::registry::ModelLoadObserver>,
    /// Default output constraint, resolved before request validation.
    pub output_constraint: Option<crate::OutputConstraintDefault>,
    /// Runtime Prometheus endpoint switch, independent of the build feature.
    pub endpoint_metrics: bool,
    /// Server-owned measurement authority retained across model unload/reload.
    pub execution_metrics: Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
    pub sse_ping_interval: crate::SsePingInterval,
    pub api_keys: crate::ApiKeys,
    pub cors: crate::CorsPolicy,
    /// Node-level identifier reported by `GET /v1/status` for the cluster router
    /// (§34.8). Independent of any model; defaults to the hostname or a generated id.
    pub node_id: String,
    pub max_output_tokens: usize,
    pub max_transcription_input_tokens: std::num::NonZeroUsize,
    pub max_transcription_prompt_bytes: std::num::NonZeroUsize,
    pub max_transcription_template_operations: std::num::NonZeroU64,
    pub max_transcription_frames: std::num::NonZeroUsize,
    /// Maximum raw decoded PCM work and resident PCM bytes per audio decode.
    pub max_decoded_audio_bytes: std::num::NonZeroUsize,
    pub max_transcription_text_bytes: std::num::NonZeroUsize,
    pub realtime: crate::realtime::RealtimeLimits,
    /// Enable the upstream POST /props acknowledgement; no mutation schema exists upstream.
    pub endpoint_props: bool,
    /// Enable owned Hub package downloads and deletion in this directory.
    pub model_cache_dir: Option<std::path::PathBuf>,
    pub model_cache_max_bytes: std::num::NonZeroU64,
    pub model_cache_max_files: std::num::NonZeroUsize,
    pub model_cache_max_models: std::num::NonZeroUsize,
    pub model_downloads: std::num::NonZeroUsize,

    /// Expose `<model>@plain`, `<model>@mtp`, etc. virtual aliases in `/v1/models`.
    pub speculative_aliases: bool,
    /// Maximum logical prompts and expanded prompt-count times n samples per request.
    pub max_completion_prompts: std::num::NonZeroUsize,
    pub max_infill_files: std::num::NonZeroUsize,
    pub max_infill_filename_bytes: std::num::NonZeroUsize,
    pub max_infill_context_bytes: std::num::NonZeroUsize,
    pub max_infill_template_operations: std::num::NonZeroU64,
    /// Per query/document pair input budget for non-generative scoring.
    pub max_rerank_input_tokens: std::num::NonZeroUsize,
    /// Maximum document count in one scoring request.
    pub max_rerank_documents: std::num::NonZeroUsize,
    /// Unique encoded image bytes retained by one reranking request.
    pub max_rerank_media_bytes: std::num::NonZeroUsize,
    /// Unique encoded image bytes retained by one SystemOne request.
    pub max_decision_media_bytes: std::num::NonZeroUsize,
    /// Maximum tokens per decision prompt variant.
    pub max_decision_input_tokens: std::num::NonZeroUsize,
    /// Maximum rendered prompt bytes before decision tokenization.
    pub max_decision_prompt_bytes: std::num::NonZeroUsize,
    /// Maximum Jinja interpreter operations per decision variant.
    pub max_decision_template_operations: std::num::NonZeroU64,
    /// Maximum questions per SystemOne request.
    pub max_decision_questions: std::num::NonZeroUsize,
    /// Maximum options per question, independent of the model's own bound.
    pub max_decision_options: std::num::NonZeroUsize,
    /// Maximum catalogued retained/live resumable generations; payload storage is allocated lazily.
    /// Also admits at most eight times this many response bodies across all
    /// conversations, including readers of entries already evicted or replaced.
    pub max_replay_streams: usize,
    /// Maximum retained SSE bytes per conversation (older prefixes are evicted).
    pub replay_buffer_bytes: usize,
    /// Reasoning effort applied when a request omits `reasoning_effort`
    /// (`--default-reasoning-effort`). `None` leaves the model's own default in
    /// place, which for a reasoning model is often maximal — enough for an
    /// agent client that never sends the field to spend a whole token budget
    /// thinking and return no answer. An explicit request value always wins.
    pub default_reasoning_effort: Option<crate::types::ReasoningEffort>,
    /// Protocol-aware operator defaults; chat -1 inherits, raw -1 is unlimited.
    pub reasoning_defaults: crate::ReasoningDefaults,
    pub max_sessions: usize,
    /// Maximum generation requests admitted to the driver, including active and queued work.
    pub max_queue_depth: usize,
    /// Number of distinct-session ORT engine workers. `1` preserves the
    /// historical single-owner execution path exactly.
    pub parallel: ParallelWorkerCount,
    /// Operator-requested maximum continuous-batch width (`--max-batch`). `None`
    /// leaves the server default in place and clamps silently to what the decode
    /// path can honor. `Some(n)` with `n > 1` on a backend that cannot batch is a
    /// hard startup refusal rather than a silent no-op — see
    /// [`nxrt_serving::state::enforce_requested_max_batch`].
    pub max_batch: Option<usize>,
    /// Enable the /v1/debug/* introspection endpoints. Off by default; enable with
    /// `--enable-debug-endpoints` or `ONNX_GENAI_DEBUG_ENDPOINTS=1`. These endpoints
    /// expose server internals and should only be used on loopback-bound instances or
    /// behind an authenticated reverse proxy.
    pub enable_debug_endpoints: bool,
    /// Enable the /v1/admin/models/* runtime model-management endpoints. Off by
    /// default; enable with `--enable-admin-endpoints` or `ONNX_GENAI_ADMIN_ENDPOINTS=1`.
    /// These endpoints load and unload models at runtime and should only be exposed
    /// on loopback-bound instances or behind an authenticated reverse proxy.
    pub enable_admin_endpoints: bool,
    /// Explicitly enable the llama.cpp-compatible `/models/load` and
    /// `/models/unload` endpoints independently of `/v1/admin/*`. Off by default
    /// for programmatic embedders even when `model_cache_dir` is configured;
    /// also enabled whenever [`Self::enable_admin_endpoints`] is `true`.
    pub enable_model_management_endpoints: bool,
    /// Start declared adapters disabled instead of applying all at scale 1.
    pub lora_init_without_apply: bool,
    /// Operator directory enabling llama.cpp slot state actions.
    pub slot_save_path: Option<std::path::PathBuf>,
    pub slot_save_max_file_bytes: std::num::NonZeroU64,
    pub slot_save_max_total_bytes: std::num::NonZeroU64,
    pub slot_save_max_files: std::num::NonZeroUsize,
    /// Maximum number of models kept loaded in memory at once. `None` (the default)
    /// means unlimited. When set, loading an additional model beyond the cap evicts
    /// the least-recently-used loaded model (never dropping below one model).
    pub max_loaded_models: Option<usize>,
    /// Maximum combined resident memory budget (in bytes) across loaded models.
    /// `None` (the default) means unlimited. When set, idle unpinned models are
    /// evicted in LRU order before and after loading a new model; if all loaded
    /// models are pinned or serving in-flight requests, admission returns 503.
    pub max_loaded_memory_bytes: Option<u64>,
    /// Optional multi-model configuration source (`--models-config` or
    /// `--models-dir`) used by `POST /v1/admin/reload`.
    pub reload_source: Option<crate::models_config::ModelReloadSource>,
    /// Policy used to pick an eviction victim when `max_loaded_models` is exceeded.
    pub eviction_policy: EvictionPolicy,
    /// Engine configuration, including KV cache storage dtype.
    pub engine_config: EngineConfig,
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    pub apple_plan: Option<Arc<nxrt_apple_placement::fleet::FleetPlan>>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let defaults = RuntimeConfig::default();
        Self {
            #[cfg(test)]
            model_load_observer: None,
            output_constraint: defaults.output_constraint,
            endpoint_metrics: true,
            execution_metrics: defaults.execution_metrics,
            sse_ping_interval: Default::default(),
            api_keys: Default::default(),
            cors: Default::default(),
            node_id: default_node_id(),
            max_output_tokens: defaults.max_output_tokens,
            max_transcription_input_tokens: defaults.max_transcription_input_tokens,
            max_transcription_prompt_bytes: defaults.max_transcription_prompt_bytes,
            max_transcription_template_operations: defaults.max_transcription_template_operations,
            max_transcription_frames: defaults.max_transcription_frames,
            max_decoded_audio_bytes: defaults.max_decoded_audio_bytes,
            max_transcription_text_bytes: defaults.max_transcription_text_bytes,
            realtime: defaults.realtime,
            endpoint_props: false,
            model_cache_dir: defaults.model_cache_dir,
            model_cache_max_bytes: defaults.model_cache_max_bytes,
            model_cache_max_files: defaults.model_cache_max_files,
            model_cache_max_models: defaults.model_cache_max_models,
            model_downloads: defaults.model_downloads,
            speculative_aliases: defaults.speculative_aliases,
            max_completion_prompts: defaults.max_completion_prompts,
            max_infill_files: defaults.max_infill_files,
            max_infill_filename_bytes: defaults.max_infill_filename_bytes,
            max_infill_context_bytes: defaults.max_infill_context_bytes,
            max_infill_template_operations: defaults.max_infill_template_operations,
            max_rerank_input_tokens: defaults.max_rerank_input_tokens,
            max_rerank_documents: defaults.max_rerank_documents,
            max_rerank_media_bytes: defaults.max_rerank_media_bytes,
            max_decision_media_bytes: defaults.max_decision_media_bytes,
            max_decision_input_tokens: defaults.max_decision_input_tokens,
            max_decision_prompt_bytes: defaults.max_decision_prompt_bytes,
            max_decision_template_operations: defaults.max_decision_template_operations,
            max_decision_questions: defaults.max_decision_questions,
            max_decision_options: defaults.max_decision_options,
            max_replay_streams: 16,
            replay_buffer_bytes: defaults.output_buffer_bytes,
            default_reasoning_effort: defaults.default_reasoning_effort,
            reasoning_defaults: defaults.reasoning_defaults,
            max_sessions: defaults.max_sessions,
            max_queue_depth: defaults.max_queue_depth,
            parallel: defaults.parallel,
            max_batch: defaults.max_batch,
            enable_debug_endpoints: false,
            enable_admin_endpoints: false,
            enable_model_management_endpoints: false,
            lora_init_without_apply: defaults.lora_init_without_apply,
            slot_save_path: defaults.slot_save_path,
            slot_save_max_file_bytes: defaults.slot_save_max_file_bytes,
            slot_save_max_total_bytes: defaults.slot_save_max_total_bytes,
            slot_save_max_files: defaults.slot_save_max_files,
            max_loaded_models: defaults.max_loaded_models,
            max_loaded_memory_bytes: defaults.max_loaded_memory_bytes,
            reload_source: defaults.reload_source,
            eviction_policy: defaults.eviction_policy,
            engine_config: defaults.engine_config,
            #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
            apple_plan: None,
        }
    }
}
impl ServerConfig {
    #[allow(
        clippy::needless_update,
        reason = "Cargo can enable the serving test observer on a non-test HTTP build via feature unification"
    )]
    pub fn runtime_config(&self) -> RuntimeConfig {
        RuntimeConfig {
            #[cfg(test)]
            model_load_observer: self.model_load_observer.clone(),
            output_constraint: self.output_constraint.clone(),
            execution_metrics: self.execution_metrics.clone(),
            max_output_tokens: self.max_output_tokens,
            max_transcription_input_tokens: self.max_transcription_input_tokens,
            max_transcription_prompt_bytes: self.max_transcription_prompt_bytes,
            max_transcription_template_operations: self.max_transcription_template_operations,
            max_transcription_frames: self.max_transcription_frames,
            max_decoded_audio_bytes: self.max_decoded_audio_bytes,
            max_transcription_text_bytes: self.max_transcription_text_bytes,
            realtime: self.realtime.clone(),
            model_cache_dir: self.model_cache_dir.clone(),
            model_cache_max_bytes: self.model_cache_max_bytes,
            model_cache_max_files: self.model_cache_max_files,
            model_cache_max_models: self.model_cache_max_models,
            model_downloads: self.model_downloads,
            speculative_aliases: self.speculative_aliases,
            max_completion_prompts: self.max_completion_prompts,
            max_infill_files: self.max_infill_files,
            max_infill_filename_bytes: self.max_infill_filename_bytes,
            max_infill_context_bytes: self.max_infill_context_bytes,
            max_infill_template_operations: self.max_infill_template_operations,
            max_rerank_input_tokens: self.max_rerank_input_tokens,
            max_rerank_documents: self.max_rerank_documents,
            max_rerank_media_bytes: self.max_rerank_media_bytes,
            max_decision_media_bytes: self.max_decision_media_bytes,
            max_decision_input_tokens: self.max_decision_input_tokens,
            max_decision_prompt_bytes: self.max_decision_prompt_bytes,
            max_decision_template_operations: self.max_decision_template_operations,
            max_decision_questions: self.max_decision_questions,
            max_decision_options: self.max_decision_options,
            output_buffer_bytes: self.replay_buffer_bytes,
            default_reasoning_effort: self.default_reasoning_effort,
            reasoning_defaults: self.reasoning_defaults.clone(),
            max_sessions: self.max_sessions,
            max_queue_depth: self.max_queue_depth,
            parallel: self.parallel,
            max_batch: self.max_batch,
            lora_init_without_apply: self.lora_init_without_apply,
            slot_save_path: self.slot_save_path.clone(),
            slot_save_max_file_bytes: self.slot_save_max_file_bytes,
            slot_save_max_total_bytes: self.slot_save_max_total_bytes,
            slot_save_max_files: self.slot_save_max_files,
            max_loaded_models: self.max_loaded_models,
            max_loaded_memory_bytes: self.max_loaded_memory_bytes,
            reload_source: self.reload_source.clone(),
            eviction_policy: self.eviction_policy,
            engine_config: self.engine_config.clone(),
            #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
            placement_plan: self
                .apple_plan
                .clone()
                .map(|p| Arc::new(ApplePlan(p)) as Arc<dyn nxrt_serving::state::PlacementPlan>),
            #[cfg(not(all(feature = "ane", target_os = "macos", target_arch = "aarch64")))]
            placement_plan: None,
            ..Default::default()
        }
    }
    fn validate(self) -> anyhow::Result<Self> {
        anyhow::ensure!(
            self.max_replay_streams > 0,
            "max_replay_streams must be greater than zero"
        );
        anyhow::ensure!(
            crate::replay::reader_capacity(self.max_replay_streams).is_some(),
            "max_replay_streams exceeds replay reader semaphore capacity; reduce max_replay_streams"
        );
        anyhow::ensure!(
            self.replay_buffer_bytes > 0,
            "replay_buffer_bytes must be greater than zero"
        );
        anyhow::ensure!(
            self.max_replay_streams
                .checked_mul(self.replay_buffer_bytes)
                .is_some(),
            "max_replay_streams * replay_buffer_bytes overflows the host address range; reduce the replay cache limits"
        );
        if self.node_id.trim().is_empty() {
            anyhow::bail!("node_id must not be empty");
        }
        Ok(self)
    }
}
impl AppState {
    pub fn load(model_dir: &Path, model_id: Option<String>) -> anyhow::Result<Self> {
        Self::load_with_config(model_dir, model_id, ServerConfig::default())
    }
    pub fn load_with_config(
        model_dir: &Path,
        model_id: Option<String>,
        config: ServerConfig,
    ) -> anyhow::Result<Self> {
        let config = config.validate()?;
        let runtime = Runtime::load_with_config(model_dir, model_id, config.runtime_config())?;
        Self::from_runtime(runtime, config)
    }
    pub fn load_from_specs(specs: Vec<ModelSpec>, config: ServerConfig) -> anyhow::Result<Self> {
        let config = config.validate()?;
        let runtime = Runtime::load_from_specs(specs, config.runtime_config())?;
        Self::from_runtime(runtime, config)
    }
    pub(crate) fn from_runtime(runtime: Runtime, config: ServerConfig) -> anyhow::Result<Self> {
        let config = config.validate()?;
        Ok(Self {
            runtime,
            replays: crate::replay::ReplayRegistry::new(
                config.max_replay_streams,
                config.replay_buffer_bytes,
            )?,
            video_jobs: crate::video_jobs::VideoJobStore::new(),
            config: HttpConfig {
                endpoint_metrics: config.endpoint_metrics,
                sse_ping_interval: config.sse_ping_interval,
                api_keys: config.api_keys,
                cors: config.cors,
                node_id: config.node_id,
                endpoint_props: config.endpoint_props,
                enable_admin_endpoints: config.enable_admin_endpoints,
                enable_debug_endpoints: config.enable_debug_endpoints,
                enable_model_management_endpoints: config.enable_model_management_endpoints,
            },
        })
    }

    pub fn model_id(&self) -> String {
        self.runtime.model_id()
    }
}
#[cfg(test)]
impl AppState {
    /// Replace the fim_config of the default (sole) loaded model.
    ///
    /// Used in tests that need FIM without a real model that declares FIM tokens.
    pub(crate) fn with_default_fim_config(self, fim_config: Option<FimConfig>) -> Self {
        self.registry.set_default_fim_config(fim_config);
        self
    }
}
#[cfg(test)]
mod replay_configuration_tests {
    use super::ServerConfig;

    #[test]
    fn replay_reader_limit_is_validated_with_server_configuration() {
        let configuration = ServerConfig {
            max_replay_streams: usize::MAX,
            replay_buffer_bytes: 1,
            ..Default::default()
        };
        let error = configuration.validate().err().unwrap().to_string();
        assert!(error.contains("max_replay_streams") && error.contains("reduce"));
    }
}

#[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
#[derive(Debug)]
struct ApplePlan(Arc<nxrt_apple_placement::fleet::FleetPlan>);
#[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
impl nxrt_serving::state::PlacementPlan for ApplePlan {
    fn model_count(&self) -> usize {
        self.0.models.len()
    }
    fn configure(
        &self,
        id: &str,
        path: &Path,
        config: &mut EngineConfig,
    ) -> anyhow::Result<Option<std::num::NonZeroUsize>> {
        self.0.configure(id, path, config)
    }
    fn check_identity(&self, id: &str, identity: Option<[u8; 32]>) -> anyhow::Result<()> {
        self.0.check_identity(id, identity)
    }
}
#[cfg(all(test, feature = "ane", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn apple_plan_keeps_calibrated_workers_local_and_rejects_conflicts() -> anyhow::Result<()> {
    use nxrt_engine::NativeDecodeDevice;
    use nxrt_serving::state::selected_model_config;
    let dir = tempfile::tempdir()?;
    let spec = ModelSpec {
        id: "paired".into(),
        path: Arc::from(dir.path()),
        package_variant: None,
        eager: false,
        warmup: false,
        pinned: false,
        preset: None,
    };
    let mut global = ServerConfig::default();
    global.engine_config.native_device = Some(NativeDecodeDevice::Plugin {
        library: "trusted.dylib".into(),
        registration_name: None,
        session_options: Default::default(),
        provider_name: "ml_drift:metal".into(),
        require_full_graph: true,
        dimension_overrides: vec![],
        plugin_host_resources: Some(nxrt_engine::NativePluginHostResources::MappedWeights),
    });
    global.apple_plan = Some(Arc::new(serde_json::from_value(serde_json::json!({
        "ane_weight_bytes":0,
        "models":[{"id":"paired","path":dir.path().canonicalize()?,"identity":vec![0;32],
        "context":512,"prompt_rows":84,"route":"drift","workers":2}]
    }))?));
    let local = selected_model_config(&spec, &global.runtime_config())?;
    assert_eq!(local.parallel.get(), 2);
    assert!(matches!(global.parallel, ParallelWorkerCount::Auto));
    global.parallel = local.parallel;
    assert_eq!(
        selected_model_config(&spec, &global.runtime_config())?
            .parallel
            .get(),
        2
    );
    global.parallel = ParallelWorkerCount::ONE;
    assert!(
        selected_model_config(&spec, &global.runtime_config())
            .unwrap_err()
            .to_string()
            .contains("--parallel")
    );
    Ok(())
}
