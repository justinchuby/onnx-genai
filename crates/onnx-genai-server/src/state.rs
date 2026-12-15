use onnx_genai_engine::response_template;
use std::{
    collections::HashMap,
    path::Path,
    sync::{Arc, Mutex},
};

use anyhow::Context;
#[cfg(feature = "native-backend")]
use onnx_genai_engine::NativeDecodeDevice;
use onnx_genai_engine::{
    DeviceCompatibilityDomain, DeviceMemoryAuthority, KvDType, MappedGrowthMetrics,
    MemoryAuthorityProvider, ProcessMemoryManager, ResourceLimit,
};
use onnx_genai_engine::{Engine, EngineConfig};
use onnx_genai_model_io::ChatTemplate;
use onnx_genai_model_io::{ModelDirectory, PipelineModelDirectory};

#[cfg(test)]
use onnx_genai_engine::FimConfig;

use crate::{
    driver::EngineDriver,
    models_config::ModelSpec,
    registry::{EvictionPolicy, ModelHandle, ModelHandleParts, ModelRegistry},
    session::SessionRegistry,
};

pub(crate) const DEFAULT_MAX_OUTPUT_TOKENS: usize = 4096;
const DEFAULT_MAX_SESSIONS: usize = 256;
const DEFAULT_MAX_QUEUE_DEPTH: usize = 256;
const DEFAULT_MAX_BATCH: usize = 4;

/// Public llama.cpp slot policy. Negative CLI values select Auto, resolved to
/// four independent owner-thread executors (not shared KV or intra-op threads).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParallelWorkerCount {
    #[default]
    Auto,
    Fixed(std::num::NonZeroUsize),
}
impl ParallelWorkerCount {
    pub const ONE: Self = Self::Fixed(std::num::NonZeroUsize::MIN);
    pub fn new(value: usize) -> Result<Self, String> {
        let count = std::num::NonZeroUsize::new(value)
            .ok_or_else(|| "--parallel must be nonzero; use a negative value for automatic selection or a positive worker count".to_string())?;
        Ok(Self::Fixed(count))
    }
    pub const fn get(self) -> usize {
        match self {
            Self::Auto => 4,
            Self::Fixed(value) => value.get(),
        }
    }
}
impl std::str::FromStr for ParallelWorkerCount {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let parsed = value.parse::<i32>().map_err(|_| format!("invalid --parallel {value:?}; use a signed 32-bit integer: negative selects automatic owners, positive selects an exact count; zero is invalid"))?;
        if parsed < 0 {
            return Ok(Self::Auto);
        }
        Self::new(
            usize::try_from(parsed).map_err(|_| {
                format!("--parallel {value} does not fit the platform worker count")
            })?,
        )
    }
}

impl serde::Serialize for ParallelWorkerCount {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => serializer.serialize_str("auto"),
            Self::Fixed(count) => serializer.serialize_u64(count.get() as u64),
        }
    }
}

#[derive(Debug)]
pub(crate) struct ServerMemoryAuthorities {
    effective_limit: Mutex<ResourceLimit>,
    host_authority: Mutex<Option<onnx_genai_engine::HostMemoryAuthority>>,
    authorities: Mutex<HashMap<DeviceCompatibilityDomain, DeviceMemoryAuthority>>,
    process_memory_manager: ProcessMemoryManager,
}

impl ServerMemoryAuthorities {
    pub(crate) fn new(configured_limit: ResourceLimit) -> Self {
        Self {
            effective_limit: Mutex::new(configured_limit),
            host_authority: Mutex::new(None),
            authorities: Mutex::new(HashMap::new()),
            process_memory_manager: ProcessMemoryManager::new()
                .expect("process memory manager identity is available"),
        }
    }

    pub(crate) fn configured_limit(&self) -> anyhow::Result<ResourceLimit> {
        self.effective_limit
            .lock()
            .map(|limit| *limit)
            .map_err(|_| anyhow::anyhow!("server device-limit lock poisoned"))
    }

    pub(crate) fn aggregate_vram(&self) -> anyhow::Result<Option<(u64, u64, u64)>> {
        let authorities = self
            .authorities
            .lock()
            .map_err(|_| anyhow::anyhow!("server device-authority registry lock poisoned"))?;
        if authorities.is_empty() {
            return Ok(None);
        }
        let used = authorities.values().fold(0_u64, |total, authority| {
            total.saturating_add(authority.used_bytes())
        });
        let limit = authorities.values().fold(0_u64, |total, authority| {
            total.saturating_add(authority.limit_bytes())
        });
        Ok(Some((used, limit, limit.saturating_sub(used))))
    }

    pub(crate) fn aggregate_growth_metrics(&self) -> anyhow::Result<Option<MappedGrowthMetrics>> {
        let authorities = self
            .authorities
            .lock()
            .map_err(|_| anyhow::anyhow!("server device-authority registry lock poisoned"))?;
        if authorities.is_empty() {
            return Ok(None);
        }
        let mut total = MappedGrowthMetrics::default();
        for authority in authorities.values() {
            let metrics = authority.growth_metrics();
            total.attempts = total.attempts.saturating_add(metrics.attempts);
            total.bytes_transferred = total
                .bytes_transferred
                .saturating_add(metrics.bytes_transferred);
            total.failures = total.failures.saturating_add(metrics.failures);
            total.rollbacks = total.rollbacks.saturating_add(metrics.rollbacks);
            total.weight_mapped = total.weight_mapped.saturating_add(metrics.weight_mapped);
            total.kv_mapped = total.kv_mapped.saturating_add(metrics.kv_mapped);
            total.workspace_mapped = total
                .workspace_mapped
                .saturating_add(metrics.workspace_mapped);
            total.total_owned = total.total_owned.saturating_add(metrics.total_owned);
            total.live_holders = total.live_holders.saturating_add(metrics.live_holders);
            total.mapped_bytes = total.mapped_bytes.saturating_add(metrics.mapped_bytes);
            total.total_allowance_bytes = total
                .total_allowance_bytes
                .saturating_add(metrics.total_allowance_bytes);
        }
        Ok(Some(total))
    }

    /// Atomically apply one operator policy to every device authority.
    ///
    /// The server flag is process-wide, so the scope is deliberately all
    /// devices. Validation completes for every ledger before any mutation.
    pub(crate) fn reconfigure_limit(&self, limit: ResourceLimit) -> anyhow::Result<()> {
        let mut effective = self
            .effective_limit
            .lock()
            .map_err(|_| anyhow::anyhow!("server device-limit lock poisoned"))?;
        let authorities = self
            .authorities
            .lock()
            .map_err(|_| anyhow::anyhow!("server device-authority registry lock poisoned"))?;
        let mut ordered = authorities.values().cloned().collect::<Vec<_>>();
        ordered.sort_by_key(|authority| authority.domain().to_string());
        // Resolve the policy against each device's REAL capacity (or an honest
        // "unknown") through the same engine machinery the decode governor uses
        // — never a fabricated 8 GiB constant (#947). A fraction of an unmeasured
        // device is unknown and cannot be resolved; an explicit byte limit is
        // honoured on every device regardless.
        let resolved_limits = ordered
            .iter()
            .map(|authority| {
                let cuda_device_index = match authority.domain() {
                    DeviceCompatibilityDomain::Cuda(index) => Some(*index),
                    DeviceCompatibilityDomain::Host
                    | DeviceCompatibilityDomain::Accelerator { .. } => None,
                };
                // `None` means the limit was a fraction/auto of a device capacity
                // that could not be measured: it is unknown, not a number (#947).
                // We do not fabricate a ceiling. Matching the engine governor's
                // own `set_vram_limit` — which leaves an unmeasured device
                // authority untouched rather than pushing a fabricated number —
                // this authority's advisory ceiling is left unchanged (`None`
                // below) instead of refusing the whole reconfigure. An explicit
                // byte limit still resolves to `Some` and is enforced on every
                // device, measurable or not.
                onnx_genai_engine::resolve_device_vram_limit_bytes(limit, cuda_device_index)
            })
            .collect::<anyhow::Result<Vec<Option<u64>>>>()?;
        let _mapped_growth = ordered
            .iter()
            .map(DeviceMemoryAuthority::pause_mapped_growth)
            .collect::<Result<Vec<_>, _>>()?;
        let guards = ordered
            .iter()
            .map(DeviceMemoryAuthority::pause_reconfiguration)
            .collect::<Vec<_>>();
        #[cfg(feature = "native-cuda")]
        let pool_gates = ordered
            .iter()
            .map(DeviceMemoryAuthority::physical_pool_operation_gate)
            .collect::<Vec<_>>();
        #[cfg(feature = "native-cuda")]
        let _pool_operations = pool_gates
            .iter()
            .map(|gate| {
                gate.write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
            })
            .collect::<Vec<_>>();
        let mut trim_plan = Vec::with_capacity(ordered.len());
        for ((authority, guard), resolved) in ordered
            .iter()
            .zip(&guards)
            .zip(resolved_limits.iter().copied())
        {
            // Unknown fractional limit: no new ceiling to fit under, nothing to
            // trim — the advisory ceiling stays as it is.
            let Some(resolved) = resolved else {
                trim_plan.push(None);
                continue;
            };
            let used = guard.used();
            let required = used.saturating_sub(resolved);
            let releasable = authority.releasable_unmapped_bytes();
            if required > releasable {
                anyhow::bail!(
                    "cannot satisfy lowered resource limit of {resolved} bytes: {} has {used} \
                     leased bytes but only {releasable} pooled-unmapped bytes are releasable",
                    authority.domain()
                );
            }
            trim_plan.push(Some(required));
        }
        for (((authority, guard), required), resolved) in ordered
            .iter()
            .zip(&guards)
            .zip(trim_plan.iter().copied())
            .zip(resolved_limits.iter().copied())
        {
            let (Some(required), Some(resolved)) = (required, resolved) else {
                continue;
            };
            let released = authority.trim_unmapped_bytes(required)?;
            if released < required || guard.used() > resolved {
                anyhow::bail!(
                    "could not complete lowered resource limit of {resolved} bytes for {}: \
                     planned to release {required} pooled bytes, released {released}, and {} \
                     bytes remain leased; limits and server policy remain unchanged",
                    authority.domain(),
                    guard.used()
                );
            }
        }
        for (guard, resolved) in guards.iter().zip(resolved_limits.iter().copied()) {
            let Some(resolved) = resolved else {
                continue;
            };
            let result = guard.try_set_limit(resolved);
            debug_assert!(
                result.is_ok(),
                "claims are paused and usage was prevalidated"
            );
        }
        *effective = limit;
        Ok(())
    }
}

impl MemoryAuthorityProvider for ServerMemoryAuthorities {
    fn host_authority(
        &self,
        host_bytes: u64,
        disk_bytes: u64,
    ) -> anyhow::Result<onnx_genai_engine::HostMemoryAuthority> {
        let mut authority=self.host_authority.lock().map_err(|_|anyhow::anyhow!("server Host/Disk authority lock is poisoned; restart the server to rebuild its canonical memory policy"))?;
        if let Some(existing) = authority.as_ref() {
            anyhow::ensure!(
                existing.host_limit() == host_bytes && existing.disk_limit() == disk_bytes,
                "model Host/Disk limits ({host_bytes}/{disk_bytes} bytes) conflict with the canonical server limits ({}/{} bytes); configure --host-ram-limit and --disk-spill-limit once at server launch",
                existing.host_limit(),
                existing.disk_limit()
            );
            return Ok(existing.clone());
        }
        let resolved = onnx_genai_engine::HostMemoryAuthority::new(host_bytes, disk_bytes);
        *authority = Some(resolved.clone());
        Ok(resolved)
    }

    fn process_memory_manager(&self) -> ProcessMemoryManager {
        self.process_memory_manager.clone()
    }

    fn validate_limit(
        &self,
        domain: &DeviceCompatibilityDomain,
        requested: ResourceLimit,
    ) -> anyhow::Result<()> {
        let effective = self
            .effective_limit
            .lock()
            .map_err(|_| anyhow::anyhow!("server device-limit lock poisoned"))?;
        if requested != *effective {
            anyhow::bail!(
                "model device limit {} conflicts with server device-authority limit {} for {}; \
                 configure --vram-limit once at server launch instead of per model",
                describe_limit(requested),
                describe_limit(*effective),
                domain
            );
        }
        Ok(())
    }

    fn authority(
        &self,
        domain: &DeviceCompatibilityDomain,
        resolved_limit_bytes: u64,
    ) -> anyhow::Result<DeviceMemoryAuthority> {
        let mut authorities = self
            .authorities
            .lock()
            .map_err(|_| anyhow::anyhow!("server device-authority registry lock poisoned"))?;
        if let Some(authority) = authorities.get(domain) {
            if authority.limit_bytes() != resolved_limit_bytes {
                anyhow::bail!(
                    "resolved model device limit {resolved_limit_bytes} bytes conflicts with \
                     existing server device-authority limit {} bytes for {}",
                    authority.limit_bytes(),
                    domain
                );
            }
            return Ok(authority.clone());
        }
        let authority = DeviceMemoryAuthority::new(domain.clone(), resolved_limit_bytes);
        authorities.insert(domain.clone(), authority.clone());
        Ok(authority)
    }
}

fn describe_limit(limit: ResourceLimit) -> String {
    match limit {
        ResourceLimit::Auto => "auto".to_string(),
        ResourceLimit::Bytes(bytes) => format!("{bytes} bytes"),
        ResourceLimit::Fraction(fraction) => format!("{fraction} of detected capacity"),
    }
}

/// Parse a user-supplied KV cache dtype string.
///
/// Extends `KvDType::from_metadata_name` with the terse `"f32"` alias that is
/// the canonical default for the `--kv-cache-dtype` flag.
pub fn parse_kv_cache_dtype(s: &str) -> Result<KvDType, String> {
    let lower = s.trim().to_ascii_lowercase();
    let normalised = match lower.as_str() {
        "f32" => "float32",
        other => other,
    };
    KvDType::from_metadata_name(normalised).map_err(|_| {
        format!("invalid KV cache dtype '{s}'; accepted values: f32, int8, fp8_e4m3fn, fp8_e5m2")
    })
}

/// Parse a native decoder device as `cpu`, `cuda`, or `cuda:<index>`.
#[cfg(feature = "native-backend")]
pub fn parse_native_device(s: &str) -> Result<NativeDecodeDevice, String> {
    let value = s.trim().to_ascii_lowercase();
    if value == "cpu" {
        return Ok(NativeDecodeDevice::Cpu);
    }
    if value == "cuda" {
        return parse_native_cuda_device(None);
    }
    if let Some(index) = value.strip_prefix("cuda:") {
        let index = index
            .parse::<u32>()
            .map_err(|_| format!("invalid native device '{s}'; CUDA index must be a u32"))?;
        return parse_native_cuda_device(Some(index));
    }
    Err(format!(
        "invalid native device '{s}'; accepted values: cpu, cuda, cuda:<index>"
    ))
}

#[cfg(feature = "native-cuda")]
fn parse_native_cuda_device(index: Option<u32>) -> Result<NativeDecodeDevice, String> {
    Ok(NativeDecodeDevice::Cuda { index })
}

#[cfg(all(feature = "native-backend", not(feature = "native-cuda")))]
fn parse_native_cuda_device(_index: Option<u32>) -> Result<NativeDecodeDevice, String> {
    Err(
        "native CUDA requires the 'native-cuda' feature, which this build of onnx-genai-server \
         does not have (it already implies 'native-backend'); rebuild with \
         `--features native-cuda`, or use `--native-device cpu`"
            .to_string(),
    )
}

#[derive(Clone)]
pub struct AppState {
    pub(crate) registry: ModelRegistry,
    pub(crate) model_manager: Option<crate::model_management::ModelManager>,
    pub(crate) replays: crate::replay::ReplayRegistry,
    pub(crate) sessions: SessionRegistry,
    pub(crate) completion_controls: crate::completion_control::CompletionControls,
    pub(crate) slot_storage: Option<Arc<crate::slot_storage::SlotStorage>>,
    pub(crate) video_jobs: crate::video_jobs::VideoJobStore,
    pub(crate) config: ServerConfig,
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
    pub execution_metrics: Arc<onnx_genai_engine::execution_metrics::ExecutionMetrics>,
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
    /// [`enforce_requested_max_batch`].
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
}

impl Default for ServerConfig {
    fn default() -> Self {
        let decision = onnx_genai_engine::decision::DecisionLimits::default();
        Self {
            #[cfg(test)]
            model_load_observer: None,
            output_constraint: None,
            endpoint_metrics: true,
            execution_metrics: Arc::new(Default::default()),
            sse_ping_interval: crate::SsePingInterval::default(),
            api_keys: crate::ApiKeys::default(),
            cors: crate::CorsPolicy::default(),
            node_id: default_node_id(),
            max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            realtime: crate::realtime::RealtimeLimits::default(),
            endpoint_props: false,
            model_cache_dir: None,
            model_cache_max_bytes: std::num::NonZeroU64::new(64 * 1024 * 1024 * 1024).unwrap(),
            model_cache_max_files: std::num::NonZeroUsize::new(4096).unwrap(),
            model_cache_max_models: std::num::NonZeroUsize::new(128).unwrap(),
            model_downloads: std::num::NonZeroUsize::new(2).unwrap(),
            speculative_aliases: false,
            max_completion_prompts: std::num::NonZeroUsize::new(128)
                .expect("positive native prompt budget"),
            max_infill_files: std::num::NonZeroUsize::new(128).expect("positive infill file limit"),
            max_infill_filename_bytes: std::num::NonZeroUsize::new(4096)
                .expect("positive infill filename limit"),
            max_infill_context_bytes: std::num::NonZeroUsize::new(8 * 1024 * 1024)
                .expect("positive infill context limit"),
            max_infill_template_operations: std::num::NonZeroU64::new(100_000)
                .expect("positive infill operation limit"),
            max_rerank_input_tokens: std::num::NonZeroUsize::new(8192)
                .expect("positive default reranking token budget"),
            max_rerank_documents: std::num::NonZeroUsize::new(128)
                .expect("positive default reranking document budget"),
            max_rerank_media_bytes: std::num::NonZeroUsize::new(64 * 1024 * 1024).unwrap(),
            max_decision_media_bytes: std::num::NonZeroUsize::new(64 * 1024 * 1024).unwrap(),
            max_transcription_input_tokens:
                onnx_genai_engine::transcription::generative::PromptLimits::default()
                    .max_input_tokens,
            max_transcription_prompt_bytes:
                onnx_genai_engine::transcription::generative::PromptLimits::default()
                    .template
                    .max_output_bytes,
            max_transcription_template_operations:
                onnx_genai_engine::transcription::generative::PromptLimits::default()
                    .template
                    .max_operations,
            max_decoded_audio_bytes:
                onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY
                    .max_decoded_bytes,
            max_transcription_frames:
                onnx_genai_engine::transcription::TranscriptionLimits::default().max_frames,
            max_transcription_text_bytes:
                onnx_genai_engine::transcription::TranscriptionLimits::default().max_text_bytes,
            max_decision_input_tokens: decision.max_input_tokens,
            max_decision_prompt_bytes: decision.template.max_output_bytes,
            max_decision_template_operations: decision.template.max_operations,
            max_decision_questions: std::num::NonZeroUsize::new(64)
                .expect("positive decision question bound"),
            max_decision_options: std::num::NonZeroUsize::new(128)
                .expect("positive decision option bound"),
            max_replay_streams: 16,
            replay_buffer_bytes: 4 * 1024 * 1024,
            default_reasoning_effort: None,
            reasoning_defaults: crate::ReasoningDefaults::default(),
            max_sessions: DEFAULT_MAX_SESSIONS,
            max_queue_depth: DEFAULT_MAX_QUEUE_DEPTH,
            parallel: ParallelWorkerCount::default(),
            max_batch: None,
            enable_debug_endpoints: false,
            enable_admin_endpoints: false,
            enable_model_management_endpoints: false,
            lora_init_without_apply: false,
            slot_save_path: None,
            slot_save_max_file_bytes: std::num::NonZeroU64::new(4 * 1024 * 1024 * 1024)
                .expect("positive slot file bound"),
            slot_save_max_total_bytes: std::num::NonZeroU64::new(16 * 1024 * 1024 * 1024)
                .expect("positive slot directory bound"),
            slot_save_max_files: std::num::NonZeroUsize::new(128)
                .expect("positive slot file count"),
            max_loaded_models: None,
            max_loaded_memory_bytes: None,
            reload_source: None,
            eviction_policy: EvictionPolicy::Lru,
            engine_config: EngineConfig::default(),
        }
    }
}

impl ServerConfig {
    fn validate(mut self) -> anyhow::Result<Self> {
        // Server defaults must affect admission before an Engine is published,
        // including catalogs larger than the active composition capacity.
        self.engine_config.startup_lora_init_without_apply |= self.lora_init_without_apply;

        self.engine_config.audio_decode_limits = onnx_genai_preprocess::audio::AudioDecodeLimits {
            mp4_packet_staging: self.engine_config.audio_decode_limits.mp4_packet_staging,
            max_decoded_bytes: self.max_decoded_audio_bytes,
        };
        anyhow::ensure!(
            self.model_downloads.get() <= tokio::sync::Semaphore::MAX_PERMITS,
            "--model-downloads exceeds the supported concurrency bound {}; choose a smaller positive value",
            tokio::sync::Semaphore::MAX_PERMITS
        );
        if self.slot_save_path.is_some()
            && self.engine_config.native_state_files
                == onnx_genai_engine::NativeStateFilePolicy::Disabled
        {
            self.engine_config.native_state_files =
                onnx_genai_engine::NativeStateFilePolicy::WhenSupported;
        }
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
        if self.realtime.source_bytes.get() < 2 || self.realtime.write_timeout.is_zero() {
            anyhow::bail!(
                "realtime limits require source_bytes >= 2 and a positive write_timeout; allow at least one PCM16 sample and a bounded websocket writer"
            );
        }
        if self.max_output_tokens == 0 {
            anyhow::bail!("max_output_tokens must be greater than zero");
        }
        if self.max_sessions == 0 {
            anyhow::bail!("max_sessions must be greater than zero");
        }
        if self.max_queue_depth == 0 {
            anyhow::bail!("max_queue_depth must be greater than zero");
        }
        if self.max_batch == Some(0) {
            anyhow::bail!("max_batch must be greater than zero when set");
        }
        if self.max_loaded_models == Some(0) {
            anyhow::bail!("max_loaded_models must be greater than zero when set");
        }
        if self.max_loaded_memory_bytes == Some(0) {
            anyhow::bail!("max_loaded_memory_bytes must be greater than zero when set");
        }
        Ok(self)
    }
}
impl AppState {
    pub fn load(model_dir: &Path, model_id: Option<String>) -> anyhow::Result<Self> {
        Self::load_with_config(model_dir, model_id, ServerConfig::default())
    }

    /// Load a single model from `model_dir`, wrapping it in a one-entry registry.
    ///
    /// This is the single-`--model` startup path.  The model is recorded as an
    /// eager spec so it is both loaded at startup and reloadable after an unload.
    pub fn load_with_config(
        model_dir: &Path,
        model_id: Option<String>,
        config: ServerConfig,
    ) -> anyhow::Result<Self> {
        let spec = ModelSpec {
            preset: None,
            package_variant: None,
            id: model_id.unwrap_or_else(|| infer_model_id(model_dir)),
            path: model_dir.to_path_buf().into(),
            eager: true,
            warmup: false,
            pinned: false,
        };
        Self::load_from_specs(vec![spec], config)
    }

    /// Load multiple models from a list of `ModelSpec`s and build a multi-entry registry.
    ///
    /// **M3 loading strategy:** every spec is recorded as available.  Specs with
    /// `eager = true` are loaded at startup; `eager = false` specs are lazily loaded
    /// on first request.  The first spec becomes the default model.
    ///
    /// Fails fast if any eager spec fails to load.
    pub fn load_from_specs(
        mut specs: Vec<ModelSpec>,
        config: ServerConfig,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !specs.is_empty() || config.model_cache_dir.is_some(),
            "at least one model spec or --model-cache-dir is required; configure a model or start a managed download catalog"
        );
        let config = config.validate()?;
        let slot_storage = config
            .slot_save_path
            .as_ref()
            .map(|path| {
                crate::slot_storage::SlotStorage::open(
                    path,
                    crate::slot_storage::SlotStorageLimits {
                        file_bytes: config.slot_save_max_file_bytes.get(),
                        total_bytes: config.slot_save_max_total_bytes.get(),
                        files: config.slot_save_max_files.get(),
                    },
                )
                .map(Arc::new)
            })
            .transpose()?;
        let mut cached = Vec::new();
        let mut pending = Vec::new();
        let cache = if let Some(path) = &config.model_cache_dir {
            let (cache, published, transfers) = crate::model_cache::ModelCache::open(
                path,
                crate::model_cache::CacheLimits {
                    bytes: config.model_cache_max_bytes.get(),
                    files: config.model_cache_max_files.get(),
                    models: config.model_cache_max_models.get(),
                },
            )?;
            let mut paths = crate::models_config::SharedModelPaths::default();
            for spec in &mut specs {
                spec.path =
                    paths.resolve_with(&spec.path, |path| cache.resolve_configured_path(path))?;
            }
            cached = published;
            pending = transfers;
            Some(cache)
        } else {
            None
        };
        let registry = ModelRegistry::from_sources(&specs, cached, config.clone())?;
        let model_manager = cache
            .map(|cache| {
                crate::model_management::ModelManager::new(
                    cache,
                    registry.clone(),
                    pending,
                    config.model_downloads.get(),
                )
            })
            .transpose()?;

        Ok(Self {
            registry,
            model_manager,
            slot_storage,
            replays: crate::replay::ReplayRegistry::new(
                config.max_replay_streams,
                config.replay_buffer_bytes,
            )?,
            sessions: SessionRegistry::new(config.max_sessions),
            completion_controls: crate::completion_control::CompletionControls::new(
                config.max_queue_depth,
            ),
            video_jobs: crate::video_jobs::VideoJobStore::new(),
            config,
        })
    }

    /// Returns the id of the first loaded model, for use in log messages and the CLI.
    pub fn model_id(&self) -> String {
        match self.registry.default_id() {
            Ok(Some(model_id)) => model_id,
            Ok(None) => "onnx-genai-model".to_string(),
            Err(error) => {
                tracing::error!(error = %error, "model registry operation failed");
                "onnx-genai-model".to_string()
            }
        }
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

fn infer_model_id(model_dir: &Path) -> String {
    model_dir
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("onnx-genai-model")
        .to_string()
}

struct LoadedPromptContracts {
    chat_template: Option<ChatTemplate>,
    response_template: Option<Arc<response_template::ResponseTemplate>>,
}

fn load_prompt_contracts(roots: &[&Path]) -> anyhow::Result<LoadedPromptContracts> {
    let mut configs = Vec::new();
    for &root in roots {
        if configs.iter().any(|(previous, _)| *previous == root) {
            continue;
        }
        let path = root.join("tokenizer_config.json");
        let config = match std::fs::read_to_string(&path) {
            Ok(text) => Some(
                serde_json::from_str::<serde_json::Value>(&text).with_context(|| {
                    format!(
                        "invalid tokenizer configuration {}; repair this JSON file",
                        path.display()
                    )
                })?,
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => {
                return Err(error).with_context(|| {
                    format!(
                        "read tokenizer configuration {}; repair the path and read permissions",
                        path.display()
                    )
                });
            }
        };
        configs.push((root, config));
    }
    let mut chat_template = None;
    let mut response_template = None;
    for (root, config) in &configs {
        if chat_template.is_none() {
            chat_template = ChatTemplate::from_model_assets(root, config.as_ref())
                .with_context(|| format!("load chat templates in {}", root.display()))?;
        }
        if response_template.is_none() {
            response_template = config
                .as_ref()
                .and_then(|value| value.get("response_template"))
                .filter(|value| !value.is_null())
                .map(response_template::ResponseTemplate::compile)
                .transpose()
                .with_context(|| {
                    format!(
                        "compile response_template in {}; repair its declared boundaries",
                        root.display()
                    )
                })?;
        }
    }
    Ok(LoadedPromptContracts {
        chat_template,
        response_template,
    })
}

fn derive_gguf_response_template(
    template: &onnx_genai_model_io::ChatTemplate,
) -> anyhow::Result<Option<Arc<response_template::ResponseTemplate>>> {
    let source = template.source();
    let has_chatml_assistant =
        source.contains("<|im_start|>assistant\\n") || source.contains("<|im_start|>assistant\n");
    if has_chatml_assistant && source.contains("<think>") && source.contains("</think>") {
        // Omit explicit `preserved_tokens` so ResponseTemplate resolves the
        // literal `<think>`/`</think>` boundaries automatically via the actual
        // tokenizer without rejecting GGUF tokenizers that split them into
        // multiple tokens.
        let compiled = response_template::ResponseTemplate::compile(&serde_json::json!({
            "start_anchor": "<|im_start|>assistant\n",
            "fields": {
                "reasoning_content": {
                    "open": "<think>",
                    "close": "</think>",
                    "optional": true
                },
                "content": {
                    "optional": true
                }
            }
        }))
        .context("compile GGUF chat-template <think> response_template")?;
        return Ok(Some(compiled));
    }
    Ok(None)
}

fn bind_channel_prompt_contract(
    mut contracts: LoadedPromptContracts,
    protocol: Option<onnx_genai_metadata::ToolProtocol>,
) -> anyhow::Result<LoadedPromptContracts> {
    if protocol != Some(onnx_genai_metadata::ToolProtocol::ChannelXmlV1) {
        return Ok(contracts);
    }
    // Chat admission requires its actual chat template separately. A native
    // realtime profile can instead declare its own explicit text framing.
    let canonical = response_template::ResponseTemplate::channel_xml()?;
    anyhow::ensure!(
        contracts
            .response_template
            .as_ref()
            .is_none_or(|declared| declared == &canonical),
        "channel-xml@v1 conflicts with the declared response_template; remove the conflicting template or use the protocol's canonical analysis/final channel boundaries"
    );
    contracts.response_template = Some(canonical);
    Ok(contracts)
}

fn load_model_max_context(metadata_path: Option<&Path>) -> anyhow::Result<Option<usize>> {
    let Some(metadata_path) = metadata_path else {
        return Ok(None);
    };
    let metadata = onnx_genai_metadata::load_metadata(metadata_path)
        .with_context(|| format!("failed to load {}", metadata_path.display()))?;
    Ok(metadata.model.and_then(|model| model.max_sequence_length))
}

fn load_tool_protocol(
    metadata_path: Option<&Path>,
) -> anyhow::Result<(
    Option<crate::tool_protocol::ToolProtocol>,
    Option<std::path::PathBuf>,
)> {
    let Some(metadata_path) = metadata_path else {
        return Ok((None, None));
    };
    let metadata = onnx_genai_metadata::load_metadata(metadata_path)
        .with_context(|| format!("failed to load {}", metadata_path.display()))?;
    resolve_tool_protocol(Some(&metadata), Some(metadata_path))
}

fn resolve_tool_protocol(
    metadata: Option<&onnx_genai_metadata::InferenceMetadata>,
    metadata_path: Option<&Path>,
) -> anyhow::Result<(
    Option<crate::tool_protocol::ToolProtocol>,
    Option<std::path::PathBuf>,
)> {
    let protocol = metadata
        .and_then(|metadata| metadata.package.as_ref())
        .and_then(|package| package.tool_protocol.as_ref())
        .map(|declaration| {
            crate::tool_protocol::resolve(
                declaration,
                metadata_path.unwrap_or_else(|| Path::new("this package's metadata")),
            )
        })
        .transpose()
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok((protocol, metadata_path.map(Path::to_path_buf)))
}

/// Refuse an explicit `--max-batch > 1` that the engine's decode path cannot
/// honor. This is the startup-time enforcement for issue #750: the native
/// backend (and legacy / non-shared-buffer past/present ORT models) can only
/// decode one sequence at a time, so accepting `--max-batch 8` and silently
/// serving one-at-a-time is dishonest. A `None` request (operator did not set
/// the flag) is never refused — the default width is clamped silently instead.
pub(crate) fn enforce_requested_max_batch(
    engine: &Engine,
    requested: Option<usize>,
) -> anyhow::Result<()> {
    let Some(asked) = requested else {
        return Ok(());
    };
    if asked <= 1 {
        return Ok(());
    }
    let capability = engine.batching_capability();
    if !capability.allows(asked) {
        anyhow::bail!(
            "--max-batch {asked} cannot be honored: {reason}. This backend decodes \
             at most {cap} sequence(s) concurrently; re-launch with --max-batch 1 \
             (or omit the flag) to run single-sequence decoding.",
            reason = capability.reason(),
            cap = capability.effective_max_batch(asked),
        );
    }
    Ok(())
}

/// Build one model handle (plain or pipeline) from a `ModelSpec`.
///
/// `config` must already be validated.  This is the single shared construction
/// path used by both startup (`ModelRegistry::from_specs`) and runtime lazy
/// loading (`ModelRegistry::load`). It blocks until the new worker reports its
/// typed initialization result, so async callers must invoke it from a blocking
/// context. The engine itself is constructed inside that worker, never on the
/// caller's blocking-pool thread.
pub(crate) fn build_handle_with_authorities(
    spec: &ModelSpec,
    config: &ServerConfig,
    authorities: Arc<ServerMemoryAuthorities>,
) -> anyhow::Result<ModelHandle> {
    build_handle_with_authorities_and_control(
        spec,
        config,
        authorities,
        onnx_genai_engine::ModelLoadControl::uncancelled(),
    )
}

pub(crate) fn build_handle_with_authorities_and_control(
    spec: &ModelSpec,
    config: &ServerConfig,
    authorities: Arc<ServerMemoryAuthorities>,
    control: onnx_genai_engine::ModelLoadControl,
) -> anyhow::Result<ModelHandle> {
    let handle =
        build_handle_with_authorities_and_control_inner(spec, config, authorities, control)?;
    handle.set_pinned(spec.pinned);
    Ok(handle)
}

fn build_handle_with_authorities_and_control_inner(
    spec: &ModelSpec,
    config: &ServerConfig,
    authorities: Arc<ServerMemoryAuthorities>,
    control: onnx_genai_engine::ModelLoadControl,
) -> anyhow::Result<ModelHandle> {
    let selected_config = selected_model_config(spec, config)?;
    let template = spec
        .preset
        .as_ref()
        .and_then(|preset| preset.template.as_ref())
        .map(|source| source.read())
        .transpose()?;
    let output_constraint = spec
        .preset
        .as_ref()
        .map(|preset| preset.output_constraint.resolve())
        .transpose()?
        .flatten()
        .or_else(|| config.output_constraint.clone());
    let mut handle = build_selected_handle(spec, &selected_config, authorities, control.clone())?;
    handle.output_constraint = output_constraint;
    if let Some(preset) = &spec.preset {
        if let Some(context) = preset.context {
            handle.model_max_context = Some(
                handle
                    .model_max_context
                    .map_or(context, |declared| declared.min(context)),
            );
        }
        if preset.defaults.is_some() {
            handle.generation_defaults = preset.defaults.clone();
        }
        if let Some(template) = template {
            handle.chat_template = Some(Arc::new(match &handle.chat_template {
                Some(original) => original.with_source_override(template.as_str()),
                None => ChatTemplate::from_source(template.as_str()),
            }));
        }
    }
    control.check(onnx_genai_engine::ModelLoadPhase::PublishModel)?;
    Ok(handle)
}

/// Resolve the configuration that is passed to every local/Hub cold loader.
fn selected_model_config(spec: &ModelSpec, config: &ServerConfig) -> anyhow::Result<ServerConfig> {
    let mut selected_config = config.clone();
    if let Some(preset) = &spec.preset {
        tracing::debug!(model = %spec.id, origins = ?preset.origins, "apply startup model policy");
        let args = crate::runtime_args::EngineArgs {
            backend: preset
                .backend
                .unwrap_or(config.engine_config.decode_backend),
            device: preset.device,
            mmproj: preset.mmproj.clone(),
            hf_config: preset.hf_config.clone(),
            ..Default::default()
        };
        let selection = args.to_config().with_context(|| format!("resolve preset backend/device for model '{}'; select a backend and device supported by this build", spec.id))?;
        selected_config.engine_config.decode_backend = selection.decode_backend;
        selected_config.engine_config.gguf_import.hf_config = preset
            .hf_config
            .clone()
            .or_else(|| config.engine_config.gguf_import.hf_config.clone());
        if let Some(context) = preset.context.and_then(std::num::NonZeroUsize::new) {
            selected_config.engine_config.context_limit = Some(
                selected_config
                    .engine_config
                    .context_limit
                    .map_or(context, |cap| cap.min(context)),
            );
        }
        selected_config.engine_config.mmproj = preset
            .resolved_mmproj(config.engine_config.mmproj.as_ref())
            .with_context(|| format!("resolve mmproj source for model {:?}", spec.id))?;
        #[cfg(feature = "native-backend")]
        if preset.device.is_some() {
            selected_config.engine_config.native_device = selection.native_device;
        }
    }
    Ok(selected_config)
}

/// Capacity advertised by the loaded handle, separate from physical authored storage.
fn effective_model_context(
    declared: Option<usize>,
    ceiling: Option<std::num::NonZeroUsize>,
) -> Option<usize> {
    match (declared, ceiling) {
        (Some(declared), Some(cap)) => Some(declared.min(cap.get())),
        (declared, None) => declared,
        (None, Some(cap)) => Some(cap.get()),
    }
}

fn validate_preset_context(
    spec: &ModelSpec,
    declared: Option<usize>,
    ceiling: Option<std::num::NonZeroUsize>,
) -> anyhow::Result<()> {
    if let Some(context) = spec.preset.as_ref().and_then(|preset| preset.context) {
        let context = ceiling.map_or(context, |cap| context.min(cap.get()));
        anyhow::ensure!(
            declared.is_none_or(|limit| context <= limit),
            "preset ctx-size {context} exceeds model '{}' declared context {declared:?}; use a smaller context",
            spec.id
        );
    }
    Ok(())
}

fn build_selected_handle(
    spec: &ModelSpec,
    config: &ServerConfig,
    authorities: Arc<ServerMemoryAuthorities>,
    control: onnx_genai_engine::ModelLoadControl,
) -> anyhow::Result<ModelHandle> {
    let mut selected_config = config.clone();
    if spec.package_variant.is_some() {
        selected_config.engine_config.package_variant = spec.package_variant.clone();
    }
    let config = &selected_config;
    let selection = onnx_genai_ort::ModelPackageSelection {
        variant: config.engine_config.package_variant.clone(),
        ..Default::default()
    };
    let model_dir = spec.path.as_ref();
    let model_id = spec.id.clone();
    let prepared = if let Some(source) = spec
        .preset
        .as_ref()
        .and_then(|preset| preset.source_primary.as_ref())
    {
        Some(Engine::prepare_gguf_source(
            source,
            &config.engine_config,
            Some(Arc::clone(&authorities) as Arc<dyn onnx_genai_engine::MemoryAuthorityProvider>),
            control.clone(),
        )?)
    } else if model_dir.is_file() {
        Some(Engine::prepare_model_source(
            model_dir,
            &config.engine_config,
            Some(Arc::clone(&authorities) as Arc<dyn onnx_genai_engine::MemoryAuthorityProvider>),
            control.clone(),
        )?)
    } else {
        None
    };
    let package = if let Some(prepared) = &prepared {
        Some(prepared.model_directory().clone())
    } else if onnx_genai_ort::is_model_package_directory(model_dir) {
        Some(
            ModelDirectory::load_with_package_selection(model_dir, &selection)
                .context("resolve model-package variant before loading its serving contracts")?,
        )
    } else {
        None
    };
    let asset_root = package
        .as_ref()
        .map_or(model_dir, |directory| directory.root.as_path());
    let tokenizer_root = if prepared.is_some() {
        asset_root
    } else {
        package
            .as_ref()
            .and_then(|directory| directory.tokenizer_asset.path.parent())
            .unwrap_or(asset_root)
    };
    let prompt_contracts = if let Some(prepared) = &prepared {
        let chat_template = prepared.chat_template().cloned();
        let response_template = chat_template
            .as_ref()
            .map(derive_gguf_response_template)
            .transpose()?
            .flatten();
        LoadedPromptContracts {
            chat_template,
            response_template,
        }
    } else {
        load_prompt_contracts(&[asset_root, tokenizer_root])?
    };
    // Executor topology and request media are independent declarations: one
    // decoder can consume public audio features without becoming a composite.
    let declared_pipeline = if prepared.is_some() {
        None
    } else {
        PipelineModelDirectory::load_if_declared_with_selection(
            model_dir,
            &selection,
            &config.engine_config.onnx_load_limits,
        )
        .with_context(|| {
            format!(
                "discover workflow and media contracts for model '{}' at {}",
                spec.id,
                model_dir.display()
            )
        })?
    };
    let (multimodal, composite) = if let Some(prepared) = prepared.as_ref() {
        (
            onnx_genai_engine::multimodal::build_from_prepared(prepared).with_context(|| {
                format!("load prepared media contracts for model {:?}", spec.id)
            })?,
            None,
        )
    } else {
        match declared_pipeline {
            Some(directory)
                if directory
                    .metadata
                    .as_ref()
                    .and_then(|metadata| metadata.pipeline.as_ref())
                    .is_some_and(|pipeline| {
                        onnx_genai_metadata::is_single_decoder_workflow(&pipeline.workflow)
                    }) =>
            {
                let inputs = onnx_genai_engine::multimodal::build(&directory)?;
                ((!inputs.is_empty()).then_some(inputs), None)
            }
            Some(directory) => (None, Some(directory)),
            None => (None, None),
        }
    };
    if let Some(directory) = composite {
        onnx_genai_engine::validate_pipeline_backend_request(config.engine_config.decode_backend)?;
        // The directory already parsed this package's metadata; re-reading it
        // here could disagree with the pipeline built from it.
        let model_max_context = directory
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.model.as_ref())
            .and_then(|model| model.max_sequence_length);
        validate_preset_context(spec, model_max_context, config.engine_config.context_limit)?;
        let model_max_context =
            effective_model_context(model_max_context, config.engine_config.context_limit);
        anyhow::ensure!(
            spec.preset
                .as_ref()
                .is_none_or(|preset| preset.defaults.is_none()),
            "model '{}' is a composed pipeline; per-decoder preset sampling is unsupported; configure sampling in its authored workflow",
            spec.id
        );
        return build_pipeline_handle(
            Arc::clone(&spec.path),
            model_id,
            config,
            model_max_context,
            prompt_contracts,
            directory,
            authorities,
        );
    }
    let model_directory = match package {
        Some(directory) => directory,
        None => ModelDirectory::load_with_package_selection(model_dir, &selection)
            .map_err(|e| anyhow::anyhow!("Failed to resolve model directory: {e}"))?,
    };
    let model_max_context = match prepared
        .as_ref()
        .and_then(|prepared| prepared.inference_metadata())
    {
        Some(metadata) => metadata
            .model
            .as_ref()
            .and_then(|model| model.max_sequence_length),
        None => load_model_max_context(model_directory.metadata_path.as_deref())?,
    };
    validate_preset_context(spec, model_max_context, config.engine_config.context_limit)?;
    let model_max_context =
        effective_model_context(model_max_context, config.engine_config.context_limit);
    let (tool_protocol, tool_protocol_metadata_path) = match prepared
        .as_ref()
        .and_then(|prepared| prepared.inference_metadata())
    {
        Some(metadata) => {
            resolve_tool_protocol(Some(metadata), model_directory.metadata_path.as_deref())?
        }
        None => load_tool_protocol(model_directory.metadata_path.as_deref())?,
    };
    let prompt_contracts = bind_channel_prompt_contract(
        prompt_contracts,
        tool_protocol.as_ref().map(|protocol| protocol.parsed()),
    )?;
    let tokenizer = match &prepared {
        Some(prepared) => prepared.tokenizer()?,
        None => model_directory
            .tokenizer_asset
            .load()
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?,
    };
    let generation_defaults = None;
    let requested_max_batch = config.max_batch.unwrap_or(DEFAULT_MAX_BATCH);
    let engine_model_dir = model_dir.to_path_buf();
    let engine_config = config.engine_config.clone();
    let configured_max_batch = config.max_batch;
    let worker_policy = config.parallel;
    let worker_count = worker_policy.get();
    let engine_model_directory = model_directory.clone();
    let publication_prepared = prepared.clone();
    let (engine_driver, fim_config) = if worker_count == 1 {
        EngineDriver::start(
            move || {
                control.check(onnx_genai_engine::ModelLoadPhase::LoadSession)?;
                let mut engine = match prepared {
                    Some(prepared) => Engine::from_prepared_with_memory_authority_provider(
                        prepared,
                        engine_config,
                        authorities,
                    )?,
                    None => Engine::from_dir_with_memory_authority_provider(
                        &engine_model_dir,
                        engine_config,
                        authorities,
                    )?,
                };
                control.check(onnx_genai_engine::ModelLoadPhase::PublishModel)?;
                // Refuse an explicit `--max-batch > 1` the decode path cannot honor,
                // rather than accepting it and silently falling back to per-request
                // decoding. This runs beside the engine before readiness is reported.
                enforce_requested_max_batch(&engine, configured_max_batch)?;
                engine.warmup_plugin_pipelines()?;
                let fim_config = engine.fim_config().cloned();
                Ok((engine, fim_config))
            },
            requested_max_batch,
            config.max_queue_depth,
            Arc::clone(&config.execution_metrics),
        )?
    } else {
        EngineDriver::start_workers(
            move || {
                control.check(onnx_genai_engine::ModelLoadPhase::LoadSession)?;
                let mut engine = match prepared {
                    Some(prepared) => Engine::from_prepared_with_memory_authority_provider(
                        prepared,
                        engine_config.clone(),
                        Arc::clone(&authorities)
                            as Arc<dyn onnx_genai_engine::MemoryAuthorityProvider>,
                    )?,
                    None => Engine::from_dir_with_memory_authority_provider(
                        &engine_model_dir,
                        engine_config.clone(),
                        Arc::clone(&authorities)
                            as Arc<dyn onnx_genai_engine::MemoryAuthorityProvider>,
                    )?,
                };
                control.check(onnx_genai_engine::ModelLoadPhase::PublishModel)?;
                enforce_requested_max_batch(&engine, configured_max_batch)?;
                engine.warmup_plugin_pipelines()?;
                let fim_config = engine.fim_config().cloned();
                let proposed = match engine.decode_backend() {
                    onnx_genai_engine::EngineDecodeBackend::Ort => engine
                        .ort_worker_factory(engine_model_directory, engine_config)
                        .map(|factory| {
                            crate::driver::OwnerEngineWorkerFactory::Ort(Arc::new(factory))
                        })
                        .map_err(anyhow::Error::new),
                    _ => engine
                        .native_cpu_worker_factory(engine_model_dir, engine_config, authorities)
                        .map(|factory| {
                            crate::driver::OwnerEngineWorkerFactory::NativeCpu(Box::new(factory))
                        }),
                };
                let factory = match (worker_policy, proposed) {
                    (_, Ok(factory)) => factory,
                    (ParallelWorkerCount::Auto, Err(error)) => crate::driver::OwnerEngineWorkerFactory::Serial { reason: format!("loaded profile has no admitted multi-owner factory: {error:#}") },
                    (_, Err(error)) => return Err(error.context("requested fixed --parallel worker pool is unsupported; select --parallel 1 or a profile with isolated owner capability")),
                };
                let factory = Arc::new(factory);
                Ok((engine, fim_config, factory))
            },
            worker_policy,
            requested_max_batch,
            config.max_queue_depth,
            Arc::clone(&config.execution_metrics),
        )?
    };
    if let Some(adapters) = &engine_driver.adapters {
        adapters.initialize(config.lora_init_without_apply)?;
    }
    let mut handle = ModelHandle::new(ModelHandleParts {
        id: model_id,
        model_path: Arc::clone(&spec.path),
        engine: engine_driver,
        tokenizer: Arc::new(tokenizer),
        chat_template: prompt_contracts.chat_template.map(Arc::new),
        response_template: prompt_contracts.response_template,
        tool_protocol,
        tool_protocol_metadata_path,
        model_max_context,
        generation_defaults,
        fim_config,
        multimodal,
        speech: None,
        image_pipeline: None,
        world_model: None,
    });
    if let Some(prepared) = &publication_prepared {
        prepared.checkpoint(onnx_genai_engine::ModelLoadPhase::PublishModel)?;
    }
    handle.prepared_model = publication_prepared;
    Ok(handle)
}

fn build_pipeline_handle(
    model_source: Arc<Path>,
    model_id: String,
    config: &ServerConfig,
    model_max_context: Option<usize>,
    prompt_contracts: LoadedPromptContracts,
    directory: PipelineModelDirectory,
    authorities: Arc<ServerMemoryAuthorities>,
) -> anyhow::Result<ModelHandle> {
    let model_dir = model_source.as_ref();
    // The ORT reference factory explicitly excludes interpreted composite
    // workflows. Reject that declared mismatch before unrelated asset I/O;
    // Native CPU workflows still consume the actual loaded-executor proof.
    if config.engine_config.decode_backend == onnx_genai_engine::EngineDecodeBackend::Ort
        && matches!(config.parallel, ParallelWorkerCount::Fixed(count) if count.get() > 1)
    {
        return Err(anyhow::Error::new(
            onnx_genai_engine::OrtSessionWorkerLoadError::CompositeWorkflow,
        ))
        .with_context(|| {
            format!(
                "--parallel {} cannot serve this composite pipeline with ORT reference owners",
                config.parallel.get()
            )
        });
    }

    let image_pipeline = crate::image_generation::ImagePipelineSpec::from_pipeline(&directory.spec);
    let world_model = crate::world_model::WorldModelSpec::from_pipeline(&directory.spec);
    let metadata_path = onnx_genai_metadata::find_metadata_path(model_dir);
    let (tool_protocol, tool_protocol_metadata_path) =
        resolve_tool_protocol(directory.metadata.as_ref(), metadata_path.as_deref())?;
    let prompt_contracts = bind_channel_prompt_contract(
        prompt_contracts,
        tool_protocol.as_ref().map(|protocol| protocol.parsed()),
    )?;
    let tokenizer_asset = onnx_genai_engine::multimodal::tokenizer_asset(model_dir, &directory)?;
    let tokenizer = tokenizer_asset
        .load()
        .map_err(|e| anyhow::anyhow!("Failed to load pipeline tokenizer: {e}"))?;
    let multimodal = onnx_genai_engine::multimodal::build(&directory)?;
    // Bind one original output across both supported delivery contracts.
    // A buffered WAV contract alone never grants raw streaming capability.
    let speech = match crate::speech::load_speech_prompt_processor(model_dir)? {
        None => None,
        Some(processor) => {
            let mut candidates: Vec<_> =
                onnx_genai_engine::pipeline::buffered_pcm16_wav_output_names(
                    &directory.spec.workflow,
                )
                .into_iter()
                .map(|name| (name, crate::speech::SpeechOutputDelivery::Buffered))
                .collect();
            candidates.extend(
                onnx_genai_engine::pipeline::streaming_pcm_output_names(&directory.spec.workflow)?
                    .into_iter()
                    .map(|name| (name, crate::speech::SpeechOutputDelivery::RawStreaming)),
            );
            let (audio_output, delivery) = match candidates.as_slice() {
                [] => anyhow::bail!(
                    "model '{model_id}' declares an {} speech adapter but no compatible buffered PCM16 WAV or raw streaming PCM workflow output",
                    crate::speech::TEXT_ASSEMBLY_ABI
                ),
                [single] => single.clone(),
                many => anyhow::bail!(
                    "model '{model_id}' declares {} compatible speech workflow outputs ({:?}); exactly one is required to bind the speech text-assembly adapter",
                    many.len(),
                    many.iter().map(|(name, _)| name).collect::<Vec<_>>()
                ),
            };
            Some(crate::speech::SpeechCapability {
                processor,
                audio_output,
                delivery,
            })
        }
    };
    // The declared `generation` block was retired along with the rest of the
    // superseded generation metadata surfaces, so the pipeline path resolves
    // sampling from request options only — same as the non-pipeline path above.
    let generation_defaults = None;
    let requested_max_batch = config.max_batch.unwrap_or(DEFAULT_MAX_BATCH);
    let engine_model_dir = model_dir.to_path_buf();
    let engine_config = config.engine_config.clone();
    let configured_max_batch = config.max_batch;
    let worker_policy = config.parallel;
    let (engine_driver, ()) = EngineDriver::start_workers(
        move || {
            let engine = Engine::from_dir_with_memory_authority_provider(
                &engine_model_dir,
                engine_config.clone(),
                authorities.clone(),
            )?;
            // The same admission the decoder path applies: an explicit
            // `--max-batch` the decode path cannot honor is refused rather than
            // silently ignored.
            enforce_requested_max_batch(&engine, configured_max_batch)?;
            // Workflow syntax alone is not an owner capability: speculative
            // workflows can still hold the same isolated CPU decode core.
            // Consume the actual executor proof, and keep unsupported composed
            // profiles serial under Auto rather than guessing from metadata.
            let factory = if engine_config.decode_backend
                == onnx_genai_engine::EngineDecodeBackend::Ort
            {
                crate::driver::OwnerEngineWorkerFactory::Serial {
                    reason: onnx_genai_engine::OrtSessionWorkerLoadError::CompositeWorkflow
                        .to_string(),
                }
            } else {
                match engine.native_cpu_worker_factory(engine_model_dir, engine_config, authorities) {
                Ok(factory) => crate::driver::OwnerEngineWorkerFactory::NativeCpu(Box::new(factory)),
                Err(error) if (matches!(worker_policy, ParallelWorkerCount::Auto) || worker_policy.get() == 1) => crate::driver::OwnerEngineWorkerFactory::Serial { reason: format!("profile has no independent owner capability: {error:#}") },
                Err(error) => return Err(error).context(format!("--parallel {} requires an independent owner capability for this workflow; use --parallel 1", worker_policy.get())),
            }
            };
            Ok((engine, (), Arc::new(factory)))
        },
        config.parallel,
        requested_max_batch,
        config.max_queue_depth,
        Arc::clone(&config.execution_metrics),
    )?;
    if let Some(adapters) = &engine_driver.adapters {
        adapters.initialize(config.lora_init_without_apply)?;
    }
    Ok(ModelHandle::new(ModelHandleParts {
        id: model_id,
        model_path: model_source,
        engine: engine_driver,
        tokenizer: Arc::new(tokenizer),
        chat_template: prompt_contracts.chat_template.map(Arc::new),
        response_template: prompt_contracts.response_template,
        tool_protocol,
        tool_protocol_metadata_path,
        model_max_context,
        generation_defaults,
        fim_config: None,
        multimodal: Some(multimodal),
        speech,
        image_pipeline,
        world_model,
    }))
}

#[cfg(test)]
mod authority_tests {
    use super::*;

    #[test]
    fn concurrent_requests_create_one_authority() {
        let provider = Arc::new(ServerMemoryAuthorities::new(ResourceLimit::Bytes(100)));
        let threads = (0..8)
            .map(|_| {
                let provider = Arc::clone(&provider);
                std::thread::spawn(move || {
                    provider
                        .authority(&DeviceCompatibilityDomain::Cuda(0), 100)
                        .unwrap()
                        .authority_id()
                })
            })
            .collect::<Vec<_>>();
        let ids = threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect::<Vec<_>>();
        assert!(ids.iter().all(|id| *id == ids[0]));
    }

    #[test]
    fn conflicting_model_limit_names_both_values() {
        let provider = ServerMemoryAuthorities::new(ResourceLimit::Bytes(100));
        let error = provider
            .validate_limit(
                &DeviceCompatibilityDomain::Cuda(0),
                ResourceLimit::Bytes(90),
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("90 bytes"));
        assert!(error.contains("100 bytes"));
    }

    #[test]
    fn auto_policy_cannot_be_replaced_by_model_metadata() {
        let provider = ServerMemoryAuthorities::new(ResourceLimit::Auto);
        provider
            .validate_limit(&DeviceCompatibilityDomain::Cuda(0), ResourceLimit::Auto)
            .unwrap();
        provider
            .validate_limit(
                &DeviceCompatibilityDomain::Cuda(0),
                ResourceLimit::Bytes(90),
            )
            .unwrap_err();
        assert_eq!(provider.configured_limit().unwrap(), ResourceLimit::Auto);
    }

    #[test]
    fn different_device_keys_create_different_authorities() {
        let provider = ServerMemoryAuthorities::new(ResourceLimit::Bytes(100));
        let first = provider
            .authority(&DeviceCompatibilityDomain::Cuda(0), 100)
            .unwrap();
        let second = provider
            .authority(&DeviceCompatibilityDomain::Cuda(1), 100)
            .unwrap();
        assert_ne!(first.authority_id(), second.authority_id());
    }

    #[test]
    fn multi_device_limit_failure_leaves_every_limit_and_policy_unchanged() {
        use onnx_runtime_memory_api::{MemoryRole, Tier};
        use onnx_runtime_memory_governor::{HolderId, MemoryGovernor};

        let provider = ServerMemoryAuthorities::new(ResourceLimit::Bytes(100));
        let first = provider
            .authority(&DeviceCompatibilityDomain::Cuda(0), 100)
            .unwrap();
        let second = provider
            .authority(&DeviceCompatibilityDomain::Cuda(1), 100)
            .unwrap();
        let _first_lease = first
            .reserve(Tier::Device, 20, MemoryRole::Weights, HolderId::new(1))
            .unwrap();
        let _second_lease = second
            .reserve(Tier::Device, 80, MemoryRole::Weights, HolderId::new(2))
            .unwrap();

        provider
            .reconfigure_limit(ResourceLimit::Bytes(50))
            .unwrap_err();
        assert_eq!(first.limit_bytes(), 100);
        assert_eq!(second.limit_bytes(), 100);
        assert_eq!(
            provider.configured_limit().unwrap(),
            ResourceLimit::Bytes(100)
        );
        let future = provider
            .authority(&DeviceCompatibilityDomain::Cuda(2), 100)
            .unwrap();
        assert_eq!(future.limit_bytes(), 100);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn failed_multi_device_preflight_does_not_trim_an_earlier_pool() {
        use cudarc::driver::CudaContext;
        use onnx_runtime_cuda_memory::virtual_memory::{CudaVirtualBacking, PhysicalHandlePool};
        use onnx_runtime_memory_api::{MemoryRole, Tier};
        use onnx_runtime_memory_governor::{HolderId, MemoryGovernor};
        use onnx_runtime_virtual_memory::ReservationBacking;

        let context = CudaContext::new(0).expect("CUDA driver");
        let probe = CudaVirtualBacking::new(Arc::clone(&context), 0);
        let granule = probe.granularity() as u64;
        let initial_limit = granule * 4;
        let provider = ServerMemoryAuthorities::new(ResourceLimit::Bytes(initial_limit));
        let first = provider
            .authority(&DeviceCompatibilityDomain::Cuda(0), initial_limit)
            .unwrap();
        let second = provider
            .authority(&DeviceCompatibilityDomain::Cuda(1), initial_limit)
            .unwrap();
        let pool = PhysicalHandlePool::get_or_create(
            context,
            0,
            (granule * 2) as usize,
            &first,
            HolderId::new(10),
            MemoryRole::Weights,
        )
        .expect("first-device pool");
        let stats = pool.stats();
        let backing = CudaVirtualBacking::with_physical_pool(pool);
        let mut reservation = backing
            .reserve((granule * 2) as usize)
            .expect("reservation");
        backing
            .commit(&mut reservation, 0, (granule * 2) as usize)
            .expect("commit pooled bytes");
        backing
            .release(&mut reservation, 0, (granule * 2) as usize)
            .expect("return pooled bytes");
        let _mapped_second = second
            .reserve(
                Tier::Device,
                granule * 2,
                MemoryRole::Weights,
                HolderId::new(11),
            )
            .expect("non-releasable second-device bytes");
        let before = stats.snapshot();

        provider
            .reconfigure_limit(ResourceLimit::Bytes(granule))
            .expect_err("second device prevents shrink");
        let after = stats.snapshot();
        assert_eq!(after.releases, before.releases);
        assert_eq!(after.creates, before.creates);
        assert_eq!(after.pooled_unmapped_bytes, before.pooled_unmapped_bytes);
        assert_eq!(first.used_bytes(), granule * 2);
        assert_eq!(first.limit_bytes(), initial_limit);
        assert_eq!(second.limit_bytes(), initial_limit);
        assert_eq!(
            provider.configured_limit().unwrap(),
            ResourceLimit::Bytes(initial_limit)
        );
    }

    #[test]
    fn multi_device_limit_success_updates_every_authority_and_policy() {
        let provider = ServerMemoryAuthorities::new(ResourceLimit::Bytes(100));
        let first = provider
            .authority(&DeviceCompatibilityDomain::Cuda(0), 100)
            .unwrap();
        let second = provider
            .authority(&DeviceCompatibilityDomain::Cuda(1), 100)
            .unwrap();

        provider
            .reconfigure_limit(ResourceLimit::Bytes(50))
            .unwrap();
        assert_eq!(first.limit_bytes(), 50);
        assert_eq!(second.limit_bytes(), 50);
        assert_eq!(
            provider.configured_limit().unwrap(),
            ResourceLimit::Bytes(50)
        );
        let future = provider
            .authority(&DeviceCompatibilityDomain::Cuda(2), 50)
            .unwrap();
        assert_eq!(future.limit_bytes(), 50);
    }
}

#[cfg(test)]
mod prompt_contract_tests {
    use super::*;
    #[test]
    fn declared_channel_protocol_binds_canonical_response_fields_and_rejects_conflicts() {
        let dir = tempfile::tempdir().unwrap();
        let protocol = Some(onnx_genai_metadata::ToolProtocol::ChannelXmlV1);
        let realtime_only =
            bind_channel_prompt_contract(load_prompt_contracts(&[dir.path()]).unwrap(), protocol)
                .unwrap();
        assert!(realtime_only.chat_template.is_none());
        assert_eq!(
            realtime_only.response_template.unwrap(),
            response_template::ResponseTemplate::channel_xml().unwrap()
        );
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "{{ messages[0].content }}",
        )
        .unwrap();
        let contracts =
            bind_channel_prompt_contract(load_prompt_contracts(&[dir.path()]).unwrap(), protocol)
                .unwrap();
        assert_eq!(
            contracts.response_template.unwrap(),
            response_template::ResponseTemplate::channel_xml().unwrap()
        );
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::json!({
                "response_template":{"start_anchor":"other","fields":{"content":{"optional":true}}}
            })
            .to_string(),
        )
        .unwrap();
        let error =
            bind_channel_prompt_contract(load_prompt_contracts(&[dir.path()]).unwrap(), protocol)
                .err()
                .unwrap();
        assert!(error.to_string().contains("conflicts"), "{error:#}");
        let ordinary =
            bind_channel_prompt_contract(load_prompt_contracts(&[dir.path()]).unwrap(), None)
                .unwrap();
        assert_ne!(
            ordinary.response_template.unwrap(),
            response_template::ResponseTemplate::channel_xml().unwrap()
        );
    }
    #[test]
    fn absent_contracts_remain_absent_and_literal_channels_are_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let contracts = load_prompt_contracts(&[dir.path()]).unwrap();
        assert!(contracts.chat_template.is_none());
        assert!(contracts.response_template.is_none());
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::json!({
                "chat_template":"{{ bos_token }}{{ messages[0].content }}",
                "bos_token":"<begin>",
                "response_template":{"start_anchor":"<assistant>","fields":{
                    "content":{"content":"text"},
                    "reasoning_content":{"open":"<think>","close":"</think>","content":"text"}
                }}
            })
            .to_string(),
        )
        .unwrap();
        let contracts = load_prompt_contracts(&[dir.path()]).unwrap();
        assert!(contracts.chat_template.is_some());
        assert!(contracts.response_template.is_some());
    }
    #[test]
    fn invalid_contracts_name_the_configuration_and_cause() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer_config.json");
        std::fs::write(&path, "{").unwrap();
        let error = load_prompt_contracts(&[dir.path()]).err().unwrap();
        assert!(format!("{error:#}").contains("tokenizer_config.json"));
        std::fs::write(&path, r#"{"response_template":{"fields":{}}}"#).unwrap();
        let error = load_prompt_contracts(&[dir.path()]).err().unwrap();
        assert!(format!("{error:#}").contains("response_template"));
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

#[cfg(test)]
#[test]
fn per_model_context_is_resolved_before_any_local_or_hub_loader_and_global_min_wins() {
    let spec = ModelSpec {
        id: "not-opened".into(),
        path: std::sync::Arc::from(std::path::Path::new("/missing/model.gguf")),
        package_variant: None,
        eager: false,
        warmup: false,
        pinned: false,
        preset: Some(crate::ModelPresetRuntime {
            context: Some(16),
            ..Default::default()
        }),
    };
    let mut global = ServerConfig::default();
    let selected = selected_model_config(&spec, &global).unwrap();
    assert_eq!(
        selected
            .engine_config
            .context_limit
            .map(std::num::NonZeroUsize::get),
        Some(16)
    );
    global.engine_config.context_limit = std::num::NonZeroUsize::new(8);
    let selected = selected_model_config(&spec, &global).unwrap();
    assert_eq!(
        selected
            .engine_config
            .context_limit
            .map(std::num::NonZeroUsize::get),
        Some(8)
    );
    validate_preset_context(&spec, Some(8), selected.engine_config.context_limit).unwrap();
    assert!(validate_preset_context(&spec, Some(4), selected.engine_config.context_limit).is_err());
    assert!(global.engine_config.mmproj.is_none());
}

#[cfg(test)]
#[test]
fn authored_capacity_advertisement_intersects_global_and_preset_before_handle_publication() {
    let spec = ModelSpec {
        id: "authored32".into(),
        path: std::sync::Arc::from(std::path::Path::new("/missing/model")),
        package_variant: None,
        eager: false,
        warmup: false,
        pinned: false,
        preset: Some(crate::ModelPresetRuntime {
            context: Some(32),
            ..Default::default()
        }),
    };
    let mut global = ServerConfig::default();
    global.engine_config.context_limit = std::num::NonZeroUsize::new(16);
    let selected = selected_model_config(&spec, &global).unwrap();
    // Both ordinary and composite handle construction validate the authored source
    // capacity, then publish this effective result, never the raw preset32.
    validate_preset_context(&spec, Some(32), selected.engine_config.context_limit).unwrap();
    assert_eq!(
        effective_model_context(Some(32), selected.engine_config.context_limit),
        Some(16)
    );
    assert_eq!(
        effective_model_context(None, selected.engine_config.context_limit),
        Some(16)
    );
    assert_eq!(
        effective_model_context(Some(8), selected.engine_config.context_limit),
        Some(8)
    );
    assert!(validate_preset_context(&spec, Some(8), selected.engine_config.context_limit).is_err());
}

#[cfg(test)]
#[test]
fn explicit_gguf_source_configs_reach_every_cold_loader_without_discovery() {
    let mut spec = ModelSpec {
        id: "not-opened".into(),
        path: std::sync::Arc::from(std::path::Path::new("/missing/original.gguf")),
        package_variant: None,
        eager: false,
        warmup: false,
        pinned: false,
        preset: Some(crate::ModelPresetRuntime {
            hf_config: Some("original model/config.json".into()),
            ..Default::default()
        }),
    };
    let mut global = ServerConfig::default();
    global.engine_config.gguf_import.hf_config = Some("global.json".into());
    global
        .engine_config
        .gguf_import
        .auxiliary_configs
        .insert("processor".into(), "explicit processor.json".into());
    global.engine_config.gguf_import.kv_storage = onnx_genai_engine::ImportedKvStorage::Float16;
    let selected = selected_model_config(&spec, &global).unwrap();
    assert_eq!(
        selected.engine_config.gguf_import.kv_storage,
        onnx_genai_engine::ImportedKvStorage::Float16,
        "invocation-wide graph KV storage survives per-model and cold-load placement selection"
    );
    assert_eq!(
        selected.engine_config.gguf_import.hf_config.as_deref(),
        Some(std::path::Path::new("original model/config.json"))
    );
    assert_eq!(
        selected.engine_config.gguf_import.auxiliary_configs,
        global.engine_config.gguf_import.auxiliary_configs,
        "invocation-wide source roles survive per-model and cold-load placement selection"
    );
    spec.preset = Some(crate::ModelPresetRuntime::default());
    assert_eq!(
        selected_model_config(&spec, &global)
            .unwrap()
            .engine_config
            .gguf_import
            .hf_config
            .as_deref(),
        Some(std::path::Path::new("global.json"))
    );
    global.engine_config.gguf_import.hf_config = None;
    assert!(
        selected_model_config(&spec, &global)
            .unwrap()
            .engine_config
            .gguf_import
            .hf_config
            .is_none(),
        "a neighboring config.json is never discovered by selection"
    );
}

#[test]
fn derive_gguf_response_template_matches_think_tag_templates_and_skips_plain_ones() {
    let qwen4_template = onnx_genai_model_io::ChatTemplate::from_source(
        "{%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n{%- endif %}\
         {%- if '</think>' in message.content %}{{ message.content }}{%- endif %}",
    );
    let derived = derive_gguf_response_template(&qwen4_template)
        .expect("think-tag template should compile")
        .expect("think-tag template should derive a response template");
    let prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n";
    let mut parser = response_template::ResponseParser::new(
        None,
        derived,
        prompt,
        response_template::PrefixOutput::Include,
        4096,
    )
    .expect("parser builds against prefilled <think>");
    let mid = parser.feed("Simple call.</think>Done.").unwrap();
    let end = parser.finish().unwrap();
    let reasoning = format!("{}{}", mid.reasoning, end.reasoning);
    let content = format!("{}{}", mid.content, end.content);
    assert_eq!(reasoning.trim(), "Simple call.");
    assert_eq!(content, "Done.");

    let plain_template = onnx_genai_model_io::ChatTemplate::from_source(
        "{%- for m in messages %}{{ m.content }}{%- endfor %}",
    );
    assert!(
        derive_gguf_response_template(&plain_template)
            .unwrap()
            .is_none()
    );
}
