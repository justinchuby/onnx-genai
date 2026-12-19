//! Reusable command-line surface for the OpenAI-compatible server.
//!
//! Both the standalone `nxrt-server` binary and the unified `nxrt`
//! CLI (`nxrt serve`) parse [`ServeArgs`] and hand it to [`run_serve`], so
//! the server's flags live in exactly one place.

use std::{net::SocketAddr, path::PathBuf};

use crate::StartupSourceArgs;
use clap::Args;
use nxrt_engine::KvDType;

use crate::types::ReasoningEffort;
use crate::{
    AppState, ModelSpec, ModelsConfig, ParallelWorkerCount, ServerConfig, default_node_id,
    from_models_dir, parse_kv_cache_dtype,
    runtime_args::{CpuArgs, EngineArgs},
    serve,
};

/// A parsed invocation with clap's original value provenance retained.
pub struct ServeInvocation {
    args: ServeArgs,
    pub(crate) options: crate::model_preset::PresetOptions,
}
impl ServeInvocation {
    pub fn from_matches(mut args: ServeArgs, matches: &clap::ArgMatches) -> anyhow::Result<Self> {
        use crate::model_preset::{OptionOrigin, PresetValue};
        let mut options = crate::model_preset::PresetOptions::new();
        for (id, key) in [
            ("backend", "backend"),
            ("device", "device"),
            ("ctx_size", "ctx-size"),
            ("temperature", "temperature"),
            ("top_p", "top-p"),
            ("top_k", "top-k"),
            ("chat_template", "chat-template"),
            ("chat_template_file", "chat-template-file"),
            ("jinja", "jinja"),
            ("mmproj_auto", "mmproj-auto"),
            ("mmproj", "mmproj"),
            ("hf_config", "hf-config"),
            ("hf_file", "hf-file"),
        ] {
            let Some(mut values) = matches.try_get_raw(id).ok().flatten() else {
                continue;
            };
            let origin = match matches.value_source(id) {
                Some(clap::parser::ValueSource::CommandLine) => OptionOrigin::CommandLine,
                Some(clap::parser::ValueSource::EnvVariable) => OptionOrigin::Environment,
                _ => continue,
            };
            if let Some(value) = values.next() {
                options.insert(
                    key.into(),
                    PresetValue {
                        value: value.to_str().ok_or_else(|| anyhow::anyhow!("server option --{key} is not UTF-8; use a UTF-8 value so preset overrides retain its exact spelling"))?.into(),
                        origin,
                    },
                );
            }
        }
        if args.no_mmproj {
            let origin = match matches.value_source("no_mmproj") {
                Some(clap::parser::ValueSource::EnvVariable) => OptionOrigin::Environment,
                _ => OptionOrigin::CommandLine,
            };
            options.insert(
                "mmproj-auto".into(),
                PresetValue {
                    value: "false".into(),
                    origin,
                },
            );
        }
        for (key, value) in crate::startup_constraint_arg::invocation_values(&args) {
            options.insert(
                key.into(),
                PresetValue {
                    value,
                    origin: OptionOrigin::CommandLine,
                },
            );
        }
        let mut ordered = Vec::new();
        for (id, scaled, values) in [
            ("lora", false, &args.lora),
            ("lora_scaled", true, &args.lora_scaled),
        ] {
            if let Some(indices) = matches.indices_of(id) {
                for (index, value) in indices.zip(values) {
                    ordered.push((
                        index,
                        nxrt_engine::StartupLoraAdapter::parse_list(value, scaled)?,
                    ));
                }
            }
        }
        ordered.sort_by_key(|entry| entry.0);
        args.ordered_lora = Some(ordered.into_iter().flat_map(|entry| entry.1).collect());
        Ok(Self { args, options })
    }
}

fn parse_cli_bool(value: &str) -> Result<bool, String> {
    crate::model_preset::parse_bool(value, "boolean flag").map_err(|error| error.to_string())
}

/// Flags for the OpenAI-compatible HTTP server.
#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Owned source selection, preserving omitted values during incremental updates.
    #[command(flatten)]
    pub source: StartupSourceArgs,
    /// API keys as comma-separated CSV; repeat the option to add keys.
    #[arg(long, env = "LLAMA_API_KEY", hide_env_values = true)]
    pub api_key: Vec<String>,
    /// UTF-8 file with one key per line; empty lines and # comments are ignored.
    #[arg(long, env = "LLAMA_ARG_API_KEY_FILE")]
    pub api_key_file: Option<PathBuf>,

    /// Allowed browser origins: *, localhost (same origin only), or a comma-separated list.
    #[arg(long, env = "LLAMA_ARG_CORS_ORIGINS", default_value = "*")]
    pub cors_origins: String,
    /// Comma-separated browser preflight methods.
    #[arg(
        long,
        env = "LLAMA_ARG_CORS_METHODS",
        default_value = "GET, POST, DELETE, OPTIONS"
    )]
    pub cors_methods: String,
    /// Browser preflight request headers, or * to allow the requested names.
    #[arg(long, env = "LLAMA_ARG_CORS_HEADERS", default_value = "*")]
    pub cors_headers: String,
    /// Permit browser credentials (enabled by default).
    #[arg(long, env = "LLAMA_ARG_CORS_CREDENTIALS", action = clap::ArgAction::SetTrue, default_value_t = true, overrides_with = "no_cors_credentials")]
    pub cors_credentials: bool,
    /// Disable browser credentials, allowing literal wildcard origin responses.
    #[arg(long, env = "LLAMA_ARG_NO_CORS_CREDENTIALS", action = clap::ArgAction::SetTrue, overrides_with = "cors_credentials")]
    pub no_cors_credentials: bool,

    /// Model id reported by /v1/models (single-model mode only).
    /// Defaults to the model directory name.
    /// Rejected when --models-dir or --models-config is used.
    #[arg(long)]
    pub model_id: Option<String>,

    /// Exact repository-relative file; overrides filename quant selection, never graph metadata.
    #[arg(long, env = "LLAMA_ARG_HF_FILE")]
    pub hf_file: Option<String>,
    /// Automatically select an optional projector artifact (no execution is implied).
    #[arg(long, env = "LLAMA_ARG_MMPROJ_AUTO", action = clap::ArgAction::Set, value_parser = parse_cli_bool, num_args = 0..=1, default_missing_value = "true", overrides_with = "no_mmproj")]
    pub mmproj_auto: Option<bool>,
    /// Disable automatic projector downloads.
    #[arg(long, alias = "no-mmproj-auto", action = clap::ArgAction::SetTrue, overrides_with = "mmproj_auto")]
    pub no_mmproj: bool,
    /// Default model context cap (0 uses the model's declared limit).
    #[arg(long = "ctx-size", env = "LLAMA_ARG_CTX_SIZE")]
    pub ctx_size: Option<usize>,
    /// Captured output callbacks; direct CLI and preset child order differ.
    #[command(flatten)]
    pub output: crate::StartupConstraintArgs,
    /// Default temperature, used only when a request omits sampling policy.
    #[arg(long, alias = "temp", env = "LLAMA_ARG_TEMP")]
    pub temperature: Option<f32>,
    #[arg(long, env = "LLAMA_ARG_TOP_P")]
    pub top_p: Option<f32>,
    #[arg(long, env = "LLAMA_ARG_TOP_K", allow_hyphen_values = true)]
    pub top_k: Option<i64>,
    #[arg(
        long,
        env = "LLAMA_ARG_CHAT_TEMPLATE",
        conflicts_with = "chat_template_file"
    )]
    pub chat_template: Option<String>,
    #[arg(long, env = "LLAMA_ARG_CHAT_TEMPLATE_FILE")]
    pub chat_template_file: Option<PathBuf>,
    /// Execute Jinja templates; false is diagnosed because no alternate interpreter exists.
    #[arg(long, env = "LLAMA_ARG_JINJA", action = clap::ArgAction::Set, value_parser = parse_cli_bool, num_args = 0..=1, default_missing_value = "true")]
    pub jinja: Option<bool>,

    /// Total managed-cache byte bound, including incomplete downloads and manifests.
    #[arg(long, default_value = "68719476736")]
    pub model_cache_max_bytes: std::num::NonZeroU64,
    /// Total managed-cache regular file bound, including manifests.
    #[arg(long, default_value = "4096")]
    pub model_cache_max_files: std::num::NonZeroUsize,
    /// Maximum published and incomplete models in the managed cache.
    #[arg(long, default_value = "128")]
    pub model_cache_max_models: std::num::NonZeroUsize,
    /// Maximum concurrent model metadata resolutions and file downloads.
    #[arg(long, default_value = "2")]
    pub model_downloads: std::num::NonZeroUsize,

    /// Node-level identifier reported by GET /v1/status for the cluster router (§34.8).
    /// Model-agnostic: it names this server process, not any model.
    /// Falls back to ONNX_GENAI_NODE_ID, then to the hostname or a generated id.
    #[arg(long, env = "ONNX_GENAI_NODE_ID")]
    pub node_id: Option<String>,

    /// Socket address to bind.
    #[arg(long, default_value = "127.0.0.1:8080")]
    pub addr: SocketAddr,

    /// Maximum decoded output tokens per completion or file transcription. Falls back to ONNX_GENAI_MAX_OUTPUT_TOKENS.
    #[arg(long, env = "ONNX_GENAI_MAX_OUTPUT_TOKENS", default_value_t = 4096)]
    pub max_output_tokens: usize,
    /// Maximum tokens in a generative transcription decoder prompt.
    #[arg(long, default_value_t = nxrt_engine::transcription::generative::PromptLimits::default().max_input_tokens)]
    pub max_transcription_input_tokens: std::num::NonZeroUsize,
    /// Maximum rendered transcription prompt bytes.
    #[arg(long, default_value_t = nxrt_engine::transcription::generative::PromptLimits::default().template.max_output_bytes)]
    pub max_transcription_prompt_bytes: std::num::NonZeroUsize,
    /// Maximum interpreter operations for one transcription prompt.
    #[arg(long, default_value_t = nxrt_engine::transcription::generative::PromptLimits::default().template.max_operations)]
    pub max_transcription_template_operations: std::num::NonZeroU64,
    /// Maximum acoustic frames decoded per file transcription.
    #[arg(long, default_value_t = nxrt_engine::transcription::TranscriptionLimits::default().max_frames)]
    pub max_transcription_frames: std::num::NonZeroUsize,
    /// Maximum raw decoded PCM work and resident PCM bytes per audio decode.
    #[arg(long, default_value_t = nxrt_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY.max_decoded_bytes)]
    pub max_decoded_audio_bytes: std::num::NonZeroUsize,
    /// Maximum rendered UTF-8 bytes per file transcription.
    #[arg(long, default_value_t = nxrt_engine::transcription::TranscriptionLimits::default().max_text_bytes)]
    pub max_transcription_text_bytes: std::num::NonZeroUsize,
    /// Maximum logical prompts and expanded prompt-count times n samples per request.
    #[arg(long, default_value = "128")]
    pub max_completion_prompts: std::num::NonZeroUsize,
    /// Maximum caller-owned files in one native infill request.
    #[arg(long, default_value_t = ServerConfig::default().max_infill_files)]
    pub max_infill_files: std::num::NonZeroUsize,
    /// Maximum UTF-8 bytes in one infill filename label.
    #[arg(long, default_value_t = ServerConfig::default().max_infill_filename_bytes)]
    pub max_infill_filename_bytes: std::num::NonZeroUsize,
    /// Maximum aggregate input and rendered context bytes per infill request.
    #[arg(long, default_value_t = ServerConfig::default().max_infill_context_bytes)]
    pub max_infill_context_bytes: std::num::NonZeroUsize,
    /// Maximum template operations per infill context render.
    #[arg(long, default_value_t = ServerConfig::default().max_infill_template_operations)]
    pub max_infill_template_operations: std::num::NonZeroU64,
    /// Maximum tokens in one reranking query/document pair.
    #[arg(long, default_value = "8192")]
    pub max_rerank_input_tokens: std::num::NonZeroUsize,
    /// Maximum number of documents in one reranking request.
    #[arg(long, default_value = "128")]
    pub max_rerank_documents: std::num::NonZeroUsize,
    /// Unique encoded image bytes retained by one reranking request.
    #[arg(long, default_value = "67108864")]
    pub max_rerank_media_bytes: std::num::NonZeroUsize,

    /// Unique encoded image bytes retained by one SystemOne request.
    #[arg(long, default_value = "67108864")]
    pub max_decision_media_bytes: std::num::NonZeroUsize,

    /// Maximum tokens per non-generative decision prompt variant.
    #[arg(long, default_value_t = nxrt_engine::decision::DecisionLimits::default().max_input_tokens)]
    pub max_decision_input_tokens: std::num::NonZeroUsize,
    /// Maximum rendered bytes per decision prompt variant, before tokenization.
    #[arg(long, default_value_t = nxrt_engine::decision::DecisionLimits::default().template.max_output_bytes)]
    pub max_decision_prompt_bytes: std::num::NonZeroUsize,
    /// Maximum Jinja interpreter operations per decision prompt variant.
    #[arg(long, default_value_t = nxrt_engine::decision::DecisionLimits::default().template.max_operations)]
    pub max_decision_template_operations: std::num::NonZeroU64,
    /// Maximum questions in one SystemOne decision request.
    #[arg(long, default_value = "64")]
    pub max_decision_questions: std::num::NonZeroUsize,
    /// Maximum options per decision question (also bounded by model metadata).
    #[arg(long, default_value = "128")]
    pub max_decision_options: std::num::NonZeroUsize,

    /// Maximum catalogued active/retained resumable generations (X-Conversation-Id).
    /// Total replay response bodies are limited to eight times this value.
    #[arg(long, default_value_t = 16)]
    pub max_replay_streams: usize,

    /// Maximum retained SSE bytes per conversation; older prefixes are evicted.
    #[arg(long, default_value_t = 4 * 1024 * 1024)]
    pub replay_buffer_bytes: usize,

    /// Enable the upstream POST /props acknowledgement (no properties are changed).
    #[arg(long, env = "NXRT_PROPS")]
    pub props: bool,

    /// Enable Prometheus metrics (enabled by default in metrics-enabled builds).
    #[arg(long, env = "LLAMA_ARG_ENDPOINT_METRICS", action = clap::ArgAction::SetTrue, default_value_t = true, overrides_with = "no_metrics")]
    pub metrics: bool,
    /// Disable the metrics endpoint; requests receive an explicit 501 refusal.
    #[arg(long, action = clap::ArgAction::SetTrue, overrides_with = "metrics")]
    pub no_metrics: bool,

    /// Idle SSE comment interval in seconds; -1 or 0 disables pings.
    #[arg(long, default_value = "30", allow_hyphen_values = true)]
    pub sse_ping_interval: crate::SsePingInterval,

    /// Reasoning effort applied when a request omits `reasoning_effort`.
    ///
    /// Reasoning models pick their own default when the template receives no
    /// effort, and that default is often the maximum. Agent clients frequently
    /// never send the field at all, so the model can spend an entire token
    /// budget thinking and emit no answer. Setting this gives the operator a
    /// floor without overriding clients that do ask. Unset leaves the model's
    /// own default in place. Falls back to ONNX_GENAI_DEFAULT_REASONING_EFFORT.
    #[arg(long, env = "ONNX_GENAI_DEFAULT_REASONING_EFFORT", value_enum)]
    pub default_reasoning_effort: Option<ReasoningEffort>,
    /// Default thinking token budget: -1 unrestricted, 0 immediate close, N>0 limited.
    #[arg(
        long,
        env = "LLAMA_ARG_THINK_BUDGET",
        default_value = "-1",
        allow_hyphen_values = true
    )]
    pub reasoning_budget: crate::ReasoningBudgetTokens,
    /// Default message sampled before the declared reasoning closer on exhaustion.
    #[arg(long, env = "LLAMA_ARG_THINK_BUDGET_MESSAGE", default_value = "")]
    pub reasoning_budget_message: String,

    /// Maximum concurrent server sessions before least-recently-used eviction. Falls back to ONNX_GENAI_MAX_SESSIONS.
    #[arg(long, env = "ONNX_GENAI_MAX_SESSIONS", default_value_t = 256)]
    pub max_sessions: usize,

    /// Maximum active plus queued generation requests. Falls back to ONNX_GENAI_MAX_QUEUE_DEPTH.
    #[arg(long, env = "ONNX_GENAI_MAX_QUEUE_DEPTH", default_value_t = 256)]
    pub max_queue_depth: usize,

    /// Physical owner-thread slots. Negative values select up to four owners by the
    /// loaded profile capability; unsupported multi-owner profiles resolve one.
    /// Native CPU loads independent engines and charges each allocation to the
    /// server quota; ORT reference workers share only admitted immutable sessions.
    /// This does not enable physical batching or shared KV. Reduce this value
    /// when the model copies exceed memory quota. Falls back to LLAMA_ARG_N_PARALLEL.
    #[arg(
        long,
        env = "LLAMA_ARG_N_PARALLEL",
        default_value = "-1",
        allow_hyphen_values = true
    )]
    pub parallel: ParallelWorkerCount,

    /// Maximum number of sequences decoded concurrently in one continuous batch.
    /// Omit to let the server pick a default and clamp it to what the model's
    /// decode path can honor. Setting a value greater than 1 on a backend that
    /// cannot batch (the native runtime, or a legacy / non-shared-buffer ONNX
    /// Runtime model) is refused at startup rather than silently ignored.
    /// Falls back to ONNX_GENAI_MAX_BATCH.
    #[arg(long, env = "ONNX_GENAI_MAX_BATCH")]
    pub max_batch: Option<usize>,

    /// Enable /v1/debug/* introspection endpoints. Off by default. Use only on loopback-bound
    /// servers or with API keys/an authenticated proxy. Falls back to ONNX_GENAI_DEBUG_ENDPOINTS=1.
    #[arg(long, env = "ONNX_GENAI_DEBUG_ENDPOINTS")]
    pub enable_debug_endpoints: bool,

    /// Enable /v1/admin/models/* runtime model-management endpoints (load, unload, list).
    /// Off by default. Use only on loopback-bound servers or with API keys/an authenticated proxy.
    /// Falls back to ONNX_GENAI_ADMIN_ENDPOINTS=1.
    #[arg(long, env = "ONNX_GENAI_ADMIN_ENDPOINTS")]
    pub enable_admin_endpoints: bool,

    /// Enable llama.cpp-compatible /models/load and /models/unload endpoints
    /// without enabling the full /v1/admin/* surface. Off by default unless
    /// --enable-admin-endpoints is set or --model-cache-dir is configured.
    /// Falls back to ONNX_GENAI_MODEL_MANAGEMENT_ENDPOINTS=1.
    #[arg(
        long,
        env = "ONNX_GENAI_MODEL_MANAGEMENT_ENDPOINTS",
        value_parser = clap::builder::BoolishValueParser::new()
    )]
    pub enable_model_management_endpoints: bool,

    /// Load GGUF LoRA files, with scale 1 (CSV; repeat to append).
    #[arg(long, action = clap::ArgAction::Append)]
    pub lora: Vec<String>,
    /// Load GGUF LoRA files with finite signed scales (FNAME:SCALE CSV).
    #[arg(long, action = clap::ArgAction::Append)]
    pub lora_scaled: Vec<String>,
    #[arg(skip)]
    ordered_lora: Option<Vec<nxrt_engine::StartupLoraAdapter>>,

    /// Load declared adapters without applying them until selected by API.
    #[arg(long, env = "NXRT_LORA_INIT_WITHOUT_APPLY")]
    pub lora_init_without_apply: bool,
    /// Directory for llama.cpp slot save/restore/erase actions.
    #[arg(long, env = "NXRT_SLOT_SAVE_PATH")]
    pub slot_save_path: Option<std::path::PathBuf>,
    #[arg(
        long,
        env = "NXRT_SLOT_SAVE_MAX_FILE_BYTES",
        default_value = "4294967296"
    )]
    pub slot_save_max_file_bytes: std::num::NonZeroU64,
    #[arg(
        long,
        env = "NXRT_SLOT_SAVE_MAX_TOTAL_BYTES",
        default_value = "17179869184"
    )]
    pub slot_save_max_total_bytes: std::num::NonZeroU64,
    #[arg(long, env = "NXRT_SLOT_SAVE_MAX_FILES", default_value = "128")]
    pub slot_save_max_files: std::num::NonZeroUsize,

    /// Maximum number of models kept loaded in memory at once. When exceeded, loading
    /// another model evicts the least-recently-used one (never below one model).
    /// Omit for unlimited. Falls back to ONNX_GENAI_MAX_LOADED_MODELS.
    #[arg(long, env = "ONNX_GENAI_MAX_LOADED_MODELS")]
    pub max_loaded_models: Option<usize>,

    /// Maximum combined memory budget across loaded models: an explicit byte
    /// size (`32GiB`, `48GB`), a host-RAM fraction (`0.85`), or `auto`
    /// (detected host/cgroup RAM minus `--os-memory-reserve`).
    /// Idle unpinned models are evicted in LRU order before loading a new model.
    /// Omit for unlimited. Falls back to ONNX_GENAI_MAX_LOADED_MEMORY.
    #[arg(
        long,
        value_name = "LIMIT",
        env = "ONNX_GENAI_MAX_LOADED_MEMORY",
        value_parser = crate::runtime_args::parse_limit
    )]
    pub max_loaded_memory: Option<nxrt_engine::ResourceLimit>,

    /// Storage dtype for the host-side paged KV cache mirror.
    /// Accepted values: f32, int8, fp8_e4m3fn, fp8_e5m2.
    /// Falls back to ONNX_GENAI_KV_CACHE_DTYPE. Defaults to f32 (no quantisation).
    /// Bare GGUF requires f32 here; select its graph KV storage with --gguf-kv-storage.
    #[arg(
        long,
        env = "ONNX_GENAI_KV_CACHE_DTYPE",
        value_parser = parse_kv_cache_dtype,
        default_value = "f32"
    )]
    pub kv_cache_dtype: KvDType,

    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    /// Validated per-model assignments from the Native serving probe.
    #[arg(long,requires_all=["models_config","drift_metal"],conflicts_with_all=["ane","fixed_attention","model_cache_dir","models_preset"])]
    pub apple_plan: Option<PathBuf>,

    #[command(flatten)]
    pub engine: EngineArgs,

    #[command(flatten)]
    pub cpu: CpuArgs,
}

fn startup_output_mode(args: &ServeArgs) -> crate::startup_source::StartupOutputMode {
    if args.source.models_preset.is_some()
        || args.source.models_dir.is_some()
        || args.source.models_config.is_some()
        || (args.source.model.is_none() && args.source.hf_repo.is_none())
    {
        crate::startup_source::StartupOutputMode::Router
    } else {
        crate::startup_source::StartupOutputMode::Direct(args.output.selected_callback())
    }
}

fn server_config_from_args(args: &ServeArgs) -> anyhow::Result<ServerConfig> {
    let mut engine_config = args.engine.to_config()?;
    engine_config.context_limit = args.ctx_size.and_then(std::num::NonZeroUsize::new);
    engine_config.startup_lora_init_without_apply = args.lora_init_without_apply;
    engine_config.startup_lora = match &args.ordered_lora {
        Some(ordered) => ordered.clone(),
        None => {
            let mut adapters = Vec::new();
            for (scaled, values) in [(false, &args.lora), (true, &args.lora_scaled)] {
                for value in values {
                    adapters.extend(nxrt_engine::StartupLoraAdapter::parse_list(value, scaled)?);
                }
            }
            adapters
        }
    };
    if let nxrt_engine::SpeculativeMode::NgramSimple(config) = engine_config.speculative_mode {
        eprintln!("{}", config.compatibility_diagnostic());
    } else if let nxrt_engine::SpeculativeMode::NgramMap(config) = engine_config.speculative_mode {
        eprintln!(
            "{}; Native greedy verification requires per-position logits; processed, constrained and logprob requests use ordinary selection",
            config.compatibility_diagnostic()
        );
    } else if let nxrt_engine::SpeculativeMode::NgramMod(config) = engine_config.speculative_mode {
        eprintln!(
            "{}; Native raw greedy verification requires per-position logits; processed requests use ordinary selection",
            config.compatibility_diagnostic()
        );
    } else if matches!(
        args.engine.spec_type,
        Some(crate::runtime_args::SpeculationType::None)
    ) {
        eprintln!("spec-type resolved: none; automatic canonical MTP loading is disabled");
    }
    engine_config.kv_cache_dtype = args.kv_cache_dtype;
    // #1064: `--max-batch N` requests the native persistent decode batch
    // extent. Forward any explicit `--max-batch` (including `1`) so CLI wins
    // over `ONNX_GENAI_NATIVE_DECODE_BATCH`; leaving `--max-batch` unset keeps
    // `None` so env/default resolution runs at the engine config boundary.
    // The ORT backend ignores this field and keeps its own batching.
    #[cfg(feature = "native-backend")]
    if let Some(max_batch) = args.max_batch {
        engine_config.native_decode_batch = Some(max_batch);
    }

    let max_loaded_memory_bytes = match args.max_loaded_memory {
        Some(nxrt_engine::ResourceLimit::Bytes(bytes)) => Some(bytes),
        Some(nxrt_engine::ResourceLimit::Fraction(fraction)) => {
            let total = nxrt_engine::host_ram_total_bytes().ok_or_else(|| {
                anyhow::anyhow!(
                    "--max-loaded-memory {fraction} could not measure host RAM on this platform; \
                     pass an explicit byte size such as 32GiB"
                )
            })?;
            let resolved = ((total as f64) * f64::from(fraction)).round() as u64;
            anyhow::ensure!(
                resolved > 0,
                "--max-loaded-memory {fraction} resolved to 0 bytes; use a positive fraction or explicit size"
            );
            Some(resolved)
        }
        Some(nxrt_engine::ResourceLimit::Auto) => {
            let resolved = nxrt_engine::adaptive_host_ram_budget_bytes_with_reserve(
                engine_config.limits.os_memory_reserve,
            )?
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "--max-loaded-memory auto could not measure host RAM on this platform; \
                     pass an explicit byte size such as 32GiB"
                )
            })?;
            Some(resolved)
        }
        None => None,
    };
    let reload_source = if let Some(config_path) = &args.source.models_config {
        Some(crate::models_config::ModelReloadSource::ConfigFile(
            config_path.clone(),
        ))
    } else {
        args.source
            .models_dir
            .clone()
            .map(crate::models_config::ModelReloadSource::ModelsDir)
    };

    Ok(ServerConfig {
        #[cfg(test)]
        model_load_observer: None,
        // Preset/Hub declarations resolve the retained child callback keys
        // after cascading; a shadowed CLI grammar must not compile first.
        output_constraint: if matches!(
            startup_output_mode(args),
            crate::startup_source::StartupOutputMode::Router
        ) || args.source.hf_repo.is_some()
        {
            None
        } else {
            crate::startup_constraint_arg::resolve(args)?
        },
        api_keys: crate::ApiKeys::from_sources(&args.api_key, args.api_key_file.as_deref())?,
        cors: crate::CorsPolicy::new(
            &args.cors_origins,
            &args.cors_methods,
            &args.cors_headers,
            args.cors_credentials && !args.no_cors_credentials,
        )?,
        node_id: args.node_id.clone().unwrap_or_else(default_node_id),
        max_output_tokens: args.max_output_tokens,
        max_transcription_input_tokens: args.max_transcription_input_tokens,
        max_transcription_prompt_bytes: args.max_transcription_prompt_bytes,
        max_transcription_template_operations: args.max_transcription_template_operations,
        max_transcription_frames: args.max_transcription_frames,
        max_decoded_audio_bytes: args.max_decoded_audio_bytes,
        max_transcription_text_bytes: args.max_transcription_text_bytes,
        realtime: crate::RealtimeLimits::default(),
        endpoint_props: args.props,
        endpoint_metrics: args.metrics && !args.no_metrics,
        execution_metrics: std::sync::Arc::new(Default::default()),
        model_cache_dir: args.source.model_cache_dir.clone(),
        model_cache_max_bytes: args.model_cache_max_bytes,
        model_cache_max_files: args.model_cache_max_files,
        model_cache_max_models: args.model_cache_max_models,
        model_downloads: args.model_downloads,
        speculative_aliases: args.engine.speculative_aliases,
        max_completion_prompts: args.max_completion_prompts,
        max_infill_files: args.max_infill_files,
        max_infill_filename_bytes: args.max_infill_filename_bytes,
        max_infill_context_bytes: args.max_infill_context_bytes,
        max_infill_template_operations: args.max_infill_template_operations,
        max_rerank_input_tokens: args.max_rerank_input_tokens,
        max_rerank_documents: args.max_rerank_documents,
        max_rerank_media_bytes: args.max_rerank_media_bytes,
        max_decision_media_bytes: args.max_decision_media_bytes,
        max_decision_input_tokens: args.max_decision_input_tokens,
        max_decision_prompt_bytes: args.max_decision_prompt_bytes,
        max_decision_template_operations: args.max_decision_template_operations,
        max_decision_questions: args.max_decision_questions,
        max_decision_options: args.max_decision_options,
        max_replay_streams: args.max_replay_streams,
        replay_buffer_bytes: args.replay_buffer_bytes,
        sse_ping_interval: args.sse_ping_interval,
        default_reasoning_effort: args.default_reasoning_effort,
        reasoning_defaults: crate::ReasoningDefaults {
            budget: args.reasoning_budget,
            message: args.reasoning_budget_message.clone(),
        },
        max_sessions: args.max_sessions,
        max_queue_depth: args.max_queue_depth,
        parallel: args.parallel,
        max_batch: args.max_batch,
        enable_debug_endpoints: args.enable_debug_endpoints,
        enable_admin_endpoints: args.enable_admin_endpoints,
        enable_model_management_endpoints: args.enable_model_management_endpoints
            || args.source.model_cache_dir.is_some(),
        slot_save_path: args.slot_save_path.clone(),
        lora_init_without_apply: args.lora_init_without_apply,
        slot_save_max_file_bytes: args.slot_save_max_file_bytes,
        slot_save_max_total_bytes: args.slot_save_max_total_bytes,
        slot_save_max_files: args.slot_save_max_files,
        max_loaded_models: args.max_loaded_models,
        max_loaded_memory_bytes,
        reload_source,
        eviction_policy: Default::default(),
        #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
        apple_plan: args
            .apple_plan
            .as_ref()
            .map(|path| -> anyhow::Result<_> {
                use anyhow::Context;
                let file = std::fs::File::open(path)
                    .with_context(|| format!("open --apple-plan {}", path.display()))?;
                let plan: nxrt_apple_placement::fleet::FleetPlan =
                    serde_json::from_reader(std::io::BufReader::new(file)).with_context(|| {
                        format!(
                            "parse --apple-plan {}. Supply only the final validated JSON object",
                            path.display()
                        )
                    })?;
                plan.validate()?;
                Ok(std::sync::Arc::new(plan))
            })
            .transpose()?,
        engine_config,
    })
}

/// Build the server state from [`ServeArgs`] and serve until shutdown.
pub async fn run_serve(invocation: ServeInvocation) -> anyhow::Result<()> {
    let (addr, state) = prepare_serve(invocation).await?;
    tracing::info!(addr = %addr, model = state.model_id(), "starting nxrt server");
    serve(addr, state).await
}

#[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
fn resolve_apple_cores(
    explicit: Option<std::num::NonZeroUsize>,
    calibrated: Option<std::num::NonZeroUsize>,
) -> Option<std::num::NonZeroUsize> {
    if let (Some(requested), Some(planned)) = (explicit, calibrated)
        && requested != planned
    {
        tracing::warn!(%requested,%planned,"CPU budget overrides Apple placement calibration. Recheck latency limits under this budget");
    }
    explicit.or(calibrated)
}

pub(crate) async fn prepare_serve(
    invocation: ServeInvocation,
) -> anyhow::Result<(SocketAddr, AppState)> {
    let ServeInvocation { mut args, options } = invocation;
    anyhow::ensure!(
        args.hf_file.is_none()
            || args.source.hf_repo.is_some()
            || args.source.models_preset.is_some()
            || args.source.model_cache_dir.is_some(),
        "--hf-file requires --hf-repo, --models-preset or a managed --model-cache-dir router source; select a repository-backed source instead of applying it to a local path"
    );
    let server_config = server_config_from_args(&args)?;
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    if let Some(plan) = &server_config.apple_plan {
        args.cpu.cpu_cores = resolve_apple_cores(args.cpu.cpu_cores, plan.cpu_cores);
    }
    args.cpu.apply().map_err(anyhow::Error::msg)?;
    let output_mode = startup_output_mode(&args);
    let model_path = args.source.model.take();
    let alias = args.model_id.clone();

    // Build the model spec list from whichever source flag was provided.
    // Exactly one model source is required (ArgGroup).
    let specs: Vec<ModelSpec> = if let Some(model_path) = model_path {
        let model_id = args.model_id.unwrap_or_else(|| {
            model_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("onnx-genai-model")
                .to_string()
        });
        vec![ModelSpec {
            preset: None,
            package_variant: None,
            id: model_id,
            path: model_path.into(),
            eager: true,
            warmup: false,
            pinned: false,
        }]
    } else {
        if args.model_id.is_some() && args.source.hf_repo.is_none() {
            anyhow::bail!(
                "What: --model-id was given alongside a multi-model source. \
                 Why: --models-dir and --models-config name every model themselves, \
                 so there is no single id to override. \
                 How: drop --model-id, or serve one model with --model."
            );
        }
        if let Some(models_dir) = args.source.models_dir {
            from_models_dir(&models_dir)?
        } else if let Some(config_path) = args.source.models_config {
            ModelsConfig::from_file(&config_path)?.models
        } else {
            Vec::new() // Explicit cache-only startup; the required startup_source group admits it.
        }
    };

    let state = crate::startup_source::prepare_catalog(
        specs,
        server_config,
        crate::startup_source::StartupSources {
            hf_repo: args.source.hf_repo,
            hf_file: args.hf_file,
            alias,
            preset_path: args.source.models_preset,
            output_mode,
            #[cfg(test)]
            hub: None,
        },
        &options,
    )
    .await?;
    Ok((args.addr, state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use nxrt_engine::ResourceLimit;

    #[derive(Debug, Parser)]
    struct TestCli {
        #[command(flatten)]
        serve: ServeArgs,
    }

    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn apple_plan_requires_explicit_catalog_and_trusted_plugin() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("plan.json");
        let args = [
            "nxrt",
            "--models-config",
            "catalog.json",
            "--apple-plan",
            file.to_str().unwrap(),
            "--drift-metal",
            "trusted.dylib",
        ];
        assert!(TestCli::try_parse_from(&args[..5]).is_err());
        assert!(TestCli::try_parse_from(args.into_iter().chain(["--fixed-attention"])).is_err());
        let cli = TestCli::try_parse_from(args)?;
        std::fs::write(&file, "{}")?;
        assert!(
            server_config_from_args(&cli.serve)
                .unwrap_err()
                .to_string()
                .contains("--apple-plan")
        );
        std::fs::write(
            &file,
            serde_json::to_vec(&serde_json::json!({
                "ane_weight_bytes":0,"models":[{"id":"test","identity":vec![0;32],"path":dir.path(),"context":64,"prompt_rows":8,"route":"drift"}]
            }))?,
        )?;
        let config = server_config_from_args(&cli.serve)?;
        let plan = config.apple_plan.unwrap();
        assert_eq!(plan.models[0].id, "test");
        assert_eq!(resolve_apple_cores(None, plan.cpu_cores), None);
        let one = std::num::NonZeroUsize::new(1);
        let two = std::num::NonZeroUsize::new(2);
        assert_eq!(resolve_apple_cores(None, two), two);
        assert_eq!(resolve_apple_cores(one, two), one);
        assert_eq!(resolve_apple_cores(one, None), one);
        Ok(())
    }

    #[test]
    fn preset_cli_update_preserves_absent_callbacks_and_tracks_new_direct_winner() {
        assert_eq!(
            TestCli::try_parse_from(["test"]).unwrap_err().kind(),
            clap::error::ErrorKind::MissingRequiredArgument
        );
        assert_eq!(
            TestCli::try_parse_from(["test", "model", "--models-dir", "other"])
                .unwrap_err()
                .kind(),
            clap::error::ErrorKind::ArgumentConflict
        );
        let dir = tempfile::tempdir().unwrap();
        let grammar = r#"root ::= "world""#;
        let schema = r#"{"const":"world"}"#;
        for (flag, file, text, field, expected) in [
            (
                "--grammar",
                false,
                grammar,
                "grammar",
                serde_json::json!(grammar),
            ),
            (
                "--grammar-file",
                true,
                grammar,
                "grammar",
                serde_json::json!(grammar),
            ),
            (
                "--json-schema",
                false,
                schema,
                "json_schema",
                serde_json::json!({"const":"world"}),
            ),
            (
                "--json-schema-file",
                true,
                schema,
                "json_schema",
                serde_json::json!({"const":"world"}),
            ),
        ] {
            let path = dir.path().join(flag.trim_start_matches('-'));
            if file {
                std::fs::write(&path, text).unwrap();
            }
            let value = if file {
                path.as_os_str().to_owned()
            } else {
                text.into()
            };
            let mut parsed = TestCli::try_parse_from([
                std::ffi::OsString::from("test"),
                "model".into(),
                flag.into(),
                value,
            ])
            .unwrap();
            if file {
                std::fs::remove_file(&path).unwrap();
            }
            parsed.try_update_from(["test", "--parallel", "2"]).unwrap();
            assert_eq!(
                parsed.serve.source.model.as_deref(),
                Some(std::path::Path::new("model"))
            );
            assert!(
                parsed
                    .try_update_from(["test", "replacement", "--models-dir", "other"])
                    .is_err()
            );
            parsed.try_update_from(["test", "replacement"]).unwrap();
            assert_eq!(
                parsed.serve.source.model.as_deref(),
                Some(std::path::Path::new("replacement"))
            );
            let owner = server_config_from_args(&parsed.serve)
                .unwrap()
                .output_constraint
                .unwrap();
            assert_eq!(owner.advertised_parameter(), (field, expected.clone()));
            parsed
                .try_update_from(["test", "--grammar", r#"root ::= "hello""#])
                .unwrap();
            let direct = server_config_from_args(&parsed.serve)
                .unwrap()
                .output_constraint
                .unwrap();
            assert_eq!(
                direct.advertised_parameter(),
                ("grammar", serde_json::json!(r#"root ::= "hello""#))
            );
            let options = crate::startup_constraint_arg::invocation_values(&parsed.serve)
                .into_iter()
                .map(|(key, value)| {
                    (
                        key.into(),
                        crate::model_preset::PresetValue {
                            value,
                            origin: crate::model_preset::OptionOrigin::CommandLine,
                        },
                    )
                })
                .collect();
            let child = crate::ModelPresetRuntime::resolve(&options)
                .unwrap()
                .output_constraint
                .resolve()
                .unwrap()
                .unwrap();
            let expected = if flag == "--grammar" {
                ("grammar", serde_json::json!(r#"root ::= "hello""#))
            } else {
                (field, expected)
            };
            assert_eq!(child.advertised_parameter(), expected, "{flag}");
        }
        let mut source = TestCli::try_parse_from([
            "test",
            "local",
            "--model-cache-dir",
            "cache",
            "--grammar",
            r#"root ::= "world""#,
        ])
        .unwrap();
        source
            .try_update_from(["test", "--hf-repo", "owner/repo"])
            .unwrap();
        assert!(source.serve.source.model.is_none());
        assert_eq!(source.serve.source.hf_repo.as_deref(), Some("owner/repo"));
        assert_eq!(
            source.serve.source.model_cache_dir.as_deref(),
            Some(std::path::Path::new("cache"))
        );
        source
            .try_update_from(["test", "--hf-file", "model.onnx"])
            .unwrap();
        assert_eq!(source.serve.source.hf_repo.as_deref(), Some("owner/repo"));
        assert_eq!(source.serve.hf_file.as_deref(), Some("model.onnx"));
        assert!(
            source
                .try_update_from([
                    "test",
                    "--hf-repo",
                    "other/repo",
                    "--models-preset",
                    "invalid.ini"
                ])
                .is_err()
        );
        assert_eq!(source.serve.source.hf_repo.as_deref(), Some("owner/repo"));
        assert!(source.serve.source.models_preset.is_none());
        source
            .try_update_from(["test", "--models-preset", "router.ini"])
            .unwrap();
        assert!(source.serve.source.hf_repo.is_none());
        assert_eq!(
            source.serve.source.models_preset.as_deref(),
            Some(std::path::Path::new("router.ini"))
        );
        source
            .try_update_from(["test", "--hf-repo", "final/repo"])
            .unwrap();
        assert!(source.serve.source.models_preset.is_none());
        source.try_update_from(["test", "replacement"]).unwrap();
        assert!(source.serve.source.hf_repo.is_none());
        assert_eq!(
            source.serve.source.model.as_deref(),
            Some(std::path::Path::new("replacement"))
        );
        assert_eq!(
            crate::startup_constraint_arg::resolve(&source.serve)
                .unwrap()
                .unwrap()
                .advertised_parameter(),
            ("grammar", serde_json::json!(r#"root ::= "world""#))
        );
    }
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn preset_cli_empty_schema_keeps_raw_scalar_and_chat_object_semantics() {
        use clap::{CommandFactory, FromArgMatches};
        use tower::ServiceExt;
        let fixture = crate::preset_native_decoder::build();
        let scratch = tempfile::tempdir().unwrap();
        let preset = scratch.path().join("empty-schema.ini");
        std::fs::write(&preset, format!("[*]\nbackend=native\ndevice=cpu\njson-schema={{}}\n[served]\nmodel={}\nload-on-startup=true\n",fixture.path().display())).unwrap();
        for (router_preset, strategy) in [false, true].into_iter().flat_map(|preset| {
            ["none", "ngram-map-k", "ngram-map-k4v"].map(|strategy| (preset, strategy))
        }) {
            let mut argv = vec![std::ffi::OsString::from("test")];
            if router_preset {
                argv.extend(["--models-preset".into(), preset.as_os_str().to_owned()]);
            } else {
                argv.extend([
                    fixture.path().as_os_str().to_owned(),
                    "--model-id".into(),
                    "served".into(),
                    "--backend".into(),
                    "native".into(),
                    "--device".into(),
                    "cpu".into(),
                    "--json-schema".into(),
                    "{}".into(),
                ]);
            }
            argv.extend([
                "--parallel".into(),
                "1".into(),
                "--spec-type".into(),
                strategy.into(),
            ]);
            let matches = TestCli::command().try_get_matches_from(argv).unwrap();
            let invocation = ServeInvocation::from_matches(
                TestCli::from_arg_matches(&matches).unwrap().serve,
                &matches,
            )
            .unwrap();
            let (_, state) = prepare_serve(invocation).await.unwrap();
            let handle = state.registry.lookup_loaded("served").unwrap().unwrap();
            assert_eq!(
                handle
                    .output_constraint
                    .as_ref()
                    .unwrap()
                    .advertised_parameter(),
                ("json_schema", serde_json::json!({}))
            );
            let router = crate::app(state);
            let props = router
                .clone()
                .oneshot(
                    axum::http::Request::get("/props?model=served")
                        .body(axum::body::Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(props.status(), axum::http::StatusCode::OK);
            let props: serde_json::Value = serde_json::from_slice(
                &axum::body::to_bytes(props.into_body(), usize::MAX)
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                props["default_generation_settings"]["params"]["json_schema"],
                serde_json::json!({})
            );
            assert_eq!(
                props["default_generation_settings"]["params"]["speculative.types"],
                serde_json::json!(strategy),
                "preset={router_preset}, strategy={strategy}: {props}"
            );
            for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
                for stream in [false, true] {
                    for explicit in [
                        None,
                        Some(serde_json::json!({})),
                        Some(serde_json::json!({"type":"object"})),
                    ] {
                        let chat = path == "/v1/chat/completions";
                        let expected = if chat || explicit.is_some() {
                            "{}"
                        } else {
                            "7"
                        };
                        // Raw hello is even more likely than either JSON
                        // candidate: both contracts must actually mask it.
                        let mut body = serde_json::json!({"model":"served","max_tokens":1,"temperature":0,"stream":stream,"logit_bias":{"0":-1000,"1":-1000,"2":-1000,"3":-1000,"4":1100,"16":1000,"17":900}});
                        if chat {
                            body["messages"] =
                                serde_json::json!([{"role":"user","content":"hello"}]);
                        } else {
                            body["prompt"] = serde_json::json!([0]);
                        }
                        if let Some(schema) = explicit {
                            body["json_schema"] = schema;
                        }
                        let response = router
                            .clone()
                            .oneshot(
                                axum::http::Request::post(path)
                                    .header("content-type", "application/json")
                                    .body(axum::body::Body::from(body.to_string()))
                                    .unwrap(),
                            )
                            .await
                            .unwrap();
                        assert_eq!(
                            response.status(),
                            axum::http::StatusCode::OK,
                            "{router_preset}/{path}/{stream}/{body}"
                        );
                        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                            .await
                            .unwrap();
                        let content = if stream {
                            let text = std::str::from_utf8(&bytes).unwrap();
                            let mut result = String::new();
                            for line in text.lines().filter_map(|line| line.strip_prefix("data: "))
                            {
                                if line == "[DONE]" {
                                    continue;
                                }
                                let event: serde_json::Value = serde_json::from_str(line).unwrap();
                                assert!(event.get("error").is_none(), "{event}");
                                assert!(
                                    event["timings"]["draft_n"].is_null(),
                                    "{strategy}: {event}"
                                );
                                assert!(
                                    event["timings"]["draft_n_accepted"].is_null(),
                                    "{strategy}: {event}"
                                );
                                let part = if path == "/completion" {
                                    event["content"].as_str()
                                } else if chat {
                                    event["choices"][0]["delta"]["content"].as_str()
                                } else {
                                    event["choices"][0]["text"].as_str()
                                };
                                if let Some(part) = part {
                                    result.push_str(part);
                                }
                            }
                            result
                        } else {
                            let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                            assert!(value.get("error").is_none(), "{value}");
                            assert!(value["timings"]["draft_n"].is_null(), "{strategy}: {value}");
                            assert!(
                                value["timings"]["draft_n_accepted"].is_null(),
                                "{strategy}: {value}"
                            );
                            if path == "/completion" {
                                value["content"].as_str().unwrap().to_owned()
                            } else if chat {
                                value["choices"][0]["message"]["content"]
                                    .as_str()
                                    .unwrap()
                                    .to_owned()
                            } else {
                                value["choices"][0]["text"].as_str().unwrap().to_owned()
                            }
                        };
                        assert_eq!(content, expected, "{router_preset}/{path}/{stream}/{body}");
                        let actual: serde_json::Value = serde_json::from_str(&content).unwrap();
                        if expected == "7" {
                            assert_eq!(actual, serde_json::json!(7));
                        } else {
                            assert!(actual.is_object());
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn preset_cli_distinct_callback_keys_keep_child_order_and_direct_last_winner() {
        use clap::{CommandFactory, FromArgMatches};
        let dir = tempfile::tempdir().unwrap();
        let mut rows = Vec::new();
        for word in ["first", "last"] {
            let grammar = format!("root ::= \"{word}\"");
            let schema = format!(r#"{{"const":"{word}"}}"#);
            let gf = dir.path().join(format!("{word}.gbnf"));
            let jf = dir.path().join(format!("{word}.json"));
            std::fs::write(&gf, &grammar).unwrap();
            std::fs::write(&jf, &schema).unwrap();
            rows.push([
                (
                    grammar.clone().into(),
                    ("grammar", serde_json::json!(grammar)),
                ),
                (gf.into_os_string(), ("grammar", serde_json::json!(grammar))),
                (
                    schema.into(),
                    ("json_schema", serde_json::json!({"const":word})),
                ),
                (
                    jf.into_os_string(),
                    ("json_schema", serde_json::json!({"const":word})),
                ),
            ]);
        }
        let flags = [
            "--grammar",
            "--grammar-file",
            "--json-schema",
            "--json-schema-file",
        ];
        for left in 0..4 {
            for right in 0..4 {
                let matches = TestCli::command()
                    .try_get_matches_from([
                        std::ffi::OsString::from("test"),
                        "model".into(),
                        flags[left].into(),
                        rows[0][left].0.clone(),
                        flags[right].into(),
                        rows[1][right].0.clone(),
                    ])
                    .unwrap();
                let invocation = ServeInvocation::from_matches(
                    TestCli::from_arg_matches(&matches).unwrap().serve,
                    &matches,
                )
                .unwrap();
                let direct = server_config_from_args(&invocation.args)
                    .unwrap()
                    .output_constraint
                    .unwrap();
                assert_eq!(&direct.advertised_parameter(), &rows[1][right].1);
                let policy = crate::ModelPresetRuntime::resolve(&invocation.options).unwrap();
                let child = policy.output_constraint.resolve().unwrap().unwrap();
                let expected = if right >= left {
                    &rows[1][right].1
                } else {
                    &rows[0][left].1
                };
                assert_eq!(
                    &child.advertised_parameter(),
                    expected,
                    "left{left}/right{right}"
                );
            }
        }
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn preset_cli_schema_then_bad_grammar_differs_from_direct_startup() {
        use clap::{CommandFactory, FromArgMatches};
        let dir = tempfile::tempdir().unwrap();
        let ini = dir.path().join("native-policy.ini");
        let authored = crate::preset_native_decoder::build();
        let model = authored.path().to_path_buf();
        std::fs::write(
            &ini,
            format!(
                "[*]\nbackend=native\ndevice=cpu\n[served]\nload-on-startup=true\nmodel={}\n",
                model.display()
            ),
        )
        .unwrap();
        let matches = TestCli::command()
            .try_get_matches_from([
                std::ffi::OsString::from("test"),
                "--models-preset".into(),
                ini.as_os_str().to_owned(),
                "--parallel".into(),
                "1".into(),
                "--json-schema".into(),
                "{}".into(),
                "--grammar".into(),
                "root ::= ?".into(),
            ])
            .unwrap();
        let invocation = ServeInvocation::from_matches(
            TestCli::from_arg_matches(&matches).unwrap().serve,
            &matches,
        )
        .unwrap();
        let direct_error = crate::startup_constraint_arg::resolve(&invocation.args).unwrap_err();
        assert!(format!("{direct_error:#}").contains("grammar"));
        let (_, state) = prepare_serve(invocation).await.unwrap();
        let handle = state.registry.lookup_loaded("served").unwrap().unwrap();
        // Keep the authored sampler schema; chat applies its separate
        // empty-object normalization when lowering a selected owner.
        assert_eq!(
            handle
                .output_constraint
                .as_ref()
                .unwrap()
                .advertised_parameter(),
            ("json_schema", serde_json::json!({}))
        );
        assert!(
            handle
                .output_constraint
                .as_ref()
                .unwrap()
                .error_context()
                .contains("json-schema")
        );
        // The same retained key set in a standalone model is not a router
        // child: argv's last grammar must win in the actual loaded handle.
        let matches = TestCli::command()
            .try_get_matches_from([
                std::ffi::OsString::from("test"),
                model.as_os_str().to_owned(),
                "--model-id".into(),
                "direct".into(),
                "--backend".into(),
                "native".into(),
                "--device".into(),
                "cpu".into(),
                "--parallel".into(),
                "1".into(),
                "--json-schema".into(),
                "{}".into(),
                "--grammar".into(),
                r#"root ::= "world""#.into(),
            ])
            .unwrap();
        let invocation = ServeInvocation::from_matches(
            TestCli::from_arg_matches(&matches).unwrap().serve,
            &matches,
        )
        .unwrap();
        let (_, direct) = prepare_serve(invocation).await.unwrap();
        let handle = direct.registry.lookup_loaded("direct").unwrap().unwrap();
        assert_eq!(
            handle
                .output_constraint
                .as_ref()
                .unwrap()
                .advertised_parameter(),
            ("grammar", serde_json::json!(r#"root ::= "world""#))
        );
        use tower::ServiceExt;
        let response = crate::app(direct)
            .oneshot(
                axum::http::Request::post("/completion")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        r#"{"prompt":[0],"n_predict":1,"return_tokens":true,"logit_bias":{"0":-1000,"1":-1000,"2":-1000,"3":-1000,"4":1000}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let output: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(output["tokens"], serde_json::json!([5]));
        assert_eq!(output["content"], "world", "{output}");
        // A readable but malformed earlier file must not be compiled as a
        // temporary child-map winner before the real direct argv selection.
        let malformed = dir.path().join("shadowed-malformed.gbnf");
        std::fs::write(&malformed, "root ::= ?").unwrap();
        let matches = TestCli::command()
            .try_get_matches_from([
                std::ffi::OsString::from("test"),
                model.as_os_str().to_owned(),
                "--model-id".into(),
                "direct".into(),
                "--backend".into(),
                "native".into(),
                "--device".into(),
                "cpu".into(),
                "--parallel".into(),
                "1".into(),
                "--grammar-file".into(),
                malformed.as_os_str().to_owned(),
                "--grammar".into(),
                r#"root ::= "world""#.into(),
            ])
            .unwrap();
        let invocation = ServeInvocation::from_matches(
            TestCli::from_arg_matches(&matches).unwrap().serve,
            &matches,
        )
        .unwrap();
        let (_, direct) = prepare_serve(invocation).await.unwrap();
        let handle = direct.registry.lookup_loaded("direct").unwrap().unwrap();
        assert_eq!(
            handle
                .output_constraint
                .as_ref()
                .unwrap()
                .advertised_parameter(),
            ("grammar", serde_json::json!(r#"root ::= "world""#))
        );
        let response = crate::app(direct)
            .oneshot(
                axum::http::Request::post("/completion")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        r#"{"prompt":[0],"n_predict":1,"return_tokens":true,"logit_bias":{"0":-1000,"1":-1000,"2":-1000,"3":-1000,"4":1000}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let output: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(output["tokens"], serde_json::json!([5]));
        assert_eq!(output["content"], "world", "{output}");
        let matches = TestCli::command()
            .try_get_matches_from([
                std::ffi::OsString::from("test"),
                model.as_os_str().to_owned(),
                "--backend".into(),
                "native".into(),
                "--device".into(),
                "cpu".into(),
                "--parallel".into(),
                "1".into(),
                "--grammar".into(),
                r#"root ::= "world""#.into(),
                "--grammar-file".into(),
                malformed.as_os_str().to_owned(),
            ])
            .unwrap();
        let invocation = ServeInvocation::from_matches(
            TestCli::from_arg_matches(&matches).unwrap().serve,
            &matches,
        )
        .unwrap();
        let error = match prepare_serve(invocation).await {
            Err(error) => format!("{error:#}"),
            Ok(_) => panic!("final malformed grammar file must reject before serving"),
        };
        assert!(
            error.contains("shadowed-malformed.gbnf") && error.contains("grammar-file"),
            "{error}"
        );
    }

    #[test]
    fn preset_cli_file_callback_plan_keeps_captured_payload_after_path_removal() {
        use clap::{CommandFactory, FromArgMatches};
        let scratch = tempfile::tempdir().unwrap();
        for (flag, key, name, text, field, expected) in [
            (
                "--grammar-file",
                "grammar-file",
                "captured.gbnf",
                r#"root ::= "world""#,
                "grammar",
                serde_json::json!(r#"root ::= "world""#),
            ),
            (
                "--json-schema-file",
                "json-schema-file",
                "captured.json",
                r#"{"const":"world"}"#,
                "json_schema",
                serde_json::json!({"const":"world"}),
            ),
        ] {
            let path = scratch.path().join(name);
            std::fs::write(&path, text).unwrap();
            let matches = TestCli::command()
                .try_get_matches_from([
                    std::ffi::OsString::from("test"),
                    "model".into(),
                    flag.into(),
                    path.as_os_str().to_owned(),
                ])
                .unwrap();
            let invocation = ServeInvocation::from_matches(
                TestCli::from_arg_matches(&matches).unwrap().serve,
                &matches,
            )
            .unwrap();
            assert_eq!(invocation.options[key].value.as_str(), "");
            std::fs::remove_file(&path).unwrap();
            let policy = crate::ModelPresetRuntime::resolve(&invocation.options).unwrap();
            let owner = policy.output_constraint.resolve().unwrap().unwrap();
            assert_eq!(owner.advertised_parameter(), (field, expected));
            assert!(
                owner.error_context().contains(name)
                    && owner.error_context().contains("CommandLine")
            );
        }
    }
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn preset_unselected_catalog_callbacks_allow_named_overrides_and_reject_real_inheritors()
    {
        use clap::{CommandFactory, FromArgMatches};
        let scratch = tempfile::tempdir().unwrap();
        let ini = scratch.path().join("catalog-policy.ini");
        let schema = scratch.path().join("selected.json");
        std::fs::write(&schema, "{}").unwrap();
        let missing = scratch.path().join("missing.json");
        let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        for (key, bad, good) in [
            ("json-schema", "{?".to_owned(), "{}".to_owned()),
            (
                "json-schema-file",
                missing.display().to_string(),
                schema.display().to_string(),
            ),
        ] {
            std::fs::write(&ini,format!("[*]\nbackend=native\ndevice=cpu\n{key}={bad}\n[served]\nload-on-startup=true\nmodel={}\n{key}={good}\n",model.display())).unwrap();
            let matches = TestCli::command()
                .try_get_matches_from([
                    std::ffi::OsString::from("test"),
                    "--models-preset".into(),
                    ini.as_os_str().to_owned(),
                    "--parallel".into(),
                    "1".into(),
                ])
                .unwrap();
            let invocation = ServeInvocation::from_matches(
                TestCli::from_arg_matches(&matches).unwrap().serve,
                &matches,
            )
            .unwrap();
            let (_, state) = prepare_serve(invocation).await.unwrap();
            let selected = state.registry.lookup_loaded("served").unwrap().unwrap();
            assert_eq!(
                selected
                    .output_constraint
                    .as_ref()
                    .unwrap()
                    .advertised_parameter(),
                ("json_schema", serde_json::json!({}))
            );
            state
                .registry
                .register_startup_preset(
                    ModelSpec {
                        id: "inheritor".into(),
                        path: std::sync::Arc::from(model.as_path()),
                        package_variant: None,
                        eager: false,
                        warmup: false,
                        preset: None,
                        pinned: false,
                    },
                    None,
                    false,
                )
                .unwrap();
            let error = match state.registry.load("inheritor").await {
                Ok(_) => panic!("an actual inheritor must execute and reject the invalid callback"),
                Err(error) => error,
            };
            let message = format!("{error:#}");
            assert!(
                message.contains("catalog-policy.ini") && message.contains(key),
                "{message}"
            );
            assert!(state.registry.lookup_loaded("inheritor").unwrap().is_none());
            if key == "json-schema-file" {
                // No successful capture existed: repairing the referenced file
                // permits retry against the same pending catalog owner.
                std::fs::write(&missing, "{}").unwrap();
            } else {
                let parsed = crate::model_preset::ModelPresets::from_file(&ini).unwrap();
                let replacement = crate::ModelPresetRuntime::resolve(
                    &parsed.layered("served", &Default::default()).unwrap(),
                )
                .unwrap();
                state.registry.set_startup_defaults(replacement).unwrap();
            }
            let retried = state.registry.load("inheritor").await.unwrap();
            assert_eq!(
                retried
                    .output_constraint
                    .as_ref()
                    .unwrap()
                    .advertised_parameter(),
                ("json_schema", serde_json::json!({}))
            );
            assert_eq!(
                selected
                    .output_constraint
                    .as_ref()
                    .unwrap()
                    .advertised_parameter(),
                ("json_schema", serde_json::json!({}))
            );
        }
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn preset_cli_shadowed_bad_grammar_uses_child_schema_but_final_bad_winner_refuses() {
        use clap::{CommandFactory, FromArgMatches};
        let scratch = tempfile::tempdir().unwrap();
        let ini = scratch.path().join("policy.ini");
        let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        for schema in [true, false] {
            std::fs::write(
                &ini,
                format!(
                    "[*]\nbackend=native\ndevice=cpu\n{}[served]\nload-on-startup=true\nmodel={}\n",
                    if schema { "json-schema={}\n" } else { "" },
                    model.display()
                ),
            )
            .unwrap();
            let matches = TestCli::command()
                .try_get_matches_from([
                    std::ffi::OsString::from("test"),
                    "--models-preset".into(),
                    ini.as_os_str().to_owned(),
                    "--parallel".into(),
                    "1".into(),
                    "--grammar".into(),
                    "root ::= ?".into(),
                ])
                .unwrap();
            let invocation = ServeInvocation::from_matches(
                TestCli::from_arg_matches(&matches).unwrap().serve,
                &matches,
            )
            .unwrap();
            match prepare_serve(invocation).await {
                Ok((_, state)) if schema => {
                    let handle = state.registry.lookup_loaded("served").unwrap().unwrap();
                    assert_eq!(
                        handle
                            .output_constraint
                            .as_ref()
                            .unwrap()
                            .advertised_parameter(),
                        ("json_schema", serde_json::json!({}))
                    );
                    assert!(
                        handle
                            .output_constraint
                            .as_ref()
                            .unwrap()
                            .error_context()
                            .contains("policy.ini")
                    );
                }
                Err(error) if !schema => {
                    let message = format!("{error:#}");
                    assert!(
                        message.contains("grammar") && message.contains("CommandLine"),
                        "{message}"
                    );
                }
                _ => panic!("preset final callback selection did not determine startup success"),
            }
        }
    }

    #[test]
    fn startup_constraint_files_are_bounded_utf8_and_report_paths() {
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("schema.json");
        let parse = |flag: &str| {
            TestCli::try_parse_from([
                std::ffi::OsString::from("test"),
                "model".into(),
                flag.into(),
                path.clone().into_os_string(),
            ])
        };
        std::fs::write(&path, r#"{"const":"world"}"#).unwrap();
        let args = parse("--json-schema-file").unwrap();
        assert!(
            server_config_from_args(&args.serve)
                .unwrap()
                .output_constraint
                .is_some()
        );
        for (flag, contents, expected) in [
            (
                "--json-schema-file",
                b"[]".as_slice(),
                "startup JSON Schema",
            ),
            ("--json-schema-file", b"\xff".as_slice(), "UTF-8"),
            ("--grammar-file", b"\xff".as_slice(), "UTF-8"),
        ] {
            std::fs::write(&path, contents).unwrap();
            let error = parse(flag).unwrap_err().to_string();
            assert!(
                error.contains(flag) && error.contains("schema.json") && error.contains(expected),
                "{error}"
            );
        }
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(nxrt_engine::GenerateOptions::default().max_constraint_bytes as u64 + 1)
            .unwrap();
        for flag in ["--grammar-file", "--json-schema-file"] {
            let error = parse(flag).unwrap_err().to_string();
            assert!(
                error.contains(flag) && error.contains("budget") && error.contains("schema.json"),
                "{error}"
            );
        }
        std::fs::remove_file(&path).unwrap();
        for flag in ["--grammar-file", "--json-schema-file"] {
            let error = parse(flag).unwrap_err().to_string();
            assert!(
                error.contains(flag)
                    && error.contains("cannot open")
                    && error.contains("schema.json"),
                "{error}"
            );
        }
    }

    #[test]
    fn startup_schema_file_short_option_is_normalized_before_clap() {
        use clap::CommandFactory;
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("schema.json");
        std::fs::write(&path, r#"{"const":"world"}"#).unwrap();
        let args = crate::cli_support::normalize_server_args(
            &TestCli::command(),
            [
                std::ffi::OsString::from("test"),
                "model".into(),
                "-jf".into(),
                path.into_os_string(),
            ],
        )
        .unwrap();
        let cli = TestCli::try_parse_from(args).unwrap();
        let constraint = server_config_from_args(&cli.serve)
            .unwrap()
            .output_constraint
            .unwrap();
        assert_eq!(
            constraint.advertised_parameter(),
            ("json_schema", serde_json::json!({"const":"world"}))
        );
    }

    #[test]
    fn startup_constraint_file_payload_is_captured_at_parse_without_reopening() {
        let scratch = tempfile::tempdir().unwrap();
        for (flag, original, replacement, field, expected) in [
            (
                "--grammar-file",
                r#"root ::= "world""#,
                r#"root ::= "changed""#,
                "grammar",
                serde_json::json!(r#"root ::= "world""#),
            ),
            (
                "--json-schema-file",
                r#"{"const":"world"}"#,
                r#"{"const":"changed"}"#,
                "json_schema",
                serde_json::json!({"const":"world"}),
            ),
        ] {
            let path = scratch.path().join("constraint.txt");
            std::fs::write(&path, original).unwrap();
            let args = TestCli::try_parse_from([
                std::ffi::OsString::from("test"),
                "model".into(),
                flag.into(),
                path.clone().into_os_string(),
            ])
            .unwrap();
            std::fs::write(&path, replacement).unwrap();
            let first = server_config_from_args(&args.serve)
                .unwrap()
                .output_constraint
                .unwrap();
            assert_eq!(first.advertised_parameter(), (field, expected.clone()));
            std::fs::remove_file(&path).unwrap();
            let second = server_config_from_args(&args.serve)
                .unwrap()
                .output_constraint
                .unwrap();
            assert_eq!(second.advertised_parameter(), (field, expected));
        }
    }

    #[cfg(unix)]
    #[test]
    fn startup_constraint_file_parser_preserves_non_utf8_paths() {
        use std::os::unix::ffi::OsStringExt;
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join(std::ffi::OsString::from_vec(
            b"constraint-\xff.json".to_vec(),
        ));
        // File systems such as APFS reject this filename before any file can
        // exist. In all Unix environments the opaque OsStr must still reach
        // our reader, producing its contextual file error rather than clap's
        // UTF-8 argument rejection.
        let parse = || {
            TestCli::try_parse_from([
                std::ffi::OsString::from("test"),
                "model".into(),
                "--json-schema-file".into(),
                path.clone().into_os_string(),
            ])
        };
        let error = parse().unwrap_err();
        assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
        let message = error.to_string();
        assert!(
            message.contains("cannot open --json-schema-file"),
            "{message}"
        );
        assert!(
            message.contains(path.to_string_lossy().as_ref()),
            "{message}"
        );

        // Linux file systems allow a real non-UTF8 filename. Exercise successful
        // capture as well, without requiring APFS to accept an illegal name.
        #[cfg(target_os = "linux")]
        {
            std::fs::write(&path, r#"{"const":"world"}"#).unwrap();
            let args = parse().unwrap();
            std::fs::remove_file(path).unwrap();
            let constraint = server_config_from_args(&args.serve)
                .unwrap()
                .output_constraint
                .unwrap();
            assert_eq!(
                constraint.advertised_parameter(),
                ("json_schema", serde_json::json!({"const":"world"}))
            );
        }
    }

    #[test]
    fn startup_invalid_occurrences_fail_before_later_overrides_in_every_position() {
        let scratch = tempfile::tempdir().unwrap();
        let grammar = scratch.path().join("valid.gbnf");
        let schema = scratch.path().join("valid.json");
        let invalid_schema = scratch.path().join("invalid.json");
        let missing = scratch.path().join("missing.gbnf");
        let non_utf8 = scratch.path().join("non-utf8.gbnf");
        let oversized = scratch.path().join("oversized.gbnf");
        std::fs::write(&grammar, r#"root ::= "world""#).unwrap();
        std::fs::write(&schema, r#"{"const":"world"}"#).unwrap();
        std::fs::write(&invalid_schema, "{").unwrap();
        std::fs::write(&non_utf8, b"\xff").unwrap();
        std::fs::File::create(&oversized)
            .unwrap()
            .set_len(nxrt_engine::GenerateOptions::default().max_constraint_bytes as u64 + 1)
            .unwrap();
        let valid = [
            ("--grammar-file", grammar.into_os_string()),
            ("--json-schema-file", schema.into_os_string()),
        ];
        for (flag, value, expected) in [
            (
                "--json-schema",
                std::ffi::OsString::from("{"),
                "startup JSON Schema",
            ),
            ("--grammar-file", missing.into_os_string(), "missing.gbnf"),
            ("--grammar-file", non_utf8.into_os_string(), "non-utf8.gbnf"),
            (
                "--grammar-file",
                oversized.into_os_string(),
                "oversized.gbnf",
            ),
            (
                "--json-schema-file",
                invalid_schema.into_os_string(),
                "invalid.json",
            ),
        ] {
            for position in 0..=2 {
                let mut options = valid.to_vec();
                options.insert(position, (flag, value.clone()));
                let mut argv = vec![std::ffi::OsString::from("test"), "model".into()];
                for (flag, value) in options {
                    argv.extend([flag.into(), value]);
                }
                let error = TestCli::try_parse_from(argv).unwrap_err().to_string();
                assert!(
                    error.contains(flag) && error.contains(expected),
                    "invalid {flag} at {position}: {error}"
                );
            }
        }
    }

    #[test]
    fn startup_shadowed_malformed_grammar_text_is_not_compiled_but_final_winner_is() {
        let scratch = tempfile::tempdir().unwrap();
        let malformed = scratch.path().join("malformed.gbnf");
        let grammar = scratch.path().join("valid.gbnf");
        let schema = scratch.path().join("valid.json");
        std::fs::write(&malformed, "root ::= ?").unwrap();
        std::fs::write(&grammar, r#"root ::= "world""#).unwrap();
        std::fs::write(&schema, r#"{"const":"world"}"#).unwrap();
        let earlier = [
            ("--grammar", std::ffi::OsString::from("root ::= ?")),
            ("--grammar-file", malformed.clone().into_os_string()),
        ];
        let winners = [
            ("--grammar", std::ffi::OsString::from(r#"root ::= "world""#)),
            ("--grammar-file", grammar.into_os_string()),
            (
                "--json-schema",
                std::ffi::OsString::from(r#"{"const":"world"}"#),
            ),
            ("--json-schema-file", schema.into_os_string()),
        ];
        for first in &earlier {
            for (last_index, last) in winners.iter().enumerate() {
                let args = TestCli::try_parse_from([
                    std::ffi::OsString::from("test"),
                    "model".into(),
                    first.0.into(),
                    first.1.clone(),
                    last.0.into(),
                    last.1.clone(),
                ])
                .unwrap();
                let constraint = server_config_from_args(&args.serve)
                    .unwrap()
                    .output_constraint
                    .unwrap();
                let expected = if last_index < 2 {
                    ("grammar", serde_json::json!(r#"root ::= "world""#))
                } else {
                    ("json_schema", serde_json::json!({"const":"world"}))
                };
                assert_eq!(
                    constraint.advertised_parameter(),
                    expected,
                    "{} then {}",
                    first.0,
                    last.0
                );
            }
        }
        for (flag, value) in earlier {
            let args = TestCli::try_parse_from([
                std::ffi::OsString::from("test"),
                "model".into(),
                flag.into(),
                value,
            ])
            .unwrap();
            if flag == "--grammar-file" {
                std::fs::remove_file(&malformed).unwrap();
            }
            let error = format!("{:#}", server_config_from_args(&args.serve).unwrap_err());
            assert!(error.contains(flag) && error.contains("grammar"), "{error}");
            if flag == "--grammar-file" {
                assert!(
                    error.contains("malformed.gbnf") && !error.contains("cannot open"),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn startup_output_constraint_last_option_wins_and_validates() {
        let scratch = tempfile::tempdir().unwrap();
        let grammars = [r#"root ::= "first""#, r#"root ::= "last""#];
        let schemas = [r#"{"const":"first"}"#, r#"{"const":"last"}"#];
        let mut options = Vec::new();
        for index in 0..2 {
            let grammar_file = scratch.path().join(format!("grammar-{index}.gbnf"));
            let schema_file = scratch.path().join(format!("schema-{index}.json"));
            std::fs::write(&grammar_file, grammars[index]).unwrap();
            std::fs::write(&schema_file, schemas[index]).unwrap();
            options.push([
                ("--grammar", std::ffi::OsString::from(grammars[index])),
                ("--grammar-file", grammar_file.into_os_string()),
                ("--json-schema", std::ffi::OsString::from(schemas[index])),
                ("--json-schema-file", schema_file.into_os_string()),
            ]);
        }
        for first in &options[0] {
            for (last_index, last) in options[1].iter().enumerate() {
                let args = TestCli::try_parse_from([
                    std::ffi::OsString::from("test"),
                    "model".into(),
                    first.0.into(),
                    first.1.clone(),
                    last.0.into(),
                    last.1.clone(),
                ])
                .unwrap_or_else(|error| panic!("{} then {}: {error}", first.0, last.0));
                let config = server_config_from_args(&args.serve).unwrap();
                let constraint = config.output_constraint.unwrap();
                let expected = if last_index < 2 {
                    ("grammar", serde_json::json!(grammars[1]))
                } else {
                    ("json_schema", serde_json::json!({"const":"last"}))
                };
                assert_eq!(
                    constraint.advertised_parameter(),
                    expected,
                    "{} then {}",
                    first.0,
                    last.0
                );
            }
        }
        let error = TestCli::try_parse_from(["test", "model", "--json-schema", "[]"])
            .unwrap_err()
            .to_string();
        assert!(error.contains("startup JSON Schema"), "{error}");
    }

    #[test]
    fn server_source_flags_and_value_provenance_use_actual_clap_matches() {
        use clap::{CommandFactory, FromArgMatches};
        let command = TestCli::command();
        let argv = crate::cli_support::normalize_server_args(
            &command,
            [
                "test",
                "-hf",
                "owner/repo:Q4_K_M",
                "-hff",
                "nested/model-Q8_0.gguf",
                "--backend",
                "native",
                "--jinja=false",
                "--ctx-size",
                "0",
            ]
            .map(std::ffi::OsString::from),
        )
        .unwrap();
        let matches = command.try_get_matches_from(argv).unwrap();
        let invocation = ServeInvocation::from_matches(
            TestCli::from_arg_matches(&matches).unwrap().serve,
            &matches,
        )
        .unwrap();
        assert_eq!(
            invocation.args.source.hf_repo.as_deref(),
            Some("owner/repo:Q4_K_M")
        );
        assert_eq!(
            invocation.args.hf_file.as_deref(),
            Some("nested/model-Q8_0.gguf")
        );
        for (key, value) in [("backend", "native"), ("jinja", "false"), ("ctx-size", "0")] {
            assert_eq!(invocation.options[key].value, value);
            assert_eq!(
                invocation.options[key].origin,
                crate::model_preset::OptionOrigin::CommandLine
            );
        }
        assert!(TestCli::try_parse_from(["test", "--hf-file", "model.gguf"]).is_err());
    }

    #[test]
    fn server_environment_provenance_child_probe() {
        use clap::{CommandFactory, FromArgMatches};
        let Ok(mode) = std::env::var("NXRT_SOURCE_PROVENANCE_CHILD") else {
            return;
        };
        let matches = TestCli::command()
            .try_get_matches_from(["test", "--model-cache-dir", "unused-parser-only-cache"])
            .unwrap();
        let invocation = ServeInvocation::from_matches(
            TestCli::from_arg_matches(&matches).unwrap().serve,
            &matches,
        )
        .unwrap();
        assert_eq!(
            invocation.args.source.hf_repo.as_deref(),
            Some("owner/environment")
        );
        assert_eq!(invocation.args.hf_file.as_deref(), Some("dir/Env.gguf"));
        if mode == "env" {
            assert_eq!(invocation.options["backend"].value, "ort");
            assert_eq!(
                invocation.options["backend"].origin,
                crate::model_preset::OptionOrigin::Environment
            );
        } else {
            assert!(
                !invocation.options.contains_key("backend"),
                "clap default must not become an explicit override"
            );
        }
        let matches = TestCli::command()
            .try_get_matches_from(["test", "--backend", "native", "--jinja=false"])
            .unwrap();
        let invocation = ServeInvocation::from_matches(
            TestCli::from_arg_matches(&matches).unwrap().serve,
            &matches,
        )
        .unwrap();
        assert_eq!(
            invocation.options["backend"].origin,
            crate::model_preset::OptionOrigin::CommandLine
        );
        assert_eq!(invocation.options["jinja"].value, "false");
        println!("NXRT_SOURCE_PROVENANCE_CHECKED_{mode}");
    }

    #[test]
    fn server_environment_and_default_origins_are_checked_in_isolated_processes() {
        for mode in ["env", "default"] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args([
                    "--exact",
                    "cli::tests::server_environment_provenance_child_probe",
                    "--nocapture",
                ])
                .env("NXRT_SOURCE_PROVENANCE_CHILD", mode)
                .env("LLAMA_ARG_HF_REPO", "owner/environment")
                .env("LLAMA_ARG_HF_FILE", "dir/Env.gguf")
                .env_remove("ONNX_GENAI_MODEL")
                .env_remove("ONNX_GENAI_MODELS_DIR")
                .env_remove("ONNX_GENAI_MODELS_CONFIG")
                .env_remove("LLAMA_ARG_MODELS_PRESET")
                .env_remove("ONNX_GENAI_BACKEND");
            if mode == "env" {
                command.env("ONNX_GENAI_BACKEND", "ort");
            }
            let output = command.output().unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                String::from_utf8_lossy(&output.stdout)
                    .contains(&format!("NXRT_SOURCE_PROVENANCE_CHECKED_{mode}")),
                "the exact child selector must actually execute its probe"
            );
        }
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn local_ini_uses_server_cwd_and_explicit_cli_overrides_before_native_load() {
        use clap::{CommandFactory, FromArgMatches};
        let working = std::env::current_dir().unwrap();
        let model = tempfile::Builder::new()
            .prefix("preset-model-")
            .tempdir_in(&working)
            .unwrap();
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        for file in [
            "inference_metadata.yaml",
            "model.onnx.textproto",
            "tokenizer.json",
        ] {
            std::fs::copy(source.join(file), model.path().join(file)).unwrap();
        }
        let catalog = tempfile::tempdir().unwrap();
        let ini = catalog.path().join("models.ini");
        std::fs::write(&ini, format!("[*]\nbackend=native\ndevice=cpu\nctx-size=12\ntemp=0.9\n[local]\nmodel={}\nload-on-startup=true\n", model.path().file_name().unwrap().to_str().unwrap())).unwrap();
        let command = TestCli::command();
        let matches = command
            .try_get_matches_from([
                std::ffi::OsString::from("test"),
                "--models-preset".into(),
                ini.into_os_string(),
                "--temperature".into(),
                "0".into(),
                "--ctx-size".into(),
                "8".into(),
            ])
            .unwrap();
        let invocation = ServeInvocation::from_matches(
            TestCli::from_arg_matches(&matches).unwrap().serve,
            &matches,
        )
        .unwrap();
        let (_, state) = prepare_serve(invocation).await.unwrap();
        let handle = state.registry.lookup_loaded("local").unwrap().unwrap();
        assert_eq!(handle.model_max_context, Some(8));
        assert_eq!(
            handle.generation_defaults.as_ref().unwrap().temperature,
            Some(0.)
        );
        use tower::ServiceExt;
        let response = crate::app(state)
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/completion")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        r#"{"model":"local","prompt":[0],"n_predict":2,"return_tokens":true}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let output: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(output["tokens"], serde_json::json!([1, 1]));
    }

    #[test]
    fn reasoning_cli_defaults_overrides_and_range_are_typed() {
        let args = TestCli::try_parse_from(["test", "model"]).unwrap();
        let config = server_config_from_args(&args.serve).unwrap();
        assert_eq!(
            config.reasoning_defaults,
            crate::ReasoningDefaults::default()
        );
        for value in ["-1", "0", "17", "2147483647"] {
            let args = TestCli::try_parse_from([
                "test",
                "model",
                "--reasoning-budget",
                value,
                "--reasoning-budget-message",
                "finish now",
            ])
            .unwrap();
            let config = server_config_from_args(&args.serve).unwrap();
            assert_eq!(
                config.reasoning_defaults.budget.tokens(),
                value.parse::<i32>().unwrap()
            );
            assert_eq!(config.reasoning_defaults.message, "finish now");
        }
        for value in ["-2", "2147483648", "1.5", "unlimited"] {
            let error = TestCli::try_parse_from(["test", "model", "--reasoning-budget", value])
                .unwrap_err();
            assert!(error.to_string().contains("reasoning-budget"));
            assert!(error.to_string().contains("reasoning budget"));
        }
    }

    #[test]
    fn cors_cli_defaults_overrides_and_invalid_policy_are_explicit() {
        for (flags, expected) in [
            (vec![], true),
            (vec!["--no-cors-credentials"], false),
            (vec!["--no-cors-credentials", "--cors-credentials"], true),
            (vec!["--cors-credentials", "--no-cors-credentials"], false),
        ] {
            let args = TestCli::try_parse_from([vec!["test", "model"], flags].concat()).unwrap();
            let config = server_config_from_args(&args.serve).unwrap();
            assert_eq!(config.cors.credentials_enabled(), expected);
        }
        let args =
            TestCli::try_parse_from(["test", "model", "--cors-origins", "not-an-origin"]).unwrap();
        assert!(
            server_config_from_args(&args.serve)
                .unwrap_err()
                .to_string()
                .contains("--cors-origins")
        );
    }

    #[test]
    fn sse_ping_seconds_flow_from_cli_to_server_policy() {
        for value in ["-1", "0", "1", "30"] {
            let args =
                TestCli::try_parse_from(["test", "model", "--sse-ping-interval", value]).unwrap();
            assert_eq!(
                server_config_from_args(&args.serve)
                    .unwrap()
                    .sse_ping_interval,
                value.parse().unwrap()
            );
        }
        for value in ["-2", "0.5", "2147483648"] {
            assert!(
                TestCli::try_parse_from(["test", "model", "--sse-ping-interval", value]).is_err()
            );
        }
    }

    #[test]
    fn api_key_options_combine_csv_and_file_and_fail_on_unreadable_file() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), "# comment\nfile-key\n").unwrap();
        let args = TestCli::try_parse_from([
            "test",
            "model",
            "--api-key",
            "one,two",
            "--api-key",
            "three",
            "--api-key-file",
            file.path().to_str().unwrap(),
        ])
        .unwrap();
        let config = server_config_from_args(&args.serve).unwrap();
        assert!(format!("{:?}", config.api_keys).contains("4"));
        assert!(!format!("{config:?}").contains("file-key"));
        let missing = TestCli::try_parse_from([
            "test",
            "model",
            "--api-key-file",
            "/this-api-key-file-does-not-exist",
        ])
        .unwrap();
        assert!(
            format!("{:#}", server_config_from_args(&missing.serve).unwrap_err())
                .contains("read API key file")
        );
    }
    #[test]
    fn managed_cache_startup_combines_with_one_source_and_keeps_positive_bounds() {
        let args = TestCli::try_parse_from([
            "test",
            "--model-cache-dir",
            "cache",
            "--model-cache-max-bytes",
            "8192",
            "--model-cache-max-files",
            "16",
            "--model-cache-max-models",
            "3",
            "--model-downloads",
            "2",
        ])
        .unwrap();
        let config = server_config_from_args(&args.serve).unwrap();
        assert_eq!(
            config.model_cache_dir.as_deref(),
            Some(std::path::Path::new("cache"))
        );
        assert_eq!(
            (
                config.model_cache_max_bytes.get(),
                config.model_cache_max_files.get(),
                config.model_cache_max_models.get(),
                config.model_downloads.get()
            ),
            (8192, 16, 3, 2)
        );
        assert!(TestCli::try_parse_from(["test", "model", "--model-cache-dir", "cache"]).is_ok());
        assert!(TestCli::try_parse_from(["test"]).is_err());
        assert!(
            TestCli::try_parse_from([
                "test",
                "model",
                "--models-dir",
                "models",
                "--model-cache-dir",
                "cache"
            ])
            .is_err()
        );
        for flag in [
            "--model-cache-max-bytes",
            "--model-cache-max-files",
            "--model-cache-max-models",
            "--model-downloads",
        ] {
            assert!(
                TestCli::try_parse_from(["test", "--model-cache-dir", "cache", flag, "0"]).is_err(),
                "{flag}"
            );
        }
    }

    #[test]
    fn lora_startup_flags_preserve_csv_signed_scale_and_cross_flag_registration_order() {
        use clap::{CommandFactory, FromArgMatches};
        let matches = TestCli::command()
            .try_get_matches_from([
                "test",
                "model-dir",
                "--lora-scaled",
                "negative.gguf:-0.5",
                "--lora",
                "\"comma,path.gguf\",unity.gguf",
                "--lora-scaled",
                "zero.gguf:0",
                "--lora-scaled",
                r#""C:\models\a:b,c.gguf:0.5","\\server\share\adapter,name.gguf:-0.25",a:1:2"#,
                "--lora-init-without-apply",
            ])
            .unwrap();
        let invocation = ServeInvocation::from_matches(
            TestCli::from_arg_matches(&matches).unwrap().serve,
            &matches,
        )
        .unwrap();
        let config = server_config_from_args(&invocation.args).unwrap();
        let files = &config.engine_config.startup_lora;
        assert_eq!(
            files
                .iter()
                .map(|file| file.path.to_str().unwrap())
                .collect::<Vec<_>>(),
            [
                "negative.gguf",
                "comma,path.gguf",
                "unity.gguf",
                "zero.gguf",
                r"C:\models\a:b,c.gguf",
                r"\\server\share\adapter,name.gguf",
                "a:1"
            ]
        );
        assert_eq!(
            files.iter().map(|file| file.scale).collect::<Vec<_>>(),
            [-0.5, 1.0, 1.0, 0.0, 0.5, -0.25, 2.0]
        );
        assert!(config.engine_config.startup_lora_init_without_apply);
        for value in ["missing-scale", "bad.gguf:NaN", "bad.gguf:1:bad"] {
            let parsed =
                TestCli::try_parse_from(["test", "model-dir", "--lora-scaled", value]).unwrap();
            let error = server_config_from_args(&parsed.serve)
                .expect_err("invalid startup value must reject before model loading");
            assert!(format!("{error:#}").contains("--lora-scaled"));
        }
    }

    #[test]
    fn lora_init_without_apply_flag_preserves_explicit_operator_choice() {
        let disabled = TestCli::parse_from(["test", "model-dir", "--lora-init-without-apply"]);
        assert!(
            server_config_from_args(&disabled.serve)
                .unwrap()
                .lora_init_without_apply
        );
        let defaults = TestCli::parse_from(["test", "model-dir"]);
        assert!(
            !server_config_from_args(&defaults.serve)
                .unwrap()
                .lora_init_without_apply
        );
    }

    #[test]
    fn slot_storage_flags_parse_positive_bounds_and_path() {
        let args = TestCli::try_parse_from([
            "test",
            "model-dir",
            "--slot-save-path",
            "states",
            "--slot-save-max-file-bytes",
            "1024",
            "--slot-save-max-total-bytes",
            "4096",
            "--slot-save-max-files",
            "3",
        ])
        .unwrap();
        let config = server_config_from_args(&args.serve).unwrap();
        assert_eq!(
            config.slot_save_path.as_deref(),
            Some(std::path::Path::new("states"))
        );
        assert_eq!(config.slot_save_max_file_bytes.get(), 1024);
        assert_eq!(config.slot_save_max_total_bytes.get(), 4096);
        assert_eq!(config.slot_save_max_files.get(), 3);
        for flag in [
            "--slot-save-max-file-bytes",
            "--slot-save-max-total-bytes",
            "--slot-save-max-files",
        ] {
            assert!(TestCli::try_parse_from(["test", "model-dir", flag, "0"]).is_err());
        }
    }

    #[test]
    fn metrics_runtime_switches_are_real_and_last_explicit_switch_wins() {
        for (flags, expected) in [
            (vec![], true),
            (vec!["--no-metrics"], false),
            (vec!["--no-metrics", "--metrics"], true),
            (vec!["--metrics", "--no-metrics"], false),
        ] {
            let args = std::iter::once("test")
                .chain(std::iter::once("model-dir"))
                .chain(flags);
            let parsed = TestCli::parse_from(args);
            assert_eq!(
                server_config_from_args(&parsed.serve)
                    .unwrap()
                    .endpoint_metrics,
                expected
            );
        }
    }

    #[test]
    fn props_acknowledgement_requires_explicit_enable() {
        let disabled = TestCli::parse_from(["test", "model-dir"]);
        assert!(
            !server_config_from_args(&disabled.serve)
                .unwrap()
                .endpoint_props
        );
        let enabled = TestCli::parse_from(["test", "model-dir", "--props"]);
        assert!(
            server_config_from_args(&enabled.serve)
                .unwrap()
                .endpoint_props
        );
    }

    #[test]
    fn tool_execution_and_proxy_options_are_not_server_capabilities() {
        for flag in [
            "--tools",
            "--tools-max-concurrent",
            "--tools-max-host-bytes",
            "--tools-allow-origin",
            "--mcp-servers-config",
            "--mcp-servers-json",
            "--mcp-max-message-bytes",
            "--tools-runtime",
            "--ui-mcp-proxy",
            "--ui-mcp-proxy-allow-private-urls",
            "--ui-mcp-proxy-max-bytes",
            "--ui-mcp-proxy-max-connections",
            "--ui-mcp-proxy-timeout-secs",
        ] {
            let error = TestCli::try_parse_from(["test", "model-dir", flag]).unwrap_err();
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{flag}: {error}"
            );
        }
    }

    /// Every subcommand takes the model as the first positional argument, and
    /// this one is no exception: a command line learned from `run` works here.
    #[test]
    fn the_model_is_given_positionally_like_every_other_subcommand() {
        let mut args = TestCli::parse_from(["test", "model-dir"]).serve;

        assert_eq!(args.source.model.take(), Some(PathBuf::from("model-dir")));
    }

    /// A single-model server serves one model. A second path is a typo or a
    /// misremembered multi-model flag, and starting anyway serves a model
    /// nobody asked for.
    #[test]
    fn a_second_model_path_is_refused_rather_than_ignored() {
        TestCli::try_parse_from(["test", "one", "two"])
            .expect_err("two different models were named");
    }

    #[test]
    fn parallel_policy_is_auto_by_default_and_explicit_counts_are_bounded() {
        use clap::CommandFactory;
        let normalized = crate::cli_support::normalize_server_args(
            &TestCli::command(),
            ["test", "model-dir", "-np", "2"].map(std::ffi::OsString::from),
        )
        .unwrap();
        assert_eq!(
            TestCli::parse_from(normalized).serve.parallel.get(),
            2,
            "the shared HF/server normalizer must lower the actual -np alias"
        );
        assert_eq!(
            TestCli::command()
                .get_arguments()
                .find(|argument| argument.get_id() == "parallel")
                .unwrap()
                .get_env(),
            Some(std::ffi::OsStr::new("LLAMA_ARG_N_PARALLEL"))
        );
        let default = TestCli::parse_from(["test", "model-dir"]);
        assert_eq!(default.serve.parallel, ParallelWorkerCount::Auto);
        assert_eq!(default.serve.parallel.get(), 4);
        for automatic in ["-1", "-2", "-2147483648"] {
            let flags = TestCli::parse_from(["test", "model-dir", "--parallel", automatic]);
            assert_eq!(flags.serve.parallel, ParallelWorkerCount::Auto);
        }

        let parallel = TestCli::parse_from(["test", "model-dir", "--parallel", "2"]);
        assert_eq!(parallel.serve.parallel.get(), 2);

        for positive in ["65", "2147483647"] {
            let parsed = TestCli::parse_from(["test", "model-dir", "--parallel", positive]);
            assert_eq!(
                parsed.serve.parallel.get(),
                positive.parse::<usize>().unwrap()
            );
        }
        for invalid in ["0", "2147483648", "-2147483649", "2.0", "two"] {
            TestCli::try_parse_from(["test", "model-dir", "--parallel", invalid])
                .expect_err("invalid or out-of-i32-domain slot policy must be refused");
        }
    }

    /// `--model-id` names *the* model, so a multi-model source has nothing for
    /// it to name. Silently ignoring it hid a typo'd invocation.
    #[tokio::test]
    async fn a_model_id_is_refused_alongside_a_multi_model_source() {
        use clap::{CommandFactory, FromArgMatches};
        let matches = TestCli::command().get_matches_from([
            "test",
            "--models-dir",
            "does-not-exist",
            "--model-id",
            "x",
        ]);
        let args = TestCli::from_arg_matches(&matches).unwrap().serve;
        let error = run_serve(ServeInvocation::from_matches(args, &matches).unwrap())
            .await
            .expect_err("no single model to name");
        assert!(error.to_string().contains("--model-id"), "{error}");
    }

    /// `--device` is the spelling every other subcommand uses, and naming a
    /// device has always implied the native decoder on this command.
    #[cfg(feature = "native-backend")]
    #[test]
    fn the_shared_device_flag_selects_the_native_backend() {
        let cli = TestCli::parse_from(["test", "model-dir", "--device", "cpu"]);

        let config = server_config_from_args(&cli.serve).unwrap().engine_config;
        assert_eq!(
            config.decode_backend,
            nxrt_engine::EngineDecodeBackend::Native
        );
        assert_eq!(
            config.native_device,
            Some(nxrt_engine::NativeDecodeDevice::Cpu)
        );
    }

    /// #1064: `--max-batch N` must *shape the decode session*, not merely be    /// checked against a capability derived from a session built for one
    /// sequence. Before this, batch-N could only be enabled by
    /// `ONNX_GENAI_NATIVE_DECODE_BATCH`, so `--max-batch 4` was refused at
    /// startup with "this backend decodes at most 1 sequence(s) concurrently".
    #[cfg(feature = "native-backend")]
    #[test]
    fn serve_max_batch_requests_the_native_decode_batch_extent() {
        let cli = TestCli::parse_from(["test", "model-dir", "--max-batch", "4"]);

        assert_eq!(
            server_config_from_args(&cli.serve)
                .unwrap()
                .engine_config
                .native_decode_batch,
            Some(4)
        );
    }

    /// Omitting `--max-batch` defers to engine config/env resolution (`None`),
    /// while an explicit `--max-batch 1` pins `Some(1)` so CLI overrides any
    /// ambient `ONNX_GENAI_NATIVE_DECODE_BATCH`.
    #[cfg(feature = "native-backend")]
    #[test]
    fn serve_leaves_single_sequence_decode_untouched() {
        let omitted = TestCli::parse_from(["test", "model-dir"]);
        let explicit_one = TestCli::parse_from(["test", "model-dir", "--max-batch", "1"]);

        assert_eq!(
            server_config_from_args(&omitted.serve)
                .unwrap()
                .engine_config
                .native_decode_batch,
            None
        );
        assert_eq!(
            server_config_from_args(&explicit_one.serve)
                .unwrap()
                .engine_config
                .native_decode_batch,
            Some(1)
        );
    }

    #[test]
    fn serve_disk_spill_limit_is_explicit_and_reaches_shared_engine_policy() {
        let default = TestCli::parse_from(["test", "model.gguf"]);
        assert_eq!(
            server_config_from_args(&default.serve)
                .unwrap()
                .engine_config
                .limits
                .disk_spill_limit,
            None
        );
        let parsed = TestCli::parse_from([
            "test",
            "model.gguf",
            "--backend",
            "native",
            "--device",
            "cpu",
            "--disk-spill-limit",
            "32MiB",
        ]);
        assert_eq!(
            server_config_from_args(&parsed.serve)
                .unwrap()
                .engine_config
                .limits
                .disk_spill_limit,
            Some(ResourceLimit::Bytes(32 * 1024 * 1024))
        );
        assert!(
            TestCli::try_parse_from(["test", "model.gguf", "--gguf-import-cache-dir", "/unused"])
                .is_err(),
            "removed conversion-cache flag has no compatibility alias"
        );
        let error =
            TestCli::try_parse_from(["test", "model.gguf", "--disk-spill-limit", "not-a-budget"])
                .err()
                .unwrap()
                .to_string();
        assert!(
            error.contains("disk-spill-limit") && error.contains("LIMIT"),
            "{error}"
        );
    }

    #[test]
    fn serve_context_reaches_cold_load_configuration_and_zero_preserves_source() {
        for (value, expected) in [("16", Some(16)), ("0", None)] {
            let cli = TestCli::parse_from(["test", "model-dir", "--ctx-size", value]);
            let config = server_config_from_args(&cli.serve).unwrap();
            assert_eq!(
                config
                    .engine_config
                    .context_limit
                    .map(std::num::NonZeroUsize::get),
                expected
            );
        }
    }

    #[test]
    fn serve_vram_limit_flows_into_engine_config_before_load() {
        let cli = TestCli::parse_from(["test", "model-dir", "--vram-limit", "6000000000"]);

        let config = server_config_from_args(&cli.serve).unwrap();

        assert_eq!(
            config.engine_config.limits.vram_limit,
            ResourceLimit::Bytes(6_000_000_000)
        );
    }

    #[test]
    fn serve_vram_limit_accepts_fraction_and_auto() {
        let fraction = TestCli::parse_from(["test", "model-dir", "--vram-limit", "0.5"]);
        let auto = TestCli::parse_from(["test", "model-dir", "--vram-limit", "auto"]);

        assert_eq!(
            server_config_from_args(&fraction.serve)
                .unwrap()
                .engine_config
                .limits
                .vram_limit,
            ResourceLimit::Fraction(0.5)
        );
        assert_eq!(
            server_config_from_args(&auto.serve)
                .unwrap()
                .engine_config
                .limits
                .vram_limit,
            ResourceLimit::Auto
        );
    }
    #[test]
    fn native_prompt_batch_limit_is_positive_and_flows_to_server_config() {
        let cli = TestCli::parse_from(["test", "model-dir", "--max-completion-prompts", "3"]);
        assert_eq!(
            server_config_from_args(&cli.serve)
                .unwrap()
                .max_completion_prompts
                .get(),
            3
        );
        let error = TestCli::try_parse_from(["test", "model-dir", "--max-completion-prompts", "0"])
            .unwrap_err();
        assert!(error.to_string().contains("--max-completion-prompts"));
    }
    #[test]
    fn infill_resource_limits_have_shared_defaults_and_positive_overrides() {
        let defaults = ServerConfig::default();
        let parsed = TestCli::parse_from(["test", "model-dir"]);
        let configured = server_config_from_args(&parsed.serve).unwrap();
        assert_eq!(configured.max_infill_files, defaults.max_infill_files);
        assert_eq!(
            configured.max_infill_filename_bytes,
            defaults.max_infill_filename_bytes
        );
        assert_eq!(
            configured.max_infill_context_bytes,
            defaults.max_infill_context_bytes
        );
        assert_eq!(
            configured.max_infill_template_operations,
            defaults.max_infill_template_operations
        );
        let parsed = TestCli::parse_from([
            "test",
            "model-dir",
            "--max-infill-files",
            "3",
            "--max-infill-filename-bytes",
            "17",
            "--max-infill-context-bytes",
            "1024",
            "--max-infill-template-operations",
            "200",
        ]);
        let configured = server_config_from_args(&parsed.serve).unwrap();
        assert_eq!(configured.max_infill_files.get(), 3);
        assert_eq!(configured.max_infill_filename_bytes.get(), 17);
        assert_eq!(configured.max_infill_context_bytes.get(), 1024);
        assert_eq!(configured.max_infill_template_operations.get(), 200);
        for flag in [
            "--max-infill-files",
            "--max-infill-filename-bytes",
            "--max-infill-context-bytes",
            "--max-infill-template-operations",
        ] {
            let error = TestCli::try_parse_from(["test", "model-dir", flag, "0"]).unwrap_err();
            assert!(error.to_string().contains(flag), "{error}");
        }
    }
    #[test]
    fn transcription_resource_limits_are_positive_and_forwarded() {
        let cli = TestCli::parse_from([
            "test",
            "model-dir",
            "--max-transcription-frames",
            "17",
            "--max-transcription-text-bytes",
            "512",
            "--max-transcription-input-tokens",
            "13",
            "--max-transcription-prompt-bytes",
            "1024",
            "--max-transcription-template-operations",
            "99",
        ]);
        let config = server_config_from_args(&cli.serve).unwrap();
        assert_eq!(config.max_transcription_frames.get(), 17);
        assert_eq!(config.max_transcription_text_bytes.get(), 512);
        assert_eq!(config.max_transcription_input_tokens.get(), 13);
        assert_eq!(config.max_transcription_prompt_bytes.get(), 1024);
        assert_eq!(config.max_transcription_template_operations.get(), 99);
        for flag in [
            "--max-transcription-input-tokens",
            "--max-transcription-prompt-bytes",
            "--max-transcription-template-operations",
            "--max-transcription-frames",
            "--max-transcription-text-bytes",
        ] {
            assert!(TestCli::try_parse_from(["test", "model-dir", flag, "0"]).is_err());
        }
    }
    #[test]
    fn decision_resource_limits_are_positive_and_forwarded() {
        let args = TestCli::parse_from([
            "test",
            "model-dir",
            "--max-decision-media-bytes",
            "4096",
            "--max-decision-input-tokens",
            "256",
            "--max-decision-questions",
            "3",
            "--max-decision-options",
            "8",
        ]);
        let config = server_config_from_args(&args.serve).unwrap();
        assert_eq!(config.max_decision_media_bytes.get(), 4096);
        assert_eq!(config.max_decision_input_tokens.get(), 256);
        assert_eq!(config.max_decision_questions.get(), 3);
        assert_eq!(config.max_decision_options.get(), 8);
        for flag in [
            "--max-decision-media-bytes",
            "--max-decision-input-tokens",
            "--max-decision-questions",
            "--max-decision-prompt-bytes",
            "--max-decision-template-operations",
            "--max-decision-options",
        ] {
            assert!(
                TestCli::try_parse_from(["test", "model-dir", flag, "0"]).is_err(),
                "{flag}"
            );
        }
    }

    #[test]
    fn reranking_resource_limits_are_positive_and_flow_to_server_config() {
        let cli = TestCli::parse_from([
            "test",
            "model-dir",
            "--max-rerank-input-tokens",
            "256",
            "--max-rerank-documents",
            "8",
            "--max-rerank-media-bytes",
            "2048",
        ]);
        let config = server_config_from_args(&cli.serve).unwrap();
        assert_eq!(config.max_rerank_input_tokens.get(), 256);
        assert_eq!(config.max_rerank_documents.get(), 8);
        assert_eq!(config.max_rerank_media_bytes.get(), 2048);
        for flag in [
            "--max-rerank-input-tokens",
            "--max-rerank-documents",
            "--max-rerank-media-bytes",
        ] {
            let error = TestCli::try_parse_from(["test", "model-dir", flag, "0"]).unwrap_err();
            assert!(error.to_string().contains(flag));
        }
    }

    #[test]
    fn serve_max_loaded_memory_and_reload_source_reach_server_config() {
        let cli = TestCli::parse_from([
            "test",
            "--models-config",
            "/tmp/models.toml",
            "--max-loaded-memory",
            "32GiB",
        ]);
        let config = server_config_from_args(&cli.serve).unwrap();
        assert_eq!(
            config.max_loaded_memory_bytes,
            Some(32 * 1024 * 1024 * 1024)
        );
        assert_eq!(
            config.reload_source,
            Some(crate::models_config::ModelReloadSource::ConfigFile(
                std::path::PathBuf::from("/tmp/models.toml")
            ))
        );

        let cli_auto = TestCli::parse_from([
            "test",
            "--models-config",
            "/tmp/models.toml",
            "--max-loaded-memory",
            "auto",
        ]);
        let auto_cfg = server_config_from_args(&cli_auto.serve).unwrap();
        let total = nxrt_engine::host_ram_total_bytes().expect("host RAM measurable");
        let auto_bytes = auto_cfg
            .max_loaded_memory_bytes
            .expect("auto must resolve to a real host-profile byte budget");
        assert!(auto_bytes > 0 && auto_bytes < total);

        let cli_frac = TestCli::parse_from([
            "test",
            "--models-config",
            "/tmp/models.toml",
            "--max-loaded-memory",
            "0.5",
        ]);
        let frac_cfg = server_config_from_args(&cli_frac.serve).unwrap();
        let expected_half = ((total as f64) * 0.5).round() as u64;
        assert_eq!(frac_cfg.max_loaded_memory_bytes, Some(expected_half));

        let cli_reserve = TestCli::parse_from([
            "test",
            "--models-config",
            "/tmp/models.toml",
            "--os-memory-reserve",
            "1GiB",
            "--max-loaded-memory",
            "auto",
        ]);
        let reserve_cfg = server_config_from_args(&cli_reserve.serve).unwrap();
        assert_eq!(
            reserve_cfg.engine_config.limits.os_memory_reserve,
            Some(1 << 30)
        );
        assert_eq!(reserve_cfg.max_loaded_memory_bytes, Some(total - (1 << 30)));

        let cli_zero = TestCli::parse_from([
            "test",
            "--models-config",
            "/tmp/models.toml",
            "--os-memory-reserve",
            "0",
            "--max-loaded-memory",
            "auto",
        ]);
        let zero_cfg = server_config_from_args(&cli_zero.serve).unwrap();
        assert_eq!(zero_cfg.engine_config.limits.os_memory_reserve, Some(0));
        assert_eq!(zero_cfg.max_loaded_memory_bytes, Some(total));

        let err = TestCli::try_parse_from(["test", "model.gguf", "--os-memory-reserve", "0.2"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("explicit byte size"), "{err}");
    }
}
