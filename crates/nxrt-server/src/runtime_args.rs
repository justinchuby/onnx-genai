//! Runtime-selection flags shared by every command-line entry point.
//!
//! # Why these live here rather than next to each command
//!
//! `generate`, `run`, `transcribe` and `serve` all have to answer the same four
//! questions before a model can load: which decode backend, which device, how
//! much VRAM, how much host RAM. They used to answer them in two different
//! places with two different spellings — the generation commands took
//! `--backend`/`--device`, while `serve` took neither and instead inferred the
//! backend from a `--native-device` flag that existed nowhere else (now
//! `--device`, shared by every subcommand). The result
//! was that a command line learned from `run` was rejected by `serve`, and the
//! flag that did work was undiscoverable from the other subcommands' help.
//!
//! Defining the flags once removes the possibility of that drift: a flag added
//! here appears on every command, with the same name, the same value grammar
//! and the same help text.
//!
//! This crate is the shared home because it is the lowest layer that both the
//! unified CLI and the standalone server binary already depend on, and it
//! already carries `clap` with the `env` feature.

use std::num::NonZeroUsize;

use clap::Args;
use nxrt_engine::{
    EngineConfig, EngineDecodeBackend, ImportedKvStorage, ResourceLimit, parse_resource_limit,
};
use nxrt_model_io::gguf_source::GgufSourceSelection;

#[cfg(feature = "native-backend")]
use nxrt_engine::NativeDecodeDevice;

/// Implemented speculative strategies.
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum SpeculationType {
    None,
    NgramSimple,
    #[value(name = "ngram-map-k")]
    NgramMapK,
    #[value(name = "ngram-map-k4v")]
    NgramMapK4v,
    NgramMod,
    /// Native GGUF MTP sidecar from the hot-switchable proposer pool.
    Mtp,
    /// DFlash2 parallel diffusion drafter from the proposer pool.
    Dflash2,
    /// Cooperative DMTP (MTP + DFlash2) from the proposer pool.
    Dmtp,
    /// GGUF EAGLE-3 drafter from the proposer pool.
    Eagle3,
}

#[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum AnePhase {
    Prefill,
    Both,
}
/// Backend, device and memory-ceiling flags.
#[derive(Debug, Args, Default, Clone)]
pub struct EngineArgs {
    #[cfg(feature = "native-backend")]
    /// Opt in to stateless Native CPU still-image chat with this Host KV peak limit in bytes.
    #[arg(long, value_name = "BYTES", requires = "mmproj")]
    pub gguf_windowed_image_max_peak_kv_bytes: Option<std::num::NonZeroUsize>,
    #[cfg(feature = "native-backend")]
    /// Build a single-sequence unpadded fixed KV graph for dense GGUF attention.
    #[arg(long)]
    pub fixed_attention: bool,
    #[cfg(all(
        feature = "native-backend",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    /// Run the complete decoder through a trusted Drift Metal plugin with mapped weights.
    #[arg(long, value_name = "DYLIB", conflicts_with = "device")]
    pub drift_metal: Option<std::path::PathBuf>,
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    /// Use ANE for prefill or both phases on CPU, or for prefill alongside --drift-metal.
    #[arg(long, value_enum)]
    pub ane: Option<AnePhase>,
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    /// Store Q4_0 ANE weights as INT4 constants. Cold compilation can take minutes.
    #[arg(long, requires = "ane")]
    pub ane_blockwise: bool,
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    /// Run this many leading blocks on the mixed Host provider before Drift.
    #[arg(long,requires_all=["ane","drift_metal","fixed_attention"],conflicts_with_all=["calibrate_prefill","ane_prefill_min_tokens","drift_projection","calibrate_projection"])]
    pub ane_cut: Option<std::num::NonZeroUsize>,
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    /// Compare split and whole forwards per shape and concurrent load.
    #[arg(long, requires = "ane_cut")]
    pub calibrate_pipeline: bool,
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    /// Route fresh prompts of at least this many tokens to ANE prefill (default 2).
    #[arg(long, requires_all = ["ane", "drift_metal"])]
    pub ane_prefill_min_tokens: Option<std::num::NonZeroUsize>,
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    /// Compare both prefill paths on eight live prompts per length and output mode.
    #[arg(long, requires_all = ["ane", "drift_metal"])]
    pub calibrate_prefill: bool,
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    /// Maximum resident FP16 weight bytes for ANE (default 2 GiB).
    #[arg(long, requires = "ane")]
    pub ane_weight_bytes: Option<std::num::NonZeroU64>,
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    /// Expected prompt tokens used to rank regions at load (default 128).
    #[arg(long, requires = "ane")]
    pub ane_prompt_rows: Option<std::num::NonZeroUsize>,
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    /// Expected decode steps per prompt for placement (default 32).
    #[arg(long, requires = "ane")]
    pub ane_decode_steps: Option<usize>,
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    /// Drift Metal host plugin for eligible packed decode projections.
    #[arg(long, requires = "ane", value_name = "DYLIB")]
    pub drift_projection: Option<std::path::PathBuf>,
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    /// Compare Drift with streamed CPU on the first 12 eligible rows per projection.
    #[arg(long, requires = "drift_projection")]
    pub calibrate_projection: bool,
    /// Explicit original HF config for missing GGUF semantic facts. No automatic discovery or download.
    #[arg(long, value_name = "FILE")]
    pub hf_config: Option<std::path::PathBuf>,
    /// Explicit semantic JSON source used by the selected GGUF frontend. May be repeated by role.
    #[arg(long, value_name = "ROLE=PATH", value_parser = parse_gguf_source_config)]
    pub gguf_source_config: Vec<(String, std::path::PathBuf)>,
    /// Attention KV storage dtype in the graph built from a bare GGUF: f32 (default), f16 or bf16.
    /// Distinct from --kv-cache-dtype (paged mirror codec), which must stay f32 for bare GGUF.
    /// KV cache storage dtype for bare GGUF import (`f32`, `f16`, `bf16`, `f8`/`fp8`).
    #[arg(long, value_name = "f32|f16|bf16|fp8", env = "ONNX_GENAI_GGUF_KV_STORAGE", value_parser = parse_gguf_kv_storage)]
    pub gguf_kv_storage: Option<ImportedKvStorage>,
    /// Original GGUF multimodal companion for the selected decoder.
    /// The Engine validates its complete graph and source contract at load time.
    #[arg(long, env = "LLAMA_ARG_MMPROJ", value_name = "FILE")]
    pub mmproj: Option<std::path::PathBuf>,
    /// Speculative strategy. Other upstream strategies need their own execution participants.
    #[arg(long = "spec-type", value_enum)]
    pub spec_type: Option<SpeculationType>,
    #[arg(long, overrides_with = "spec_ngram_simple_size_n", value_parser = clap::value_parser!(u16).range(1..=1024))]
    pub spec_ngram_simple_size_n: Option<u16>,
    #[arg(long, overrides_with = "spec_ngram_simple_size_m", value_parser = clap::value_parser!(u16).range(1..=1024))]
    pub spec_ngram_simple_size_m: Option<u16>,
    /// Retained for pinned CLI compatibility; ngram-simple does not use min-hits.
    #[arg(long, overrides_with = "spec_ngram_simple_min_hits", value_parser = clap::value_parser!(u32).range(1..=2147483647))]
    pub spec_ngram_simple_min_hits: Option<u32>,

    /// Lookup n-gram width for map-k (default: 12).
    #[arg(long, overrides_with = "spec_ngram_map_k_size_n", value_parser = clap::value_parser!(u16).range(1..=1024))]
    pub spec_ngram_map_k_size_n: Option<u16>,
    /// Maximum copied continuation width for map-k (default: 48).
    #[arg(long, overrides_with = "spec_ngram_map_k_size_m", value_parser = clap::value_parser!(u16).range(1..=1024))]
    pub spec_ngram_map_k_size_m: Option<u16>,
    /// Retained pinned map-k parameter; map-k does not filter proposals by hits (default: 1).
    #[arg(long, overrides_with = "spec_ngram_map_k_min_hits", value_parser = clap::value_parser!(u32).range(1..=2147483647))]
    pub spec_ngram_map_k_min_hits: Option<u32>,
    /// Lookup n-gram width for map-k4v (default: 12).
    #[arg(long, overrides_with = "spec_ngram_map_k4v_size_n", value_parser = clap::value_parser!(u16).range(1..=1024))]
    pub spec_ngram_map_k4v_size_n: Option<u16>,
    /// Maximum copied continuation width for map-k4v (default: 48).
    #[arg(long, overrides_with = "spec_ngram_map_k4v_size_m", value_parser = clap::value_parser!(u16).range(1..=1024))]
    pub spec_ngram_map_k4v_size_m: Option<u16>,
    /// Minimum map-k4v continuation hits; values above 65535 wrap as upstream uint16 (default: 1).
    #[arg(long, overrides_with = "spec_ngram_map_k4v_min_hits", value_parser = clap::value_parser!(u32).range(1..=2147483647))]
    pub spec_ngram_map_k4v_min_hits: Option<u32>,

    /// ngram-mod lookup width (default: 24).
    #[arg(long, overrides_with = "spec_ngram_mod_n_match", value_parser = clap::value_parser!(u16).range(1..=1024))]
    pub spec_ngram_mod_n_match: Option<u16>,
    /// Minimum continuation before an early lookup miss; zero is valid (default: 48).
    #[arg(long, overrides_with = "spec_ngram_mod_n_min", value_parser = clap::value_parser!(u16).range(0..=1024))]
    pub spec_ngram_mod_n_min: Option<u16>,
    /// Maximum continuation length; zero disables draft work (default: 64).
    #[arg(long, overrides_with = "spec_ngram_mod_n_max", value_parser = clap::value_parser!(u16).range(0..=1024))]
    pub spec_ngram_mod_n_max: Option<u16>,

    /// Path to the matching standalone Native MTP sidecar GGUF (Qwen4Exp or NemoChonk).
    /// loaded into the zero-reload hot-switchable proposer pool.
    #[arg(long = "mtp-model", env = "ONNX_GENAI_MTP_MODEL", value_name = "FILE")]
    pub mtp_model: Option<std::path::PathBuf>,
    /// Path to a DFlash2 sidecar GGUF (e.g. `dflash-Qwen4-35B-A3B-Q8_0.gguf`)
    /// loaded into the zero-reload hot-switchable proposer pool.
    #[arg(
        long = "dflash-model",
        env = "ONNX_GENAI_DFLASH_MODEL",
        value_name = "FILE"
    )]
    pub dflash_model: Option<std::path::PathBuf>,
    /// Path to an EAGLE-3 sidecar GGUF loaded into the proposer pool.
    #[arg(
        long = "eagle3-model",
        env = "ONNX_GENAI_EAGLE3_MODEL",
        value_name = "FILE"
    )]
    pub eagle3_model: Option<std::path::PathBuf>,
    /// Maximum draft tokens proposed per verification step for MTP/DFlash2/DMTP/EAGLE-3.
    #[arg(long = "spec-draft-max", env = "ONNX_GENAI_SPEC_DRAFT_MAX", value_parser = clap::value_parser!(u16).range(1..=11))]
    pub spec_draft_max: Option<u16>,
    /// Expose virtual `<model>@plain`, `<model>@ngram`, `<model>@mtp`, etc.
    /// aliases in `/v1/models` backed by the single loaded Engine for one-click
    /// hot-switching in Open WebUI and other OpenAI clients.
    #[arg(long = "speculative-aliases", env = "ONNX_GENAI_SPECULATIVE_ALIASES")]
    pub speculative_aliases: bool,

    /// Decoder backend: native by default; ort/auto are reference test modes.
    #[arg(
        long,
        value_name = "auto|ort|native",
        env = "ONNX_GENAI_BACKEND",
        value_parser = parse_decode_backend,
        default_value = "native"
    )]
    pub backend: EngineDecodeBackend,

    /// Memory ceiling the engine may use for weights and KV cache: a byte count
    /// (`8GiB`), a fraction of detected capacity (`0.9`), or `auto`.
    ///
    /// An explicit byte value is authoritative — the runtime's device-capacity
    /// probe is still provisional, so this is how you tell it what is really
    /// available. Raising it enlarges the KV cache, and therefore the context
    /// that fits.
    #[arg(long, value_name = "LIMIT", env = "ONNX_GENAI_VRAM_LIMIT", value_parser = parse_limit)]
    pub vram_limit: Option<ResourceLimit>,

    /// Host RAM ceiling: a byte count (`48GiB`), a fraction (`0.85`), or `auto`
    /// (the default: detected host/cgroup RAM minus `--os-memory-reserve`).
    #[arg(long, value_name = "LIMIT", env = "ONNX_GENAI_HOST_RAM_LIMIT", value_parser = parse_limit)]
    pub host_ram_limit: Option<ResourceLimit>,

    /// Explicit OS safety memory reserve in bytes (e.g. `4GiB`, `8GB`, or `0`)
    /// subtracted from detected host/cgroup RAM when `--host-ram-limit` or
    /// `--max-loaded-memory` is `auto`. Falls back to `ONNX_GENAI_OS_MEMORY_RESERVE`
    /// when omitted; if neither is set, uses a platform-adaptive default
    /// (4–16 GiB on macOS unified memory, 512 MiB–4 GiB on headless Linux,
    /// 2–8 GiB on Linux desktop, 3–12 GiB on Windows desktop).
    #[arg(long, value_name = "BYTES", value_parser = parse_bytes_limit)]
    pub os_memory_reserve: Option<u64>,

    /// nxrt Disk capacity for offload. Disabled unless explicitly authorized;
    /// bare GGUF graph construction is in memory and needs no Disk allowance.
    #[arg(long, value_name = "LIMIT", env = "ONNX_GENAI_DISK_SPILL_LIMIT", value_parser = parse_limit)]
    pub disk_spill_limit: Option<ResourceLimit>,

    /// Directory for two-tier RAM+SSD SHA-256 block-chained prefix & recurrent
    /// sidecar KV caching (persists warm prefixes across requests and restarts).
    #[arg(long, value_name = "DIR", env = "ONNX_GENAI_KV_CACHE_DIR")]
    pub kv_cache_dir: Option<std::path::PathBuf>,

    /// Hot RAM tier byte budget for tiered prefix block caching (e.g. `2GiB`).
    #[arg(long, value_name = "BYTES", env = "ONNX_GENAI_KV_CACHE_RAM_BYTES", value_parser = parse_limit)]
    pub kv_cache_ram_bytes: Option<ResourceLimit>,

    /// Cold SSD tier byte budget for tiered prefix block caching (e.g. `16GiB`).
    #[arg(long, value_name = "BYTES", env = "ONNX_GENAI_KV_CACHE_DISK_BYTES", value_parser = parse_limit)]
    pub kv_cache_disk_bytes: Option<ResourceLimit>,

    /// Token alignment width per SHA-256 chained prefix block (default: `256`).
    #[arg(long, value_name = "TOKENS", env = "ONNX_GENAI_KV_CACHE_BLOCK_TOKENS")]
    pub kv_cache_block_tokens: Option<NonZeroUsize>,

    /// Device the native decode backend runs on: `cpu`, `cuda`, `cuda:N`, or
    /// `auto`.
    ///
    /// `auto` (the default) takes the device from the model's declared execution
    /// providers, and — because most exported models declare none — falls back to
    /// probing for a usable accelerator rather than assuming the CPU (#1551). Pass
    /// `--device cpu` to decode on the CPU on a machine that has a GPU. The
    /// resolved device is logged on every run. Ignored by the ORT backend, which
    /// selects providers from the model's own session options.
    #[arg(
        long,
        value_name = "auto|cpu|cuda[:N]",
        env = "ONNX_GENAI_DEVICE",
        value_parser = parse_device
    )]
    pub device: Option<DeviceChoice>,
}

/// A `--device` value. `Auto` is distinct from an absent flag only in intent;
/// both defer to the model's declared providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceChoice {
    /// Take the device from the model's declared execution providers.
    Auto,
    /// Decode on the CPU.
    Cpu,
    /// Decode on CUDA, optionally on a named device index.
    Cuda(Option<u32>),
}

/// Parse a `--device` value.
///
/// Refuses anything else rather than silently falling back: a user who asks for
/// a device they cannot have should be told, not quietly given the CPU. That
/// silent fallback is exactly what #1064 documents.
pub fn parse_device(input: &str) -> Result<DeviceChoice, String> {
    let raw = input.trim();
    let lowered = raw.to_ascii_lowercase();
    match lowered.as_str() {
        "auto" => Ok(DeviceChoice::Auto),
        "cpu" => Ok(DeviceChoice::Cpu),
        "cuda" | "gpu" => Ok(DeviceChoice::Cuda(None)),
        _ => match lowered.strip_prefix("cuda:") {
            Some(index) => index
                .parse::<u32>()
                .map(|index| DeviceChoice::Cuda(Some(index)))
                .map_err(|_| {
                    format!("'{raw}' is not a valid device: expected a CUDA index, as in 'cuda:0'")
                }),
            None => Err(format!(
                "'{raw}' is not a valid device: expected 'auto', 'cpu', 'cuda', or 'cuda:N'"
            )),
        },
    }
}

/// Parse a `--backend` value.
pub fn parse_decode_backend(name: &str) -> Result<EngineDecodeBackend, String> {
    name.parse::<EngineDecodeBackend>().map_err(|_| {
        format!(
            "What: {name:?} is not a decode backend. \
             Why: the choices are fixed by the engine, not by the model. \
             How: use auto, ort, or native."
        )
    })
}

/// The name `--backend` would have been given for `backend`.
pub fn decode_backend_name(backend: EngineDecodeBackend) -> &'static str {
    backend.as_str()
}

/// Parse a `--vram-limit` / `--host-ram-limit` value.
pub fn parse_limit(input: &str) -> Result<ResourceLimit, String> {
    parse_resource_limit(input).map_err(|error| {
        format!(
            "What: the memory limit {input:?} was rejected. \
             Why: {error}. \
             How: pass a byte count such as 8GiB, a fraction such as 0.9, or auto."
        )
    })
}

/// Parse an explicit byte-only memory parameter such as `--os-memory-reserve`.
pub fn parse_bytes_limit(input: &str) -> Result<u64, String> {
    match parse_resource_limit(input) {
        Ok(ResourceLimit::Bytes(bytes)) => Ok(bytes),
        Ok(_) => Err(format!(
            "What: the byte size {input:?} was rejected. \
             Why: an explicit byte size is required (fractions and `auto` are not allowed here). \
             How: pass a byte count such as 4GiB, 8GB, or 0."
        )),
        Err(error) => Err(format!(
            "What: the byte size {input:?} was rejected. \
             Why: {error}. \
             How: pass a byte count such as 4GiB, 8GB, or 0."
        )),
    }
}

/// Parse a `--gguf-kv-storage` value.
pub fn parse_gguf_kv_storage(input: &str) -> Result<ImportedKvStorage, String> {
    match input.trim().to_ascii_lowercase().as_str() {
        "f32" => Ok(ImportedKvStorage::Float32),
        "f16" => Ok(ImportedKvStorage::Float16),
        "bf16" => Ok(ImportedKvStorage::Bfloat16),
        "f8" | "fp8" | "f8e4m3" | "f8e4m3fn" | "float8e4m3fn" => {
            Ok(ImportedKvStorage::Float8E4M3Fn)
        }
        _ => Err(format!(
            "What: {input:?} is not a bare-GGUF graph KV storage dtype. \
             Why: the imported attention cache supports only f32, f16, bf16, or fp8 (float8e4m3fn) storage. \
             How: pass --gguf-kv-storage f32 (default), f16, bf16, or fp8; quantized codecs such as int8 \
             belong to --kv-cache-dtype, which bare GGUF requires to stay f32."
        )),
    }
}

fn parse_gguf_source_config(value: &str) -> Result<(String, std::path::PathBuf), String> {
    let (role, path) = value.split_once('=').ok_or_else(|| {
        "expected ROLE=PATH, e.g. --gguf-source-config processor=processor_config.json".to_string()
    })?;
    if role.is_empty()
        || !role.as_bytes()[0].is_ascii_lowercase()
        || !role
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        || path.trim().is_empty()
    {
        return Err("expected a lowercase role identifier and nonempty path (ROLE=PATH)".into());
    }
    if role == "hf_config" {
        return Err("use --hf-config FILE for the original model configuration".into());
    }
    Ok((role.into(), path.into()))
}

impl EngineArgs {
    /// Fold these flags into an [`EngineConfig`].
    pub fn to_config(&self) -> anyhow::Result<EngineConfig> {
        let mut config = EngineConfig {
            decode_backend: self.backend,
            mmproj: self.mmproj.clone().map(GgufSourceSelection::Discover),
            ..EngineConfig::default()
        };
        config.gguf_import.hf_config = self.hf_config.clone();
        #[cfg(feature = "native-backend")]
        {
            config.gguf_import.windowed_image_max_peak_kv_bytes =
                self.gguf_windowed_image_max_peak_kv_bytes;
        }
        if let Some(storage) = self.gguf_kv_storage {
            config.gguf_import.kv_storage = storage;
        }
        for (role, path) in &self.gguf_source_config {
            anyhow::ensure!(
                config
                    .gguf_import
                    .auxiliary_configs
                    .insert(role.clone(), path.clone())
                    .is_none(),
                "duplicate --gguf-source-config role {role:?}; select exactly one JSON file per role"
            );
        }
        if let Some(limit) = self.vram_limit {
            config.limits.vram_limit = limit;
        }
        if let Some(limit) = self.host_ram_limit {
            config.limits.host_ram_limit = limit;
        }
        if let Some(reserve) = self.os_memory_reserve {
            config.limits.os_memory_reserve = Some(reserve);
        }
        if let Some(limit) = self.disk_spill_limit {
            config.limits.disk_spill_limit = Some(limit);
        }
        self.apply_device(&mut config);
        #[cfg(feature = "native-backend")]
        {
            config.gguf_import.fixed_attention = self.fixed_attention;
        }
        #[cfg(all(
            feature = "native-backend",
            target_os = "macos",
            target_arch = "aarch64"
        ))]
        if let Some(path) = &self.drift_metal {
            anyhow::ensure!(
                self.device.is_none() && self.backend != EngineDecodeBackend::Ort,
                "--drift-metal selects Native execution. Omit --device and --backend ort"
            );
            config.decode_backend = EngineDecodeBackend::Native;
            config.native_device = Some(NativeDecodeDevice::Plugin {
                library: path.clone(),
                registration_name: None,
                session_options: Default::default(),
                provider_name: "ml_drift:metal".into(),
                require_full_graph: true,
                dimension_overrides: Vec::new(),
                plugin_host_resources: Some(nxrt_engine::NativePluginHostResources::MappedWeights),
            });
        }
        #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
        if let Some(phase) = self.ane {
            if self.drift_metal.is_some() {
                if self.ane_cut.is_some() {
                    anyhow::ensure!(
                        matches!(phase, AnePhase::Both) && self.fixed_attention,
                        "layer placement requires --ane both --fixed-attention --drift-metal DYLIB"
                    );
                } else {
                    anyhow::ensure!(
                        matches!(phase, AnePhase::Prefill)
                            && self.fixed_attention
                            && self.drift_projection.is_none()
                            && self.ane_decode_steps.is_none(),
                        "split execution requires --ane prefill --fixed-attention --drift-metal DYLIB. Omit --drift-projection and --ane-decode-steps"
                    );
                }
            } else {
                anyhow::ensure!(
                    config.decode_backend == EngineDecodeBackend::Native
                        && config.native_device == Some(NativeDecodeDevice::Cpu),
                    "--ane requires --device cpu and the native backend or an explicit split prefill configuration"
                );
            }
            let mut policy =
                nxrt_apple_placement::ApplePlacement::new(matches!(phase, AnePhase::Both));
            policy.blockwise = self.ane_blockwise;
            policy.weight_bytes = self.ane_weight_bytes.unwrap_or(policy.weight_bytes);
            policy.prompt_rows = self.ane_prompt_rows.unwrap_or(policy.prompt_rows);
            policy.decode_steps = self.ane_decode_steps.unwrap_or(policy.decode_steps);
            policy.calibrate_projection = self.calibrate_projection;
            policy.drift_projection = self.drift_projection.clone();
            if let Some(cut) = self.ane_cut {
                config.fixed_pipeline = Some(nxrt_engine::engine::FixedPipeline::new(
                    cut,
                    std::sync::Arc::new(policy),
                    self.calibrate_pipeline,
                ));
            } else if self.drift_metal.is_some() {
                policy.decode_steps = 0;
                config.host_prefill = Some(nxrt_engine::native_decode::HostPrefill {
                    placement: std::sync::Arc::new(policy),
                    calibrate: self.calibrate_prefill,
                    warmup_rows: None,
                    min_tokens: self
                        .ane_prefill_min_tokens
                        .unwrap_or(std::num::NonZeroUsize::new(2).unwrap()),
                });
            } else {
                config.host_placement = Some(std::sync::Arc::new(policy));
            }
        }
        // Upstream applies each scalar callback even for a currently unselected
        // strategy. Validate and retain all authored flags; only the selected
        // strategy decides execution. Unselected options never enable drafting.
        let simple = nxrt_engine::NgramSimpleConfig::new(
            self.spec_ngram_simple_size_n.unwrap_or(12),
            self.spec_ngram_simple_size_m.unwrap_or(48),
            self.spec_ngram_simple_min_hits.unwrap_or(1),
        )?;
        let map = |kind, n, m, hits| -> anyhow::Result<_> {
            Ok(nxrt_engine::NgramMapConfig::new(
                kind,
                nxrt_engine::NgramKeyWidth::new(n)?,
                nxrt_engine::NgramDraftWidth::new(m)?,
                nxrt_engine::NgramMapMinHits::new(hits)?,
            ))
        };
        let map_k = map(
            nxrt_engine::NgramMapKind::Key,
            self.spec_ngram_map_k_size_n.unwrap_or(12),
            self.spec_ngram_map_k_size_m.unwrap_or(48),
            self.spec_ngram_map_k_min_hits.unwrap_or(1),
        )?;
        let map_k4v = map(
            nxrt_engine::NgramMapKind::KeyFourValues,
            self.spec_ngram_map_k4v_size_n.unwrap_or(12),
            self.spec_ngram_map_k4v_size_m.unwrap_or(48),
            self.spec_ngram_map_k4v_min_hits.unwrap_or(1),
        )?;
        let modulo = nxrt_engine::NgramModConfig::new(
            nxrt_engine::NgramModMatchWidth::new(self.spec_ngram_mod_n_match.unwrap_or(24))?,
            nxrt_engine::NgramModMinimumDraft::new(self.spec_ngram_mod_n_min.unwrap_or(48))?,
            nxrt_engine::NgramModMaximumDraft::new(self.spec_ngram_mod_n_max.unwrap_or(64))?,
        );
        config.speculative_pool = nxrt_engine::SpeculativePoolConfig {
            mtp_sidecar: self.mtp_model.clone(),
            dflash_sidecar: self.dflash_model.clone(),
            eagle3_sidecar: self.eagle3_model.clone(),
            enable_hot_switch_taps: self.speculative_aliases
                || self.mtp_model.is_some()
                || self.dflash_model.is_some()
                || self.eagle3_model.is_some(),
        };
        config.auto_enable_mtp = !matches!(self.spec_type, Some(SpeculationType::None));
        config.speculative_mode = match self.spec_type {
            None => {
                if self.mtp_model.is_some() {
                    nxrt_engine::SpeculativeMode::GgufMtp {
                        draft_max: usize::from(self.spec_draft_max.unwrap_or(3)),
                    }
                } else if self.dflash_model.is_some() {
                    nxrt_engine::SpeculativeMode::DFlash2 {
                        draft_max: usize::from(self.spec_draft_max.unwrap_or(7)),
                    }
                } else if self.eagle3_model.is_some() {
                    nxrt_engine::SpeculativeMode::GgufEagle3 {
                        draft_max: usize::from(self.spec_draft_max.unwrap_or(4)),
                    }
                } else {
                    nxrt_engine::SpeculativeMode::None
                }
            }
            Some(SpeculationType::None) => nxrt_engine::SpeculativeMode::None,
            Some(SpeculationType::NgramMod) => nxrt_engine::SpeculativeMode::NgramMod(modulo),
            Some(SpeculationType::NgramSimple) => nxrt_engine::SpeculativeMode::NgramSimple(simple),
            Some(SpeculationType::NgramMapK) => nxrt_engine::SpeculativeMode::NgramMap(map_k),
            Some(SpeculationType::NgramMapK4v) => nxrt_engine::SpeculativeMode::NgramMap(map_k4v),
            Some(SpeculationType::Mtp) => nxrt_engine::SpeculativeMode::GgufMtp {
                draft_max: usize::from(self.spec_draft_max.unwrap_or(3)),
            },
            Some(SpeculationType::Dflash2) => nxrt_engine::SpeculativeMode::DFlash2 {
                draft_max: usize::from(self.spec_draft_max.unwrap_or(7)),
            },
            Some(SpeculationType::Dmtp) => nxrt_engine::SpeculativeMode::Dmtp {
                draft_max: usize::from(self.spec_draft_max.unwrap_or(7)),
            },
            Some(SpeculationType::Eagle3) => nxrt_engine::SpeculativeMode::GgufEagle3 {
                draft_max: usize::from(self.spec_draft_max.unwrap_or(4)),
            },
        };
        config.kv_cache_dir = self.kv_cache_dir.clone();
        if let Some(limit) = self.kv_cache_ram_bytes {
            match limit {
                ResourceLimit::Bytes(b) => config.kv_cache_ram_bytes = Some(b),
                _ => {
                    anyhow::bail!("--kv-cache-ram-bytes must be an explicit byte size such as 2GiB")
                }
            }
        }
        if let Some(limit) = self.kv_cache_disk_bytes {
            match limit {
                ResourceLimit::Bytes(b) => config.kv_cache_disk_bytes = Some(b),
                _ => anyhow::bail!(
                    "--kv-cache-disk-bytes must be an explicit byte size such as 16GiB"
                ),
            }
        }
        config.kv_cache_block_tokens = self.kv_cache_block_tokens.map(NonZeroUsize::get);
        Ok(config)
    }

    /// Naming a device implies the native backend.
    ///
    /// `--device cuda:0` is only meaningful to the native decoder, so asking for
    /// one and leaving `--backend` at `auto` used to run on ORT and ignore the
    /// device silently. `serve` already worked this way — naming a device
    /// selected the backend as a side effect — and that behaviour is the one
    /// users expect, so it now applies everywhere.
    pub fn resolved_backend(&self) -> EngineDecodeBackend {
        match (self.backend, self.device) {
            (EngineDecodeBackend::Auto, Some(DeviceChoice::Cpu | DeviceChoice::Cuda(_))) => {
                EngineDecodeBackend::Native
            }
            (backend, _) => backend,
        }
    }

    #[cfg(feature = "native-backend")]
    fn apply_device(&self, config: &mut EngineConfig) {
        config.decode_backend = self.resolved_backend();
        match self.device {
            None | Some(DeviceChoice::Auto) => {}
            Some(DeviceChoice::Cpu) => {
                config.native_device = Some(NativeDecodeDevice::Cpu);
            }
            Some(DeviceChoice::Cuda(index)) => {
                config.native_device = Some(NativeDecodeDevice::Cuda { index });
            }
        }
    }

    #[cfg(not(feature = "native-backend"))]
    fn apply_device(&self, _config: &mut EngineConfig) {}
}

/// CPU resource controls.
#[derive(Debug, Args, Default, Clone)]
pub struct CpuArgs {
    /// Cap native CPU decode to N worker cores. Overrides
    /// ONNX_GENAI_CPU_DECODE_THREADS; when neither is set, automatic sizing is
    /// unchanged. Setting N now also bounds prefill/MLAS: the global Rayon pool
    /// is built with N workers (not all logical CPUs) and, on Linux, the process
    /// is pinned to N CPUs (packed on one NUMA node where possible), so
    /// `--cpu-cores N` alone makes the engine coexist with other programs -- no
    /// external `taskset` needed. An explicit ONNX_GENAI_CPU_DECODE_AFFINITY
    /// still wins over the automatic pinning.
    #[arg(long, value_name = "N", env = "ONNX_GENAI_CPU_CORES")]
    pub cpu_cores: Option<NonZeroUsize>,
}

impl CpuArgs {
    /// Install the requested CPU budget process-wide.
    pub fn apply(&self) -> Result<(), String> {
        #[cfg(feature = "native-backend")]
        {
            nxrt_engine::interop::set_cpu_decode_thread_budget(
                self.cpu_cores.map(NonZeroUsize::get),
            )?;
        }
        #[cfg(not(feature = "native-backend"))]
        {
            let _ = self.cpu_cores;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(
        feature = "native-backend",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    #[test]
    fn drift_metal_selects_a_strict_mapped_decoder() -> anyhow::Result<()> {
        use clap::Parser;
        let config = NgramCli::try_parse_from([
            "test",
            "--drift-metal",
            "plugin.dylib",
            "--fixed-attention",
        ])?
        .engine
        .to_config()?;
        assert!(config.gguf_import.fixed_attention);
        assert_eq!(config.decode_backend, EngineDecodeBackend::Native);
        assert!(matches!(
            config.native_device,
            Some(NativeDecodeDevice::Plugin {
                require_full_graph: true,
                plugin_host_resources: Some(nxrt_engine::NativePluginHostResources::MappedWeights),
                ..
            })
        ));
        assert!(
            NgramCli::try_parse_from(["test", "--drift-metal", "a", "--device", "cpu"]).is_err()
        );
        Ok(())
    }
    #[derive(clap::Parser)]
    struct NgramCli {
        #[command(flatten)]
        engine: EngineArgs,
    }
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn apple_placement_requires_explicit_host_and_nonzero_budget() -> anyhow::Result<()> {
        use clap::Parser;
        let parse = |args: &[&str]| NgramCli::try_parse_from(args);
        assert!(parse(&["test", "--ane-weight-bytes", "123"]).is_err());
        assert!(parse(&["test", "--ane-blockwise"]).is_err());
        let cli = parse(&[
            "test",
            "--device",
            "cpu",
            "--ane",
            "both",
            "--ane-blockwise",
        ])?;
        assert!(cli.engine.ane_blockwise);
        cli.engine.to_config()?;
        assert!(
            parse(&[
                "test",
                "--device",
                "cpu",
                "--ane",
                "both",
                "--ane-weight-bytes",
                "0"
            ])
            .is_err()
        );
        for device in ["cuda:0", "auto"] {
            assert!(
                parse(&["test", "--device", device, "--ane", "both"])?
                    .engine
                    .to_config()
                    .is_err()
            );
        }
        assert!(
            parse(&[
                "test",
                "--device",
                "cpu",
                "--ane",
                "both",
                "--calibrate-projection"
            ])
            .is_err()
        );
        let cpu = parse(&["test", "--device", "cpu"])?.engine.to_config()?;
        assert!(cpu.host_placement.is_none());
        assert!(cpu.host_prefill.is_none());
        assert!(parse(&["test", "--calibrate-prefill"]).is_err());
        let split = [
            "test",
            "--drift-metal",
            "plugin.dylib",
            "--ane",
            "prefill",
            "--fixed-attention",
        ];
        let cfg = parse(&split)?.engine.to_config()?;
        assert!(cfg.host_placement.is_none());
        assert_eq!(cfg.host_prefill.unwrap().min_tokens.get(), 2);
        assert!(parse(&split[..5])?.engine.to_config().is_err());
        let live = parse(&[split.as_slice(), &["--calibrate-prefill"]].concat())?
            .engine
            .to_config()?;
        assert!(live.host_prefill.unwrap().calibrate);
        let mut both = split;
        both[4] = "both";
        assert!(parse(&both)?.engine.to_config().is_err());
        let cut = |args: &[&str]| parse(&[both.as_slice(), args].concat());
        assert!(cut(&["--calibrate-pipeline"]).is_err());
        assert!(cut(&["--ane-cut", "0"]).is_err());
        assert!(cut(&["--ane-cut", "3", "--calibrate-prefill"]).is_err());
        assert!(
            parse(&[split.as_slice(), &["--ane-cut", "3"]].concat())?
                .engine
                .to_config()
                .is_err()
        );
        let cfg = cut(&["--ane-cut", "3", "--calibrate-pipeline"])?
            .engine
            .to_config()?;
        assert!(cfg.host_placement.is_none() && cfg.host_prefill.is_none());
        let pipeline = cfg.fixed_pipeline.unwrap();
        assert!(pipeline.calibrate);
        assert_eq!(pipeline.cut.get(), 3);
        let with = |flag, value| parse(&[split.as_slice(), &[flag, value]].concat());
        assert!(with("--ane-prefill-min-tokens", "0").is_err());
        assert_eq!(
            with("--ane-prefill-min-tokens", "82")?
                .engine
                .to_config()?
                .host_prefill
                .unwrap()
                .min_tokens
                .get(),
            82
        );
        assert!(with("--drift-projection", "a")?.engine.to_config().is_err());
        for (phase, decode) in [("prefill", false), ("both", true)] {
            let cfg = parse(&[
                "test",
                "--device",
                "cpu",
                "--ane",
                phase,
                "--ane-weight-bytes",
                "9000",
                "--ane-prompt-rows",
                "64",
                "--ane-decode-steps",
                "7",
                "--drift-projection",
                "plugin.dylib",
                "--calibrate-projection",
            ])?
            .engine
            .to_config()?;
            let placement = cfg.host_placement.unwrap();
            let placement = (placement.as_ref() as &dyn std::any::Any)
                .downcast_ref::<nxrt_apple_placement::ApplePlacement>()
                .unwrap();
            assert!(placement.calibrate_projection);
            assert_eq!(placement.decode, decode);
            assert_eq!(placement.weight_bytes.get(), 9000);
            assert_eq!(placement.prompt_rows.get(), 64);
            assert_eq!(placement.decode_steps, 7);
            assert_eq!(
                placement.drift_projection.as_deref(),
                Some(std::path::Path::new("plugin.dylib"))
            );
        }
        Ok(())
    }
    #[test]
    fn pinned_modulo_flags_keep_zero_inverted_limits_and_last_scalar() -> anyhow::Result<()> {
        use clap::Parser;
        let default = NgramCli::try_parse_from(["test", "--spec-type", "ngram-mod"])?;
        let nxrt_engine::SpeculativeMode::NgramMod(config) =
            default.engine.to_config()?.speculative_mode
        else {
            panic!("actual modulo flag must select its execution configuration");
        };
        assert_eq!(config, nxrt_engine::NgramModConfig::default());
        let parsed = NgramCli::try_parse_from([
            "test",
            "--spec-type",
            "ngram-mod",
            "--spec-ngram-mod-n-match",
            "1",
            "--spec-ngram-mod-n-match",
            "1024",
            "--spec-ngram-mod-n-min",
            "1024",
            "--spec-ngram-mod-n-max",
            "0",
        ])?;
        let nxrt_engine::SpeculativeMode::NgramMod(config) =
            parsed.engine.to_config()?.speculative_mode
        else {
            panic!("actual modulo flags must retain their typed configuration");
        };
        assert_eq!(config.key_width().get(), 1024);
        assert_eq!(config.minimum_draft().get(), 1024);
        assert_eq!(config.maximum_draft().get(), 0);
        let inactive = NgramCli::try_parse_from(["test", "--spec-ngram-mod-n-min", "0"])?;
        assert_eq!(
            inactive.engine.to_config()?.speculative_mode,
            nxrt_engine::SpeculativeMode::None
        );
        for (flag, value) in [
            ("--spec-ngram-mod-n-match", "0"),
            ("--spec-ngram-mod-n-match", "1025"),
            ("--spec-ngram-mod-n-min", "1025"),
            ("--spec-ngram-mod-n-max", "1025"),
            ("--spec-ngram-mod-n-max", "-1"),
        ] {
            assert!(
                NgramCli::try_parse_from(["test", flag, value]).is_err(),
                "{flag}={value}"
            );
        }
        let bypassed = EngineArgs {
            spec_ngram_mod_n_match: Some(0),
            ..Default::default()
        };
        assert!(
            bypassed.to_config().is_err(),
            "programmatic inactive fields remain validated"
        );
        Ok(())
    }
    #[test]
    fn pinned_ngram_map_flags_keep_typed_domains_defaults_wrap_and_inactive_parameters()
    -> anyhow::Result<()> {
        use clap::Parser;
        for (strategy, kind, prefix) in [
            (
                "ngram-map-k",
                nxrt_engine::NgramMapKind::Key,
                "--spec-ngram-map-k",
            ),
            (
                "ngram-map-k4v",
                nxrt_engine::NgramMapKind::KeyFourValues,
                "--spec-ngram-map-k4v",
            ),
        ] {
            let defaults = NgramCli::try_parse_from(["test", "--spec-type", strategy])?;
            let nxrt_engine::SpeculativeMode::NgramMap(config) =
                defaults.engine.to_config()?.speculative_mode
            else {
                anyhow::bail!("CLI did not select map")
            };
            assert_eq!(config, nxrt_engine::NgramMapConfig::default_for(kind));
            let n = format!("{prefix}-size-n");
            let m = format!("{prefix}-size-m");
            let hits = format!("{prefix}-min-hits");
            let args = [
                "test",
                "--spec-type",
                strategy,
                &n,
                "1",
                &m,
                "3",
                &hits,
                "65536",
                &n,
                "2",
                "--spec-ngram-simple-size-m",
                "7",
            ];
            let parsed = NgramCli::try_parse_from(args)?;
            let nxrt_engine::SpeculativeMode::NgramMap(config) =
                parsed.engine.to_config()?.speculative_mode
            else {
                anyhow::bail!("CLI did not select requested map")
            };
            assert_eq!(config.kind(), kind);
            assert_eq!(
                (config.key_width().get(), config.draft_width().get()),
                (2, 3)
            );
            assert_eq!(
                (config.min_hits().authored(), config.min_hits().effective()),
                (65536, 0)
            );
            assert!(
                config
                    .compatibility_diagnostic()
                    .contains("effective-u16-min-hits=0")
            );
            for (flag, value) in [
                (&n, "0"),
                (&n, "1025"),
                (&m, "0"),
                (&m, "1025"),
                (&hits, "0"),
                (&hits, "2147483648"),
            ] {
                assert!(
                    NgramCli::try_parse_from(["test", "--spec-type", strategy, flag, value])
                        .is_err(),
                    "{flag}={value}"
                );
            }
            // Every authored callback validates, including a bad earlier value
            // and a parameter belonging to an inactive strategy.
            assert!(NgramCli::try_parse_from(["test", &n, "0", &n, "1"]).is_err());
            assert!(NgramCli::try_parse_from(["test", "--spec-type", "none", &m, "0"]).is_err());
            let unused = NgramCli::try_parse_from(["test", "--spec-type", "none", &m, "2"])?;
            assert_eq!(
                unused.engine.to_config()?.speculative_mode,
                nxrt_engine::SpeculativeMode::None
            );
            assert!(!unused.engine.to_config()?.auto_enable_mtp);
            let inactive = NgramCli::try_parse_from(["test", &m, "2"])?;
            assert_eq!(
                inactive.engine.to_config()?.speculative_mode,
                nxrt_engine::SpeculativeMode::None
            );
        }
        Ok(())
    }

    #[test]
    fn pinned_ngram_simple_flags_resolve_all_parameters_and_refuse_unknown_strategies()
    -> anyhow::Result<()> {
        use clap::Parser;
        let parsed = NgramCli::try_parse_from([
            "test",
            "--spec-type",
            "ngram-simple",
            "--spec-ngram-simple-size-n",
            "1",
            "--spec-ngram-simple-size-m",
            "3",
            "--spec-ngram-simple-min-hits",
            "7",
        ])?;
        let mode = parsed.engine.to_config()?.speculative_mode;
        let nxrt_engine::SpeculativeMode::NgramSimple(config) = mode else {
            anyhow::bail!("real CLI flags did not resolve the requested strategy")
        };
        assert_eq!(
            (config.size_n(), config.size_m(), config.min_hits()),
            (1, 3, 7)
        );
        let diagnostic = config.compatibility_diagnostic();
        assert!(
            diagnostic.contains("min-hits=7")
                && diagnostic.contains("uses only n/m")
                && diagnostic.contains("does not change proposals"),
            "{diagnostic}"
        );
        for kind in ["draft", "ngram-cache", "ngram-simple,ngram-map-k", "typo"] {
            let error = NgramCli::try_parse_from(["test", "--spec-type", kind])
                .err()
                .expect("unknown/unsupported upstream strategy must not be accepted then ignored");
            assert!(error.to_string().contains("--spec-type"));
        }
        for (flag, value) in [
            ("--spec-ngram-simple-size-n", "0"),
            ("--spec-ngram-simple-size-m", "1025"),
            ("--spec-ngram-simple-min-hits", "0"),
            ("--spec-ngram-simple-min-hits", "2147483648"),
        ] {
            assert!(
                NgramCli::try_parse_from(["test", "--spec-type", "ngram-simple", flag, value])
                    .is_err(),
                "{flag}={value}"
            );
        }
        let inactive = NgramCli::try_parse_from(["test", "--spec-ngram-simple-size-n", "1"])?;
        assert_eq!(
            inactive.engine.to_config()?.speculative_mode,
            nxrt_engine::SpeculativeMode::None
        );
        let unused = NgramCli::try_parse_from([
            "test",
            "--spec-type",
            "none",
            "--spec-ngram-simple-size-m",
            "2",
        ])?;
        assert_eq!(unused.engine.spec_ngram_simple_size_m, Some(2));
        assert_eq!(
            unused.engine.to_config()?.speculative_mode,
            nxrt_engine::SpeculativeMode::None
        );
        assert!(!unused.engine.to_config()?.auto_enable_mtp);
        let default = NgramCli::try_parse_from(["test"])?;
        assert_eq!(
            default.engine.to_config()?.speculative_mode,
            nxrt_engine::SpeculativeMode::None
        );
        assert!(
            default.engine.to_config()?.auto_enable_mtp,
            "an omitted flag preserves the metadata default"
        );
        let none = NgramCli::try_parse_from(["test", "--spec-type", "none"])?;
        assert!(
            !none.engine.to_config()?.auto_enable_mtp,
            "explicit none must disable the canonical automatic proposer"
        );
        Ok(())
    }

    /// `--device` exists because `--backend native` alone silently ran on the CPU
    /// on a GPU machine: device selection came only from the model's declared
    /// execution providers, and typical exports declare none (#1064). Measured
    /// 0 MiB of GPU memory across a whole native run before this flag existed.
    #[test]
    fn a_device_can_be_asked_for_explicitly_and_nonsense_is_refused() {
        assert_eq!(parse_device("auto"), Ok(DeviceChoice::Auto));
        assert_eq!(parse_device("cpu"), Ok(DeviceChoice::Cpu));
        assert_eq!(parse_device("cuda"), Ok(DeviceChoice::Cuda(None)));
        assert_eq!(parse_device("gpu"), Ok(DeviceChoice::Cuda(None)));
        assert_eq!(
            parse_device("CUDA:1"),
            Ok(DeviceChoice::Cuda(Some(1))),
            "device names are case-insensitive"
        );

        // Refused rather than quietly resolved to the CPU: a silent fallback is
        // the behaviour this flag exists to end.
        let error = parse_device("cuda:x").expect_err("not a device index");
        assert!(error.contains("cuda:0"), "{error}");
        let error = parse_device("tpu").expect_err("not a device");
        assert!(
            error.contains("'auto', 'cpu', 'cuda', or 'cuda:N'"),
            "{error}"
        );
    }

    #[test]
    fn decode_backends_are_named_by_the_engine_not_guessed() {
        assert_eq!(parse_decode_backend("auto"), Ok(EngineDecodeBackend::Auto));
        assert_eq!(parse_decode_backend("ort"), Ok(EngineDecodeBackend::Ort));
        assert_eq!(
            parse_decode_backend("native"),
            Ok(EngineDecodeBackend::Native)
        );
        let error = parse_decode_backend("cuda").expect_err("not a backend");
        assert!(error.contains("auto, ort, or native"), "{error}");
        assert_eq!(decode_backend_name(EngineDecodeBackend::Native), "native");
    }

    /// The flag has to reach `EngineConfig`, not merely parse. Absent and `auto`
    /// both leave the engine's own resolution untouched.
    #[cfg(feature = "native-backend")]
    #[test]
    fn the_device_flag_reaches_the_engine_config() {
        assert!(
            EngineArgs::default()
                .to_config()
                .unwrap()
                .native_device
                .is_none(),
            "an absent --device must not override the model's declared providers"
        );

        let auto = EngineArgs {
            device: Some(DeviceChoice::Auto),
            ..EngineArgs::default()
        };
        assert!(auto.to_config().unwrap().native_device.is_none());

        let cuda = EngineArgs {
            device: Some(DeviceChoice::Cuda(Some(1))),
            ..EngineArgs::default()
        };
        assert_eq!(
            cuda.to_config().unwrap().native_device,
            Some(NativeDecodeDevice::Cuda { index: Some(1) })
        );

        let cpu = EngineArgs {
            device: Some(DeviceChoice::Cpu),
            ..EngineArgs::default()
        };
        assert_eq!(
            cpu.to_config().unwrap().native_device,
            Some(NativeDecodeDevice::Cpu)
        );
    }

    #[test]
    fn naming_a_device_selects_the_native_backend() {
        let args = EngineArgs {
            device: Some(DeviceChoice::Cuda(Some(6))),
            ..EngineArgs::default()
        };
        assert_eq!(args.resolved_backend(), EngineDecodeBackend::Native);
    }

    #[test]
    fn an_explicit_backend_is_not_overridden_by_a_device() {
        let args = EngineArgs {
            backend: EngineDecodeBackend::Ort,
            device: Some(DeviceChoice::Cuda(None)),
            ..EngineArgs::default()
        };
        assert_eq!(args.resolved_backend(), EngineDecodeBackend::Ort);
    }

    #[test]
    fn no_device_leaves_the_backend_alone() {
        assert_eq!(
            EngineArgs::default().resolved_backend(),
            EngineDecodeBackend::Native
        );
    }
}

#[cfg(test)]
mod mmproj_cli_tests {
    use super::*;
    #[test]
    fn explicit_mmproj_path_reaches_engine_without_path_rewriting() {
        let command = EngineArgs::augment_args(clap::Command::new("nxrt"));
        let matches = command
            .try_get_matches_from(["nxrt", "--mmproj", "weights folder/mmproj-F16.gguf"])
            .unwrap();
        let args = <EngineArgs as clap::FromArgMatches>::from_arg_matches(&matches).unwrap();
        assert_eq!(
            args.to_config()
                .unwrap()
                .mmproj
                .as_ref()
                .map(GgufSourceSelection::anchor),
            Some(std::path::Path::new("weights folder/mmproj-F16.gguf"))
        );
        assert!(EngineArgs::default().to_config().unwrap().mmproj.is_none());
    }
}

#[cfg(test)]
mod model_config_cli_tests {
    use super::*;
    #[test]
    fn explicit_hf_config_selection_reaches_engine_without_automatic_discovery() {
        let command = EngineArgs::augment_args(clap::Command::new("nxrt"));
        let matches = command
            .try_get_matches_from(["nxrt", "--hf-config", "original model/config.json"])
            .unwrap();
        let args = <EngineArgs as clap::FromArgMatches>::from_arg_matches(&matches).unwrap();
        assert_eq!(
            args.to_config().unwrap().gguf_import.hf_config.as_deref(),
            Some(std::path::Path::new("original model/config.json"))
        );
        assert!(
            EngineArgs::default()
                .to_config()
                .unwrap()
                .gguf_import
                .hf_config
                .is_none()
        );
    }

    #[test]
    fn gguf_source_config_is_repeatable_and_refuses_duplicate_roles() {
        let parse = |arguments: &[&str]| {
            let matches = EngineArgs::augment_args(clap::Command::new("nxrt"))
                .try_get_matches_from(arguments)?;
            <EngineArgs as clap::FromArgMatches>::from_arg_matches(&matches)
        };
        let args = parse(&[
            "nxrt",
            "--gguf-source-config",
            "processor=folder with spaces/processor.json",
            "--gguf-source-config",
            "audio_codec=second=path.json",
        ])
        .unwrap();
        let roles = args.to_config().unwrap().gguf_import.auxiliary_configs;
        assert_eq!(
            roles["processor"],
            std::path::Path::new("folder with spaces/processor.json")
        );
        assert_eq!(
            roles["audio_codec"],
            std::path::Path::new("second=path.json")
        );
        let args = parse(&[
            "nxrt",
            "--gguf-source-config",
            "processor=a",
            "--gguf-source-config",
            "processor=b",
        ])
        .unwrap();
        assert!(
            args.to_config()
                .err()
                .unwrap()
                .to_string()
                .contains("duplicate --gguf-source-config role \"processor\"")
        );
        for malformed in ["=a", "processor=", "processor", "hf_config=a"] {
            assert!(parse(&["nxrt", "--gguf-source-config", malformed]).is_err());
        }
    }

    #[test]
    fn gguf_kv_storage_selects_graph_storage_and_defaults_to_f32() {
        let parse = |arguments: &[&str]| {
            let matches = EngineArgs::augment_args(clap::Command::new("nxrt"))
                .try_get_matches_from(arguments)?;
            <EngineArgs as clap::FromArgMatches>::from_arg_matches(&matches)
        };
        let default = EngineArgs::default().to_config().unwrap();
        assert_eq!(default.gguf_import.kv_storage, ImportedKvStorage::Float32);
        assert_eq!(
            default.kv_cache_dtype,
            nxrt_engine::KvDType::F32,
            "the paged mirror codec is a separate setting"
        );
        for (value, expected) in [
            ("f32", ImportedKvStorage::Float32),
            ("f16", ImportedKvStorage::Float16),
            ("BF16", ImportedKvStorage::Bfloat16),
            ("fp8", ImportedKvStorage::Float8E4M3Fn),
            ("f8", ImportedKvStorage::Float8E4M3Fn),
        ] {
            let config = parse(&["nxrt", "--gguf-kv-storage", value])
                .unwrap()
                .to_config()
                .unwrap();
            assert_eq!(config.gguf_import.kv_storage, expected, "{value}");
            assert_eq!(config.kv_cache_dtype, nxrt_engine::KvDType::F32);
        }
        for bad in ["int8", "float16", "q8_0"] {
            let error = parse(&["nxrt", "--gguf-kv-storage", bad])
                .err()
                .unwrap_or_else(|| panic!("{bad:?} must be rejected"))
                .to_string();
            assert!(error.contains("--kv-cache-dtype"), "{error}");
        }
    }
}
