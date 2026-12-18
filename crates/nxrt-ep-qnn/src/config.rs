//! Configuration for the native QAIRT/QNN execution provider (`QnnHtp` and `QnnGpu`).

use std::fmt;
use std::path::PathBuf;

/// Target Qualcomm QNN accelerator backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QnnBackendKind {
    /// Hexagon Tensor Processor (NPU) via `QnnHtp.dll` / `libQnnHtp.so`.
    Htp,
    /// Adreno GPU (OpenCL) via `QnnGpu.dll` / `libQnnGpu.so`.
    Gpu,
}

impl QnnBackendKind {
    /// Canonical EP provider name registered with `ExecutionProvider::name`.
    pub const fn provider_name(self) -> &'static str {
        match self {
            Self::Htp => "qnn_htp_ep",
            Self::Gpu => "qnn_gpu_ep",
        }
    }

    /// Canonical `EPContext` source key advertised via `context_source_keys`.
    pub const fn context_source_key(self) -> &'static str {
        match self {
            Self::Htp => "QnnHtp",
            Self::Gpu => "QnnGpu",
        }
    }

    /// Expected `QnnInterface_t::backendId` from `QnnCommon.h`.
    pub const fn expected_backend_id(self) -> u32 {
        match self {
            Self::Htp => crate::ffi::QNN_BACKEND_ID_HTP,
            Self::Gpu => crate::ffi::QNN_BACKEND_ID_GPU,
        }
    }

    /// Platform default dynamic library file name for this backend.
    pub const fn default_library_name(self) -> &'static str {
        #[cfg(target_os = "windows")]
        {
            match self {
                Self::Htp => "QnnHtp.dll",
                Self::Gpu => "QnnGpu.dll",
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            match self {
                Self::Htp => "libQnnHtp.so",
                Self::Gpu => "libQnnGpu.so",
            }
        }
    }
}

impl fmt::Display for QnnBackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Htp => f.write_str("QnnHtp"),
            Self::Gpu => f.write_str("QnnGpu"),
        }
    }
}

/// Platform default dynamic library file name for `QnnSystem`.
pub const fn default_system_library_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "QnnSystem.dll"
    }
    #[cfg(not(target_os = "windows"))]
    {
        "libQnnSystem.so"
    }
}

/// HTP (Hexagon NPU) performance/power profile applied through
/// `QnnHtpDevice_PerfInfrastructure_t` DCVS v3.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HtpPerformanceMode {
    /// Maximum NPU clocks, turbo bus/core corners, sleep disabled, aggressive RPC polling.
    #[default]
    Burst,
    /// Sustained high performance with moderate thermal headroom.
    SustainedHighPerformance,
    /// Balanced DCVS scaling.
    Balanced,
    /// Power-saving DCVS profile.
    PowerSaver,
    /// Skip calling `QnnDevice_getInfrastructure` / power voting (e.g., offline prepare).
    Disabled,
}

/// HTP graph precision mode (`QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HtpPrecision {
    /// Leave precision selection to QAIRT. Some HTP releases compute with
    /// float16 arithmetic even when graph inputs and outputs are float32.
    #[default]
    Default,
    /// Relax float32 compute/tensors to float16 on HTP (`QNN_PRECISION_FLOAT16`).
    Float16,
    /// Keep float32 tensor operands off HTP, even if the driver accepts them.
    /// Use CPU fallback for these regions; this is a placement policy, not a
    /// request for the driver to execute float32 arithmetic.
    PreserveFloat32,
}

/// Hexagon NPU (`QnnHtp`) specific tuning options.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HtpConfig {
    /// Performance/DCVS voting profile (defaults to `Burst`).
    pub performance_mode: HtpPerformanceMode,
    /// HTP graph finalization optimization level (`1.0`..=`3.0`, defaults to `3` = `opt_mode=3`).
    pub optimization_level: u8,
    /// Graph precision hint or float32 placement policy.
    pub precision: HtpPrecision,
    /// Optional VTCM budget in MiB (`None` uses device default; `Some(0)` requests max available).
    pub vtcm_size_mb: Option<u32>,
    /// Optional HVX thread count override.
    pub num_hvx_threads: Option<u32>,
    /// Enable HTP context weight sharing (`QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED`).
    pub weight_sharing_enabled: bool,
    /// Enable sharing scratch/VTCM resources across graphs inside the same HTP context
    /// (`QNN_HTP_CONTEXT_CONFIG_OPTION_SHARE_RESOURCES`).
    pub share_resources: bool,
    /// Enable I/O memory estimation in the HTP context
    /// (`QNN_HTP_CONTEXT_CONFIG_OPTION_IO_MEM_ESTIMATION`).
    pub io_mem_estimation: bool,
    /// Enable Deep Learning Bandwidth Compression (DLBC) on HTP graphs to reduce DDR traffic.
    pub enable_dlbc: bool,
    /// Enable DLBC weight compression on HTP graphs.
    pub enable_dlbc_weights: bool,
    /// Enable HTP graph weights packing (`QNN_HTP_GRAPH_CONFIG_OPTION_WEIGHTS_PACKING`).
    pub weights_packing: bool,
    /// Enable HTP advanced activation fusion (`QNN_HTP_GRAPH_CONFIG_OPTION_ADVANCED_ACTIVATION_FUSION`).
    pub advanced_activation_fusion: bool,
    /// Request the more accurate HTP sigmoid implementation, including in
    /// decomposed Swish and other sigmoid-based gates. Off by default.
    pub enable_high_precision_sigmoid: bool,
    /// Enable HTP System-Level Cache (SLC) allocator (`QNN_HTP_GRAPH_OPTIMIZATION_TYPE_ENABLE_SLC_ALLOCATOR`).
    pub enable_slc_allocator: bool,
    /// Retain VTCM allocations across graph executions (`QNN_HTP_GRAPH_OPTIMIZATION_TYPE_ENABLE_VTCM_RETENTION`).
    pub enable_vtcm_retention: bool,
    /// Keep weights cached across graph executions (`QNN_HTP_GRAPH_OPTIMIZATION_TYPE_ENABLE_CACHED_WEIGHTS`).
    pub enable_cached_weights: bool,
    /// Optional HMX idle power-gating timeout in microseconds (e.g., `100_000` keeps HMX warm
    /// across consecutive decode steps).
    pub hmx_timeout_interval_us: Option<u32>,
    /// Optional DDR performance mode (`QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DDR_PERF_MODE`).
    pub ddr_perf_mode: Option<u32>,
    /// Attempt `rpcmem` zero-copy shared memory registration (`QnnMem_register`) for graph I/O.
    /// Gracefully falls back to `QNN_TENSORMEMTYPE_RAW` when `rpcmem` is absent.
    pub enable_rpcmem_zero_copy: bool,
    /// RPC control latency in microseconds for Burst mode (default 100 us).
    pub rpc_control_latency_us: u32,
    /// RPC polling time in microseconds for Burst mode (default 9999 us, QAIRT max).
    pub rpc_polling_time_us: u32,
}

impl Default for HtpConfig {
    fn default() -> Self {
        Self {
            performance_mode: HtpPerformanceMode::Burst,
            optimization_level: 3,
            precision: HtpPrecision::Default,
            vtcm_size_mb: None,
            num_hvx_threads: None,
            weight_sharing_enabled: true,
            share_resources: false,
            io_mem_estimation: false,
            enable_dlbc: false,
            enable_dlbc_weights: false,
            weights_packing: false,
            advanced_activation_fusion: false,
            enable_high_precision_sigmoid: false,
            enable_slc_allocator: false,
            enable_vtcm_retention: false,
            enable_cached_weights: false,
            hmx_timeout_interval_us: None,
            ddr_perf_mode: None,
            enable_rpcmem_zero_copy: true,
            rpc_control_latency_us: 100,
            rpc_polling_time_us:
                crate::ffi::QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_MAX_RPC_POLLING_TIME,
        }
    }
}

/// Adreno GPU (`QnnGpu`) precision mode (`QnnGpu_Precision_t`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuPrecision {
    /// Keep exact user-provided tensor dtypes (`QNN_GPU_PRECISION_USER_PROVIDED`).
    #[default]
    UserProvided,
    /// Optimize intermediate graph tensors to FP16 (`QNN_GPU_PRECISION_FP16`).
    Float16,
    /// Force FP32 precision (`QNN_GPU_PRECISION_FP32`).
    Float32,
    /// FP16 storage with FP32 accumulation (`QNN_GPU_PRECISION_HYBRID`).
    Hybrid,
}

/// Adreno GPU (`QnnGpu`) performance hint (`QnnGpuContext_PerfHint_t`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuPerformanceHint {
    #[default]
    High,
    Normal,
    Low,
}

/// Adreno GPU (`QnnGpu`) specific tuning options.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuConfig {
    /// Graph precision mode (defaults to `Float16` or `UserProvided`).
    pub precision: GpuPrecision,
    /// GPU context performance hint (defaults to `High`).
    pub performance_hint: GpuPerformanceHint,
    /// Optional OpenCL kernel disk cache directory (`QNN_GPU_CONTEXT_CONFIG_OPTION_KERNEL_REPO_DIR`).
    pub kernel_repo_dir: Option<PathBuf>,
    /// Optional GPU tuning performance cache directory (`QNN_GPU_BACKEND_CONFIG_OPTION_PERFORMANCE_CACHE_DIR`).
    pub performance_cache_dir: Option<PathBuf>,
    /// Enable GPU tuning mode (`QNN_GPU_BACKEND_CONFIG_OPTION_ENABLE_TUNING_MODE`).
    pub enable_tuning_mode: bool,
    /// Disable GPU memory optimizations (default `false`).
    pub disable_memory_optimizations: bool,
    /// Disable GPU node optimizations (default `false`).
    pub disable_node_optimizations: bool,
    /// Disable OpenCL recordable command queues (default `false`).
    pub disable_queue_recording: bool,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            precision: GpuPrecision::UserProvided,
            performance_hint: GpuPerformanceHint::High,
            kernel_repo_dir: None,
            performance_cache_dir: None,
            enable_tuning_mode: false,
            disable_memory_optimizations: false,
            disable_node_optimizations: false,
            disable_queue_recording: false,
        }
    }
}

/// QNN log verbosity level (`QnnLog_Level_t`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QnnLogLevel {
    #[default]
    Off,
    Error,
    Warn,
    Info,
    Verbose,
    Debug,
}

/// Complete configuration for a [`crate::QnnExecutionProvider`] or [`crate::QnnSharedContext`].
#[derive(Clone, Debug)]
pub struct QnnConfig {
    /// Accelerator backend (`Htp` or `Gpu`).
    pub backend: QnnBackendKind,
    /// Explicit path to `QnnHtp.dll`/`libQnnHtp.so` or `QnnGpu.dll`/`libQnnGpu.so`.
    pub backend_library_path: Option<PathBuf>,
    /// Explicit path to `QnnSystem.dll`/`libQnnSystem.so` (optional; searched alongside backend).
    pub system_library_path: Option<PathBuf>,
    /// Directory containing QAIRT runtime libraries (DLLs/SOs + HTP skel/stub files).
    pub library_dir: Option<PathBuf>,
    /// Device ordinal reported in IR/traces (default `0`).
    pub device_ordinal: u32,
    /// Optional explicit QNN graph name prefix for compiled partitions.
    pub graph_name_prefix: Option<String>,
    /// QNN backend logging level (default `Off`).
    pub log_level: QnnLogLevel,
    /// HTP-specific options (used when `backend == QnnBackendKind::Htp`).
    pub htp: HtpConfig,
    /// GPU-specific options (used when `backend == QnnBackendKind::Gpu`).
    pub gpu: GpuConfig,
}

impl QnnConfig {
    /// Create a default configuration for the Hexagon NPU (`QnnHtp`) backend.
    pub fn htp() -> Self {
        Self {
            backend: QnnBackendKind::Htp,
            backend_library_path: None,
            system_library_path: None,
            library_dir: None,
            device_ordinal: 0,
            graph_name_prefix: None,
            log_level: QnnLogLevel::Off,
            htp: HtpConfig::default(),
            gpu: GpuConfig::default(),
        }
    }

    /// Create a default configuration for the Adreno GPU (`QnnGpu`) backend.
    pub fn gpu() -> Self {
        Self {
            backend: QnnBackendKind::Gpu,
            backend_library_path: None,
            system_library_path: None,
            library_dir: None,
            device_ordinal: 0,
            graph_name_prefix: None,
            log_level: QnnLogLevel::Off,
            htp: HtpConfig::default(),
            gpu: GpuConfig::default(),
        }
    }

    /// Set the directory containing QAIRT DLLs/SOs (`QnnHtp`, `QnnGpu`, `QnnSystem`, stubs).
    #[must_use]
    pub fn with_library_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.library_dir = Some(dir.into());
        self
    }

    /// Set an explicit path to the backend library (`QnnHtp.dll` / `QnnGpu.dll` / `.so`).
    #[must_use]
    pub fn with_backend_library(mut self, path: impl Into<PathBuf>) -> Self {
        self.backend_library_path = Some(path.into());
        self
    }

    /// Set an explicit path to `QnnSystem.dll` / `libQnnSystem.so`.
    #[must_use]
    pub fn with_system_library(mut self, path: impl Into<PathBuf>) -> Self {
        self.system_library_path = Some(path.into());
        self
    }

    /// Set the logical QNN graph name prefix (useful when sharing a [`crate::QnnSharedContext`]
    /// across sessions such as `"ar64_prefill"` and `"ar1_decode"`).
    #[must_use]
    pub fn with_graph_name_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.graph_name_prefix = Some(prefix.into());
        self
    }

    /// Configure HTP options with a builder closure.
    #[must_use]
    pub fn with_htp(mut self, f: impl FnOnce(&mut HtpConfig)) -> Self {
        f(&mut self.htp);
        self
    }

    /// Configure GPU options with a builder closure.
    #[must_use]
    pub fn with_gpu(mut self, f: impl FnOnce(&mut GpuConfig)) -> Self {
        f(&mut self.gpu);
        self
    }

    /// Set QNN backend log verbosity.
    #[must_use]
    pub fn with_log_level(mut self, level: QnnLogLevel) -> Self {
        self.log_level = level;
        self
    }
}
