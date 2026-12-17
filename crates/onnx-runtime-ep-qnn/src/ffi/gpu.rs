//! Exact `#[repr(C)]` translations of Qualcomm Adreno GPU backend headers:
//! `GPU/QnnGpuBackend.h`, `GPU/QnnGpuContext.h`, and `GPU/QnnGpuGraph.h`.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::c_char;

// ── GPU/QnnGpuBackend.h ───────────────────────────────────────────────────────

pub type QnnGpuBackend_ConfigOption_t = u32;
pub const QNN_GPU_BACKEND_CONFIG_OPTION_ENABLE_TUNING_MODE: QnnGpuBackend_ConfigOption_t = 0;
pub const QNN_GPU_BACKEND_CONFIG_OPTION_PERFORMANCE_CACHE_DIR: QnnGpuBackend_ConfigOption_t = 1;
pub const QNN_GPU_BACKEND_CONFIG_OPTION_INVALIDATE_PERFORMANCE_CACHE: QnnGpuBackend_ConfigOption_t =
    2;
/// Note: per `QnnGpuBackend.h`, if non-zero, weight sharing is disabled (default 0 = enabled).
pub const QNN_GPU_BACKEND_CONFIG_OPTION_WEIGHT_SHARING_ENABLED: QnnGpuBackend_ConfigOption_t = 3;
pub const QNN_GPU_BACKEND_CONFIG_OPTION_DISABLE_KERNEL_PROFILING: QnnGpuBackend_ConfigOption_t = 4;
pub const QNN_GPU_BACKEND_CONFIG_OPTION_UNDEFINED: QnnGpuBackend_ConfigOption_t = 0x7FFF_FFFF;

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnGpuBackend_CustomConfigUnion_t {
    pub enableTuningMode: u8,
    pub performanceCacheDir: *const c_char,
    pub invalidatePerformanceCache: u8,
    pub weightSharingEnabled: u8,
    pub disableKernelProfiling: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnGpuBackend_CustomConfig_t {
    pub option: QnnGpuBackend_ConfigOption_t,
    pub value: QnnGpuBackend_CustomConfigUnion_t,
}

// ── GPU/QnnGpuContext.h ───────────────────────────────────────────────────────

pub type QnnGpuContext_ConfigOption_t = u32;
pub const QNN_GPU_CONTEXT_CONFIG_OPTION_PERF_HINT: QnnGpuContext_ConfigOption_t = 0;
pub const QNN_GPU_CONTEXT_CONFIG_OPTION_USE_GL_BUFFERS: QnnGpuContext_ConfigOption_t = 1;
pub const QNN_GPU_CONTEXT_CONFIG_OPTION_KERNEL_REPO_DIR: QnnGpuContext_ConfigOption_t = 2;
pub const QNN_GPU_CONTEXT_CONFIG_OPTION_INVALIDATE_KERNEL_REPO: QnnGpuContext_ConfigOption_t = 3;
pub const QNN_GPU_CONTEXT_CONFIG_OPTION_UNDEFINED: QnnGpuContext_ConfigOption_t = 0x7FFF_FFFF;

pub type QnnGpuContext_PerfHint_t = u32;
pub const QNN_GPU_CONTEXT_PERF_HINT_HIGH: QnnGpuContext_PerfHint_t = 0;
pub const QNN_GPU_CONTEXT_PERF_HINT_NORMAL: QnnGpuContext_PerfHint_t = 1;
pub const QNN_GPU_CONTEXT_PERF_HINT_LOW: QnnGpuContext_PerfHint_t = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnGpuContext_CustomConfigUnion_t {
    pub perfHint: QnnGpuContext_PerfHint_t,
    pub useGLBuffers: u8,
    pub kernelRepoDir: *const c_char,
    pub invalidateKernelRepo: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnGpuContext_CustomConfig_t {
    pub option: QnnGpuContext_ConfigOption_t,
    pub value: QnnGpuContext_CustomConfigUnion_t,
}

// ── GPU/QnnGpuGraph.h ─────────────────────────────────────────────────────────

pub type QnnGpu_Precision_t = u32;
pub const QNN_GPU_PRECISION_FP32: QnnGpu_Precision_t = 0;
pub const QNN_GPU_PRECISION_FP16: QnnGpu_Precision_t = 1;
pub const QNN_GPU_PRECISION_HYBRID: QnnGpu_Precision_t = 2;
pub const QNN_GPU_PRECISION_USER_PROVIDED: QnnGpu_Precision_t = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QnnGpuGraph_CustomConfig_t {
    pub precision: QnnGpu_Precision_t,
    pub disableMemoryOptimizations: u8,
    pub disableNodeOptimizations: u8,
    pub disableQueueRecording: u8,
}
