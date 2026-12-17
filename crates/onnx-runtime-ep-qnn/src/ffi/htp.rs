//! Exact `#[repr(C)]` translations of Qualcomm HTP backend headers:
//! `HTP/QnnHtpContext.h`, `HTP/QnnHtpGraph.h`, `HTP/QnnHtpDevice.h`,
//! `HTP/QnnHtpPerfInfrastructure.h`, and `HTP/QnnHtpMem.h`.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_void};

use super::types::*;

// ── HTP/QnnHtpContext.h ───────────────────────────────────────────────────────

pub type QnnHtpContext_ConfigOption_t = u32;
pub const QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED: QnnHtpContext_ConfigOption_t = 1;
pub const QNN_HTP_CONTEXT_CONFIG_OPTION_REGISTER_MULTI_CONTEXTS: QnnHtpContext_ConfigOption_t = 2;
pub const QNN_HTP_CONTEXT_CONFIG_OPTION_FILE_READ_MEMORY_BUDGET: QnnHtpContext_ConfigOption_t = 3;
pub const QNN_HTP_CONTEXT_CONFIG_OPTION_DSP_MEMORY_PROFILING_ENABLED: QnnHtpContext_ConfigOption_t =
    4;
pub const QNN_HTP_CONTEXT_CONFIG_OPTION_SHARE_RESOURCES: QnnHtpContext_ConfigOption_t = 5;
pub const QNN_HTP_CONTEXT_CONFIG_OPTION_IO_MEM_ESTIMATION: QnnHtpContext_ConfigOption_t = 6;
pub const QNN_HTP_CONTEXT_CONFIG_OPTION_PREPARE_ONLY: QnnHtpContext_ConfigOption_t = 7;
pub const QNN_HTP_CONTEXT_CONFIG_OPTION_INIT_ACCELERATION: QnnHtpContext_ConfigOption_t = 8;
pub const QNN_HTP_CONTEXT_CONFIG_OPTION_UNKNOWN: QnnHtpContext_ConfigOption_t = 0x7FFF_FFFF;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnHtpContext_GroupRegistration_t {
    pub firstGroupHandle: Qnn_ContextHandle_t,
    pub maxSpillFillBuffer: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnHtpContext_CustomConfigUnion_t {
    pub weightSharingEnabled: bool,
    pub groupRegistration: QnnHtpContext_GroupRegistration_t,
    pub fileReadMemoryBudgetInMb: u64,
    pub dspMemoryProfilingEnabled: bool,
    pub shareResources: bool,
    pub ioMemEstimation: bool,
    pub isPrepareOnly: bool,
    pub initAcceleration: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnHtpContext_CustomConfig_t {
    pub option: QnnHtpContext_ConfigOption_t,
    pub value: QnnHtpContext_CustomConfigUnion_t,
}

impl QnnHtpContext_CustomConfig_t {
    pub fn weight_sharing(enabled: bool) -> Self {
        Self {
            option: QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED,
            value: QnnHtpContext_CustomConfigUnion_t {
                weightSharingEnabled: enabled,
            },
        }
    }
}

// ── HTP/QnnHtpGraph.h ─────────────────────────────────────────────────────────

pub type QnnHtpGraph_OptimizationType_t = u32;
pub const QNN_HTP_GRAPH_OPTIMIZATION_TYPE_SCHEDULE_THRESHOLD: QnnHtpGraph_OptimizationType_t = 1;
pub const QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_RETRIES: QnnHtpGraph_OptimizationType_t = 2;
pub const QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG:
    QnnHtpGraph_OptimizationType_t = 3;
pub const QNN_HTP_GRAPH_OPTIMIZATION_TYPE_ENABLE_DLBC_WEIGHTS: QnnHtpGraph_OptimizationType_t = 5;
pub const QNN_HTP_GRAPH_OPTIMIZATION_TYPE_UNKNOWN: QnnHtpGraph_OptimizationType_t = 0x7FFF_FFFF;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QnnHtpGraph_OptimizationOption_t {
    pub r#type: QnnHtpGraph_OptimizationType_t,
    pub floatValue: f32,
}

pub type QnnHtpGraph_ConfigOption_t = u32;
pub const QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION: QnnHtpGraph_ConfigOption_t = 1;
pub const QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION: QnnHtpGraph_ConfigOption_t = 2;
pub const QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE_IN_MB: QnnHtpGraph_ConfigOption_t = 3;
pub const QNN_HTP_GRAPH_CONFIG_OPTION_NUM_HVX_THREADS: QnnHtpGraph_ConfigOption_t = 6;
pub const QNN_HTP_GRAPH_CONFIG_OPTION_NUM_CORES: QnnHtpGraph_ConfigOption_t = 8;
pub const QNN_HTP_GRAPH_CONFIG_OPTION_UNKNOWN: QnnHtpGraph_ConfigOption_t = 0x7FFF_FFFF;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnHtpGraph_VtcmConfig_t {
    pub sizeInBytes: u32,
    pub offsetInBytes: u32,
    pub sizeTotalInBytes: u32,
    pub reserved: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnHtpGraph_ParallelGraphExecutionConfig_t {
    pub concurrency: u32,
    pub vtcmConfig: QnnHtpGraph_VtcmConfig_t,
    pub reserved: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnHtpGraph_FinalizeConfig_t {
    pub key: *const c_char,
    pub value: Qnn_Scalar_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnHtpGraph_CustomConfigUnion_t {
    pub optimizationOption: QnnHtpGraph_OptimizationOption_t,
    pub precision: Qnn_Precision_t,
    pub vtcmSizeInMB: u32,
    pub numHvxThreads: u64,
    pub finalizeConfig: QnnHtpGraph_FinalizeConfig_t,
    pub numCores: u32,
    pub parallelGraphExecutionConfig: QnnHtpGraph_ParallelGraphExecutionConfig_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnHtpGraph_CustomConfig_t {
    pub option: QnnHtpGraph_ConfigOption_t,
    pub value: QnnHtpGraph_CustomConfigUnion_t,
}

impl QnnHtpGraph_CustomConfig_t {
    pub fn optimization_level(level: f32) -> Self {
        Self {
            option: QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION,
            value: QnnHtpGraph_CustomConfigUnion_t {
                optimizationOption: QnnHtpGraph_OptimizationOption_t {
                    r#type: QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG,
                    floatValue: level,
                },
            },
        }
    }

    pub fn precision(precision: Qnn_Precision_t) -> Self {
        Self {
            option: QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION,
            value: QnnHtpGraph_CustomConfigUnion_t { precision },
        }
    }

    pub fn vtcm_size_mb(mb: u32) -> Self {
        Self {
            option: QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE_IN_MB,
            value: QnnHtpGraph_CustomConfigUnion_t { vtcmSizeInMB: mb },
        }
    }

    pub fn num_hvx_threads(threads: u64) -> Self {
        Self {
            option: QNN_HTP_GRAPH_CONFIG_OPTION_NUM_HVX_THREADS,
            value: QnnHtpGraph_CustomConfigUnion_t {
                numHvxThreads: threads,
            },
        }
    }
}

// ── HTP/QnnHtpPerfInfrastructure.h ────────────────────────────────────────────

pub const QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_MAX_RPC_POLLING_TIME: u32 = 9999;

pub type QnnHtpPerfInfrastructure_VoltageCorner_t = u32;
pub const DCVS_VOLTAGE_CORNER_DISABLE: QnnHtpPerfInfrastructure_VoltageCorner_t = 0x10;
pub const DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER: QnnHtpPerfInfrastructure_VoltageCorner_t = 0x20;
pub const DCVS_VOLTAGE_VCORNER_SVS2: QnnHtpPerfInfrastructure_VoltageCorner_t = 0x30;
pub const DCVS_VOLTAGE_VCORNER_SVS: QnnHtpPerfInfrastructure_VoltageCorner_t = 0x40;
pub const DCVS_VOLTAGE_VCORNER_SVS_PLUS: QnnHtpPerfInfrastructure_VoltageCorner_t = 0x50;
pub const DCVS_VOLTAGE_VCORNER_NOM: QnnHtpPerfInfrastructure_VoltageCorner_t = 0x60;
pub const DCVS_VOLTAGE_VCORNER_NOM_PLUS: QnnHtpPerfInfrastructure_VoltageCorner_t = 0x70;
pub const DCVS_VOLTAGE_VCORNER_TURBO: QnnHtpPerfInfrastructure_VoltageCorner_t = 0x80;
pub const DCVS_VOLTAGE_VCORNER_TURBO_PLUS: QnnHtpPerfInfrastructure_VoltageCorner_t = 0x90;
pub const DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER: QnnHtpPerfInfrastructure_VoltageCorner_t = 0xA0;

pub type QnnHtpPerfInfrastructure_PowerMode_t = u32;
pub const QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN:
    QnnHtpPerfInfrastructure_PowerMode_t = 0x1;
pub const QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_ONLY_UP:
    QnnHtpPerfInfrastructure_PowerMode_t = 0x2;
pub const QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE:
    QnnHtpPerfInfrastructure_PowerMode_t = 0x4;
pub const QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_AGGRESSIVE_MODE:
    QnnHtpPerfInfrastructure_PowerMode_t = 0x8;
pub const QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE:
    QnnHtpPerfInfrastructure_PowerMode_t = 0x10;

pub type QnnHtpPerfInfrastructure_PowerConfigOption_t = u32;
pub const QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3:
    QnnHtpPerfInfrastructure_PowerConfigOption_t = 1;
pub const QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY:
    QnnHtpPerfInfrastructure_PowerConfigOption_t = 2;
pub const QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME:
    QnnHtpPerfInfrastructure_PowerConfigOption_t = 3;
pub const QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_UNKNOWN:
    QnnHtpPerfInfrastructure_PowerConfigOption_t = 0x7FFF_FFFF;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QnnHtpPerfInfrastructure_DcvsV3_t {
    pub contextId: u32,
    pub setDcvsEnable: u32,
    pub dcvsEnable: u32,
    pub powerMode: QnnHtpPerfInfrastructure_PowerMode_t,
    pub setSleepLatency: u32,
    pub sleepLatency: u32,
    pub setSleepDisable: u32,
    pub sleepDisable: u32,
    pub setBusParams: u32,
    pub busVoltageCornerMin: QnnHtpPerfInfrastructure_VoltageCorner_t,
    pub busVoltageCornerTarget: QnnHtpPerfInfrastructure_VoltageCorner_t,
    pub busVoltageCornerMax: QnnHtpPerfInfrastructure_VoltageCorner_t,
    pub setCoreParams: u32,
    pub coreVoltageCornerMin: QnnHtpPerfInfrastructure_VoltageCorner_t,
    pub coreVoltageCornerTarget: QnnHtpPerfInfrastructure_VoltageCorner_t,
    pub coreVoltageCornerMax: QnnHtpPerfInfrastructure_VoltageCorner_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnHtpPerfInfrastructure_PowerConfigUnion_t {
    pub dcvsV3Config: QnnHtpPerfInfrastructure_DcvsV3_t,
    pub rpcControlLatencyConfig: u32,
    pub rpcPollingTimeConfig: u32,
}

/// Exact 68-byte ABI layout pinned by `static_assert` in `QnnHtpPerfInfrastructure.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnHtpPerfInfrastructure_PowerConfig_t {
    pub option: QnnHtpPerfInfrastructure_PowerConfigOption_t,
    pub value: QnnHtpPerfInfrastructure_PowerConfigUnion_t,
}

pub type QnnHtpPerfInfrastructure_CreatePowerConfigIdFn_t =
    Option<unsafe extern "C" fn(u32, u32, *mut u32) -> Qnn_ErrorHandle_t>;
pub type QnnHtpPerfInfrastructure_DestroyPowerConfigIdFn_t =
    Option<unsafe extern "C" fn(u32) -> Qnn_ErrorHandle_t>;
pub type QnnHtpPerfInfrastructure_SetPowerConfigFn_t = Option<
    unsafe extern "C" fn(
        u32,
        *const *const QnnHtpPerfInfrastructure_PowerConfig_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnHtpPerfInfrastructure_SetMemoryConfigFn_t =
    Option<unsafe extern "C" fn(u32, u32, *const *const c_void) -> Qnn_ErrorHandle_t>;

// ── HTP/QnnHtpDevice.h ────────────────────────────────────────────────────────

pub type QnnHtpDevice_InfrastructureType_t = u32;
pub const QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF: QnnHtpDevice_InfrastructureType_t = 0;
pub const QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_UNKNOWN: QnnHtpDevice_InfrastructureType_t =
    0x7FFF_FFFF;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QnnHtpDevice_PerfInfrastructure_t {
    pub createPowerConfigId: QnnHtpPerfInfrastructure_CreatePowerConfigIdFn_t,
    pub destroyPowerConfigId: QnnHtpPerfInfrastructure_DestroyPowerConfigIdFn_t,
    pub setPowerConfig: QnnHtpPerfInfrastructure_SetPowerConfigFn_t,
    pub setMemoryConfig: QnnHtpPerfInfrastructure_SetMemoryConfigFn_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnHtpDevice_InfrastructureUnion_t {
    pub perfInfra: QnnHtpDevice_PerfInfrastructure_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnHtpDevice_Infrastructure_t {
    pub infraType: QnnHtpDevice_InfrastructureType_t,
    pub infra: QnnHtpDevice_InfrastructureUnion_t,
}

// ── HTP/QnnHtpMem.h ───────────────────────────────────────────────────────────

pub type QnnHtpMem_Type_t = u32;
pub const QNN_HTP_MEM_QURT: QnnHtpMem_Type_t = 0;
pub const QNN_HTP_MEM_SHARED_BUFFER: QnnHtpMem_Type_t = 1;
pub const QNN_HTP_MEM_WEIGHTS_BUFFER: QnnHtpMem_Type_t = 2;
pub const QNN_HTP_MEM_UNDEFINED: QnnHtpMem_Type_t = 0x7FFF_FFFF;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QnnHtpMem_SharedBufferConfig_t {
    pub fd: i32,
    pub offset: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnMemHtp_DescriptorUnion_t {
    pub qurtAddress: u32,
    pub sharedBufferConfig: QnnHtpMem_SharedBufferConfig_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnMemHtp_Descriptor_t {
    pub r#type: QnnHtpMem_Type_t,
    pub size: u64,
    pub info: QnnMemHtp_DescriptorUnion_t,
}
