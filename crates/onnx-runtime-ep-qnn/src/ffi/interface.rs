//! Exact `#[repr(C)]` translations of `QnnInterface.h`, `QnnBackend.h`, `QnnContext.h`,
//! `QnnGraph.h`, `QnnDevice.h`, `QnnMem.h`, and `QnnLog.h`.
//!
//! The `QnnInterfaceV2_t` vtable preserves the exact field order from QNN API v2.x
//! (`QnnInterface.h`). Because QNN v2.x strictly appends new function pointers at the
//! tail of the struct, accessing the prefix fields through `*const QnnInterface_t` is
//! ABI-compatible across QAIRT 2.15 through 2.53+.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_void};

use super::types::*;

// ── QnnBackend.h ──────────────────────────────────────────────────────────────

pub type QnnBackend_ConfigOption_t = u32;
pub const QNN_BACKEND_CONFIG_OPTION_CUSTOM: QnnBackend_ConfigOption_t = 0;
pub const QNN_BACKEND_CONFIG_OPTION_ERROR_REPORTING: QnnBackend_ConfigOption_t = 1;
pub const QNN_BACKEND_CONFIG_OPTION_PLATFORM: QnnBackend_ConfigOption_t = 2;
pub const QNN_BACKEND_CONFIG_OPTION_UNDEFINED: QnnBackend_ConfigOption_t = 0x7FFF_FFFF;

pub type QnnBackend_CustomConfig_t = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnBackend_ConfigUnion_t {
    pub customConfig: QnnBackend_CustomConfig_t,
    pub errorConfig: Qnn_ErrorReportingConfig_t,
    pub platformOption: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnBackend_Config_t {
    pub option: QnnBackend_ConfigOption_t,
    pub value: QnnBackend_ConfigUnion_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QnnBackend_OperationName_t {
    pub packageName: *const c_char,
    pub name: *const c_char,
    pub target: *const c_char,
}

// ── QnnContext.h ──────────────────────────────────────────────────────────────

pub type QnnContext_ConfigOption_t = u32;
pub const QNN_CONTEXT_CONFIG_OPTION_CUSTOM: QnnContext_ConfigOption_t = 0;
pub const QNN_CONTEXT_CONFIG_OPTION_PRIORITY: QnnContext_ConfigOption_t = 1;
pub const QNN_CONTEXT_CONFIG_OPTION_ERROR_REPORTING: QnnContext_ConfigOption_t = 2;
pub const QNN_CONTEXT_CONFIG_ASYNC_EXECUTION_QUEUE_DEPTH: QnnContext_ConfigOption_t = 4;
pub const QNN_CONTEXT_CONFIG_ENABLE_GRAPHS: QnnContext_ConfigOption_t = 5;
pub const QNN_CONTEXT_CONFIG_MEMORY_LIMIT_HINT: QnnContext_ConfigOption_t = 6;
pub const QNN_CONTEXT_CONFIG_PERSISTENT_BINARY: QnnContext_ConfigOption_t = 7;
pub const QNN_CONTEXT_CONFIG_BINARY_COMPATIBILITY: QnnContext_ConfigOption_t = 8;
pub const QNN_CONTEXT_CONFIG_OPTION_DEFER_GRAPH_INIT: QnnContext_ConfigOption_t = 9;
pub const QNN_CONTEXT_CONFIG_UNDEFINED: QnnContext_ConfigOption_t = 0x7FFF_FFFF;

pub type QnnContext_CustomConfig_t = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnContext_AsyncExecutionQueueDepth_t {
    pub r#type: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnContext_ConfigUnion_t {
    pub customConfig: QnnContext_CustomConfig_t,
    pub priority: Qnn_Priority_t,
    pub errorConfig: Qnn_ErrorReportingConfig_t,
    pub oemString: *const c_char,
    pub asyncExeQueueDepth: QnnContext_AsyncExecutionQueueDepth_t,
    pub enableGraphs: *const *const c_char,
    pub memoryLimitHint: u64,
    pub isPersistentBinary: u8,
    pub binaryCompatibilityType: u32,
    pub isGraphInitDeferred: u8,
    pub graphRetentionOrder: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnContext_Config_t {
    pub option: QnnContext_ConfigOption_t,
    pub value: QnnContext_ConfigUnion_t,
}

// ── QnnGraph.h ────────────────────────────────────────────────────────────────

pub type QnnGraph_ConfigOption_t = u32;
pub const QNN_GRAPH_CONFIG_OPTION_CUSTOM: QnnGraph_ConfigOption_t = 0;
pub const QNN_GRAPH_CONFIG_OPTION_PRIORITY: QnnGraph_ConfigOption_t = 3;
pub const QNN_GRAPH_CONFIG_OPTION_PROFILE_HANDLE: QnnGraph_ConfigOption_t = 4;
pub const QNN_GRAPH_CONFIG_OPTION_SET_PROFILING_STATE: QnnGraph_ConfigOption_t = 5;
pub const QNN_GRAPH_CONFIG_OPTION_SET_PROFILING_NUM_EXECUTIONS: QnnGraph_ConfigOption_t = 6;
pub const QNN_GRAPH_CONFIG_OPTION_ENABLE_BINARY_SECTION_WEIGHTS_UPDATES: QnnGraph_ConfigOption_t =
    7;
pub const QNN_GRAPH_CONFIG_OPTION_UNDEFINED: QnnGraph_ConfigOption_t = 0x7FFF_FFFF;

pub type QnnGraph_CustomConfig_t = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnGraph_ConfigUnion_t {
    pub customConfig: QnnGraph_CustomConfig_t,
    pub priority: Qnn_Priority_t,
    pub profileHandle: Qnn_ProfileHandle_t,
    pub profilingState: u32,
    pub numProfilingExecutions: u32,
    pub enableBinarySectionWeightsUpdates: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnGraph_Config_t {
    pub option: QnnGraph_ConfigOption_t,
    pub value: QnnGraph_ConfigUnion_t,
}

// ── QnnDevice.h ───────────────────────────────────────────────────────────────

pub type QnnDevice_Infrastructure_t = *mut c_void;
pub type QnnDevice_CustomConfig_t = *mut c_void;

pub type QnnDevice_ConfigOption_t = u32;
pub const QNN_DEVICE_CONFIG_OPTION_CUSTOM: QnnDevice_ConfigOption_t = 0;
pub const QNN_DEVICE_CONFIG_OPTION_PLATFORM_INFO: QnnDevice_ConfigOption_t = 1;
pub const QNN_DEVICE_CONFIG_OPTION_UNDEFINED: QnnDevice_ConfigOption_t = 0x7FFF_FFFF;

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnDevice_ConfigUnion_t {
    pub customConfig: QnnDevice_CustomConfig_t,
    pub hardwareInfo: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnDevice_Config_t {
    pub option: QnnDevice_ConfigOption_t,
    pub value: QnnDevice_ConfigUnion_t,
}

// ── QnnMem.h ──────────────────────────────────────────────────────────────────

pub const QNN_MEM_INVALID_FD: i32 = -1;

pub type Qnn_MemType_t = u32;
pub const QNN_MEM_TYPE_ION: Qnn_MemType_t = 1;
pub const QNN_MEM_TYPE_CUSTOM: Qnn_MemType_t = 2;
pub const QNN_MEM_TYPE_DMA_BUF: Qnn_MemType_t = 3;
pub const QNN_MEM_TYPE_DX12: Qnn_MemType_t = 4;
pub const QNN_MEM_TYPE_UNDEFINED: Qnn_MemType_t = 0x7FFF_FFFF;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qnn_MemShape_t {
    pub numDim: u32,
    pub dimSize: *mut u32,
    pub shapeConfig: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qnn_MemIonInfo_t {
    pub fd: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qnn_MemDmaBufInfo_t {
    pub fd: i32,
    pub data: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qnn_MemDx12BufInfo_t {
    pub resourceHandle: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union Qnn_MemDescriptorUnion_t {
    pub ionInfo: Qnn_MemIonInfo_t,
    pub customInfo: *mut c_void,
    pub dmaBufInfo: Qnn_MemDmaBufInfo_t,
    pub dx12BufInfo: Qnn_MemDx12BufInfo_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qnn_MemDescriptor_t {
    pub memShape: Qnn_MemShape_t,
    pub dataType: Qnn_DataType_t,
    pub memType: Qnn_MemType_t,
    pub info: Qnn_MemDescriptorUnion_t,
}

// ── QnnLog.h ──────────────────────────────────────────────────────────────────

pub type QnnLog_Level_t = u32;
pub const QNN_LOG_LEVEL_ERROR: QnnLog_Level_t = 1;
pub const QNN_LOG_LEVEL_WARN: QnnLog_Level_t = 2;
pub const QNN_LOG_LEVEL_INFO: QnnLog_Level_t = 3;
pub const QNN_LOG_LEVEL_VERBOSE: QnnLog_Level_t = 4;
pub const QNN_LOG_LEVEL_DEBUG: QnnLog_Level_t = 5;

/// Opaque C callback pointer (`NULL` directs QNN logs to default platform logger).
pub type QnnLog_Callback_t =
    Option<unsafe extern "C" fn(*const c_char, QnnLog_Level_t, u64, *mut c_void)>;

// ── QnnInterface.h: Function Pointer Types ────────────────────────────────────

pub type QnnProperty_HasCapabilityFn_t = Option<unsafe extern "C" fn(u32) -> Qnn_ErrorHandle_t>;

pub type QnnBackend_CreateFn_t = Option<
    unsafe extern "C" fn(
        Qnn_LogHandle_t,
        *const *const QnnBackend_Config_t,
        *mut Qnn_BackendHandle_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnBackend_SetConfigFn_t = Option<
    unsafe extern "C" fn(
        Qnn_BackendHandle_t,
        *const *const QnnBackend_Config_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnBackend_GetApiVersionFn_t =
    Option<unsafe extern "C" fn(*mut Qnn_ApiVersion_t) -> Qnn_ErrorHandle_t>;
pub type QnnBackend_GetBuildIdFn_t =
    Option<unsafe extern "C" fn(*mut *const c_char) -> Qnn_ErrorHandle_t>;
pub type QnnBackend_RegisterOpPackageFn_t = Option<
    unsafe extern "C" fn(
        Qnn_BackendHandle_t,
        *const c_char,
        *const c_char,
        *const c_char,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnBackend_GetSupportedOperationsFn_t = Option<
    unsafe extern "C" fn(
        Qnn_BackendHandle_t,
        *mut u32,
        *mut *const QnnBackend_OperationName_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnBackend_ValidateOpConfigFn_t =
    Option<unsafe extern "C" fn(Qnn_BackendHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t>;
pub type QnnBackend_FreeFn_t =
    Option<unsafe extern "C" fn(Qnn_BackendHandle_t) -> Qnn_ErrorHandle_t>;

pub type QnnContext_CreateFn_t = Option<
    unsafe extern "C" fn(
        Qnn_BackendHandle_t,
        Qnn_DeviceHandle_t,
        *const *const QnnContext_Config_t,
        *mut Qnn_ContextHandle_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnContext_SetConfigFn_t = Option<
    unsafe extern "C" fn(
        Qnn_ContextHandle_t,
        *const *const QnnContext_Config_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnContext_GetBinarySizeFn_t = Option<
    unsafe extern "C" fn(Qnn_ContextHandle_t, *mut Qnn_ContextBinarySize_t) -> Qnn_ErrorHandle_t,
>;
pub type QnnContext_GetBinaryFn_t = Option<
    unsafe extern "C" fn(
        Qnn_ContextHandle_t,
        *mut c_void,
        Qnn_ContextBinarySize_t,
        *mut Qnn_ContextBinarySize_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnContext_CreateFromBinaryFn_t = Option<
    unsafe extern "C" fn(
        Qnn_BackendHandle_t,
        Qnn_DeviceHandle_t,
        *const *const QnnContext_Config_t,
        *const c_void,
        Qnn_ContextBinarySize_t,
        *mut Qnn_ContextHandle_t,
        Qnn_ProfileHandle_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnContext_FreeFn_t =
    Option<unsafe extern "C" fn(Qnn_ContextHandle_t, Qnn_ProfileHandle_t) -> Qnn_ErrorHandle_t>;

pub type QnnGraph_CreateFn_t = Option<
    unsafe extern "C" fn(
        Qnn_ContextHandle_t,
        *const c_char,
        *const *const QnnGraph_Config_t,
        *mut Qnn_GraphHandle_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnGraph_CreateSubgraphFn_t = Option<
    unsafe extern "C" fn(
        Qnn_GraphHandle_t,
        *const c_char,
        *mut Qnn_GraphHandle_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnGraph_SetConfigFn_t = Option<
    unsafe extern "C" fn(Qnn_GraphHandle_t, *const *const QnnGraph_Config_t) -> Qnn_ErrorHandle_t,
>;
pub type QnnGraph_AddNodeFn_t =
    Option<unsafe extern "C" fn(Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t>;
pub type QnnGraph_FinalizeFn_t = Option<
    unsafe extern "C" fn(
        Qnn_GraphHandle_t,
        Qnn_ProfileHandle_t,
        Qnn_SignalHandle_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnGraph_RetrieveFn_t = Option<
    unsafe extern "C" fn(
        Qnn_ContextHandle_t,
        *const c_char,
        *mut Qnn_GraphHandle_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnGraph_ExecuteFn_t = Option<
    unsafe extern "C" fn(
        Qnn_GraphHandle_t,
        *const Qnn_Tensor_t,
        u32,
        *mut Qnn_Tensor_t,
        u32,
        Qnn_ProfileHandle_t,
        Qnn_SignalHandle_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnGraph_ExecuteAsyncFn_t = Option<
    unsafe extern "C" fn(
        Qnn_GraphHandle_t,
        *const Qnn_Tensor_t,
        u32,
        *mut Qnn_Tensor_t,
        u32,
        Qnn_ProfileHandle_t,
        Qnn_SignalHandle_t,
        *mut c_void,
        *mut c_void,
    ) -> Qnn_ErrorHandle_t,
>;

pub type QnnTensor_CreateContextTensorFn_t =
    Option<unsafe extern "C" fn(Qnn_ContextHandle_t, *mut Qnn_Tensor_t) -> Qnn_ErrorHandle_t>;
pub type QnnTensor_CreateGraphTensorFn_t =
    Option<unsafe extern "C" fn(Qnn_GraphHandle_t, *mut Qnn_Tensor_t) -> Qnn_ErrorHandle_t>;

pub type QnnLog_CreateFn_t = Option<
    unsafe extern "C" fn(
        QnnLog_Callback_t,
        QnnLog_Level_t,
        *mut Qnn_LogHandle_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnLog_SetLogLevelFn_t =
    Option<unsafe extern "C" fn(Qnn_LogHandle_t, QnnLog_Level_t) -> Qnn_ErrorHandle_t>;
pub type QnnLog_FreeFn_t = Option<unsafe extern "C" fn(Qnn_LogHandle_t) -> Qnn_ErrorHandle_t>;

pub type QnnMem_RegisterFn_t = Option<
    unsafe extern "C" fn(
        Qnn_ContextHandle_t,
        *const Qnn_MemDescriptor_t,
        u32,
        *mut Qnn_MemHandle_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnMem_DeRegisterFn_t =
    Option<unsafe extern "C" fn(*const Qnn_MemHandle_t, u32) -> Qnn_ErrorHandle_t>;

pub type QnnDevice_GetPlatformInfoFn_t =
    Option<unsafe extern "C" fn(Qnn_LogHandle_t, *mut *const c_void) -> Qnn_ErrorHandle_t>;
pub type QnnDevice_FreePlatformInfoFn_t =
    Option<unsafe extern "C" fn(Qnn_LogHandle_t, *const c_void) -> Qnn_ErrorHandle_t>;
pub type QnnDevice_GetInfrastructureFn_t =
    Option<unsafe extern "C" fn(*mut QnnDevice_Infrastructure_t) -> Qnn_ErrorHandle_t>;
pub type QnnDevice_CreateFn_t = Option<
    unsafe extern "C" fn(
        Qnn_LogHandle_t,
        *const *const QnnDevice_Config_t,
        *mut Qnn_DeviceHandle_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnDevice_SetConfigFn_t = Option<
    unsafe extern "C" fn(Qnn_DeviceHandle_t, *const *const QnnDevice_Config_t) -> Qnn_ErrorHandle_t,
>;
pub type QnnDevice_GetInfoFn_t =
    Option<unsafe extern "C" fn(Qnn_DeviceHandle_t, *mut *const c_void) -> Qnn_ErrorHandle_t>;
pub type QnnDevice_FreeFn_t = Option<unsafe extern "C" fn(Qnn_DeviceHandle_t) -> Qnn_ErrorHandle_t>;

pub type QnnError_GetMessageFn_t =
    Option<unsafe extern "C" fn(Qnn_ErrorHandle_t, *mut *const c_char) -> Qnn_ErrorHandle_t>;
pub type QnnError_GetVerboseMessageFn_t =
    Option<unsafe extern "C" fn(Qnn_ErrorHandle_t, *mut *const c_char) -> Qnn_ErrorHandle_t>;
pub type QnnError_FreeVerboseMessageFn_t =
    Option<unsafe extern "C" fn(*const c_char) -> Qnn_ErrorHandle_t>;

pub type QnnContext_ValidateBinaryFn_t = Option<
    unsafe extern "C" fn(
        Qnn_BackendHandle_t,
        Qnn_DeviceHandle_t,
        *const *const QnnContext_Config_t,
        *const c_void,
        Qnn_ContextBinarySize_t,
    ) -> Qnn_ErrorHandle_t,
>;
pub type QnnContext_FinalizeFn_t =
    Option<unsafe extern "C" fn(Qnn_ContextHandle_t, Qnn_ProfileHandle_t) -> Qnn_ErrorHandle_t>;

/// Stable QNN API v2.x interface vtable prefix (exact field order from `QnnInterface.h`).
///
/// Unused slots are typed as `*const c_void` (identical ABI size/alignment to a function
/// pointer) so every subsequent function pointer lands at its exact C offset.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnInterfaceV2_t {
    pub propertyHasCapability: QnnProperty_HasCapabilityFn_t,

    pub backendCreate: QnnBackend_CreateFn_t,
    pub backendSetConfig: QnnBackend_SetConfigFn_t,
    pub backendGetApiVersion: QnnBackend_GetApiVersionFn_t,
    pub backendGetBuildId: QnnBackend_GetBuildIdFn_t,
    pub backendRegisterOpPackage: QnnBackend_RegisterOpPackageFn_t,
    pub backendGetSupportedOperations: QnnBackend_GetSupportedOperationsFn_t,
    pub backendValidateOpConfig: QnnBackend_ValidateOpConfigFn_t,
    pub backendFree: QnnBackend_FreeFn_t,

    pub contextCreate: QnnContext_CreateFn_t,
    pub contextSetConfig: QnnContext_SetConfigFn_t,
    pub contextGetBinarySize: QnnContext_GetBinarySizeFn_t,
    pub contextGetBinary: QnnContext_GetBinaryFn_t,
    pub contextCreateFromBinary: QnnContext_CreateFromBinaryFn_t,
    pub contextFree: QnnContext_FreeFn_t,

    pub graphCreate: QnnGraph_CreateFn_t,
    pub graphCreateSubgraph: QnnGraph_CreateSubgraphFn_t,
    pub graphSetConfig: QnnGraph_SetConfigFn_t,
    pub graphAddNode: QnnGraph_AddNodeFn_t,
    pub graphFinalize: QnnGraph_FinalizeFn_t,
    pub graphRetrieve: QnnGraph_RetrieveFn_t,
    pub graphExecute: QnnGraph_ExecuteFn_t,
    pub graphExecuteAsync: QnnGraph_ExecuteAsyncFn_t,

    pub tensorCreateContextTensor: QnnTensor_CreateContextTensorFn_t,
    pub tensorCreateGraphTensor: QnnTensor_CreateGraphTensorFn_t,

    pub logCreate: QnnLog_CreateFn_t,
    pub logSetLogLevel: QnnLog_SetLogLevelFn_t,
    pub logFree: QnnLog_FreeFn_t,

    // QnnProfile_* (7 slots)
    pub profileCreate: *const c_void,
    pub profileSetConfig: *const c_void,
    pub profileGetEvents: *const c_void,
    pub profileGetSubEvents: *const c_void,
    pub profileGetEventData: *const c_void,
    pub profileGetExtendedEventData: *const c_void,
    pub profileFree: *const c_void,

    pub memRegister: QnnMem_RegisterFn_t,
    pub memDeRegister: QnnMem_DeRegisterFn_t,

    pub deviceGetPlatformInfo: QnnDevice_GetPlatformInfoFn_t,
    pub deviceFreePlatformInfo: QnnDevice_FreePlatformInfoFn_t,
    pub deviceGetInfrastructure: QnnDevice_GetInfrastructureFn_t,
    pub deviceCreate: QnnDevice_CreateFn_t,
    pub deviceSetConfig: QnnDevice_SetConfigFn_t,
    pub deviceGetInfo: QnnDevice_GetInfoFn_t,
    pub deviceFree: QnnDevice_FreeFn_t,

    // QnnSignal_* (4 slots)
    pub signalCreate: *const c_void,
    pub signalSetConfig: *const c_void,
    pub signalTrigger: *const c_void,
    pub signalFree: *const c_void,

    pub errorGetMessage: QnnError_GetMessageFn_t,
    pub errorGetVerboseMessage: QnnError_GetVerboseMessageFn_t,
    pub errorFreeVerboseMessage: QnnError_FreeVerboseMessageFn_t,

    // QnnGraph_* extended (3 slots)
    pub graphPrepareExecutionEnvironment: *const c_void,
    pub graphReleaseExecutionEnvironment: *const c_void,
    pub graphGetProperty: *const c_void,

    pub contextValidateBinary: QnnContext_ValidateBinaryFn_t,
}

impl Default for QnnInterfaceV2_t {
    fn default() -> Self {
        Self {
            propertyHasCapability: None,
            backendCreate: None,
            backendSetConfig: None,
            backendGetApiVersion: None,
            backendGetBuildId: None,
            backendRegisterOpPackage: None,
            backendGetSupportedOperations: None,
            backendValidateOpConfig: None,
            backendFree: None,
            contextCreate: None,
            contextSetConfig: None,
            contextGetBinarySize: None,
            contextGetBinary: None,
            contextCreateFromBinary: None,
            contextFree: None,
            graphCreate: None,
            graphCreateSubgraph: None,
            graphSetConfig: None,
            graphAddNode: None,
            graphFinalize: None,
            graphRetrieve: None,
            graphExecute: None,
            graphExecuteAsync: None,
            tensorCreateContextTensor: None,
            tensorCreateGraphTensor: None,
            logCreate: None,
            logSetLogLevel: None,
            logFree: None,
            profileCreate: std::ptr::null(),
            profileSetConfig: std::ptr::null(),
            profileGetEvents: std::ptr::null(),
            profileGetSubEvents: std::ptr::null(),
            profileGetEventData: std::ptr::null(),
            profileGetExtendedEventData: std::ptr::null(),
            profileFree: std::ptr::null(),
            memRegister: None,
            memDeRegister: None,
            deviceGetPlatformInfo: None,
            deviceFreePlatformInfo: None,
            deviceGetInfrastructure: None,
            deviceCreate: None,
            deviceSetConfig: None,
            deviceGetInfo: None,
            deviceFree: None,
            signalCreate: std::ptr::null(),
            signalSetConfig: std::ptr::null(),
            signalTrigger: std::ptr::null(),
            signalFree: std::ptr::null(),
            errorGetMessage: None,
            errorGetVerboseMessage: None,
            errorFreeVerboseMessage: None,
            graphPrepareExecutionEnvironment: std::ptr::null(),
            graphReleaseExecutionEnvironment: std::ptr::null(),
            graphGetProperty: std::ptr::null(),
            contextValidateBinary: None,
        }
    }
}

/// Top-level `QnnInterface_t` returned by `QnnInterface_getProviders`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnInterface_t {
    pub backendId: u32,
    pub providerName: *const c_char,
    pub apiVersion: Qnn_ApiVersion_t,
    pub v2: QnnInterfaceV2_t,
}

/// Entrypoint exported by every QNN backend library (`QnnHtp.dll`, `QnnGpu.dll`, etc.).
pub type QnnInterface_GetProvidersFn_t =
    unsafe extern "C" fn(*mut *const *const QnnInterface_t, *mut u32) -> Qnn_ErrorHandle_t;
