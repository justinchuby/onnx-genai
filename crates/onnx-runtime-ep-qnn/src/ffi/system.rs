//! Exact `#[repr(C)]` translations of `System/QnnSystemInterface.h` and
//! `System/QnnSystemContext.h`.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_void};

use super::types::*;

pub type QnnSystemContext_Handle_t = *mut c_void;

pub type QnnSystemContext_GraphInfoVersion_t = u32;
pub const QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1: QnnSystemContext_GraphInfoVersion_t = 0x01;
pub const QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2: QnnSystemContext_GraphInfoVersion_t = 0x02;
pub const QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3: QnnSystemContext_GraphInfoVersion_t = 0x03;

pub type QnnSystemContext_BinaryInfoVersion_t = u32;
pub const QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1: QnnSystemContext_BinaryInfoVersion_t = 0x01;
pub const QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2: QnnSystemContext_BinaryInfoVersion_t = 0x02;
pub const QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3: QnnSystemContext_BinaryInfoVersion_t = 0x03;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnSystemContext_GraphInfoV1_t {
    pub graphName: *const c_char,
    pub numGraphInputs: u32,
    pub graphInputs: *mut Qnn_Tensor_t,
    pub numGraphOutputs: u32,
    pub graphOutputs: *mut Qnn_Tensor_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnSystemContext_GraphInfoV2_t {
    pub graphName: *const c_char,
    pub numGraphInputs: u32,
    pub graphInputs: *mut Qnn_Tensor_t,
    pub numGraphOutputs: u32,
    pub graphOutputs: *mut Qnn_Tensor_t,
    pub numUpdateableTensors: u32,
    pub updateableTensors: *mut Qnn_Tensor_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnSystemContext_GraphInfoV3_t {
    pub graphName: *const c_char,
    pub numGraphInputs: u32,
    pub graphInputs: *mut Qnn_Tensor_t,
    pub numGraphOutputs: u32,
    pub graphOutputs: *mut Qnn_Tensor_t,
    pub numUpdateableTensors: u32,
    pub updateableTensors: *mut Qnn_Tensor_t,
    pub graphBlobInfoSize: u32,
    pub graphBlobInfo: *mut c_void,
    pub startOpIndex: u32,
    pub endOpIndex: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnSystemContext_GraphInfoUnion_t {
    pub graphInfoV1: QnnSystemContext_GraphInfoV1_t,
    pub graphInfoV2: QnnSystemContext_GraphInfoV2_t,
    pub graphInfoV3: QnnSystemContext_GraphInfoV3_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnSystemContext_GraphInfo_t {
    pub version: QnnSystemContext_GraphInfoVersion_t,
    pub body: QnnSystemContext_GraphInfoUnion_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnSystemContext_BinaryInfoV1_t {
    pub backendId: u32,
    pub buildId: *const c_char,
    pub coreApiVersion: Qnn_Version_t,
    pub backendApiVersion: Qnn_Version_t,
    pub socVersion: *const c_char,
    pub hwInfoBlobVersion: Qnn_Version_t,
    pub contextBlobVersion: Qnn_Version_t,
    pub hwInfoBlobSize: u32,
    pub hwInfoBlob: *mut c_void,
    pub contextBlobSize: u64,
    pub numContextTensors: u32,
    pub contextTensors: *mut Qnn_Tensor_t,
    pub numGraphs: u32,
    pub graphs: *mut QnnSystemContext_GraphInfo_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnSystemContext_BinaryInfoV2_t {
    pub backendId: u32,
    pub buildId: *const c_char,
    pub coreApiVersion: Qnn_Version_t,
    pub backendApiVersion: Qnn_Version_t,
    pub socVersion: *const c_char,
    pub hwInfoBlobVersion: Qnn_Version_t,
    pub contextBlobVersion: Qnn_Version_t,
    pub hwInfoBlobSize: u32,
    pub hwInfoBlob: *mut c_void,
    pub contextBlobSize: u64,
    pub numContextTensors: u32,
    pub contextTensors: *mut Qnn_Tensor_t,
    pub numGraphs: u32,
    pub graphs: *mut QnnSystemContext_GraphInfo_t,
    pub platformInfo: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnSystemContext_BinaryInfoV3_t {
    pub backendId: u32,
    pub buildId: *const c_char,
    pub coreApiVersion: Qnn_Version_t,
    pub backendApiVersion: Qnn_Version_t,
    pub socVersion: *const c_char,
    pub contextBlobVersion: Qnn_Version_t,
    pub contextBlobSize: u64,
    pub numContextTensors: u32,
    pub contextTensors: *mut Qnn_Tensor_t,
    pub numGraphs: u32,
    pub graphs: *mut QnnSystemContext_GraphInfo_t,
    pub platformInfo: *mut c_void,
    pub contextMetadataSize: u32,
    pub contextMetadata: *mut c_void,
    pub socModel: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union QnnSystemContext_BinaryInfoUnion_t {
    pub contextBinaryInfoV1: QnnSystemContext_BinaryInfoV1_t,
    pub contextBinaryInfoV2: QnnSystemContext_BinaryInfoV2_t,
    pub contextBinaryInfoV3: QnnSystemContext_BinaryInfoV3_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnSystemContext_BinaryInfo_t {
    pub version: QnnSystemContext_BinaryInfoVersion_t,
    pub body: QnnSystemContext_BinaryInfoUnion_t,
}

// ── Function pointer types ────────────────────────────────────────────────────

pub type QnnSystemContext_CreateFn_t =
    Option<unsafe extern "C" fn(*mut QnnSystemContext_Handle_t) -> Qnn_ErrorHandle_t>;

pub type QnnSystemContext_GetBinaryInfoFn_t = Option<
    unsafe extern "C" fn(
        QnnSystemContext_Handle_t,
        *mut c_void,
        u64,
        *mut *const QnnSystemContext_BinaryInfo_t,
        *mut Qnn_ContextBinarySize_t,
    ) -> Qnn_ErrorHandle_t,
>;

pub type QnnSystemContext_GetMetaDataFn_t = Option<
    unsafe extern "C" fn(
        QnnSystemContext_Handle_t,
        *const c_void,
        u64,
        *mut *const QnnSystemContext_BinaryInfo_t,
    ) -> Qnn_ErrorHandle_t,
>;

pub type QnnSystemContext_FreeFn_t =
    Option<unsafe extern "C" fn(QnnSystemContext_Handle_t) -> Qnn_ErrorHandle_t>;

pub type QnnSystemTensor_GetMemoryFootprintFn_t =
    Option<unsafe extern "C" fn(Qnn_Tensor_t, *mut u64) -> Qnn_ErrorHandle_t>;

/// Stable QNN System API v1.x interface vtable prefix (`QnnSystemInterface.h`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QnnSystemInterfaceV1_t {
    pub systemContextCreate: QnnSystemContext_CreateFn_t,
    pub systemContextGetBinaryInfo: QnnSystemContext_GetBinaryInfoFn_t,
    pub systemContextGetMetaData: QnnSystemContext_GetMetaDataFn_t,
    pub systemContextFree: QnnSystemContext_FreeFn_t,
    pub systemTensorGetMemoryFootprint: QnnSystemTensor_GetMemoryFootprintFn_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QnnSystemInterface_t {
    pub backendId: u32,
    pub providerName: *const c_char,
    pub systemApiVersion: Qnn_Version_t,
    pub v1: QnnSystemInterfaceV1_t,
}

pub type QnnSystemInterface_GetProvidersFn_t =
    unsafe extern "C" fn(*mut *const *const QnnSystemInterface_t, *mut u32) -> Qnn_ErrorHandle_t;
