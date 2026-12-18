use crate::abi::memory_info::{self, host_cpu_memory_info};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, OnceLock};

use nxrt_ir::{Attribute, DataType};
use nxrt_ort_sys as ort;

use crate::error::{EpError, Result};

use super::*;

pub(in crate::abi) fn ort_api_base() -> *const ort::OrtApiBase {
    static API_BASE: OnceLock<ort::OrtApiBase> = OnceLock::new();
    API_BASE.get_or_init(|| ort::OrtApiBase {
        GetApi: Some(host_get_api),
        GetVersionString: Some(host_get_version_string),
    })
}

extern "C" fn host_get_version_string() -> *const c_char {
    static VERSION: OnceLock<CString> = OnceLock::new();
    VERSION
        .get_or_init(|| {
            CString::new(ort::ORT_VERSION)
                .expect("pinned ORT_VERSION string contains no interior NUL")
        })
        .as_ptr()
}

#[cfg(windows)]
pub(in crate::abi) type OrtChar = u16;
#[cfg(not(windows))]
pub(in crate::abi) type OrtChar = c_char;

pub(in crate::abi) fn host_default_logger() -> *const ort::OrtLogger {
    static LOGGER: u8 = 0;
    ptr::from_ref(&LOGGER).cast()
}

pub(super) unsafe extern "C" fn host_logger_log_message(
    logger: *const ort::OrtLogger,
    severity: ort::OrtLoggingLevel,
    message: *const c_char,
    _file_path: *const OrtChar,
    line_number: std::ffi::c_int,
    func_name: *const c_char,
) -> ort::OrtStatusPtr {
    if logger.is_null() {
        return status_error("Logger_LogMessage: logger is null; pass a live OrtLogger");
    }
    if severity == ort::ORT_LOGGING_LEVEL_FATAL || severity == ort::ORT_LOGGING_LEVEL_ERROR {
        let msg = if message.is_null() {
            ""
        } else {
            unsafe { CStr::from_ptr(message) }.to_str().unwrap_or("")
        };
        let func = if func_name.is_null() {
            ""
        } else {
            unsafe { CStr::from_ptr(func_name) }.to_str().unwrap_or("")
        };
        eprintln!("[nxrt-plugin-ep][E] {func}:{line_number}: {msg}");
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_logger_get_severity(
    logger: *const ort::OrtLogger,
    out: *mut ort::OrtLoggingLevel,
) -> ort::OrtStatusPtr {
    if logger.is_null() || out.is_null() {
        return status_error(
            "Logger_GetLoggingSeverityLevel: null logger or output; pass live handles",
        );
    }
    unsafe { *out = ort::ORT_LOGGING_LEVEL_WARNING };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_get_api(version: u32) -> *const ort::OrtApi {
    if version > ort::ORT_API_VERSION {
        return ptr::null();
    }
    ort_api()
}

pub(in crate::abi) fn ort_api() -> *const ort::OrtApi {
    static API: OnceLock<ort::OrtApi> = OnceLock::new();
    API.get_or_init(|| ort::OrtApi {
        CreateStatus: Some(host_create_status),
        CreateCustomOpDomain: Some(host_create_custom_op_domain),
        CustomOpDomain_Add: Some(host_custom_op_domain_add),
        ReleaseCustomOpDomain: Some(host_release_custom_op_domain),
        GetErrorCode: Some(host_get_error_code),
        GetErrorMessage: Some(host_get_error_message),
        ReleaseStatus: Some(host_release_status),
        GetEpApi: Some(host_get_ep_api),
        GetModelEditorApi: Some(host_get_model_editor_api),
        GetExperimentalFunction: Some(host_get_experimental_function),
        Logger_LogMessage: Some(host_logger_log_message),
        Logger_GetLoggingSeverityLevel: Some(host_logger_get_severity),
        CreateKeyValuePairs: Some(super::kvp::host_create_kvp),
        AddKeyValuePair: Some(super::kvp::host_add_kvp),
        GetKeyValue: Some(super::kvp::host_get_kvp),
        GetKeyValuePairs: Some(super::kvp::host_get_kvps),
        RemoveKeyValuePair: Some(super::kvp::host_remove_kvp),
        ReleaseKeyValuePairs: Some(super::kvp::host_release_kvp),
        CreateSessionOptions: Some(crate::abi::session_options::create_options),
        CloneSessionOptions: Some(crate::abi::session_options::clone_options),
        AddSessionConfigEntry: Some(crate::abi::session_options::add_entry),
        ReleaseSessionOptions: Some(crate::abi::session_options::release_options),
        HasSessionConfigEntry: Some(crate::abi::session_options::has_entry),
        GetSessionConfigEntry: Some(crate::abi::session_options::get_entry),
        GetSessionOptionsConfigEntries: Some(crate::abi::session_options::get_config_entries),
        GetExecutionProviderApi: Some(crate::abi::resources::get_api),
        GetOnnxTypeFromTypeInfo: Some(host_get_onnx_type_from_type_info),
        CastTypeInfoToTensorInfo: Some(host_cast_type_info_to_tensor_info),
        GetTensorElementType: Some(host_get_tensor_element_type),
        GetDimensionsCount: Some(host_get_dimensions_count),
        GetDimensions: Some(host_get_dimensions),
        GetSymbolicDimensions: Some(host_get_symbolic_dimensions),
        TensorTypeAndShape_HasShape: Some(host_has_shape),
        GetTensorShapeElementCount: Some(host_get_tensor_shape_element_count),
        GetTensorTypeAndShape: Some(host_get_tensor_type_and_shape),
        ReleaseTensorTypeAndShapeInfo: Some(host_release_tensor_type_and_shape_info),
        GetTensorData: Some(host_get_tensor_data),
        GetTensorSizeInBytes: Some(host_get_tensor_size_in_bytes),
        GetTensorMemoryInfo: Some(host_get_tensor_memory_info),
        CreateMemoryInfo_V2: Some(memory_info::create),
        ReleaseMemoryInfo: Some(memory_info::release),
        CompareMemoryInfo: Some(memory_info::compare),
        MemoryInfoGetDeviceMemType: Some(memory_info::info_memory_type),
        MemoryInfoGetVendorId: Some(memory_info::info_vendor),
        MemoryInfoGetDeviceType: Some(memory_info::info_kind),
        MemoryInfoGetName: Some(memory_info::info_name),
        MemoryInfoGetId: Some(memory_info::info_id),
        GetStringTensorDataLength: Some(host_string_tensor_data_length),
        GetStringTensorContent: Some(host_string_tensor_content),
        ReleaseValue: Some(host_release_value),
        OpAttr_GetTensorAttributeAsOrtValue: Some(host_tensor_attribute),
        GetTensorMutableData: Some(host_get_tensor_mutable_data),
        GetValueInfoName: Some(host_get_value_info_name),
        GetValueInfoTypeInfo: Some(host_get_value_info_type_info),
        ValueInfo_GetInitializerValue: Some(host_value_info_get_initializer_value),
        ValueInfo_GetExternalInitializerInfo: Some(host_value_info_get_external_initializer_info),
        ValueInfo_IsConstantInitializer: Some(host_value_info_is_constant_initializer),
        ValueInfo_IsRequiredGraphInput: Some(host_value_info_is_required_graph_input),
        ValueInfo_IsOptionalGraphInput: Some(host_value_info_is_optional_graph_input),
        ValueInfo_IsGraphOutput: Some(host_value_info_is_graph_output),
        ValueInfo_IsFromOuterScope: Some(host_value_info_is_from_outer_scope),
        ValueInfo_GetValueProducer: Some(host_value_info_get_value_producer),
        ValueInfo_GetValueNumConsumers: Some(host_value_info_get_value_num_consumers),
        ValueInfo_GetValueConsumers: Some(host_value_info_get_value_consumers),
        Graph_GetName: Some(host_graph_get_name),
        Graph_GetModelPath: Some(host_graph_get_model_path),
        Graph_GetOnnxIRVersion: Some(host_graph_ir_version),
        Graph_GetModelMetadata: Some(host_graph_model_metadata),
        ReleaseModelMetadata: Some(host_release_model_metadata),
        GetAllocatorWithDefaultOptions: Some(host_default_allocator),
        ModelMetadataLookupCustomMetadataMap: Some(host_model_metadata_lookup),
        Graph_GetNumOperatorSets: Some(host_graph_num_opsets),
        Graph_GetOperatorSets: Some(host_graph_opsets),
        Graph_GetNumInputs: Some(host_graph_get_num_inputs),
        Graph_GetInputs: Some(host_graph_get_inputs),
        Graph_GetNumOutputs: Some(host_graph_get_num_outputs),
        Graph_GetOutputs: Some(host_graph_get_outputs),
        Graph_GetNumInitializers: Some(host_graph_get_num_initializers),
        Graph_GetInitializers: Some(host_graph_get_initializers),
        Graph_GetNumNodes: Some(host_graph_get_num_nodes),
        Graph_GetNodes: Some(host_graph_get_nodes),
        Graph_GetParentNode: Some(host_graph_get_parent_node),
        Node_GetId: Some(host_node_get_id),
        Node_GetName: Some(host_node_get_name),
        Node_GetOperatorType: Some(host_node_get_operator_type),
        Node_GetDomain: Some(host_node_get_domain),
        Node_GetSinceVersion: Some(host_node_get_since_version),
        Node_GetEpName: Some(host_node_get_ep_name),
        Node_GetNumInputs: Some(host_node_get_num_inputs),
        Node_GetInputs: Some(host_node_get_inputs),
        Node_GetNumImplicitInputs: Some(host_node_get_num_implicit_inputs),
        Node_GetImplicitInputs: Some(host_node_get_implicit_inputs),
        Node_GetNumOutputs: Some(host_node_get_num_outputs),
        Node_GetOutputs: Some(host_node_get_outputs),
        Node_GetNumAttributes: Some(host_node_get_num_attributes),
        Node_GetAttributes: Some(host_node_get_attributes),
        Node_GetAttributeByName: Some(host_node_get_attribute_by_name),
        CreateOpAttr: Some(host_create_op_attr),
        ReleaseOpAttr: Some(host_release_op_attr),
        ReleaseNode: Some(host_release_node),
        OpAttr_GetType: Some(host_op_attr_get_type),
        OpAttr_GetName: Some(host_op_attr_get_name),
        ReadOpAttr: Some(host_read_op_attr),
        Node_GetNumSubgraphs: Some(host_node_get_num_subgraphs),
        Node_GetSubgraphs: Some(host_node_get_subgraphs),
        KernelContext_GetInput: Some(host_kernel_context_get_input),
        KernelContext_GetScratchBuffer: Some(host_kernel_context_get_scratch_buffer),
        KernelContext_GetOutput: Some(host_kernel_context_get_output),
        KernelContext_GetInputCount: Some(host_kernel_context_input_count),
        KernelContext_GetOutputCount: Some(host_kernel_context_output_count),
        KernelContext_GetGPUComputeStream: Some(host_kernel_context_gpu_stream),
        KernelContext_GetSyncStream: Some(host_kernel_context_sync_stream),
        KernelContext_GetLogger: Some(host_kernel_context_get_logger),
        SyncStream_GetHandle: Some(host_sync_stream_handle),
        HardwareDevice_Type: Some(crate::abi::device::hardware_type),
        HardwareDevice_VendorId: Some(crate::abi::device::hardware_vendor),
        HardwareDevice_DeviceId: Some(crate::abi::device::hardware_id),
        HardwareDevice_Metadata: Some(crate::abi::device::hardware_metadata),
        ..Default::default()
    })
}

pub(super) fn ort_ep_api() -> *const ort::OrtEpApi {
    static EP_API: OnceLock<ort::OrtEpApi> = OnceLock::new();
    EP_API.get_or_init(|| ort::OrtEpApi {
        CreateEpDevice: Some(crate::abi::device::create_ep_device),
        ReleaseEpDevice: Some(crate::abi::device::release_ep_device),
        CreateHardwareDevice: Some(crate::abi::device::create_hardware_device),
        ReleaseHardwareDevice: Some(crate::abi::device::release_hardware_device),
        EpDevice_AddAllocatorInfo: Some(crate::abi::device::add_allocator_info),
        NodeComputeContext_NodeName: Some(host_node_compute_context_name),
        EpGraphSupportInfo_AddNodesToFuse: Some(host_ep_graph_support_info_add_nodes_to_fuse),
        EpGraphSupportInfo_AddSingleNode: Some(host_ep_graph_support_info_add_single_node),
        GetEnvConfigEntries: Some(super::kvp::host_get_env_config_entries),
        SessionOptionsGetEpContextConfig: Some(host_session_options_get_ep_context_config),
        ReleaseEpContextConfig: Some(host_release_ep_context_config),
        EpContextConfigGetEpContextDataReadFunc: Some(host_ep_context_config_get_read_func),
        EpContextConfigGetEpContextDataWriteFunc: Some(host_ep_context_config_get_write_func),
        MemoryInfo_GetMemoryDevice: Some(memory_info::device_from_info),
        Value_GetMemoryDevice: Some(host_value_get_memory_device),
        MemoryDevice_AreEqual: Some(memory_info::devices_equal),
        MemoryDevice_GetDeviceType: Some(memory_info::kind),
        MemoryDevice_GetMemoryType: Some(memory_info::memory_type),
        MemoryDevice_GetVendorId: Some(memory_info::vendor),
        MemoryDevice_GetDeviceId: Some(memory_info::device_id),
        ..Default::default()
    })
}

pub(super) fn ort_model_editor_api() -> *const ort::OrtModelEditorApi {
    static MODEL_EDITOR_API: OnceLock<ort::OrtModelEditorApi> = OnceLock::new();
    MODEL_EDITOR_API.get_or_init(|| ort::OrtModelEditorApi {
        CreateNode: Some(host_model_editor_create_node),
        ..Default::default()
    })
}

pub(super) unsafe extern "C" fn host_get_model_editor_api() -> *const ort::OrtModelEditorApi {
    ort_model_editor_api()
}

pub(super) unsafe extern "C" fn host_get_experimental_function(
    _name: *const c_char,
) -> ort::OrtExperimentalFnPtr {
    None
}

pub(super) unsafe extern "C" fn host_session_options_get_ep_context_config(
    session_options: *const ort::OrtSessionOptions,
    config: *mut *mut ort::OrtEpContextConfig,
) -> ort::OrtStatusPtr {
    if session_options.is_null() || config.is_null() {
        return status_error("SessionOptionsGetEpContextConfig: null session_options or config");
    }
    static EMPTY_CONFIG: u8 = 0;
    unsafe { *config = ptr::from_ref(&EMPTY_CONFIG).cast_mut().cast() };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_release_ep_context_config(
    _config: *mut ort::OrtEpContextConfig,
) {
}

pub(super) unsafe extern "C" fn host_ep_context_config_get_read_func(
    config: *const ort::OrtEpContextConfig,
    read_func: *mut ort::OrtReadNamedBufferFunc,
    state: *mut *mut c_void,
) -> ort::OrtStatusPtr {
    if config.is_null() || read_func.is_null() || state.is_null() {
        return status_error("EpContextConfigGetEpContextDataReadFunc: null argument");
    }
    unsafe {
        *read_func = None;
        *state = ptr::null_mut();
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_ep_context_config_get_write_func(
    config: *const ort::OrtEpContextConfig,
    write_func: *mut ort::OrtWriteNamedBufferFunc,
    state: *mut *mut c_void,
) -> ort::OrtStatusPtr {
    if config.is_null() || write_func.is_null() || state.is_null() {
        return status_error("EpContextConfigGetEpContextDataWriteFunc: null argument");
    }
    unsafe {
        *write_func = None;
        *state = ptr::null_mut();
    }
    ptr::null_mut()
}

// ORT's default allocator here serves small ABI metadata strings only.
// Inference scratch continues through the configured, funded HostScratch seam.
// A size header avoids an unbounded pointer registry and keeps Alloc/Free paired.
pub(super) const ABI_ALLOC_ALIGNMENT: usize = 16;
const ABI_ALLOC_HEADER: usize = 16;
pub(super) unsafe extern "C" fn metadata_alloc(
    _: *mut ort::OrtAllocator,
    bytes: usize,
) -> *mut c_void {
    let Some(size) = bytes.max(1).checked_add(ABI_ALLOC_HEADER) else {
        return ptr::null_mut();
    };
    let Ok(layout) = std::alloc::Layout::from_size_align(size, ABI_ALLOC_ALIGNMENT) else {
        return ptr::null_mut();
    };
    // SAFETY: nonzero, addressable layout; the header and payload fit this allocation.
    unsafe {
        let memory = std::alloc::alloc(layout);
        if memory.is_null() {
            return ptr::null_mut();
        }
        memory.cast::<usize>().write(size);
        memory.add(ABI_ALLOC_HEADER).cast()
    }
}
pub(super) unsafe extern "C" fn metadata_free(_: *mut ort::OrtAllocator, memory: *mut c_void) {
    if memory.is_null() {
        return;
    }
    // SAFETY: the allocator ABI requires a live pointer from metadata_alloc.
    unsafe {
        let base = memory.cast::<u8>().sub(ABI_ALLOC_HEADER);
        let size = base.cast::<usize>().read();
        let layout = std::alloc::Layout::from_size_align_unchecked(size, ABI_ALLOC_ALIGNMENT);
        std::alloc::dealloc(base, layout);
    }
}
pub(super) unsafe extern "C" fn metadata_allocator_info(
    _: *const ort::OrtAllocator,
) -> *const ort::OrtMemoryInfo {
    host_cpu_memory_info()
}
pub(super) unsafe extern "C" fn host_default_allocator(
    out: *mut *mut ort::OrtAllocator,
) -> ort::OrtStatusPtr {
    if out.is_null() {
        return status_error(
            "GetAllocatorWithDefaultOptions: null output; supply allocator output storage",
        );
    }
    static ALLOCATOR: OnceLock<ort::OrtAllocator> = OnceLock::new();
    let allocator = ALLOCATOR.get_or_init(|| ort::OrtAllocator {
        version: ort::ORT_API_VERSION,
        Alloc: Some(metadata_alloc),
        Free: Some(metadata_free),
        Info: Some(metadata_allocator_info),
        Reserve: Some(metadata_alloc),
        ..Default::default()
    });
    // SAFETY: static callback table remains live; plugins must not mutate it.
    unsafe { *out = (allocator as *const ort::OrtAllocator).cast_mut() };
    ptr::null_mut()
}
pub(super) struct HostModelMetadata(Arc<[nxrt_ir::onnx::StringStringEntryProto]>);
pub(super) unsafe extern "C" fn host_graph_model_metadata(
    graph: *const ort::OrtGraph,
    out: *mut *mut ort::OrtModelMetadata,
) -> ort::OrtStatusPtr {
    if graph.is_null() || out.is_null() {
        return status_error(
            "Graph_GetModelMetadata: null graph/output; supply a live graph and metadata output",
        );
    }
    // SAFETY: graph belongs to this Host projection; the Arc makes the returned
    // metadata independent of graph teardown, as required by the release ABI.
    unsafe {
        *out = Box::into_raw(Box::new(HostModelMetadata(
            graph_from_ptr(graph).model_metadata.clone(),
        )))
        .cast()
    };
    ptr::null_mut()
}
pub(super) unsafe extern "C" fn host_release_model_metadata(metadata: *mut ort::OrtModelMetadata) {
    if !metadata.is_null() {
        // SAFETY: paired with this host's Graph_GetModelMetadata allocation.
        unsafe { drop(Box::from_raw(metadata.cast::<HostModelMetadata>())) };
    }
}
pub(super) unsafe extern "C" fn host_model_metadata_lookup(
    metadata: *const ort::OrtModelMetadata,
    allocator: *mut ort::OrtAllocator,
    key: *const c_char,
    out: *mut *mut c_char,
) -> ort::OrtStatusPtr {
    if metadata.is_null() || allocator.is_null() || key.is_null() || out.is_null() {
        return status_error(
            "ModelMetadataLookupCustomMetadataMap: null metadata, allocator, key or output; supply live ABI handles",
        );
    }
    // SAFETY: all handles are borrowed for this call; the caller owns the output
    // using the allocator it supplied. Missing keys are represented by null.
    unsafe {
        *out = ptr::null_mut();
        let key = CStr::from_ptr(key).to_bytes();
        let properties = &(*metadata.cast::<HostModelMetadata>()).0;
        let mut matches = properties
            .iter()
            .filter(|entry| entry.key.as_bytes() == key);
        let Some(property) = matches.next() else {
            return ptr::null_mut();
        };
        if matches.next().is_some() {
            return status_error(
                "ModelMetadataLookupCustomMetadataMap: duplicate custom metadata key; provide unique model metadata keys",
            );
        }
        let value = match CString::new(property.value.as_str()) {
            Ok(value) => value,
            Err(_) => {
                return status_error(
                    "ModelMetadataLookupCustomMetadataMap: custom metadata value contains NUL and cannot be returned as a C string; use a NUL-free value",
                );
            }
        };
        let Some(allocate) = (*allocator).Alloc else {
            return status_error(
                "ModelMetadataLookupCustomMetadataMap: allocator has no Alloc callback; supply a valid allocator",
            );
        };
        let destination = allocate(allocator, value.as_bytes_with_nul().len()).cast::<c_char>();
        if destination.is_null() {
            return status_error(
                "ModelMetadataLookupCustomMetadataMap: allocator declined metadata string storage; free memory or provide a working allocator",
            );
        }
        ptr::copy_nonoverlapping(value.as_ptr(), destination, value.as_bytes_with_nul().len());
        *out = destination;
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_get_ep_api() -> *const ort::OrtEpApi {
    ort_ep_api()
}

// The native bridge owns registration metadata, not ORT schema execution.
// Operators are borrowed from the factory's image until it releases the domain.
pub(super) struct HostCustomOpDomain {
    name: CString,
    operators: Vec<*const ort::OrtCustomOp>,
}

pub(super) unsafe extern "C" fn host_create_custom_op_domain(
    name: *const std::ffi::c_char,
    out: *mut *mut ort::OrtCustomOpDomain,
) -> ort::OrtStatusPtr {
    if out.is_null() {
        return status_error("CreateCustomOpDomain: supply a writable output pointer");
    }
    unsafe { out.write(ptr::null_mut()) };
    if name.is_null() {
        return status_error("CreateCustomOpDomain: supply a NUL-terminated domain name");
    }
    let domain = HostCustomOpDomain {
        name: unsafe { CStr::from_ptr(name) }.to_owned(),
        operators: Vec::new(),
    };
    unsafe { out.write(Box::into_raw(Box::new(domain)).cast()) };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_custom_op_domain_add(
    domain: *mut ort::OrtCustomOpDomain,
    op: *const ort::OrtCustomOp,
) -> ort::OrtStatusPtr {
    let Some(domain) = (unsafe { domain.cast::<HostCustomOpDomain>().as_mut() }) else {
        return status_error("CustomOpDomain_Add: supply a live domain from CreateCustomOpDomain");
    };
    if op.is_null() || domain.operators.contains(&op) {
        return status_error(&format!(
            "CustomOpDomain_Add: domain {:?} requires a non-null operator that has not already been registered",
            domain.name
        ));
    }
    domain.operators.push(op);
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_release_custom_op_domain(domain: *mut ort::OrtCustomOpDomain) {
    if !domain.is_null() {
        drop(unsafe { Box::from_raw(domain.cast::<HostCustomOpDomain>()) });
    }
}

pub(in crate::abi) unsafe extern "C" fn host_create_status(
    code: ort::OrtErrorCode,
    msg: *const c_char,
) -> *mut ort::OrtStatus {
    let msg = if msg.is_null() {
        c"native ORT plugin host error".to_owned()
    } else {
        // SAFETY: ORT ABI requires status messages to be null-terminated strings.
        unsafe { CStr::from_ptr(msg).to_owned() }
    };
    Box::into_raw(Box::new(HostStatus { code, msg })).cast::<ort::OrtStatus>()
}

pub(super) unsafe extern "C" fn host_get_error_code(
    input: *const ort::OrtStatus,
) -> ort::OrtErrorCode {
    if input.is_null() {
        return ort::ORT_INVALID_ARGUMENT;
    }
    // SAFETY: this host's live status handles are Box<HostStatus>, read-only here.
    unsafe { (*input.cast::<HostStatus>()).code }
}
pub(super) unsafe extern "C" fn host_get_error_message(
    input: *const ort::OrtStatus,
) -> *const c_char {
    if input.is_null() {
        return c"status pointer is null; pass a live status before release".as_ptr();
    }
    // SAFETY: the borrowed message lives until ReleaseStatus consumes this handle.
    unsafe { (*input.cast::<HostStatus>()).msg.as_ptr() }
}

pub(super) unsafe extern "C" fn host_release_status(input: *mut ort::OrtStatus) {
    release_status(input);
}

pub(in crate::abi) fn release_status(input: *mut ort::OrtStatus) {
    if !input.is_null() {
        // SAFETY: Status pointers returned by this host come from Box<HostStatus>.
        unsafe { drop(Box::from_raw(input.cast::<HostStatus>())) };
    }
}

pub(in crate::abi) fn status_error(message: &str) -> *mut ort::OrtStatus {
    status_with_code(ort::ORT_FAIL, message)
}

fn status_with_code(code: ort::OrtErrorCode, message: &str) -> *mut ort::OrtStatus {
    let sanitized = message.replace('\0', "\\0");
    let c = CString::new(sanitized).expect("sanitized status has no NUL");
    Box::into_raw(Box::new(HostStatus { code, msg: c })).cast::<ort::OrtStatus>()
}

/// Translate a status from executing a fused subgraph.
///
/// Separate from [`check_status`] because the remedies are different: a load
/// or compile failure points at plugin compatibility, while a failure here
/// means a subgraph the plugin already accepted did not run.
pub(in crate::abi) fn check_compute_status(
    path: &Path,
    fusion_index: usize,
    status: *mut ort::OrtStatus,
) -> Result<()> {
    if status.is_null() {
        return Ok(());
    }
    // SAFETY: Plugin statuses in this bridge are created by our CreateStatus callback.
    let boxed = unsafe { Box::from_raw(status.cast::<HostStatus>()) };
    #[allow(
        clippy::unnecessary_cast,
        reason = "OrtErrorCode is u32 on Unix and i32 on Windows MSVC"
    )]
    let code = boxed.code as u32;
    Err(EpError::PluginExecutionFailed {
        path: path.to_path_buf(),
        fusion_index,
        code,
        message: boxed.msg.to_string_lossy().into_owned(),
    })
}

pub(in crate::abi) fn check_status(
    path: &Path,
    action: &str,
    status: *mut ort::OrtStatus,
) -> Result<()> {
    if status.is_null() {
        return Ok(());
    }
    // SAFETY: Plugin statuses in this bridge are created by our CreateStatus callback.
    let boxed = unsafe { Box::from_raw(status.cast::<HostStatus>()) };
    Err(EpError::EpLoadFailed {
        path: path.to_path_buf(),
        reason: format!(
            "{action} failed with ORT error code {}: {}; fix by checking plugin compatibility, ORT_API_VERSION {}, and the model graph metadata",
            boxed.code,
            boxed.msg.to_string_lossy(),
            ort::ORT_API_VERSION
        ),
    })
}

pub(super) unsafe extern "C" fn host_get_onnx_type_from_type_info(
    type_info: *const ort::OrtTypeInfo,
    out: *mut ort::ONNXType,
) -> ort::OrtStatusPtr {
    if type_info.is_null() || out.is_null() {
        return status_error(
            "GetOnnxTypeFromTypeInfo failed: out pointer was null; fix the plugin to pass a valid output pointer",
        );
    }
    // SAFETY: out is checked non-null and points to caller storage.
    unsafe {
        *out = type_info_from_ptr(type_info).kind;
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_cast_type_info_to_tensor_info(
    type_info: *const ort::OrtTypeInfo,
    out: *mut *const ort::OrtTensorTypeAndShapeInfo,
) -> ort::OrtStatusPtr {
    if type_info.is_null() || out.is_null() {
        return status_error(
            "CastTypeInfoToTensorInfo failed: null input/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    let host = type_info_from_ptr(type_info);
    // SAFETY: out is checked non-null and the returned pointer borrows type_info.
    unsafe {
        *out = if host.kind == ort::ONNX_TYPE_TENSOR {
            (&host.tensor as *const HostTensorTypeAndShapeInfo)
                .cast::<ort::OrtTensorTypeAndShapeInfo>()
        } else {
            ptr::null()
        };
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_get_tensor_element_type(
    info: *const ort::OrtTensorTypeAndShapeInfo,
    out: *mut ort::ONNXTensorElementDataType,
) -> ort::OrtStatusPtr {
    if info.is_null() || out.is_null() {
        return status_error(
            "GetTensorElementType failed: null tensor-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = tensor_info_from_ptr(info).dtype;
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_has_shape(
    info: *const ort::OrtTensorTypeAndShapeInfo,
) -> bool {
    !info.is_null() && tensor_info_from_ptr(info).dims.is_some()
}
pub(super) unsafe extern "C" fn host_get_symbolic_dimensions(
    info: *const ort::OrtTensorTypeAndShapeInfo,
    out: *mut *const c_char,
    count: usize,
) -> ort::OrtStatusPtr {
    if info.is_null() {
        return status_error(
            "GetSymbolicDimensions: null tensor descriptor; pass live type metadata",
        );
    }
    let info = tensor_info_from_ptr(info);
    let Some(dims) = &info.dims else {
        return status_error(
            "GetSymbolicDimensions: rank is unknown; query TensorTypeAndShape_HasShape first",
        );
    };
    if count < dims.len() || (!dims.is_empty() && out.is_null()) {
        return status_error(
            "GetSymbolicDimensions: output buffer is null or too small; allocate GetDimensionsCount entries",
        );
    }
    for index in 0..dims.len() {
        unsafe {
            *out.add(index) = info
                .symbols
                .get(index)
                .map_or(c"".as_ptr(), |name| name.as_ptr());
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_get_dimensions_count(
    info: *const ort::OrtTensorTypeAndShapeInfo,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if info.is_null() || out.is_null() {
        return status_error(
            "GetDimensionsCount failed: null tensor-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = tensor_info_from_ptr(info)
            .dims
            .as_ref()
            .map_or(0, |dims| dims.len());
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_get_dimensions(
    info: *const ort::OrtTensorTypeAndShapeInfo,
    dim_values: *mut i64,
    dim_values_length: usize,
) -> ort::OrtStatusPtr {
    if info.is_null() {
        return status_error(
            "GetDimensions failed: tensor-info pointer was null; fix the plugin to pass valid ORT pointers",
        );
    }
    let Some(dims) = &tensor_info_from_ptr(info).dims else {
        return status_error(
            "GetDimensions: tensor rank is unknown; query TensorTypeAndShape_HasShape before reading dimensions",
        );
    };
    if dim_values_length < dims.len() {
        return status_error(
            "GetDimensions failed: output buffer is smaller than rank; fix by allocating GetDimensionsCount entries",
        );
    }
    if !dims.is_empty() && dim_values.is_null() {
        return status_error(
            "GetDimensions failed: output buffer was null for non-scalar tensor; fix the plugin buffer allocation",
        );
    }
    // SAFETY: buffer length was validated against dims.len().
    unsafe {
        if !dims.is_empty() {
            ptr::copy_nonoverlapping(dims.as_ptr(), dim_values, dims.len());
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_get_tensor_shape_element_count(
    info: *const ort::OrtTensorTypeAndShapeInfo,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if info.is_null() || out.is_null() {
        return status_error(
            "GetTensorShapeElementCount failed: null tensor-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    let mut count = 1usize;
    let Some(dims) = &tensor_info_from_ptr(info).dims else {
        return status_error(
            "GetTensorShapeElementCount: tensor rank is unknown; provide concrete shape metadata before requesting a size",
        );
    };
    for &dim in dims.iter() {
        if dim < 0 {
            return status_error(
                "GetTensorShapeElementCount failed: symbolic dimension has no concrete element count; fix by avoiding constant reads of symbolic tensors",
            );
        }
        count = match count.checked_mul(dim as usize) {
            Some(c) => c,
            None => {
                return status_error(
                    "GetTensorShapeElementCount failed: shape product overflowed usize; fix the model shape metadata",
                );
            }
        };
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = count;
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_get_tensor_type_and_shape(
    value: *const ort::OrtValue,
    out: *mut *mut ort::OrtTensorTypeAndShapeInfo,
) -> ort::OrtStatusPtr {
    if value.is_null() || out.is_null() {
        return status_error(
            "GetTensorTypeAndShape failed: null value/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    let cloned = Box::new(HostTensorTypeAndShapeInfo {
        dtype: ort_value_from_ptr(value).tensor.dtype,
        dims: ort_value_from_ptr(value).tensor.dims.clone(),
        symbols: ort_value_from_ptr(value).tensor.symbols.clone(),
    });
    // SAFETY: out is checked non-null and receives owned allocation released by ReleaseTensorTypeAndShapeInfo.
    unsafe {
        *out = Box::into_raw(cloned).cast::<ort::OrtTensorTypeAndShapeInfo>();
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_release_tensor_type_and_shape_info(
    input: *mut ort::OrtTensorTypeAndShapeInfo,
) {
    if !input.is_null() {
        // SAFETY: This release function is for allocations from GetTensorTypeAndShape.
        unsafe { drop(Box::from_raw(input.cast::<HostTensorTypeAndShapeInfo>())) };
    }
}

pub(super) unsafe extern "C" fn host_value_get_memory_device(
    value: *const ort::OrtValue,
) -> *const ort::OrtMemoryDevice {
    if value.is_null() {
        ptr::null()
    } else {
        ort_value_from_ptr(value).memory_info().cast()
    }
}

pub(super) unsafe extern "C" fn host_get_tensor_memory_info(
    value: *const ort::OrtValue,
    out: *mut *const ort::OrtMemoryInfo,
) -> ort::OrtStatusPtr {
    if value.is_null() || out.is_null() {
        return status_error("GetTensorMemoryInfo: null value/output; pass live tensor storage");
    }
    unsafe {
        *out = ort_value_from_ptr(value).memory_info();
    }
    ptr::null_mut()
}
pub(super) unsafe extern "C" fn host_kernel_context_get_scratch_buffer(
    context: *const ort::OrtKernelContext,
    info: *const ort::OrtMemoryInfo,
    bytes: usize,
    out: *mut *mut c_void,
) -> ort::OrtStatusPtr {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !out.is_null() {
            unsafe {
                *out = ptr::null_mut();
            }
        }
        if context.is_null() || out.is_null() || info.is_null() {
            return status_error(
                "KernelContext_GetScratchBuffer: supply live context, memory descriptor, and output pointers",
            );
        }
        let context = unsafe { &*context.cast::<HostKernelContext>() };
        if let Some(scratch) = &context.device_scratch {
            let Ok(mut scratch) = scratch.try_borrow_mut() else {
                return status_error(
                    "KernelContext_GetScratchBuffer: device scratch allocation is already active; do not reenter this callback",
                );
            };
            return match scratch.allocate(info, bytes) {
                Ok(pointer) => {
                    unsafe { *out = pointer };
                    ptr::null_mut()
                }
                Err(error) => status_error(&format!("KernelContext_GetScratchBuffer: {error}")),
            };
        }
        if info != host_cpu_memory_info() {
            return status_error(
                "KernelContext_GetScratchBuffer: invalid context/output or foreign memory device; supply this Host bridge's CPU memory-info handle and live callback pointers",
            );
        }
        let Some(scratch) = &context.scratch else {
            return status_error(
                "KernelContext_GetScratchBuffer: no configured Host workspace source; compile the plugin with this session's Host execution provider",
            );
        };
        let mut scratch = match scratch.lock() {
            Ok(scratch) => scratch,
            Err(_) => {
                return status_error(
                    "KernelContext_GetScratchBuffer: scratch ownership lock was poisoned; recreate this plugin execution plan",
                );
            }
        };
        match scratch.allocate(bytes) {
            Ok(ptr) => {
                unsafe {
                    *out = ptr;
                }
                ptr::null_mut()
            }
            Err(error) => status_error(&format!("KernelContext_GetScratchBuffer: {error}")),
        }
    }));
    result.unwrap_or_else(|_| status_error("KernelContext_GetScratchBuffer: Host scratch callback panicked; recreate the plugin execution plan and inspect its workspace provider"))
}

pub(super) unsafe extern "C" fn host_tensor_attribute(
    attribute: *const ort::OrtOpAttr,
    out: *mut *mut ort::OrtValue,
) -> ort::OrtStatusPtr {
    if attribute.is_null() || out.is_null() {
        return status_error(
            "OpAttr_GetTensorAttributeAsOrtValue: null attribute/output; pass live storage",
        );
    }
    unsafe {
        *out = ptr::null_mut();
    }
    let Attribute::Tensor(tensor) = &attr_from_ptr(attribute).attr else {
        return status_error(
            "OpAttr_GetTensorAttributeAsOrtValue: attribute is not a TENSOR; query its type first",
        );
    };
    let Some(bytes) = tensor.checked_expected_bytes() else {
        return status_error(
            "tensor attribute dimensions or byte length overflow; reduce tensor dimensions",
        );
    };
    let dims = match tensor
        .dims
        .iter()
        .map(|&dim| i64::try_from(dim))
        .collect::<std::result::Result<Vec<_>, _>>()
    {
        Ok(dims) => dims,
        Err(_) => {
            return status_error("tensor attribute dimension exceeds i64; reduce its dimensions");
        }
    };
    let storage = if tensor.dtype == DataType::String {
        if tensor.checked_numel() != Some(tensor.strings.len()) {
            return status_error(
                "tensor attribute string count does not match its shape; supply one string per element",
            );
        }
        HostOrtValueStorage::Strings(tensor.strings.to_vec())
    } else {
        if tensor.dtype == DataType::Undefined || bytes != tensor.data.len() {
            return status_error(
                "tensor attribute dtype/shape does not match its byte payload; correct the tensor data",
            );
        }
        HostOrtValueStorage::Owned(tensor.data.to_vec())
    };
    let value = Box::new(HostOrtValue {
        tensor: HostTensorTypeAndShapeInfo {
            dtype: dtype_to_ort(tensor.dtype),
            dims: Some(HostDims::from_slice(&dims)),
            symbols: Vec::new(),
        },
        storage,
    });
    unsafe {
        *out = Box::into_raw(value).cast();
    }
    ptr::null_mut()
}
pub(super) unsafe extern "C" fn host_release_value(value: *mut ort::OrtValue) {
    if !value.is_null() {
        unsafe {
            drop(Box::from_raw(value.cast::<HostOrtValue>()));
        }
    }
}
pub(super) unsafe extern "C" fn host_string_tensor_data_length(
    value: *const ort::OrtValue,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if value.is_null() || out.is_null() {
        return status_error(
            "GetStringTensorDataLength: null value/output; pass live string tensor storage",
        );
    }
    let HostOrtValueStorage::Strings(strings) = &ort_value_from_ptr(value).storage else {
        return status_error("GetStringTensorDataLength requires a string tensor; query its dtype");
    };
    let Some(length) = strings
        .iter()
        .try_fold(0usize, |length, value| length.checked_add(value.len()))
    else {
        return status_error("string tensor byte length overflows usize; reduce its payload");
    };
    unsafe {
        *out = length;
    }
    ptr::null_mut()
}
pub(super) unsafe extern "C" fn host_string_tensor_content(
    value: *const ort::OrtValue,
    data: *mut c_void,
    bytes: usize,
    offsets: *mut usize,
    count: usize,
) -> ort::OrtStatusPtr {
    if value.is_null() {
        return status_error("GetStringTensorContent: null tensor; pass a live string tensor");
    }
    let HostOrtValueStorage::Strings(strings) = &ort_value_from_ptr(value).storage else {
        return status_error("GetStringTensorContent requires a string tensor; query its dtype");
    };
    let Some(required) = strings
        .iter()
        .try_fold(0usize, |length, value| length.checked_add(value.len()))
    else {
        return status_error("string tensor byte length overflows usize; reduce its payload");
    };
    if bytes < required
        || count < strings.len()
        || (required > 0 && data.is_null())
        || (!strings.is_empty() && offsets.is_null())
    {
        return status_error(
            "GetStringTensorContent: output buffers are null or too small; query byte and element counts and allocate both buffers",
        );
    }
    let mut offset = 0;
    for (index, string) in strings.iter().enumerate() {
        unsafe {
            *offsets.add(index) = offset;
            if !string.is_empty() {
                ptr::copy_nonoverlapping(
                    string.as_ptr(),
                    data.cast::<u8>().add(offset),
                    string.len(),
                );
            }
        }
        offset += string.len();
    }
    ptr::null_mut()
}

/// Standard ORT 1.23+ storage query: return this value's actual byte view,
/// including packed storage, never inferred shape bytes or owner capacity.
pub(super) unsafe extern "C" fn host_get_tensor_size_in_bytes(
    value: *const ort::OrtValue,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            return status_error(
                "GetTensorSizeInBytes failed: output pointer is null; pass writable size storage",
            );
        }
        // SAFETY: the standard C API requires a valid writable output pointer.
        unsafe { *out = 0 };
        if value.is_null() {
            return status_error(
                "GetTensorSizeInBytes failed: tensor value is null; pass a live Host OrtValue",
            );
        }
        // SAFETY: the caller supplies a live value created by this host API.
        let value = ort_value_from_ptr(value);
        if matches!(&value.storage, HostOrtValueStorage::Strings(_)) {
            return status_error(
                "GetTensorSizeInBytes does not support string tensors; use GetStringTensorDataLength and GetStringTensorContent",
            );
        }
        let bytes = value.byte_len();
        // SAFETY: out was checked and references caller-owned size storage.
        unsafe { *out = bytes };
        ptr::null_mut()
    })) {
        Ok(status) => status,
        Err(_) => status_error(
            "GetTensorSizeInBytes failed: tensor storage query panicked; recreate the provider plan and inspect its retained storage owner",
        ),
    }
}

pub(super) unsafe extern "C" fn host_get_tensor_data(
    value: *const ort::OrtValue,
    out: *mut *const c_void,
) -> ort::OrtStatusPtr {
    if value.is_null() || out.is_null() {
        return status_error(
            "GetTensorData failed: null value/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    if matches!(
        ort_value_from_ptr(value).storage,
        HostOrtValueStorage::Strings(_)
    ) {
        return status_error("GetTensorData: string tensors require GetStringTensorContent");
    }
    // SAFETY: out is checked non-null and data lives as long as the HostOrtValue.
    unsafe {
        *out = ort_value_from_ptr(value).data_ptr();
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_get_tensor_mutable_data(
    value: *mut ort::OrtValue,
    out: *mut *mut c_void,
) -> ort::OrtStatusPtr {
    if value.is_null() || out.is_null() {
        return status_error(
            "GetTensorMutableData failed: null value/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // Reject shared read-only inputs before
    // ever forming &mut HostOrtValue; other readers may be on another thread.
    unsafe {
        *out = ptr::null_mut();
    }
    if matches!(
        &ort_value_from_ptr(value).storage,
        HostOrtValueStorage::Retained(_)
            | HostOrtValueStorage::Strings(_)
            | HostOrtValueStorage::Resident(_)
            | HostOrtValueStorage::ExternalDevice { .. }
    ) {
        return status_error(
            "GetTensorMutableData failed: read-only tensor storage has no mutable pointer; read it with GetTensorData or GetStringTensorContent",
        );
    }
    let data = ort_value_from_mut_ptr(value).data_mut_ptr();
    if data.is_null() {
        // Reporting success while handing back null would invite the caller to
        // dereference it: a null status means the out-pointer is usable. This
        // is reached for an initializer served straight from the mapped weight
        // file, which has no writable storage to offer.
        return status_error(
            "GetTensorMutableData failed: this tensor is a read-only initializer backed by the \
             model's weight file, so it has no mutable storage; fix by reading it with \
             GetTensorData instead of asking for a mutable pointer",
        );
    }
    // SAFETY: `out` is non-null, checked above.
    unsafe {
        *out = data;
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_get_value_info_name(
    value_info: *const ort::OrtValueInfo,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || out.is_null() {
        return status_error(
            "GetValueInfoName failed: null value-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null and name is owned by HostValueInfo.
    unsafe {
        *out = value_from_ptr(value_info).name.as_ptr();
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_get_value_info_type_info(
    value_info: *const ort::OrtValueInfo,
    type_info: *mut *const ort::OrtTypeInfo,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || type_info.is_null() {
        return status_error(
            "GetValueInfoTypeInfo failed: null value-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    let value = value_from_ptr(value_info);
    // SAFETY: out is checked non-null and returned pointer borrows HostValueInfo.
    unsafe {
        *type_info = (&value.type_info as *const HostTypeInfo).cast::<ort::OrtTypeInfo>();
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_value_info_get_initializer_value(
    value_info: *const ort::OrtValueInfo,
    value: *mut *const ort::OrtValue,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || value.is_null() {
        return status_error(
            "ValueInfo_GetInitializerValue failed: null value-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    unsafe { *value = ptr::null() };
    let info = value_from_ptr(value_info);
    let init = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| info.initializer())) {
        Ok(Ok(init)) => init.map_or(ptr::null(), |owner| owner.as_ort_value()),
        Ok(Err(reason)) => {
            return status_error(&format!("ValueInfo_GetInitializerValue failed: {reason}"));
        }
        Err(_) => {
            return status_error(&format!(
                "ValueInfo_GetInitializerValue failed: initializer resolver panicked for {}; check the model loader and retained initializer backing",
                info.name.to_string_lossy()
            ));
        }
    };
    // SAFETY: out is checked non-null and returned pointer borrows HostValueInfo.
    unsafe {
        *value = init;
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_value_info_is_constant_initializer(
    value_info: *const ort::OrtValueInfo,
    out: *mut bool,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || out.is_null() {
        return status_error(
            "ValueInfo_IsConstantInitializer failed: null value-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = value_from_ptr(value_info).is_constant_initializer;
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_value_info_get_value_producer(
    value_info: *const ort::OrtValueInfo,
    producer: *mut *const ort::OrtNode,
    producer_output_index: *mut usize,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || producer.is_null() {
        return status_error(
            "ValueInfo_GetValueProducer failed: null value-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    let value = value_from_ptr(value_info);
    // SAFETY: output pointers are checked or optional.
    unsafe {
        *producer = value.producer.unwrap_or(ptr::null());
        if !producer_output_index.is_null() {
            *producer_output_index = value.producer_output_index;
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_value_info_get_external_initializer_info(
    value_info: *const ort::OrtValueInfo,
    info: *mut *mut ort::OrtExternalInitializerInfo,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || info.is_null() {
        return status_error(
            "ValueInfo_GetExternalInitializerInfo: null value-info or output pointer",
        );
    }
    unsafe { *info = ptr::null_mut() };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_value_info_is_required_graph_input(
    value_info: *const ort::OrtValueInfo,
    out: *mut bool,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || out.is_null() {
        return status_error("ValueInfo_IsRequiredGraphInput: null value-info or output pointer");
    }
    let v = value_from_ptr(value_info);
    unsafe { *out = v.is_graph_input && v.initializer.is_none() };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_value_info_is_optional_graph_input(
    value_info: *const ort::OrtValueInfo,
    out: *mut bool,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || out.is_null() {
        return status_error("ValueInfo_IsOptionalGraphInput: null value-info or output pointer");
    }
    let v = value_from_ptr(value_info);
    unsafe { *out = v.is_graph_input && v.initializer.is_some() };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_value_info_is_graph_output(
    value_info: *const ort::OrtValueInfo,
    out: *mut bool,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || out.is_null() {
        return status_error("ValueInfo_IsGraphOutput: null value-info or output pointer");
    }
    unsafe { *out = value_from_ptr(value_info).is_graph_output };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_value_info_is_from_outer_scope(
    value_info: *const ort::OrtValueInfo,
    out: *mut bool,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || out.is_null() {
        return status_error("ValueInfo_IsFromOuterScope: null value-info or output pointer");
    }
    unsafe { *out = value_from_ptr(value_info).is_from_outer_scope };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_value_info_get_value_num_consumers(
    value_info: *const ort::OrtValueInfo,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || out.is_null() {
        return status_error("ValueInfo_GetValueNumConsumers: null value-info or output pointer");
    }
    unsafe { *out = value_from_ptr(value_info).consumers.len() };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_value_info_get_value_consumers(
    value_info: *const ort::OrtValueInfo,
    nodes: *mut *const ort::OrtNode,
    input_indices: *mut i64,
    num_consumers: usize,
) -> ort::OrtStatusPtr {
    if value_info.is_null() {
        return status_error("ValueInfo_GetValueConsumers: null value-info pointer");
    }
    let consumers = &value_from_ptr(value_info).consumers;
    if num_consumers < consumers.len()
        || (!consumers.is_empty() && (nodes.is_null() || input_indices.is_null()))
    {
        return status_error(
            "ValueInfo_GetValueConsumers: null or undersized output buffers; query ValueInfo_GetValueNumConsumers first",
        );
    }
    for (i, &(node_ptr, input_idx)) in consumers.iter().enumerate() {
        unsafe {
            *nodes.add(i) = node_ptr;
            *input_indices.add(i) = input_idx;
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_graph_get_name(
    graph: *const ort::OrtGraph,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    if graph.is_null() || out.is_null() {
        return status_error("Graph_GetName: null graph or output pointer");
    }
    unsafe { *out = graph_from_ptr(graph).name.as_ptr() };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_graph_get_model_path(
    graph: *const ort::OrtGraph,
    out: *mut *const OrtChar,
) -> ort::OrtStatusPtr {
    if graph.is_null() || out.is_null() {
        return status_error("Graph_GetModelPath: null graph or output pointer");
    }
    unsafe { *out = graph_from_ptr(graph).model_path.as_ptr() };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_graph_ir_version(
    graph: *const ort::OrtGraph,
    out: *mut i64,
) -> ort::OrtStatusPtr {
    if graph.is_null() || out.is_null() {
        return status_error("Graph_GetOnnxIRVersion: null graph/output pointer");
    }
    unsafe {
        *out = graph_from_ptr(graph).ir_version;
    }
    ptr::null_mut()
}
pub(super) unsafe extern "C" fn host_graph_num_opsets(
    graph: *const ort::OrtGraph,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if graph.is_null() || out.is_null() {
        return status_error("Graph_GetNumOperatorSets: null graph/output pointer");
    }
    unsafe {
        *out = graph_from_ptr(graph).opsets.len();
    }
    ptr::null_mut()
}
pub(super) unsafe extern "C" fn host_graph_opsets(
    graph: *const ort::OrtGraph,
    domains: *mut *const c_char,
    versions: *mut i64,
    count: usize,
) -> ort::OrtStatusPtr {
    if graph.is_null() {
        return status_error("Graph_GetOperatorSets: null graph pointer");
    }
    let graph = graph_from_ptr(graph);
    if count < graph.opsets.len()
        || (!graph.opsets.is_empty() && (domains.is_null() || versions.is_null()))
    {
        return status_error(
            "Graph_GetOperatorSets: null or undersized storage; query Graph_GetNumOperatorSets first",
        );
    }
    for (index, (domain, version)) in graph.opsets.iter().enumerate() {
        unsafe {
            *domains.add(index) = domain.as_ptr();
            *versions.add(index) = *version;
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_graph_get_num_inputs(
    graph: *const ort::OrtGraph,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    graph_count(graph, out, |g| g.inputs.len(), "Graph_GetNumInputs")
}
pub(super) unsafe extern "C" fn host_graph_get_num_outputs(
    graph: *const ort::OrtGraph,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    graph_count(graph, out, |g| g.outputs.len(), "Graph_GetNumOutputs")
}
pub(super) unsafe extern "C" fn host_graph_get_num_initializers(
    graph: *const ort::OrtGraph,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    graph_count(
        graph,
        out,
        |g| g.initializers.len(),
        "Graph_GetNumInitializers",
    )
}
pub(super) unsafe extern "C" fn host_graph_get_num_nodes(
    graph: *const ort::OrtGraph,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    graph_count(graph, out, |g| g.nodes.len(), "Graph_GetNumNodes")
}

pub(super) fn graph_count(
    graph: *const ort::OrtGraph,
    out: *mut usize,
    f: impl FnOnce(&HostGraph) -> usize,
    name: &str,
) -> ort::OrtStatusPtr {
    if graph.is_null() || out.is_null() {
        return status_error(&format!(
            "{name} failed: null graph/output pointer; fix the plugin to pass valid ORT pointers"
        ));
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = f(graph_from_ptr(graph));
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_graph_get_inputs(
    graph: *const ort::OrtGraph,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
) -> ort::OrtStatusPtr {
    graph_values(graph, values, count, |g| &g.inputs, "Graph_GetInputs")
}
pub(super) unsafe extern "C" fn host_graph_get_outputs(
    graph: *const ort::OrtGraph,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
) -> ort::OrtStatusPtr {
    graph_values(graph, values, count, |g| &g.outputs, "Graph_GetOutputs")
}
pub(super) unsafe extern "C" fn host_graph_get_initializers(
    graph: *const ort::OrtGraph,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
) -> ort::OrtStatusPtr {
    graph_values(
        graph,
        values,
        count,
        |g| &g.initializers,
        "Graph_GetInitializers",
    )
}

pub(super) fn graph_values(
    graph: *const ort::OrtGraph,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
    f: impl for<'a> FnOnce(&'a HostGraph<'a>) -> &'a Vec<*const ort::OrtValueInfo>,
    name: &str,
) -> ort::OrtStatusPtr {
    if graph.is_null() {
        return status_error(&format!(
            "{name} failed: graph pointer was null; fix the plugin to pass a valid graph"
        ));
    }
    let src = f(graph_from_ptr(graph));
    if count < src.len() {
        return status_error(&format!(
            "{name} failed: output buffer has {count} entries but graph needs {}; fix by querying the count first",
            src.len()
        ));
    }
    if !src.is_empty() && values.is_null() {
        return status_error(&format!(
            "{name} failed: output buffer pointer was null; fix the plugin allocation"
        ));
    }
    // SAFETY: destination buffer length was validated.
    unsafe {
        ptr::copy_nonoverlapping(src.as_ptr(), values, src.len());
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_graph_get_nodes(
    graph: *const ort::OrtGraph,
    nodes: *mut *const ort::OrtNode,
    count: usize,
) -> ort::OrtStatusPtr {
    if graph.is_null() {
        return status_error(
            "Graph_GetNodes failed: graph pointer was null; fix the plugin to pass a valid graph",
        );
    }
    let graph = graph_from_ptr(graph);
    if count < graph.nodes.len() {
        return status_error(
            "Graph_GetNodes failed: output buffer is smaller than node count; fix by querying Graph_GetNumNodes first",
        );
    }
    if !graph.nodes.is_empty() && nodes.is_null() {
        return status_error(
            "Graph_GetNodes failed: output buffer pointer was null; fix the plugin allocation",
        );
    }
    for (i, node) in graph.nodes.iter().enumerate() {
        // SAFETY: destination buffer length was validated.
        unsafe {
            *nodes.add(i) = (&**node as *const HostNode).cast::<ort::OrtNode>();
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_graph_get_parent_node(
    graph: *const ort::OrtGraph,
    node: *mut *const ort::OrtNode,
) -> ort::OrtStatusPtr {
    if graph.is_null() || node.is_null() {
        return status_error(
            "Graph_GetParentNode failed: output pointer was null; fix the plugin to pass valid storage",
        );
    }
    // The parent node is boxed and owns this graph for the whole callback lifetime.
    unsafe {
        *node = graph_from_ptr(graph).parent;
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_node_get_id(
    node: *const ort::OrtNode,
    id: *mut usize,
) -> ort::OrtStatusPtr {
    if node.is_null() || id.is_null() {
        return status_error(
            "Node_GetId failed: null node/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: id is checked non-null.
    unsafe {
        *id = node_from_ptr(node).id.0 as usize;
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_node_get_name(
    node: *const ort::OrtNode,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    node_str(node, out, |n| n.name.as_ptr(), "Node_GetName")
}
pub(super) unsafe extern "C" fn host_node_get_operator_type(
    node: *const ort::OrtNode,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    node_str(node, out, |n| n.op_type.as_ptr(), "Node_GetOperatorType")
}
pub(super) unsafe extern "C" fn host_node_get_domain(
    node: *const ort::OrtNode,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    node_str(node, out, |n| n.domain.as_ptr(), "Node_GetDomain")
}

pub(super) fn node_str(
    node: *const ort::OrtNode,
    out: *mut *const c_char,
    f: impl FnOnce(&HostNode) -> *const c_char,
    name: &str,
) -> ort::OrtStatusPtr {
    if node.is_null() || out.is_null() {
        return status_error(&format!(
            "{name} failed: null node/output pointer; fix the plugin to pass valid ORT pointers"
        ));
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = f(node_from_ptr(node));
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_node_get_since_version(
    node: *const ort::OrtNode,
    out: *mut i32,
) -> ort::OrtStatusPtr {
    if node.is_null() || out.is_null() {
        return status_error(
            "Node_GetSinceVersion failed: null node/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = node_from_ptr(node).since_version;
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_node_get_num_inputs(
    node: *const ort::OrtNode,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    node_count(node, out, |n| n.inputs.len(), "Node_GetNumInputs")
}
pub(super) unsafe extern "C" fn host_node_get_num_outputs(
    node: *const ort::OrtNode,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    node_count(node, out, |n| n.outputs.len(), "Node_GetNumOutputs")
}
pub(super) unsafe extern "C" fn host_node_get_num_attributes(
    node: *const ort::OrtNode,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    node_count(node, out, |n| n.attrs.len(), "Node_GetNumAttributes")
}
pub(super) unsafe extern "C" fn host_node_get_num_implicit_inputs(
    node: *const ort::OrtNode,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    node_count(
        node,
        out,
        |node| node.implicit_inputs.len(),
        "Node_GetNumImplicitInputs",
    )
}

pub(super) unsafe extern "C" fn host_node_get_implicit_inputs(
    node: *const ort::OrtNode,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
) -> ort::OrtStatusPtr {
    node_values(
        node,
        values,
        count,
        |node| &node.implicit_inputs,
        "Node_GetImplicitInputs",
    )
}

pub(super) unsafe extern "C" fn host_node_get_num_subgraphs(
    node: *const ort::OrtNode,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    node_count(node, out, |n| n.subgraphs.len(), "Node_GetNumSubgraphs")
}

pub(super) fn node_count(
    node: *const ort::OrtNode,
    out: *mut usize,
    f: impl FnOnce(&HostNode) -> usize,
    name: &str,
) -> ort::OrtStatusPtr {
    if node.is_null() || out.is_null() {
        return status_error(&format!(
            "{name} failed: null node/output pointer; fix the plugin to pass valid ORT pointers"
        ));
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = f(node_from_ptr(node));
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_node_get_inputs(
    node: *const ort::OrtNode,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
) -> ort::OrtStatusPtr {
    node_values(node, values, count, |n| &n.inputs, "Node_GetInputs")
}
pub(super) unsafe extern "C" fn host_node_get_outputs(
    node: *const ort::OrtNode,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
) -> ort::OrtStatusPtr {
    node_values(node, values, count, |n| &n.outputs, "Node_GetOutputs")
}

pub(super) fn node_values(
    node: *const ort::OrtNode,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
    f: impl for<'a> FnOnce(&'a HostNode<'a>) -> &'a Vec<*const ort::OrtValueInfo>,
    name: &str,
) -> ort::OrtStatusPtr {
    if node.is_null() {
        return status_error(&format!(
            "{name} failed: node pointer was null; fix the plugin to pass a valid node"
        ));
    }
    let src = f(node_from_ptr(node));
    if count < src.len() {
        return status_error(&format!(
            "{name} failed: output buffer has {count} entries but node needs {}; fix by querying the count first",
            src.len()
        ));
    }
    if !src.is_empty() && values.is_null() {
        return status_error(&format!(
            "{name} failed: output buffer pointer was null; fix the plugin allocation"
        ));
    }
    // SAFETY: destination buffer length was validated.
    unsafe {
        ptr::copy_nonoverlapping(src.as_ptr(), values, src.len());
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_node_get_attributes(
    node: *const ort::OrtNode,
    attrs: *mut *const ort::OrtOpAttr,
    count: usize,
) -> ort::OrtStatusPtr {
    if node.is_null() {
        return status_error(
            "Node_GetAttributes failed: node pointer was null; fix the plugin to pass a valid node",
        );
    }
    let node = node_from_ptr(node);
    if count < node.attrs.len() {
        return status_error(
            "Node_GetAttributes failed: output buffer is smaller than attribute count; fix by querying Node_GetNumAttributes first",
        );
    }
    if !node.attrs.is_empty() && attrs.is_null() {
        return status_error(
            "Node_GetAttributes failed: output buffer pointer was null; fix the plugin allocation",
        );
    }
    for (i, attr) in node.attrs.iter().enumerate() {
        // SAFETY: destination buffer length was validated.
        unsafe {
            *attrs.add(i) = (attr as *const HostOpAttr).cast::<ort::OrtOpAttr>();
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_node_get_attribute_by_name(
    node: *const ort::OrtNode,
    name: *const c_char,
    attr: *mut *const ort::OrtOpAttr,
) -> ort::OrtStatusPtr {
    if node.is_null() || name.is_null() || attr.is_null() {
        return status_error(
            "Node_GetAttributeByName failed: null node/name/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: name is checked non-null and follows C ABI.
    let name = unsafe { CStr::from_ptr(name).to_bytes() };
    let found = node_from_ptr(node)
        .attrs
        .iter()
        .find(|a| a.name.as_bytes() == name)
        .map_or(ptr::null(), |a| {
            (a as *const HostOpAttr).cast::<ort::OrtOpAttr>()
        });
    // SAFETY: attr is checked non-null.
    unsafe {
        *attr = found;
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_op_attr_get_type(
    attr: *const ort::OrtOpAttr,
    out: *mut ort::OrtOpAttrType,
) -> ort::OrtStatusPtr {
    if attr.is_null() || out.is_null() {
        return status_error(
            "OpAttr_GetType failed: null attr/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = attr_type(&attr_from_ptr(attr).attr);
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_op_attr_get_name(
    attr: *const ort::OrtOpAttr,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    if attr.is_null() || out.is_null() {
        return status_error(
            "OpAttr_GetName failed: null attr/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = attr_from_ptr(attr).name.as_ptr();
    }
    ptr::null_mut()
}

pub(super) fn attr_type(attr: &Attribute) -> ort::OrtOpAttrType {
    match attr {
        Attribute::Int(_) => ort::ORT_OP_ATTR_INT,
        Attribute::Ints(_) => ort::ORT_OP_ATTR_INTS,
        Attribute::Float(_) => ort::ORT_OP_ATTR_FLOAT,
        Attribute::Floats(_) => ort::ORT_OP_ATTR_FLOATS,
        Attribute::String(_) => ort::ORT_OP_ATTR_STRING,
        Attribute::Strings(_) => ort::ORT_OP_ATTR_STRINGS,
        Attribute::Tensor(_) => ort::ORT_OP_ATTR_TENSOR,
        Attribute::Graph(_) | Attribute::Graphs(_) => ort::ORT_OP_ATTR_GRAPH,
        _ => ort::ORT_OP_ATTR_UNDEFINED,
    }
}

pub(super) unsafe extern "C" fn host_read_op_attr(
    attr: *const ort::OrtOpAttr,
    type_: ort::OrtOpAttrType,
    data: *mut c_void,
    len: usize,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if attr.is_null() || out.is_null() {
        return status_error(
            "ReadOpAttr failed: null attr/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    let attr = &attr_from_ptr(attr).attr;
    if attr_type(attr) != type_ {
        return status_error(
            "ReadOpAttr failed: requested type does not match attribute type; fix the plugin claim predicate",
        );
    }
    let bytes: Vec<u8> = match attr {
        Attribute::Int(v) => v.to_ne_bytes().to_vec(),
        Attribute::Float(v) => v.to_ne_bytes().to_vec(),
        Attribute::Ints(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
        Attribute::Floats(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
        Attribute::String(v) => v.clone(),
        Attribute::Strings(v) => {
            let mut out = Vec::new();
            for s in v {
                if s.contains(&0) {
                    return status_error(
                        "ReadOpAttr: STRINGS contains an embedded NUL that the ORT delimiter format cannot represent losslessly; use native IR compilation for this attribute",
                    );
                }
                out.extend_from_slice(s);
                out.push(0);
            }
            out
        }
        _ => {
            return status_error(
                "ReadOpAttr failed: this attribute type is not readable by the Stage-1 host; fix by adding an attribute payload projection",
            );
        }
    };
    // SAFETY: out is checked non-null.
    unsafe {
        *out = bytes.len();
    }
    if data.is_null() || len == 0 {
        return ptr::null_mut();
    }
    if len < bytes.len() {
        return status_error(
            "ReadOpAttr failed: output buffer is too small; fix by using returned byte count",
        );
    }
    // SAFETY: buffer length was validated.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_node_get_subgraphs(
    node: *const ort::OrtNode,
    graphs: *mut *const ort::OrtGraph,
    count: usize,
    names: *mut *const c_char,
) -> ort::OrtStatusPtr {
    if node.is_null() {
        return status_error("Node_GetSubgraphs failed: node pointer is null; pass a live node");
    }
    let node = node_from_ptr(node);
    if count < node.subgraphs.len() || (!node.subgraphs.is_empty() && graphs.is_null()) {
        return status_error(
            "Node_GetSubgraphs failed: output storage is null or too small; query Node_GetNumSubgraphs and allocate that many entries",
        );
    }
    for (index, (name, graph)) in node.subgraphs.iter().enumerate() {
        unsafe {
            *graphs.add(index) = graph.as_ort_graph();
            if !names.is_null() {
                *names.add(index) = name.as_ptr();
            }
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_kernel_context_get_input(
    context: *const ort::OrtKernelContext,
    index: usize,
    out: *mut *const ort::OrtValue,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error(
            "KernelContext_GetInput failed: null context/output pointer; fix the plugin compute callback",
        );
    }
    let context = unsafe { &*(context.cast::<HostKernelContext>()) };
    if index >= context.input_count() {
        return status_error(
            "KernelContext_GetInput failed: input index is out of range; fix the plugin compiled plan boundary",
        );
    }
    unsafe {
        *out = context.input_value(index).map_or(ptr::null(), |value| {
            (value as *const HostOrtValue).cast::<ort::OrtValue>()
        });
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_kernel_context_sync_stream(
    context: *const ort::OrtKernelContext,
    out: *mut *mut ort::OrtSyncStream,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error(
            "KernelContext_GetSyncStream: supply a live context and output pointer",
        );
    }
    let context = unsafe { &*context.cast::<HostKernelContext<'_>>() };
    unsafe {
        *out = context
            .stream
            .as_ref()
            .map_or(ptr::null_mut(), |stream| stream.raw.cast())
    };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_sync_stream_handle(
    stream: *mut ort::OrtSyncStream,
) -> *mut c_void {
    let stream = stream.cast::<ort::OrtSyncStreamImpl>();
    if stream.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        (*stream)
            .GetHandle
            .map_or(ptr::null_mut(), |get| get(stream))
    }
}

pub(super) unsafe extern "C" fn host_kernel_context_gpu_stream(
    context: *const ort::OrtKernelContext,
    out: *mut *mut c_void,
) -> ort::OrtStatusPtr {
    if out.is_null() {
        return status_error("KernelContext_GetGPUComputeStream: supply an output pointer");
    }
    let mut stream = ptr::null_mut();
    let status = unsafe { host_kernel_context_sync_stream(context, &mut stream) };
    unsafe { *out = host_sync_stream_handle(stream) };
    status
}

pub(super) unsafe extern "C" fn host_kernel_context_input_count(
    context: *const ort::OrtKernelContext,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error("KernelContext_GetInputCount: null context/output pointer");
    }
    unsafe {
        *out = (&*context.cast::<HostKernelContext>()).input_count();
    }
    ptr::null_mut()
}
pub(super) unsafe extern "C" fn host_kernel_context_output_count(
    context: *const ort::OrtKernelContext,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error("KernelContext_GetOutputCount: null context/output pointer");
    }
    unsafe {
        *out = (&*context.cast::<HostKernelContext>()).outputs.len();
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_kernel_context_get_output(
    context: *mut ort::OrtKernelContext,
    index: usize,
    dim_values: *const i64,
    dim_count: usize,
    out: *mut *mut ort::OrtValue,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error(
            "KernelContext_GetOutput failed: null context/output pointer; fix the plugin compute callback",
        );
    }
    unsafe { *out = ptr::null_mut() };
    let context = unsafe { &mut *(context.cast::<HostKernelContext>()) };
    let Some(value) = context.outputs.get_mut(index) else {
        return status_error(
            "KernelContext_GetOutput failed: output index is out of range; fix the plugin compiled plan boundary",
        );
    };
    if context
        .requested_outputs
        .as_ref()
        .is_some_and(|requested| !requested[index])
    {
        unsafe { *out = ptr::null_mut() };
        return ptr::null_mut();
    }
    if dim_count != 0 && dim_values.is_null() {
        return status_error(
            "KernelContext_GetOutput failed: null dimensions for a non-scalar output",
        );
    }
    let dims = if dim_count == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(dim_values, dim_count) }
    };
    if value.tensor.dims.is_none() {
        let HostOrtValueStorage::Owned(bytes) = &mut value.storage else {
            return status_error("KernelContext_GetOutput: unresolved output must own its storage");
        };
        let shape = match dims
            .iter()
            .map(|&dim| usize::try_from(dim))
            .collect::<std::result::Result<Vec<_>, _>>()
        {
            Ok(shape) => shape,
            Err(_) => {
                return status_error(
                    "KernelContext_GetOutput: negative output extent; report concrete runtime dimensions",
                );
            }
        };
        let Some(dtype) = DataType::from_onnx(value.tensor.dtype as _) else {
            return status_error(
                "KernelContext_GetOutput: unknown output dtype; declare tensor output types before Compile",
            );
        };
        if matches!(dtype, DataType::String | DataType::Undefined) {
            return status_error(
                "KernelContext_GetOutput: dynamic output requires a fixed-width tensor dtype",
            );
        }
        let Some(size) = nxrt_ir::checked_expected_bytes(dtype, &shape) else {
            return status_error(
                "KernelContext_GetOutput: output byte size overflows; reduce output dimensions",
            );
        };
        if bytes.try_reserve_exact(size).is_err() {
            return status_error(
                "KernelContext_GetOutput: cannot allocate dynamic output payload; reduce the output size",
            );
        }
        bytes.resize(size, 0);
        value.tensor.dims = Some(HostDims::from_slice(dims));
    }
    if let Some(bound_dims) = value.tensor.dims.as_deref()
        && bound_dims != dims
    {
        if matches!(value.storage, HostOrtValueStorage::Device(_)) {
            return status_with_code(
                ort::ORT_INVALID_ARGUMENT,
                &format!(
                    "KernelContext_GetOutput: requested shape differs from the existing Device output allocation (requested {dims:?}, bound {bound_dims:?}); correct the bound output extents"
                ),
            );
        }
        return status_error(
            "KernelContext_GetOutput: requested shape differs from the existing output allocation; resolve output geometry before writing",
        );
    }
    if let Some(acquired) = &mut context.acquired_bound_outputs {
        acquired[index] = true;
    }
    unsafe {
        *out = (value as *mut HostOrtValue).cast::<ort::OrtValue>();
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_ep_graph_support_info_add_nodes_to_fuse(
    support: *mut ort::OrtEpGraphSupportInfo,
    nodes: *const *const ort::OrtNode,
    num_nodes: usize,
    options: *const ort::OrtNodeFusionOptions,
) -> ort::OrtStatusPtr {
    if support.is_null() {
        return status_error(
            "EpGraphSupportInfo_AddNodesToFuse failed: support pointer was null; fix the plugin to pass ORT's support info",
        );
    }
    if num_nodes > 0 && nodes.is_null() {
        return status_error(
            "EpGraphSupportInfo_AddNodesToFuse failed: nodes pointer was null for a non-empty group; fix the plugin claim list",
        );
    }
    let mut group = Vec::with_capacity(num_nodes);
    for i in 0..num_nodes {
        // SAFETY: nodes points to num_nodes entries by ABI contract, validated non-null above.
        let node = unsafe { *nodes.add(i) };
        if node.is_null() {
            return status_error(
                "EpGraphSupportInfo_AddNodesToFuse failed: group contained a null node; fix the plugin claim list",
            );
        }
        group.push(node_from_ptr(node).id);
    }
    let support = support_from_ptr(support);
    let owns_initializers = unsafe { options.as_ref() }.is_some_and(|options| {
        options.ort_version_supported >= 23 && options.drop_constant_initializers
    });
    support.fused_groups.push((group, owns_initializers));
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_ep_graph_support_info_add_single_node(
    support: *mut ort::OrtEpGraphSupportInfo,
    node: *const ort::OrtNode,
) -> ort::OrtStatusPtr {
    if support.is_null() || node.is_null() {
        return status_error(
            "EpGraphSupportInfo_AddSingleNode: null support or node pointer; pass live handles",
        );
    }
    // Single-node registered-kernel claims require kernel-registry dispatch
    // rather than `OrtEp::Compile`; fail explicitly so registry-only plugins
    // without a `Compile` callback are never misrouted into graph compilation.
    let msg = CString::new(
        "EpGraphSupportInfo_AddSingleNode: registered single-node kernel claims are not yet supported by nxrt's compiled-partition plugin host; use EpGraphSupportInfo_AddNodesToFuse for compiled partitions",
    )
    .expect("static diagnostic is NUL-free");
    unsafe { ((*ort_api()).CreateStatus.unwrap())(ort::ORT_NOT_IMPLEMENTED, msg.as_ptr()) }
}

pub(super) unsafe extern "C" fn host_node_get_ep_name(
    node: *const ort::OrtNode,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    if node.is_null() || out.is_null() {
        return status_error("Node_GetEpName: null node or output pointer");
    }
    unsafe { *out = c"".as_ptr() };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_kernel_context_get_logger(
    context: *const ort::OrtKernelContext,
    out: *mut *const ort::OrtLogger,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error("KernelContext_GetLogger: null context or output pointer");
    }
    unsafe { *out = host_default_logger() };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_create_op_attr(
    name: *const c_char,
    data: *const c_void,
    len: std::ffi::c_int,
    type_: ort::OrtOpAttrType,
    out: *mut *mut ort::OrtOpAttr,
) -> ort::OrtStatusPtr {
    if name.is_null() || out.is_null() || len < 0 {
        return status_error("CreateOpAttr: invalid name, output pointer, or negative length");
    }
    unsafe { *out = ptr::null_mut() };
    let name = unsafe { CStr::from_ptr(name) }.to_owned();
    let count = len as usize;
    let attr = match type_ {
        ort::ORT_OP_ATTR_INT => {
            if data.is_null() || count == 0 {
                return status_error("CreateOpAttr: null data for INT attribute");
            }
            Attribute::Int(unsafe { *(data.cast::<i64>()) })
        }
        ort::ORT_OP_ATTR_INTS => {
            if count > 0 && data.is_null() {
                return status_error("CreateOpAttr: null data for INTS attribute");
            }
            let slice = if count == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(data.cast::<i64>(), count) }
            };
            Attribute::Ints(slice.to_vec())
        }
        ort::ORT_OP_ATTR_FLOAT => {
            if data.is_null() || count == 0 {
                return status_error("CreateOpAttr: null data for FLOAT attribute");
            }
            Attribute::Float(unsafe { *(data.cast::<f32>()) })
        }
        ort::ORT_OP_ATTR_FLOATS => {
            if count > 0 && data.is_null() {
                return status_error("CreateOpAttr: null data for FLOATS attribute");
            }
            let slice = if count == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(data.cast::<f32>(), count) }
            };
            Attribute::Floats(slice.to_vec())
        }
        ort::ORT_OP_ATTR_STRING => {
            if count > 0 && data.is_null() {
                return status_error("CreateOpAttr: null data for STRING attribute");
            }
            let bytes = if count == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(data.cast::<u8>(), count) }
            };
            Attribute::String(bytes.to_vec())
        }
        ort::ORT_OP_ATTR_STRINGS => {
            if count > 0 && data.is_null() {
                return status_error("CreateOpAttr: null data for STRINGS attribute");
            }
            let ptrs = if count == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(data.cast::<*const c_char>(), count) }
            };
            let mut strings = Vec::with_capacity(count);
            for &p in ptrs {
                if p.is_null() {
                    strings.push(Vec::new());
                } else {
                    strings.push(unsafe { CStr::from_ptr(p) }.to_bytes().to_vec());
                }
            }
            Attribute::Strings(strings)
        }
        _ => {
            return status_error(&format!(
                "CreateOpAttr: unsupported attribute type {type_:?}"
            ));
        }
    };
    unsafe {
        *out = Box::into_raw(Box::new(HostOpAttr { name, attr })).cast();
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_release_op_attr(attr: *mut ort::OrtOpAttr) {
    if !attr.is_null() {
        unsafe { drop(Box::from_raw(attr.cast::<HostOpAttr>())) };
    }
}

pub(super) unsafe extern "C" fn host_model_editor_create_node(
    operator_name: *const c_char,
    domain_name: *const c_char,
    node_name: *const c_char,
    input_names: *const *const c_char,
    input_names_len: usize,
    output_names: *const *const c_char,
    output_names_len: usize,
    attributes: *mut *mut ort::OrtOpAttr,
    attribs_len: usize,
    out: *mut *mut ort::OrtNode,
) -> ort::OrtStatusPtr {
    if operator_name.is_null() || domain_name.is_null() || node_name.is_null() || out.is_null() {
        return status_error("ModelEditorApi.CreateNode: null required string or output pointer");
    }
    unsafe { *out = ptr::null_mut() };
    if (input_names_len > 0 && input_names.is_null())
        || (output_names_len > 0 && output_names.is_null())
        || (attribs_len > 0 && attributes.is_null())
    {
        return status_error(
            "ModelEditorApi.CreateNode: non-zero array length paired with a null array pointer",
        );
    }
    // Validate the full attribute array for duplicate handles before consuming
    // any entry, matching ORT's CreateNode ownership contract.
    if attribs_len > 1 {
        let mut seen = std::collections::HashSet::with_capacity(attribs_len);
        for i in 0..attribs_len {
            let attr_ptr = unsafe { *attributes.add(i) };
            if !attr_ptr.is_null() && !seen.insert(attr_ptr) {
                return status_error(
                    "ModelEditorApi.CreateNode: duplicate OrtOpAttr handle in attributes array; pass each attribute handle at most once",
                );
            }
        }
    }
    let make_value_info = |name_ptr: *const c_char| -> Box<HostValueInfo<'static>> {
        let name = if name_ptr.is_null() {
            CString::default()
        } else {
            unsafe { CStr::from_ptr(name_ptr) }.to_owned()
        };
        Box::new(HostValueInfo {
            id: nxrt_ir::ValueId(0),
            name,
            type_info: HostTypeInfo {
                kind: ort::ONNX_TYPE_TENSOR,
                tensor: HostTensorTypeAndShapeInfo {
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED,
                    dims: None,
                    symbols: Vec::new(),
                },
            },
            initializer: None,
            producer: None,
            producer_output_index: 0,
            consumers: Vec::new(),
            is_graph_input: false,
            is_graph_output: false,
            is_from_outer_scope: false,
            is_constant_initializer: false,
        })
    };
    let mut owned_values = Vec::with_capacity(input_names_len + output_names_len);
    for i in 0..input_names_len {
        let p = unsafe { *input_names.add(i) };
        owned_values.push(make_value_info(p));
    }
    for i in 0..output_names_len {
        let p = unsafe { *output_names.add(i) };
        owned_values.push(make_value_info(p));
    }
    let inputs = owned_values[..input_names_len]
        .iter()
        .map(|v| (&**v as *const HostValueInfo).cast::<ort::OrtValueInfo>())
        .collect();
    let outputs = owned_values[input_names_len..]
        .iter()
        .map(|v| (&**v as *const HostValueInfo).cast::<ort::OrtValueInfo>())
        .collect();
    let mut attrs = Vec::with_capacity(attribs_len);
    for i in 0..attribs_len {
        let slot = unsafe { attributes.add(i) };
        let attr_ptr = unsafe { *slot };
        if !attr_ptr.is_null() {
            // ModelEditorApi::CreateNode takes ownership of each OrtOpAttr and
            // nulls the caller's slot so cleanup loops never double-free.
            unsafe { *slot = ptr::null_mut() };
            let owned = unsafe { Box::from_raw(attr_ptr.cast::<HostOpAttr>()) };
            attrs.push(*owned);
        }
    }
    let node = Box::new(HostNode::<'static> {
        id: nxrt_ir::NodeId(0),
        verified_function_specialization: None,
        function_overload: CString::default(),
        name: unsafe { CStr::from_ptr(node_name) }.to_owned(),
        op_type: unsafe { CStr::from_ptr(operator_name) }.to_owned(),
        domain: unsafe { CStr::from_ptr(domain_name) }.to_owned(),
        since_version: 1,
        inputs,
        implicit_inputs: Vec::new(),
        outputs,
        attrs,
        subgraphs: Vec::new(),
        owned_values,
    });
    unsafe { *out = Box::into_raw(node).cast() };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn host_release_node(node: *mut ort::OrtNode) {
    if !node.is_null() {
        unsafe { drop(Box::from_raw(node.cast::<HostNode<'static>>())) };
    }
}
