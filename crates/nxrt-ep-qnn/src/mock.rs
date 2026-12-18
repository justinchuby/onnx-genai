//! Miri-sound C-ABI mock `QnnInterface_t` + `QnnSystemInterface_t` vtable and
//! comprehensive host-side unit tests for `nxrt-ep-qnn`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::{Arc, Mutex};

use crate::config::{QnnBackendKind, QnnConfig};
use crate::ffi::*;
use crate::loader::{QnnLibrary, QnnSystemLibrary};
use crate::runtime::QnnRuntime;

/// Observable telemetry recorded by the mock QNN C vtable for a single backend instance.
#[derive(Clone, Debug, Default)]
pub struct MockTelemetry {
    pub backend_created: usize,
    pub backend_freed: usize,
    pub device_created: usize,
    pub device_freed: usize,
    pub perf_power_config_created: usize,
    pub perf_power_config_set: usize,
    pub perf_power_config_destroyed: usize,
    pub last_dcvs_v3: Option<QnnHtpPerfInfrastructure_DcvsV3_t>,
    pub last_rpc_control_latency: Option<u32>,
    pub last_rpc_polling_time: Option<u32>,
    pub context_created: usize,
    pub context_freed: usize,
    pub htp_weight_sharing_flag_seen: Option<bool>,
    pub gpu_perf_hint_seen: Option<u32>,
    pub gpu_precision_seen: Option<u32>,
    pub htp_opt_level_seen: Option<f32>,
    pub context_tensors_created: usize,
    pub graph_tensors_created: usize,
    unsupported_context_weight_buffer: Option<usize>,
    first_graph_weight_buffer: Option<usize>,
    pub ops_validated: usize,
    pub ops_added: Vec<String>,
    pub graphs_finalized: usize,
    pub graphs_executed: usize,
    pub binaries_serialized: usize,
    pub contexts_from_binary: usize,
    pub graphs_retrieved: usize,
    pub mem_registered: usize,
    pub mem_deregistered: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct MockPolicy {
    backend_id: u32,
    reject_direct_quant_weight_matmul: bool,
    reject_lpbq_matmul: bool,
    reject_relu: bool,
    reject_context_tensors: bool,
}

thread_local! {
    static NEXT_MOCK_HOOK: RefCell<Option<(Arc<Mutex<MockTelemetry>>, MockPolicy)>> = const { RefCell::new(None) };
}

struct MockTensorRecord {
    id: u32,
    name: String,
    tensor_type: Qnn_TensorType_t,
    data_type: Qnn_DataType_t,
    dims: Vec<u32>,
    quant_encoding: Qnn_QuantizationEncoding_t,
    scale_offset: Option<(f32, i32)>,
    block_size: Vec<u32>,
    block_scale_offsets: Vec<(f32, i32)>,
    static_bytes: Vec<u8>,
}

struct MockOpRecord {
    op_type: String,
    transpose_in0: bool,
    transpose_in1: bool,
    input_names: Vec<String>,
    output_names: Vec<String>,
}

struct MockGraph {
    name: String,
    context_ptr: *mut MockContext,
    tensors: HashMap<String, MockTensorRecord>,
    ops: Vec<MockOpRecord>,
    finalized: bool,
    next_tensor_id: u32,
}

struct MockContext {
    backend_ptr: *mut MockBackend,
    telemetry: Arc<Mutex<MockTelemetry>>,
    context_tensors: HashMap<String, MockTensorRecord>,
    graphs: HashMap<String, *mut MockGraph>,
    next_tensor_id: u32,
}

impl Drop for MockContext {
    fn drop(&mut self) {
        for (_, ptr) in self.graphs.drain() {
            if !ptr.is_null() {
                // SAFETY: each entry was created via `Box::into_raw(Box::new(MockGraph { .. }))`
                // and is freed exactly once when `MockContext` drops.
                let _ = unsafe { Box::from_raw(ptr) };
            }
        }
    }
}

struct MockBackend {
    telemetry: Arc<Mutex<MockTelemetry>>,
    policy: MockPolicy,
}

struct MockDevice {
    telemetry: Arc<Mutex<MockTelemetry>>,
}

struct MockMemHandle {
    telemetry: Arc<Mutex<MockTelemetry>>,
}

struct MockSystemContext {
    owned_strings: Vec<CString>,
    owned_graphs: Vec<QnnSystemContext_GraphInfo_t>,
    owned_info: Option<Box<QnnSystemContext_BinaryInfo_t>>,
}

const MOCK_ERR_INVALID_ARG: Qnn_ErrorHandle_t =
    QNN_COMMON_ERROR_INVALID_ARGUMENT as Qnn_ErrorHandle_t;
const MOCK_ERR_NOT_SUPPORTED: Qnn_ErrorHandle_t =
    QNN_COMMON_ERROR_NOT_SUPPORTED as Qnn_ErrorHandle_t;

// Static HTP perf infrastructure vtable wired to a thread-local/global-free mock.
static MOCK_PERF_INFRA: QnnHtpDevice_Infrastructure_t = QnnHtpDevice_Infrastructure_t {
    infraType: QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF,
    __bindgen_anon_1: _QnnDevice_Infrastructure_t__bindgen_ty_1 {
        perfInfra: QnnHtpDevice_PerfInfrastructure_t {
            createPowerConfigId: Some(mock_create_power_config_id),
            destroyPowerConfigId: Some(mock_destroy_power_config_id),
            setPowerConfig: Some(mock_set_power_config),
            setMemoryConfig: None,
        },
    },
};

thread_local! {
    static ACTIVE_PERF_TELEMETRY: RefCell<Option<Arc<Mutex<MockTelemetry>>>> = const { RefCell::new(None) };
}

unsafe extern "C" fn mock_create_power_config_id(
    _device_id: u32,
    _core_id: u32,
    out_id: *mut u32,
) -> Qnn_ErrorHandle_t {
    if out_id.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    unsafe { *out_id = 42 };
    ACTIVE_PERF_TELEMETRY.with(|cell| {
        if let Some(t) = cell.borrow().as_ref() {
            t.lock().unwrap().perf_power_config_created += 1;
        }
    });
    QNN_SUCCESS
}

unsafe extern "C" fn mock_destroy_power_config_id(_id: u32) -> Qnn_ErrorHandle_t {
    ACTIVE_PERF_TELEMETRY.with(|cell| {
        if let Some(t) = cell.borrow().as_ref() {
            t.lock().unwrap().perf_power_config_destroyed += 1;
        }
    });
    QNN_SUCCESS
}

unsafe extern "C" fn mock_set_power_config(
    _id: u32,
    configs: *mut *const QnnHtpPerfInfrastructure_PowerConfig_t,
) -> Qnn_ErrorHandle_t {
    if configs.is_null() {
        return QNN_SUCCESS;
    }
    ACTIVE_PERF_TELEMETRY.with(|cell| {
        if let Some(t) = cell.borrow().as_ref() {
            let mut guard = t.lock().unwrap();
            guard.perf_power_config_set += 1;
            let mut idx = 0usize;
            loop {
                let ptr = unsafe { *configs.add(idx) };
                if ptr.is_null() {
                    break;
                }
                let cfg = unsafe { *ptr };
                match cfg.option {
                    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3 => {
                        guard.last_dcvs_v3 = Some(unsafe { cfg.__bindgen_anon_1.dcvsV3Config });
                    }
                    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY => {
                        guard.last_rpc_control_latency =
                            Some(unsafe { cfg.__bindgen_anon_1.rpcControlLatencyConfig });
                    }
                    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME => {
                        guard.last_rpc_polling_time =
                            Some(unsafe { cfg.__bindgen_anon_1.rpcPollingTimeConfig });
                    }
                    _ => {}
                }
                idx += 1;
            }
        }
    });
    QNN_SUCCESS
}

unsafe extern "C" fn mock_backend_create(
    _logger: Qnn_LogHandle_t,
    _config: *mut *const QnnBackend_Config_t,
    out_backend: *mut Qnn_BackendHandle_t,
) -> Qnn_ErrorHandle_t {
    if out_backend.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let (telemetry, policy) = NEXT_MOCK_HOOK.with(|h| {
        h.borrow_mut().take().unwrap_or_else(|| {
            (
                Arc::new(Mutex::new(MockTelemetry::default())),
                MockPolicy {
                    backend_id: QNN_BACKEND_ID_HTP,
                    ..Default::default()
                },
            )
        })
    });
    telemetry.lock().unwrap().backend_created += 1;
    ACTIVE_PERF_TELEMETRY.with(|c| *c.borrow_mut() = Some(Arc::clone(&telemetry)));
    let boxed = Box::new(MockBackend { telemetry, policy });
    unsafe { *out_backend = Box::into_raw(boxed).cast() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_backend_free(backend: Qnn_BackendHandle_t) -> Qnn_ErrorHandle_t {
    if backend.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let boxed = unsafe { Box::from_raw(backend.cast::<MockBackend>()) };
    boxed.telemetry.lock().unwrap().backend_freed += 1;
    ACTIVE_PERF_TELEMETRY.with(|c| *c.borrow_mut() = None);
    drop(boxed);
    QNN_SUCCESS
}

unsafe extern "C" fn mock_backend_get_build_id(out_id: *mut *const c_char) -> Qnn_ErrorHandle_t {
    if out_id.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    unsafe { *out_id = c"qairt-mock-2.53.0".as_ptr() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_device_create(
    _logger: Qnn_LogHandle_t,
    _config: *mut *const QnnDevice_Config_t,
    out_device: *mut Qnn_DeviceHandle_t,
) -> Qnn_ErrorHandle_t {
    if out_device.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let telemetry = ACTIVE_PERF_TELEMETRY.with(|c| {
        c.borrow()
            .clone()
            .unwrap_or_else(|| Arc::new(Mutex::new(MockTelemetry::default())))
    });
    telemetry.lock().unwrap().device_created += 1;
    let boxed = Box::new(MockDevice { telemetry });
    unsafe { *out_device = Box::into_raw(boxed).cast() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_device_free(device: Qnn_DeviceHandle_t) -> Qnn_ErrorHandle_t {
    if device.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let boxed = unsafe { Box::from_raw(device.cast::<MockDevice>()) };
    boxed.telemetry.lock().unwrap().device_freed += 1;
    drop(boxed);
    QNN_SUCCESS
}

unsafe extern "C" fn mock_device_get_infrastructure(
    out_infra: *const QnnDevice_Infrastructure_t,
) -> Qnn_ErrorHandle_t {
    if out_infra.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    unsafe {
        *out_infra.cast_mut() = (&MOCK_PERF_INFRA as *const QnnHtpDevice_Infrastructure_t)
            .cast_mut()
            .cast();
    }
    QNN_SUCCESS
}

unsafe extern "C" fn mock_backend_validate_op_config(
    backend: Qnn_BackendHandle_t,
    op_config: Qnn_OpConfig_t,
) -> Qnn_ErrorHandle_t {
    if backend.is_null() || op_config.version != QNN_OPCONFIG_VERSION_1 {
        return MOCK_ERR_INVALID_ARG;
    }
    let b = unsafe { &*backend.cast::<MockBackend>() };
    b.telemetry.lock().unwrap().ops_validated += 1;

    let v1 = unsafe { op_config.__bindgen_anon_1.v1 };
    if v1.typeName.is_null() || v1.packageName.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let op_type = unsafe { CStr::from_ptr(v1.typeName) }.to_string_lossy();
    let pkg = unsafe { CStr::from_ptr(v1.packageName) }.to_string_lossy();
    if pkg != QNN_OP_PACKAGE_NAME_QTI_AISW {
        return 3000; // QNN_OP_PACKAGE_ERROR
    }
    if b.policy.reject_relu && op_type == "Relu" {
        return 3001; // Validation failure
    }
    if (b.policy.reject_direct_quant_weight_matmul || b.policy.reject_lpbq_matmul)
        && op_type == "MatMul"
        && v1.numOfInputs >= 2
        && !v1.inputTensors.is_null()
    {
        let rhs = unsafe { *v1.inputTensors.add(1) };
        let rhs = unsafe { rhs.__bindgen_anon_1.v1 };
        if (b.policy.reject_lpbq_matmul
            && rhs.quantizeParams.quantizationEncoding
                == QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION)
            || (b.policy.reject_direct_quant_weight_matmul
                && matches!(
                    rhs.dataType,
                    QNN_DATATYPE_SFIXED_POINT_4
                        | QNN_DATATYPE_UFIXED_POINT_4
                        | QNN_DATATYPE_SFIXED_POINT_8
                        | QNN_DATATYPE_UFIXED_POINT_8
                ))
        {
            return 3001;
        }
    }
    QNN_SUCCESS
}

unsafe extern "C" fn mock_context_create(
    backend: Qnn_BackendHandle_t,
    _device: Qnn_DeviceHandle_t,
    config: *mut *const QnnContext_Config_t,
    out_ctx: *mut Qnn_ContextHandle_t,
) -> Qnn_ErrorHandle_t {
    if backend.is_null() || out_ctx.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let b = unsafe { &*backend.cast::<MockBackend>() };
    {
        let mut t = b.telemetry.lock().unwrap();
        t.context_created += 1;
        if !config.is_null() {
            let mut i = 0usize;
            loop {
                let ptr = unsafe { *config.add(i) };
                if ptr.is_null() {
                    break;
                }
                let cfg = unsafe { *ptr };
                if cfg.option == QNN_CONTEXT_CONFIG_OPTION_CUSTOM {
                    let custom_ptr = unsafe { cfg.__bindgen_anon_1.customConfig };
                    if !custom_ptr.is_null() {
                        if b.policy.backend_id == QNN_BACKEND_ID_HTP {
                            let htp_cfg =
                                unsafe { *custom_ptr.cast::<QnnHtpContext_CustomConfig_t>() };
                            if htp_cfg.option
                                == QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED
                            {
                                t.htp_weight_sharing_flag_seen =
                                    Some(unsafe { htp_cfg.__bindgen_anon_1.weightSharingEnabled });
                            }
                        } else if b.policy.backend_id == QNN_BACKEND_ID_GPU {
                            let gpu_cfg =
                                unsafe { *custom_ptr.cast::<QnnGpuContext_CustomConfig_t>() };
                            if gpu_cfg.option == QNN_GPU_CONTEXT_CONFIG_OPTION_PERF_HINT {
                                t.gpu_perf_hint_seen =
                                    Some(unsafe { gpu_cfg.__bindgen_anon_1.perfHint });
                            }
                        }
                    }
                }
                i += 1;
            }
        }
    }
    let ctx = Box::new(MockContext {
        backend_ptr: backend.cast(),
        telemetry: Arc::clone(&b.telemetry),
        context_tensors: HashMap::new(),
        graphs: HashMap::new(),
        next_tensor_id: 1,
    });
    unsafe { *out_ctx = Box::into_raw(ctx).cast() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_context_free(
    context: Qnn_ContextHandle_t,
    _profile: Qnn_ProfileHandle_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { Box::from_raw(context.cast::<MockContext>()) };
    ctx.telemetry.lock().unwrap().context_freed += 1;
    drop(ctx);
    QNN_SUCCESS
}

unsafe fn parse_raw_tensor(t: &Qnn_Tensor_t, assigned_id: u32) -> MockTensorRecord {
    let v1 = unsafe { t.__bindgen_anon_1.v1 };
    let name = if v1.name.is_null() {
        format!("unnamed_{assigned_id}")
    } else {
        unsafe { CStr::from_ptr(v1.name) }
            .to_string_lossy()
            .into_owned()
    };
    let dims = if v1.rank == 0 || v1.dimensions.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(v1.dimensions, v1.rank as usize) }.to_vec()
    };
    let static_bytes = if v1.type_ == QNN_TENSOR_TYPE_STATIC
        && v1.memType == QNN_TENSORMEMTYPE_RAW
        && !unsafe { v1.__bindgen_anon_1.clientBuf.data }.is_null()
        && unsafe { v1.__bindgen_anon_1.clientBuf.dataSize } > 0
    {
        let cb = unsafe { v1.__bindgen_anon_1.clientBuf };
        unsafe { std::slice::from_raw_parts(cb.data.cast::<u8>(), cb.dataSize as usize) }.to_vec()
    } else {
        Vec::new()
    };
    let mut scale_offset = None;
    let mut block_size = Vec::new();
    let mut block_scale_offsets = Vec::new();
    if v1.quantizeParams.encodingDefinition == QNN_DEFINITION_DEFINED {
        match v1.quantizeParams.quantizationEncoding {
            QNN_QUANTIZATION_ENCODING_SCALE_OFFSET => {
                let so = unsafe { v1.quantizeParams.__bindgen_anon_1.scaleOffsetEncoding };
                scale_offset = Some((so.scale, so.offset));
            }
            QNN_QUANTIZATION_ENCODING_BLOCK => {
                let be = unsafe { v1.quantizeParams.__bindgen_anon_1.blockEncoding };
                if !be.blockSize.is_null() && !dims.is_empty() {
                    block_size =
                        unsafe { std::slice::from_raw_parts(be.blockSize, dims.len()) }.to_vec();
                    let num_blocks: usize = dims
                        .iter()
                        .zip(block_size.iter())
                        .map(|(&d, &b)| (d as usize).div_ceil(b.max(1) as usize))
                        .product();
                    if !be.scaleOffset.is_null() && num_blocks > 0 {
                        let sl = unsafe { std::slice::from_raw_parts(be.scaleOffset, num_blocks) };
                        block_scale_offsets = sl.iter().map(|e| (e.scale, e.offset)).collect();
                    }
                }
            }
            QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION => {
                let bwe_ptr = unsafe { v1.quantizeParams.__bindgen_anon_1.blockwiseExpansion };
                if !bwe_ptr.is_null() && dims.len() == 2 {
                    let bwe = unsafe { *bwe_ptr };
                    let ch_count = if bwe.axis == 1 { dims[1] } else { dims[0] } as usize;
                    let nb = bwe.numBlocksPerAxis as usize;
                    if nb > 0
                        && !bwe.scaleOffsets.is_null()
                        && !unsafe { bwe.__bindgen_anon_1.blocksScale8 }.is_null()
                    {
                        let ch_so =
                            unsafe { std::slice::from_raw_parts(bwe.scaleOffsets, ch_count) };
                        let bs8 = unsafe {
                            std::slice::from_raw_parts(
                                bwe.__bindgen_anon_1.blocksScale8,
                                ch_count * nb,
                            )
                        };
                        if bwe.axis == 1 {
                            let d0 = dims[0] as usize;
                            let d1 = dims[1] as usize;
                            block_size = vec![(d0 / nb).max(1) as u32, 1];
                            block_scale_offsets = Vec::with_capacity(nb * d1);
                            for b in 0..nb {
                                for ch in 0..d1 {
                                    let eff = ch_so[ch].scale * f32::from(bs8[ch * nb + b]);
                                    block_scale_offsets.push((eff, ch_so[ch].offset));
                                }
                            }
                        } else {
                            let n = dims[0] as usize;
                            let k = dims[1] as usize;
                            block_size = vec![1, (k / nb).max(1) as u32];
                            block_scale_offsets = Vec::with_capacity(n * nb);
                            for ch in 0..n {
                                for b in 0..nb {
                                    let eff = ch_so[ch].scale * f32::from(bs8[ch * nb + b]);
                                    block_scale_offsets.push((eff, ch_so[ch].offset));
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    MockTensorRecord {
        id: assigned_id,
        name,
        tensor_type: v1.type_,
        data_type: v1.dataType,
        dims,
        quant_encoding: v1.quantizeParams.quantizationEncoding,
        scale_offset,
        block_size,
        block_scale_offsets,
        static_bytes,
    }
}

unsafe extern "C" fn mock_tensor_create_context_tensor(
    context: Qnn_ContextHandle_t,
    tensor: *mut Qnn_Tensor_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() || tensor.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &mut *context.cast::<MockContext>() };
    let b = unsafe { &*ctx.backend_ptr };
    if b.policy.reject_context_tensors {
        // SAFETY: The caller supplied a live V1 static context tensor.
        let v1 = unsafe { (*tensor).__bindgen_anon_1.v1 };
        let buf = unsafe { v1.__bindgen_anon_1.clientBuf };
        ctx.telemetry
            .lock()
            .unwrap()
            .unsupported_context_weight_buffer = Some(buf.data.addr());
        return MOCK_ERR_NOT_SUPPORTED;
    }
    let id = ctx.next_tensor_id;
    ctx.next_tensor_id += 1;
    unsafe { (*tensor).__bindgen_anon_1.v1.id = id };
    let rec = unsafe { parse_raw_tensor(&*tensor, id) };
    ctx.context_tensors.insert(rec.name.clone(), rec);
    ctx.telemetry.lock().unwrap().context_tensors_created += 1;
    QNN_SUCCESS
}

unsafe extern "C" fn mock_tensor_create_graph_tensor(
    graph: Qnn_GraphHandle_t,
    tensor: *mut Qnn_Tensor_t,
) -> Qnn_ErrorHandle_t {
    if graph.is_null() || tensor.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let g = unsafe { &mut *graph.cast::<MockGraph>() };
    let ctx = unsafe { &*g.context_ptr };
    // SAFETY: The caller supplied a live V1 graph tensor.
    let v1 = unsafe { (*tensor).__bindgen_anon_1.v1 };
    if v1.type_ == QNN_TENSOR_TYPE_STATIC && v1.memType == QNN_TENSORMEMTYPE_RAW {
        let buf = unsafe { v1.__bindgen_anon_1.clientBuf };
        ctx.telemetry
            .lock()
            .unwrap()
            .first_graph_weight_buffer
            .get_or_insert(buf.data.addr());
    }
    let id = g.next_tensor_id;
    g.next_tensor_id += 1;
    unsafe { (*tensor).__bindgen_anon_1.v1.id = id };
    let rec = unsafe { parse_raw_tensor(&*tensor, id) };
    g.tensors.insert(rec.name.clone(), rec);
    ctx.telemetry.lock().unwrap().graph_tensors_created += 1;
    QNN_SUCCESS
}

unsafe extern "C" fn mock_graph_create(
    context: Qnn_ContextHandle_t,
    graph_name: *const c_char,
    config: *mut *const QnnGraph_Config_t,
    out_graph: *mut Qnn_GraphHandle_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() || graph_name.is_null() || out_graph.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &mut *context.cast::<MockContext>() };
    let b = unsafe { &*ctx.backend_ptr };
    let name = unsafe { CStr::from_ptr(graph_name) }
        .to_string_lossy()
        .into_owned();
    if !config.is_null() {
        let mut t = ctx.telemetry.lock().unwrap();
        let mut i = 0usize;
        loop {
            let ptr = unsafe { *config.add(i) };
            if ptr.is_null() {
                break;
            }
            let cfg = unsafe { *ptr };
            if cfg.option == QNN_GRAPH_CONFIG_OPTION_CUSTOM {
                let cptr = unsafe { cfg.__bindgen_anon_1.customConfig };
                if !cptr.is_null() {
                    if b.policy.backend_id == QNN_BACKEND_ID_HTP {
                        let h = unsafe { *cptr.cast::<QnnHtpGraph_CustomConfig_t>() };
                        if h.option == QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION {
                            t.htp_opt_level_seen =
                                Some(unsafe { h.__bindgen_anon_1.optimizationOption.floatValue });
                        }
                    } else if b.policy.backend_id == QNN_BACKEND_ID_GPU {
                        let g = unsafe { *cptr.cast::<QnnGpuGraph_CustomConfig_t>() };
                        t.gpu_precision_seen = Some(g.precision);
                    }
                }
            }
            i += 1;
        }
    }

    let raw_ptr: *mut MockGraph = Box::into_raw(Box::new(MockGraph {
        name: name.clone(),
        context_ptr: context.cast(),
        tensors: HashMap::new(),
        ops: Vec::new(),
        finalized: false,
        next_tensor_id: 1000,
    }));
    ctx.graphs.insert(name, raw_ptr);
    unsafe { *out_graph = raw_ptr.cast() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_graph_add_node(
    graph: Qnn_GraphHandle_t,
    op_config: Qnn_OpConfig_t,
) -> Qnn_ErrorHandle_t {
    if graph.is_null() || op_config.version != QNN_OPCONFIG_VERSION_1 {
        return MOCK_ERR_INVALID_ARG;
    }
    let g = unsafe { &mut *graph.cast::<MockGraph>() };
    let ctx = unsafe { &*g.context_ptr };
    let v1 = unsafe { op_config.__bindgen_anon_1.v1 };
    let op_type = unsafe { CStr::from_ptr(v1.typeName) }
        .to_string_lossy()
        .into_owned();
    let mut transpose_in0 = false;
    let mut transpose_in1 = false;
    if !v1.params.is_null() {
        for i in 0..v1.numOfParams as usize {
            let p = unsafe { *v1.params.add(i) };
            if p.paramType == QNN_PARAMTYPE_SCALAR && !p.name.is_null() {
                let pname = unsafe { CStr::from_ptr(p.name) }.to_string_lossy();
                let sc = unsafe { p.__bindgen_anon_1.scalarParam };
                if pname == "transpose_in0" {
                    transpose_in0 = unsafe { sc.__bindgen_anon_1.bool8Value } != 0;
                } else if pname == "transpose_in1" {
                    transpose_in1 = unsafe { sc.__bindgen_anon_1.bool8Value } != 0;
                }
            }
        }
    }
    let mut input_names = Vec::new();
    if !v1.inputTensors.is_null() {
        for i in 0..v1.numOfInputs as usize {
            let t = unsafe { *v1.inputTensors.add(i) };
            let tname = unsafe { CStr::from_ptr(t.__bindgen_anon_1.v1.name) }
                .to_string_lossy()
                .into_owned();
            input_names.push(tname);
        }
    }
    let mut output_names = Vec::new();
    if !v1.outputTensors.is_null() {
        for i in 0..v1.numOfOutputs as usize {
            let t = unsafe { *v1.outputTensors.add(i) };
            let tname = unsafe { CStr::from_ptr(t.__bindgen_anon_1.v1.name) }
                .to_string_lossy()
                .into_owned();
            output_names.push(tname);
        }
    }
    ctx.telemetry
        .lock()
        .unwrap()
        .ops_added
        .push(op_type.clone());
    g.ops.push(MockOpRecord {
        op_type,
        transpose_in0,
        transpose_in1,
        input_names,
        output_names,
    });
    QNN_SUCCESS
}

unsafe extern "C" fn mock_graph_finalize(
    graph: Qnn_GraphHandle_t,
    _profile: Qnn_ProfileHandle_t,
    _signal: Qnn_SignalHandle_t,
) -> Qnn_ErrorHandle_t {
    if graph.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let g = unsafe { &mut *graph.cast::<MockGraph>() };
    g.finalized = true;
    let ctx = unsafe { &*g.context_ptr };
    ctx.telemetry.lock().unwrap().graphs_finalized += 1;
    QNN_SUCCESS
}

unsafe extern "C" fn mock_graph_retrieve(
    context: Qnn_ContextHandle_t,
    graph_name: *const c_char,
    out_graph: *mut Qnn_GraphHandle_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() || graph_name.is_null() || out_graph.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &mut *context.cast::<MockContext>() };
    let name = unsafe { CStr::from_ptr(graph_name) }
        .to_string_lossy()
        .into_owned();
    let Some(&ptr) = ctx.graphs.get(&name) else {
        return 6002; // QNN_GRAPH_ERROR_GRAPH_DOES_NOT_EXIST
    };
    ctx.telemetry.lock().unwrap().graphs_retrieved += 1;
    unsafe { *out_graph = ptr.cast() };
    QNN_SUCCESS
}

fn read_f32_buf(bytes: &[u8], dt: Qnn_DataType_t, rec: Option<&MockTensorRecord>) -> Vec<f32> {
    match dt {
        QNN_DATATYPE_FLOAT_32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        QNN_DATATYPE_FLOAT_16 => bytes
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect(),
        QNN_DATATYPE_SFIXED_POINT_8 | QNN_DATATYPE_UFIXED_POINT_8 => {
            let rec = rec.expect("quantized tensor record");
            let numel: usize = rec.dims.iter().map(|&d| d as usize).product();
            let signed = dt == QNN_DATATYPE_SFIXED_POINT_8;
            let mut out = Vec::with_capacity(numel);
            let cols = *rec.dims.last().unwrap_or(&1) as usize;
            let b0 = *rec.block_size.first().unwrap_or(&1) as usize;
            let b1 = *rec.block_size.get(1).unwrap_or(&1) as usize;
            let nb1 = cols.div_ceil(b1.max(1));
            for (idx, &byte) in bytes.iter().take(numel).enumerate() {
                let q = if signed {
                    i32::from(byte as i8)
                } else {
                    i32::from(byte)
                };
                let (scale, offset) = if !rec.block_scale_offsets.is_empty() {
                    let r = idx / cols;
                    let c = idx % cols;
                    let bi = (r / b0.max(1)) * nb1 + (c / b1.max(1));
                    rec.block_scale_offsets[bi]
                } else {
                    rec.scale_offset.unwrap_or((1.0, 0))
                };
                out.push((q + offset) as f32 * scale);
            }
            out
        }
        QNN_DATATYPE_SFIXED_POINT_4 | QNN_DATATYPE_UFIXED_POINT_4 => {
            let rec = rec.expect("quantized tensor record");
            let numel: usize = rec.dims.iter().map(|&d| d as usize).product();
            let signed = dt == QNN_DATATYPE_SFIXED_POINT_4;
            let mut out = Vec::with_capacity(numel);
            let cols = *rec.dims.last().unwrap_or(&1) as usize;
            let b0 = *rec.block_size.first().unwrap_or(&1) as usize;
            let b1 = *rec.block_size.get(1).unwrap_or(&1) as usize;
            let nb1 = cols.div_ceil(b1.max(1));
            for idx in 0..numel {
                let byte = bytes[idx / 2];
                let raw = if idx % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let q = if signed && (raw & 0x08 != 0) {
                    i32::from(raw) - 16
                } else {
                    i32::from(raw)
                };
                let (scale, offset) = if !rec.block_scale_offsets.is_empty() {
                    let r = idx / cols;
                    let c = idx % cols;
                    let bi = (r / b0.max(1)) * nb1 + (c / b1.max(1));
                    rec.block_scale_offsets[bi]
                } else {
                    rec.scale_offset.unwrap_or((1.0, 0))
                };
                out.push((q + offset) as f32 * scale);
            }
            out
        }
        QNN_DATATYPE_UFIXED_POINT_16 => {
            let (scale, offset) = rec.and_then(|r| r.scale_offset).unwrap_or((1.0, 0));
            bytes
                .chunks_exact(2)
                .map(|c| {
                    let q = i32::from(u16::from_le_bytes(c.try_into().unwrap()));
                    (q + offset) as f32 * scale
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

fn write_f32_buf(vals: &[f32], dt: Qnn_DataType_t, rec: Option<&MockTensorRecord>) -> Vec<u8> {
    match dt {
        QNN_DATATYPE_FLOAT_32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        QNN_DATATYPE_FLOAT_16 => vals
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect(),
        QNN_DATATYPE_UFIXED_POINT_16 => {
            let (scale, offset) = rec.and_then(|r| r.scale_offset).unwrap_or((1.0, 0));
            vals.iter()
                .flat_map(|&v| {
                    let q = ((v / scale).round() as i32 - offset).clamp(0, u16::MAX as i32) as u16;
                    q.to_le_bytes()
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

unsafe extern "C" fn mock_graph_execute(
    graph: Qnn_GraphHandle_t,
    inputs: *const Qnn_Tensor_t,
    num_inputs: u32,
    outputs: *mut Qnn_Tensor_t,
    num_outputs: u32,
    _profile: Qnn_ProfileHandle_t,
    _signal: Qnn_SignalHandle_t,
) -> Qnn_ErrorHandle_t {
    if graph.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let g = unsafe { &*graph.cast::<MockGraph>() };
    if !g.finalized {
        return 6023; // QNN_GRAPH_ERROR_GRAPH_NOT_FINALIZED
    }
    let ctx = unsafe { &*g.context_ptr };
    ctx.telemetry.lock().unwrap().graphs_executed += 1;

    let mut values: HashMap<String, Vec<f32>> = HashMap::new();
    let mut shapes: HashMap<String, Vec<u32>> = HashMap::new();

    // Load context static weights first, then graph static weights.
    for (name, rec) in &ctx.context_tensors {
        if !rec.static_bytes.is_empty() {
            values.insert(
                name.clone(),
                read_f32_buf(&rec.static_bytes, rec.data_type, Some(rec)),
            );
            shapes.insert(name.clone(), rec.dims.clone());
        }
    }
    for (name, rec) in &g.tensors {
        if !rec.static_bytes.is_empty() {
            values.insert(
                name.clone(),
                read_f32_buf(&rec.static_bytes, rec.data_type, Some(rec)),
            );
            shapes.insert(name.clone(), rec.dims.clone());
        }
    }

    // Load runtime inputs.
    if !inputs.is_null() {
        for i in 0..num_inputs as usize {
            let t = unsafe { *inputs.add(i) };
            let v1 = unsafe { t.__bindgen_anon_1.v1 };
            let name = unsafe { CStr::from_ptr(v1.name) }
                .to_string_lossy()
                .into_owned();
            let cb = unsafe { v1.__bindgen_anon_1.clientBuf };
            let slice = if cb.data.is_null() || cb.dataSize == 0 {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts(cb.data.cast::<u8>(), cb.dataSize as usize) }
            };
            let rec = g.tensors.get(&name);
            values.insert(name.clone(), read_f32_buf(slice, v1.dataType, rec));
            let dims = unsafe { std::slice::from_raw_parts(v1.dimensions, v1.rank as usize) };
            shapes.insert(name, dims.to_vec());
        }
    }

    // Execute core ops in topological order.
    for op in &g.ops {
        match op.op_type.as_str() {
            "FullyConnected" => {
                let a = &values[&op.input_names[0]];
                let b = &values[&op.input_names[1]];
                let a_dims = &shapes[&op.input_names[0]];
                let b_dims = &shapes[&op.input_names[1]];
                let k = *a_dims.last().unwrap() as usize;
                let m: usize = a_dims[..a_dims.len() - 1]
                    .iter()
                    .map(|&d| d as usize)
                    .product::<usize>()
                    .max(1);
                let n = b_dims[0] as usize;
                let mut out = vec![0.0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0f32;
                        for kk in 0..k {
                            acc += a[i * k + kk] * b[j * k + kk];
                        }
                        out[i * n + j] = acc;
                    }
                }
                let out_dims = g
                    .tensors
                    .get(&op.output_names[0])
                    .map(|r| r.dims.clone())
                    .unwrap_or_else(|| vec![m as u32, n as u32]);
                values.insert(op.output_names[0].clone(), out);
                shapes.insert(op.output_names[0].clone(), out_dims);
            }
            "MatMul" => {
                let a = &values[&op.input_names[0]];
                let b = &values[&op.input_names[1]];
                let a_dims = &shapes[&op.input_names[0]];
                let b_dims = &shapes[&op.input_names[1]];
                let k = *a_dims.last().unwrap() as usize;
                let m: usize = a_dims[..a_dims.len() - 1]
                    .iter()
                    .map(|&d| d as usize)
                    .product::<usize>()
                    .max(1);
                let n = if op.transpose_in1 {
                    b_dims[0] as usize
                } else {
                    *b_dims.last().unwrap() as usize
                };
                let mut out = vec![0.0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0f32;
                        for kk in 0..k {
                            let av = a[i * k + kk];
                            let bv = if op.transpose_in1 {
                                b[j * k + kk]
                            } else {
                                b[kk * n + j]
                            };
                            acc += av * bv;
                        }
                        out[i * n + j] = acc;
                    }
                }
                let out_dims = g
                    .tensors
                    .get(&op.output_names[0])
                    .map(|r| r.dims.clone())
                    .unwrap_or_else(|| vec![m as u32, n as u32]);
                values.insert(op.output_names[0].clone(), out);
                shapes.insert(op.output_names[0].clone(), out_dims);
            }
            "ElementWiseAdd" => {
                let a = &values[&op.input_names[0]];
                let b = &values[&op.input_names[1]];
                let out: Vec<f32> = (0..a.len().max(b.len()))
                    .map(|i| a[i % a.len()] + b[i % b.len()])
                    .collect();
                let d = shapes[&op.input_names[0]].clone();
                values.insert(op.output_names[0].clone(), out);
                shapes.insert(op.output_names[0].clone(), d);
            }
            "ElementWiseMultiply" => {
                let a = &values[&op.input_names[0]];
                let b = &values[&op.input_names[1]];
                let out: Vec<f32> = (0..a.len().max(b.len()))
                    .map(|i| a[i % a.len()] * b[i % b.len()])
                    .collect();
                let d = shapes[&op.input_names[0]].clone();
                values.insert(op.output_names[0].clone(), out);
                shapes.insert(op.output_names[0].clone(), d);
            }
            "Relu" => {
                let a = &values[&op.input_names[0]];
                let out: Vec<f32> = a.iter().map(|&v| v.max(0.0)).collect();
                let d = shapes[&op.input_names[0]].clone();
                values.insert(op.output_names[0].clone(), out);
                shapes.insert(op.output_names[0].clone(), d);
            }
            "Sigmoid" => {
                let a = &values[&op.input_names[0]];
                let out: Vec<f32> = a.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                let d = shapes[&op.input_names[0]].clone();
                values.insert(op.output_names[0].clone(), out);
                shapes.insert(op.output_names[0].clone(), d);
            }
            "Quantize" | "Dequantize" | "Identity" | "Reshape" | "Cast" => {
                let a = values[&op.input_names[0]].clone();
                let d = g
                    .tensors
                    .get(&op.output_names[0])
                    .map(|r| r.dims.clone())
                    .unwrap_or_else(|| shapes[&op.input_names[0]].clone());
                values.insert(op.output_names[0].clone(), a);
                shapes.insert(op.output_names[0].clone(), d);
            }
            _ => {
                // Pass-through zeros of the output tensor's declared size for structural ops.
                let d = g
                    .tensors
                    .get(&op.output_names[0])
                    .map(|r| r.dims.clone())
                    .unwrap_or_else(|| vec![1]);
                let numel: usize = d.iter().map(|&x| x as usize).product();
                values.insert(op.output_names[0].clone(), vec![0.0; numel]);
                shapes.insert(op.output_names[0].clone(), d);
            }
        }
    }

    // Write runtime outputs.
    if !outputs.is_null() {
        for i in 0..num_outputs as usize {
            let t = unsafe { &mut *outputs.add(i) };
            let v1 = unsafe { t.__bindgen_anon_1.v1 };
            let name = unsafe { CStr::from_ptr(v1.name) }
                .to_string_lossy()
                .into_owned();
            if let Some(vals) = values.get(&name) {
                let rec = g.tensors.get(&name);
                let bytes = write_f32_buf(vals, v1.dataType, rec);
                let cb = unsafe { v1.__bindgen_anon_1.clientBuf };
                if !cb.data.is_null() && bytes.len() <= cb.dataSize as usize {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            cb.data.cast::<u8>(),
                            bytes.len(),
                        );
                    }
                }
            }
        }
    }

    QNN_SUCCESS
}

// Simple deterministic binary codec for mock `QnnContext_getBinary` / `createFromBinary`
// and `QnnSystemContext_getMetadata`.
const MOCK_BIN_MAGIC: &[u8; 8] = b"QNNMOCK1";

fn encode_mock_context(ctx: &MockContext) -> Vec<u8> {
    let b = unsafe { &*ctx.backend_ptr };
    let mut out = Vec::new();
    out.extend_from_slice(MOCK_BIN_MAGIC);
    out.extend_from_slice(&b.policy.backend_id.to_le_bytes());
    out.extend_from_slice(&(ctx.context_tensors.len() as u32).to_le_bytes());
    let mut ct_names: Vec<&String> = ctx.context_tensors.keys().collect();
    ct_names.sort();
    for name in ct_names {
        let rec = &ctx.context_tensors[name];
        encode_tensor_record(&mut out, rec);
    }
    out.extend_from_slice(&(ctx.graphs.len() as u32).to_le_bytes());
    let mut g_names: Vec<&String> = ctx.graphs.keys().collect();
    g_names.sort();
    for name in g_names {
        let g = unsafe { &*ctx.graphs[name] };
        encode_str(&mut out, &g.name);
        out.extend_from_slice(&(g.tensors.len() as u32).to_le_bytes());
        let mut tnames: Vec<&String> = g.tensors.keys().collect();
        tnames.sort();
        for tn in tnames {
            encode_tensor_record(&mut out, &g.tensors[tn]);
        }
        out.extend_from_slice(&(g.ops.len() as u32).to_le_bytes());
        for op in &g.ops {
            encode_str(&mut out, &op.op_type);
            out.push(u8::from(op.transpose_in0));
            out.push(u8::from(op.transpose_in1));
            out.extend_from_slice(&(op.input_names.len() as u32).to_le_bytes());
            for s in &op.input_names {
                encode_str(&mut out, s);
            }
            out.extend_from_slice(&(op.output_names.len() as u32).to_le_bytes());
            for s in &op.output_names {
                encode_str(&mut out, s);
            }
        }
    }
    out
}

fn encode_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn encode_tensor_record(out: &mut Vec<u8>, rec: &MockTensorRecord) {
    out.extend_from_slice(&rec.id.to_le_bytes());
    encode_str(out, &rec.name);
    out.extend_from_slice(&rec.tensor_type.to_le_bytes());
    out.extend_from_slice(&rec.data_type.to_le_bytes());
    out.extend_from_slice(&(rec.dims.len() as u32).to_le_bytes());
    for &d in &rec.dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&rec.quant_encoding.to_le_bytes());
    match rec.scale_offset {
        Some((s, o)) => {
            out.push(1);
            out.extend_from_slice(&s.to_le_bytes());
            out.extend_from_slice(&o.to_le_bytes());
        }
        None => out.push(0),
    }
    out.extend_from_slice(&(rec.block_size.len() as u32).to_le_bytes());
    for &b in &rec.block_size {
        out.extend_from_slice(&b.to_le_bytes());
    }
    out.extend_from_slice(&(rec.block_scale_offsets.len() as u32).to_le_bytes());
    for &(s, o) in &rec.block_scale_offsets {
        out.extend_from_slice(&s.to_le_bytes());
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&(rec.static_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&rec.static_bytes);
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_u8(&mut self) -> Option<u8> {
        let v = *self.buf.get(self.pos)?;
        self.pos += 1;
        Some(v)
    }
    fn read_u32(&mut self) -> Option<u32> {
        let sl = self.buf.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(u32::from_le_bytes(sl.try_into().ok()?))
    }
    fn read_i32(&mut self) -> Option<i32> {
        Some(self.read_u32()? as i32)
    }
    fn read_f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.read_u32()?))
    }
    fn read_bytes(&mut self, n: usize) -> Option<Vec<u8>> {
        let sl = self.buf.get(self.pos..self.pos + n)?;
        self.pos += n;
        Some(sl.to_vec())
    }
    fn read_str(&mut self) -> Option<String> {
        let n = self.read_u32()? as usize;
        String::from_utf8(self.read_bytes(n)?).ok()
    }
}

fn decode_tensor_record(c: &mut Cursor<'_>) -> Option<MockTensorRecord> {
    let id = c.read_u32()?;
    let name = c.read_str()?;
    let tensor_type = c.read_u32()?;
    let data_type = c.read_u32()?;
    let rank = c.read_u32()? as usize;
    let mut dims = Vec::with_capacity(rank);
    for _ in 0..rank {
        dims.push(c.read_u32()?);
    }
    let quant_encoding = c.read_u32()?;
    let scale_offset = if c.read_u8()? != 0 {
        Some((c.read_f32()?, c.read_i32()?))
    } else {
        None
    };
    let bs_len = c.read_u32()? as usize;
    let mut block_size = Vec::with_capacity(bs_len);
    for _ in 0..bs_len {
        block_size.push(c.read_u32()?);
    }
    let bso_len = c.read_u32()? as usize;
    let mut block_scale_offsets = Vec::with_capacity(bso_len);
    for _ in 0..bso_len {
        block_scale_offsets.push((c.read_f32()?, c.read_i32()?));
    }
    let sb_len = c.read_u32()? as usize;
    let static_bytes = c.read_bytes(sb_len)?;
    Some(MockTensorRecord {
        id,
        name,
        tensor_type,
        data_type,
        dims,
        quant_encoding,
        scale_offset,
        block_size,
        block_scale_offsets,
        static_bytes,
    })
}

type DecodedMockGraph = (String, HashMap<String, MockTensorRecord>, Vec<MockOpRecord>);
type DecodedMockBinary = (
    u32,
    HashMap<String, MockTensorRecord>,
    Vec<DecodedMockGraph>,
);

fn decode_mock_binary(bytes: &[u8]) -> Option<DecodedMockBinary> {
    if bytes.len() < 8 || &bytes[..8] != MOCK_BIN_MAGIC {
        return None;
    }
    let mut c = Cursor { buf: bytes, pos: 8 };
    let backend_id = c.read_u32()?;
    let num_ct = c.read_u32()? as usize;
    let mut ctx_tensors = HashMap::new();
    for _ in 0..num_ct {
        let rec = decode_tensor_record(&mut c)?;
        ctx_tensors.insert(rec.name.clone(), rec);
    }
    let num_g = c.read_u32()? as usize;
    let mut graphs = Vec::with_capacity(num_g);
    for _ in 0..num_g {
        let gname = c.read_str()?;
        let num_t = c.read_u32()? as usize;
        let mut tensors = HashMap::new();
        for _ in 0..num_t {
            let rec = decode_tensor_record(&mut c)?;
            tensors.insert(rec.name.clone(), rec);
        }
        let num_ops = c.read_u32()? as usize;
        let mut ops = Vec::with_capacity(num_ops);
        for _ in 0..num_ops {
            let op_type = c.read_str()?;
            let transpose_in0 = c.read_u8()? != 0;
            let transpose_in1 = c.read_u8()? != 0;
            let ni = c.read_u32()? as usize;
            let mut input_names = Vec::with_capacity(ni);
            for _ in 0..ni {
                input_names.push(c.read_str()?);
            }
            let no = c.read_u32()? as usize;
            let mut output_names = Vec::with_capacity(no);
            for _ in 0..no {
                output_names.push(c.read_str()?);
            }
            ops.push(MockOpRecord {
                op_type,
                transpose_in0,
                transpose_in1,
                input_names,
                output_names,
            });
        }
        graphs.push((gname, tensors, ops));
    }
    Some((backend_id, ctx_tensors, graphs))
}

unsafe extern "C" fn mock_context_get_binary_size(
    context: Qnn_ContextHandle_t,
    out_size: *mut Qnn_ContextBinarySize_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() || out_size.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &*context.cast::<MockContext>() };
    let encoded = encode_mock_context(ctx);
    unsafe { *out_size = encoded.len() as u64 };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_context_get_binary(
    context: Qnn_ContextHandle_t,
    buf: *mut c_void,
    buf_size: Qnn_ContextBinarySize_t,
    out_written: *mut Qnn_ContextBinarySize_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() || buf.is_null() || out_written.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &*context.cast::<MockContext>() };
    let encoded = encode_mock_context(ctx);
    if (encoded.len() as u64) > buf_size {
        return 5007; // QNN_CONTEXT_ERROR_GET_BINARY_FAILED
    }
    unsafe {
        std::ptr::copy_nonoverlapping(encoded.as_ptr(), buf.cast::<u8>(), encoded.len());
        *out_written = encoded.len() as u64;
    }
    ctx.telemetry.lock().unwrap().binaries_serialized += 1;
    QNN_SUCCESS
}

unsafe extern "C" fn mock_context_create_from_binary(
    backend: Qnn_BackendHandle_t,
    _device: Qnn_DeviceHandle_t,
    _config: *mut *const QnnContext_Config_t,
    buf: *const c_void,
    buf_size: Qnn_ContextBinarySize_t,
    out_ctx: *mut Qnn_ContextHandle_t,
    _profile: Qnn_ProfileHandle_t,
) -> Qnn_ErrorHandle_t {
    if backend.is_null() || buf.is_null() || out_ctx.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let b = unsafe { &*backend.cast::<MockBackend>() };
    let bytes = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), buf_size as usize) };
    let Some((_backend_id, ctx_tensors, graphs)) = decode_mock_binary(bytes) else {
        return 5005; // QNN_CONTEXT_ERROR_CREATE_FROM_BINARY
    };
    b.telemetry.lock().unwrap().contexts_from_binary += 1;
    let ctx_ptr: *mut MockContext = Box::into_raw(Box::new(MockContext {
        backend_ptr: backend.cast(),
        telemetry: Arc::clone(&b.telemetry),
        context_tensors: ctx_tensors,
        graphs: HashMap::new(),
        next_tensor_id: 1,
    }));
    let ctx = unsafe { &mut *ctx_ptr };
    for (name, tensors, ops) in graphs {
        let gptr = Box::into_raw(Box::new(MockGraph {
            name: name.clone(),
            context_ptr: ctx_ptr,
            tensors,
            ops,
            finalized: true,
            next_tensor_id: 1000,
        }));
        ctx.graphs.insert(name, gptr);
    }
    unsafe { *out_ctx = ctx_ptr.cast() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_mem_register(
    context: Qnn_ContextHandle_t,
    descriptors: *const Qnn_MemDescriptor_t,
    num: u32,
    out_handles: *mut Qnn_MemHandle_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() || descriptors.is_null() || out_handles.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &*context.cast::<MockContext>() };
    for i in 0..num as usize {
        ctx.telemetry.lock().unwrap().mem_registered += 1;
        let mh = Box::new(MockMemHandle {
            telemetry: Arc::clone(&ctx.telemetry),
        });
        unsafe { *out_handles.add(i) = Box::into_raw(mh).cast() };
    }
    QNN_SUCCESS
}

unsafe extern "C" fn mock_mem_deregister(
    handles: *const Qnn_MemHandle_t,
    num: u32,
) -> Qnn_ErrorHandle_t {
    if handles.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    for i in 0..num as usize {
        let h = unsafe { *handles.add(i) };
        if !h.is_null() {
            let boxed = unsafe { Box::from_raw(h.cast::<MockMemHandle>()) };
            boxed.telemetry.lock().unwrap().mem_deregistered += 1;
        }
    }
    QNN_SUCCESS
}

unsafe extern "C" fn mock_sys_ctx_create(
    out_handle: *mut QnnSystemContext_Handle_t,
) -> Qnn_ErrorHandle_t {
    if out_handle.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let sc = Box::new(MockSystemContext {
        owned_strings: Vec::new(),
        owned_graphs: Vec::new(),
        owned_info: None,
    });
    unsafe { *out_handle = Box::into_raw(sc).cast() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_sys_ctx_get_metadata(
    handle: QnnSystemContext_Handle_t,
    buf: *const c_void,
    buf_size: u64,
    out_info: *mut *const QnnSystemContext_BinaryInfo_t,
) -> Qnn_ErrorHandle_t {
    if handle.is_null() || buf.is_null() || out_info.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let sc = unsafe { &mut *handle.cast::<MockSystemContext>() };
    let bytes = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), buf_size as usize) };
    let Some((backend_id, ctx_tensors, graphs)) = decode_mock_binary(bytes) else {
        return 30010;
    };
    sc.owned_strings.clear();
    sc.owned_graphs.clear();
    sc.owned_strings
        .push(CString::new("qairt-mock-2.53.0").unwrap());
    sc.owned_strings
        .push(CString::new("Snapdragon-X-Elite-Mock").unwrap());
    for (gname, _, _) in &graphs {
        sc.owned_strings.push(CString::new(gname.as_str()).unwrap());
    }
    let build_ptr = sc.owned_strings[0].as_ptr();
    let soc_ptr = sc.owned_strings[1].as_ptr();
    for idx in 0..graphs.len() {
        sc.owned_graphs.push(QnnSystemContext_GraphInfo_t {
            version: QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1,
            __bindgen_anon_1: QnnSystemContext_GraphInfo_t__bindgen_ty_1 {
                graphInfoV1: QnnSystemContext_GraphInfoV1_t {
                    graphName: sc.owned_strings[2 + idx].as_ptr(),
                    numGraphInputs: 0,
                    graphInputs: std::ptr::null_mut(),
                    numGraphOutputs: 0,
                    graphOutputs: std::ptr::null_mut(),
                },
            },
        });
    }
    let zero_ver = Qnn_Version_t {
        major: 0,
        minor: 0,
        patch: 0,
    };
    let info = Box::new(QnnSystemContext_BinaryInfo_t {
        version: QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1,
        __bindgen_anon_1: QnnSystemContext_BinaryInfo_t__bindgen_ty_1 {
            contextBinaryInfoV1: QnnSystemContext_BinaryInfoV1_t {
                backendId: backend_id,
                buildId: build_ptr,
                coreApiVersion: Qnn_Version_t {
                    major: 2,
                    minor: 42,
                    patch: 0,
                },
                backendApiVersion: Qnn_Version_t {
                    major: 5,
                    minor: 53,
                    patch: 0,
                },
                socVersion: soc_ptr,
                hwInfoBlobVersion: zero_ver,
                contextBlobVersion: zero_ver,
                hwInfoBlobSize: 0,
                hwInfoBlob: std::ptr::null_mut(),
                contextBlobSize: buf_size,
                numContextTensors: ctx_tensors.len() as u32,
                contextTensors: std::ptr::null_mut(),
                numGraphs: sc.owned_graphs.len() as u32,
                graphs: sc.owned_graphs.as_mut_ptr(),
            },
        },
    });
    sc.owned_info = Some(info);
    let ptr: *const QnnSystemContext_BinaryInfo_t =
        sc.owned_info.as_deref().unwrap() as *const QnnSystemContext_BinaryInfo_t;
    unsafe { *out_info = ptr };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_sys_ctx_free(handle: QnnSystemContext_Handle_t) -> Qnn_ErrorHandle_t {
    if handle.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let _ = unsafe { Box::from_raw(handle.cast::<MockSystemContext>()) };
    QNN_SUCCESS
}

fn build_mock_interface(backend_id: u32, name: *const c_char) -> QnnInterface_t {
    QnnInterface_t {
        backendId: backend_id,
        providerName: name,
        apiVersion: Qnn_ApiVersion_t {
            coreApiVersion: Qnn_Version_t {
                major: 2,
                minor: 42,
                patch: 0,
            },
            backendApiVersion: Qnn_Version_t {
                major: 5,
                minor: 53,
                patch: 0,
            },
        },
        __bindgen_anon_1: QnnInterface_t__bindgen_ty_1 {
            v2_40: QnnInterfaceV2_t {
                backendCreate: Some(mock_backend_create),
                backendGetBuildId: Some(mock_backend_get_build_id),
                backendValidateOpConfig: Some(mock_backend_validate_op_config),
                backendFree: Some(mock_backend_free),
                contextCreate: Some(mock_context_create),
                contextGetBinarySize: Some(mock_context_get_binary_size),
                contextGetBinary: Some(mock_context_get_binary),
                contextCreateFromBinary: Some(mock_context_create_from_binary),
                contextFree: Some(mock_context_free),
                graphCreate: Some(mock_graph_create),
                graphAddNode: Some(mock_graph_add_node),
                graphFinalize: Some(mock_graph_finalize),
                graphRetrieve: Some(mock_graph_retrieve),
                graphExecute: Some(mock_graph_execute),
                tensorCreateContextTensor: Some(mock_tensor_create_context_tensor),
                tensorCreateGraphTensor: Some(mock_tensor_create_graph_tensor),
                memRegister: Some(mock_mem_register),
                memDeRegister: Some(mock_mem_deregister),
                deviceGetInfrastructure: Some(mock_device_get_infrastructure),
                deviceCreate: Some(mock_device_create),
                deviceFree: Some(mock_device_free),
                ..zeroed_interface_v2()
            },
        },
    }
}

fn build_mock_system_interface() -> QnnSystemInterface_t {
    QnnSystemInterface_t {
        backendId: 0,
        providerName: c"SYSTEM_QTI_AISW_MOCK".as_ptr(),
        systemApiVersion: Qnn_Version_t {
            major: 1,
            minor: 16,
            patch: 0,
        },
        __bindgen_anon_1: QnnSystemInterface_t__bindgen_ty_1 {
            v1_15: QnnSystemInterfaceV1_t {
                systemContextCreate: Some(mock_sys_ctx_create),
                systemContextGetMetaData: Some(mock_sys_ctx_get_metadata),
                systemContextFree: Some(mock_sys_ctx_free),
                ..zeroed_system_interface_v1()
            },
        },
    }
}

/// Build a Miri-sound mock [`QnnRuntime`] + [`MockTelemetry`] handle.
pub fn mock_runtime(
    config: QnnConfig,
    reject_direct_quant_weight_matmul: bool,
    reject_relu: bool,
    reject_context_tensors: bool,
) -> (Arc<QnnRuntime>, Arc<Mutex<MockTelemetry>>) {
    let policy = MockPolicy {
        backend_id: config.backend.expected_backend_id(),
        reject_direct_quant_weight_matmul,
        reject_relu,
        reject_context_tensors,
        ..Default::default()
    };
    mock_runtime_with_policy(config, policy)
}

pub fn mock_runtime_reject_lpbq_matmul(config: QnnConfig) -> Arc<QnnRuntime> {
    let policy = MockPolicy {
        backend_id: config.backend.expected_backend_id(),
        reject_lpbq_matmul: true,
        ..Default::default()
    };
    mock_runtime_with_policy(config, policy).0
}

fn mock_runtime_with_policy(
    config: QnnConfig,
    policy: MockPolicy,
) -> (Arc<QnnRuntime>, Arc<Mutex<MockTelemetry>>) {
    let telemetry = Arc::new(Mutex::new(MockTelemetry::default()));
    let name_ptr = match config.backend {
        QnnBackendKind::Htp => c"HTP_QTI_AISW_MOCK".as_ptr(),
        QnnBackendKind::Gpu => c"GPU_QTI_AISW_MOCK".as_ptr(),
    };
    NEXT_MOCK_HOOK.with(|h| *h.borrow_mut() = Some((Arc::clone(&telemetry), policy)));
    // SAFETY: mock C vtable uses static function pointers that remain valid for process life.
    let lib = unsafe {
        QnnLibrary::from_raw_interface(
            config.backend,
            build_mock_interface(policy.backend_id, name_ptr),
        )
    }
    .expect("valid mock QnnInterface_t");
    let sys = unsafe { QnnSystemLibrary::from_raw_interface(build_mock_system_interface()) };
    let rt = QnnRuntime::from_libraries(config, lib, Some(sys), None)
        .expect("mock QnnRuntime initialization");
    (rt, telemetry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{GpuPrecision, HtpPerformanceMode};
    use crate::kernel::QnnCompiledGraphKernel;
    use crate::partition::{compile_partition, partition_graph};
    use crate::provider::QnnExecutionProvider;
    use crate::rpcmem::RegisteredQnnMem;
    use crate::shared_context::{QnnSharedContext, QuantEncoding};
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_ir::{
        Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
    };

    fn add_val(g: &mut Graph, name: &str, dt: DataType, dims: &[usize]) -> ValueId {
        g.create_named_value(name, dt, static_shape(dims.iter().copied()))
    }

    fn add_op(
        g: &mut Graph,
        op_type: &str,
        inputs: Vec<Option<ValueId>>,
        outputs: Vec<Option<ValueId>>,
    ) -> NodeId {
        let outs: Vec<ValueId> = outputs.into_iter().flatten().collect();
        g.insert_node(Node::new(NodeId(0), op_type, inputs, outs))
    }

    fn set_inline_init(
        g: &mut Graph,
        vid: ValueId,
        dt: DataType,
        dims: Vec<usize>,
        bytes: Vec<u8>,
    ) {
        g.set_initializer(
            vid,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dt, dims, bytes))),
        );
    }

    fn add_f32_initializer(g: &mut Graph, name: &str, dims: &[usize], vals: &[f32]) -> ValueId {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let vid = add_val(g, name, DataType::Float32, dims);
        set_inline_init(g, vid, DataType::Float32, dims.to_vec(), bytes);
        vid
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn legacy_add_converts_and_executes_on_exclusive_qnn_backends() {
        use nxrt_session::{InferenceSession, Tensor};

        let mut graph = Graph::new();
        graph.set_opset_import("", 6);
        let x = add_val(&mut graph, "x", DataType::Float32, &[2, 2]);
        let bias = add_f32_initializer(&mut graph, "bias", &[2], &[1.0, -2.0]);
        let y = add_val(&mut graph, "y", DataType::Float32, &[2, 2]);
        graph.add_input(x);
        graph.add_output(y);
        let add = add_op(&mut graph, "Add", vec![Some(x), Some(bias)], vec![Some(y)]);
        graph
            .node_mut(add)
            .attributes_mut()
            .insert("broadcast".into(), Attribute::Int(1));
        let input = Tensor::from_f32(&[2, 2], &[3.0, 4.0, -5.0, 6.0]).unwrap();

        for config in [QnnConfig::htp(), QnnConfig::gpu()] {
            let backend = config.backend;
            let (runtime, telemetry) = mock_runtime(config, false, false, false);
            let ep = QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            );
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .execution_provider(Arc::new(ep))
                .option("opset_conversion", "strict")
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import(""), Some(29));
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(backend)
            );
            let result = session.run(&[("x", &input)]).unwrap();
            assert_eq!(result[0].to_vec_f32(), [4.0, 2.0, -4.0, 4.0]);
            let observed = telemetry.lock().unwrap();
            assert_eq!(observed.ops_added, ["ElementWiseAdd"]);
            assert_eq!(observed.graphs_finalized, 1, "preflight must not compile");
            assert_eq!(observed.graphs_executed, 1);
        }
    }

    #[test]
    fn broadcast_uses_vector_encoding_only_for_immutable_scalar_inputs() {
        use crate::lowering::{LoweredTensor, lower_standard_node};

        let mut graph = Graph::new();
        graph.ensure_opset_import("", 29);
        let x = add_val(&mut graph, "x", DataType::Float32, &[2, 3]);
        let bias = add_f32_initializer(&mut graph, "bias", &[], &[2.0]);
        let y = add_val(&mut graph, "y", DataType::Float32, &[2, 3]);
        let add = add_op(&mut graph, "Add", vec![Some(x), Some(bias)], vec![Some(y)]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);

        let lower = |graph: &Graph| {
            lower_standard_node(QnnBackendKind::Htp, graph, graph.node(add), None).unwrap()
        };
        assert!(matches!(
            &lower(&graph).ops[0].inputs[1],
            LoweredTensor::StaticConstant { dims, bytes, .. }
                if dims == &[1] && bytes.as_slice() == 2.0f32.to_le_bytes()
        ));
        graph.add_input(bias);
        assert!(matches!(
            &lower(&graph).ops[0].inputs[1],
            LoweredTensor::OnnxValue { value_id, dims, .. }
                if *value_id == bias && dims.is_empty()
        ));
    }

    #[test]
    fn preserve_float32_keeps_fp16_partitions_and_declines_float32() {
        let config = QnnConfig::htp()
            .with_htp(|htp| htp.precision = crate::config::HtpPrecision::PreserveFloat32);
        let (runtime, _) = mock_runtime(config, false, false, false);
        let shared = QnnSharedContext::new(runtime).unwrap();
        for dtype in [DataType::Float16, DataType::Float32] {
            let mut graph = Graph::new();
            graph.ensure_opset_import("", 29);
            let x = add_val(&mut graph, "x", dtype, &[2, 3]);
            let y = add_val(&mut graph, "y", dtype, &[2, 3]);
            add_op(&mut graph, "Sigmoid", vec![Some(x)], vec![Some(y)]);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y]);
            if dtype == DataType::Float32 {
                assert!(
                    partition_graph(&shared, &graph, None, true)
                        .unwrap()
                        .is_empty()
                );
                let err = partition_graph(&shared, &graph, None, false).unwrap_err();
                assert!(err.to_string().contains("PreserveFloat32"), "{err}");
            } else {
                let parts = partition_graph(&shared, &graph, None, false).unwrap();
                assert_eq!(parts.len(), 1);
                assert_eq!(parts[0].node_ids.len(), 1);
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession with CPU thread pool")]
    fn preserve_float32_keeps_the_cpu_weight_program() {
        use crate::config::HtpPrecision;

        let mut graph = Graph::new();
        graph.ensure_opset_import("", 29);
        let x = add_val(&mut graph, "x", DataType::Float32, &[4]);
        let w = add_f32_initializer(&mut graph, "w", &[4], &[1.0, -2.0, 4.0, -8.0]);
        let weight = (0..4).fold(w, |input, index| {
            let output = add_val(
                &mut graph,
                &format!("weight_{index}"),
                DataType::Float32,
                &[4],
            );
            add_op(
                &mut graph,
                "Reciprocal",
                vec![Some(input)],
                vec![Some(output)],
            );
            output
        });
        let sum = add_val(&mut graph, "sum", DataType::Float32, &[4]);
        let output = add_val(&mut graph, "output", DataType::Float32, &[4]);
        add_op(
            &mut graph,
            "Add",
            vec![Some(x), Some(weight)],
            vec![Some(sum)],
        );
        add_op(
            &mut graph,
            "Mul",
            vec![Some(sum), Some(x)],
            vec![Some(output)],
        );
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![output]);
        let x = nxrt_session::Tensor::from_f32(&[4], &[2.0; 4]).unwrap();

        for (precision, gpu_first) in [
            (HtpPrecision::Default, false),
            (HtpPrecision::PreserveFloat32, false),
            (HtpPrecision::PreserveFloat32, true),
        ] {
            let config = QnnConfig::htp().with_htp(|htp| htp.precision = precision);
            let (runtime, htp_telemetry) = mock_runtime(config, false, false, false);
            let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
            let htp = QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )
            .with_host_fallback(cpu)
            .unwrap();
            let provider = if gpu_first {
                let (runtime, _) = mock_runtime(QnnConfig::gpu(), false, false, false);
                QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )
                .with_host_fallback(Arc::new(htp))
                .unwrap()
            } else {
                htp
            };
            let mut session = nxrt_session::SessionBuilder::new()
                .execution_provider(Arc::new(provider))
                .model_graph(graph.clone(), Arc::new(nxrt_loader::WeightStore::default()))
                .option("optimization", "none")
                .build()
                .unwrap();
            let kept = session
                .graph()
                .nodes()
                .values()
                .filter(|node| node.op_type == "Reciprocal")
                .count();
            let preserve = precision == HtpPrecision::PreserveFloat32;
            assert_eq!(kept, if preserve { 4 } else { 0 });
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [6.0, 0.0, 12.0, -12.0]
            );
            assert_eq!(
                htp_telemetry.lock().unwrap().graphs_executed,
                usize::from(!preserve)
            );
        }
    }

    fn build_linear_graph(m: usize, k: usize, n: usize, w_vals: &[f32], b_vals: &[f32]) -> Graph {
        let mut g = Graph::new();
        g.ensure_opset_import("", 21);
        let x = add_val(&mut g, "x", DataType::Float32, &[1, m, k]);
        let w = add_f32_initializer(&mut g, "weight", &[k, n], w_vals);
        let b = add_f32_initializer(&mut g, "bias", &[n], b_vals);
        let mm = add_val(&mut g, "mm", DataType::Float32, &[1, m, n]);
        let y = add_val(&mut g, "y", DataType::Float32, &[1, m, n]);
        add_op(&mut g, "MatMul", vec![Some(x), Some(w)], vec![Some(mm)]);
        add_op(&mut g, "Add", vec![Some(mm), Some(b)], vec![Some(y)]);
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);
        g
    }

    #[test]
    fn htp_lifecycle_burst_dcvs_and_graceful_teardown() {
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        assert!(rt.has_htp_perf_vote());
        assert_eq!(rt.build_id(), Some("qairt-mock-2.53.0"));
        {
            let t = tel.lock().unwrap();
            assert_eq!(t.backend_created, 1);
            assert_eq!(t.device_created, 1);
            assert_eq!(t.perf_power_config_created, 1);
            assert_eq!(t.perf_power_config_set, 1);
            let dcvs = t.last_dcvs_v3.expect("burst DCVS v3 voted");
            assert_eq!(
                dcvs.busVoltageCornerTarget,
                crate::ffi::DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER
            );
            assert_eq!(
                dcvs.coreVoltageCornerTarget,
                crate::ffi::DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER
            );
            assert_eq!(dcvs.sleepDisable, 1);
            assert_eq!(t.last_rpc_polling_time, Some(9999));
        }

        let ctx = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
        assert_eq!(tel.lock().unwrap().htp_weight_sharing_flag_seen, Some(true));

        // Register and deregister a mock ION memory handle (`QnnMem_register` / `deRegister`).
        let mem = unsafe {
            RegisteredQnnMem::register_ion(
                Arc::clone(&rt),
                ctx.raw_context_handle(),
                vec![1, 16],
                QNN_DATATYPE_FLOAT_32,
                7,
                None,
            )
        }
        .unwrap();
        assert_eq!(tel.lock().unwrap().mem_registered, 1);
        drop(mem);
        assert_eq!(tel.lock().unwrap().mem_deregistered, 1);

        // Drop context before runtime -> clean teardown order.
        drop(ctx);
        assert_eq!(tel.lock().unwrap().context_freed, 1);
        drop(rt);
        let t = tel.lock().unwrap();
        assert_eq!(t.perf_power_config_destroyed, 1);
        assert_eq!(t.device_freed, 1);
        assert_eq!(t.backend_freed, 1);
    }

    #[test]
    fn gpu_config_sets_perf_hint_and_precision_without_htp_perf_vote() {
        let cfg = QnnConfig::gpu().with_gpu(|g| g.precision = GpuPrecision::Float16);
        let (rt, tel) = mock_runtime(cfg, false, false, false);
        assert!(!rt.has_htp_perf_vote());
        let ctx = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
        assert_eq!(
            tel.lock().unwrap().gpu_perf_hint_seen,
            Some(QNN_GPU_CONTEXT_PERF_HINT_HIGH)
        );
        let _gh = ctx.create_graph("gpu_fp16").unwrap();
        assert_eq!(
            tel.lock().unwrap().gpu_precision_seen,
            Some(QNN_GPU_PRECISION_FP16)
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "exercises OS dynamic library loader (dlopen)")]
    fn missing_library_degrades_gracefully_with_actionable_error() {
        let cfg = QnnConfig::htp().with_backend_library("/nonexistent/path/QnnHtp_missing.so");
        let err = QnnRuntime::new(cfg).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("QnnHtp"), "error should name backend: {msg}");
        assert!(
            msg.contains("QnnConfig::with_backend_library"),
            "error should explain how to configure path: {msg}"
        );
    }

    #[test]
    fn rejects_microsoft_contrib_ops_with_actionable_message() {
        let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
        let ctx = QnnSharedContext::new(rt).unwrap();

        for op_name in ["MatMulNBits", "GroupQueryAttention"] {
            let mut g = Graph::new();
            g.ensure_opset_import("com.microsoft", 1);
            let x = add_val(&mut g, "x", DataType::Float32, &[1, 4]);
            let y = add_val(&mut g, "y", DataType::Float32, &[1, 4]);
            let mut node = Node::new(NodeId(0), op_name, vec![Some(x)], vec![y]);
            node.set_domain("com.microsoft");
            g.insert_node(node);
            g.set_inputs(vec![x]);
            g.set_outputs(vec![y]);

            let err = partition_graph(&ctx, &g, None, false).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains(op_name), "missing op name: {msg}");
            assert!(
                msg.contains("standard ONNX"),
                "missing standard ONNX remediation: {msg}"
            );
        }
    }

    #[test]
    fn unsupported_context_weight_returns_backing_once() {
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, true);
        let shared = QnnSharedContext::new(rt).unwrap();
        let register = |weight: f32| {
            shared
                .register_weight(
                    QNN_DATATYPE_FLOAT_32,
                    &[1],
                    &QuantEncoding::None,
                    &weight.to_le_bytes(),
                )
                .unwrap()
        };

        let (first, backing) = register(1.0);
        assert!(
            tel.lock()
                .unwrap()
                .unsupported_context_weight_buffer
                .take()
                .is_some(),
            "expected the mock QNN call to reject the first weight"
        );
        assert!(!first.is_context_tensor);
        assert_eq!(
            backing
                .expect("rejection must return the prepared backing, regardless of allocator reuse")
                .id(),
            0
        );

        let (next, backing) = register(2.0);
        assert_ne!(next.weight_id, first.weight_id);
        assert!(!next.is_context_tensor);
        assert!(
            backing.is_none(),
            "a disabled probe must not return backing"
        );

        let (hit, backing) = register(1.0);
        assert_eq!(hit.weight_id, first.weight_id);
        assert!(backing.is_none(), "a cache hit must not return backing");
        assert!(
            tel.lock()
                .unwrap()
                .unsupported_context_weight_buffer
                .is_none()
        );
    }

    #[test]
    fn unsupported_context_weight_reuses_backing_in_graph() {
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, true);
        let shared = QnnSharedContext::new(rt).unwrap();
        let compile = |rows, name: &str| {
            let graph = build_linear_graph(rows, 2, 2, &[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0]);
            let parts = partition_graph(&shared, &graph, None, false).unwrap();
            compile_partition(&shared, &graph, None, &parts[0], name.into()).unwrap()
        };
        let decode = compile(1, "local_decode");
        let prefill = compile(2, "local_prefill");
        {
            let telemetry = tel.lock().unwrap();
            assert_eq!(telemetry.context_tensors_created, 0);
            let rejected = telemetry
                .unsupported_context_weight_buffer
                .expect("expected a real rejected context-tensor registration");
            assert_ne!(rejected, 0);
            assert_eq!(telemetry.first_graph_weight_buffer, Some(rejected));
        }
        assert_eq!(shared.stats().unique_weights, 2);
        assert_eq!(shared.stats().deduplicated_weight_hits, 2);
        assert_eq!(shared.unique_weight_bytes(), 6 * size_of::<f32>());

        for (kernel, rows) in [(decode, 1), (prefill, 2)] {
            let x = [2.0f32, 3.0].repeat(rows);
            let input: Vec<_> = x.iter().flat_map(|x| x.to_le_bytes()).collect();
            let mut output = vec![0xFF; input.len()];
            kernel.execute_raw(&[&input], &mut [&mut output]).unwrap();
            let result: Vec<_> = output
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect();
            assert_eq!(result, [21.0, 36.0].repeat(rows));
        }
    }

    #[test]
    fn cross_session_shared_context_deduplicates_weights_and_round_trips_single_bin() {
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();

        // Identical weight matrix W (4x3) and bias B (3) shared across two independent
        // sessions: AR-4 prefill and AR-1 decode!
        let w_vals: Vec<f32> = (1..=12).map(|v| v as f32 * 0.25).collect();
        let b_vals = vec![0.5f32, -0.5, 1.0];

        let g_prefill = build_linear_graph(4, 4, 3, &w_vals, &b_vals);
        let g_decode = build_linear_graph(1, 4, 3, &w_vals, &b_vals);

        let p_prefill = partition_graph(&shared, &g_prefill, None, false).unwrap();
        let k_prefill = compile_partition(
            &shared,
            &g_prefill,
            None,
            &p_prefill[0],
            "ar4_prefill".into(),
        )
        .unwrap();

        let p_decode = partition_graph(&shared, &g_decode, None, false).unwrap();
        let k_decode =
            compile_partition(&shared, &g_decode, None, &p_decode[0], "ar1_decode".into()).unwrap();

        // Verify cross-session deduplication: W + B = 2 unique weights registered ONCE,
        // reused TWICE by decode with exact byte savings!
        let stats = shared.stats();
        assert_eq!(stats.unique_weights, 2);
        assert_eq!(stats.deduplicated_weight_hits, 2);
        assert_eq!(
            stats.deduplicated_bytes_saved,
            ((w_vals.len() + b_vals.len()) * 4) as u64
        );
        assert_eq!(stats.graphs_compiled, 2);
        assert_eq!(tel.lock().unwrap().context_tensors_created, 2);
        assert_eq!(tel.lock().unwrap().htp_opt_level_seen, Some(3.0));

        // Execute prefill & decode on the live shared context.
        let x_decode = [1.0f32, 2.0, 3.0, 4.0];
        let x_decode_bytes: Vec<u8> = x_decode.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut y_decode_bytes = vec![0u8; 3 * 4];
        k_decode
            .execute_raw(&[&x_decode_bytes], &mut [&mut y_decode_bytes])
            .unwrap();
        let y_live: Vec<f32> = y_decode_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        // Expected: y[j] = sum_k x[k]*W[k,j] + b[j].
        let mut expected = [0.0f32; 3];
        for j in 0..3 {
            let mut acc = b_vals[j];
            for k in 0..4 {
                acc += x_decode[k] * w_vals[k * 3 + j];
            }
            expected[j] = acc;
        }
        for (a, b) in y_live.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-5, "live mismatch: {a} vs {b}");
        }

        // Serialize BOTH graphs + ONE shared weight bank into ONE single `.bin`!
        let bin = shared.serialize_binary().unwrap();
        assert!(!bin.is_empty());

        // Inspect `.bin` via QnnSystemContext!
        let meta = shared.inspect_binary(&bin).unwrap();
        assert_eq!(meta.backend_id, QNN_BACKEND_ID_HTP);
        assert_eq!(meta.num_context_tensors, 2);
        assert_eq!(meta.graph_names, vec!["ar1_decode", "ar4_prefill"]);

        // Reload `.bin` into a brand-new `QnnSharedContext` and run BOTH graphs!
        let reloaded = QnnSharedContext::from_binary(Arc::clone(&rt), &bin).unwrap();

        let k_decode_reloaded = QnnCompiledGraphKernel::new(
            Arc::clone(&reloaded),
            "ar1_decode".into(),
            k_decode.input_specs().to_vec(),
            k_decode.output_specs().to_vec(),
        )
        .unwrap();
        let mut y_reloaded_bytes = vec![0u8; 3 * 4];
        k_decode_reloaded
            .execute_raw(&[&x_decode_bytes], &mut [&mut y_reloaded_bytes])
            .unwrap();
        let y_reloaded: Vec<f32> = y_reloaded_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(y_live, y_reloaded);

        let k_prefill_reloaded = QnnCompiledGraphKernel::new(
            Arc::clone(&reloaded),
            "ar4_prefill".into(),
            k_prefill.input_specs().to_vec(),
            k_prefill.output_specs().to_vec(),
        )
        .unwrap();
        let x_prefill_bytes: Vec<u8> = (0..16).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let mut y_prefill_bytes = vec![0u8; 12 * 4];
        k_prefill_reloaded
            .execute_raw(&[&x_prefill_bytes], &mut [&mut y_prefill_bytes])
            .unwrap();
        assert_eq!(reloaded.stats().graphs_retrieved, 2);
    }

    #[test]
    fn qdq_int4_block32_fuses_directly_on_htp_and_falls_back_to_dq_matmul_on_gpu() {
        // Build pure standard ONNX opset 21 `DequantizeLinear(INT4, axis=0, block_size=32) -> MatMul`.
        let k = 32usize;
        let n = 4usize;
        let mut g = Graph::new();
        g.ensure_opset_import("", 21);

        let x = add_val(&mut g, "x", DataType::Float32, &[1, k]);
        // Pack K*N = 128 signed 4-bit weights (alternating +1 and +2).
        let mut packed = vec![0u8; (k * n).div_ceil(2)];
        for idx in 0..(k * n) {
            let v: u8 = if idx % 2 == 0 { 1 } else { 2 };
            if idx % 2 == 0 {
                packed[idx / 2] |= v & 0x0F;
            } else {
                packed[idx / 2] |= (v & 0x0F) << 4;
            }
        }
        let w = add_val(&mut g, "w_int4", DataType::Int4, &[k, n]);
        set_inline_init(&mut g, w, DataType::Int4, vec![k, n], packed);

        let scales = vec![0.5f32; n]; // [K/32=1, N=4]
        let s = add_f32_initializer(&mut g, "w_scale", &[1, n], &scales);
        let dq_out = add_val(&mut g, "w_fp", DataType::Float32, &[k, n]);
        let mut dq_node = Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(w), Some(s)],
            vec![dq_out],
        );
        dq_node.attributes.insert("axis".into(), Attribute::Int(0));
        dq_node
            .attributes
            .insert("block_size".into(), Attribute::Int(32));
        g.insert_node(dq_node);

        let y = add_val(&mut g, "y", DataType::Float32, &[1, n]);
        add_op(&mut g, "MatMul", vec![Some(x), Some(dq_out)], vec![Some(y)]);
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);

        // 1. HTP accepts fused quantized-weight MatMul directly -> single QNN `MatMul` op!
        let (rt_htp, tel_htp) = mock_runtime(QnnConfig::htp(), false, false, false);
        let ctx_htp = QnnSharedContext::new(rt_htp).unwrap();
        let parts_htp = partition_graph(&ctx_htp, &g, None, false).unwrap();
        assert_eq!(parts_htp.len(), 1);
        let k_htp = compile_partition(&ctx_htp, &g, None, &parts_htp[0], "htp_qdq".into()).unwrap();
        assert_eq!(tel_htp.lock().unwrap().ops_added, vec!["MatMul"]);

        // Execute and verify exact dequantized dot product!
        // Each column j has 32 elements of value (if j%2==0 { 1 } else { 2 }) * 0.5
        // (since k*n is row-major with n=4 even, col j has constant nibble!).
        let x_bytes: Vec<u8> = vec![1.0f32; k]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut y_bytes = vec![0u8; n * 4];
        k_htp.execute_raw(&[&x_bytes], &mut [&mut y_bytes]).unwrap();
        let y_vals: Vec<f32> = y_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!((y_vals[0] - 16.0).abs() < 1e-4, "col0={}", y_vals[0]);
        assert!((y_vals[1] - 32.0).abs() < 1e-4, "col1={}", y_vals[1]);

        // 2. GPU mock rejecting direct INT4 MatMul -> dynamic fallback to `Dequantize -> MatMul`!
        let (rt_gpu, tel_gpu) = mock_runtime(QnnConfig::gpu(), true, false, false);
        let ctx_gpu = QnnSharedContext::new(rt_gpu).unwrap();
        let parts_gpu = partition_graph(&ctx_gpu, &g, None, false).unwrap();
        let _k_gpu =
            compile_partition(&ctx_gpu, &g, None, &parts_gpu[0], "gpu_qdq".into()).unwrap();
        assert_eq!(
            tel_gpu.lock().unwrap().ops_added,
            vec!["Dequantize", "MatMul"]
        );
    }

    #[test]
    fn full_qdq_uint16_preserves_quantized_residual_flow_without_fp32_round_trips() {
        let mut g = Graph::new();
        g.ensure_opset_import("", 21);

        let x = add_val(&mut g, "x", DataType::Float32, &[1, 4]);
        let scale = add_f32_initializer(&mut g, "s", &[], &[1.0 / 32767.0]);
        let zp_bytes = 32768u16.to_le_bytes().to_vec();
        let zp = add_val(&mut g, "zp", DataType::Uint16, &[]);
        set_inline_init(&mut g, zp, DataType::Uint16, vec![], zp_bytes);

        // Branch 1: Q -> DQ(x)
        let xq = add_val(&mut g, "xq", DataType::Uint16, &[1, 4]);
        let xdq = add_val(&mut g, "xdq", DataType::Float32, &[1, 4]);
        add_op(
            &mut g,
            "QuantizeLinear",
            vec![Some(x), Some(scale), Some(zp)],
            vec![Some(xq)],
        );
        add_op(
            &mut g,
            "DequantizeLinear",
            vec![Some(xq), Some(scale), Some(zp)],
            vec![Some(xdq)],
        );

        // Branch 2: Q -> DQ(x2)
        let x2 = add_val(&mut g, "x2", DataType::Float32, &[1, 4]);
        let x2q = add_val(&mut g, "x2q", DataType::Uint16, &[1, 4]);
        let x2dq = add_val(&mut g, "x2dq", DataType::Float32, &[1, 4]);
        add_op(
            &mut g,
            "QuantizeLinear",
            vec![Some(x2), Some(scale), Some(zp)],
            vec![Some(x2q)],
        );
        add_op(
            &mut g,
            "DequantizeLinear",
            vec![Some(x2q), Some(scale), Some(zp)],
            vec![Some(x2dq)],
        );

        // Residual Add -> Q -> DQ
        let sum_fp = add_val(&mut g, "sum_fp", DataType::Float32, &[1, 4]);
        let sum_q = add_val(&mut g, "sum_q", DataType::Uint16, &[1, 4]);
        let y = add_val(&mut g, "y", DataType::Float32, &[1, 4]);
        add_op(
            &mut g,
            "Add",
            vec![Some(xdq), Some(x2dq)],
            vec![Some(sum_fp)],
        );
        add_op(
            &mut g,
            "QuantizeLinear",
            vec![Some(sum_fp), Some(scale), Some(zp)],
            vec![Some(sum_q)],
        );
        add_op(
            &mut g,
            "DequantizeLinear",
            vec![Some(sum_q), Some(scale), Some(zp)],
            vec![Some(y)],
        );

        g.set_inputs(vec![x, x2]);
        g.set_outputs(vec![y]);

        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let ctx = QnnSharedContext::new(rt).unwrap();
        let parts = partition_graph(&ctx, &g, None, false).unwrap();
        let _k = compile_partition(&ctx, &g, None, &parts[0], "qdq_res".into()).unwrap();

        // Notice: ONLY the 2 boundary `Quantize`s, 1 quantized `ElementWiseAdd`, and 1
        // boundary `Dequantize` are emitted — the interior DQ+DQ+Q FP32 round-trip is GONE!
        let ops = tel.lock().unwrap().ops_added.clone();
        assert_eq!(
            ops,
            vec!["Quantize", "Quantize", "ElementWiseAdd", "Dequantize"]
        );
    }

    #[test]
    fn standard_opset23_attention_gqa_decomposes_cleanly_without_ms_gqa() {
        let mut g = Graph::new();
        g.ensure_opset_import("", 23);

        let q = add_val(&mut g, "q", DataType::Float16, &[1, 4, 2, 8]);
        let k = add_val(&mut g, "k", DataType::Float16, &[1, 2, 2, 8]);
        let v = add_val(&mut g, "v", DataType::Float16, &[1, 2, 2, 8]);
        let pk = add_val(&mut g, "pk", DataType::Float16, &[1, 2, 4, 8]);
        let pv = add_val(&mut g, "pv", DataType::Float16, &[1, 2, 4, 8]);
        let out = add_val(&mut g, "out", DataType::Float16, &[1, 4, 2, 8]);
        let pres_k = add_val(&mut g, "pres_k", DataType::Float16, &[1, 2, 6, 8]);
        let pres_v = add_val(&mut g, "pres_v", DataType::Float16, &[1, 2, 6, 8]);

        let mut attn = Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
            vec![out, pres_k, pres_v],
        );
        attn.attributes
            .insert("is_causal".into(), Attribute::Int(1));
        g.insert_node(attn);
        g.set_inputs(vec![q, k, v, pk, pv]);
        g.set_outputs(vec![out, pres_k, pres_v]);

        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let ctx = QnnSharedContext::new(rt).unwrap();
        let parts = partition_graph(&ctx, &g, None, false).unwrap();
        let _k = compile_partition(&ctx, &g, None, &parts[0], "attn".into()).unwrap();

        let ops = tel.lock().unwrap().ops_added.clone();
        assert!(ops.contains(&"Concat".to_string()));
        assert!(
            !ops.contains(&"Tile".to_string()),
            "zero-copy 4-D broadcast GQA must not emit Tile copies: {ops:?}"
        );
        assert!(ops.contains(&"Reshape".to_string()));
        assert!(ops.contains(&"Softmax".to_string()));
        assert_eq!(ops.iter().filter(|o| o.as_str() == "MatMul").count(), 2);
    }

    #[test]
    fn convex_partitioning_splits_around_backend_rejected_op() {
        // Add -> Relu (rejected by mock) -> Mul: must produce 2 acyclic QNN partitions!
        let mut g = Graph::new();
        g.ensure_opset_import("", 21);
        let a = add_val(&mut g, "a", DataType::Float32, &[1, 4]);
        let b = add_val(&mut g, "b", DataType::Float32, &[1, 4]);
        let c = add_val(&mut g, "c", DataType::Float32, &[1, 4]);
        let t1 = add_val(&mut g, "t1", DataType::Float32, &[1, 4]);
        let t2 = add_val(&mut g, "t2", DataType::Float32, &[1, 4]);
        let y = add_val(&mut g, "y", DataType::Float32, &[1, 4]);

        add_op(&mut g, "Add", vec![Some(a), Some(b)], vec![Some(t1)]);
        add_op(&mut g, "Relu", vec![Some(t1)], vec![Some(t2)]);
        add_op(&mut g, "Mul", vec![Some(t2), Some(c)], vec![Some(y)]);
        g.set_inputs(vec![a, b, c]);
        g.set_outputs(vec![y]);

        let (rt, _) = mock_runtime(QnnConfig::htp(), false, true, false);
        let ctx = QnnSharedContext::new(rt).unwrap();
        let parts = partition_graph(&ctx, &g, None, true).unwrap();
        assert_eq!(
            parts.len(),
            2,
            "must split into 2 convex partitions around Relu"
        );
        assert_eq!(parts[0].node_ids.len(), 1);
        assert_eq!(parts[1].node_ids.len(), 1);
    }

    #[test]
    fn provider_save_and_load_ep_context_round_trip() {
        let (rt, telemetry) = mock_runtime(
            QnnConfig::htp().with_htp(|h| h.performance_mode = HtpPerformanceMode::Disabled),
            false,
            false,
            false,
        );
        let shared = QnnSharedContext::new(rt).unwrap();
        let g = build_linear_graph(1, 2, 2, &[1.0, 0.0, 0.0, 1.0], &[0.0, 0.0]);
        let parts = partition_graph(&shared, &g, None, false).unwrap();
        let _k = compile_partition(&shared, &g, None, &parts[0], "ctx_g".into()).unwrap();

        let mut ep = QnnExecutionProvider::with_shared_context(shared, None);
        assert_eq!(ep.name(), "qnn_htp_ep");
        assert!(ep.context_source_keys().contains(&"QnnHtp".to_string()));
        let saved = ep.save_context().unwrap();
        assert!(!saved.data.is_empty());
        assert!(saved.device_fingerprint.contains("QnnHtp"));

        ep.load_context(&saved).unwrap();
        let reloaded = ep.shared_context().unwrap();
        assert!(reloaded.retrieve_graph("ctx_g").is_ok());

        let group = nxrt_ep_api::SharedWeightGroup::new("restored-qnn");
        ep.attach_shared_weight_group(&group).unwrap();
        let sibling = QnnExecutionProvider::new(QnnConfig::htp());
        sibling.attach_shared_weight_group(&group).unwrap();
        assert!(Arc::ptr_eq(&sibling.shared_context().unwrap(), &reloaded));

        let err = ep.load_context(&saved).unwrap_err().to_string();
        assert!(err.contains("restore the context before joining"), "{err}");
        assert_eq!(telemetry.lock().unwrap().contexts_from_binary, 1);
        ep.shutdown().unwrap();
        assert!(Arc::ptr_eq(&ep.shared_context().unwrap(), &reloaded));
    }

    #[test]
    fn shared_weight_group_rejects_a_different_qnn_context() {
        let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
        let canonical = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
        let other = QnnSharedContext::new(rt).unwrap();
        let first = QnnExecutionProvider::with_shared_context(canonical, Some("ar64"));
        let conflicting =
            QnnExecutionProvider::with_shared_context(Arc::clone(&other), Some("ar1"));
        let group = nxrt_ep_api::SharedWeightGroup::new("qnn-conflict");

        first.attach_shared_weight_group(&group).unwrap();
        let err = conflicting
            .attach_shared_weight_group(&group)
            .unwrap_err()
            .to_string();
        assert!(err.contains("qnn-conflict"), "{err}");
        assert!(err.contains("already owns a different context"), "{err}");
        assert!(Arc::ptr_eq(&conflicting.shared_context().unwrap(), &other));
        assert_eq!(group.active_session_count(), 1);
        assert_eq!(
            group.ep_context_profiles(&first.shared_weight_namespace(), "qnn_shared_context"),
            ["ar64"]
        );
        drop(first);
        assert_eq!(group.stats().ep_shared_contexts, 0);
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession with CPU thread pool")]
    fn session_builder_runs_qnn_execution_provider_end_to_end() {
        // Verify full `nxrt_session::SessionBuilder` integration using two
        // sessions sharing ONE `QnnSharedContext`!
        let (rt, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
        let shared = QnnSharedContext::new(rt).unwrap();

        let w = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![10.0f32, 20.0];

        let g_prefill = build_linear_graph(2, 2, 2, &w, &b);
        let g_decode = build_linear_graph(1, 2, 2, &w, &b);

        let ep_prefill = Arc::new(QnnExecutionProvider::with_shared_context(
            Arc::clone(&shared),
            Some("prefill"),
        ));
        let ep_decode = Arc::new(QnnExecutionProvider::new(
            QnnConfig::htp().with_graph_name_prefix("decode"),
        ));
        let group = nxrt_ep_api::SharedWeightGroup::new("qnn-profiles");

        let weights = Arc::new(nxrt_loader::WeightStore::default());
        let mut sess_prefill = nxrt_session::SessionBuilder::new()
            .execution_provider(ep_prefill)
            .weight_sharing_group(&group)
            .model_graph(g_prefill, Arc::clone(&weights))
            .build()
            .unwrap();
        let mut sess_decode = nxrt_session::SessionBuilder::new()
            .execution_provider(ep_decode)
            .weight_sharing_group(&group)
            .model_graph(g_decode, weights)
            .build()
            .unwrap();

        assert_eq!(telemetry.lock().unwrap().context_created, 1);
        assert_eq!(group.stats().ep_shared_contexts, 1);
        assert_eq!(shared.stats().unique_weights, 2);
        assert_eq!(shared.stats().deduplicated_weight_hits, 2);

        let inp_decode = nxrt_session::Tensor::from_f32(&[1, 1, 2], &[2.0, 3.0]).unwrap();
        let out_decode = sess_decode.run(&[("x", &inp_decode)]).unwrap();
        let vals = out_decode[0].to_vec_f32();
        // [2, 3] * [[1, 2], [3, 4]] + [10, 20] = [2+9+10, 4+12+20] = [21, 36].
        assert_eq!(vals, vec![21.0, 36.0]);

        let inp_prefill =
            nxrt_session::Tensor::from_f32(&[1, 2, 2], &[1.0, 0.0, 0.0, 1.0]).unwrap();
        let out_prefill = sess_prefill.run(&[("x", &inp_prefill)]).unwrap();
        assert_eq!(out_prefill[0].to_vec_f32(), vec![11.0, 22.0, 13.0, 24.0]);
        drop((out_prefill, sess_prefill));
        assert_eq!(group.stats().ep_shared_contexts, 1);
        drop((out_decode, sess_decode));
        assert_eq!(group.stats().ep_shared_contexts, 0);
    }

    #[test]
    fn standard_onnx_llm_op_suite_lowers_and_validates() {
        let mut g = Graph::new();
        g.ensure_opset_import("", 23);

        let ids = add_val(&mut g, "ids", DataType::Int32, &[1, 2]);
        let table = add_f32_initializer(&mut g, "emb", &[4, 8], &[0.5f32; 32]);
        let h0 = add_val(&mut g, "h0", DataType::Float32, &[1, 2, 8]);
        let mut gather = Node::new(NodeId(0), "Gather", vec![Some(table), Some(ids)], vec![h0]);
        gather.attributes.insert("axis".into(), Attribute::Int(0));
        g.insert_node(gather);

        let gamma = add_f32_initializer(&mut g, "gamma", &[8], &[1.0f32; 8]);
        let h1 = add_val(&mut g, "h1", DataType::Float32, &[1, 2, 8]);
        let mut rms = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(h0), Some(gamma)],
            vec![h1],
        );
        rms.attributes.insert("axis".into(), Attribute::Int(-1));
        rms.attributes
            .insert("epsilon".into(), Attribute::Float(1e-6));
        g.insert_node(rms);

        let h2 = add_val(&mut g, "h2", DataType::Float32, &[1, 2, 8]);
        add_op(&mut g, "Silu", vec![Some(h1)], vec![Some(h2)]);

        let h3 = add_val(&mut g, "h3", DataType::Float32, &[1, 2, 8]);
        add_op(&mut g, "Gelu", vec![Some(h2)], vec![Some(h3)]);

        let h4 = add_val(&mut g, "h4", DataType::Float32, &[1, 2, 4, 2]);
        let shape_c = add_val(&mut g, "sh", DataType::Int64, &[4]);
        let sh_bytes: Vec<u8> = [1i64, 2, 4, 2]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        set_inline_init(&mut g, shape_c, DataType::Int64, vec![4], sh_bytes);
        add_op(
            &mut g,
            "Reshape",
            vec![Some(h3), Some(shape_c)],
            vec![Some(h4)],
        );

        let h5 = add_val(&mut g, "h5", DataType::Float32, &[1, 4, 2, 2]);
        let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(h4)], vec![h5]);
        tr.attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
        g.insert_node(tr);

        let s0 = add_val(&mut g, "s0", DataType::Float32, &[1, 2, 2, 2]);
        let s1 = add_val(&mut g, "s1", DataType::Float32, &[1, 2, 2, 2]);
        let mut split = Node::new(NodeId(0), "Split", vec![Some(h5)], vec![s0, s1]);
        split.attributes.insert("axis".into(), Attribute::Int(1));
        g.insert_node(split);

        let cat = add_val(&mut g, "cat", DataType::Float32, &[1, 4, 2, 2]);
        let mut concat = Node::new(NodeId(0), "Concat", vec![Some(s0), Some(s1)], vec![cat]);
        concat.attributes.insert("axis".into(), Attribute::Int(1));
        g.insert_node(concat);

        let sl_starts = add_val(&mut g, "starts", DataType::Int64, &[1]);
        set_inline_init(
            &mut g,
            sl_starts,
            DataType::Int64,
            vec![1],
            0i64.to_le_bytes().to_vec(),
        );
        let sl_ends = add_val(&mut g, "ends", DataType::Int64, &[1]);
        set_inline_init(
            &mut g,
            sl_ends,
            DataType::Int64,
            vec![1],
            2i64.to_le_bytes().to_vec(),
        );
        let sl_axes = add_val(&mut g, "axes", DataType::Int64, &[1]);
        set_inline_init(
            &mut g,
            sl_axes,
            DataType::Int64,
            vec![1],
            1i64.to_le_bytes().to_vec(),
        );
        let sl_out = add_val(&mut g, "sl_out", DataType::Float32, &[1, 2, 2, 2]);
        add_op(
            &mut g,
            "Slice",
            vec![Some(cat), Some(sl_starts), Some(sl_ends), Some(sl_axes)],
            vec![Some(sl_out)],
        );

        let reps = add_val(&mut g, "reps", DataType::Int64, &[4]);
        let reps_b: Vec<u8> = [1i64, 2, 1, 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        set_inline_init(&mut g, reps, DataType::Int64, vec![4], reps_b);
        let tiled = add_val(&mut g, "tiled", DataType::Float32, &[1, 4, 2, 2]);
        add_op(
            &mut g,
            "Tile",
            vec![Some(sl_out), Some(reps)],
            vec![Some(tiled)],
        );

        let probs = add_val(&mut g, "probs", DataType::Float32, &[1, 4, 2, 2]);
        let mut sm = Node::new(NodeId(0), "Softmax", vec![Some(tiled)], vec![probs]);
        sm.attributes.insert("axis".into(), Attribute::Int(-1));
        g.insert_node(sm);

        let cast_out = add_val(&mut g, "cast_out", DataType::Float16, &[1, 4, 2, 2]);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(probs)], vec![cast_out]);
        cast.attributes.insert("to".into(), Attribute::Int(10)); // FLOAT16
        g.insert_node(cast);

        g.set_inputs(vec![ids]);
        g.set_outputs(vec![cast_out]);

        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let ctx = QnnSharedContext::new(rt).unwrap();
        let parts = partition_graph(&ctx, &g, None, false).unwrap();
        assert_eq!(parts.len(), 1);
        let _k = compile_partition(&ctx, &g, None, &parts[0], "llm_suite".into()).unwrap();

        let ops = tel.lock().unwrap().ops_added.clone();
        for expected in [
            "Gather",
            "RmsNorm",
            "Sigmoid",
            "ElementWiseMultiply",
            "Gelu",
            "Reshape",
            "Transpose",
            "Split",
            "Concat",
            "StridedSlice",
            "Tile",
            "Softmax",
            "Cast",
        ] {
            assert!(
                ops.iter().any(|o| o == expected),
                "expected QNN op {expected} in {ops:?}"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession with CPU thread pool")]
    fn hybrid_qnn_partitions_dispatch_through_their_actual_backend() {
        // HTP owns Add/Mul, rejects Relu, and neither QNN backend lowers Sign.
        let mut g = Graph::new();
        g.ensure_opset_import("", 21);
        let a = add_val(&mut g, "a", DataType::Float32, &[1, 4]);
        let b = add_val(&mut g, "b", DataType::Float32, &[1, 4]);
        let c = add_val(&mut g, "c", DataType::Float32, &[1, 4]);
        let t1 = add_val(&mut g, "t1", DataType::Float32, &[1, 4]);
        let t2 = add_val(&mut g, "t2", DataType::Float32, &[1, 4]);
        let y = add_val(&mut g, "y", DataType::Float32, &[1, 4]);
        let signs = add_val(&mut g, "signs", DataType::Float32, &[1, 4]);
        add_op(&mut g, "Add", vec![Some(a), Some(b)], vec![Some(t1)]);
        add_op(&mut g, "Relu", vec![Some(t1)], vec![Some(t2)]);
        add_op(&mut g, "Mul", vec![Some(t2), Some(c)], vec![Some(y)]);
        add_op(&mut g, "Sign", vec![Some(t1)], vec![Some(signs)]);
        g.set_inputs(vec![a, b, c]);
        g.set_outputs(vec![y, signs]);

        let ta = nxrt_session::Tensor::from_f32(&[1, 4], &[-5.0, 1.0, -2.0, 3.0]).unwrap();
        let tb = nxrt_session::Tensor::from_f32(&[1, 4], &[1.0, 2.0, 1.0, 4.0]).unwrap();
        let tc = nxrt_session::Tensor::from_f32(&[1, 4], &[10.0, 10.0, 10.0, 10.0]).unwrap();

        for use_gpu in [false, true] {
            let (htp, htp_telemetry) = mock_runtime(QnnConfig::htp(), false, true, false);
            let htp = QnnSharedContext::new(htp).unwrap();
            let cpu: Arc<dyn ExecutionProvider> =
                Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
            let (fallback, gpu_telemetry): (Arc<dyn ExecutionProvider>, _) = if use_gpu {
                let (gpu, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
                let gpu = QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(gpu).unwrap(),
                    None,
                )
                .with_host_fallback(cpu)
                .unwrap();
                (Arc::new(gpu), Some(telemetry))
            } else {
                (cpu, None)
            };
            let ep = QnnExecutionProvider::with_shared_context(htp, None)
                .with_host_fallback(fallback)
                .unwrap();
            let mut session = nxrt_session::SessionBuilder::new()
                .execution_provider(Arc::new(ep))
                .model_graph(g.clone(), Arc::new(nxrt_loader::WeightStore::default()))
                .build()
                .unwrap();

            let out = session.run(&[("a", &ta), ("b", &tb), ("c", &tc)]).unwrap();
            assert_eq!(out[0].to_vec_f32(), [0.0, 30.0, 0.0, 70.0]);
            assert_eq!(out[1].to_vec_f32(), [-1.0, 1.0, -1.0, 1.0]);
            assert_eq!(htp_telemetry.lock().unwrap().graphs_executed, 2);
            if let Some(telemetry) = gpu_telemetry {
                assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
                assert!(session.graph().nodes().values().any(|node| {
                    crate::compiled_qnn_backend(node) == Some(QnnBackendKind::Gpu)
                }));
            }
        }
    }

    #[test]
    fn opset29_qdq_attention_and_layer2_shared_weight_group_integration() {
        // 1. Verify EpHardwareProfile self-description for both HTP and GPU.
        let htp_ep = QnnExecutionProvider::new(QnnConfig::htp());
        let htp_prof = htp_ep.hardware_profile().expect("HTP hardware profile");
        assert_eq!(
            htp_prof.dynamic_shape_support,
            nxrt_cost_model::DynamicShapeSupport::FixedOnly
        );
        assert_eq!(htp_prof.max_tensor_rank, Some(4));
        assert!(htp_prof.supports_weight_sharing);
        assert_eq!(
            htp_prof.preferred_quantization[0],
            nxrt_cost_model::QuantizationFormat::Int4Block
        );

        let gpu_ep = QnnExecutionProvider::new(QnnConfig::gpu());
        let gpu_prof = gpu_ep.hardware_profile().expect("GPU hardware profile");
        assert_eq!(
            gpu_prof.preferred_quantization[0],
            nxrt_cost_model::QuantizationFormat::Float16
        );

        // 2. Verify ONNX opset 29 graph (`DequantizeLinear-28/29` block_size=32 + `RMSNormalization` + `Attention`).
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();

        let mut g29 = Graph::new();
        g29.ensure_opset_import("", 29);
        let x = add_val(&mut g29, "x", DataType::Float16, &[1, 2, 32]);
        let gamma = add_val(&mut g29, "gamma", DataType::Float16, &[32]);
        let gamma_bytes: Vec<u8> = [1.0f32; 32]
            .iter()
            .flat_map(|&v| crate::lowering::attention::f32_to_f16_le(v))
            .collect();
        set_inline_init(&mut g29, gamma, DataType::Float16, vec![32], gamma_bytes);
        let normed = add_val(&mut g29, "normed", DataType::Float16, &[1, 2, 32]);
        let mut rms = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(x), Some(gamma)],
            vec![normed],
        );
        rms.attributes.insert("axis".into(), Attribute::Int(-1));
        g29.insert_node(rms);

        let w = add_val(&mut g29, "w_i4", DataType::Int4, &[32, 16]);
        set_inline_init(
            &mut g29,
            w,
            DataType::Int4,
            vec![32, 16],
            vec![0x11u8; 32 * 16 / 2],
        );
        let s = add_val(&mut g29, "w_s", DataType::Float16, &[1, 16]);
        let s_bytes: Vec<u8> = [0.25f32; 16]
            .iter()
            .flat_map(|&v| crate::lowering::attention::f32_to_f16_le(v))
            .collect();
        set_inline_init(&mut g29, s, DataType::Float16, vec![1, 16], s_bytes);
        let w_fp = add_val(&mut g29, "w_fp", DataType::Float16, &[32, 16]);
        let mut dq = Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(w), Some(s)],
            vec![w_fp],
        );
        dq.attributes.insert("axis".into(), Attribute::Int(0));
        dq.attributes
            .insert("block_size".into(), Attribute::Int(32));
        g29.insert_node(dq);

        let out = add_val(&mut g29, "out", DataType::Float16, &[1, 2, 16]);
        add_op(
            &mut g29,
            "MatMul",
            vec![Some(normed), Some(w_fp)],
            vec![Some(out)],
        );
        g29.set_inputs(vec![x]);
        g29.set_outputs(vec![out]);

        let parts = partition_graph(&shared, &g29, None, false).unwrap();
        let _k = compile_partition(&shared, &g29, None, &parts[0], "opset29_graph".into()).unwrap();
        let ops = tel.lock().unwrap().ops_added.clone();
        assert_eq!(ops, vec!["RmsNorm", "MatMul"]);

        // 3. Verify `attach_shared_weight_group` binds two providers to ONE `QnnSharedContext`.
        let group = nxrt_ep_api::SharedWeightGroup::new("qnn-layer2-group");
        let ep1 = Arc::new(QnnExecutionProvider::with_shared_context(
            Arc::clone(&shared),
            Some("ar64"),
        ));
        let ep2 = Arc::new(QnnExecutionProvider::new(
            QnnConfig::htp().with_graph_name_prefix("ar1"),
        ));
        ep1.attach_shared_weight_group(&group).unwrap();
        ep2.attach_shared_weight_group(&group).unwrap();
        assert!(Arc::ptr_eq(
            &ep1.shared_context().unwrap(),
            &ep2.shared_context().unwrap()
        ));
        assert_eq!(group.stats().ep_shared_contexts, 1);
    }

    #[test]
    fn dynamic_htp_power_switching_dlbc_and_zero_alloc_repeated_execute() {
        let cfg = QnnConfig::htp().with_htp(|h| {
            h.performance_mode = HtpPerformanceMode::Burst;
            h.share_resources = true;
            h.io_mem_estimation = true;
            h.enable_dlbc = true;
            h.enable_dlbc_weights = true;
            h.vtcm_size_mb = Some(8);
            h.num_hvx_threads = Some(4);
        });
        let (rt, tel) = mock_runtime(cfg, false, false, false);
        assert_eq!(rt.htp_performance_mode(), HtpPerformanceMode::Burst);
        assert!(rt.has_htp_perf_vote());
        assert_eq!(tel.lock().unwrap().last_rpc_polling_time, Some(9999));

        // Drop to PowerSaver between requests: RPC polling drops to 0 and SVS clocks apply.
        assert!(
            rt.set_htp_performance_mode(HtpPerformanceMode::PowerSaver)
                .unwrap()
        );
        assert_eq!(rt.htp_performance_mode(), HtpPerformanceMode::PowerSaver);
        assert_eq!(tel.lock().unwrap().last_rpc_polling_time, Some(0));
        assert_eq!(
            tel.lock().unwrap().last_dcvs_v3.unwrap().powerMode,
            QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE
        );

        // Live RPC timing tweak without recreating context.
        assert!(rt.set_htp_rpc_timing(50, 2000).unwrap());
        assert_eq!(tel.lock().unwrap().last_rpc_control_latency, Some(50));
        assert_eq!(tel.lock().unwrap().last_rpc_polling_time, Some(2000));

        // Release power vote completely while idle, then re-acquire Burst on next request.
        rt.release_htp_power_vote().unwrap();
        assert!(!rt.has_htp_perf_vote());
        assert_eq!(tel.lock().unwrap().perf_power_config_destroyed, 1);
        assert!(
            rt.set_htp_performance_mode(HtpPerformanceMode::Burst)
                .unwrap()
        );
        assert!(rt.has_htp_perf_vote());
        assert_eq!(tel.lock().unwrap().perf_power_config_created, 2);

        // Verify steady-state repeated execute_raw reuses PreparedRawIo cleanly & updates stats.
        let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
        let w: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0];
        let b: Vec<f32> = vec![2.0, 3.0];
        let g = build_linear_graph(1, 2, 2, &w, &b);
        let parts = partition_graph(&shared, &g, None, false).unwrap();
        let k = compile_partition(&shared, &g, None, &parts[0], "zero_alloc_g".into()).unwrap();
        let bin = shared.serialize_binary().unwrap();
        let stats = shared.stats();
        assert!(stats.unique_weight_bytes >= 24);
        assert_eq!(stats.last_serialized_binary_bytes, Some(bin.len()));

        for step in 0..8u32 {
            let x = [step as f32, (step + 1) as f32];
            let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut y_bytes = [0u8; 8];
            k.execute_raw(&[&x_bytes], &mut [&mut y_bytes]).unwrap();
            let y0 = f32::from_le_bytes(y_bytes[0..4].try_into().unwrap());
            let y1 = f32::from_le_bytes(y_bytes[4..8].try_into().unwrap());
            assert!((y0 - (x[0] + 2.0)).abs() < 1e-5);
            assert!((y1 - (x[1] + 3.0)).abs() < 1e-5);
        }
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn vision_multimodal_conv2d_pool_norm_resize_attention_lowers() {
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
        let mut g = Graph::new();
        g.ensure_opset_import("", 23);

        // Input image [1, 3, 8, 8] -> Conv2d(3->4, 3x3, pad=1) -> BatchNorm -> HardSwish
        // -> MaxPool(2x2) -> DepthWiseConv2d(4->4, 3x3, g=4, pad=1) -> Resize(8x8 linear)
        // -> Clip(0, 6) -> GlobalAveragePool -> Flatten -> LayerNorm
        let x = add_val(&mut g, "img", DataType::Float32, &[1, 3, 8, 8]);
        let w1 = add_val(&mut g, "w1", DataType::Float32, &[4, 3, 3, 3]);
        set_inline_init(
            &mut g,
            w1,
            DataType::Float32,
            vec![4, 3, 3, 3],
            f32_bytes(&vec![0.1; 4 * 3 * 3 * 3]),
        );
        let b1 = add_val(&mut g, "b1", DataType::Float32, &[4]);
        set_inline_init(&mut g, b1, DataType::Float32, vec![4], f32_bytes(&[0.0; 4]));
        let c1 = add_val(&mut g, "c1", DataType::Float32, &[1, 4, 8, 8]);
        let mut conv1 = Node::new(
            NodeId(0),
            "Conv",
            vec![Some(x), Some(w1), Some(b1)],
            vec![c1],
        );
        conv1
            .attributes
            .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
        g.insert_node(conv1);

        let bn_s = add_val(&mut g, "bn_s", DataType::Float32, &[4]);
        let bn_b = add_val(&mut g, "bn_b", DataType::Float32, &[4]);
        let bn_m = add_val(&mut g, "bn_m", DataType::Float32, &[4]);
        let bn_v = add_val(&mut g, "bn_v", DataType::Float32, &[4]);
        set_inline_init(
            &mut g,
            bn_s,
            DataType::Float32,
            vec![4],
            f32_bytes(&[1.0; 4]),
        );
        set_inline_init(
            &mut g,
            bn_b,
            DataType::Float32,
            vec![4],
            f32_bytes(&[0.0; 4]),
        );
        set_inline_init(
            &mut g,
            bn_m,
            DataType::Float32,
            vec![4],
            f32_bytes(&[0.0; 4]),
        );
        set_inline_init(
            &mut g,
            bn_v,
            DataType::Float32,
            vec![4],
            f32_bytes(&[1.0; 4]),
        );
        let bn_out = add_val(&mut g, "bn_out", DataType::Float32, &[1, 4, 8, 8]);
        add_op(
            &mut g,
            "BatchNormalization",
            vec![Some(c1), Some(bn_s), Some(bn_b), Some(bn_m), Some(bn_v)],
            vec![Some(bn_out)],
        );

        let hswish = add_val(&mut g, "hswish", DataType::Float32, &[1, 4, 8, 8]);
        add_op(&mut g, "HardSwish", vec![Some(bn_out)], vec![Some(hswish)]);

        let pooled = add_val(&mut g, "pooled", DataType::Float32, &[1, 4, 4, 4]);
        let mut mp = Node::new(NodeId(0), "MaxPool", vec![Some(hswish)], vec![pooled]);
        mp.attributes
            .insert("kernel_shape".into(), Attribute::Ints(vec![2, 2]));
        mp.attributes
            .insert("strides".into(), Attribute::Ints(vec![2, 2]));
        g.insert_node(mp);

        let wdw = add_val(&mut g, "wdw", DataType::Float32, &[4, 1, 3, 3]);
        set_inline_init(
            &mut g,
            wdw,
            DataType::Float32,
            vec![4, 1, 3, 3],
            f32_bytes(&[0.1; 4 * 3 * 3]),
        );
        let dw_out = add_val(&mut g, "dw_out", DataType::Float32, &[1, 4, 4, 4]);
        let mut dw = Node::new(
            NodeId(0),
            "Conv",
            vec![Some(pooled), Some(wdw)],
            vec![dw_out],
        );
        dw.attributes.insert("group".into(), Attribute::Int(4));
        dw.attributes
            .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
        g.insert_node(dw);

        let resized = add_val(&mut g, "resized", DataType::Float32, &[1, 4, 8, 8]);
        let mut rsz = Node::new(NodeId(0), "Resize", vec![Some(dw_out)], vec![resized]);
        rsz.attributes
            .insert("mode".into(), Attribute::String("linear".into()));
        g.insert_node(rsz);

        let cmin = add_val(&mut g, "cmin", DataType::Float32, &[1]);
        let cmax = add_val(&mut g, "cmax", DataType::Float32, &[1]);
        set_inline_init(&mut g, cmin, DataType::Float32, vec![1], f32_bytes(&[0.0]));
        set_inline_init(&mut g, cmax, DataType::Float32, vec![1], f32_bytes(&[6.0]));
        let clipped = add_val(&mut g, "clipped", DataType::Float32, &[1, 4, 8, 8]);
        add_op(
            &mut g,
            "Clip",
            vec![Some(resized), Some(cmin), Some(cmax)],
            vec![Some(clipped)],
        );

        let gap = add_val(&mut g, "gap", DataType::Float32, &[1, 4, 1, 1]);
        add_op(
            &mut g,
            "GlobalAveragePool",
            vec![Some(clipped)],
            vec![Some(gap)],
        );

        let flat = add_val(&mut g, "flat", DataType::Float32, &[1, 4]);
        add_op(&mut g, "Flatten", vec![Some(gap)], vec![Some(flat)]);

        let ln_s = add_val(&mut g, "ln_s", DataType::Float32, &[4]);
        set_inline_init(
            &mut g,
            ln_s,
            DataType::Float32,
            vec![4],
            f32_bytes(&[1.0; 4]),
        );
        let out = add_val(&mut g, "out", DataType::Float32, &[1, 4]);
        add_op(
            &mut g,
            "LayerNormalization",
            vec![Some(flat), Some(ln_s)],
            vec![Some(out)],
        );

        g.set_inputs(vec![x]);
        g.set_outputs(vec![out]);

        let parts = partition_graph(&shared, &g, None, false).unwrap();
        assert_eq!(
            parts.len(),
            1,
            "entire vision pipeline must form one QNN partition"
        );
        let _k = compile_partition(&shared, &g, None, &parts[0], "vision_pipe".into()).unwrap();
        let ops = tel.lock().unwrap().ops_added.clone();
        for expected in [
            "Conv2d",
            "Batchnorm",
            "HardSwish",
            "PoolMax2d",
            "DepthWiseConv2d",
            "Resize",
            "ReluMinMax",
            "ReduceMean",
            "Reshape",
            "LayerNorm",
        ] {
            assert!(
                ops.iter().any(|o| o == expected),
                "missing {expected} in {ops:?}"
            );
        }
    }

    #[test]
    fn audio_and_general_ops_conv1d_inorm_pad_reduce_compare_lower() {
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
        let mut g = Graph::new();
        g.ensure_opset_import("", 23);

        // Audio front-end: [1, 4, 16] -> Pad -> Conv1d -> InstanceNorm -> LeakyRelu -> Elu
        // -> HardSigmoid -> ConvTranspose(1d) -> ReduceMax -> ArgMax
        let x = add_val(&mut g, "mel", DataType::Float32, &[1, 4, 16]);
        let pads = add_val(&mut g, "pads", DataType::Int64, &[6]);
        set_inline_init(
            &mut g,
            pads,
            DataType::Int64,
            vec![6],
            [0i64, 0, 1, 0, 0, 1]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        );
        let padded = add_val(&mut g, "padded", DataType::Float32, &[1, 4, 18]);
        add_op(&mut g, "Pad", vec![Some(x), Some(pads)], vec![Some(padded)]);

        let w1d = add_val(&mut g, "w1d", DataType::Float32, &[8, 4, 3]);
        set_inline_init(
            &mut g,
            w1d,
            DataType::Float32,
            vec![8, 4, 3],
            f32_bytes(&vec![0.05; 8 * 4 * 3]),
        );
        let c1d = add_val(&mut g, "c1d", DataType::Float32, &[1, 8, 16]);
        add_op(
            &mut g,
            "Conv",
            vec![Some(padded), Some(w1d)],
            vec![Some(c1d)],
        );

        let ins = add_val(&mut g, "ins", DataType::Float32, &[8]);
        let inb = add_val(&mut g, "inb", DataType::Float32, &[8]);
        set_inline_init(
            &mut g,
            ins,
            DataType::Float32,
            vec![8],
            f32_bytes(&[1.0; 8]),
        );
        set_inline_init(
            &mut g,
            inb,
            DataType::Float32,
            vec![8],
            f32_bytes(&[0.0; 8]),
        );
        let inorm = add_val(&mut g, "inorm", DataType::Float32, &[1, 8, 16]);
        add_op(
            &mut g,
            "InstanceNormalization",
            vec![Some(c1d), Some(ins), Some(inb)],
            vec![Some(inorm)],
        );

        let lr = add_val(&mut g, "lr", DataType::Float32, &[1, 8, 16]);
        add_op(&mut g, "LeakyRelu", vec![Some(inorm)], vec![Some(lr)]);

        let elu = add_val(&mut g, "elu", DataType::Float32, &[1, 8, 16]);
        add_op(&mut g, "Elu", vec![Some(lr)], vec![Some(elu)]);

        let hs = add_val(&mut g, "hs", DataType::Float32, &[1, 8, 16]);
        add_op(&mut g, "HardSigmoid", vec![Some(elu)], vec![Some(hs)]);

        let wt = add_val(&mut g, "wt", DataType::Float32, &[8, 4, 3]);
        set_inline_init(
            &mut g,
            wt,
            DataType::Float32,
            vec![8, 4, 3],
            f32_bytes(&vec![0.05; 8 * 4 * 3]),
        );
        let tc = add_val(&mut g, "tc", DataType::Float32, &[1, 4, 18]);
        add_op(
            &mut g,
            "ConvTranspose",
            vec![Some(hs), Some(wt)],
            vec![Some(tc)],
        );

        let fl = add_val(&mut g, "fl", DataType::Float32, &[1, 4, 18]);
        add_op(&mut g, "Floor", vec![Some(tc)], vec![Some(fl)]);

        let mx = add_val(&mut g, "mx", DataType::Float32, &[1, 4, 18]);
        add_op(&mut g, "Max", vec![Some(tc), Some(fl)], vec![Some(mx)]);

        let rmax = add_val(&mut g, "rmax", DataType::Float32, &[1, 4, 1]);
        let mut rm = Node::new(NodeId(0), "ReduceMax", vec![Some(mx)], vec![rmax]);
        rm.attributes
            .insert("axes".into(), Attribute::Ints(vec![-1]));
        g.insert_node(rm);

        let argm = add_val(&mut g, "argm", DataType::Int64, &[1, 1, 1]);
        let mut am = Node::new(NodeId(0), "ArgMax", vec![Some(rmax)], vec![argm]);
        am.attributes.insert("axis".into(), Attribute::Int(1));
        g.insert_node(am);

        g.set_inputs(vec![x]);
        g.set_outputs(vec![argm]);

        let parts = partition_graph(&shared, &g, None, false).unwrap();
        assert_eq!(
            parts.len(),
            1,
            "entire audio/general pipeline must form one QNN partition"
        );
        let _k = compile_partition(&shared, &g, None, &parts[0], "audio_pipe".into()).unwrap();
        let ops = tel.lock().unwrap().ops_added.clone();
        for expected in [
            "Pad",
            "Conv2d",
            "InstanceNorm",
            "Prelu",
            "Elu",
            "TransposeConv1d",
            "ElementWiseFloor",
            "ElementWiseMaximum",
            "ReduceMax",
            "Argmax",
        ] {
            assert!(
                ops.iter().any(|o| o == expected),
                "missing {expected} in {ops:?}"
            );
        }
    }
}
