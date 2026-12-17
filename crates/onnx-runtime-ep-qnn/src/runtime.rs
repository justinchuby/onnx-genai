//! Safe RAII wrappers for QNN backend, device, HTP performance infrastructure (DCVS v3),
//! `backendValidateOpConfig`, and `QnnSystemContext` binary metadata inspection.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use crate::config::{HtpPerformanceMode, QnnBackendKind, QnnConfig, QnnLogLevel};
use crate::error::{QnnError, Result};
use crate::ffi::{
    DCVS_VOLTAGE_VCORNER_NOM, DCVS_VOLTAGE_VCORNER_SVS, DCVS_VOLTAGE_VCORNER_TURBO,
    DCVS_VOLTAGE_VCORNER_TURBO_PLUS, QNN_BACKEND_CONFIG_OPTION_CUSTOM,
    QNN_GPU_BACKEND_CONFIG_OPTION_ENABLE_TUNING_MODE,
    QNN_GPU_BACKEND_CONFIG_OPTION_PERFORMANCE_CACHE_DIR, QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF,
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3,
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY,
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE, QNN_LOG_LEVEL_DEBUG,
    QNN_LOG_LEVEL_ERROR, QNN_LOG_LEVEL_INFO, QNN_LOG_LEVEL_VERBOSE, QNN_LOG_LEVEL_WARN,
    QNN_SUCCESS, QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1,
    QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2, QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3,
    QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1, QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2,
    QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3, Qnn_ApiVersion_t, Qnn_BackendHandle_t,
    Qnn_DeviceHandle_t, Qnn_ErrorHandle_t, Qnn_LogHandle_t, Qnn_OpConfig_t, Qnn_Version_t,
    QnnBackend_Config_t, QnnBackend_ConfigUnion_t, QnnDevice_Infrastructure_t,
    QnnGpuBackend_CustomConfig_t, QnnGpuBackend_CustomConfigUnion_t, QnnHtpDevice_Infrastructure_t,
    QnnHtpDevice_PerfInfrastructure_t, QnnHtpPerfInfrastructure_DcvsV3_t,
    QnnHtpPerfInfrastructure_PowerConfig_t, QnnHtpPerfInfrastructure_PowerConfigUnion_t,
    QnnInterfaceV2_t, QnnSystemContext_BinaryInfo_t, QnnSystemContext_GraphInfo_t,
    QnnSystemContext_Handle_t,
};
use crate::loader::{QnnLibrary, QnnSystemLibrary};
use crate::rpcmem::RpcMemLoader;

/// Active HTP DCVS v3 power vote; destroys its power config ID on Drop.
struct HtpPerfVote {
    perf_infra: QnnHtpDevice_PerfInfrastructure_t,
    power_config_id: u32,
}

// SAFETY: `QnnHtpDevice_PerfInfrastructure_t` holds C function pointers from `QnnHtp`.
unsafe impl Send for HtpPerfVote {}
unsafe impl Sync for HtpPerfVote {}

impl Drop for HtpPerfVote {
    fn drop(&mut self) {
        if let Some(destroy_fn) = self.perf_infra.destroyPowerConfigId {
            // SAFETY: `power_config_id` was created by `createPowerConfigId` and is destroyed once.
            let _ = unsafe { destroy_fn(self.power_config_id) };
        }
    }
}

/// Live QNN runtime owning the backend, optional device, HTP performance vote,
/// optional `QnnSystem` library, and optional `rpcmem` loader.
///
/// Every `QnnSharedContext` retains an `Arc<QnnRuntime>`, guaranteeing that all contexts
/// are freed before `QnnDevice_free`, `QnnBackend_free`, `QnnLog_free`, and DLL unload.
pub struct QnnRuntime {
    library: Arc<QnnLibrary>,
    system_library: Option<Arc<QnnSystemLibrary>>,
    rpcmem: Option<Arc<RpcMemLoader>>,
    config: QnnConfig,
    log_handle: Option<Qnn_LogHandle_t>,
    backend_handle: Qnn_BackendHandle_t,
    device_handle: Option<Qnn_DeviceHandle_t>,
    htp_perf: Option<HtpPerfVote>,
    build_id: Option<String>,
}

// SAFETY: All raw QNN handles (`Qnn_BackendHandle_t`, `Qnn_DeviceHandle_t`, `Qnn_LogHandle_t`)
// are opaque backend pointers; QNN backend/device handles are process-level objects safe to
// share across threads while mutating context/graph operations synchronize via Mutex.
unsafe impl Send for QnnRuntime {}
unsafe impl Sync for QnnRuntime {}

impl std::fmt::Debug for QnnRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QnnRuntime")
            .field("backend", &self.config.backend)
            .field("provider_name", &self.library.provider_name())
            .field("api_version", &self.library.api_version())
            .field("build_id", &self.build_id)
            .field("has_device", &self.device_handle.is_some())
            .field("has_htp_perf_vote", &self.htp_perf.is_some())
            .field("has_system_lib", &self.system_library.is_some())
            .field("has_rpcmem", &self.rpcmem.is_some())
            .finish()
    }
}

impl QnnRuntime {
    /// Dynamically load QAIRT libraries for `config` and initialize backend + device +
    /// HTP burst DCVS performance voting (when `config.backend == QnnBackendKind::Htp`).
    pub fn new(config: QnnConfig) -> Result<Arc<Self>> {
        let library = QnnLibrary::load(&config)?;
        let system_library = QnnSystemLibrary::load(&config).ok();
        let rpcmem = if config.backend == QnnBackendKind::Htp && config.htp.enable_rpcmem_zero_copy
        {
            RpcMemLoader::try_load()
        } else {
            None
        };
        Self::from_libraries(config, library, system_library, rpcmem)
    }

    /// Initialize a `QnnRuntime` over pre-loaded (or mock) `QnnLibrary` and optional
    /// `QnnSystemLibrary`.
    pub fn from_libraries(
        config: QnnConfig,
        library: Arc<QnnLibrary>,
        system_library: Option<Arc<QnnSystemLibrary>>,
        rpcmem: Option<Arc<RpcMemLoader>>,
    ) -> Result<Arc<Self>> {
        let vtable = library.vtable();
        let backend_kind = config.backend;

        // 1. Optional QNN logger.
        let log_handle = if let Some(qnn_level) = to_qnn_log_level(config.log_level)
            && let Some(log_create) = vtable.logCreate
        {
            let mut lh: Qnn_LogHandle_t = std::ptr::null_mut();
            // SAFETY: NULL callback directs logs to platform default sink.
            let st = unsafe { log_create(None, qnn_level, &mut lh) };
            if st == QNN_SUCCESS && !lh.is_null() {
                Some(lh)
            } else {
                None
            }
        } else {
            None
        };
        let raw_log = log_handle.unwrap_or(std::ptr::null_mut());

        // 2. Backend creation (with GPU custom backend configs when applicable).
        let backend_create = vtable.backendCreate.ok_or(QnnError::MissingVtableEntry {
            backend: backend_kind,
            entry: "backendCreate",
        })?;
        let mut backend_handle: Qnn_BackendHandle_t = std::ptr::null_mut();
        let status =
            create_backend_with_config(&config, backend_create, raw_log, &mut backend_handle)?;
        if status != QNN_SUCCESS || backend_handle.is_null() {
            if let Some(lh) = log_handle
                && let Some(log_free) = vtable.logFree
            {
                // SAFETY: clean up logger on backend create failure.
                let _ = unsafe { log_free(lh) };
            }
            let mut detail = format_qnn_error_detail(vtable, status);
            if backend_kind == QnnBackendKind::Gpu && matches!(status & 0xFFFF, 1006 | 4000) {
                detail.push_str(
                    " (QnnGpu requires a native Qualcomm Adreno OpenCL >= 2.0 ICD; \
                     Microsoft OpenCLOn12 and OpenCL 1.1 drivers are rejected by QAIRT QnnGpu)",
                );
            }
            return Err(QnnError::from_status(
                backend_kind,
                "QnnBackend_create",
                status,
                detail,
            ));
        }

        // 3. Query build ID (best-effort diagnostic).
        let build_id = vtable.backendGetBuildId.and_then(|get_id| {
            let mut ptr: *const std::ffi::c_char = std::ptr::null();
            // SAFETY: valid out-pointer; string is backend-owned.
            let st = unsafe { get_id(&mut ptr) };
            if st == QNN_SUCCESS && !ptr.is_null() {
                // SAFETY: backend guarantees NUL-terminated static string.
                Some(
                    unsafe { CStr::from_ptr(ptr) }
                        .to_string_lossy()
                        .into_owned(),
                )
            } else {
                None
            }
        });

        // 4. Optional device creation (`QnnDevice_create` may return NOT_SUPPORTED on
        //    backends that don't expose device objects, e.g., some GPU/offline builds).
        let device_handle = if let Some(device_create) = vtable.deviceCreate {
            let mut dh: Qnn_DeviceHandle_t = std::ptr::null_mut();
            // SAFETY: NULL config creates the default device handle.
            let st = unsafe { device_create(raw_log, std::ptr::null(), &mut dh) };
            if st == QNN_SUCCESS && !dh.is_null() {
                Some(dh)
            } else if (st & 0xFFFF) == 1000 {
                // QNN_COMMON_ERROR_NOT_SUPPORTED: proceed without explicit device handle.
                None
            } else {
                // Clean up backend + log before surfacing actionable hardware error.
                if let Some(bf) = vtable.backendFree {
                    // SAFETY: backend_handle was created above.
                    let _ = unsafe { bf(backend_handle) };
                }
                if let Some(lh) = log_handle
                    && let Some(lf) = vtable.logFree
                {
                    // SAFETY: log_handle was created above.
                    let _ = unsafe { lf(lh) };
                }
                return Err(QnnError::from_status(
                    backend_kind,
                    "QnnDevice_create",
                    st,
                    format_qnn_error_detail(vtable, st),
                ));
            }
        } else {
            None
        };

        // 5. HTP burst DCVS v3 performance infrastructure voting (best-effort if hardware
        //    device exists and performance mode is not Disabled).
        let htp_perf = if backend_kind == QnnBackendKind::Htp
            && config.htp.performance_mode != HtpPerformanceMode::Disabled
        {
            configure_htp_perf_infrastructure(vtable, &config)
        } else {
            None
        };

        Ok(Arc::new(Self {
            library,
            system_library,
            rpcmem,
            config,
            log_handle,
            backend_handle,
            device_handle,
            htp_perf,
            build_id,
        }))
    }

    pub fn backend(&self) -> QnnBackendKind {
        self.config.backend
    }

    pub fn config(&self) -> &QnnConfig {
        &self.config
    }

    pub fn library(&self) -> &Arc<QnnLibrary> {
        &self.library
    }

    pub fn system_library(&self) -> Option<&Arc<QnnSystemLibrary>> {
        self.system_library.as_ref()
    }

    pub fn rpcmem(&self) -> Option<&Arc<RpcMemLoader>> {
        self.rpcmem.as_ref()
    }

    pub fn vtable(&self) -> &QnnInterfaceV2_t {
        self.library.vtable()
    }

    pub fn backend_handle(&self) -> Qnn_BackendHandle_t {
        self.backend_handle
    }

    pub fn device_handle(&self) -> Qnn_DeviceHandle_t {
        self.device_handle.unwrap_or(std::ptr::null_mut())
    }

    pub fn api_version(&self) -> Qnn_ApiVersion_t {
        self.library.api_version()
    }

    pub fn build_id(&self) -> Option<&str> {
        self.build_id.as_deref()
    }

    pub fn has_htp_perf_vote(&self) -> bool {
        self.htp_perf.is_some()
    }

    /// Query the human-readable error message from QNN (`QnnError_getMessage`).
    pub fn format_error_detail(&self, status: Qnn_ErrorHandle_t) -> String {
        format_qnn_error_detail(self.vtable(), status)
    }

    /// Dynamically validate a `Qnn_OpConfig_t` against the live QNN backend via
    /// `QnnBackend_validateOpConfig`.
    ///
    /// # Safety
    /// All pointers inside `op_config` (names, params, input/output tensors, dimensions,
    /// quantization arrays) must remain valid for the duration of this synchronous call.
    pub unsafe fn validate_op_config(&self, op_config: Qnn_OpConfig_t) -> Result<()> {
        let Some(validate_fn) = self.vtable().backendValidateOpConfig else {
            return Err(QnnError::MissingVtableEntry {
                backend: self.backend(),
                entry: "backendValidateOpConfig",
            });
        };
        // SAFETY: caller upholds pointer validity inside `op_config`.
        let status = unsafe { validate_fn(self.backend_handle, op_config) };
        if status == QNN_SUCCESS {
            Ok(())
        } else {
            Err(QnnError::from_status(
                self.backend(),
                "QnnBackend_validateOpConfig",
                status,
                self.format_error_detail(status),
            ))
        }
    }

    /// Query the list of `(package, op_name)` pairs advertised by the backend via
    /// `QnnBackend_getSupportedOperations` (diagnostic/pre-check helper).
    pub fn supported_operations(&self) -> Result<Vec<(String, String)>> {
        let Some(get_ops) = self.vtable().backendGetSupportedOperations else {
            return Ok(Vec::new());
        };
        let mut count: u32 = 0;
        let mut ops_ptr: *const crate::ffi::QnnBackend_OperationName_t = std::ptr::null();
        // SAFETY: valid out-pointers; returned array is backend-owned until `backendFree`.
        let status = unsafe { get_ops(self.backend_handle, &mut count, &mut ops_ptr) };
        if status != QNN_SUCCESS {
            return Err(QnnError::from_status(
                self.backend(),
                "QnnBackend_getSupportedOperations",
                status,
                self.format_error_detail(status),
            ));
        }
        if ops_ptr.is_null() || count == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            // SAFETY: `ops_ptr` has `count` elements owned by the backend.
            let op = unsafe { *ops_ptr.add(i) };
            let pkg = if op.packageName.is_null() {
                String::new()
            } else {
                // SAFETY: backend-owned NUL-terminated C string.
                unsafe { CStr::from_ptr(op.packageName) }
                    .to_string_lossy()
                    .into_owned()
            };
            let name = if op.name.is_null() {
                String::new()
            } else {
                // SAFETY: backend-owned NUL-terminated C string.
                unsafe { CStr::from_ptr(op.name) }
                    .to_string_lossy()
                    .into_owned()
            };
            out.push((pkg, name));
        }
        Ok(out)
    }

    /// Inspect a serialized QNN context binary using `QnnSystemContext` (when
    /// `QnnSystem.dll` / `libQnnSystem.so` is loaded).
    pub fn inspect_context_binary(&self, binary: &[u8]) -> Result<ContextBinaryMetadata> {
        let Some(sys) = &self.system_library else {
            return Err(QnnError::LibraryNotFound {
                backend: self.backend(),
                library: crate::config::default_system_library_name().to_string(),
                searched: Vec::new(),
                reason: "QnnSystem library was not loaded; configure QnnConfig::with_system_library or library_dir".into(),
            });
        };
        inspect_binary_with_system(self.backend(), sys, binary)
    }
}

impl Drop for QnnRuntime {
    fn drop(&mut self) {
        // 1. Release HTP performance power vote before tearing down device/backend.
        self.htp_perf.take();

        let vtable = self.library.vtable();
        // 2. Free device handle before backend handle.
        if let Some(dh) = self.device_handle.take()
            && let Some(device_free) = vtable.deviceFree
        {
            // SAFETY: `dh` was created by `deviceCreate` and is freed once.
            let _ = unsafe { device_free(dh) };
        }
        // 3. Free backend handle.
        if !self.backend_handle.is_null()
            && let Some(backend_free) = vtable.backendFree
        {
            // SAFETY: `self.backend_handle` was created by `backendCreate` and is freed once.
            let _ = unsafe { backend_free(self.backend_handle) };
            self.backend_handle = std::ptr::null_mut();
        }
        // 4. Free log handle last (before `self.library` drops and unloads DLL).
        if let Some(lh) = self.log_handle.take()
            && let Some(log_free) = vtable.logFree
        {
            // SAFETY: `lh` was created by `logCreate` and is freed once.
            let _ = unsafe { log_free(lh) };
        }
    }
}

/// Metadata extracted from a serialized QNN context binary via `QnnSystemContext`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextBinaryMetadata {
    pub backend_id: u32,
    pub build_id: Option<String>,
    pub core_api_version: Qnn_Version_t,
    pub backend_api_version: Qnn_Version_t,
    pub soc_version: Option<String>,
    pub num_context_tensors: u32,
    pub graph_names: Vec<String>,
}

fn inspect_binary_with_system(
    backend: QnnBackendKind,
    sys: &QnnSystemLibrary,
    binary: &[u8],
) -> Result<ContextBinaryMetadata> {
    let vt = sys.vtable();
    let create_fn = vt.systemContextCreate.ok_or(QnnError::MissingVtableEntry {
        backend,
        entry: "systemContextCreate",
    })?;
    let free_fn = vt.systemContextFree.ok_or(QnnError::MissingVtableEntry {
        backend,
        entry: "systemContextFree",
    })?;

    let mut handle: QnnSystemContext_Handle_t = std::ptr::null_mut();
    // SAFETY: valid out-pointer.
    let status = unsafe { create_fn(&mut handle) };
    if status != QNN_SUCCESS || handle.is_null() {
        return Err(QnnError::from_status(
            backend,
            "QnnSystemContext_create",
            status,
            "failed to create QnnSystemContext handle",
        ));
    }

    struct Guard {
        handle: QnnSystemContext_Handle_t,
        free_fn: unsafe extern "C" fn(QnnSystemContext_Handle_t) -> Qnn_ErrorHandle_t,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            // SAFETY: `handle` created above, freed exactly once.
            let _ = unsafe { (self.free_fn)(self.handle) };
        }
    }
    let _guard = Guard { handle, free_fn };

    let mut info_ptr: *const QnnSystemContext_BinaryInfo_t = std::ptr::null();
    let status = if let Some(get_meta) = vt.systemContextGetMetaData {
        // SAFETY: `binary` stays alive for the call; `info_ptr` is owned by `handle` until `_guard` drops.
        unsafe {
            get_meta(
                handle,
                binary.as_ptr().cast(),
                binary.len() as u64,
                &mut info_ptr,
            )
        }
    } else if let Some(get_info) = vt.systemContextGetBinaryInfo {
        let mut info_size: u64 = 0;
        // SAFETY: `QnnSystemContext_getBinaryInfo` reads the binary without mutating it.
        unsafe {
            get_info(
                handle,
                binary.as_ptr().cast_mut().cast(),
                binary.len() as u64,
                &mut info_ptr,
                &mut info_size,
            )
        }
    } else {
        return Err(QnnError::MissingVtableEntry {
            backend,
            entry: "systemContextGetMetaData",
        });
    };

    if status != QNN_SUCCESS || info_ptr.is_null() {
        return Err(QnnError::from_status(
            backend,
            "QnnSystemContext_getMetadata",
            status,
            "failed to parse QNN context binary metadata",
        ));
    }

    // SAFETY: `info_ptr` is non-null and alive until `_guard` drops at function exit.
    let info = unsafe { *info_ptr };
    let (backend_id, build_ptr, core_v, back_v, soc_ptr, num_ctx_tensors, num_graphs, graphs_ptr) =
        match info.version {
            QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 => {
                // SAFETY: version tag checked as V1.
                let v = unsafe { info.body.contextBinaryInfoV1 };
                (
                    v.backendId,
                    v.buildId,
                    v.coreApiVersion,
                    v.backendApiVersion,
                    v.socVersion,
                    v.numContextTensors,
                    v.numGraphs,
                    v.graphs,
                )
            }
            QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2 => {
                // SAFETY: version tag checked as V2.
                let v = unsafe { info.body.contextBinaryInfoV2 };
                (
                    v.backendId,
                    v.buildId,
                    v.coreApiVersion,
                    v.backendApiVersion,
                    v.socVersion,
                    v.numContextTensors,
                    v.numGraphs,
                    v.graphs,
                )
            }
            QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3 => {
                // SAFETY: version tag checked as V3.
                let v = unsafe { info.body.contextBinaryInfoV3 };
                (
                    v.backendId,
                    v.buildId,
                    v.coreApiVersion,
                    v.backendApiVersion,
                    v.socVersion,
                    v.numContextTensors,
                    v.numGraphs,
                    v.graphs,
                )
            }
            other => {
                return Err(QnnError::ApiFailed {
                    backend,
                    operation: "QnnSystemContext_getMetadata",
                    raw_handle: 0,
                    code: 0,
                    category: "QNN_SYSTEM_ERROR",
                    detail: format!("unrecognized QnnSystemContext_BinaryInfo version {other}"),
                });
            }
        };

    let cstr_opt = |p: *const std::ffi::c_char| -> Option<String> {
        if p.is_null() {
            None
        } else {
            // SAFETY: NUL-terminated string owned by `handle`.
            Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
        }
    };

    let mut graph_names = Vec::with_capacity(num_graphs as usize);
    if !graphs_ptr.is_null() {
        for i in 0..num_graphs as usize {
            // SAFETY: `graphs_ptr` has `num_graphs` elements owned by `handle`.
            let g: QnnSystemContext_GraphInfo_t = unsafe { *graphs_ptr.add(i) };
            let name_ptr = match g.version {
                QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1 => unsafe { g.body.graphInfoV1.graphName },
                QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2 => unsafe { g.body.graphInfoV2.graphName },
                QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3 => unsafe { g.body.graphInfoV3.graphName },
                _ => std::ptr::null(),
            };
            if let Some(name) = cstr_opt(name_ptr) {
                graph_names.push(name);
            }
        }
    }

    Ok(ContextBinaryMetadata {
        backend_id,
        build_id: cstr_opt(build_ptr),
        core_api_version: core_v,
        backend_api_version: back_v,
        soc_version: cstr_opt(soc_ptr),
        num_context_tensors: num_ctx_tensors,
        graph_names,
    })
}

fn create_backend_with_config(
    config: &QnnConfig,
    backend_create: unsafe extern "C" fn(
        Qnn_LogHandle_t,
        *const *const QnnBackend_Config_t,
        *mut Qnn_BackendHandle_t,
    ) -> Qnn_ErrorHandle_t,
    raw_log: Qnn_LogHandle_t,
    out_backend: &mut Qnn_BackendHandle_t,
) -> Result<Qnn_ErrorHandle_t> {
    if config.backend != QnnBackendKind::Gpu {
        // SAFETY: NULL config array requests default backend configuration.
        return Ok(unsafe { backend_create(raw_log, std::ptr::null(), out_backend) });
    }

    let mut owned_cstrings: Vec<CString> = Vec::new();
    let mut gpu_customs: Vec<QnnGpuBackend_CustomConfig_t> = Vec::new();
    if config.gpu.enable_tuning_mode {
        gpu_customs.push(QnnGpuBackend_CustomConfig_t {
            option: QNN_GPU_BACKEND_CONFIG_OPTION_ENABLE_TUNING_MODE,
            value: QnnGpuBackend_CustomConfigUnion_t {
                enableTuningMode: 1,
            },
        });
    }
    if let Some(dir) = &config.gpu.performance_cache_dir {
        let cs = CString::new(dir.to_string_lossy().as_bytes()).map_err(|_| {
            QnnError::InvalidConfig {
                field: "gpu.performance_cache_dir",
                reason: "path contains an interior NUL byte".into(),
            }
        })?;
        owned_cstrings.push(cs);
    }
    // Push cache-dir custom config AFTER `owned_cstrings` stops reallocating so pointers stay stable.
    if let Some(cs) = owned_cstrings.first() {
        gpu_customs.push(QnnGpuBackend_CustomConfig_t {
            option: QNN_GPU_BACKEND_CONFIG_OPTION_PERFORMANCE_CACHE_DIR,
            value: QnnGpuBackend_CustomConfigUnion_t {
                performanceCacheDir: cs.as_ptr(),
            },
        });
    }
    if gpu_customs.is_empty() {
        // SAFETY: NULL config uses default GPU backend configuration.
        return Ok(unsafe { backend_create(raw_log, std::ptr::null(), out_backend) });
    }

    let backend_configs: Vec<QnnBackend_Config_t> = gpu_customs
        .iter_mut()
        .map(|custom| QnnBackend_Config_t {
            option: QNN_BACKEND_CONFIG_OPTION_CUSTOM,
            value: QnnBackend_ConfigUnion_t {
                customConfig: (custom as *mut QnnGpuBackend_CustomConfig_t).cast(),
            },
        })
        .collect();
    let mut ptrs: Vec<*const QnnBackend_Config_t> = backend_configs
        .iter()
        .map(|c| c as *const QnnBackend_Config_t)
        .collect();
    ptrs.push(std::ptr::null());

    // SAFETY: `owned_cstrings`, `gpu_customs`, `backend_configs`, and `ptrs` are all pinned
    // on the stack/heap without reallocation for the entire synchronous `backend_create` call.
    Ok(unsafe { backend_create(raw_log, ptrs.as_ptr(), out_backend) })
}

fn configure_htp_perf_infrastructure(
    vtable: &QnnInterfaceV2_t,
    config: &QnnConfig,
) -> Option<HtpPerfVote> {
    let get_infra = vtable.deviceGetInfrastructure?;
    let mut infra_ptr: QnnDevice_Infrastructure_t = std::ptr::null_mut();
    // SAFETY: valid out-pointer; returned struct is backend-owned.
    let status = unsafe { get_infra(&mut infra_ptr) };
    if status != QNN_SUCCESS || infra_ptr.is_null() {
        return None;
    }
    // SAFETY: on `QnnHtp`, `QnnDevice_Infrastructure_t` points to `QnnHtpDevice_Infrastructure_t`.
    let htp_infra = unsafe { std::ptr::read(infra_ptr.cast::<QnnHtpDevice_Infrastructure_t>()) };
    if htp_infra.infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF {
        return None;
    }
    // SAFETY: `infraType == PERF` selects the `perfInfra` union field.
    let perf_infra = unsafe { htp_infra.infra.perfInfra };
    let create_id = perf_infra.createPowerConfigId?;
    let set_power = perf_infra.setPowerConfig?;

    let mut power_config_id: u32 = 0;
    // SAFETY: device 0, core 0 (default HTP NSP).
    let status = unsafe { create_id(config.device_ordinal, 0, &mut power_config_id) };
    if status != QNN_SUCCESS {
        return None;
    }

    let dcvs = match config.htp.performance_mode {
        HtpPerformanceMode::Burst => QnnHtpPerfInfrastructure_DcvsV3_t {
            contextId: power_config_id,
            setDcvsEnable: 1,
            dcvsEnable: 0, // Disable dynamic down-scaling in Burst mode
            powerMode: QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
            setSleepLatency: 1,
            sleepLatency: 40,
            setSleepDisable: 1,
            sleepDisable: 1,
            setBusParams: 1,
            busVoltageCornerMin: DCVS_VOLTAGE_VCORNER_TURBO,
            busVoltageCornerTarget: DCVS_VOLTAGE_VCORNER_TURBO,
            busVoltageCornerMax: DCVS_VOLTAGE_VCORNER_TURBO_PLUS,
            setCoreParams: 1,
            coreVoltageCornerMin: DCVS_VOLTAGE_VCORNER_TURBO,
            coreVoltageCornerTarget: DCVS_VOLTAGE_VCORNER_TURBO,
            coreVoltageCornerMax: DCVS_VOLTAGE_VCORNER_TURBO_PLUS,
        },
        HtpPerformanceMode::SustainedHighPerformance => QnnHtpPerfInfrastructure_DcvsV3_t {
            contextId: power_config_id,
            setDcvsEnable: 1,
            dcvsEnable: 1,
            powerMode: QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
            setSleepLatency: 1,
            sleepLatency: 100,
            setSleepDisable: 1,
            sleepDisable: 0,
            setBusParams: 1,
            busVoltageCornerMin: DCVS_VOLTAGE_VCORNER_NOM,
            busVoltageCornerTarget: DCVS_VOLTAGE_VCORNER_TURBO,
            busVoltageCornerMax: DCVS_VOLTAGE_VCORNER_TURBO,
            setCoreParams: 1,
            coreVoltageCornerMin: DCVS_VOLTAGE_VCORNER_NOM,
            coreVoltageCornerTarget: DCVS_VOLTAGE_VCORNER_TURBO,
            coreVoltageCornerMax: DCVS_VOLTAGE_VCORNER_TURBO,
        },
        HtpPerformanceMode::Balanced => QnnHtpPerfInfrastructure_DcvsV3_t {
            contextId: power_config_id,
            setDcvsEnable: 1,
            dcvsEnable: 1,
            powerMode: QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN,
            setSleepLatency: 1,
            sleepLatency: 1000,
            setSleepDisable: 0,
            sleepDisable: 0,
            setBusParams: 1,
            busVoltageCornerMin: DCVS_VOLTAGE_VCORNER_SVS,
            busVoltageCornerTarget: DCVS_VOLTAGE_VCORNER_NOM,
            busVoltageCornerMax: DCVS_VOLTAGE_VCORNER_TURBO,
            setCoreParams: 1,
            coreVoltageCornerMin: DCVS_VOLTAGE_VCORNER_SVS,
            coreVoltageCornerTarget: DCVS_VOLTAGE_VCORNER_NOM,
            coreVoltageCornerMax: DCVS_VOLTAGE_VCORNER_TURBO,
        },
        HtpPerformanceMode::PowerSaver => QnnHtpPerfInfrastructure_DcvsV3_t {
            contextId: power_config_id,
            setDcvsEnable: 1,
            dcvsEnable: 1,
            powerMode: QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE,
            setSleepLatency: 1,
            sleepLatency: 1000,
            setSleepDisable: 0,
            sleepDisable: 0,
            setBusParams: 1,
            busVoltageCornerMin: DCVS_VOLTAGE_VCORNER_SVS,
            busVoltageCornerTarget: DCVS_VOLTAGE_VCORNER_SVS,
            busVoltageCornerMax: DCVS_VOLTAGE_VCORNER_NOM,
            setCoreParams: 1,
            coreVoltageCornerMin: DCVS_VOLTAGE_VCORNER_SVS,
            coreVoltageCornerTarget: DCVS_VOLTAGE_VCORNER_SVS,
            coreVoltageCornerMax: DCVS_VOLTAGE_VCORNER_NOM,
        },
        HtpPerformanceMode::Disabled => return None,
    };

    let dcvs_cfg = QnnHtpPerfInfrastructure_PowerConfig_t {
        option: QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3,
        value: QnnHtpPerfInfrastructure_PowerConfigUnion_t { dcvsV3Config: dcvs },
    };
    let rpc_latency_cfg = QnnHtpPerfInfrastructure_PowerConfig_t {
        option: QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY,
        value: QnnHtpPerfInfrastructure_PowerConfigUnion_t {
            rpcControlLatencyConfig: config.htp.rpc_control_latency_us,
        },
    };
    let rpc_polling_cfg = QnnHtpPerfInfrastructure_PowerConfig_t {
        option: QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME,
        value: QnnHtpPerfInfrastructure_PowerConfigUnion_t {
            rpcPollingTimeConfig: config
                .htp
                .rpc_polling_time_us
                .min(crate::ffi::QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_MAX_RPC_POLLING_TIME),
        },
    };

    let configs: [*const QnnHtpPerfInfrastructure_PowerConfig_t; 4] =
        if config.htp.performance_mode == HtpPerformanceMode::Burst {
            [
                &dcvs_cfg,
                &rpc_latency_cfg,
                &rpc_polling_cfg,
                std::ptr::null(),
            ]
        } else {
            [
                &dcvs_cfg,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            ]
        };

    // SAFETY: all power config structs live on the stack for the synchronous `setPowerConfig` call.
    let status = unsafe { set_power(power_config_id, configs.as_ptr()) };
    if status != QNN_SUCCESS {
        tracing::debug!(
            status = status & 0xFFFF,
            "QnnHtpPerfInfrastructure setPowerConfig returned non-success; continuing with default clocks"
        );
    }

    Some(HtpPerfVote {
        perf_infra,
        power_config_id,
    })
}

fn to_qnn_log_level(level: QnnLogLevel) -> Option<u32> {
    match level {
        QnnLogLevel::Off => None,
        QnnLogLevel::Error => Some(QNN_LOG_LEVEL_ERROR),
        QnnLogLevel::Warn => Some(QNN_LOG_LEVEL_WARN),
        QnnLogLevel::Info => Some(QNN_LOG_LEVEL_INFO),
        QnnLogLevel::Verbose => Some(QNN_LOG_LEVEL_VERBOSE),
        QnnLogLevel::Debug => Some(QNN_LOG_LEVEL_DEBUG),
    }
}

fn format_qnn_error_detail(vtable: &QnnInterfaceV2_t, status: Qnn_ErrorHandle_t) -> String {
    if let Some(get_msg) = vtable.errorGetMessage {
        let mut msg_ptr: *const std::ffi::c_char = std::ptr::null();
        // SAFETY: valid out-pointer; message string is backend-owned.
        if unsafe { get_msg(status, &mut msg_ptr) } == QNN_SUCCESS && !msg_ptr.is_null() {
            // SAFETY: backend returned a valid NUL-terminated C string.
            return unsafe { CStr::from_ptr(msg_ptr) }
                .to_string_lossy()
                .into_owned();
        }
    }
    format!("raw Qnn_ErrorHandle_t=0x{status:016x}")
}
