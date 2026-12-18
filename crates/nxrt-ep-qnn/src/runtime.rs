//! Safe RAII wrappers for QNN backend, device, HTP performance infrastructure (DCVS v3),
//! `backendValidateOpConfig`, and `QnnSystemContext` binary metadata inspection.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use crate::config::{HtpPerformanceMode, QnnBackendKind, QnnConfig, QnnLogLevel};
use crate::error::{QnnError, Result};
use crate::ffi::{
    DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER, DCVS_VOLTAGE_VCORNER_NOM, DCVS_VOLTAGE_VCORNER_SVS,
    DCVS_VOLTAGE_VCORNER_TURBO, DCVS_VOLTAGE_VCORNER_TURBO_PLUS, QNN_BACKEND_CONFIG_OPTION_CUSTOM,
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
    QnnBackend_Config_t, QnnBackend_Config_t__bindgen_ty_1, QnnDevice_Infrastructure_t,
    QnnGpuBackend_CustomConfig_t, QnnGpuBackend_CustomConfig_t__bindgen_ty_1,
    QnnHtpDevice_Infrastructure_t, QnnHtpDevice_PerfInfrastructure_t,
    QnnHtpPerfInfrastructure_DcvsV3_t, QnnHtpPerfInfrastructure_PowerConfig_t,
    QnnHtpPerfInfrastructure_PowerConfig_t__bindgen_ty_1, QnnInterfaceV2_t,
    QnnSystemContext_BinaryInfo_t, QnnSystemContext_GraphInfo_t, QnnSystemContext_Handle_t,
    qnn_version_eq,
};
use crate::loader::{QnnLibrary, QnnSystemLibrary};
use crate::rpcmem::RpcMemLoader;

/// Active HTP DCVS v3 power vote; destroys its power config ID on Drop.
struct HtpPerfVote {
    perf_infra: QnnHtpDevice_PerfInfrastructure_t,
    power_config_id: u32,
    destroyed: bool,
}

// SAFETY: `QnnHtpDevice_PerfInfrastructure_t` holds C function pointers from `QnnHtp`.
unsafe impl Send for HtpPerfVote {}
unsafe impl Sync for HtpPerfVote {}

impl HtpPerfVote {
    fn try_destroy(&mut self) -> Result<()> {
        if self.destroyed {
            return Ok(());
        }
        if let Some(destroy_fn) = self.perf_infra.destroyPowerConfigId {
            // SAFETY: `power_config_id` was created by `createPowerConfigId`.
            let status = unsafe { destroy_fn(self.power_config_id) };
            if status != QNN_SUCCESS {
                return Err(QnnError::from_status(
                    QnnBackendKind::Htp,
                    "QnnHtpDevice_PerfInfrastructure_t::destroyPowerConfigId",
                    status,
                    format!("power_config_id={}", self.power_config_id),
                ));
            }
        }
        self.destroyed = true;
        Ok(())
    }
}

impl Drop for HtpPerfVote {
    fn drop(&mut self) {
        let _ = self.try_destroy();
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
    htp_perf: std::sync::Mutex<Option<HtpPerfVote>>,
    htp_mode: std::sync::Mutex<HtpPerformanceMode>,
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
            .field("has_htp_perf_vote", &self.has_htp_perf_vote())
            .field("htp_performance_mode", &self.htp_performance_mode())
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
            let st = unsafe { device_create(raw_log, std::ptr::null_mut(), &mut dh) };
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
        let initial_mode = if backend_kind == QnnBackendKind::Htp {
            config.htp.performance_mode
        } else {
            HtpPerformanceMode::Disabled
        };
        let htp_perf = if backend_kind == QnnBackendKind::Htp
            && initial_mode != HtpPerformanceMode::Disabled
        {
            configure_htp_perf_infrastructure(
                vtable,
                config.device_ordinal,
                initial_mode,
                config.htp.rpc_control_latency_us,
                config.htp.rpc_polling_time_us,
                config.htp.hmx_timeout_interval_us,
                config.htp.ddr_perf_mode,
            )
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
            htp_perf: std::sync::Mutex::new(htp_perf),
            htp_mode: std::sync::Mutex::new(initial_mode),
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
        self.htp_perf
            .lock()
            .expect("htp_perf mutex poisoned")
            .is_some()
    }

    /// Return the currently configured HTP performance/power mode.
    pub fn htp_performance_mode(&self) -> HtpPerformanceMode {
        *self.htp_mode.lock().expect("htp_mode mutex poisoned")
    }

    /// Dynamically switch the live HTP DCVS v3 performance/power profile without
    /// rebuilding the runtime or any compiled `QnnSharedContext`.
    ///
    /// - Passing [`HtpPerformanceMode::Burst`] votes turbo bus/core corners and enables
    ///   low-latency RPC polling.
    /// - Passing [`HtpPerformanceMode::PowerSaver`] or [`HtpPerformanceMode::Balanced`]
    ///   scales down clocks, re-enables sleep, and sets RPC polling to 0 us.
    /// - Passing [`HtpPerformanceMode::Disabled`] destroys the active power config ID,
    ///   releasing all HTP clock/bus votes while idle.
    ///
    /// Returns `Ok(true)` if an HTP power config vote was applied or released, or
    /// `Ok(false)` on non-HTP backends / backends without `deviceGetInfrastructure`.
    pub fn set_htp_performance_mode(&self, mode: HtpPerformanceMode) -> Result<bool> {
        if self.config.backend != QnnBackendKind::Htp {
            return Ok(false);
        }
        let mut vote_guard = self.htp_perf.lock().expect("htp_perf mutex poisoned");
        let mut mode_guard = self.htp_mode.lock().expect("htp_mode mutex poisoned");

        if mode == HtpPerformanceMode::Disabled {
            if let Some(vote) = vote_guard.as_mut() {
                // Keep `vote` in `vote_guard` if `destroyPowerConfigId` fails so caller can retry.
                vote.try_destroy()?;
                *vote_guard = None;
                *mode_guard = HtpPerformanceMode::Disabled;
                return Ok(true);
            }
            *mode_guard = HtpPerformanceMode::Disabled;
            return Ok(false);
        }

        if let Some(vote) = vote_guard.as_ref() {
            let applied = apply_htp_power_profile(
                &vote.perf_infra,
                vote.power_config_id,
                mode,
                self.config.htp.rpc_control_latency_us,
                self.config.htp.rpc_polling_time_us,
                self.config.htp.hmx_timeout_interval_us,
                self.config.htp.ddr_perf_mode,
            );
            if applied {
                *mode_guard = mode;
            }
            return Ok(applied);
        }

        let new_vote = configure_htp_perf_infrastructure(
            self.vtable(),
            self.config.device_ordinal,
            mode,
            self.config.htp.rpc_control_latency_us,
            self.config.htp.rpc_polling_time_us,
            self.config.htp.hmx_timeout_interval_us,
            self.config.htp.ddr_perf_mode,
        );
        let ok = new_vote.is_some();
        if ok {
            *vote_guard = new_vote;
            *mode_guard = mode;
        }
        Ok(ok)
    }

    /// Release the active HTP power vote (equivalent to
    /// `set_htp_performance_mode(HtpPerformanceMode::Disabled)`), allowing the Hexagon
    /// NPU to enter low-power sleep while idle between requests.
    pub fn release_htp_power_vote(&self) -> Result<()> {
        let _ = self.set_htp_performance_mode(HtpPerformanceMode::Disabled)?;
        Ok(())
    }

    /// Live-update HTP RPC control latency and polling time (microseconds) on the active
    /// HTP power vote without rebuilding contexts.
    pub fn set_htp_rpc_timing(
        &self,
        control_latency_us: u32,
        polling_time_us: u32,
    ) -> Result<bool> {
        if self.config.backend != QnnBackendKind::Htp {
            return Ok(false);
        }
        let vote_guard = self.htp_perf.lock().expect("htp_perf mutex poisoned");
        let Some(vote) = vote_guard.as_ref() else {
            return Ok(false);
        };
        let Some(set_power) = vote.perf_infra.setPowerConfig else {
            return Ok(false);
        };
        let rpc_latency_cfg = QnnHtpPerfInfrastructure_PowerConfig_t {
            option: QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY,
            __bindgen_anon_1: QnnHtpPerfInfrastructure_PowerConfig_t__bindgen_ty_1 {
                rpcControlLatencyConfig: control_latency_us,
            },
        };
        let rpc_polling_cfg = QnnHtpPerfInfrastructure_PowerConfig_t {
            option: QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME,
            __bindgen_anon_1: QnnHtpPerfInfrastructure_PowerConfig_t__bindgen_ty_1 {
                rpcPollingTimeConfig: polling_time_us
                    .min(crate::ffi::QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_MAX_RPC_POLLING_TIME),
            },
        };
        let mut configs: [*const QnnHtpPerfInfrastructure_PowerConfig_t; 3] =
            [&rpc_latency_cfg, &rpc_polling_cfg, std::ptr::null()];
        // SAFETY: config structs live on the stack for the synchronous call.
        let status = unsafe { set_power(vote.power_config_id, configs.as_mut_ptr()) };
        Ok(status == QNN_SUCCESS)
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
        self.inspect_context_binary_details(binary, true)
            .map(|(metadata, _)| metadata)
    }

    pub(crate) fn inspect_context_binary_details(
        &self,
        binary: &[u8],
        allow_legacy_metadata: bool,
    ) -> Result<(ContextBinaryMetadata, Qnn_Version_t)> {
        let Some(sys) = &self.system_library else {
            return Err(QnnError::LibraryNotFound {
                backend: self.backend(),
                library: crate::config::default_system_library_name().to_string(),
                searched: Vec::new(),
                reason: "QnnSystem library was not loaded; configure QnnConfig::with_system_library or library_dir".into(),
            });
        };
        inspect_binary_with_system(self.backend(), sys, binary, allow_legacy_metadata)
    }
}

impl Drop for QnnRuntime {
    fn drop(&mut self) {
        // 1. Release HTP performance power vote before tearing down device/backend.
        if let Ok(mut guard) = self.htp_perf.lock() {
            guard.take();
        }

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

/// Boundary tensor metadata for one graph inside a serialized QNN context binary.
#[derive(Clone, Debug)]
pub struct ContextGraphMetadata {
    pub name: String,
    pub inputs: Vec<crate::shared_context::IoTensorSpec>,
    pub outputs: Vec<crate::shared_context::IoTensorSpec>,
}

/// Metadata extracted from a serialized QNN context binary via `QnnSystemContext`.
#[derive(Clone, Debug)]
pub struct ContextBinaryMetadata {
    pub backend_id: u32,
    pub build_id: Option<String>,
    pub core_api_version: Qnn_Version_t,
    pub backend_api_version: Qnn_Version_t,
    pub soc_version: Option<String>,
    pub num_context_tensors: u32,
    pub graph_names: Vec<String>,
    pub graphs: Vec<ContextGraphMetadata>,
}

impl PartialEq for ContextBinaryMetadata {
    fn eq(&self, other: &Self) -> bool {
        self.backend_id == other.backend_id
            && self.build_id == other.build_id
            && qnn_version_eq(self.core_api_version, other.core_api_version)
            && qnn_version_eq(self.backend_api_version, other.backend_api_version)
            && self.soc_version == other.soc_version
            && self.num_context_tensors == other.num_context_tensors
            && self.graph_names == other.graph_names
    }
}

impl Eq for ContextBinaryMetadata {}

fn inspect_binary_with_system(
    backend: QnnBackendKind,
    sys: &QnnSystemLibrary,
    binary: &[u8],
    allow_legacy_metadata: bool,
) -> Result<(ContextBinaryMetadata, Qnn_Version_t)> {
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
    } else if allow_legacy_metadata && let Some(get_info) = vt.systemContextGetBinaryInfo {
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
    let (
        backend_id,
        build_ptr,
        core_v,
        back_v,
        blob_v,
        soc_ptr,
        num_ctx_tensors,
        num_graphs,
        graphs_ptr,
    ) = match info.version {
        QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 => {
            // SAFETY: version tag checked as V1.
            let v = unsafe { info.__bindgen_anon_1.contextBinaryInfoV1 };
            (
                v.backendId,
                v.buildId,
                v.coreApiVersion,
                v.backendApiVersion,
                v.contextBlobVersion,
                v.socVersion,
                v.numContextTensors,
                v.numGraphs,
                v.graphs,
            )
        }
        QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2 => {
            // SAFETY: version tag checked as V2.
            let v = unsafe { info.__bindgen_anon_1.contextBinaryInfoV2 };
            (
                v.backendId,
                v.buildId,
                v.coreApiVersion,
                v.backendApiVersion,
                v.contextBlobVersion,
                v.socVersion,
                v.numContextTensors,
                v.numGraphs,
                v.graphs,
            )
        }
        QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3 => {
            // SAFETY: version tag checked as V3.
            let v = unsafe { info.__bindgen_anon_1.contextBinaryInfoV3 };
            (
                v.backendId,
                v.buildId,
                v.coreApiVersion,
                v.backendApiVersion,
                v.contextBlobVersion,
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

    let parse_tensor_specs = |ptr: *mut crate::ffi::Qnn_Tensor_t,
                              count: u32|
     -> Result<Vec<crate::shared_context::IoTensorSpec>> {
        let mut specs = Vec::new();
        if ptr.is_null() {
            return Ok(specs);
        }
        for j in 0..count as usize {
            // SAFETY: `ptr.add(j)` points to element `j` owned by `handle`. Read only the
            // initialized header/metadata fields via `addr_of!` so optional fields like
            // `Qnn_TensorV2_t::isProduced` (which QNN may leave uninitialized) are never read.
            let t_ptr = unsafe { ptr.add(j) };
            let version = unsafe { std::ptr::addr_of!((*t_ptr).version).read() };
            let (id, name_ptr, dtype, rank, dims_ptr, qparams) = match version {
                crate::ffi::QNN_TENSOR_VERSION_1 => unsafe {
                    let v1_ptr = std::ptr::addr_of!((*t_ptr).__bindgen_anon_1.v1);
                    (
                        std::ptr::addr_of!((*v1_ptr).id).read(),
                        std::ptr::addr_of!((*v1_ptr).name).read(),
                        std::ptr::addr_of!((*v1_ptr).dataType).read(),
                        std::ptr::addr_of!((*v1_ptr).rank).read(),
                        std::ptr::addr_of!((*v1_ptr).dimensions).read(),
                        std::ptr::addr_of!((*v1_ptr).quantizeParams).read(),
                    )
                },
                crate::ffi::QNN_TENSOR_VERSION_2 => unsafe {
                    let v2_ptr = std::ptr::addr_of!((*t_ptr).__bindgen_anon_1.v2);
                    (
                        std::ptr::addr_of!((*v2_ptr).id).read(),
                        std::ptr::addr_of!((*v2_ptr).name).read(),
                        std::ptr::addr_of!((*v2_ptr).dataType).read(),
                        std::ptr::addr_of!((*v2_ptr).rank).read(),
                        std::ptr::addr_of!((*v2_ptr).dimensions).read(),
                        std::ptr::addr_of!((*v2_ptr).quantizeParams).read(),
                    )
                },
                other => {
                    return Err(QnnError::ApiFailed {
                        backend,
                        operation: "QnnSystemContext_getMetadata",
                        raw_handle: 0,
                        code: 0,
                        category: "QNN_SYSTEM_ERROR",
                        detail: format!(
                            "unsupported Qnn_Tensor_t version {other} in graph metadata"
                        ),
                    });
                }
            };
            let qnn_name = cstr_opt(name_ptr).unwrap_or_default();
            let dims = if !dims_ptr.is_null() && rank > 0 {
                // SAFETY: `dims_ptr` points to `rank` u32s owned by `handle`.
                unsafe { std::slice::from_raw_parts(dims_ptr, rank as usize) }.to_vec()
            } else {
                Vec::new()
            };
            let quant = match qparams.quantizationEncoding {
                crate::ffi::QNN_QUANTIZATION_ENCODING_UNDEFINED => {
                    crate::shared_context::QuantEncoding::None
                }
                crate::ffi::QNN_QUANTIZATION_ENCODING_SCALE_OFFSET => {
                    // SAFETY: tag verified as `SCALE_OFFSET`.
                    let so = unsafe { qparams.__bindgen_anon_1.scaleOffsetEncoding };
                    crate::shared_context::QuantEncoding::ScaleOffset {
                        scale: so.scale,
                        offset: so.offset,
                    }
                }
                crate::ffi::QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET => {
                    // SAFETY: tag verified as `AXIS_SCALE_OFFSET`.
                    let ax = unsafe { qparams.__bindgen_anon_1.axisScaleOffsetEncoding };
                    let entries = if !ax.scaleOffset.is_null() && ax.numScaleOffsets > 0 {
                        // SAFETY: `ax.scaleOffset` has `ax.numScaleOffsets` elements owned by `handle`.
                        unsafe {
                            std::slice::from_raw_parts(ax.scaleOffset, ax.numScaleOffsets as usize)
                        }
                        .iter()
                        .map(|so| (so.scale, so.offset))
                        .collect()
                    } else {
                        Vec::new()
                    };
                    crate::shared_context::QuantEncoding::AxisScaleOffset {
                        axis: ax.axis,
                        scale_offsets: entries,
                    }
                }
                other => {
                    return Err(QnnError::ApiFailed {
                        backend,
                        operation: "QnnSystemContext_getMetadata",
                        raw_handle: 0,
                        code: 0,
                        category: "QNN_SYSTEM_ERROR",
                        detail: format!(
                            "unsupported quantization encoding {other} on graph I/O tensor '{qnn_name}'"
                        ),
                    });
                }
            };
            let mut elem_count = 1usize;
            for &d in &dims {
                let d_usize = usize::try_from(d).map_err(|_| QnnError::InvalidConfig {
                    field: "graph_io.dims",
                    reason: format!("dimension {d} overflows usize on tensor '{qnn_name}'"),
                })?;
                elem_count =
                    elem_count
                        .checked_mul(d_usize)
                        .ok_or_else(|| QnnError::InvalidConfig {
                            field: "graph_io.dims",
                            reason: format!(
                                "element count overflow for dims {dims:?} on tensor '{qnn_name}'"
                            ),
                        })?;
            }
            let byte_len =
                crate::ffi::qnn_dtype_storage_bytes(dtype, elem_count).ok_or_else(|| {
                    QnnError::InvalidConfig {
                        field: "graph_io.dataType",
                        reason: format!(
                            "unsupported QNN dtype 0x{dtype:x} on graph I/O tensor '{qnn_name}'"
                        ),
                    }
                })?;
            specs.push(crate::shared_context::IoTensorSpec {
                onnx_name: qnn_name.clone(),
                qnn_name,
                qnn_id: id,
                data_type: dtype,
                dims,
                quant,
                byte_len,
            });
        }
        Ok(specs)
    };

    let mut graph_names = Vec::with_capacity(num_graphs as usize);
    let mut graphs = Vec::with_capacity(num_graphs as usize);
    if !graphs_ptr.is_null() {
        for i in 0..num_graphs as usize {
            // SAFETY: `graphs_ptr` has `num_graphs` elements owned by `handle`.
            let g: QnnSystemContext_GraphInfo_t = unsafe { *graphs_ptr.add(i) };
            let (name_ptr, n_in, p_in, n_out, p_out) = match g.version {
                QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1 => unsafe {
                    let v = g.__bindgen_anon_1.graphInfoV1;
                    (
                        v.graphName,
                        v.numGraphInputs,
                        v.graphInputs,
                        v.numGraphOutputs,
                        v.graphOutputs,
                    )
                },
                QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2 => unsafe {
                    let v = g.__bindgen_anon_1.graphInfoV2;
                    (
                        v.graphName,
                        v.numGraphInputs,
                        v.graphInputs,
                        v.numGraphOutputs,
                        v.graphOutputs,
                    )
                },
                QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3 => unsafe {
                    let v = g.__bindgen_anon_1.graphInfoV3;
                    (
                        v.graphName,
                        v.numGraphInputs,
                        v.graphInputs,
                        v.numGraphOutputs,
                        v.graphOutputs,
                    )
                },
                _ => (
                    std::ptr::null(),
                    0,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                ),
            };
            if let Some(name) = cstr_opt(name_ptr) {
                graph_names.push(name.clone());
                graphs.push(ContextGraphMetadata {
                    name,
                    inputs: parse_tensor_specs(p_in, n_in)?,
                    outputs: parse_tensor_specs(p_out, n_out)?,
                });
            }
        }
    }

    Ok((
        ContextBinaryMetadata {
            backend_id,
            build_id: cstr_opt(build_ptr),
            core_api_version: core_v,
            backend_api_version: back_v,
            soc_version: cstr_opt(soc_ptr),
            num_context_tensors: num_ctx_tensors,
            graph_names,
            graphs,
        },
        blob_v,
    ))
}

fn create_backend_with_config(
    config: &QnnConfig,
    backend_create: unsafe extern "C" fn(
        Qnn_LogHandle_t,
        *mut *const QnnBackend_Config_t,
        *mut Qnn_BackendHandle_t,
    ) -> Qnn_ErrorHandle_t,
    raw_log: Qnn_LogHandle_t,
    out_backend: &mut Qnn_BackendHandle_t,
) -> Result<Qnn_ErrorHandle_t> {
    if config.backend != QnnBackendKind::Gpu {
        // SAFETY: NULL config array requests default backend configuration.
        return Ok(unsafe { backend_create(raw_log, std::ptr::null_mut(), out_backend) });
    }

    let mut owned_cstrings: Vec<CString> = Vec::new();
    let mut gpu_customs: Vec<QnnGpuBackend_CustomConfig_t> = Vec::new();
    if config.gpu.enable_tuning_mode {
        gpu_customs.push(QnnGpuBackend_CustomConfig_t {
            option: QNN_GPU_BACKEND_CONFIG_OPTION_ENABLE_TUNING_MODE,
            __bindgen_anon_1: QnnGpuBackend_CustomConfig_t__bindgen_ty_1 {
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
            __bindgen_anon_1: QnnGpuBackend_CustomConfig_t__bindgen_ty_1 {
                performanceCacheDir: cs.as_ptr(),
            },
        });
    }
    if gpu_customs.is_empty() {
        // SAFETY: NULL config uses default GPU backend configuration.
        return Ok(unsafe { backend_create(raw_log, std::ptr::null_mut(), out_backend) });
    }

    let backend_configs: Vec<QnnBackend_Config_t> = gpu_customs
        .iter_mut()
        .map(|custom| QnnBackend_Config_t {
            option: QNN_BACKEND_CONFIG_OPTION_CUSTOM,
            __bindgen_anon_1: QnnBackend_Config_t__bindgen_ty_1 {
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
    Ok(unsafe { backend_create(raw_log, ptrs.as_mut_ptr(), out_backend) })
}

fn configure_htp_perf_infrastructure(
    vtable: &QnnInterfaceV2_t,
    device_ordinal: u32,
    mode: HtpPerformanceMode,
    rpc_control_latency_us: u32,
    rpc_polling_time_us: u32,
    hmx_timeout_interval_us: Option<u32>,
    ddr_perf_mode: Option<u32>,
) -> Option<HtpPerfVote> {
    if mode == HtpPerformanceMode::Disabled {
        return None;
    }
    let get_infra = vtable.deviceGetInfrastructure?;
    let mut infra_ptr: QnnDevice_Infrastructure_t = std::ptr::null_mut();
    // SAFETY: Qualcomm's `QnnDevice.h` types the out-parameter as
    // `const QnnDevice_Infrastructure_t*` even though the backend writes to it;
    // deriving from `addr_of_mut!` preserves write provenance under Stacked Borrows.
    let status = unsafe { get_infra(std::ptr::addr_of_mut!(infra_ptr).cast_const()) };
    if status != QNN_SUCCESS || infra_ptr.is_null() {
        return None;
    }
    // SAFETY: on `QnnHtp`, `QnnDevice_Infrastructure_t` points to `QnnHtpDevice_Infrastructure_t`.
    let htp_infra = unsafe { std::ptr::read(infra_ptr.cast::<QnnHtpDevice_Infrastructure_t>()) };
    if htp_infra.infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF {
        return None;
    }
    // SAFETY: `infraType == PERF` selects the `perfInfra` union field.
    let perf_infra = unsafe { htp_infra.__bindgen_anon_1.perfInfra };
    let create_id = perf_infra.createPowerConfigId?;

    let mut power_config_id: u32 = 0;
    // SAFETY: device `device_ordinal`, core 0 (default HTP NSP).
    let status = unsafe { create_id(device_ordinal, 0, &mut power_config_id) };
    if status != QNN_SUCCESS {
        return None;
    }

    let applied = apply_htp_power_profile(
        &perf_infra,
        power_config_id,
        mode,
        rpc_control_latency_us,
        rpc_polling_time_us,
        hmx_timeout_interval_us,
        ddr_perf_mode,
    );
    let vote = HtpPerfVote {
        perf_infra,
        power_config_id,
        destroyed: false,
    };
    if !applied {
        // Drop releases the unused `power_config_id` cleanly.
        drop(vote);
        return None;
    }

    Some(vote)
}

fn apply_htp_power_profile(
    perf_infra: &QnnHtpDevice_PerfInfrastructure_t,
    power_config_id: u32,
    mode: HtpPerformanceMode,
    rpc_control_latency_us: u32,
    rpc_polling_time_us: u32,
    hmx_timeout_interval_us: Option<u32>,
    ddr_perf_mode: Option<u32>,
) -> bool {
    let Some(set_power) = perf_infra.setPowerConfig else {
        return false;
    };

    let dcvs = match mode {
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
            busVoltageCornerMin: DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
            busVoltageCornerTarget: DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
            busVoltageCornerMax: DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
            setCoreParams: 1,
            coreVoltageCornerMin: DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
            coreVoltageCornerTarget: DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
            coreVoltageCornerMax: DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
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
            setSleepDisable: 1,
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
            setSleepDisable: 1,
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
        HtpPerformanceMode::Disabled => return false,
    };

    let dcvs_cfg = QnnHtpPerfInfrastructure_PowerConfig_t {
        option: QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3,
        __bindgen_anon_1: QnnHtpPerfInfrastructure_PowerConfig_t__bindgen_ty_1 {
            dcvsV3Config: dcvs,
        },
    };
    let effective_polling = match mode {
        HtpPerformanceMode::Burst => rpc_polling_time_us
            .min(crate::ffi::QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_MAX_RPC_POLLING_TIME),
        HtpPerformanceMode::SustainedHighPerformance => rpc_polling_time_us.min(1000),
        HtpPerformanceMode::Balanced | HtpPerformanceMode::PowerSaver => 0,
        HtpPerformanceMode::Disabled => 0,
    };
    let rpc_latency_cfg = QnnHtpPerfInfrastructure_PowerConfig_t {
        option: QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY,
        __bindgen_anon_1: QnnHtpPerfInfrastructure_PowerConfig_t__bindgen_ty_1 {
            rpcControlLatencyConfig: rpc_control_latency_us,
        },
    };
    let rpc_polling_cfg = QnnHtpPerfInfrastructure_PowerConfig_t {
        option: QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME,
        __bindgen_anon_1: QnnHtpPerfInfrastructure_PowerConfig_t__bindgen_ty_1 {
            rpcPollingTimeConfig: effective_polling,
        },
    };

    let mut configs: [*const QnnHtpPerfInfrastructure_PowerConfig_t; 4] = match mode {
        HtpPerformanceMode::Burst | HtpPerformanceMode::SustainedHighPerformance => [
            &dcvs_cfg,
            &rpc_latency_cfg,
            &rpc_polling_cfg,
            std::ptr::null(),
        ],
        HtpPerformanceMode::Balanced | HtpPerformanceMode::PowerSaver => [
            &dcvs_cfg,
            &rpc_polling_cfg,
            std::ptr::null(),
            std::ptr::null(),
        ],
        HtpPerformanceMode::Disabled => [std::ptr::null(); 4],
    };

    // SAFETY: all power config structs live on the stack for the synchronous `setPowerConfig` call.
    let mut effective_dcvs_cfg = dcvs_cfg;
    let mut status = unsafe { set_power(power_config_id, configs.as_mut_ptr()) };
    if status != QNN_SUCCESS && matches!(mode, HtpPerformanceMode::Burst) {
        // Older HTP architectures cap at `TURBO_PLUS` rather than `MAX_VOLTAGE_CORNER`.
        let mut fallback_dcvs = dcvs;
        fallback_dcvs.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
        fallback_dcvs.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
        fallback_dcvs.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
        fallback_dcvs.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
        fallback_dcvs.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
        fallback_dcvs.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
        effective_dcvs_cfg = QnnHtpPerfInfrastructure_PowerConfig_t {
            option: QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3,
            __bindgen_anon_1: QnnHtpPerfInfrastructure_PowerConfig_t__bindgen_ty_1 {
                dcvsV3Config: fallback_dcvs,
            },
        };
        let mut fallback_configs: [*const QnnHtpPerfInfrastructure_PowerConfig_t; 4] = [
            &effective_dcvs_cfg,
            &rpc_latency_cfg,
            &rpc_polling_cfg,
            std::ptr::null(),
        ];
        status = unsafe { set_power(power_config_id, fallback_configs.as_mut_ptr()) };
    }
    if status != QNN_SUCCESS {
        tracing::debug!(
            status = status & 0xFFFF,
            "QnnHtpPerfInfrastructure setPowerConfig returned non-success; continuing with default clocks"
        );
        return false;
    }
    // Best-effort optional HMX timeout and DDR perf mode votes (applied separately so older
    // HTP architectures that reject either option still keep the core DCVS v3 vote intact).
    if let Some(hmx_us) = hmx_timeout_interval_us
        && matches!(
            mode,
            HtpPerformanceMode::Burst | HtpPerformanceMode::SustainedHighPerformance
        )
    {
        let hmx_cfg = QnnHtpPerfInfrastructure_PowerConfig_t {
            option:
                crate::ffi::QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_TIMEOUT_INTERVAL_US,
            __bindgen_anon_1: QnnHtpPerfInfrastructure_PowerConfig_t__bindgen_ty_1 {
                hmxTimeoutIntervalUsConfig: hmx_us,
            },
        };
        let mut opt_cfgs: [*const QnnHtpPerfInfrastructure_PowerConfig_t; 2] =
            [&hmx_cfg, std::ptr::null()];
        let hmx_status = unsafe { set_power(power_config_id, opt_cfgs.as_mut_ptr()) };
        if hmx_status != QNN_SUCCESS {
            tracing::debug!(
                status = hmx_status & 0xFFFF,
                hmx_us,
                "QnnHtpPerfInfrastructure rejected optional HMX timeout config"
            );
        }
    }
    if let Some(ddr_mode) = ddr_perf_mode
        && matches!(
            mode,
            HtpPerformanceMode::Burst | HtpPerformanceMode::SustainedHighPerformance
        )
    {
        let ddr_cfg = QnnHtpPerfInfrastructure_PowerConfig_t {
            option: crate::ffi::QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DDR_PERF_MODE,
            __bindgen_anon_1: QnnHtpPerfInfrastructure_PowerConfig_t__bindgen_ty_1 {
                ddrPerfModeConfig: ddr_mode,
            },
        };
        // QAIRT requires the active DCVS v3 config alongside `DDR_PERF_MODE`.
        let mut opt_cfgs: [*const QnnHtpPerfInfrastructure_PowerConfig_t; 4] = [
            &effective_dcvs_cfg,
            &rpc_polling_cfg,
            &ddr_cfg,
            std::ptr::null(),
        ];
        let ddr_status = unsafe { set_power(power_config_id, opt_cfgs.as_mut_ptr()) };
        if ddr_status != QNN_SUCCESS {
            tracing::debug!(
                status = ddr_status & 0xFFFF,
                ddr_mode,
                "QnnHtpPerfInfrastructure rejected optional DDR perf mode config"
            );
        }
    }
    true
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
