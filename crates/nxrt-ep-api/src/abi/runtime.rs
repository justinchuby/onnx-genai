use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

use nxrt_ort_sys as ort;

use super::device::{DeviceBoundary, RegisteredDevice};
use super::ffi_helpers::MAX_PLUGIN_THREAD_STATES;
use super::host::{
    HostKernelContext, check_compute_status, check_status, ort_api_base, release_status,
};
use super::memory_info;
use crate::error::{EpError, Result};
use crate::kernel::{ARG_BYTES, ARG_DEVICE, ARG_FLOPS, CAT_KERNEL_WORKER, Kernel};
use crate::tensor::{TensorMut, TensorView};

pub(super) struct PluginRuntime {
    // Original payload/OrtValue owners survive Drop's ReleaseNodeComputeInfos,
    // ReleaseEp, and ReleaseFactory, as well as every KernelShared ReleaseState.
    pub(super) initializer_owners: Vec<Arc<super::host::HostInitializer>>,
    pub(super) path: std::path::PathBuf,
    // Kept as a lifetime anchor for every function pointer and plugin object released in Drop.
    pub(super) lib: Arc<super::code::NativeCodeImage>,
    pub(super) factory: *mut ort::OrtEpFactory,
    pub(super) ep: *mut ort::OrtEp,
    pub(super) release_factory:
        Option<unsafe extern "C" fn(*mut ort::OrtEpFactory) -> *mut ort::OrtStatus>,
    pub(super) compute_infos: Vec<*mut ort::OrtNodeComputeInfo>,
    pub(super) registered_device: Option<RegisteredDevice>,
    pub(super) device: Option<DeviceBoundary>,
    // An attached EP releases its compute infos and EP before dropping this
    // handle. Only the handle's factory runtime can release the factory itself.
    pub(super) cuda_factory_owner: Option<super::cuda_plugin::CudaPluginFactoryHandle>,
}

unsafe impl Send for PluginRuntime {}
unsafe impl Sync for PluginRuntime {}

impl PluginRuntime {
    pub(super) fn load_from_library(
        library: &super::PluginLibrary,
        registration_name: Option<&CStr>,
    ) -> Result<Self> {
        if let Some(factory) = &library.attached_cuda_factory {
            let (_, original) = factory.factory_parts();
            if library.execution != super::PluginExecution::StrictDevice
                || registration_name.is_some()
                || !library.session_options.pre_factory.is_empty()
                || library.governed_device != original.governed_device
            {
                return Err(EpError::EpLoadFailed {
                    path: library.path.clone(),
                    reason: "attached CUDA factory requires its original Device profile, registration, and authority; pass pre-factory options when opening the factory".into(),
                });
            }
            return Self::load_from_cuda_factory(factory, library);
        }
        let mut runtime = Self::create_factory(library, registration_name)?;
        if library.execution != super::PluginExecution::Host {
            runtime.register_device(
                library.empty_device_enumeration || library.governed_device.is_some(),
                library
                    .governed_device
                    .as_ref()
                    .map(|memory| memory.ordinal()),
            )?;
        }
        Self::initialize_ep(runtime, library)
    }

    fn load_from_cuda_factory(
        handle: &super::cuda_plugin::CudaPluginFactoryHandle,
        library: &super::PluginLibrary,
    ) -> Result<Self> {
        let (factory, _) = handle.factory_parts();
        debug_assert!(factory.ep.is_null());
        let runtime = Self {
            initializer_owners: Vec::new(),
            path: factory.path.clone(),
            lib: Arc::clone(&factory.lib),
            factory: factory.factory,
            ep: ptr::null_mut(),
            release_factory: None,
            compute_infos: Vec::new(),
            registered_device: None,
            device: None,
            cuda_factory_owner: Some(handle.clone()),
        };
        Self::initialize_ep(runtime, library)
    }

    pub(super) fn register_device(
        &mut self,
        empty: bool,
        expected_ordinal: Option<u32>,
    ) -> Result<()> {
        if unsafe { (*self.factory).ort_version_supported } < 23 {
            return Err(self.load_error(
                "Native device execution requires ORT EP ABI 1.23 or newer for allocator and transfer callbacks; upgrade the plugin or select the Host profile",
            ));
        }
        if unsafe { (*self.factory).ReleaseEp }.is_none() {
            return Err(self.load_error(
                "Native device execution requires OrtEpFactory.ReleaseEp to own EP lifetimes; use a complete device plugin",
            ));
        }
        let registration = RegisteredDevice::open(self, empty)?;
        if let Some(expected) = expected_ordinal
            && registration.ordinal() != expected
        {
            return Err(self.load_error(&format!(
                "configured device {expected} registered device {}; bind the factory to the selected device allocator",
                registration.ordinal()
            )));
        }
        self.registered_device = Some(registration);
        Ok(())
    }

    pub(super) fn device_registration(&self) -> Option<&RegisteredDevice> {
        if let Some(owner) = &self.cuda_factory_owner {
            owner.factory_parts().0.registered_device.as_ref()
        } else {
            self.registered_device.as_ref()
        }
    }

    fn initialize_ep(mut runtime: Self, library: &super::PluginLibrary) -> Result<Self> {
        let library_path = &library.path;
        let hardware = [match runtime.device_registration() {
            Some(device) => device.hardware(),
            None if library.execution == super::PluginExecution::Host => {
                super::device::cpu_hardware_device()
            }
            None => {
                return Err(runtime.load_error(
                    "Device execution has no allocator registration; open a configured device factory",
                ));
            }
        }];
        let metadata = [ptr::null()];
        let factory_ep_name = unsafe { (*runtime.factory).GetName }.and_then(|get_name| {
            let ptr = unsafe { get_name(runtime.factory) };
            (!ptr.is_null())
                .then(|| unsafe { CStr::from_ptr(ptr) }.to_str().ok())
                .flatten()
        });
        let session_options = library
            .session_options
            .clone()
            .with_ep_prefix(factory_ep_name)
            .with_staged_marker(library.execution == super::PluginExecution::StagedDevice);
        // SAFETY: the aligned arrays, immutable options and EP out-pointer
        // remain live for this synchronous CreateEp call.
        let mut ep = ptr::null_mut();
        let status = unsafe {
            let create_ep = (*runtime.factory)
                .CreateEp
                .ok_or_else(|| EpError::EpLoadFailed {
                    path: library_path.to_path_buf(),
                    reason: "OrtEpFactory.CreateEp is null; use a complete plugin EP factory"
                        .into(),
                })?;
            create_ep(
                runtime.factory,
                hardware.as_ptr(),
                metadata.as_ptr(),
                hardware.len(),
                session_options.as_ort(),
                super::host::host_default_logger(),
                &mut ep,
            )
        };
        check_status(library_path, "OrtEpFactory.CreateEp", status)?;
        if ep.is_null() {
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: "OrtEpFactory.CreateEp returned a null EP; check plugin Host-device support and session options".into(),
            });
        }
        if !ep.is_aligned() {
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: format!(
                    "OrtEpFactory.CreateEp returned a misaligned OrtEp pointer ({ep:p}, required alignment {}); return a properly aligned OrtEp struct",
                    std::mem::align_of::<ort::OrtEp>()
                ),
            });
        }
        runtime.ep = ep;
        if let Some(registration) = runtime.device_registration() {
            let explicit = runtime.default_memory_device()?;
            let info = registration.resolve(explicit).ok_or_else(|| runtime.load_error(
                &format!("default memory {explicit:?} does not match a registered device allocator (including alignment); use a plugin that registers its device default with EpDevice_AddAllocatorInfo"),
            ))?;
            runtime.device = Some(DeviceBoundary {
                info,
                transaction: runtime
                    .cuda_factory_owner
                    .as_ref()
                    .map_or_else(Default::default, |factory| factory.device_transaction()),
            });
        } else {
            runtime.require_host_memory_boundary()?;
        }
        Ok(runtime)
    }

    pub(super) fn load_error(&self, reason: &str) -> EpError {
        EpError::EpLoadFailed {
            path: self.path.clone(),
            reason: reason.into(),
        }
    }

    fn default_memory_device(&self) -> Result<Option<memory_info::MemoryDevice>> {
        if unsafe { (*self.ep).ort_version_supported } < 27 {
            return Ok(None);
        }
        let Some(get_default) = (unsafe { (*self.ep).GetDefaultMemoryDevice }) else {
            return Ok(None);
        };
        let mut device = ptr::null();
        let status = unsafe { get_default(self.ep, &mut device) };
        check_status(&self.path, "OrtEp.GetDefaultMemoryDevice", status)?;
        if device.is_null() {
            return Ok(None);
        }
        memory_info::memory_device(device).map(Some).ok_or_else(|| self.load_error(
            "plugin returned an unknown default memory descriptor; create it through Native's OrtApi",
        ))
    }

    fn require_host_memory_boundary(&self) -> Result<()> {
        let host = memory_info::host_cpu_memory_device();
        if let Some(desc) = self.default_memory_device()?.filter(|&desc| desc != host) {
            return Err(self.load_error(&format!(
                "plugin selected non-Host default memory {desc:?}; the Native Host profile exposes only {host:?}. Select the plugin's Host boundary or explicitly opt in to Native device execution"
            )));
        }
        Ok(())
    }

    pub(super) fn create_factory_only(
        library: &super::PluginLibrary,
        registration_name: Option<&CStr>,
    ) -> Result<Self> {
        Self::create_factory(library, registration_name)
    }

    fn create_factory(
        library: &super::PluginLibrary,
        registration_name: Option<&CStr>,
    ) -> Result<Self> {
        if library.attached_cuda_factory.is_some() {
            return Err(EpError::EpLoadFailed {
                path: library.path.clone(),
                reason: "plugin already has a live configured CUDA factory; compile using the retained Device factory instead of opening a second factory".into(),
            });
        }
        let library_path = &library.path;
        let lib = Arc::clone(&library.image);
        type CreateEpFactories = unsafe extern "C" fn(
            *const c_char,
            *const ort::OrtApiBase,
            *const ort::OrtLogger,
            *mut *mut ort::OrtEpFactory,
            usize,
            *mut usize,
        ) -> *mut ort::OrtStatus;
        type ReleaseEpFactory = unsafe extern "C" fn(*mut ort::OrtEpFactory) -> *mut ort::OrtStatus;
        // SAFETY: Optional release symbol from the same plugin ABI.
        let release_factory = unsafe {
            lib.library()
                .get::<ReleaseEpFactory>(b"ReleaseEpFactory")
                .ok()
                .map(|symbol| *symbol)
        };
        let require_release = || {
            if library.execution != super::PluginExecution::Host && release_factory.is_none() {
                return Err(EpError::EpLoadFailed {
                    path: library_path.to_path_buf(),
                    reason: "Native Device factory requires the ReleaseEpFactory export before construction; use a plugin that can tear down its factory and device leases".into(),
                });
            }
            Ok(())
        };
        let mut factories: [*mut ort::OrtEpFactory; 1] = [ptr::null_mut()];
        let mut num_factories = 0usize;
        let name_ptr = registration_name.map_or(ptr::null(), CStr::as_ptr);
        let action = if let Some(create_configured) = lib.extensions().create_configured_factory {
            let error = |reason| EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason,
            };
            if library.governed_device.is_some()
                && library.execution == super::PluginExecution::Host
            {
                return Err(error(
                    "governed factory requires the trusted Native Device profile; select that profile".into(),
                ));
            }
            require_release()?;
            let entries = &library.session_options.pre_factory;
            let (keys, values): (Vec<_>, Vec<_>) = entries
                .iter()
                .map(|(key, value)| (key.as_ptr(), value.as_ptr()))
                .unzip();
            let governed_abi = library
                .governed_device
                .as_ref()
                .map(super::GovernedDeviceMemory::abi);
            let governed_ptr = governed_abi.as_ref().map_or(ptr::null(), ptr::from_ref);
            let _pin = if library.governed_device.is_some() {
                Some(lib.retain_for_callback()?)
            } else {
                None
            };
            // SAFETY: `governed_ptr` (if non-null), `keys`, `values`, and `factories[0]`
            // remain valid for the duration of this synchronous FFI call.
            let status = unsafe {
                create_configured(
                    governed_ptr,
                    name_ptr,
                    ort_api_base(),
                    keys.as_ptr(),
                    values.as_ptr(),
                    keys.len(),
                    &mut factories[0],
                )
            };
            if let Err(error) =
                check_status(library_path, "nxrt_ep_create_configured_factory_v1", status)
            {
                if let Some(release) = release_factory
                    && !factories[0].is_null()
                {
                    release_status(unsafe { release(factories[0]) });
                }
                return Err(error);
            }
            num_factories = usize::from(!factories[0].is_null());
            "nxrt_ep_create_configured_factory_v1"
        } else if let Some(memory) = &library.governed_device {
            let error = |reason| EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason,
            };
            if library.execution == super::PluginExecution::Host {
                return Err(error(
                    "governed factory requires the trusted Native Device profile; select that profile".into(),
                ));
            }
            let create = lib
                .extensions()
                .create_governed_factory
                .ok_or_else(|| error(
                    "governed factory requires nxrt_ep_create_governed_factory_v1 (via nxrt_ep_query_extensions_v1 or direct symbol); use a plugin with Native governed allocation support".into(),
                ))?;
            require_release()?;
            apply_pre_factory_options(library)?;
            // Even failed construction can retire backing asynchronously.
            let _pin = lib.retain_for_callback()?;
            let status =
                unsafe { create(&memory.abi(), name_ptr, ort_api_base(), &mut factories[0]) };
            if let Err(error) =
                check_status(library_path, "nxrt_ep_create_governed_factory_v1", status)
            {
                if let Some(release) = release_factory
                    && !factories[0].is_null()
                {
                    release_status(unsafe { release(factories[0]) });
                }
                return Err(error);
            }
            num_factories = usize::from(!factories[0].is_null());
            "nxrt_ep_create_governed_factory_v1"
        } else {
            // SAFETY: Symbol type matches ONNX Runtime's plugin EP C ABI.
            let create = unsafe { lib.library().get::<CreateEpFactories>(b"CreateEpFactories") }.map_err(|err| {
                EpError::EpLoadFailed {
                    path: library_path.to_path_buf(),
                    reason: format!(
                        "CreateEpFactories symbol was not found ({err}); fix by using an ONNX Runtime plugin-EP library built against the plugin EP C ABI"
                    ),
                }
            })?;
            require_release()?;
            apply_pre_factory_options(library)?;
            // SAFETY: Output pointers reference live stack storage and API base is static.
            let status = unsafe {
                create(
                    name_ptr,
                    ort_api_base(),
                    super::host::host_default_logger(),
                    factories.as_mut_ptr(),
                    factories.len(),
                    &mut num_factories,
                )
            };
            check_status(library_path, "CreateEpFactories", status)?;
            "CreateEpFactories"
        };
        if num_factories == 0 || factories[0].is_null() {
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: format!(
                    "{action} returned no factories; check that the plugin supports this platform, factory profile and ABI version"
                ),
            });
        }
        let factory = factories[0];
        let supported_version = unsafe { (*factory).ort_version_supported };
        if supported_version == 0 || supported_version > ort::ORT_API_VERSION {
            if let Some(release_factory) = release_factory {
                // SAFETY: The factory was returned by CreateEpFactories and the
                // optional release callback was resolved from that same library.
                let status = unsafe { release_factory(factory) };
                release_status(status);
            }
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: format!(
                    "plugin factory requires ORT API version {supported_version}, but this host supports version {}; fix by using a plugin built for a compatible ORT plugin-EP ABI",
                    ort::ORT_API_VERSION
                ),
            });
        }
        Ok(Self {
            path: library_path.to_path_buf(),
            lib,
            factory,
            ep: ptr::null_mut(),
            release_factory,
            compute_infos: Vec::new(),
            initializer_owners: Vec::new(),
            registered_device: None,
            device: None,
            cuda_factory_owner: None,
        })
    }
}

pub(super) fn apply_pre_factory_options(library: &super::PluginLibrary) -> Result<()> {
    let entries = &library.session_options.pre_factory;
    if entries.is_empty() {
        return Ok(());
    }
    let configure = library
        .image
        .extensions()
        .configure
        .ok_or_else(|| EpError::EpLoadFailed {
            path: library.path.clone(),
            reason: "pre-factory options require a plugin exporting nxrt_ep_configure_v1 (via nxrt_ep_query_extensions_v1 or direct symbol); use a compatible plugin or remove the nxrt.pre_factory entries".into(),
        })?;
    let (keys, values): (Vec<_>, Vec<_>) = entries
        .iter()
        .map(|(key, value)| (key.as_ptr(), value.as_ptr()))
        .unzip();
    let code = unsafe { configure(keys.as_ptr(), values.as_ptr(), keys.len()) };
    if code != 0 {
        return Err(EpError::EpLoadFailed {
            path: library.path.clone(),
            reason: format!(
                "plugin rejected pre-factory options {:?} (status {code}); check the plugin's supported keys, value formats and build features",
                entries.keys().collect::<Vec<_>>()
            ),
        });
    }
    Ok(())
}

impl Drop for PluginRuntime {
    fn drop(&mut self) {
        // SAFETY: Release callbacks belong to the plugin objects this runtime
        // owns, and the dynamic library is still loaded while they run.
        unsafe {
            if !self.ep.is_null()
                && !self.compute_infos.is_empty()
                && let Some(release_infos) = (*self.ep).ReleaseNodeComputeInfos
            {
                release_infos(
                    self.ep,
                    self.compute_infos.as_mut_ptr(),
                    self.compute_infos.len(),
                );
            }
            if !self.ep.is_null()
                && let Some(release_ep) = (*self.factory).ReleaseEp
            {
                release_ep(self.factory, self.ep);
            }
            self.registered_device.take();
            if let Some(release_factory) = &self.release_factory {
                let st = release_factory(self.factory);
                if !st.is_null() {
                    release_status(st);
                }
            }
        }
    }
}

pub(super) struct PluginKernelShared {
    pub(super) runtime: Arc<PluginRuntime>,
    pub(super) info: *mut ort::OrtNodeComputeInfo,
    pub(super) semantic_state: super::semantic_state::Declaration,
    pub(super) compute_context: super::host::HostNodeComputeContext,
    pub(super) create_state: unsafe extern "C" fn(
        *mut ort::OrtNodeComputeInfo,
        *mut ort::OrtNodeComputeContext,
        *mut *mut c_void,
    ) -> *mut ort::OrtStatus,
    pub(super) compute: unsafe extern "C" fn(
        *mut ort::OrtNodeComputeInfo,
        *mut c_void,
        *mut ort::OrtKernelContext,
    ) -> *mut ort::OrtStatus,
    pub(super) release_state:
        Option<unsafe extern "C" fn(*mut ort::OrtNodeComputeInfo, *mut c_void)>,
    /// Plugin state, one per thread that has executed this kernel.
    ///
    /// Per-thread because a plugin may be thread-affine -- the MLX one is, and
    /// reusing its state from a second thread fails on the next token. The
    /// entries are bounded by [`MAX_PLUGIN_THREAD_STATES`]: the decode path
    /// uses a small fixed set of threads, so exceeding it means threads are
    /// being created per call, and quietly accumulating plugin state for each
    /// would be a leak that only shows up as memory growth much later.
    pub(super) states: Mutex<HashMap<std::thread::ThreadId, *mut c_void>>,
    pub(super) index: usize,
    pub(super) calls: AtomicU64,
    pub(super) capture_live: AtomicBool,
    pub(super) device_label: Arc<str>,
    pub(super) dynamic_output_dtypes: Option<Vec<nxrt_ir::DataType>>,
    pub(super) host_provider: Arc<dyn crate::ExecutionProvider>,
    pub(super) resource_domain: Option<crate::resources::ResourceDomain>,
    pub(super) scratch_peak: Arc<AtomicUsize>,
    pub(super) input_bindings: super::host::CompiledInputBindings,
    pub(super) context_scratch: Mutex<Vec<super::host::HostContextScratch>>,
    pub(super) device_contract: Option<super::device::DeviceContract>,
}

unsafe impl Send for PluginKernelShared {}
unsafe impl Sync for PluginKernelShared {}

impl PluginKernelShared {
    pub(super) fn call_create_state(&self, state: &mut *mut c_void) -> ort::OrtStatusPtr {
        // The ABI gives CreateState a mutable handle, but the host context
        // only exposes the immutable fused name during this call.
        let context = ptr::from_ref(&self.compute_context).cast_mut().cast();
        unsafe { (self.create_state)(self.info, context, state) }
    }
}

impl Drop for PluginKernelShared {
    /// Release every per-thread state.
    ///
    /// Known limitation: these are released on whichever thread drops the
    /// session, not on the thread that created each one. For a plugin that is
    /// merely thread-affine for *execution* that is fine, and it is what the
    /// one plugin exercised here does; for a plugin whose teardown is also
    /// thread-affine it is not, and the fix is to own the executing threads so
    /// each state can be released on its own. Left as is because the executor
    /// does not own those threads today, and leaking state instead would be a
    /// worse trade.
    fn drop(&mut self) {
        if let Some(release_state) = self.release_state
            && let Ok(states) = self.states.get_mut()
        {
            for (_, state) in states.drain() {
                // SAFETY: each state was returned by this compute-info's
                // CreateState and is released before PluginRuntime releases
                // the compute infos.
                unsafe { release_state(self.info, state) };
            }
        }
    }
}

/// A native-runtime kernel backed by an ORT plugin `OrtNodeComputeInfo`.
#[derive(Clone)]
pub struct PluginCompiledKernel {
    pub(super) shared: Arc<PluginKernelShared>,
}

/// An invocation bound to one compiled Device kernel and one output policy.
/// Preparation does not allocate Device buffers or publish logical state.
pub struct PreparedDeviceInvocation {
    kernel: PluginCompiledKernel,
    host_slots: Box<[usize]>,
    aliases: Option<super::device::DeviceAliases>,
}

impl PreparedDeviceInvocation {
    /// Warm once and record a fixed CUDA invocation on this exact compiled
    /// plan. The result owns every binding and never allocates Device scratch
    /// during recording or replay. In-place inputs are consumed even on error;
    /// a successful warmup applies one step of the model's state transition.
    pub fn capture_fixed_cuda(
        &self,
        inputs: Vec<super::PluginDeviceInput<'_>>,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<super::CapturedDeviceInvocation> {
        if !self.host_slots.is_empty() {
            return Err(super::device::kernel_error(
                "CUDA capture requires resident outputs; request explicit readback from the captured invocation after replay",
            ));
        }
        let shared = &self.kernel.shared;
        let partition = shared
            .device_contract
            .as_ref()
            .expect("prepared Device invocation")
            .invocation_partition(extents)?;
        super::device::capture_device_invocation(shared, &partition, inputs, self.aliases.as_ref())
    }

    /// Bind an owned allocation from the same CUDA factory to one compiled input
    /// without uploading, copying, or materializing the full tensor.
    ///
    /// # Safety
    /// All prior device work using this allocation must have completed. No
    /// outstanding capture, graph replay, or external pointer may access it
    /// independently of this owner. Back and initialize every byte read by
    /// the plan and back every byte written at each invocation, including
    /// when rebinding an output as the next input.
    pub unsafe fn bind_cuda_input(
        &self,
        index: usize,
        allocation: super::cuda_plugin::CudaPluginBuffer,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<super::PluginDeviceTensor> {
        let shared = &self.kernel.shared;
        let partition = shared
            .device_contract
            .as_ref()
            .expect("prepared Device invocation")
            .invocation_partition(extents)?;
        partition.bind_cuda_input(&shared.runtime, index, allocation)
    }

    /// Run with Host seeds, read-only residents or exclusive in-place
    /// allocations in compiled input order. An in-place allocation is consumed
    /// even on failure; callers must not reuse a previous logical state after
    /// a failed in-place step.
    ///
    /// For symbolic geometry, supply extents for every boundary symbol from
    /// the caller's shape contract; this checks bindings, not shape equations.
    /// A zero-length input is valid for symbolic geometry and skips upload.
    /// Outputs must be nonempty. Nothing is returned until the invocation
    /// fence and every selected readback succeed.
    pub fn run(
        &self,
        inputs: Vec<super::PluginDeviceInput<'_>>,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<Vec<super::PluginDeviceOutput>> {
        let shared = &self.kernel.shared;
        let partition = shared
            .device_contract
            .as_ref()
            .expect("prepared Device invocation")
            .invocation_partition(extents)?;
        super::device::execute_prepared_device(
            shared,
            &partition,
            inputs,
            &self.host_slots,
            self.aliases.as_ref(),
        )
    }
}

impl PluginCompiledKernel {
    /// Like `execute_external_to_device`, with explicit synchronous Host readback.
    ///
    /// # Safety
    /// The producer must uphold the contract of `execute_external_to_device`.
    #[doc(hidden)]
    pub unsafe fn execute_external_to_host(
        &self,
        producer: Box<dyn FnMut(usize) -> Result<usize>>,
    ) -> Result<Vec<u8>> {
        self.require_external_device_invocation()?;
        let contract = self
            .shared
            .device_contract
            .as_ref()
            .expect("checked Device plan")
            .static_partition()?;
        super::device::execute_external_to_host(&self.shared, contract, producer)
    }

    /// Check that a Session can prepare a single-input external invocation.
    #[doc(hidden)]
    pub fn require_external_device_invocation(&self) -> Result<()> {
        self.require_stateless_semantic_inventory()?;
        let contract = self
            .shared
            .device_contract
            .as_ref()
            .ok_or_else(|| {
                super::device::kernel_error("external producer requires an opted-in Device plan")
            })?
            .static_partition()?;
        contract.require_resident()?;
        if contract.input_count() != 1 || contract.output_count() != 1 {
            return Err(super::device::kernel_error(
                "external producer requires exactly one compiled input and output",
            ));
        }
        Ok(())
    }

    /// Submit one external input on this stateless Device kernel's exact stream.
    ///
    /// # Safety
    /// The producer must keep its allocation and deleter image in the callback
    /// owner, order its accesses on the supplied stream, and return immutable,
    /// nonaliasing storage of the compiled input's shape, alignment and dtype.
    #[doc(hidden)]
    pub unsafe fn execute_external_to_device(
        &self,
        producer: Box<dyn FnMut(usize) -> Result<usize>>,
    ) -> Result<super::PluginDeviceTensor> {
        self.require_external_device_invocation()?;
        let contract = self
            .shared
            .device_contract
            .as_ref()
            .expect("checked Device plan")
            .static_partition()?;
        super::device::execute_external_to_device(&self.shared, contract, producer)
    }

    /// Fix the output disposition of a reusable, stateless Device invocation.
    /// This accepts only a strict Device kernel; prepare from the owning
    /// Session when using Session port order.
    pub fn prepare_device_invocation(
        &self,
        dispositions: &[super::PluginOutputDisposition],
    ) -> Result<PreparedDeviceInvocation> {
        self.prepare_device_invocation_with_aliases(dispositions, &[])
    }

    /// Request exact input/output aliases certified by this compiled plan.
    /// Aliased outputs must remain resident and their inputs must transfer
    /// exclusive ownership at invocation time.
    pub fn prepare_device_invocation_with_aliases(
        &self,
        dispositions: &[super::PluginOutputDisposition],
        aliases: &[super::PluginDeviceAlias],
    ) -> Result<PreparedDeviceInvocation> {
        self.require_stateless_semantic_inventory()?;
        let contract = self
            .shared
            .device_contract
            .as_ref()
            .ok_or_else(|| {
                super::device::kernel_error("resident invocation requires an opted-in Device plan; select the strict Device profile")
            })?;
        let output_count = contract.resident_output_count()?;
        if dispositions.len() != output_count {
            return Err(super::device::kernel_error(format!(
                "expected {output_count} output dispositions, got {}; specify one disposition per compiled port",
                dispositions.len(),
            )));
        }
        let aliases = if aliases.is_empty() {
            None
        } else {
            let query = self.shared.runtime.lib.extensions().query_device_alias.ok_or_else(|| {
                super::device::kernel_error(
                    "this plugin does not certify exact Device output aliasing; install a plugin advertising CAP_DEVICE_ALIAS_V1",
                )
            })?;
            let mut inputs = std::collections::HashSet::new();
            let mut outputs = std::collections::HashSet::new();
            for &super::PluginDeviceAlias { input, output } in aliases {
                if input >= contract.resident_input_count()
                    || dispositions.get(output) != Some(&super::PluginOutputDisposition::Resident)
                    || !inputs.insert(input)
                    || !outputs.insert(output)
                {
                    return Err(super::device::kernel_error(format!(
                        "invalid Device alias {input} -> {output}; pair distinct existing inputs and resident outputs exactly once"
                    )));
                }
                // SAFETY: this callback and the live compute-info belong to
                // the same trusted, pinned plugin image.
                if unsafe { query(self.shared.info, input, output) } != 1 {
                    return Err(super::device::kernel_error(format!(
                        "compiled Device plan does not authorize alias {input} -> {output}; use separate allocations or compile a plan with a proven final in-place writer"
                    )));
                }
            }
            Some(super::device::DeviceAliases::new(aliases))
        };
        Ok(PreparedDeviceInvocation {
            kernel: self.clone(),
            host_slots: dispositions
                .iter()
                .enumerate()
                .filter_map(|(slot, disposition)| {
                    (*disposition == super::PluginOutputDisposition::Host).then_some(slot)
                })
                .collect(),
            aliases,
        })
    }

    /// Ordinal of the hardware accepted by the plugin's device registration.
    /// Host-profile plugins do not register execution hardware.
    pub fn registered_device_ordinal(&self) -> Option<u32> {
        self.shared
            .runtime
            .device_registration()
            .map(RegisteredDevice::ordinal)
    }

    /// Inspect the allocation protocol selected for this compiled plan.
    #[cfg(feature = "staged-kv-tail-test-probe")]
    pub fn uses_kernel_sized_outputs_for_test(&self) -> bool {
        self.shared.dynamic_output_dtypes.is_some()
    }

    /// Maximum compact Host verification rows certified by this exact plan.
    pub fn host_kv_tail_rows(&self, input: &str, output: &str, positions: &str) -> Option<u32> {
        self.shared.dynamic_output_dtypes.as_ref()?;
        let symbol: &[u8] = b"nxrt_query_host_kv_tail_v1\0";
        #[cfg(feature = "staged-kv-tail-test-probe")]
        let symbol = if staged_tail_opted_in() {
            b"nxrt_test_query_staged_kv_tail_v1\0"
        } else {
            symbol
        };
        self.query_host_kv_tail_rows(symbol, input, output, positions)
    }

    #[cfg(feature = "staged-kv-tail-test-probe")]
    pub fn staged_caller_sized_kv_tail_rows_for_test(
        &self,
        input: &str,
        output: &str,
        positions: &str,
    ) -> Option<u32> {
        if self.shared.dynamic_output_dtypes.is_some()
            || self.shared.device_contract.is_some()
            || !staged_tail_opted_in()
        {
            return None;
        }
        self.query_host_kv_tail_rows(
            b"nxrt_test_query_staged_kv_tail_v1\0",
            input,
            output,
            positions,
        )
    }

    /// Maximum compact rows for caller-sized outputs with original retained Host history.
    pub fn host_retained_kv_tail_rows(
        &self,
        input: &str,
        output: &str,
        positions: &str,
    ) -> Option<u32> {
        if self.shared.dynamic_output_dtypes.is_some() || self.shared.device_contract.is_some() {
            return None;
        }
        self.query_host_kv_tail_rows(
            b"nxrt_query_host_retained_kv_tail_v1\0",
            input,
            output,
            positions,
        )
    }

    fn query_host_kv_tail_rows(
        &self,
        symbol: &[u8],
        input: &str,
        output: &str,
        positions: &str,
    ) -> Option<u32> {
        type BoundExtent = unsafe extern "C" fn(*const ort::OrtKernelContext, usize, usize) -> i64;
        type Query = unsafe extern "C" fn(
            *const ort::OrtNodeComputeInfo,
            *const c_char,
            *const c_char,
            *const c_char,
            BoundExtent,
        ) -> u32;
        let input = CString::new(input).ok()?;
        let output = CString::new(output).ok()?;
        let positions = CString::new(positions).ok()?;
        // SAFETY: the compute info and optional symbol belong to the same
        // pinned image. Names are borrowed only for this query.
        let rows = unsafe {
            let lib = self.shared.runtime.lib.library();
            let query = lib.get::<Query>(symbol).ok()?;
            query(
                self.shared.info,
                input.as_ptr(),
                output.as_ptr(),
                positions.as_ptr(),
                super::host::bound_output_extent,
            )
        };
        (rows != 0).then_some(rows)
    }

    /// Cold cached inventory from this actual compiled compute-info. Missing
    /// or unknown plugin declarations cannot certify portable snapshot/restore.
    pub fn require_stateless_semantic_inventory(&self) -> Result<()> {
        self.shared.semantic_state.require_stateless()
    }
    /// Cold opt-in to a bounded and synchronous Host write on the actual
    /// compiled partition. Names only identify ports within this plan.
    pub fn supports_host_alias(
        &self,
        input: &str,
        output: &str,
        slot: &str,
        axis: u32,
        rows: u32,
    ) -> bool {
        type Query = unsafe extern "C" fn(
            *const ort::OrtNodeComputeInfo,
            *const c_char,
            *const c_char,
            *const c_char,
            u32,
            u32,
        ) -> i32;
        let (Ok(input), Ok(output), Ok(slot)) = (
            CString::new(input),
            CString::new(output),
            CString::new(slot),
        ) else {
            return false;
        };
        // SAFETY: optional versioned symbol from the pinned image that owns
        // this Compile result; the borrowed names remain alive for the query.
        unsafe {
            self.shared
                .runtime
                .lib
                .library()
                .get::<Query>(b"nxrt_query_host_alias_v1\0")
                .is_ok_and(|query| {
                    query(
                        self.shared.info,
                        input.as_ptr(),
                        output.as_ptr(),
                        slot.as_ptr(),
                        axis,
                        rows,
                    ) == 1
                })
        }
    }

    fn compute<'a>(
        &'a self,
        mut context: HostKernelContext<'a>,
        execution: crate::resources::KernelExecutionContext<'a>,
    ) -> Result<HostKernelContext<'a>> {
        if let Some(resources) = execution.resources() {
            let domain = self.shared.resource_domain.as_ref().ok_or_else(|| EpError::KernelFailed(
                "plugin received native resources but compilation had no governed model domain; compile with the configured governed Host provider".into()))?;
            if !resources.uses_domain(domain) {
                return Err(EpError::KernelFailed("plugin execution resources belong to another model domain; prepare scopes from this compiled graph's domain".into()));
            }
        }
        context.resources = execution.resources();
        context.native_code = Some(&self.shared.runtime.lib);
        context.prepare_scratch(
            self.shared.host_provider.as_ref(),
            self.shared.scratch_peak.as_ref(),
            execution.workspace(),
        );
        let mut states = self.shared.states.lock().map_err(|_| {
            EpError::KernelFailed(
                "plugin fused-subgraph state mutex was poisoned; recreate the session".into(),
            )
        })?;
        let thread_id = std::thread::current().id();
        let state = if let Some(&state) = states.get(&thread_id) {
            state
        } else {
            // Bounded, because each entry holds plugin-side resources until the
            // session ends. Decode runs on a small fixed set of threads, so
            // passing this means threads are being created per call and the map
            // would grow without limit -- better to say so than to leak.
            if states.len() >= MAX_PLUGIN_THREAD_STATES {
                return Err(EpError::KernelFailed(format!(
                    "the execution provider plugin has been asked to run fused subgraph {} from \
                     more than {MAX_PLUGIN_THREAD_STATES} threads, and it holds per-thread state \
                     for each. Why: plugin state is created per executing thread because plugins \
                     may be thread-affine, so a caller creating a fresh thread per call would \
                     grow it without bound. Fix by running generation from a bounded thread pool, \
                     or set ONNX_GENAI_BACKEND=ort to run without the plugin",
                    self.shared.index
                )));
            }
            let mut state: *mut c_void = ptr::null_mut();
            let status = self.shared.call_create_state(&mut state);
            check_status(
                &self.shared.runtime.path,
                "OrtNodeComputeInfo.CreateState",
                status,
            )?;
            states.insert(thread_id, state);
            state
        };
        // Released before calling into the plugin. The map only guards *state
        // lookup*; holding it across Compute would serialise every fused
        // subgraph in the process behind one lock, which is the opposite of
        // why the state is per-thread in the first place.
        drop(states);
        let _span = nxrt_tracer::global_context().map(|trace| {
            let bytes = context.byte_size();
            let span = trace
                .span(
                    format!("plugin_fused_{}", self.shared.index),
                    CAT_KERNEL_WORKER,
                )
                .without_source();
            nxrt_tracer::annotate_current_span_with(|| {
                let args = nxrt_tracer::Args::new()
                    .with(ARG_DEVICE, self.shared.device_label.to_string())
                    .with(ARG_BYTES, bytes as u64)
                    .with(ARG_FLOPS, 0_u64);
                if let Some(index) = self.registered_device_ordinal() {
                    args.with("device_index", u64::from(index))
                } else {
                    args
                }
            });
            span
        });
        // SAFETY: The kernel context is a stack-owned HostKernelContext whose
        // OrtValue pointers borrow the input/output TensorViews for this call.
        // The plugin must not retain them after Compute returns (ORT contract).
        let status = unsafe {
            (self.shared.compute)(
                self.shared.info,
                state,
                (&mut context as *mut HostKernelContext).cast::<ort::OrtKernelContext>(),
            )
        };
        // Not `check_status`: that reports a load failure and tells the reader
        // to check plugin compatibility and ORT_API_VERSION, which is exactly
        // wrong once the plugin has already loaded, compiled and run. A
        // failure here is about this call.
        let execution = check_compute_status(&self.shared.runtime.path, self.shared.index, status);
        let cleanup = context.finish_scratch(execution.is_ok());
        if let Err(error) = execution {
            if let Err(cleanup) = cleanup {
                return Err(EpError::KernelFailed(format!(
                    "{error}; additionally, Host scratch cleanup failed: {cleanup}; recreate the plugin execution plan"
                )));
            }
            return Err(error);
        }
        cleanup?;
        self.shared.calls.fetch_add(1, Ordering::Relaxed);
        Ok(context)
    }
}

#[cfg(feature = "staged-kv-tail-test-probe")]
fn staged_tail_opted_in() -> bool {
    std::env::var("NXRT_STAGED_KV_TAIL_TEST_PROBE").as_deref() == Ok("1")
}

impl Kernel for PluginCompiledKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            crate::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: crate::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        if let Some(contract) = &self.shared.device_contract {
            let contract = contract.partition_for_host_bindings(inputs, outputs)?;
            if kernel_execution_context.resources().is_some()
                || kernel_execution_context.workspace().is_some()
            {
                return Err(super::device::kernel_error(
                    "this profile does not accept governed execution resources or borrowed scratch; use the Host profile for a governed session",
                ));
            }
            return super::device::execute(&self.shared, &contract, inputs, outputs, |_| Ok(()));
        }
        let scratch = self
            .shared
            .context_scratch
            .lock()
            .ok()
            .and_then(|mut pool| pool.pop())
            .unwrap_or_default();
        let context = self.compute(
            HostKernelContext::new_with_compiled_bindings(
                inputs,
                outputs,
                &self.shared.input_bindings,
                scratch,
            )?,
            kernel_execution_context,
        )?;
        let compact_check = context.require_compact_kv_outputs_acquired();
        let scratch = context.into_scratch();
        if let Ok(mut pool) = self.shared.context_scratch.lock()
            && pool.len() < 4
        {
            pool.push(scratch);
        }
        compact_check?;
        Ok(())
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        self.shared.dynamic_output_dtypes.is_some()
    }

    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested: &[bool],

        kernel_execution_context: crate::resources::KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<crate::KernelSizedOutput>>> {
        let dtypes = self.shared.dynamic_output_dtypes.as_ref().ok_or_else(|| {
            EpError::KernelFailed("plugin kernel was compiled with static output allocation".into())
        })?;
        self.compute(
            HostKernelContext::dynamic_with_compiled_bindings(
                inputs,
                dtypes,
                requested,
                &self.shared.input_bindings,
            )?,
            kernel_execution_context,
        )?
        .into_dynamic_outputs()
    }

    fn supports_bound_kernel_sized_outputs(&self) -> bool {
        self.shared.dynamic_output_dtypes.is_some()
    }

    fn execute_bound_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested: &[bool],
        bound: &mut [Option<TensorMut>],
        kernel_execution_context: crate::resources::KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<crate::KernelSizedOutput>>> {
        let dtypes = self.shared.dynamic_output_dtypes.as_ref().ok_or_else(|| {
            EpError::KernelFailed("plugin kernel was compiled with static output allocation".into())
        })?;
        let mut context = HostKernelContext::dynamic_with_compiled_bindings(
            inputs,
            dtypes,
            requested,
            &self.shared.input_bindings,
        )?;
        context.bind_dynamic_outputs(bound)?;
        self.compute(context, kernel_execution_context)?
            .into_dynamic_outputs()
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        false
    }
}

#[cfg(all(test, unix))]
mod factory_release_tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader and a C compiler")]
    fn governed_factory_is_explicit_and_never_uses_the_legacy_export() {
        use super::super::{
            PluginDeviceFactory, PluginDeviceGeometry, PluginLibrary, StrictDevicePluginSpec,
        };
        use nxrt_ir::DeviceType;
        use nxrt_memory_api::{DeviceKey, Tier};
        use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let dir = root
            .join("target")
            .join(format!("governed-factory-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        for hook in [false, true] {
            let path = dir.join(if hook { "versioned.so" } else { "legacy.so" });
            assert!(
                std::process::Command::new("cc")
                    .args([
                        "-shared",
                        "-fPIC",
                        if hook { "-DHAS_HOOK=1" } else { "-DHAS_HOOK=0" }
                    ])
                    .arg(root.join("tests/fixtures/governed_factory.c"))
                    .arg("-o")
                    .arg(&path)
                    .status()
                    .unwrap()
                    .success()
            );
            let legacy = unsafe { super::super::PluginLibrary::open(&path) }.unwrap();
            let error = |library: &super::super::PluginLibrary| {
                PluginRuntime::create_factory(library, Some(c"fixture"))
                    .err()
                    .expect("fixture must reject creation")
                    .to_string()
            };
            assert!(error(&legacy).contains("CreateEpFactories returned no factories"));
            let ledger = LeaseLedger::new_for_device(DeviceKey::device(7), 11, 0, 0);
            let governor = Arc::new(LedgerGovernor::new(ledger.clone()));
            let weak = Arc::downgrade(&governor);
            assert!(super::super::GovernedDeviceMemory::new(8, governor.clone()).is_err());
            let memory = super::super::GovernedDeviceMemory::new(7, governor).unwrap();
            let requested = legacy.require_governed_factory(memory.clone());
            assert!(error(&requested).contains("requires the trusted Native Device profile"));
            drop(requested);
            let open = |roots: &str, memory| {
                let options = super::super::PluginSessionOptions::new([(
                    "nxrt.pre_factory.fixture.roots".into(),
                    roots.into(),
                )])
                .unwrap();
                // SAFETY: the fixture is built above and rejects execution.
                let spec = unsafe {
                    StrictDevicePluginSpec::new(
                        path.clone(),
                        Some("fixture".into()),
                        "fixture",
                        DeviceType::Custom(0),
                        options,
                        PluginDeviceFactory::Governed(memory),
                        PluginDeviceGeometry::Static,
                    )
                }
                .unwrap();
                unsafe { PluginLibrary::open_native(spec.spec()) }.unwrap()
            };
            if hook {
                let invalid = open("/wrong", memory.clone());
                assert!(error(&invalid).contains("plugin rejected pre-factory options"));
            }
            let device = open("/wheel-b:/wheel-a", memory);
            let message = error(&device);
            assert!(
                message.contains(if hook {
                    "nxrt_ep_create_governed_factory_v1 returned no factories"
                } else {
                    "governed factory requires nxrt_ep_create_governed_factory_v1"
                }),
                "{message}"
            );
            assert_eq!(ledger.used(Tier::Device), 0);
            if hook {
                ledger.set_limit(Tier::Device, 12);
                let runtime = PluginRuntime::create_factory(&device, Some(c"fixture")).unwrap();
                let image = Arc::clone(&device.image);
                drop(device);
                drop(runtime);
                assert_eq!(ledger.used(Tier::Device), 12);
                assert!(weak.upgrade().is_some());
                let settle = unsafe {
                    image
                        .library()
                        .get::<unsafe extern "C" fn() -> i32>(b"settle_deferred_lease")
                }
                .unwrap();
                assert_eq!(unsafe { settle() }, 0);
                assert_eq!(ledger.used(Tier::Device), 0);
                assert!(weak.upgrade().is_none());
            }
        }
    }

    #[repr(C)]
    struct Factory {
        api: ort::OrtEpFactory,
        order: AtomicUsize,
    }
    unsafe extern "C" fn release_ep(factory: *mut ort::OrtEpFactory, _ep: *mut ort::OrtEp) {
        let factory = unsafe { &*factory.cast::<Factory>() };
        factory.order.store(
            factory.order.load(Ordering::SeqCst) * 10 + 1,
            Ordering::SeqCst,
        );
    }
    unsafe extern "C" fn release_factory(factory: *mut ort::OrtEpFactory) -> *mut ort::OrtStatus {
        let factory = unsafe { &*factory.cast::<Factory>() };
        factory.order.store(
            factory.order.load(Ordering::SeqCst) * 10 + 2,
            Ordering::SeqCst,
        );
        ptr::null_mut()
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "requires the OS dynamic loader; native unit tests cover release ordering"
    )]
    fn failed_ep_creation_releases_factory_and_live_ep_precedes_factory_release() {
        for live_ep in [false, true] {
            // SAFETY: all vtable pointer fields are Option function pointers;
            // zero initializes their valid None representation.
            let mut factory = Factory {
                api: unsafe { std::mem::zeroed() },
                order: AtomicUsize::new(0),
            };
            factory.api.ReleaseEp = Some(release_ep);
            let mut ep: ort::OrtEp = unsafe { std::mem::zeroed() };
            let library: libloading::Library = libloading::os::unix::Library::this().into();
            let runtime = PluginRuntime {
                path: Default::default(),
                lib: super::super::code::NativeCodeImage::new(library),
                factory: &mut factory.api,
                ep: if live_ep { &mut ep } else { ptr::null_mut() },
                release_factory: Some(release_factory),
                compute_infos: vec![],
                initializer_owners: vec![],
                registered_device: None,
                cuda_factory_owner: None,
                device: None,
            };
            drop(runtime);
            assert_eq!(
                factory.order.load(Ordering::SeqCst),
                if live_ep { 12 } else { 2 }
            );
        }
    }
}

#[cfg(test)]
mod memory_device_tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
    fn memory_boundary_accepts_only_the_exposed_host_device() {
        #[repr(C)]
        struct MemoryEp {
            api: ort::OrtEp,
            device: *const ort::OrtMemoryDevice,
        }

        unsafe extern "C" fn get_device(
            ep: *const ort::OrtEp,
            out: *mut *const ort::OrtMemoryDevice,
        ) -> ort::OrtStatusPtr {
            // SAFETY: The test passes the first field of a live MemoryEp and a writable out pointer.
            unsafe { *out = (*ep.cast::<MemoryEp>()).device };
            ptr::null_mut()
        }

        let mut factory = ort::OrtEpFactory::default();
        let mut ep = MemoryEp {
            api: ort::OrtEp {
                ort_version_supported: ort::ORT_API_VERSION,
                GetDefaultMemoryDevice: Some(get_device),
                ..Default::default()
            },
            device: ptr::null(),
        };
        let library: libloading::Library = libloading::os::unix::Library::this().into();
        let runtime = PluginRuntime {
            path: "test-plugin".into(),
            lib: super::super::code::NativeCodeImage::new(library),
            factory: &mut factory,
            ep: ptr::from_mut(&mut ep).cast(),
            release_factory: None,
            compute_infos: vec![],
            initializer_owners: vec![],
            registered_device: None,
            cuda_factory_owner: None,
            device: None,
        };
        // SAFETY: The test owns every fixture descriptor and releases it after the query.
        unsafe {
            for (vendor, id, alignment) in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 64)] {
                let mut info = ptr::null_mut();
                assert!(
                    memory_info::create(
                        c"Test CPU".as_ptr(),
                        ort::OrtMemoryInfoDeviceType_CPU,
                        vendor,
                        id,
                        ort::OrtDeviceMemoryType_DEFAULT,
                        alignment,
                        ort::OrtDeviceAllocator,
                        &mut info,
                    )
                    .is_null()
                );
                (*runtime.ep.cast::<MemoryEp>()).device = memory_info::device_from_info(info);
                let result = runtime.require_host_memory_boundary();
                memory_info::release(info);
                if (vendor, id, alignment) == (0, 0, 0) {
                    result.unwrap();
                } else {
                    let error = result.unwrap_err().to_string();
                    assert!(error.contains("non-Host default memory"), "{error}");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires NXRT_MLX_PLUGIN_PATH, ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 and Metal"]
    fn mlx_device_memory_is_negotiated_but_not_mislabelled_host() {
        let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
            .expect("set NXRT_MLX_PLUGIN_PATH to the trusted MLX plugin built for this test");
        // SAFETY: the hardware fixture explicitly selects a trusted plugin.
        let image = unsafe { super::super::PluginLibrary::open(std::path::Path::new(&path)) }
            .expect("open the selected MLX hardware fixture library");
        let err = match PluginRuntime::load_from_library(&image, None) {
            Ok(_) => panic!("MLX device mode was treated as a Host plugin"),
            Err(err) => err,
        };
        let message = err.to_string();
        let mlx = memory_info::MemoryDevice {
            kind: ort::OrtMemoryInfoDeviceType_GPU,
            memory_type: ort::OrtDeviceMemoryType_DEFAULT,
            vendor: 0x106b,
            id: 0,
            alignment: 64,
        };
        assert!(
            message.contains(&format!("selected non-Host default memory {mlx:?}"))
                && message.contains("explicitly opt in to Native device execution"),
            "expected a negotiated MLX device refusal, got {message}"
        );
    }
}
