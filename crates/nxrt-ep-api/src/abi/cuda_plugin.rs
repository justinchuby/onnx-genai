//! Dynamic discovery and process-level search-root registry for the first-party
//! CUDA plugin execution provider (`libnxrt_ep_cuda_plugin.so` /
//! `nxrt_ep_cuda_plugin.dll`).
//!
//! Host crates (`nxrt-session`, `nxrt-engine`, `nxrt-python`)
//! use this module to locate and load `nxrt-ep-cuda-plugin` at runtime
//! instead of statically linking `nxrt-ep-cuda`.

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use nxrt_ir::{DataType, DeviceId};
use nxrt_ort_sys as ort;

use super::extensions::{
    DeviceArgmaxV1, NxrtDeviceGraphApiV1, NxrtDeviceRuntimeApiV1, NxrtOffloadTelemetryV1,
    ResolvedPluginExtensions,
};
use super::governed::GovernedDeviceMemory;
use super::host::{check_status, ort_api_base, release_status};
use crate::offload::{
    DeviceOffloadPolicy, GlobalOffloadStats, WeightKeyTrace, WeightPagingTraceEntry,
};
use crate::{ArgmaxTieBreak, DeviceGraphOwner, DeviceGraphSlot, DeviceGraphToken, EpError, Result};

/// Explicit path override pointing directly to the CUDA plugin `cdylib`.
pub const CUDA_EP_LIB_ENV: &str = "ONNX_GENAI_CUDA_EP_LIB";

/// Platform shared-library filename for `nxrt-ep-cuda-plugin`.
#[must_use]
pub const fn cuda_plugin_filename() -> &'static str {
    if cfg!(windows) {
        "nxrt_ep_cuda_plugin.dll"
    } else if cfg!(target_os = "macos") {
        "libnxrt_ep_cuda_plugin.dylib"
    } else {
        "libnxrt_ep_cuda_plugin.so"
    }
}

fn search_roots_store() -> &'static Mutex<Vec<PathBuf>> {
    static ROOTS: OnceLock<Mutex<Vec<PathBuf>>> = OnceLock::new();
    ROOTS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Register ordered root directories (for example Python wheel `site-packages`
/// roots) to search when discovering `nxrt-ep-cuda-plugin` and forwarding
/// `nxrt.pre_factory.cuda.wheel_search_paths` to the plugin.
pub fn set_cuda_plugin_search_paths(paths: impl IntoIterator<Item = PathBuf>) {
    let mut guard = search_roots_store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = paths
        .into_iter()
        .filter(|p| !p.as_os_str().is_empty())
        .collect();
}

/// Return the currently registered CUDA plugin / wheel search roots.
#[must_use]
pub fn cuda_plugin_search_paths() -> Vec<PathBuf> {
    search_roots_store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Encode the canonical pre-factory configuration key/value pairs for
/// `nxrt-ep-cuda-plugin` (`cuda.wheel_search_paths`,
/// `cuda.device_ordinal`, and `cuda.offload.*`).
///
/// Fails closed if any registered wheel search root cannot be encoded into a
/// valid UTF-8 platform path list rather than silently omitting the roots.
pub fn cuda_plugin_pre_factory_pairs(
    ordinal: u32,
    offload_policy: Option<DeviceOffloadPolicy>,
) -> Result<Vec<(String, String)>> {
    let roots = cuda_plugin_search_paths();
    cuda_plugin_pre_factory_pairs_with(&roots, ordinal, offload_policy)
}

fn cuda_plugin_pre_factory_pairs_with(
    roots: &[PathBuf],
    ordinal: u32,
    offload_policy: Option<DeviceOffloadPolicy>,
) -> Result<Vec<(String, String)>> {
    let mut pairs = Vec::new();
    if !roots.is_empty() {
        for root in roots {
            let Some(root_str) = root.to_str() else {
                return Err(EpError::EpLoadFailed {
                    path: root.clone(),
                    reason: "CUDA wheel search root must be a valid UTF-8 path".into(),
                });
            };
            if root_str.contains('\0') {
                return Err(EpError::EpLoadFailed {
                    path: root.clone(),
                    reason: "CUDA wheel search root contains an embedded NUL byte and cannot cross the plugin C ABI".into(),
                });
            }
        }
        let joined = std::env::join_paths(roots).map_err(|error| EpError::EpLoadFailed {
            path: roots[0].clone(),
            reason: format!(
                "cannot encode CUDA wheel search roots for plugin configuration: {error}"
            ),
        })?;
        let joined = joined.into_string().map_err(|_| EpError::EpLoadFailed {
            path: roots[0].clone(),
            reason: "CUDA wheel search roots must be valid UTF-8 paths".into(),
        })?;
        pairs.push(("cuda.wheel_search_paths".to_owned(), joined));
    }
    pairs.push(("cuda.device_ordinal".to_owned(), ordinal.to_string()));
    let policy = offload_policy.unwrap_or_default();
    pairs.extend(policy.to_configure_pairs());
    Ok(pairs)
}

/// Discover the CUDA EP plugin shared library using a deterministic search order:
/// 1. Explicit `ONNX_GENAI_CUDA_EP_LIB` environment variable (must exist; fails
///    closed if set to a missing path rather than silently loading another copy).
/// 2. Registered search roots (`set_cuda_plugin_search_paths`), checking
///    `<root>/<lib>`, `<root>/nxrt/<lib>`, and `<root>/nxrt_ep_cuda/<lib>`.
/// 3. Sibling of `std::env::current_exe()` (covers `target/{debug,release}`
///    and colocated binary bundles), plus `deps/` for `cargo test` binaries.
pub fn discover_cuda_plugin_library() -> Result<PathBuf> {
    discover_cuda_plugin_library_with(
        std::env::var_os(CUDA_EP_LIB_ENV).map(PathBuf::from),
        &cuda_plugin_search_paths(),
        std::env::current_exe().ok().as_deref(),
    )
}

fn discover_cuda_plugin_library_with(
    explicit_env: Option<PathBuf>,
    search_roots: &[PathBuf],
    current_exe: Option<&Path>,
) -> Result<PathBuf> {
    let filename = cuda_plugin_filename();
    if let Some(explicit) = explicit_env {
        if explicit.as_os_str().is_empty() || !explicit.is_absolute() {
            return Err(EpError::EpLoadFailed {
                path: explicit.clone(),
                reason: format!(
                    "{CUDA_EP_LIB_ENV}='{}' must be an absolute path to {filename}; \
                     unset {CUDA_EP_LIB_ENV} for automatic discovery or pass a full absolute file path",
                    explicit.display()
                ),
            });
        }
        if explicit.is_file() {
            return Ok(explicit);
        }
        return Err(EpError::EpLoadFailed {
            path: explicit.clone(),
            reason: format!(
                "{CUDA_EP_LIB_ENV} points to '{}', which does not exist or is not a file; \
                 build `nxrt-ep-cuda-plugin --features cuda` or point {CUDA_EP_LIB_ENV} to a valid {filename}",
                explicit.display()
            ),
        });
    }

    let mut searched = Vec::new();
    for root in search_roots {
        for candidate in [
            root.join(filename),
            root.join("nxrt_plugins").join(filename),
            root.join("nxrt").join(filename),
            root.join("nxrt_ep_cuda").join(filename),
        ] {
            if candidate.is_file() {
                return Ok(candidate);
            }
            searched.push(candidate);
        }
    }

    if let Some(exe_dir) = current_exe.and_then(Path::parent) {
        let mut exe_candidates = vec![exe_dir.join(filename)];
        if let Some(parent) = exe_dir.parent() {
            exe_candidates.push(parent.join(filename));
        }
        for candidate in exe_candidates {
            if candidate.is_file() {
                return Ok(candidate);
            }
            searched.push(candidate);
        }
    }

    let attempted = if searched.is_empty() {
        "<none>".to_owned()
    } else {
        searched
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    Err(EpError::EpLoadFailed {
        path: PathBuf::from(filename),
        reason: format!(
            "could not locate CUDA EP plugin '{filename}' (checked: {attempted}); \
             build `cargo build --release -p nxrt-ep-cuda-plugin --features cuda`, \
             install the `nxrt-ep-cuda` wheel, or set {CUDA_EP_LIB_ENV} to its full path"
        ),
    })
}

/// Process-retained handle to the loaded first-party CUDA plugin library and
/// its validated [`ResolvedPluginExtensions`].
struct LoadedCudaPlugin {
    _library: libloading::Library,
    extensions: ResolvedPluginExtensions,
}

fn loaded_cuda_plugin_slot() -> &'static Mutex<Option<Arc<LoadedCudaPlugin>>> {
    static SLOT: OnceLock<Mutex<Option<Arc<LoadedCudaPlugin>>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

fn load_cuda_plugin_extensions() -> Option<Arc<LoadedCudaPlugin>> {
    let mut guard = loaded_cuda_plugin_slot()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(cached) = guard.as_ref() {
        return Some(Arc::clone(cached));
    }
    let path = discover_cuda_plugin_library().ok()?;
    // SAFETY: loading a verified local shared library; retained for process lifetime.
    let library = unsafe { libloading::Library::new(&path) }.ok()?;
    // SAFETY: `library` is moved into `LoadedCudaPlugin` and outlives all callbacks.
    let extensions = unsafe { ResolvedPluginExtensions::from_library(&path, &library) }.ok()?;
    // Forward any registered wheel search roots BEFORE any probe triggers CUDA
    // library resolution, so the plugin does not lock into `ProbedWithoutRoots`.
    let roots = cuda_plugin_search_paths();
    if !roots.is_empty()
        && let Some(configure) = extensions.configure
        && let Ok(joined) = std::env::join_paths(&roots)
        && let Some(joined_str) = joined.to_str()
        && let Ok(value_cstr) = std::ffi::CString::new(joined_str)
    {
        let key = c"cuda.wheel_search_paths".as_ptr();
        let val = value_cstr.as_ptr();
        // SAFETY: both pointers are valid NUL-terminated UTF-8 strings for this call.
        let _ = unsafe { configure(&key, &val, 1) };
    }
    let loaded = Arc::new(LoadedCudaPlugin {
        _library: library,
        extensions,
    });
    *guard = Some(Arc::clone(&loaded));
    Some(loaded)
}

/// Probe whether CUDA device `ordinal` is available through the dynamically
/// discovered CUDA EP plugin without creating a factory. Returns `false` if the
/// plugin cannot be located, was built without CUDA, or reports the device absent.
#[must_use]
pub fn probe_cuda_available(ordinal: u32) -> bool {
    let Some(plugin) = load_cuda_plugin_extensions() else {
        return false;
    };
    let Some(probe) = plugin.extensions.probe_device_available else {
        return false;
    };
    // SAFETY: `plugin._library` stays alive across the call.
    unsafe { probe(ordinal) == 1 }
}

fn resolve_offload_telemetry() -> Option<(Arc<LoadedCudaPlugin>, NxrtOffloadTelemetryV1)> {
    offload_telemetry(load_cuda_plugin_extensions()?)
}

fn offload_telemetry(
    plugin: Arc<LoadedCudaPlugin>,
) -> Option<(Arc<LoadedCudaPlugin>, NxrtOffloadTelemetryV1)> {
    let query = plugin.extensions.query_offload_telemetry?;
    let mut table = NxrtOffloadTelemetryV1::default();
    // SAFETY: `table` is a valid initialized stack buffer and `plugin` stays pinned.
    if unsafe { query(&mut table) } != 0 {
        return None;
    }
    Some((plugin, table))
}

/// Query process-wide CUDA weight-offload counters via the loaded CUDA plugin.
/// Returns zeroes when no CUDA plugin is loaded or telemetry is unavailable.
#[must_use]
pub fn query_cuda_offload_stats() -> GlobalOffloadStats {
    load_cuda_plugin_extensions()
        .and_then(read_offload_stats)
        .unwrap_or_default()
}

/// Observe the retained plugin only. A metrics scrape must never discover or
/// load libraries. Absence and a failed query are distinct from zero activity.
#[must_use]
pub fn loaded_cuda_offload_stats() -> Option<GlobalOffloadStats> {
    let plugin = loaded_cuda_plugin_slot()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()?;
    read_offload_stats(plugin)
}

fn read_offload_stats(plugin: Arc<LoadedCudaPlugin>) -> Option<GlobalOffloadStats> {
    let (_plugin, table) = offload_telemetry(plugin)?;
    let query_stats = table.query_stats?;
    let mut stats = GlobalOffloadStats::default();
    // SAFETY: `stats` is valid writable stack storage; `_plugin` stays alive.
    (unsafe { query_stats(&mut stats) } == 0).then_some(stats)
}

/// Reset process-wide CUDA weight-offload counters via the loaded CUDA plugin.
pub fn reset_cuda_offload_stats() {
    if let Some((_plugin, table)) = resolve_offload_telemetry()
        && let Some(reset) = table.reset_stats
    {
        // SAFETY: `_plugin` keeps the library loaded for the call.
        let _ = unsafe { reset() };
    }
}

/// Query pinned hot-set `(keys, bytes)` via the loaded CUDA plugin.
#[must_use]
pub fn query_cuda_pinned_hot_set() -> (u64, u64) {
    let Some((_plugin, table)) = resolve_offload_telemetry() else {
        return (0, 0);
    };
    let Some(query) = table.query_pinned_hot_set else {
        return (0, 0);
    };
    let (mut keys, mut bytes) = (0u64, 0u64);
    // SAFETY: both out-pointers are valid stack slots; `_plugin` stays alive.
    if unsafe { query(&mut keys, &mut bytes) } == 0 {
        (keys, bytes)
    } else {
        (0, 0)
    }
}

/// Query the CUDA weight-paging key trace via the loaded CUDA plugin.
#[must_use]
pub fn query_cuda_weight_paging_key_trace() -> Vec<(u64, WeightKeyTrace)> {
    let Some((_plugin, table)) = resolve_offload_telemetry() else {
        return Vec::new();
    };
    let Some(query) = table.query_weight_paging_trace else {
        return Vec::new();
    };
    let mut total = 0usize;
    // SAFETY: null `out` queries total entry count.
    if unsafe { query(std::ptr::null_mut(), 0, &mut total) } != 0 || total == 0 {
        return Vec::new();
    }
    let mut entries = vec![WeightPagingTraceEntry::default(); total];
    let mut written = 0usize;
    // SAFETY: `entries` holds `total` writable elements; `_plugin` stays alive.
    if unsafe { query(entries.as_mut_ptr(), entries.len(), &mut written) } != 0 {
        return Vec::new();
    }
    entries
        .into_iter()
        .take(written)
        .map(|entry| (entry.key, entry.trace))
        .collect()
}

type ReleaseEpFactoryFn = unsafe extern "C" fn(*mut ort::OrtEpFactory) -> *mut ort::OrtStatus;

struct CudaPluginFactoryInner {
    path: PathBuf,
    // Kept alive as lifetime anchor; dropped AFTER `factory` in `Drop`.
    _library: Arc<LoadedCudaPlugin>,
    factory: *mut ort::OrtEpFactory,
    release_factory: ReleaseEpFactoryFn,
    device: DeviceId,
    runtime_api: NxrtDeviceRuntimeApiV1,
    graph_api: Option<NxrtDeviceGraphApiV1>,
    device_argmax: Option<DeviceArgmaxV1>,
    // Retained for the lifetime of governed plugin allocations.
    _governed: Option<GovernedDeviceMemory>,
}

// SAFETY: Every C callback in `ep-cuda-plugin` synchronizes internal factory
// state through its own `Mutex` and CUDA context binding.
unsafe impl Send for CudaPluginFactoryInner {}
unsafe impl Sync for CudaPluginFactoryInner {}

impl Drop for CudaPluginFactoryInner {
    fn drop(&mut self) {
        if !self.factory.is_null() {
            // SAFETY: `self.factory` was returned by this library and `_library`
            // is still live during `Drop::drop`.
            let status = unsafe { (self.release_factory)(self.factory) };
            release_status(status);
            self.factory = std::ptr::null_mut();
        }
    }
}

impl CudaPluginFactoryInner {
    fn deallocate_raw(
        &self,
        ptr: *mut std::ffi::c_void,
        size: usize,
        alignment: usize,
    ) -> Result<()> {
        let dealloc = self.runtime_api.deallocate.ok_or_else(|| {
            EpError::KernelFailed("CUDA plugin missing deallocate callback".into())
        })?;
        let status = unsafe { dealloc(self.factory, ptr, size, alignment) };
        check_status(&self.path, "cuda_plugin.deallocate", status)
    }
}

/// Device allocation owned by a specific [`CudaPluginFactoryHandle`].
///
/// Holds a strong reference to its creating factory so the factory and plugin
/// library can never be torn down while any buffer remains live, and rejects
/// cross-factory transfers or double-free.
pub struct CudaPluginBuffer {
    owner: Arc<CudaPluginFactoryInner>,
    raw: *mut std::ffi::c_void,
    size: usize,
    alignment: usize,
    device: DeviceId,
    released: bool,
}

// SAFETY: The raw pointer is a CUDA device address synchronized through `owner`.
unsafe impl Send for CudaPluginBuffer {}
unsafe impl Sync for CudaPluginBuffer {}

impl CudaPluginBuffer {
    #[must_use]
    pub const fn len(&self) -> usize {
        self.size
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.size == 0
    }

    #[must_use]
    pub const fn alignment(&self) -> usize {
        self.alignment
    }

    #[must_use]
    pub const fn device_id(&self) -> DeviceId {
        self.device
    }

    #[must_use]
    pub const fn as_ptr(&self) -> *const std::ffi::c_void {
        self.raw.cast_const()
    }

    #[must_use]
    pub fn as_mut_ptr(&mut self) -> *mut std::ffi::c_void {
        self.raw
    }

    /// Explicitly release this allocation on its owning factory, surfacing any
    /// plugin error (such as refusing to free a buffer pinned by a live graph).
    pub fn deallocate(mut self) -> Result<()> {
        if self.released {
            return Ok(());
        }
        self.owner
            .deallocate_raw(self.raw, self.size, self.alignment)?;
        self.released = true;
        Ok(())
    }
}

impl Drop for CudaPluginBuffer {
    fn drop(&mut self) {
        if !self.released && !self.raw.is_null() {
            let _ = self
                .owner
                .deallocate_raw(self.raw, self.size, self.alignment);
            self.released = true;
        }
    }
}

/// Live, host-owned handle to a dynamically loaded CUDA plugin factory created
/// via [`super::extensions::CAP_CREATE_CONFIGURED_FACTORY_V1`], pairing its
/// [`NxrtDeviceRuntimeApiV1`], optional [`NxrtDeviceGraphApiV1`], and optional
/// [`DeviceArgmaxV1`] callbacks with guaranteed factory teardown before library
/// unload.
#[derive(Clone)]
pub struct CudaPluginFactoryHandle {
    inner: Arc<CudaPluginFactoryInner>,
}

fn validate_runtime_api_table(path: &Path, api: &NxrtDeviceRuntimeApiV1) -> Result<()> {
    let expected_size = std::mem::size_of::<NxrtDeviceRuntimeApiV1>() as u32;
    if api.version != super::extensions::EP_EXTENSIONS_VERSION
        || api.struct_size < expected_size
        || api.allocate.is_none()
        || api.deallocate.is_none()
        || api.copy_from_host.is_none()
        || api.copy_from_host_at.is_none()
        || api.copy_to_host.is_none()
        || api.copy_device_to_device.is_none()
        || api.sync.is_none()
    {
        return Err(EpError::EpLoadFailed {
            path: path.to_path_buf(),
            reason: format!(
                "CUDA plugin returned an incompatible or incomplete NxrtDeviceRuntimeApiV1 \
                 (version={}, struct_size={}, expected_version={}, min_size={expected_size})",
                api.version,
                api.struct_size,
                super::extensions::EP_EXTENSIONS_VERSION,
            ),
        });
    }
    Ok(())
}

fn validate_graph_api_table(api: &NxrtDeviceGraphApiV1) -> bool {
    let expected_size = std::mem::size_of::<NxrtDeviceGraphApiV1>() as u32;
    api.version == super::extensions::EP_EXTENSIONS_VERSION
        && api.struct_size >= expected_size
        && api.begin_capture.is_some()
        && api.end_capture.is_some()
        && api.abort_capture.is_some()
        && api.replay.is_some()
        && api.reset.is_some()
        && api.retire_owner.is_some()
        && api.has_graph.is_some()
}

impl CudaPluginFactoryHandle {
    /// Open (or reuse) the discovered CUDA plugin library and construct an
    /// isolated, per-factory configured CUDA factory with device-runtime hooks.
    pub fn open(
        ordinal: u32,
        offload_policy: Option<DeviceOffloadPolicy>,
        governed: Option<GovernedDeviceMemory>,
    ) -> Result<Self> {
        let path = discover_cuda_plugin_library()?;
        let plugin = load_cuda_plugin_extensions().ok_or_else(|| EpError::EpLoadFailed {
            path: path.clone(),
            reason: format!(
                "failed to open CUDA plugin '{}' or negotiate nxrt_ep_query_extensions_v1",
                path.display()
            ),
        })?;
        let release_factory: ReleaseEpFactoryFn = unsafe {
            *plugin
                ._library
                .get::<ReleaseEpFactoryFn>(b"ReleaseEpFactory\0")
                .map_err(|error| EpError::EpLoadFailed {
                    path: path.clone(),
                    reason: format!(
                        "CUDA plugin is missing required ReleaseEpFactory symbol: {error}"
                    ),
                })?
        };
        let create =
            plugin
                .extensions
                .create_configured_factory
                .ok_or_else(|| EpError::EpLoadFailed {
                    path: path.clone(),
                    reason: "CUDA plugin does not advertise CAP_CREATE_CONFIGURED_FACTORY_V1; \
                         rebuild nxrt-ep-cuda-plugin against current nxrt-ep-api"
                        .into(),
                })?;
        let query_runtime =
            plugin
                .extensions
                .query_device_runtime_api
                .ok_or_else(|| EpError::EpLoadFailed {
                    path: path.clone(),
                    reason: "CUDA plugin does not advertise CAP_DEVICE_RUNTIME_V1; \
                             rebuild nxrt-ep-cuda-plugin with --features cuda"
                        .into(),
                })?;

        let mut runtime_api = NxrtDeviceRuntimeApiV1::default();
        if unsafe { query_runtime(&mut runtime_api) } != 0 {
            return Err(EpError::EpLoadFailed {
                path: path.clone(),
                reason: "CUDA plugin query_device_runtime_api failed".into(),
            });
        }
        validate_runtime_api_table(&path, &runtime_api)?;

        let graph_api = plugin.extensions.query_device_graph_api.and_then(|query| {
            let mut api = NxrtDeviceGraphApiV1::default();
            (unsafe { query(&mut api) } == 0 && validate_graph_api_table(&api)).then_some(api)
        });

        let pairs = cuda_plugin_pre_factory_pairs(ordinal, offload_policy)?;
        let mut kv_cstrings: Vec<(CString, CString)> = Vec::with_capacity(pairs.len());
        for (k, v) in pairs {
            kv_cstrings.push((
                CString::new(k).map_err(|_| EpError::KernelFailed("NUL in option key".into()))?,
                CString::new(v).map_err(|_| EpError::KernelFailed("NUL in option value".into()))?,
            ));
        }
        let keys: Vec<*const std::ffi::c_char> =
            kv_cstrings.iter().map(|(k, _)| k.as_ptr()).collect();
        let vals: Vec<*const std::ffi::c_char> =
            kv_cstrings.iter().map(|(_, v)| v.as_ptr()).collect();

        let governed_abi = governed.as_ref().map(GovernedDeviceMemory::abi);
        let governed_ptr = governed_abi
            .as_ref()
            .map_or(std::ptr::null(), std::ptr::from_ref);
        let mut factory = std::ptr::null_mut();
        let status = unsafe {
            create(
                governed_ptr,
                std::ptr::null(),
                ort_api_base(),
                keys.as_ptr(),
                vals.as_ptr(),
                keys.len(),
                &mut factory,
            )
        };
        if let Err(err) = check_status(&path, "nxrt_ep_create_configured_factory_v1", status) {
            if !factory.is_null() {
                release_status(unsafe { release_factory(factory) });
            }
            return Err(err);
        }
        if factory.is_null() {
            return Err(EpError::EpLoadFailed {
                path,
                reason: "nxrt_ep_create_configured_factory_v1 returned a null factory".into(),
            });
        }
        let reported_ordinal = runtime_api
            .device_ordinal
            .map_or(ordinal, |f| unsafe { f(factory) });

        Ok(Self {
            inner: Arc::new(CudaPluginFactoryInner {
                path,
                device_argmax: plugin.extensions.device_argmax,
                _library: plugin,
                factory,
                release_factory,
                device: DeviceId::cuda(reported_ordinal),
                runtime_api,
                graph_api,
                _governed: governed,
            }),
        })
    }

    fn verify_owned(&self, buf: &CudaPluginBuffer, op: &str, role: &str) -> Result<()> {
        if !Arc::ptr_eq(&self.inner, &buf.owner) {
            return Err(EpError::KernelFailed(format!(
                "{op}: {role} buffer belongs to a different CUDA plugin factory; \
                 allocate and transfer buffers on the same CudaPluginFactoryHandle"
            )));
        }
        if buf.released {
            return Err(EpError::KernelFailed(format!(
                "{op}: {role} buffer has already been deallocated"
            )));
        }
        Ok(())
    }

    #[must_use]
    pub fn device_id(&self) -> DeviceId {
        self.inner.device
    }

    #[must_use]
    pub fn plugin_path(&self) -> &Path {
        &self.inner.path
    }

    pub fn allocate(&self, size: usize, alignment: usize) -> Result<CudaPluginBuffer> {
        let alloc =
            self.inner.runtime_api.allocate.ok_or_else(|| {
                EpError::KernelFailed("CUDA plugin missing allocate callback".into())
            })?;
        let mut raw = std::ptr::null_mut();
        let status = unsafe { alloc(self.inner.factory, size, alignment, &mut raw) };
        check_status(&self.inner.path, "cuda_plugin.allocate", status)?;
        if raw.is_null() {
            return Err(EpError::KernelFailed(
                "CUDA plugin allocate returned null pointer".into(),
            ));
        }
        Ok(CudaPluginBuffer {
            owner: Arc::clone(&self.inner),
            raw,
            size,
            alignment,
            device: self.inner.device,
            released: false,
        })
    }

    pub fn deallocate(&self, buffer: CudaPluginBuffer) -> Result<()> {
        self.verify_owned(&buffer, "cuda_plugin.deallocate", "buffer")?;
        buffer.deallocate()
    }

    pub fn copy_from_host(&self, src: &[u8], dst: &mut CudaPluginBuffer) -> Result<()> {
        self.verify_owned(dst, "cuda_plugin.copy_from_host", "dst")?;
        if src.len() > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_plugin.copy_from_host: source length {} exceeds destination buffer length {}",
                src.len(),
                dst.len()
            )));
        }
        let copy = self.inner.runtime_api.copy_from_host.ok_or_else(|| {
            EpError::KernelFailed("CUDA plugin missing copy_from_host callback".into())
        })?;
        let status = unsafe {
            copy(
                self.inner.factory,
                src.as_ptr(),
                dst.as_mut_ptr(),
                src.len(),
            )
        };
        check_status(&self.inner.path, "cuda_plugin.copy_from_host", status)
    }

    pub fn copy_from_host_at(
        &self,
        src: &[u8],
        dst: &mut CudaPluginBuffer,
        dst_offset: usize,
    ) -> Result<()> {
        self.verify_owned(dst, "cuda_plugin.copy_from_host_at", "dst")?;
        let end = dst_offset.checked_add(src.len()).ok_or_else(|| {
            EpError::KernelFailed("cuda_plugin.copy_from_host_at: dst_offset + len overflow".into())
        })?;
        if end > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_plugin.copy_from_host_at: range [{dst_offset}..{end}) exceeds destination buffer length {}",
                dst.len()
            )));
        }
        let copy = self.inner.runtime_api.copy_from_host_at.ok_or_else(|| {
            EpError::KernelFailed("CUDA plugin missing copy_from_host_at callback".into())
        })?;
        let status = unsafe {
            copy(
                self.inner.factory,
                src.as_ptr(),
                dst.as_mut_ptr(),
                dst_offset,
                src.len(),
            )
        };
        check_status(&self.inner.path, "cuda_plugin.copy_from_host_at", status)
    }

    pub fn copy_to_host(&self, src: &CudaPluginBuffer, dst: &mut [u8]) -> Result<()> {
        self.verify_owned(src, "cuda_plugin.copy_to_host", "src")?;
        if dst.len() > src.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_plugin.copy_to_host: destination length {} exceeds source buffer length {}",
                dst.len(),
                src.len()
            )));
        }
        let copy = self.inner.runtime_api.copy_to_host.ok_or_else(|| {
            EpError::KernelFailed("CUDA plugin missing copy_to_host callback".into())
        })?;
        let status = unsafe {
            copy(
                self.inner.factory,
                src.as_ptr(),
                dst.as_mut_ptr(),
                dst.len(),
            )
        };
        check_status(&self.inner.path, "cuda_plugin.copy_to_host", status)
    }

    pub fn copy_device_to_device(
        &self,
        src: &CudaPluginBuffer,
        src_offset: usize,
        dst: &mut CudaPluginBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<()> {
        self.verify_owned(src, "cuda_plugin.copy_device_to_device", "src")?;
        self.verify_owned(dst, "cuda_plugin.copy_device_to_device", "dst")?;
        let src_end = src_offset.checked_add(len).ok_or_else(|| {
            EpError::KernelFailed(
                "cuda_plugin.copy_device_to_device: src_offset + len overflow".into(),
            )
        })?;
        let dst_end = dst_offset.checked_add(len).ok_or_else(|| {
            EpError::KernelFailed(
                "cuda_plugin.copy_device_to_device: dst_offset + len overflow".into(),
            )
        })?;
        if src_end > src.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_plugin.copy_device_to_device: src range [{src_offset}..{src_end}) exceeds src length {}",
                src.len()
            )));
        }
        if dst_end > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_plugin.copy_device_to_device: dst range [{dst_offset}..{dst_end}) exceeds dst length {}",
                dst.len()
            )));
        }
        let copy = self
            .inner
            .runtime_api
            .copy_device_to_device
            .ok_or_else(|| {
                EpError::KernelFailed("CUDA plugin missing copy_device_to_device callback".into())
            })?;
        let status = unsafe {
            copy(
                self.inner.factory,
                src.as_ptr(),
                src_offset,
                dst.as_mut_ptr(),
                dst_offset,
                len,
            )
        };
        check_status(
            &self.inner.path,
            "cuda_plugin.copy_device_to_device",
            status,
        )
    }

    pub fn sync(&self) -> Result<()> {
        let sync = self
            .inner
            .runtime_api
            .sync
            .ok_or_else(|| EpError::KernelFailed("CUDA plugin missing sync callback".into()))?;
        let status = unsafe { sync(self.inner.factory) };
        check_status(&self.inner.path, "cuda_plugin.sync", status)
    }

    #[must_use]
    pub fn commits_on_demand(&self) -> bool {
        self.inner
            .runtime_api
            .commits_on_demand
            .is_some_and(|f| unsafe { f(self.inner.factory) != 0 })
    }

    #[must_use]
    pub fn runtime_identity(&self) -> Option<usize> {
        let id = self
            .inner
            .runtime_api
            .runtime_identity
            .map(|f| unsafe { f(self.inner.factory) })
            .unwrap_or(0);
        (id != 0).then_some(id)
    }

    #[must_use]
    pub fn device_allocation_counts(&self) -> Option<(u64, u64)> {
        let f = self.inner.runtime_api.device_allocation_counts?;
        let (mut allocs, mut frees) = (0u64, 0u64);
        (unsafe { f(self.inner.factory, &mut allocs, &mut frees) } == 0).then_some((allocs, frees))
    }

    pub fn wait_for_deferred_releases(&self) -> Result<()> {
        let Some(f) = self.inner.runtime_api.wait_for_deferred_releases else {
            return Ok(());
        };
        let status = unsafe { f(self.inner.factory) };
        check_status(
            &self.inner.path,
            "cuda_plugin.wait_for_deferred_releases",
            status,
        )
    }

    pub fn set_weight_residency_budget(&self, budget_bytes: u64) -> Result<Option<u64>> {
        let Some(f) = self.inner.runtime_api.set_weight_residency_budget else {
            return Ok(None);
        };
        let (mut prev, mut has_prev) = (0u64, 0u8);
        let status = unsafe { f(self.inner.factory, budget_bytes, &mut prev, &mut has_prev) };
        check_status(
            &self.inner.path,
            "cuda_plugin.set_weight_residency_budget",
            status,
        )?;
        Ok((has_prev != 0).then_some(prev))
    }

    #[must_use]
    pub fn device_argmax_supported(&self) -> bool {
        self.inner.device_argmax.is_some()
    }

    pub fn device_argmax(
        &self,
        logits: &CudaPluginBuffer,
        elements: usize,
        batch: usize,
        dtype: DataType,
        result: &mut CudaPluginBuffer,
        tie_break: ArgmaxTieBreak,
    ) -> Result<()> {
        self.verify_owned(logits, "cuda_plugin.device_argmax", "logits")?;
        self.verify_owned(result, "cuda_plugin.device_argmax", "result")?;
        let f = self.inner.device_argmax.ok_or_else(|| {
            EpError::KernelFailed("CUDA plugin does not advertise CAP_DEVICE_ARGMAX_V1".into())
        })?;
        let tb = match tie_break {
            ArgmaxTieBreak::LowestIndex => 0u32,
            ArgmaxTieBreak::HighestIndex => 1u32,
        };
        let status = unsafe {
            f(
                self.inner.factory,
                logits.as_ptr(),
                logits.len(),
                elements,
                batch,
                dtype.to_onnx(),
                result.as_mut_ptr(),
                result.len(),
                tb,
            )
        };
        check_status(&self.inner.path, "cuda_plugin.device_argmax", status)
    }

    pub fn begin_owned_device_graph_capture(
        &self,
        owner: DeviceGraphOwner,
        slot: DeviceGraphSlot,
        previous: Option<DeviceGraphToken>,
    ) -> Result<DeviceGraphToken> {
        let f = self
            .inner
            .graph_api
            .and_then(|api| api.begin_capture)
            .ok_or_else(|| {
                EpError::KernelFailed("CUDA plugin does not advertise CAP_DEVICE_GRAPH_V1".into())
            })?;
        let mut generation = 0u64;
        let status = unsafe {
            f(
                self.inner.factory,
                owner.get(),
                slot.index() as u32,
                u8::from(previous.is_some()),
                previous.map_or(0, DeviceGraphToken::generation),
                &mut generation,
            )
        };
        check_status(&self.inner.path, "cuda_plugin.graph_begin_capture", status)?;
        Ok(DeviceGraphToken::new(owner, slot, generation))
    }

    pub fn end_owned_device_graph_capture(&self, token: DeviceGraphToken) -> Result<()> {
        let f = self
            .inner
            .graph_api
            .and_then(|api| api.end_capture)
            .ok_or_else(|| {
                EpError::KernelFailed("CUDA plugin does not advertise CAP_DEVICE_GRAPH_V1".into())
            })?;
        let status = unsafe {
            f(
                self.inner.factory,
                token.owner().get(),
                token.slot().index() as u32,
                token.generation(),
            )
        };
        check_status(&self.inner.path, "cuda_plugin.graph_end_capture", status)
    }

    pub fn abort_owned_device_graph_capture(&self, token: DeviceGraphToken) -> Result<()> {
        let f = self
            .inner
            .graph_api
            .and_then(|api| api.abort_capture)
            .ok_or_else(|| {
                EpError::KernelFailed("CUDA plugin does not advertise CAP_DEVICE_GRAPH_V1".into())
            })?;
        let status = unsafe {
            f(
                self.inner.factory,
                token.owner().get(),
                token.slot().index() as u32,
                token.generation(),
            )
        };
        check_status(&self.inner.path, "cuda_plugin.graph_abort_capture", status)
    }

    pub fn replay_owned_device_graph(&self, token: DeviceGraphToken) -> Result<()> {
        let f = self
            .inner
            .graph_api
            .and_then(|api| api.replay)
            .ok_or_else(|| {
                EpError::KernelFailed("CUDA plugin does not advertise CAP_DEVICE_GRAPH_V1".into())
            })?;
        let status = unsafe {
            f(
                self.inner.factory,
                token.owner().get(),
                token.slot().index() as u32,
                token.generation(),
            )
        };
        check_status(&self.inner.path, "cuda_plugin.graph_replay", status)
    }

    pub fn replay_owned_device_graph_segment(
        &self,
        token: DeviceGraphToken,
        segment_index: usize,
    ) -> Result<()> {
        let f = self
            .inner
            .graph_api
            .and_then(|api| api.replay_segment)
            .ok_or_else(|| {
                EpError::KernelFailed("CUDA plugin does not advertise CAP_DEVICE_GRAPH_V1".into())
            })?;
        let status = unsafe {
            f(
                self.inner.factory,
                token.owner().get(),
                token.slot().index() as u32,
                token.generation(),
                segment_index,
            )
        };
        check_status(&self.inner.path, "cuda_plugin.graph_replay_segment", status)
    }

    pub fn reset_owned_device_graph(&self, token: DeviceGraphToken) -> Result<bool> {
        let f = self
            .inner
            .graph_api
            .and_then(|api| api.reset)
            .ok_or_else(|| {
                EpError::KernelFailed("CUDA plugin does not advertise CAP_DEVICE_GRAPH_V1".into())
            })?;
        let mut had = 0u8;
        let status = unsafe {
            f(
                self.inner.factory,
                token.owner().get(),
                token.slot().index() as u32,
                token.generation(),
                &mut had,
            )
        };
        check_status(&self.inner.path, "cuda_plugin.graph_reset", status)?;
        Ok(had != 0)
    }

    pub fn retire_owned_device_graphs(&self, owner: DeviceGraphOwner) -> Result<()> {
        let f = self
            .inner
            .graph_api
            .and_then(|api| api.retire_owner)
            .ok_or_else(|| {
                EpError::KernelFailed("CUDA plugin does not advertise CAP_DEVICE_GRAPH_V1".into())
            })?;
        let status = unsafe { f(self.inner.factory, owner.get()) };
        check_status(&self.inner.path, "cuda_plugin.graph_retire_owner", status)
    }

    pub fn has_owned_device_graph(&self, token: DeviceGraphToken) -> Result<bool> {
        let f = self
            .inner
            .graph_api
            .and_then(|api| api.has_graph)
            .ok_or_else(|| {
                EpError::KernelFailed("CUDA plugin does not advertise CAP_DEVICE_GRAPH_V1".into())
            })?;
        let mut has = 0u8;
        let status = unsafe {
            f(
                self.inner.factory,
                token.owner().get(),
                token.slot().index() as u32,
                token.generation(),
                &mut has,
            )
        };
        check_status(&self.inner.path, "cuda_plugin.graph_has_graph", status)?;
        Ok(has != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_env_override_wins_and_fails_closed_when_missing() {
        let dir = std::env::temp_dir().join(format!(
            "nxrt-cuda-plugin-discover-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(cuda_plugin_filename());
        std::fs::write(&file, b"stub").unwrap();

        let found = discover_cuda_plugin_library_with(Some(file.clone()), &[], None).unwrap();
        assert_eq!(found, file);

        let missing = dir.join("missing.so");
        let err =
            discover_cuda_plugin_library_with(Some(missing), std::slice::from_ref(&dir), None)
                .unwrap_err()
                .to_string();
        assert!(err.contains(CUDA_EP_LIB_ENV), "unexpected error: {err}");

        let from_root =
            discover_cuda_plugin_library_with(None, std::slice::from_ref(&dir), None).unwrap();
        assert_eq!(from_root, file);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn runtime_api_table_validation_rejects_incomplete_or_mismatched_tables() {
        let p = Path::new("stub.so");
        let empty = NxrtDeviceRuntimeApiV1::default();
        assert!(validate_runtime_api_table(p, &empty).is_err());

        let mut bad_ver = NxrtDeviceRuntimeApiV1 {
            version: super::super::extensions::EP_EXTENSIONS_VERSION + 1,
            ..Default::default()
        };
        assert!(validate_runtime_api_table(p, &bad_ver).is_err());

        bad_ver.version = super::super::extensions::EP_EXTENSIONS_VERSION;
        bad_ver.struct_size = 8;
        assert!(validate_runtime_api_table(p, &bad_ver).is_err());

        assert!(!validate_graph_api_table(&NxrtDeviceGraphApiV1::default()));
    }

    #[test]
    fn pre_factory_pairs_include_roots_ordinal_and_fail_closed_on_invalid_root() {
        let base = std::env::temp_dir();
        let roots = [base.join("wheel-a"), base.join("wheel-b")];
        let pairs = cuda_plugin_pre_factory_pairs_with(&roots, 2, None).unwrap();
        assert_eq!(pairs[0].0, "cuda.wheel_search_paths");
        assert_eq!(pairs[1], ("cuda.device_ordinal".to_owned(), "2".to_owned()));
        assert!(pairs.iter().any(|(k, _)| k.starts_with("cuda.offload.")));

        // A path rejected by `std::env::join_paths` (colon on Unix, double-quote
        // on Windows) must fail closed instead of being silently dropped.
        #[cfg(unix)]
        let bad = [PathBuf::from("/tmp/bad:root")];
        #[cfg(windows)]
        let bad = [PathBuf::from(r#"C:\bad"root"#)];
        let err = cuda_plugin_pre_factory_pairs_with(&bad, 0, None)
            .expect_err("invalid wheel search root must fail closed")
            .to_string();
        assert!(
            err.contains("wheel search roots"),
            "unexpected error: {err}"
        );

        // Embedded NUL bytes cannot cross the C ABI and must fail closed with
        // the offending root identified.
        let nul_root = [PathBuf::from("/tmp/bad\0root")];
        let err = cuda_plugin_pre_factory_pairs_with(&nul_root, 0, None)
            .expect_err("embedded NUL wheel root must fail closed")
            .to_string();
        assert!(err.contains("NUL"), "unexpected error: {err}");
    }
}
