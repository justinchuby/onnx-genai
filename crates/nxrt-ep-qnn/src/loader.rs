//! Dynamic runtime loading of Qualcomm QAIRT libraries (`QnnHtp`, `QnnGpu`, `QnnSystem`)
//! via `libloading`, with graceful degradation when libraries are absent (`RULES.md` Rule 9)
//! and a Miri-safe raw-vtable seam for host-side mock testing.

use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::config::{QnnBackendKind, QnnConfig, default_system_library_name};
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_SUCCESS, Qnn_ApiVersion_t, Qnn_Version_t, QnnInterface_getProvidersFn_t, QnnInterface_t,
    QnnInterfaceV2_t, QnnSystemInterface_getProvidersFn_t, QnnSystemInterface_t,
    QnnSystemInterfaceV1_t,
};

/// Owns either a dynamically loaded QNN backend library (`QnnHtp` / `QnnGpu`) or a
/// statically backed test interface, plus the resolved QNN v2.x vtable.
pub struct QnnLibrary {
    backend: QnnBackendKind,
    provider_name: String,
    backend_id: u32,
    api_version: Qnn_ApiVersion_t,
    vtable: QnnInterfaceV2_t,
    /// Keeps the loaded shared library mapped until every QNN handle is freed.
    _lib: Option<libloading::Library>,
}

// SAFETY: `QnnInterfaceV2_t` contains immutable C function pointers from a loaded shared
// library (or static mock vtable) that stays mapped for the lifetime of `QnnLibrary`.
unsafe impl Send for QnnLibrary {}
unsafe impl Sync for QnnLibrary {}

impl std::fmt::Debug for QnnLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QnnLibrary")
            .field("backend", &self.backend)
            .field("provider_name", &self.provider_name)
            .field("backend_id", &self.backend_id)
            .field("api_version", &self.api_version)
            .finish_non_exhaustive()
    }
}

impl QnnLibrary {
    /// Dynamically load the configured QNN backend (`QnnHtp` or `QnnGpu`) and resolve
    /// its `QnnInterface_getProviders` vtable.
    pub fn load(config: &QnnConfig) -> Result<Arc<Self>> {
        let candidates = candidate_paths(
            config.backend_library_path.as_deref(),
            config.library_dir.as_deref(),
            config.backend.default_library_name(),
        );
        let (lib, loaded_path) = load_first_library(
            config.backend,
            config.backend.default_library_name(),
            &candidates,
        )?;

        // SAFETY: `QnnInterface_getProviders` is the documented C entrypoint of every QNN
        // backend library (`QnnInterface.h`).
        let get_providers: QnnInterface_getProvidersFn_t = unsafe {
            *lib.get::<QnnInterface_getProvidersFn_t>(b"QnnInterface_getProviders\0")
                .map_err(|err| QnnError::MissingSymbol {
                    backend: config.backend,
                    path: loaded_path.clone(),
                    symbol: "QnnInterface_getProviders",
                    reason: err.to_string(),
                })?
        };

        let mut provider_list: *mut *const QnnInterface_t = std::ptr::null_mut();
        let mut num_providers: u32 = 0;
        // SAFETY: both out-pointers are valid stack addresses; returned table lives in `lib`.
        let status = unsafe { get_providers(&mut provider_list, &mut num_providers) };
        if status != QNN_SUCCESS {
            return Err(QnnError::from_status(
                config.backend,
                "QnnInterface_getProviders",
                status,
                format!("library {}", loaded_path.display()),
            ));
        }
        if provider_list.is_null() || num_providers == 0 {
            return Err(QnnError::ApiFailed {
                backend: config.backend,
                operation: "QnnInterface_getProviders",
                raw_handle: status,
                code: (status & 0xFFFF) as u16,
                category: "QNN_INTERFACE_ERROR",
                detail: format!(
                    "library {} returned zero QNN interface providers",
                    loaded_path.display()
                ),
            });
        }

        // SAFETY: `provider_list` has `num_providers` entries owned by `lib`.
        let selected =
            unsafe { select_v2_interface(config.backend, provider_list, num_providers)? };
        Ok(Arc::new(Self {
            backend: config.backend,
            provider_name: selected.provider_name,
            backend_id: selected.backend_id,
            api_version: selected.api_version,
            vtable: selected.vtable,
            _lib: Some(lib),
        }))
    }

    /// Construct a `QnnLibrary` from an in-process `QnnInterface_t` (for unit/Miri tests
    /// or caller-managed library loading).
    ///
    /// # Safety
    /// Every non-null function pointer inside `iface.v2` must remain valid for the lifetime
    /// of the returned `Arc<QnnLibrary>` and obey the QNN API v2.x C ABI contract.
    pub unsafe fn from_raw_interface(
        backend: QnnBackendKind,
        iface: QnnInterface_t,
    ) -> Result<Arc<Self>> {
        let core = iface.apiVersion.coreApiVersion;
        if core.major != 2 {
            return Err(QnnError::IncompatibleApiVersion {
                backend,
                major: core.major,
                minor: core.minor,
                patch: core.patch,
            });
        }
        let provider_name = if iface.providerName.is_null() {
            backend.to_string()
        } else {
            // SAFETY: caller guarantees `providerName` is a valid NUL-terminated C string.
            unsafe { CStr::from_ptr(iface.providerName) }
                .to_string_lossy()
                .into_owned()
        };
        Ok(Arc::new(Self {
            backend,
            provider_name,
            backend_id: iface.backendId,
            api_version: iface.apiVersion,
            // SAFETY: QAIRT core API v2.x uses the `v2_40` vtable layout.
            vtable: unsafe { iface.__bindgen_anon_1.v2_40 },
            _lib: None,
        }))
    }

    pub fn backend(&self) -> QnnBackendKind {
        self.backend
    }

    pub fn provider_name(&self) -> &str {
        &self.provider_name
    }

    pub fn backend_id(&self) -> u32 {
        self.backend_id
    }

    pub fn api_version(&self) -> Qnn_ApiVersion_t {
        self.api_version
    }

    pub fn vtable(&self) -> &QnnInterfaceV2_t {
        &self.vtable
    }
}

/// Owns a dynamically loaded `QnnSystem` library (or mock vtable) for inspecting
/// serialized context binary metadata (`QnnSystemContext_*`).
pub struct QnnSystemLibrary {
    provider_name: String,
    api_version: Qnn_Version_t,
    vtable: QnnSystemInterfaceV1_t,
    _lib: Option<libloading::Library>,
}

// SAFETY: `QnnSystemInterfaceV1_t` holds immutable C function pointers backed by `_lib`.
unsafe impl Send for QnnSystemLibrary {}
unsafe impl Sync for QnnSystemLibrary {}

impl std::fmt::Debug for QnnSystemLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QnnSystemLibrary")
            .field("provider_name", &self.provider_name)
            .field("api_version", &self.api_version)
            .finish_non_exhaustive()
    }
}

impl QnnSystemLibrary {
    /// Attempt to load `QnnSystem.dll` / `libQnnSystem.so`.
    pub fn load(config: &QnnConfig) -> Result<Arc<Self>> {
        let inferred_dir = config.library_dir.as_deref().or_else(|| {
            config
                .backend_library_path
                .as_deref()
                .and_then(Path::parent)
        });
        let candidates = candidate_paths(
            config.system_library_path.as_deref(),
            inferred_dir,
            default_system_library_name(),
        );
        let (lib, loaded_path) =
            load_first_library(config.backend, default_system_library_name(), &candidates)?;

        // SAFETY: `QnnSystemInterface_getProviders` is exported by `QnnSystem`.
        let get_providers: QnnSystemInterface_getProvidersFn_t = unsafe {
            *lib.get::<QnnSystemInterface_getProvidersFn_t>(b"QnnSystemInterface_getProviders\0")
                .map_err(|err| QnnError::MissingSymbol {
                    backend: config.backend,
                    path: loaded_path.clone(),
                    symbol: "QnnSystemInterface_getProviders",
                    reason: err.to_string(),
                })?
        };

        let mut provider_list: *mut *const QnnSystemInterface_t = std::ptr::null_mut();
        let mut num_providers: u32 = 0;
        // SAFETY: valid stack out-pointers.
        let status = unsafe { get_providers(&mut provider_list, &mut num_providers) };
        if status != QNN_SUCCESS || provider_list.is_null() || num_providers == 0 {
            return Err(QnnError::from_status(
                config.backend,
                "QnnSystemInterface_getProviders",
                status,
                format!("library {}", loaded_path.display()),
            ));
        }

        // SAFETY: `provider_list[0]` points to a live `QnnSystemInterface_t` owned by `lib`.
        // Read only the stable header fields first before dereferencing the `v1_15` vtable
        // so an older QAIRT library with a shorter vtable is never read out of bounds.
        let mut selected: Option<(String, Qnn_Version_t, QnnSystemInterfaceV1_t)> = None;
        let mut last_seen: Option<Qnn_Version_t> = None;
        for idx in 0..num_providers as usize {
            // SAFETY: `provider_list` contains `num_providers` pointers.
            let entry_ptr = unsafe { *provider_list.add(idx) };
            if entry_ptr.is_null() {
                continue;
            }
            // SAFETY: header fields (`providerName`, `systemApiVersion`) precede the union in all v1.x ABIs.
            let sys_ver = unsafe { std::ptr::addr_of!((*entry_ptr).systemApiVersion).read() };
            last_seen = Some(sys_ver);
            if sys_ver.major != 1 || sys_ver.minor < 2 {
                continue;
            }
            let name_ptr = unsafe { std::ptr::addr_of!((*entry_ptr).providerName).read() };
            let provider_name = if name_ptr.is_null() {
                "QnnSystem".to_string()
            } else {
                // SAFETY: valid C string owned by `lib`.
                unsafe { CStr::from_ptr(name_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            // Copy only the prefix guaranteed to exist for `sys_ver.minor`:
            // `v1_2`..`v1_14` guarantee the first 4 `systemContext*` slots; `v1_15+` guarantees the full struct.
            let vtable = if sys_ver.minor >= 15 {
                // SAFETY: verified `systemApiVersion >= 1.15`, so `v1_15` is fully in-bounds.
                unsafe { std::ptr::addr_of!((*entry_ptr).__bindgen_anon_1.v1_15).read() }
            } else {
                let prefix_bytes = std::mem::offset_of!(QnnSystemInterfaceV1_t, systemContextFree)
                    + std::mem::size_of::<crate::ffi::QnnSystemContext_FreeFn_t>();
                let mut vt: QnnSystemInterfaceV1_t = unsafe { std::mem::zeroed() };
                // SAFETY: `systemApiVersion >= 1.2` guarantees the first 4 `systemContext*` function pointers.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        std::ptr::addr_of!((*entry_ptr).__bindgen_anon_1.v1_15).cast::<u8>(),
                        (&mut vt as *mut QnnSystemInterfaceV1_t).cast::<u8>(),
                        prefix_bytes,
                    );
                }
                vt
            };
            let replace = match &selected {
                None => true,
                Some((_, prev, _)) => (sys_ver.minor, sys_ver.patch) > (prev.minor, prev.patch),
            };
            if replace {
                selected = Some((provider_name, sys_ver, vtable));
            }
        }

        let (provider_name, api_version, vtable) = selected.ok_or_else(|| {
            let observed = last_seen.unwrap_or(Qnn_Version_t {
                major: 0,
                minor: 0,
                patch: 0,
            });
            QnnError::IncompatibleApiVersion {
                backend: config.backend,
                major: observed.major,
                minor: observed.minor,
                patch: observed.patch,
            }
        })?;

        Ok(Arc::new(Self {
            provider_name,
            api_version,
            vtable,
            _lib: Some(lib),
        }))
    }

    /// Construct from an in-process `QnnSystemInterface_t` (for unit/Miri tests).
    ///
    /// # Safety
    /// Function pointers inside `iface` must remain valid for the lifetime of the `Arc`.
    pub unsafe fn from_raw_interface(iface: QnnSystemInterface_t) -> Arc<Self> {
        let provider_name = if iface.providerName.is_null() {
            "QnnSystemMock".to_string()
        } else {
            // SAFETY: caller guarantees valid C string.
            unsafe { CStr::from_ptr(iface.providerName) }
                .to_string_lossy()
                .into_owned()
        };
        Arc::new(Self {
            provider_name,
            api_version: iface.systemApiVersion,
            // SAFETY: QnnSystem API v1.x uses the `v1_15` vtable layout.
            vtable: unsafe { iface.__bindgen_anon_1.v1_15 },
            _lib: None,
        })
    }

    pub fn provider_name(&self) -> &str {
        &self.provider_name
    }

    pub fn api_version(&self) -> Qnn_Version_t {
        self.api_version
    }

    pub fn vtable(&self) -> &QnnSystemInterfaceV1_t {
        &self.vtable
    }
}

struct SelectedInterface {
    provider_name: String,
    backend_id: u32,
    api_version: Qnn_ApiVersion_t,
    vtable: QnnInterfaceV2_t,
}

unsafe fn select_v2_interface(
    backend: QnnBackendKind,
    provider_list: *const *const QnnInterface_t,
    num_providers: u32,
) -> Result<SelectedInterface> {
    let mut best: Option<SelectedInterface> = None;
    let mut last_seen: Option<Qnn_Version_t> = None;

    let expected_backend_id = match backend {
        QnnBackendKind::Htp => crate::ffi::QNN_BACKEND_ID_HTP,
        QnnBackendKind::Gpu => crate::ffi::QNN_BACKEND_ID_GPU,
    };

    for idx in 0..num_providers as usize {
        // SAFETY: caller verified `provider_list` contains `num_providers` pointers.
        let entry_ptr = unsafe { *provider_list.add(idx) };
        if entry_ptr.is_null() {
            continue;
        }
        // SAFETY: read ONLY the fixed header fields (`backendId`, `providerName`, `apiVersion`)
        // before inspecting or copying `__bindgen_anon_1.v2_40`, so an older QAIRT library
        // exporting a shorter vtable is never read out of bounds.
        let backend_id = unsafe { std::ptr::addr_of!((*entry_ptr).backendId).read() };
        let api_version = unsafe { std::ptr::addr_of!((*entry_ptr).apiVersion).read() };
        let core = api_version.coreApiVersion;
        last_seen = Some(core);
        if core.major != 2 || core.minor < 15 {
            continue;
        }
        if backend_id != expected_backend_id {
            continue;
        }
        let name_ptr = unsafe { std::ptr::addr_of!((*entry_ptr).providerName).read() };
        let provider_name = if name_ptr.is_null() {
            backend.to_string()
        } else {
            // SAFETY: valid C string owned by provider library.
            unsafe { CStr::from_ptr(name_ptr) }
                .to_string_lossy()
                .into_owned()
        };
        // Copy only the prefix guaranteed to be present for `core.minor`:
        // QNN Core API `2.15..2.39` guarantee every field through `errorFreeVerboseMessage`
        // (all entries used by this crate); `2.40+` guarantees the entire `v2_40` table.
        let vtable = if core.minor >= 40 {
            // SAFETY: verified `coreApiVersion >= 2.40` and matching `backendId`.
            unsafe { std::ptr::addr_of!((*entry_ptr).__bindgen_anon_1.v2_40).read() }
        } else {
            let prefix_bytes = std::mem::offset_of!(QnnInterfaceV2_t, errorFreeVerboseMessage)
                + std::mem::size_of::<crate::ffi::QnnError_FreeVerboseMessageFn_t>();
            let mut vt: QnnInterfaceV2_t = unsafe { std::mem::zeroed() };
            // SAFETY: `coreApiVersion >= 2.15` guarantees all slots through `errorFreeVerboseMessage`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::addr_of!((*entry_ptr).__bindgen_anon_1.v2_40).cast::<u8>(),
                    (&mut vt as *mut QnnInterfaceV2_t).cast::<u8>(),
                    prefix_bytes,
                );
            }
            vt
        };
        let candidate = SelectedInterface {
            provider_name,
            backend_id,
            api_version,
            vtable,
        };
        let replace = match &best {
            None => true,
            Some(prev) => {
                (core.minor, core.patch)
                    > (
                        prev.api_version.coreApiVersion.minor,
                        prev.api_version.coreApiVersion.patch,
                    )
            }
        };
        if replace {
            best = Some(candidate);
        }
    }

    if let Some(selected) = best {
        Ok(selected)
    } else if let Some(v) = last_seen {
        Err(QnnError::IncompatibleApiVersion {
            backend,
            major: v.major,
            minor: v.minor,
            patch: v.patch,
        })
    } else {
        Err(QnnError::IncompatibleApiVersion {
            backend,
            major: 0,
            minor: 0,
            patch: 0,
        })
    }
}

fn candidate_paths(
    explicit_path: Option<&Path>,
    library_dir: Option<&Path>,
    default_name: &str,
) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(path) = explicit_path {
        paths.push(path.to_path_buf());
        return paths;
    }
    if let Some(dir) = library_dir {
        paths.push(dir.join(default_name));
    }
    if let Ok(sdk_root) = std::env::var("QNN_SDK_ROOT") {
        let _root = PathBuf::from(sdk_root).join("lib");
        #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
        paths.push(_root.join("aarch64-windows-msvc").join(default_name));
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        paths.push(_root.join("x86_64-windows-msvc").join(default_name));
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        paths.push(_root.join("aarch64-ubuntu-gcc9.4").join(default_name));
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        paths.push(_root.join("x86_64-linux-clang").join(default_name));
        #[cfg(target_os = "android")]
        paths.push(_root.join("aarch64-android").join(default_name));
    }
    // Finally fall back to the OS dynamic linker search path.
    paths.push(PathBuf::from(default_name));
    paths
}

fn load_first_library(
    backend: QnnBackendKind,
    library_name: &str,
    candidates: &[PathBuf],
) -> Result<(libloading::Library, PathBuf)> {
    let mut last_err = String::from("no candidate paths found");
    for path in candidates {
        match open_library_path(path) {
            Ok(lib) => return Ok((lib, path.clone())),
            Err(err) => {
                last_err = format!("{}: {err}", path.display());
            }
        }
    }
    Err(QnnError::LibraryNotFound {
        backend,
        library: library_name.to_string(),
        searched: candidates.to_vec(),
        reason: last_err,
    })
}

fn open_library_path(path: &Path) -> std::result::Result<libloading::Library, libloading::Error> {
    #[cfg(target_os = "windows")]
    {
        // `LOAD_WITH_ALTERED_SEARCH_PATH` (0x0000_0008) resolves sibling QAIRT DLLs
        // (e.g. `QnnHtpPrepare.dll`, `QnnHtpV73Stub.dll`) from `path`'s directory without
        // mutating process-global DLL search state.
        if path.is_absolute() {
            const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
            // SAFETY: caller loads a user/SDK-configured QAIRT backend library.
            let win_lib = unsafe {
                libloading::os::windows::Library::load_with_flags(
                    path,
                    LOAD_WITH_ALTERED_SEARCH_PATH,
                )
            };
            if let Ok(lib) = win_lib {
                return Ok(lib.into());
            }
        }
    }
    // SAFETY: dynamic loading of a configured QAIRT shared library.
    unsafe { libloading::Library::new(path) }
}
