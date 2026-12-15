//! Dynamic discovery and process-level search-root registry for the first-party
//! CUDA plugin execution provider (`libonnx_runtime_ep_cuda_plugin.so` /
//! `onnx_runtime_ep_cuda_plugin.dll`).
//!
//! Host crates (`onnx-runtime-session`, `onnx-genai-engine`, `onnx-runtime-python`)
//! use this module to locate and load `onnx-runtime-ep-cuda-plugin` at runtime
//! instead of statically linking `onnx-runtime-ep-cuda`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use super::extensions::{NxrtOffloadTelemetryV1, ResolvedPluginExtensions};
use crate::offload::{GlobalOffloadStats, WeightKeyTrace, WeightPagingTraceEntry};
use crate::{EpError, Result};

/// Explicit path override pointing directly to the CUDA plugin `cdylib`.
pub const CUDA_EP_LIB_ENV: &str = "ONNX_GENAI_CUDA_EP_LIB";

/// Platform shared-library filename for `onnx-runtime-ep-cuda-plugin`.
#[must_use]
pub const fn cuda_plugin_filename() -> &'static str {
    if cfg!(windows) {
        "onnx_runtime_ep_cuda_plugin.dll"
    } else if cfg!(target_os = "macos") {
        "libonnx_runtime_ep_cuda_plugin.dylib"
    } else {
        "libonnx_runtime_ep_cuda_plugin.so"
    }
}

fn search_roots_store() -> &'static Mutex<Vec<PathBuf>> {
    static ROOTS: OnceLock<Mutex<Vec<PathBuf>>> = OnceLock::new();
    ROOTS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Register ordered root directories (for example Python wheel `site-packages`
/// roots) to search when discovering `onnx-runtime-ep-cuda-plugin` and forwarding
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
                 build `onnx-runtime-ep-cuda-plugin --features cuda` or point {CUDA_EP_LIB_ENV} to a valid {filename}",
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
             build `cargo build --release -p onnx-runtime-ep-cuda-plugin --features cuda`, \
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
    let plugin = load_cuda_plugin_extensions()?;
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
    let Some((_plugin, table)) = resolve_offload_telemetry() else {
        return GlobalOffloadStats::default();
    };
    let Some(query_stats) = table.query_stats else {
        return GlobalOffloadStats::default();
    };
    let mut stats = GlobalOffloadStats::default();
    // SAFETY: `stats` is valid writable stack storage; `_plugin` stays alive.
    if unsafe { query_stats(&mut stats) } == 0 {
        stats
    } else {
        GlobalOffloadStats::default()
    }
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
}
