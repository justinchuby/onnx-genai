//! Dynamic discovery and process-level search-root registry for the first-party
//! CUDA plugin execution provider (`libonnx_runtime_ep_cuda_plugin.so` /
//! `onnx_runtime_ep_cuda_plugin.dll`).
//!
//! Host crates (`onnx-runtime-session`, `onnx-genai-engine`, `onnx-runtime-python`)
//! use this module to locate and load `onnx-runtime-ep-cuda-plugin` at runtime
//! instead of statically linking `onnx-runtime-ep-cuda`.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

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
