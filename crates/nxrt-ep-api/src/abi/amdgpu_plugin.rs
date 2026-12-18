//! Host-side discovery of the first-party Linux AMD GPU plugin.

use std::path::{Path, PathBuf};

use crate::{EpError, Result};

pub const AMDGPU_PROVIDER_NAME: &str = "amdgpu_ep";
pub const AMDGPU_ORDINAL_OPTION: &str = "amdgpu.device_ordinal";
const LIBRARY_NAME: &str = "libnxrt_ep_amdgpu_plugin.so";

/// Locate the AMD GPU plugin beside the executable (or in the Cargo profile
/// directory for a test executable under `deps`).
pub fn discover_amdgpu_plugin_library() -> Result<PathBuf> {
    let exe = std::env::current_exe().map_err(|error| EpError::EpLoadFailed {
        path: PathBuf::from(LIBRARY_NAME),
        reason: format!(
            "cannot locate the current executable to find the AMD GPU plugin: {error}; provide a trusted plugin path explicitly"
        ),
    })?;
    discover_next_to(&exe)
}

fn discover_next_to(exe: &Path) -> Result<PathBuf> {
    let candidates = exe
        .parent()
        .into_iter()
        .flat_map(|parent| {
            std::iter::once(parent).chain(
                parent
                    .file_name()
                    .filter(|name| *name == "deps")
                    .and_then(|_| parent.parent()),
            )
        })
        .map(|dir| dir.join(LIBRARY_NAME));
    for candidate in candidates {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(EpError::EpLoadFailed {
        path: exe.with_file_name(LIBRARY_NAME),
        reason: format!(
            "AMD GPU plugin {LIBRARY_NAME} was not found; build `cargo build -p nxrt-ep-amdgpu-plugin` on Linux and install the library beside the executable"
        ),
    })
}
