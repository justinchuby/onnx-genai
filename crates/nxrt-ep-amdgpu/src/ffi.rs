use std::ffi::CStr;
use std::path::Path;

use libloading::Library;
use nxrt_ep_api::{EpError, Result};

pub(crate) fn load_library(path: &Path) -> Result<Library> {
    // HIP and MIGraphX install process-lifetime callbacks. Keep their code
    // mapped through exit, as upstream does with Linux's -z nodelete.
    // SAFETY: The path belongs to the user-selected trusted ROCm installation.
    unsafe {
        libloading::os::unix::Library::open(
            Some(path),
            libloading::os::unix::RTLD_NOW | libloading::os::unix::RTLD_LOCAL | libc::RTLD_NODELETE,
        )
    }
    .map(Into::into)
    .map_err(|error| {
        EpError::KernelFailed(format!(
            "cannot load AMD GPU library '{}': {error}; select a compatible ROCm installation with HIP and MIGraphX",
            path.display()
        ))
    })
}

/// `T` must match the named function's C ABI. The caller must retain `lib`.
pub(crate) unsafe fn symbol<T: Copy>(lib: &Library, name: &CStr) -> Result<T> {
    unsafe { lib.get(name.to_bytes_with_nul()) }
        .map(|symbol| *symbol)
        .map_err(|error| {
            EpError::KernelFailed(format!(
                "ROCm entry point '{}' is unavailable: {error}; select a compatible HIP/MIGraphX library",
                name.to_string_lossy()
            ))
        })
}
