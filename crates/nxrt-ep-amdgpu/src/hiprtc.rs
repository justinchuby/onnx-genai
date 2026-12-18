use std::ffi::{CStr, c_char, c_int};
use std::path::Path;
use std::ptr::{self, NonNull};

use libloading::Library;
use nxrt_ep_api::{EpError, Result};

use crate::ffi::{load_library, symbol};
use crate::hip::Handle;

pub(crate) struct HipRtc {
    _library: Library,
    create: unsafe extern "C" fn(
        *mut Handle,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    destroy: unsafe extern "C" fn(*mut Handle) -> c_int,
    compile: unsafe extern "C" fn(Handle, c_int, *const *const c_char) -> c_int,
    log_size: unsafe extern "C" fn(Handle, *mut usize) -> c_int,
    log: unsafe extern "C" fn(Handle, *mut c_char) -> c_int,
    code_size: unsafe extern "C" fn(Handle, *mut usize) -> c_int,
    code: unsafe extern "C" fn(Handle, *mut c_char) -> c_int,
}

struct Job<'a> {
    rtc: &'a HipRtc,
    handle: NonNull<std::ffi::c_void>,
}

impl Drop for Job<'_> {
    fn drop(&mut self) {
        let mut handle = self.handle.as_ptr();
        // SAFETY: This is the only owner of the HIPRTC program.
        let status = unsafe { (self.rtc.destroy)(&mut handle) };
        if status != 0 {
            tracing::error!(status, "hiprtcDestroyProgram failed");
        }
    }
}

fn check(status: c_int, operation: &str) -> Result<()> {
    if status != 0 {
        return Err(EpError::KernelFailed(format!(
            "{operation} failed with HIPRTC status {status}; check the selected ROCm compiler installation"
        )));
    }
    Ok(())
}

impl HipRtc {
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let library = load_library(path)?;
        // SAFETY: Signatures match the HIPRTC C ABI.
        unsafe {
            Ok(Self {
                create: symbol(&library, c"hiprtcCreateProgram")?,
                destroy: symbol(&library, c"hiprtcDestroyProgram")?,
                compile: symbol(&library, c"hiprtcCompileProgram")?,
                log_size: symbol(&library, c"hiprtcGetProgramLogSize")?,
                log: symbol(&library, c"hiprtcGetProgramLog")?,
                code_size: symbol(&library, c"hiprtcGetCodeSize")?,
                code: symbol(&library, c"hiprtcGetCode")?,
                _library: library,
            })
        }
    }

    /// HIPRTC targets the active HIP device when no architecture is specified.
    pub(crate) fn compile_for_selected_device(
        &self,
        source: &CStr,
        name: &CStr,
    ) -> Result<Vec<u8>> {
        let mut handle = ptr::null_mut();
        // SAFETY: All pointers refer to NUL-terminated source/name strings and
        // writable out slots. Log/code storage uses the exact reported extents.
        unsafe {
            check(
                (self.create)(
                    &mut handle,
                    source.as_ptr(),
                    name.as_ptr(),
                    0,
                    ptr::null(),
                    ptr::null(),
                ),
                "hiprtcCreateProgram",
            )?;
            let job = Job {
                rtc: self,
                handle: NonNull::new(handle).ok_or_else(|| {
                    EpError::KernelFailed(
                        "HIPRTC returned a null compile handle; check the ROCm installation".into(),
                    )
                })?,
            };
            let status = (self.compile)(job.handle.as_ptr(), 0, ptr::null());
            if status != 0 {
                let mut len = 0;
                let result = self.diagnostics(&job, &mut len);
                return Err(EpError::KernelFailed(format!(
                    "HIPRTC compilation of {name:?} failed ({status}): {}; check ROCm compiler compatibility with the visible GPU",
                    result.unwrap_or_else(|error| error.to_string())
                )));
            }
            let mut size = 0;
            check(
                (self.code_size)(job.handle.as_ptr(), &mut size),
                "hiprtcGetCodeSize",
            )?;
            if size == 0 {
                return Err(EpError::KernelFailed(format!(
                    "HIPRTC returned no GPU code for {name:?}; check ROCm compiler compatibility with the visible GPU"
                )));
            }
            let mut code = vec![0_u8; size];
            check(
                (self.code)(job.handle.as_ptr(), code.as_mut_ptr().cast()),
                "hiprtcGetCode",
            )?;
            Ok(code)
        }
    }

    unsafe fn diagnostics(&self, job: &Job<'_>, len: &mut usize) -> Result<String> {
        // SAFETY: The compile job stays live while querying and fetching its log.
        unsafe {
            check(
                (self.log_size)(job.handle.as_ptr(), len),
                "hiprtcGetProgramLogSize",
            )?;
            if *len == 0 {
                return Ok("no compiler diagnostic".into());
            }
            let mut log = vec![0_u8; *len];
            check(
                (self.log)(job.handle.as_ptr(), log.as_mut_ptr().cast()),
                "hiprtcGetProgramLog",
            )?;
            Ok(String::from_utf8_lossy(&log)
                .trim_end_matches('\0')
                .to_owned())
        }
    }
}
