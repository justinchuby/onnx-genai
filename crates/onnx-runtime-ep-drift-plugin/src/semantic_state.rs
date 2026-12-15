//! Cold declaration for Drift plans whose mutable model state is explicit.

use std::{ffi::c_char, ptr};

use onnx_runtime_ep_plugin::{
    compute::ExportedComputeInfo, onnx_runtime_ort_sys::OrtNodeComputeInfo,
};

// ABI defined by onnx-runtime-ep-api/include/nxrt_semantic_state.h.
const VERSION: u32 = 1;
const UNKNOWN: u32 = 0;
const STATELESS: u32 = 1;

#[repr(C)]
pub struct SemanticStateApi {
    struct_size: u32,
    version: u32,
    query: unsafe extern "C" fn(*const OrtNodeComputeInfo, *mut u32, *mut c_char, usize) -> i32,
}

static API: SemanticStateApi = SemanticStateApi {
    struct_size: size_of::<SemanticStateApi>() as u32,
    version: VERSION,
    query,
};

unsafe fn fail(error: *mut c_char, capacity: usize, message: &[u8]) -> i32 {
    if !error.is_null() && capacity != 0 {
        let length = message.len().min(capacity - 1);
        // SAFETY: the ABI caller supplies a writable buffer of capacity bytes.
        unsafe {
            ptr::copy_nonoverlapping(message.as_ptr(), error.cast(), length);
            error.add(length).write(0);
        }
    }
    -1
}

unsafe extern "C" fn query(
    info: *const OrtNodeComputeInfo,
    kind: *mut u32,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    if kind.is_null() || info.is_null() {
        // SAFETY: the optional output buffer belongs to this ABI call.
        return unsafe {
            fail(
                error,
                capacity,
                b"Drift requires a live compute-info and writable semantic kind",
            )
        };
    }
    // SAFETY: this image's Compile returns ExportedComputeInfo through its
    // first field. The ABI supplies that same live record on the cold path.
    let info = unsafe { &*info.cast::<ExportedComputeInfo>() };
    let has_untracked_state = info.entries.iter().any(|entry| {
        let kernel = entry.kernel.as_ref().as_any();
        kernel.is::<super::random::RandomKernel>()
            || kernel.is::<super::sampler::SamplingKernel>()
            || kernel.is::<super::paged_attention::PagedAttention>()
    });
    // SAFETY: the caller provides a writable kind slot.
    unsafe {
        kind.write(if has_untracked_state {
            UNKNOWN
        } else {
            STATELESS
        })
    };
    0
}

/// # Safety
/// Output pointers must satisfy the semantic-state ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_get_semantic_state_api(
    version: u32,
    out_api: *mut *const SemanticStateApi,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    if out_api.is_null() {
        // SAFETY: the optional output buffer belongs to this ABI call.
        return unsafe {
            fail(
                error,
                capacity,
                b"Drift requires a writable semantic-state API output slot",
            )
        };
    }
    // SAFETY: the caller provides a writable API output slot.
    unsafe { out_api.write(ptr::null()) };
    if version != VERSION {
        // SAFETY: the optional output buffer belongs to this ABI call.
        return unsafe {
            fail(
                error,
                capacity,
                b"Drift supports semantic-state ABI version 1",
            )
        };
    }
    // SAFETY: the library owns API for the entire loaded-image lifetime.
    unsafe { out_api.write(&API) };
    0
}

/// Cold query declared by `onnx-runtime-ep-api/include/nxrt_host_alias.h`:
/// return 1 when the compiled partition can safely update `[slot, slot + rows)`
/// on `axis` in place when `input` and `output` share an exclusive Host buffer.
///
/// # Safety
/// `info` must be a live compute-info from this plugin image and the C strings
/// must be valid NUL-terminated UTF-8 for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_query_host_alias_v1(
    info: *const OrtNodeComputeInfo,
    input: *const c_char,
    output: *const c_char,
    slot: *const c_char,
    axis: u32,
    rows: u32,
) -> i32 {
    if info.is_null() || input.is_null() || output.is_null() || slot.is_null() {
        return 0;
    }
    // SAFETY: the ABI supplies valid NUL-terminated strings and live compute-info.
    let (Ok(input), Ok(output), Ok(slot)) = (
        unsafe { std::ffi::CStr::from_ptr(input) }.to_str(),
        unsafe { std::ffi::CStr::from_ptr(output) }.to_str(),
        unsafe { std::ffi::CStr::from_ptr(slot) }.to_str(),
    ) else {
        return 0;
    };
    let info = unsafe { &*info.cast::<ExportedComputeInfo>() };
    if info.entries.len() != 1 {
        return 0;
    }
    let Some(symbolic) = info.entries[0]
        .kernel
        .as_ref()
        .as_any()
        .downcast_ref::<crate::drift::graph::SymbolicGraph>()
    else {
        return 0;
    };
    i32::from(symbolic.supports_host_alias(input, output, slot, axis, rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_version_clears_the_table_and_terminates_error_text() {
        let mut table: *const SemanticStateApi = &API;
        let mut error = [1; 16];
        // SAFETY: both outputs are live and error has the advertised capacity.
        let status = unsafe {
            nxrt_get_semantic_state_api(VERSION + 1, &mut table, error.as_mut_ptr(), error.len())
        };
        assert_ne!(status, 0);
        assert!(table.is_null());
        assert_ne!(error[0], 0);
        assert_eq!(error[error.len() - 1], 0);
    }
}
