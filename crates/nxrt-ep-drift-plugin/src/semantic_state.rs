//! Cold declaration for Drift plans whose mutable model state is explicit.

use std::ffi::c_char;

use nxrt_ep_plugin::{
    compute::ExportedComputeInfo,
    nxrt_ort_sys::OrtNodeComputeInfo,
    semantic_state::{SemanticStateApi, query_plan},
};

static API: SemanticStateApi = SemanticStateApi::new(query);

unsafe extern "C" fn query(
    info: *const OrtNodeComputeInfo,
    kind: *mut u32,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe {
        query_plan(info, kind, error, capacity, |info| {
            let has_untracked_state = info.entries.iter().any(|entry| {
                let kernel = entry.kernel.as_ref().as_any();
                kernel.is::<super::random::RandomKernel>()
                    || kernel.is::<super::sampler::SamplingKernel>()
                    || kernel.is::<super::paged_attention::PagedAttention>()
            });
            if has_untracked_state {
                Err("Drift compiled a kernel with mutable state outside graph inputs and outputs")
            } else {
                Ok(())
            }
        })
    }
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
    unsafe { API.publish(version, out_api, error, capacity) }
}

/// Cold query declared by `nxrt-ep-api/include/nxrt_host_alias.h`:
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
        let status =
            unsafe { nxrt_get_semantic_state_api(2, &mut table, error.as_mut_ptr(), error.len()) };
        assert_ne!(status, 0);
        assert!(table.is_null());
        assert_ne!(error[0], 0);
        assert_eq!(error[error.len() - 1], 0);
    }
}
