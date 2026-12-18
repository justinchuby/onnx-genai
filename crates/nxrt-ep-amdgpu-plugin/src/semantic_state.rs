use std::ffi::c_char;

use nxrt_ep_api::abi::extensions::write_c_error;
use nxrt_ep_api::abi::semantic_state::{STATE_UNKNOWN, STATELESS, SemanticStateApiV1};
use nxrt_ep_plugin::{compute::ExportedComputeInfo, nxrt_ort_sys::OrtNodeComputeInfo};

static API: SemanticStateApiV1 = SemanticStateApiV1::new(query);

unsafe extern "C" fn query(
    info: *const OrtNodeComputeInfo,
    kind: *mut u32,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    let outcome = std::panic::catch_unwind(|| {
        if info.is_null() || kind.is_null() {
            return Err(
                "AMD GPU semantic-state query needs a live compute-info and a writable kind",
            );
        }
        // SAFETY: The host passes a live ComputeInfo returned by this image's
        // shared adapter. This is a read of the actual compiled kernels.
        let info = unsafe { &*info.cast::<ExportedComputeInfo>() };
        let stateless = !info.entries.is_empty()
            && info
                .entries
                .iter()
                .all(|entry| nxrt_ep_amdgpu::is_stateless_kernel(entry.kernel.as_ref()));
        unsafe { kind.write(if stateless { STATELESS } else { STATE_UNKNOWN }) };
        Ok(())
    });
    let message = match outcome {
        Ok(Ok(())) => return 0,
        Ok(Err(message)) => message,
        Err(_) => "AMD GPU semantic-state query panicked",
    };
    unsafe { write_c_error(error, capacity, message) };
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_get_semantic_state_api(
    version: u32,
    out: *mut *const SemanticStateApiV1,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    // SAFETY: The caller provides writable slots according to the ABI.
    unsafe { API.respond(version, out, error, capacity) }
}
