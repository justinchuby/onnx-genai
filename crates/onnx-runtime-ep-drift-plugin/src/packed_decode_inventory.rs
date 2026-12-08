//! Inventory full decodes in the plugin's actual compiled kernel list.

use std::{ffi::c_char, ptr};

use onnx_runtime_ep_api::abi::packed_decode_inventory::PackedDecodeBytes;
use onnx_runtime_ep_plugin::{
    compute::ExportedComputeInfo, onnx_genai_ort_sys::OrtNodeComputeInfo,
};

const VERSION: u32 = 1;

#[repr(C)]
pub struct Api {
    struct_size: u32,
    version: u32,
    query: unsafe extern "C" fn(
        *const OrtNodeComputeInfo,
        *mut PackedDecodeBytes,
        *mut c_char,
        usize,
    ) -> i32,
}

static API: Api = Api {
    struct_size: size_of::<Api>() as u32,
    version: VERSION,
    query,
};

unsafe fn fail(error: *mut c_char, capacity: usize, message: &[u8]) -> i32 {
    if !error.is_null() && capacity != 0 {
        let length = message.len().min(capacity - 1);
        unsafe {
            ptr::copy_nonoverlapping(message.as_ptr(), error.cast(), length);
            error.add(length).write(0);
        }
    }
    -1
}

unsafe extern "C" fn query(
    info: *const OrtNodeComputeInfo,
    output: *mut PackedDecodeBytes,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        query_inner(info, output, error, capacity)
    }));
    match result {
        Ok(status) => status,
        Err(_) => unsafe {
            fail(
                error,
                capacity,
                b"Drift packed-decode inventory panicked; recreate the plugin session",
            )
        },
    }
}

unsafe fn query_inner(
    info: *const OrtNodeComputeInfo,
    output: *mut PackedDecodeBytes,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    if info.is_null() || output.is_null() {
        return unsafe {
            fail(
                error,
                capacity,
                b"Drift packed-decode inventory requires a live compute-info and writable output",
            )
        };
    }
    // SAFETY: the host passes this image's live Compile result.
    let info = unsafe { &*info.cast::<ExportedComputeInfo>() };
    let mut inventory = PackedDecodeBytes::default();
    for entry in &info.entries {
        if let Some((dtype, bytes)) =
            super::packed_codecs::full_decode_output(entry.kernel.as_ref())
        {
            let target = match dtype {
                onnx_runtime_ir::DataType::Float32 => &mut inventory.float32_bytes,
                onnx_runtime_ir::DataType::Float16 => &mut inventory.float16_bytes,
                onnx_runtime_ir::DataType::BFloat16 => &mut inventory.bfloat16_bytes,
                onnx_runtime_ir::DataType::Float64 => &mut inventory.float64_bytes,
                _ => {
                    return unsafe {
                        fail(
                            error,
                            capacity,
                            b"Drift packed decode has an unsupported output dtype",
                        )
                    };
                }
            };
            let Some(sum) = target.checked_add(bytes) else {
                return unsafe {
                    fail(
                        error,
                        capacity,
                        b"Drift packed-decode inventory byte count overflows",
                    )
                };
            };
            *target = sum;
            let Some(count) = inventory.full_decode_count.checked_add(1) else {
                return unsafe {
                    fail(
                        error,
                        capacity,
                        b"Drift packed-decode inventory count overflows",
                    )
                };
            };
            inventory.full_decode_count = count;
        }
    }
    unsafe { output.write(inventory) };
    0
}

/// # Safety
/// Output pointers must satisfy `nxrt_packed_decode_inventory.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_get_packed_decode_inventory_api(
    version: u32,
    out_api: *mut *const Api,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        get_api(version, out_api, error, capacity)
    }));
    match result {
        Ok(status) => status,
        Err(_) => unsafe {
            fail(
                error,
                capacity,
                b"Drift packed-decode inventory API lookup panicked; recreate the plugin session",
            )
        },
    }
}

unsafe fn get_api(
    version: u32,
    out_api: *mut *const Api,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    if out_api.is_null() {
        return unsafe {
            fail(
                error,
                capacity,
                b"Drift requires a writable packed-decode inventory API output slot",
            )
        };
    }
    unsafe { out_api.write(ptr::null()) };
    if version != VERSION {
        return unsafe {
            fail(
                error,
                capacity,
                b"Drift supports packed-decode inventory ABI version 1",
            )
        };
    }
    unsafe { out_api.write(&API) };
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_version_clears_the_api_slot() {
        let mut table: *const Api = &API;
        let mut error = [1; 16];
        let status = unsafe {
            nxrt_get_packed_decode_inventory_api(
                VERSION + 1,
                &mut table,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        assert_ne!(status, 0);
        assert!(table.is_null());
        assert_eq!(error[error.len() - 1], 0);
    }
}
