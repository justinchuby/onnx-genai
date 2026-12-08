//! Cold inventory from a plugin's actual compiled compute-info.

use super::code::NativeCodeImage;
use onnx_genai_ort_sys::OrtNodeComputeInfo;
use std::{ffi::c_char, mem::size_of, sync::Arc};

/// Logical outputs of compiled full DequantizePacked kernels, including
/// partition-boundary outputs. This excludes every other allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PackedDecodeBytes {
    pub full_decode_count: u64,
    pub float32_bytes: u64,
    pub float16_bytes: u64,
    pub bfloat16_bytes: u64,
    pub float64_bytes: u64,
}

/// A missing or invalid declaration cannot reduce a conservative estimate.
#[derive(Clone, Debug)]
pub enum PackedDecodeInventory {
    Known(PackedDecodeBytes),
    Unknown(Arc<str>),
}

type Query = unsafe extern "C" fn(
    *const OrtNodeComputeInfo,
    *mut PackedDecodeBytes,
    *mut c_char,
    usize,
) -> i32;
#[repr(C)]
struct Api {
    struct_size: u32,
    version: u32,
    query: Option<Query>,
}
type GetApi = unsafe extern "C" fn(u32, *mut *const Api, *mut c_char, usize) -> i32;

fn message(error: &[u8], fallback: &str) -> String {
    let end = error.iter().position(|&b| b == 0).unwrap_or(error.len());
    if end == 0 {
        fallback.into()
    } else {
        String::from_utf8_lossy(&error[..end]).into_owned()
    }
}

pub(super) fn load(image: &NativeCodeImage) -> Result<Query, Arc<str>> {
    // SAFETY: this optional getter belongs to the selected, retained image.
    let getter = unsafe {
        image
            .library()
            .get::<GetApi>(b"nxrt_get_packed_decode_inventory_api\0")
    }
    .map_err(|_| Arc::from("plugin does not export nxrt_get_packed_decode_inventory_api"))?;
    let mut table = std::ptr::null();
    let mut error = [0u8; 512];
    // SAFETY: initialized outputs are live through the synchronous call.
    let status = unsafe { getter(1, &mut table, error.as_mut_ptr().cast(), error.len()) };
    if status != 0 {
        return Err(format!(
            "packed-decode inventory API lookup failed ({status}): {}",
            message(&error, "plugin supplied no diagnostic")
        )
        .into());
    }
    // SAFETY: the plugin promises a readable table header on success.
    unsafe { validate(table) }
}

unsafe fn validate(table: *const Api) -> Result<Query, Arc<str>> {
    if table.is_null() {
        return Err("packed-decode inventory returned a null API table".into());
    }
    let bytes = unsafe { std::ptr::read_unaligned(table.cast::<u32>()) };
    if (bytes as usize) < size_of::<Api>() {
        return Err("packed-decode inventory API table is smaller than v1".into());
    }
    let api = unsafe { std::ptr::read_unaligned(table) };
    if api.version != 1 {
        return Err(format!(
            "packed-decode inventory API version {} is unsupported; require v1",
            api.version
        )
        .into());
    }
    api.query
        .ok_or_else(|| Arc::from("packed-decode inventory API has no query callback"))
}

/// # Safety
/// `info` must be a live Compile result from the image used by `load`.
pub(super) unsafe fn query(
    api: &Result<Query, Arc<str>>,
    info: *const OrtNodeComputeInfo,
) -> PackedDecodeInventory {
    let callback = match api {
        Ok(callback) => callback,
        Err(cause) => return PackedDecodeInventory::Unknown(cause.clone()),
    };
    let mut inventory = PackedDecodeBytes::default();
    let mut error = [0u8; 512];
    // SAFETY: the actual live compute-info and bounded outputs belong to this call.
    let status = unsafe { callback(info, &mut inventory, error.as_mut_ptr().cast(), error.len()) };
    if status != 0 {
        return PackedDecodeInventory::Unknown(
            format!(
                "compiled packed-decode inventory query failed ({status}): {}",
                message(&error, "plugin supplied no diagnostic")
            )
            .into(),
        );
    }
    if inventory.full_decode_count == 0
        && (inventory.float32_bytes != 0
            || inventory.float16_bytes != 0
            || inventory.bfloat16_bytes != 0
            || inventory.float64_bytes != 0)
    {
        return PackedDecodeInventory::Unknown(
            "compiled packed-decode inventory has bytes but no decode kernels".into(),
        );
    }
    PackedDecodeInventory::Known(inventory)
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn declared(
        _: *const OrtNodeComputeInfo,
        out: *mut PackedDecodeBytes,
        _: *mut c_char,
        _: usize,
    ) -> i32 {
        unsafe {
            out.write(PackedDecodeBytes {
                full_decode_count: 2,
                float32_bytes: 4096,
                float16_bytes: 512,
                bfloat16_bytes: 0,
                float64_bytes: 0,
            })
        };
        0
    }

    unsafe extern "C" fn inconsistent(
        _: *const OrtNodeComputeInfo,
        out: *mut PackedDecodeBytes,
        _: *mut c_char,
        _: usize,
    ) -> i32 {
        unsafe { (*out).float32_bytes = 8 };
        0
    }

    unsafe extern "C" fn failed(
        _: *const OrtNodeComputeInfo,
        _: *mut PackedDecodeBytes,
        _: *mut c_char,
        _: usize,
    ) -> i32 {
        -1
    }

    #[test]
    fn only_a_valid_actual_declaration_reduces_the_source_bound() {
        let info = std::mem::MaybeUninit::<OrtNodeComputeInfo>::uninit();
        let actual = unsafe { query(&Ok(declared as Query), info.as_ptr()) };
        assert!(matches!(
            actual,
            PackedDecodeInventory::Known(PackedDecodeBytes {
                full_decode_count: 2,
                float32_bytes: 4096,
                float16_bytes: 512,
                bfloat16_bytes: 0,
                float64_bytes: 0,
            })
        ));
        assert!(matches!(
            unsafe { query(&Ok(inconsistent as Query), info.as_ptr()) },
            PackedDecodeInventory::Unknown(_)
        ));
        assert!(matches!(
            unsafe { query(&Err("no extension".into()), info.as_ptr()) },
            PackedDecodeInventory::Unknown(_)
        ));
        assert!(matches!(
            unsafe { query(&Ok(failed as Query), info.as_ptr()) },
            PackedDecodeInventory::Unknown(_)
        ));
        assert!(unsafe { validate(std::ptr::null()) }.is_err());
        let short = Api {
            struct_size: 4,
            version: 1,
            query: Some(declared),
        };
        assert!(unsafe { validate(&short) }.is_err());
        let wrong_version = Api {
            struct_size: size_of::<Api>() as u32,
            version: 2,
            query: Some(declared),
        };
        assert!(unsafe { validate(&wrong_version) }.is_err());
        let no_query = Api {
            struct_size: size_of::<Api>() as u32,
            version: 1,
            query: None,
        };
        assert!(unsafe { validate(&no_query) }.is_err());
    }
}
