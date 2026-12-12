use super::{code::NativeCodeImage, device::kernel_error};
use crate::Result;
use onnx_genai_ort_sys as ort;
use std::{ffi::c_void, mem::size_of};

#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct Reader {
    pub(super) info: *const ort::OrtNodeComputeInfo,
    pub(super) key_input: u32,
    pub(super) value_input: u32,
    pub(super) visibility_input: u32,
    pub(super) query_input: u32,
    pub(super) rows: i32,
}

impl Reader {
    pub(super) fn prefix(info: *const ort::OrtNodeComputeInfo, rows: i32) -> Self {
        Self {
            info,
            key_input: 0,
            value_input: 1,
            visibility_input: 2,
            query_input: 3,
            rows,
        }
    }
}

#[repr(C)]
pub(super) struct Binding {
    pub(super) struct_size: u32,
    pub(super) memory: *const ort::OrtMemoryInfo,
    pub(super) key_producer: *const ort::OrtNodeComputeInfo,
    pub(super) value_producer: *const ort::OrtNodeComputeInfo,
    pub(super) key_output: u32,
    pub(super) value_output: u32,
    pub(super) heads: i32,
    pub(super) capacity: i32,
    pub(super) width: i32,
    pub(super) append_rows: i32,
    pub(super) readers: *const Reader,
    pub(super) reader_count: usize,
}

type Describe = unsafe extern "C" fn(*const Reader) -> i32;
type FundingSource = unsafe extern "C" fn(*const Binding, *mut u32, *mut u32) -> i32;
type Open = unsafe extern "C" fn(*const Binding, *mut *mut c_void) -> i32;
type DropHandle = unsafe extern "C" fn(*mut c_void);
type Append = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *const ort::OrtApi,
    *const ort::OrtValue,
    *const ort::OrtValue,
) -> i32;
type Acquire =
    unsafe extern "C" fn(*mut c_void, *const ort::OrtNodeComputeInfo, i32, *mut *mut c_void) -> i32;
type Bind =
    unsafe extern "C" fn(*mut c_void, *const ort::OrtNodeComputeInfo, u32, *const c_void) -> i32;
type Unbind = unsafe extern "C" fn();

#[derive(Clone, Copy)]
#[repr(C)]
struct RawApi {
    struct_size: u32,
    version: u32,
    describe_reader: Option<Describe>,
    funding_source: Option<FundingSource>,
    open: Option<Open>,
    close: Option<DropHandle>,
    append: Option<Append>,
    acquire: Option<Acquire>,
    release: Option<DropHandle>,
    bind: Option<Bind>,
    unbind: Option<Unbind>,
}

#[derive(Clone, Copy)]
pub(super) struct Api {
    pub(super) describe_reader: Describe,
    pub(super) funding_source: FundingSource,
    pub(super) open: Open,
    pub(super) close: DropHandle,
    pub(super) append: Append,
    pub(super) acquire: Acquire,
    pub(super) release: DropHandle,
    pub(super) bind: Bind,
    pub(super) unbind: Unbind,
}

pub(super) fn load(image: &NativeCodeImage) -> Result<Option<Api>> {
    type Get = unsafe extern "C" fn(u32) -> *const RawApi;
    let Ok(get) = (unsafe { image.library().get::<Get>(b"nxrt_get_resident_kv_api\0") }) else {
        return Ok(None);
    };
    let raw = unsafe { get(2) };
    if raw.is_null() {
        return Ok(None);
    }
    unsafe { validate(raw) }.map(Some)
}

unsafe fn validate(raw: *const RawApi) -> Result<Api> {
    if unsafe { std::ptr::read_unaligned(raw.cast::<u32>()) } < size_of::<RawApi>() as u32 {
        return Err(kernel_error(
            "resident KV SDK table is smaller than v2; use ordinary buffers or update the plugin",
        ));
    }
    let RawApi {
        version: 2,
        describe_reader: Some(describe_reader),
        funding_source: Some(funding_source),
        open: Some(open),
        close: Some(close),
        append: Some(append),
        acquire: Some(acquire),
        release: Some(release),
        bind: Some(bind),
        unbind: Some(unbind),
        ..
    } = (unsafe { std::ptr::read_unaligned(raw) })
    else {
        return Err(kernel_error(
            "resident KV SDK v2 table has a wrong version or missing callback; update the plugin",
        ));
    };
    Ok(Api {
        describe_reader,
        funding_source,
        open,
        close,
        append,
        acquire,
        release,
        bind,
        unbind,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versioned_table_checks_size_before_callbacks() {
        let size = 4u32;
        assert!(unsafe { validate((&raw const size).cast()) }.is_err());
        let empty = RawApi {
            struct_size: size_of::<RawApi>() as u32,
            version: 2,
            describe_reader: None,
            funding_source: None,
            open: None,
            close: None,
            append: None,
            acquire: None,
            release: None,
            bind: None,
            unbind: None,
        };
        assert!(unsafe { validate(&empty) }.is_err());
    }
}
