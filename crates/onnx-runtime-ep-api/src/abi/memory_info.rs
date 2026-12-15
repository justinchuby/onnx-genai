//! ORT memory descriptors owned by the Native plugin bridge.
//!
//! A descriptor identifies memory. It does not grant a device allocator,
//! authorize dereferencing an opaque address, or certify completion.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use onnx_runtime_ort_sys as ort;

use super::host::status_error;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct MemoryDevice {
    pub(super) kind: ort::OrtMemoryInfoDeviceType,
    pub(super) memory_type: ort::OrtDeviceMemoryType,
    pub(super) vendor: u32,
    pub(super) id: i32,
    pub(super) alignment: usize,
}

struct MemoryInfo {
    device: MemoryDevice,
    name: &'static CStr,
    allocator: ort::OrtAllocatorType,
}

struct OwnedMemoryInfo {
    device: MemoryDevice,
    name: CString,
    allocator: ort::OrtAllocatorType,
}

static HOST: MemoryInfo = MemoryInfo {
    device: MemoryDevice {
        kind: ort::OrtMemoryInfoDeviceType_CPU,
        memory_type: ort::OrtDeviceMemoryType_DEFAULT,
        vendor: 0,
        id: 0,
        alignment: 0,
    },
    name: c"Cpu",
    allocator: ort::OrtDeviceAllocator,
};

fn descriptors() -> &'static Mutex<HashMap<usize, Box<OwnedMemoryInfo>>> {
    static DESCRIPTORS: OnceLock<Mutex<HashMap<usize, Box<OwnedMemoryInfo>>>> = OnceLock::new();
    DESCRIPTORS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn host_cpu_memory_info() -> *const ort::OrtMemoryInfo {
    ptr::from_ref(&HOST).cast()
}

pub(super) fn host_cpu_memory_device() -> MemoryDevice {
    HOST.device
}

fn inspect<R>(
    info: *const ort::OrtMemoryInfo,
    f: impl FnOnce(MemoryDevice, &CStr, ort::OrtAllocatorType) -> R,
) -> Option<R> {
    if info == host_cpu_memory_info() {
        return Some(f(HOST.device, HOST.name, HOST.allocator));
    }
    let table = descriptors().lock().unwrap_or_else(|e| e.into_inner());
    let found = table.get(&(info as usize))?;
    Some(f(found.device, &found.name, found.allocator))
}

pub(super) fn memory_device(device: *const ort::OrtMemoryDevice) -> Option<MemoryDevice> {
    inspect(device.cast(), |descriptor, _, _| descriptor)
}

pub(super) fn identity(
    info: *const ort::OrtMemoryInfo,
) -> Option<(MemoryDevice, ort::OrtAllocatorType)> {
    inspect(info, |device, _, allocator| (device, allocator))
}

/// A registration owns its own descriptor, never the caller's handle.
pub(super) struct RegisteredMemoryInfo(*mut ort::OrtMemoryInfo);

impl RegisteredMemoryInfo {
    pub(super) fn copy_from(info: *const ort::OrtMemoryInfo) -> Option<Self> {
        let copy = inspect(info, |device, name, allocator| OwnedMemoryInfo {
            device,
            name: name.to_owned(),
            allocator,
        })?;
        Some(Self(insert_descriptor(copy)))
    }

    pub(super) fn as_ptr(&self) -> *const ort::OrtMemoryInfo {
        self.0
    }
}

impl Drop for RegisteredMemoryInfo {
    fn drop(&mut self) {
        unsafe { release(self.0) };
    }
}

fn insert_descriptor(info: OwnedMemoryInfo) -> *mut ort::OrtMemoryInfo {
    let info = Box::new(info);
    let handle = ptr::from_ref(info.as_ref()).cast::<ort::OrtMemoryInfo>();
    descriptors()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle as usize, info);
    handle.cast_mut()
}

pub(super) unsafe extern "C" fn create(
    name: *const c_char,
    kind: ort::OrtMemoryInfoDeviceType,
    vendor: u32,
    id: i32,
    memory_type: ort::OrtDeviceMemoryType,
    alignment: usize,
    allocator: ort::OrtAllocatorType,
    out: *mut *mut ort::OrtMemoryInfo,
) -> ort::OrtStatusPtr {
    if out.is_null() {
        return status_error(
            "CreateMemoryInfo_V2: missing output pointer; pass writable descriptor storage",
        );
    }
    // SAFETY: the C ABI requires a writable out pointer.
    unsafe { *out = ptr::null_mut() };
    if !matches!(
        kind,
        ort::OrtMemoryInfoDeviceType_CPU
            | ort::OrtMemoryInfoDeviceType_GPU
            | ort::OrtMemoryInfoDeviceType_FPGA
            | ort::OrtMemoryInfoDeviceType_NPU
    ) {
        return status_error(&format!(
            "CreateMemoryInfo_V2: unsupported device type {kind}; supply CPU, GPU, FPGA or NPU"
        ));
    }
    if name.is_null() || id < 0 || !(alignment == 0 || alignment.is_power_of_two()) {
        return status_error(
            "CreateMemoryInfo_V2: supply a name, nonnegative device id and zero or power-of-two alignment",
        );
    }
    // SAFETY: the C ABI requires a NUL-terminated name for this call.
    let name = unsafe { CStr::from_ptr(name) };
    if name.is_empty() {
        return status_error(
            "CreateMemoryInfo_V2: allocator name is empty; supply its registered name",
        );
    }

    let info = insert_descriptor(OwnedMemoryInfo {
        device: MemoryDevice {
            kind,
            memory_type,
            vendor,
            id,
            alignment,
        },
        name: name.to_owned(),
        allocator,
    });
    // The registry owns the backing until ReleaseMemoryInfo.
    unsafe { *out = info };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn release(info: *mut ort::OrtMemoryInfo) {
    descriptors()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(info as usize));
}

pub(super) unsafe extern "C" fn device_from_info(
    info: *const ort::OrtMemoryInfo,
) -> *const ort::OrtMemoryDevice {
    memory_device(info.cast()).map_or(ptr::null(), |_| info.cast())
}

pub(super) unsafe extern "C" fn devices_equal(
    a: *const ort::OrtMemoryDevice,
    b: *const ort::OrtMemoryDevice,
) -> bool {
    memory_device(a).is_some_and(|device| Some(device) == memory_device(b))
}

pub(super) unsafe extern "C" fn kind(
    device: *const ort::OrtMemoryDevice,
) -> ort::OrtMemoryInfoDeviceType {
    memory_device(device).map_or(HOST.device.kind, |device| device.kind)
}

pub(super) unsafe extern "C" fn memory_type(
    device: *const ort::OrtMemoryDevice,
) -> ort::OrtDeviceMemoryType {
    memory_device(device).map_or(HOST.device.memory_type, |device| device.memory_type)
}

pub(super) unsafe extern "C" fn vendor(device: *const ort::OrtMemoryDevice) -> u32 {
    memory_device(device).map_or(0, |device| device.vendor)
}

pub(super) unsafe extern "C" fn device_id(device: *const ort::OrtMemoryDevice) -> u32 {
    memory_device(device).map_or(0, |device| device.id as u32)
}

pub(super) unsafe extern "C" fn info_memory_type(
    info: *const ort::OrtMemoryInfo,
) -> ort::OrtDeviceMemoryType {
    unsafe { memory_type(info.cast()) }
}

pub(super) unsafe extern "C" fn info_vendor(info: *const ort::OrtMemoryInfo) -> u32 {
    unsafe { vendor(info.cast()) }
}

pub(super) unsafe extern "C" fn info_kind(
    info: *const ort::OrtMemoryInfo,
    out: *mut ort::OrtMemoryInfoDeviceType,
) {
    if !out.is_null() {
        unsafe { *out = kind(info.cast()) };
    }
}

pub(super) unsafe extern "C" fn info_name(
    info: *const ort::OrtMemoryInfo,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    let name = inspect(info, |_, name, _| name.as_ptr());
    if let Some(name) = name
        && !out.is_null()
    {
        unsafe { *out = name };
        return ptr::null_mut();
    }
    status_error("MemoryInfoGetName: supply a live Native memory descriptor and writable output")
}

pub(super) unsafe extern "C" fn info_id(
    info: *const ort::OrtMemoryInfo,
    out: *mut i32,
) -> ort::OrtStatusPtr {
    if let Some(device) = memory_device(info.cast())
        && !out.is_null()
    {
        unsafe { *out = device.id };
        return ptr::null_mut();
    }
    status_error("MemoryInfoGetId: supply a live Native memory descriptor and writable output")
}

pub(super) unsafe extern "C" fn compare(
    left: *const ort::OrtMemoryInfo,
    right: *const ort::OrtMemoryInfo,
    out: *mut i32,
) -> ort::OrtStatusPtr {
    // The returned pointers may be foreign, so inspect only the registry. Use
    // owned names to avoid holding the registry lock during the second lookup.
    let key = |info| {
        inspect(info, |device, name, allocator| {
            (device, name.to_owned(), allocator)
        })
    };
    if let (Some(a), Some(b)) = (key(left), key(right))
        && !out.is_null()
    {
        unsafe { *out = if a == b { 0 } else { -1 } };
        return ptr::null_mut();
    }
    status_error("CompareMemoryInfo: supply live Native memory-info handles and writable output")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_comparisons_preserve_device_alignment_and_report_inequality_in_both_orders() {
        let cpu = host_cpu_memory_info();
        let mut equal = ptr::null_mut();
        let mut aligned = ptr::null_mut();
        // SAFETY: All output storage is writable and the created descriptors stay live.
        unsafe {
            for (info, alignment) in [(&mut equal, 0), (&mut aligned, 64)] {
                assert!(
                    create(
                        c"Cpu".as_ptr(),
                        ort::OrtMemoryInfoDeviceType_CPU,
                        0,
                        0,
                        ort::OrtDeviceMemoryType_DEFAULT,
                        alignment,
                        ort::OrtDeviceAllocator,
                        info,
                    )
                    .is_null()
                );
            }
            assert!(devices_equal(
                device_from_info(equal),
                device_from_info(cpu)
            ));
            assert!(!devices_equal(
                device_from_info(aligned),
                device_from_info(cpu)
            ));
            for (left, right, expected) in [
                (cpu, equal.cast_const(), 0),
                (cpu, aligned.cast_const(), -1),
                (aligned.cast_const(), cpu, -1),
            ] {
                let mut comparison = i32::MIN;
                assert!(compare(left, right, &mut comparison).is_null());
                assert_eq!(comparison, expected);
            }
            release(aligned);
            release(equal);
        }
    }

    #[test]
    fn create_memory_info_rejects_unknown_device_types() {
        let mut info = ptr::dangling_mut();
        // SAFETY: The name and output pointer are live; an invalid enum must return a status.
        unsafe {
            let status = create(
                c"Test".as_ptr(),
                ort::OrtMemoryInfoDeviceType::MAX,
                0,
                0,
                ort::OrtDeviceMemoryType_DEFAULT,
                0,
                ort::OrtDeviceAllocator,
                &mut info,
            );
            assert!(!status.is_null());
            assert!(info.is_null());
            super::super::host::release_status(status);
        }
    }

    #[test]
    fn native_memory_info_preserves_device_identity_without_retyping_host_memory() {
        let mut gpu = ptr::null_mut();
        // SAFETY: name and output storage are live. Every allocated descriptor
        // is released by its matching callback.
        unsafe {
            assert!(
                create(
                    c"Test GPU".as_ptr(),
                    ort::OrtMemoryInfoDeviceType_GPU,
                    0x106b,
                    2,
                    ort::OrtDeviceMemoryType_DEFAULT,
                    64,
                    ort::OrtDeviceAllocator,
                    &mut gpu,
                )
                .is_null()
            );
            let gpu_device = device_from_info(gpu);
            let cpu_device = device_from_info(host_cpu_memory_info());
            assert_eq!(kind(gpu_device), ort::OrtMemoryInfoDeviceType_GPU);
            assert_eq!(device_id(gpu_device), 2);
            assert_eq!(vendor(gpu_device), 0x106b);
            assert_eq!(kind(cpu_device), ort::OrtMemoryInfoDeviceType_CPU);
            assert!(!devices_equal(cpu_device, gpu_device));
            assert!(devices_equal(gpu_device, gpu_device));

            let mut name = ptr::null();
            assert!(info_name(gpu, &mut name).is_null());
            assert_eq!(CStr::from_ptr(name), c"Test GPU");
            release(gpu);
            assert!(device_from_info(gpu).is_null());
        }
    }
}
