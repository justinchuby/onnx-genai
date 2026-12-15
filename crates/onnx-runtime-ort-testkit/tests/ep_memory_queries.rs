//! Upstream ORT conformance check that `OrtEpApi` memory-device queries match
//! `OrtApi::GetTensorMemoryInfo` on a CPU tensor.
//!
//! Lives in `onnx-runtime-ort-testkit` so `onnx-runtime-ep-api` can test with
//! `--no-default-features` without pulling `onnx-runtime-ort-sys` / `libclang`.

use std::ptr;

use onnx_runtime_ir::DataType;
use onnx_runtime_ort_sys as ort;

fn assert_cpu_memory_descriptor(api: &ort::OrtApi, value: *const ort::OrtValue) {
    unsafe {
        let ep_api = &*api.GetEpApi.unwrap()();
        let mut info = ptr::null();
        assert!(api.GetTensorMemoryInfo.unwrap()(value, &mut info).is_null());
        assert!(!info.is_null());
        let device = ep_api.Value_GetMemoryDevice.unwrap()(value);
        let info_device = ep_api.MemoryInfo_GetMemoryDevice.unwrap()(info);
        assert!(!device.is_null() && !info_device.is_null());
        assert!(ep_api.MemoryDevice_AreEqual.unwrap()(device, info_device));
        assert_eq!(
            ep_api.MemoryDevice_GetDeviceType.unwrap()(device),
            ort::OrtMemoryInfoDeviceType_CPU
        );
        assert_eq!(
            ep_api.MemoryDevice_GetMemoryType.unwrap()(device),
            ort::OrtDeviceMemoryType_DEFAULT
        );
        assert_eq!(ep_api.MemoryDevice_GetDeviceId.unwrap()(device), 0);
        assert_eq!(ep_api.MemoryDevice_GetVendorId.unwrap()(device), 0);
    }
}

#[test]
#[ignore = "requires the pinned upstream ONNX Runtime shared library"]
fn upstream_ort_ep_memory_queries_match_tensor_memory_info() {
    let runtime = onnx_runtime_ort_testkit::ort_test_process().unwrap();
    let api = unsafe { &*runtime.api() };
    unsafe {
        let mut allocator = ptr::null_mut();
        assert!(api.GetAllocatorWithDefaultOptions.unwrap()(&mut allocator).is_null());
        let mut value = ptr::null_mut();
        let dims = [0i64];
        assert!(
            api.CreateTensorAsOrtValue.unwrap()(
                allocator,
                dims.as_ptr(),
                dims.len(),
                DataType::Uint8.to_onnx() as _,
                &mut value,
            )
            .is_null()
        );
        assert_cpu_memory_descriptor(api, value);
        api.ReleaseValue.unwrap()(value);
    }
}
