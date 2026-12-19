use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex};

use nxrt_ep_amdgpu::AmdGpuExecutionProvider;
use nxrt_ep_api::ExecutionProvider;
use nxrt_ep_api::abi::GovernedDeviceV1;
use nxrt_ep_api::abi::amdgpu_plugin::{AMDGPU_ORDINAL_OPTION, AMDGPU_PROVIDER_NAME};
use nxrt_ep_api::abi::extensions::{
    CAP_CREATE_CONFIGURED_FACTORY_V1, CAP_RETAIN_MODEL_FUNCTION_V1, NxrtEpExtensionsV1,
    respond_extensions_v1,
};
use nxrt_ep_plugin::device::DeviceSupport;
use nxrt_ep_plugin::factory::{self, ExportedFactory};
use nxrt_ep_plugin::nxrt_ort_sys as ort;

// The shared outbound adapter caches the host API for the life of the image.
static BOUND_HOST: Mutex<Option<usize>> = Mutex::new(None);

unsafe fn query_api(api_base: *const ort::OrtApiBase, version: u32) -> *const ort::OrtApi {
    if api_base.is_null() {
        return ptr::null();
    }
    // SAFETY: Host factory callbacks receive a valid OrtApiBase.
    unsafe { (*api_base).GetApi }.map_or(ptr::null(), |get| unsafe { get(version) })
}

unsafe fn status(api_base: *const ort::OrtApiBase, text: &str) -> *mut ort::OrtStatus {
    // SAFETY: Use the calling host's API (including for version mismatch errors).
    let api = unsafe { query_api(api_base, 1) };
    let Some(create) = (!api.is_null())
        .then(|| unsafe { (*api).CreateStatus })
        .flatten()
    else {
        return ptr::null_mut();
    };
    let message = CString::new(text.replace('\0', "\\0")).unwrap_or_default();
    unsafe { create(ort::ORT_FAIL, message.as_ptr()) }
}

unsafe fn create_factory(
    api_base: *const ort::OrtApiBase,
    out: *mut *mut ort::OrtEpFactory,
    ordinal: u32,
) -> *mut ort::OrtStatus {
    let api = unsafe { query_api(api_base, ort::ORT_API_VERSION) };
    if api.is_null() {
        return unsafe {
            status(
                api_base,
                &format!(
                    "AMD GPU plugin requires ORT plugin ABI version {}; update the host runtime",
                    ort::ORT_API_VERSION
                ),
            )
        };
    }
    let mut bound = BOUND_HOST
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if bound.is_some_and(|host| host != api.addr()) {
        return unsafe {
            status(
                api_base,
                "AMD GPU plugin is bound to another OrtApi host; load it in a separate process",
            )
        };
    }
    let provider = match AmdGpuExecutionProvider::load(Path::new("/opt/rocm/lib"), ordinal) {
        Ok(provider) => provider,
        Err(error) => return unsafe { status(api_base, &error.to_string()) },
    };
    let stream = provider.native_stream_handle();
    let support = DeviceSupport::gpu("Rocm", provider.memory_vendor_id());
    let provider = Arc::new(Mutex::new(
        Box::new(provider) as Box<dyn ExecutionProvider + Send>
    ));
    let mut count = 0;
    // SAFETY: The factory retains the provider and therefore the exact HIP stream.
    let result = unsafe {
        factory::create_ep_factories_for_shared_ep(
            api_base,
            out,
            1,
            &mut count,
            AMDGPU_PROVIDER_NAME,
            provider,
            // Compile-only EP: GetCapability applies the core's exact
            // opset/dtype/layout contract, with no ORT kernel registry.
            Vec::new(),
            support,
            stream,
        )
    };
    if result.is_null() && count == 1 {
        // SAFETY: The shared adapter returned this exact ExportedFactory in slot zero.
        unsafe {
            let factory = &mut *(*out).cast::<ExportedFactory>();
            factory.bound_hardware_vendor = Some(c"AMD");
            factory.device_initializer_ownership = factory::DeviceInitializerOwnership::Provider;
            factory.device_initializer_rewrites = true;
        }
        *bound = Some(api.addr());
    }
    result
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn CreateEpFactories(
    _name: *const c_char,
    api_base: *const ort::OrtApiBase,
    _logger: *const ort::OrtLogger,
    out: *mut *mut ort::OrtEpFactory,
    max_factories: usize,
    count: *mut usize,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(|| unsafe {
        if !count.is_null() {
            *count = 0;
        }
        if count.is_null() || out.is_null() || max_factories == 0 {
            return status(
                api_base,
                "AMD GPU CreateEpFactories requires one writable factory slot and a count",
            );
        }
        *out = ptr::null_mut();
        let result = create_factory(api_base, out, 0);
        if result.is_null() && !(*out).is_null() {
            *count = 1;
        }
        result
    });
    result.unwrap_or_else(|_| unsafe {
        status(
            api_base,
            "AMD GPU factory creation panicked; no factory registered",
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ReleaseEpFactory(factory: *mut ort::OrtEpFactory) -> *mut ort::OrtStatus {
    std::panic::catch_unwind(|| unsafe { factory::release_ep_factory(factory) }).unwrap_or_else(
        |_| nxrt_ep_plugin::status::fail_status("AMD GPU factory teardown panicked"),
    )
}

unsafe extern "C" fn create_configured(
    governed: *const GovernedDeviceV1,
    _name: *const c_char,
    api_base: *const ort::OrtApiBase,
    keys: *const *const c_char,
    values: *const *const c_char,
    count: usize,
    out: *mut *mut ort::OrtEpFactory,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(|| unsafe {
        if out.is_null() {
            return status(
                api_base,
                "AMD GPU configured factory requires a writable output slot",
            );
        }
        *out = ptr::null_mut();
        if !governed.is_null() {
            return status(
                api_base,
                "AMD GPU plugin does not implement governed device allocations; select the standard device factory",
            );
        }
        let ordinal = match count {
            0 => 0,
            1 if !keys.is_null()
                && !values.is_null()
                && !(*keys).is_null()
                && !(*values).is_null()
                && CStr::from_ptr(*keys).to_bytes() == AMDGPU_ORDINAL_OPTION.as_bytes() =>
            {
                let Some(ordinal) = CStr::from_ptr(*values)
                    .to_str()
                    .ok()
                    .and_then(|text| text.parse::<u32>().ok())
                else {
                    return status(
                        api_base,
                        "amdgpu.device_ordinal must be a nonnegative visible HIP GPU ordinal",
                    );
                };
                ordinal
            }
            _ => {
                return status(
                    api_base,
                    "AMD GPU configured factory accepts only the amdgpu.device_ordinal option",
                );
            }
        };
        create_factory(api_base, out, ordinal)
    });
    result.unwrap_or_else(|_| unsafe {
        status(
            api_base,
            "AMD GPU configured factory creation panicked; no factory registered",
        )
    })
}

unsafe extern "C" fn retain_model_function(function: *const u8, len: usize, opset: u64) -> u8 {
    if function.is_null() || len == 0 || len > 16 * 1024 {
        return 0;
    }
    std::panic::catch_unwind(|| {
        // SAFETY: Host supplies exactly `len` readable bytes for this call.
        let bytes = unsafe { std::slice::from_raw_parts(function, len) };
        nxrt_ep_amdgpu::classify_packed_function(bytes, opset)
    })
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_query_extensions_v1(
    out: *mut NxrtEpExtensionsV1,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    // SAFETY: Caller supplies the versioned extension table header and error buffer.
    unsafe {
        respond_extensions_v1(
            out,
            error,
            capacity,
            NxrtEpExtensionsV1 {
                capabilities: CAP_CREATE_CONFIGURED_FACTORY_V1 | CAP_RETAIN_MODEL_FUNCTION_V1,
                create_configured_factory: Some(create_configured),
                retain_model_function: Some(retain_model_function),
                ..NxrtEpExtensionsV1::default()
            },
        )
    }
}
