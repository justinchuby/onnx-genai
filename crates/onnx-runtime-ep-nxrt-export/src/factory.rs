//! Rust provider ownership adapted to the wire factory vtable.
use onnx_runtime_ep_nxrt_abi::{status, *};
use std::{ffi::c_void, ptr};
/// Map a `DeviceType` to a u32 discriminant for the C ABI.
fn device_type_to_u32(dt: onnx_runtime_ir::DeviceType) -> u32 {
    use onnx_runtime_ir::DeviceType;
    match dt {
        DeviceType::Cpu => 0,
        DeviceType::Cuda => 1,
        DeviceType::Rocm => 2,
        DeviceType::CoreMl => 3,
        DeviceType::Mlx => 4,
        DeviceType::WebGpu => 5,
        DeviceType::Qnn => 6,
        DeviceType::OpenVino => 7,
        DeviceType::Custom(id) => 0x1000 | id,
    }
}

// --- Factory creation helper -------------------------------------------------

/// Internal state held by a factory.
struct FactoryInner {
    constructor: Box<dyn Fn() -> Box<dyn onnx_runtime_ep_api::provider::ExecutionProvider>>,
    name_buf: Box<[u8]>,
    device_type: u32,
    device_id: u32,
}

// SAFETY: The constructor is Send+Sync (required by ExecutionProvider: Send+Sync).
unsafe impl Send for FactoryInner {}
unsafe impl Sync for FactoryInner {}

/// Create EP factories from a constructor closure.
///
/// # Safety
///
/// All pointers must be valid per the nxrt ABI contract.
pub unsafe fn create_ep_factories<F>(
    out_factories: *mut *mut NxrtEpFactoryVtable,
    max_factories: usize,
    out_num: *mut usize,
    constructor: F,
) -> NxrtStatus
where
    F: Fn() -> Box<dyn onnx_runtime_ep_api::provider::ExecutionProvider> + 'static,
{
    if max_factories == 0 || out_factories.is_null() || out_num.is_null() {
        return NxrtStatus::from_code_with_message(
            NxrtStatusCode::InvalidArgument,
            "NxrtCreateEpFactories: null pointer or zero max_factories",
        );
    }

    // Probe the EP for metadata.
    let ep = constructor();
    let ep_name = ep.name().to_owned();
    let device_type = device_type_to_u32(ep.device_type());
    let device_id_val = ep.device_id().index;
    drop(ep);

    // Stable null-terminated name.
    let mut name_buf = Vec::with_capacity(ep_name.len() + 1);
    name_buf.extend_from_slice(ep_name.as_bytes());
    name_buf.push(0);
    let name_buf = name_buf.into_boxed_slice();

    let inner = Box::new(FactoryInner {
        constructor: Box::new(constructor),
        name_buf,
        device_type,
        device_id: device_id_val,
    });
    let name_ptr = inner.name_buf.as_ptr();
    let factory_ctx = Box::into_raw(inner) as *mut c_void;

    let factory = Box::new(NxrtEpFactoryVtable {
        struct_size: std::mem::size_of::<NxrtEpFactoryVtable>() as u32,
        num_devices: 1,
        name: name_ptr,
        create_ep: factory_create_ep,
        release: factory_release,
        ctx: factory_ctx,
    });

    unsafe {
        *out_factories = Box::into_raw(factory);
        *out_num = 1;
    }

    NxrtStatus::ok()
}

unsafe extern "C" fn factory_create_ep(
    ctx: *mut c_void,
    _device_ordinal: u32,
    out_ep: *mut *mut NxrtEpVtable,
) -> NxrtStatus {
    status::catch_status_panic(|| {
        if ctx.is_null() || out_ep.is_null() {
            return NxrtStatus::from_code_with_message(
                NxrtStatusCode::InvalidArgument,
                "factory_create_ep: null pointer",
            );
        }
        let inner = unsafe { &*(ctx as *const FactoryInner) };
        let ep = (inner.constructor)();
        drop(ep); // We don't wire EP methods yet; just prove lifecycle works.

        let ep_box: Box<dyn onnx_runtime_ep_api::provider::ExecutionProvider> =
            (inner.constructor)();
        let ep_raw = Box::into_raw(Box::new(ep_box)) as *mut c_void;

        let ep_vtable = Box::new(NxrtEpVtable {
            struct_size: std::mem::size_of::<NxrtEpVtable>() as u32,
            device_type: inner.device_type,
            device_id: inner.device_id,
            _pad: 0,
            name: inner.name_buf.as_ptr(),
            get_capability: ep_get_capability,
            compile: ep_compile,
            get_allocator: ep_get_allocator,
            release: ep_release,
            ctx: ep_raw,
        });
        unsafe { *out_ep = Box::into_raw(ep_vtable) };
        NxrtStatus::ok()
    })
}

unsafe extern "C" fn ep_get_capability(
    _ctx: *mut c_void,
    _op_types: *const *const u8,
    _input_descs: *const *const NxrtTensorDesc,
    _num_inputs_per_node: *const u32,
    _num_nodes: u32,
    _out_claims: *mut NxrtNodeCapability,
    _max_claims: u32,
    out_num_claims: *mut u32,
) -> NxrtStatus {
    // Fail closed: claim nothing until wired to the trait.
    if !out_num_claims.is_null() {
        unsafe { *out_num_claims = 0 };
    }
    NxrtStatus::ok()
}

unsafe extern "C" fn ep_compile(
    _ctx: *mut c_void,
    _node_indices: *const u32,
    _num_nodes: u32,
    out_kernel: *mut *mut NxrtKernelVtable,
) -> NxrtStatus {
    if !out_kernel.is_null() {
        unsafe { *out_kernel = ptr::null_mut() };
    }
    NxrtStatus::from_code_with_message(
        NxrtStatusCode::NotImplemented,
        "ep_compile: not yet wired to trait (fail closed)",
    )
}

unsafe extern "C" fn ep_get_allocator(
    _ctx: *mut c_void,
    out_allocator: *mut *mut NxrtAllocatorVtable,
) -> NxrtStatus {
    if !out_allocator.is_null() {
        unsafe { *out_allocator = ptr::null_mut() };
    }
    NxrtStatus::from_code_with_message(
        NxrtStatusCode::NotImplemented,
        "ep_get_allocator: not yet wired (fail closed)",
    )
}

unsafe extern "C" fn ep_release(ctx: *mut c_void) {
    status::catch_void_panic(|| {
        if !ctx.is_null() {
            let _ = unsafe {
                Box::from_raw(ctx as *mut Box<dyn onnx_runtime_ep_api::provider::ExecutionProvider>)
            };
        }
    });
}

unsafe extern "C" fn factory_release(ctx: *mut c_void) {
    status::catch_void_panic(|| {
        if !ctx.is_null() {
            let _ = unsafe { Box::from_raw(ctx as *mut FactoryInner) };
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn create_ep_factories_rejects_null() {
        let status =
            unsafe { create_ep_factories(ptr::null_mut(), 1, ptr::null_mut(), || unreachable!()) };
        assert_eq!(status.status_code(), Some(NxrtStatusCode::InvalidArgument));
    }

    #[test]
    fn create_ep_factories_rejects_zero_max() {
        let mut out: *mut NxrtEpFactoryVtable = ptr::null_mut();
        let mut num: usize = 0;
        let status = unsafe { create_ep_factories(&mut out, 0, &mut num, || unreachable!()) };
        assert_eq!(status.status_code(), Some(NxrtStatusCode::InvalidArgument));
    }
}
