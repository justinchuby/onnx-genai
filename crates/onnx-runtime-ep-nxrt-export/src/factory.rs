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
    constructor:
        Box<dyn Fn() -> Box<dyn onnx_runtime_ep_api::provider::ExecutionProvider> + Send + Sync>,
    name_buf: Box<[u8]>,
}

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
    F: Fn() -> Box<dyn onnx_runtime_ep_api::provider::ExecutionProvider> + Send + Sync + 'static,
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
    drop(ep);

    // Stable null-terminated name.
    let mut name_buf = Vec::with_capacity(ep_name.len() + 1);
    name_buf.extend_from_slice(ep_name.as_bytes());
    name_buf.push(0);
    let name_buf = name_buf.into_boxed_slice();

    let inner = Box::new(FactoryInner {
        constructor: Box::new(constructor),
        name_buf,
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

/// An EP owns both its actual provider and the name exposed by its vtable.
/// Factory teardown cannot invalidate either owner.
struct EpInner {
    _provider: Box<dyn onnx_runtime_ep_api::provider::ExecutionProvider>,
    name_buf: Box<[u8]>,
}

unsafe extern "C" fn factory_create_ep(
    ctx: *mut c_void,
    _device_ordinal: u32,
    out_ep: *mut *mut NxrtEpVtable,
) -> NxrtStatus {
    if !out_ep.is_null() {
        // SAFETY: a non-null out-parameter is writable under the ABI contract.
        unsafe { *out_ep = ptr::null_mut() };
    }
    status::catch_status_panic(|| {
        if ctx.is_null() || out_ep.is_null() {
            return NxrtStatus::from_code_with_message(
                NxrtStatusCode::InvalidArgument,
                "factory_create_ep: null factory context or EP output; supply a live factory and writable output",
            );
        }
        let inner = unsafe { &*(ctx as *const FactoryInner) };
        let provider = (inner.constructor)();
        let device_type = device_type_to_u32(provider.device_type());
        let device_id = provider.device_id().index;
        let mut name = provider.name().as_bytes().to_vec();
        name.push(0);
        let ep_inner = Box::new(EpInner {
            _provider: provider,
            name_buf: name.into_boxed_slice(),
        });
        let name = ep_inner.name_buf.as_ptr();
        let ep_vtable = Box::new(NxrtEpVtable {
            struct_size: std::mem::size_of::<NxrtEpVtable>() as u32,
            device_type,
            device_id,
            _pad: 0,
            name,
            get_capability: ep_get_capability,
            compile: ep_compile,
            get_allocator: ep_get_allocator,
            release: ep_release,
            ctx: Box::into_raw(ep_inner).cast(),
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
            let _ = unsafe { Box::from_raw(ctx.cast::<EpInner>()) };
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
    use onnx_runtime_ep_api::{
        DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, Kernel, KernelMatch, Result,
    };
    use onnx_runtime_ir::{DataType, DeviceId, DeviceType, Node, Shape, TensorLayout};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct WitnessProvider {
        name: String,
        serial: usize,
        drops: Arc<AtomicUsize>,
    }
    impl Drop for WitnessProvider {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    impl ExecutionProvider for WitnessProvider {
        fn name(&self) -> &str {
            &self.name
        }
        fn device_type(&self) -> DeviceType {
            if self.serial == 0 {
                DeviceType::Cpu
            } else {
                DeviceType::Custom(17)
            }
        }
        fn device_id(&self) -> DeviceId {
            DeviceId::new(self.device_type(), 100 + self.serial as u32)
        }
        fn initialize(&mut self, _: &EpConfig) -> Result<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> Result<()> {
            Ok(())
        }
        fn supports_op(
            &self,
            _: &Node,
            _: u64,
            _: &[Shape],
            _: &[DataType],
            _: &[TensorLayout],
        ) -> KernelMatch {
            KernelMatch::Unsupported {
                reason: "lifetime witness has no kernels".into(),
            }
        }
        fn get_kernel(&self, _: &Node, _: &[Vec<usize>], _: u64) -> Result<Box<dyn Kernel>> {
            Err(EpError::KernelFailed(
                "lifetime witness has no kernels".into(),
            ))
        }
        fn allocate(&self, _: usize, _: usize) -> Result<DeviceBuffer> {
            unreachable!("lifetime witness never allocates")
        }
        fn deallocate(&self, _: DeviceBuffer) -> Result<()> {
            unreachable!("lifetime witness never allocates")
        }
        fn copy(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<()> {
            unreachable!("lifetime witness never copies")
        }
        fn copy_async(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<Fence> {
            unreachable!("lifetime witness never copies")
        }
        fn sync(&self) -> Result<()> {
            Ok(())
        }
    }
    struct FactoryWitness(Arc<AtomicUsize>);
    impl Drop for FactoryWitness {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn ep_owns_its_name_and_single_provider_after_factory_release() {
        let calls = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let factory_drops = Arc::new(AtomicUsize::new(0));
        let factory_owner = FactoryWitness(factory_drops.clone());
        let constructor_calls = calls.clone();
        let provider_drops = drops.clone();
        let mut factory = ptr::null_mut();
        let mut count = 0;
        // SAFETY: all outputs are writable; the closure owns its captured witnesses.
        let status = unsafe {
            create_ep_factories(&mut factory, 1, &mut count, move || {
                let _factory_owner = &factory_owner;
                let serial = constructor_calls.fetch_add(1, Ordering::SeqCst);
                Box::new(WitnessProvider {
                    name: format!("provider-{serial}"),
                    serial,
                    drops: provider_drops.clone(),
                })
            })
        };
        assert!(status.is_ok());
        assert_eq!(count, 1);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "factory metadata uses one probe"
        );
        assert_eq!(drops.load(Ordering::SeqCst), 1, "probe is released");
        // SAFETY: the successful factory and both output pointers are live.
        let factory = unsafe { Box::from_raw(factory) };
        let mut ep = ptr::null_mut();
        let status = unsafe { (factory.create_ep)(factory.ctx, 0, &mut ep) };
        assert!(status.is_ok());
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "create_ep constructs exactly one actual provider"
        );
        assert_eq!(
            drops.load(Ordering::SeqCst),
            1,
            "actual provider remains alive"
        );
        // SAFETY: create_ep returned an owned live vtable and matching EpInner.
        let ep = unsafe { Box::from_raw(ep) };
        let actual = unsafe { &*ep.ctx.cast::<EpInner>() };
        assert_eq!(
            ep.name,
            actual.name_buf.as_ptr(),
            "EP name is owned by its own context"
        );
        assert_ne!(ep.name, factory.name, "EP does not borrow factory storage");
        assert_eq!(ep.device_type, 0x1000 | 17);
        assert_eq!(
            ep.device_id, 101,
            "metadata belongs to the actual provider, not the factory probe"
        );
        // SAFETY: release each context exactly once, and retain the separately owned EP.
        unsafe { (factory.release)(factory.ctx) };
        drop(factory);
        assert_eq!(
            factory_drops.load(Ordering::SeqCst),
            1,
            "factory closure was truly released"
        );
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        // The pointer was proved to belong to the still-live EpInner, not merely
        // checked for coincidentally readable freed bytes.
        let name = unsafe { std::ffi::CStr::from_ptr(ep.name.cast()) };
        assert_eq!(name.to_bytes(), b"provider-1");
        assert_eq!(actual._provider.name(), "provider-1");
        unsafe { (ep.release)(ep.ctx) };
        drop(ep);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            2,
            "actual provider drops exactly once after its EP"
        );
    }

    #[test]
    fn failed_ep_creation_clears_output_and_keeps_factory_usable() {
        let calls = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let constructor_calls = calls.clone();
        let provider_drops = drops.clone();
        let mut factory = ptr::null_mut();
        let mut count = 0;
        let status = unsafe {
            create_ep_factories(&mut factory, 1, &mut count, move || {
                let serial = constructor_calls.fetch_add(1, Ordering::SeqCst);
                assert_ne!(serial, 1, "injected first EP construction failure");
                Box::new(WitnessProvider {
                    name: format!("provider-{serial}"),
                    serial,
                    drops: provider_drops.clone(),
                })
            })
        };
        assert!(status.is_ok());
        let factory = unsafe { Box::from_raw(factory) };
        let mut ep = ptr::dangling_mut();
        let invalid = unsafe { (factory.create_ep)(ptr::null_mut(), 0, &mut ep) };
        assert_eq!(invalid.status_code(), Some(NxrtStatusCode::InvalidArgument));
        assert!(ep.is_null());
        ep = ptr::dangling_mut();
        let failed = unsafe { (factory.create_ep)(factory.ctx, 0, &mut ep) };
        assert_eq!(failed.status_code(), Some(NxrtStatusCode::InternalError));
        assert!(ep.is_null(), "panic cannot publish a stale EP pointer");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        let healthy = unsafe { (factory.create_ep)(factory.ctx, 0, &mut ep) };
        assert!(healthy.is_ok());
        assert!(!ep.is_null());
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        let ep = unsafe { Box::from_raw(ep) };
        unsafe {
            (ep.release)(ep.ctx);
            (factory.release)(factory.ctx);
        }
        drop(ep);
        drop(factory);
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    }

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
