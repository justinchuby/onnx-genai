use super::*;
use crate::{DevicePtr, error::EpError};
use onnx_runtime_ir::DataType;
use onnx_runtime_memory_api::{
    AllocationIdentity, DeviceKey, HostAllocator, MemoryError, MemoryRole, Tier,
};
use onnx_runtime_memory_governor::{
    AllocationPublication, AllocationRequest, HolderId, LeaseLedger, LedgerGovernor,
    ManagedAllocation, MemoryAuthorityId, MemoryGovernor, MemoryLease, ProcessMemoryManager,
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

struct Books {
    inner: LedgerGovernor,
    reserves: AtomicUsize,
}
impl MemoryGovernor for Books {
    fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
        self.inner.authority_id(tier)
    }
    fn reserve(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<MemoryLease, MemoryError> {
        self.reserves.fetch_add(1, Ordering::SeqCst);
        self.inner.reserve(tier, bytes, role, holder)
    }
    fn available(&self, tier: Tier) -> u64 {
        self.inner.available(tier)
    }
    fn used(&self, tier: Tier) -> u64 {
        self.inner.used(tier)
    }
}
struct Allocation {
    owner: Option<ManagedAllocation>,
    completion_valid: AtomicBool,
}
impl std::fmt::Debug for Allocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Allocation")
            .field(
                "identity",
                &self.owner.as_ref().map(ManagedAllocation::identity),
            )
            .finish()
    }
}
impl Drop for Allocation {
    fn drop(&mut self) {
        if !self.completion_valid.load(Ordering::Acquire) {
            drop(self.owner.take());
            return;
        }
        assert!(
            self.owner
                .take()
                .unwrap()
                .release_now()
                .unwrap()
                .is_complete()
        );
    }
}
#[derive(Clone, Debug)]
struct Backing(Arc<Allocation>);
// SAFETY: fixture owns a real manager-funded immutable HostAllocator allocation;
// Arc keeps its exact allocation, registry and original charges until structured
// final release. Descriptor queries borrow and retain only clones that same Arc.
unsafe impl RetainedInputBacking for Backing {
    fn identity(&self) -> AllocationIdentity {
        self.0.owner.as_ref().unwrap().identity()
    }
    fn device(&self) -> DeviceId {
        DeviceId::cpu()
    }
    fn base(&self) -> DevicePtr {
        DevicePtr(self.0.owner.as_ref().unwrap().as_ptr().as_ptr().cast())
    }
    fn len(&self) -> usize {
        self.0.owner.as_ref().unwrap().len()
    }
    fn completion_is_valid(&self) -> bool {
        self.0.completion_valid.load(Ordering::Acquire)
    }
    fn invalidate_completion(&self) {
        self.0.completion_valid.store(false, Ordering::Release);
    }
    fn retain(&self) -> Box<dyn RetainedInputBacking> {
        Box::new(self.clone())
    }
}
fn fixture() -> (Backing, Arc<Books>, ProcessMemoryManager) {
    let manager = ProcessMemoryManager::new().unwrap();
    let context = manager
        .register_provider_context(DeviceKey::HOST, "input ABI allocator", Arc::new(()))
        .unwrap();
    let books = Arc::new(Books {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 1024, 0)),
        reserves: AtomicUsize::new(0),
    });
    let authority = manager
        .register_authority(
            DeviceKey::HOST,
            "input ABI original funding",
            Arc::new(()),
            books.clone(),
        )
        .unwrap();
    let holder = manager
        .register_holder(&authority, "original persistent input", None)
        .unwrap();
    let mechanism = manager
        .register_allocator(
            &context,
            &authority,
            "stable host input",
            Arc::new(HostAllocator),
        )
        .unwrap();
    let allocation = manager
        .bind_registered(&mechanism)
        .unwrap()
        .allocate(
            AllocationRequest::managed(
                64,
                16,
                Tier::Host,
                MemoryRole::Workspace { step_scoped: false },
                holder,
                64,
            ),
            AllocationPublication::exclusive(64, 64, 64),
        )
        .unwrap();
    // SAFETY: the exclusive fresh Host allocation has exactly 64 writable bytes.
    unsafe {
        allocation.as_ptr().as_ptr().write_bytes(17, 64);
    }
    (
        Backing(Arc::new(Allocation {
            owner: Some(allocation),
            completion_valid: AtomicBool::new(true),
        })),
        books,
        manager,
    )
}
fn view<'a>(
    backing: &'a Backing,
    dtype: DataType,
    shape: &'a [usize],
    strides: &'a [i64],
    offset: usize,
) -> TensorView<'a> {
    TensorView::new(backing.base(), dtype, shape, strides, DeviceId::cpu())
        .with_byte_offset(offset)
        .with_retained_backing(Some(backing))
}
fn check(status: ort::OrtStatusPtr) {
    super::super::host::check_status(
        std::path::Path::new("input backing ABI fixture"),
        "callback",
        status,
    )
    .unwrap();
}
fn message(status: ort::OrtStatusPtr) -> String {
    assert!(!status.is_null());
    match super::super::host::check_status(
        std::path::Path::new("input backing ABI fixture"),
        "callback",
        status,
    )
    .unwrap_err()
    {
        EpError::EpLoadFailed { reason, .. } => reason,
        other => other.to_string(),
    }
}
#[test]
fn checked_current_geometry_handles_signed_strides_and_packed_bytes() {
    let (backing, _, _) = fixture();
    for (dtype, shape, strides, origin, expected) in [
        (DataType::Uint8, vec![4], vec![-1], 3, (0, 4)),
        (DataType::Float32, vec![2, 3], vec![8, 1], 4, (4, 44)),
        (DataType::Uint4, vec![3], vec![1], 62, (62, 2)),
        (DataType::Uint4, vec![3], vec![-1], 1, (0, 2)),
        (DataType::Uint8, vec![2, 3], vec![0, 1], 2, (2, 3)),
        (
            DataType::Uint8,
            vec![0, usize::MAX],
            vec![i64::MAX; 2],
            64,
            (64, 0),
        ),
        (DataType::Uint8, vec![], vec![], 63, (63, 1)),
    ] {
        let input = view(&backing, dtype, &shape, &strides, origin);
        let checked = checked_input(&input).unwrap().unwrap();
        assert_eq!(
            (checked.info.range_offset, checked.info.range_bytes),
            expected
        );
        assert_eq!(checked.info.origin_offset, origin as u64);
    }
}
#[test]
fn changed_public_descriptor_is_rechecked_before_native_export() {
    let (backing, books, _) = fixture();
    let original = view(&backing, DataType::Uint8, &[4], &[1], 0);
    let mut invalid = original;
    invalid.data = DevicePtr((backing.base().0 as *const u8).wrapping_sub(1).cast());
    assert!(
        checked_input(&invalid)
            .err()
            .unwrap()
            .contains("outside retained allocation")
    );
    invalid = original;
    invalid.byte_offset = usize::MAX;
    assert!(checked_input(&invalid).is_err());
    invalid = original;
    invalid.device = DeviceId::cuda(0);
    assert!(
        checked_input(&invalid)
            .err()
            .unwrap()
            .contains("differs from retained allocation device")
    );
    invalid = original;
    invalid.strides = &[-1];
    assert!(
        checked_input(&invalid)
            .err()
            .unwrap()
            .contains("outside retained allocation")
    );
    invalid = original;
    invalid.shape = &[65];
    assert!(checked_input(&invalid).is_err());
    invalid = original;
    invalid.dtype = DataType::Undefined;
    assert!(checked_input(&invalid).is_err());
    invalid = original;
    invalid.shape = &[1, 4];
    assert!(checked_input(&invalid).is_err());
    invalid = original;
    invalid.dtype = DataType::Uint4;
    invalid.shape = &[3];
    invalid.byte_offset = 63;
    assert!(checked_input(&invalid).is_err());
    let huge = view(&backing, DataType::Uint8, &[usize::MAX], &[i64::MAX], 0);
    assert!(checked_input(&huge).is_err());
    assert_eq!(Arc::strong_count(&backing.0), 1);
    assert_eq!(books.reserves.load(Ordering::SeqCst), 1);
}
#[test]
#[cfg_attr(
    miri,
    ignore = "requires native dynamic loader; native ABI tests exercise code residency"
)]
fn c_owner_survives_context_and_caller_drop_and_releases_on_another_thread() {
    let (backing, books, manager) = fixture();
    let inputs = [view(&backing, DataType::Uint8, &[4], &[1], 3)];
    let mut context = HostKernelContext::new(&inputs, &mut []).unwrap();
    let image = super::super::code::NativeCodeImage::current_process();
    context.native_code = Some(&image);
    let raw = (&context as *const HostKernelContext).cast();
    let mut table = ptr::null();
    let mut retained = ptr::null_mut();
    // SAFETY: fixture supplies live context, typed owners and initialized ABI outputs.
    unsafe {
        check((super::super::host::ort_api()
            .as_ref()
            .unwrap()
            .GetExecutionProviderApi
            .unwrap())(
            c"nxrt.input_backing".as_ptr(),
            API_VERSION,
            &mut table,
        ));
        let api = &*table.cast::<NxrtInputBackingApi>();
        assert_eq!(api.version, API_VERSION);
        assert_eq!(api.struct_size as usize, size_of::<NxrtInputBackingApi>());
        for _ in 0..64 {
            let mut info = empty_info();
            check((api.context_input_info)(raw, 0, &mut info));
            assert_eq!((info.origin_offset, info.range_bytes), (3, 4));
        }
        assert_eq!(Arc::strong_count(&backing.0), 1);
        check((api.retain_context_input)(raw, 0, &mut retained));
        assert_eq!(Arc::strong_count(&backing.0), 2);
        for _ in 0..64 {
            let mut same = 0;
            check((api.same_context_input)(raw, 0, retained, &mut same));
            assert_eq!(same, 1);
        }
    }
    assert_eq!(books.reserves.load(Ordering::SeqCst), 1);
    drop(context);
    drop(backing);
    assert_eq!(books.used(Tier::Host), 64);
    assert_eq!(manager.process_used(Tier::Host), 64);
    let retained = retained as usize;
    std::thread::spawn(move || {
        let retained = retained as *mut NxrtOwnedInputBacking;
        let mut info = empty_info();
        // SAFETY: this thread receives the unique still-live handle and releases it once.
        unsafe {
            check((API.owned_info)(retained, &mut info));
            assert_eq!(*info.base.cast::<u8>().add(info.origin_offset as usize), 17);
            check((API.release)(retained));
            check((API.release)(ptr::null_mut()));
        }
    })
    .join()
    .unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}
#[test]
#[cfg_attr(
    miri,
    ignore = "requires native dynamic loader; native ABI tests exercise code residency"
)]
fn equality_checks_original_owner_and_missing_or_invalid_inputs_fail_closed() {
    let (first, books, _) = fixture();
    let (second, _, _) = fixture();
    let inputs = [
        view(&first, DataType::Uint8, &[4], &[1], 0),
        view(&first, DataType::Uint8, &[2], &[1], 2),
        view(&second, DataType::Uint8, &[4], &[1], 0),
        view(&first, DataType::Uint8, &[4], &[1], 0).with_retained_backing(None),
    ];
    let mut context = HostKernelContext::new(&inputs, &mut []).unwrap();
    let raw = (&context as *const HostKernelContext).cast();
    let mut retained = std::ptr::NonNull::<NxrtOwnedInputBacking>::dangling().as_ptr();
    // SAFETY: all handles and contexts are live; deliberately short output points
    // to its readable size prefix only, which must be checked before any write.
    unsafe {
        assert!(
            message((API.retain_context_input)(raw, 0, &mut retained))
                .contains("caller code owner")
        );
        assert!(retained.is_null());
        let image = super::super::code::NativeCodeImage::current_process();
        context.native_code = Some(&image);
        let raw = (&context as *const HostKernelContext).cast();
        check((API.retain_context_input)(raw, 0, &mut retained));
        let mut same = 9;
        for (index, expected) in [(1, 1), (2, 0), (3, 0)] {
            check((API.same_context_input)(raw, index, retained, &mut same));
            assert_eq!(same, expected);
        }
        let mut info = empty_info();
        check((API.context_input_info)(raw, 3, &mut info));
        assert_eq!(info.present, 0);
        check((API.invalidate_context_input)(raw, 3));
        let mut missing = std::ptr::NonNull::<NxrtOwnedInputBacking>::dangling().as_ptr();
        assert!(
            message((API.retain_context_input)(raw, 3, &mut missing))
                .contains("no registered stable backing owner")
        );
        assert!(missing.is_null());
        assert!(message((API.context_input_info)(raw, 99, &mut info)).contains("input index 99"));
        assert_eq!(info.present, 0);
        let mut short = 0u32;
        assert!(
            message((API.context_input_info)(
                raw,
                0,
                (&mut short as *mut u32).cast()
            ))
            .contains("struct_size")
        );
        assert_eq!(short, 0);
        assert!(
            message((API.context_input_info)(ptr::null(), 0, &mut info))
                .contains("context is null")
        );
        check((API.release)(retained));
        assert_eq!(Arc::strong_count(&first.0), 1);
        let invalid = [view(&first, DataType::Uint8, &[65], &[1], 0)];
        let mut invalid_context = HostKernelContext::new(&invalid, &mut []).unwrap();
        invalid_context.native_code = Some(&image);
        let invalid_raw = (&invalid_context as *const HostKernelContext).cast();
        let mut rejected = std::ptr::NonNull::<NxrtOwnedInputBacking>::dangling().as_ptr();
        assert!(
            message((API.retain_context_input)(invalid_raw, 0, &mut rejected))
                .contains("outside retained allocation")
        );
        assert!(rejected.is_null());
        assert_eq!(Arc::strong_count(&first.0), 1);
    }
    assert_eq!(books.reserves.load(Ordering::SeqCst), 1);
}

#[test]
fn input_lifetime_namespace_rejects_unknown_versions_without_affecting_resources() {
    // SAFETY: all names and output pointers are live; negotiation clears output
    // before reporting unsupported names/versions and never reads a context.
    unsafe {
        for (name, version) in [
            (c"nxrt.input_backing", API_VERSION + 1),
            (c"nxrt.input_backing", API_VERSION - 1),
            (c"nxrt.unknown", 1),
        ] {
            let mut table = std::ptr::NonNull::<c_void>::dangling()
                .as_ptr()
                .cast_const();
            assert!(
                message(super::super::resources::get_api(
                    name.as_ptr(),
                    version,
                    &mut table
                ))
                .contains("unsupported provider/version")
            );
            assert!(table.is_null());
        }
        let mut discovered = ptr::null();
        check(super::super::resources::get_api(
            c"nxrt.input_backing".as_ptr(),
            0,
            &mut discovered,
        ));
        assert_eq!(
            (*discovered.cast::<NxrtInputBackingApi>()).version,
            API_VERSION
        );
        check(super::super::resources::get_api(
            c"nxrt".as_ptr(),
            0,
            &mut discovered,
        ));
        assert_eq!(
            (*discovered.cast::<super::super::resources::NxrtResourceApi>()).version,
            super::super::resources::RESOURCE_API_VERSION
        );
        let mut table = ptr::null();
        check(super::super::resources::get_api(
            c"nxrt".as_ptr(),
            super::super::resources::RESOURCE_API_VERSION,
            &mut table,
        ));
        assert_eq!(
            (*table.cast::<super::super::resources::NxrtResourceApi>()).version,
            super::super::resources::RESOURCE_API_VERSION
        );
    }
}

#[test]
#[cfg_attr(miri, ignore = "requires native callback code residency")]
fn invalidation_targets_original_owner_even_when_current_geometry_is_invalid() {
    let (backing, books, manager) = fixture();
    let inputs = [view(&backing, DataType::Uint8, &[4], &[1], 0)];
    let mut context = HostKernelContext::new(&inputs, &mut []).unwrap();
    let image = super::super::code::NativeCodeImage::current_process();
    context.native_code = Some(&image);
    let raw = (&context as *const HostKernelContext).cast();
    let mut retained = ptr::null_mut();
    // SAFETY: all ABI arguments refer to this fixture's live typed owners.
    unsafe {
        check(retain_context_input(raw, 0, &mut retained));
    }
    drop(context);
    let mut invalid = inputs[0];
    invalid.shape = &[65];
    let broken = [invalid];
    let context = HostKernelContext::new(&broken, &mut []).unwrap();
    let raw = (&context as *const HostKernelContext).cast();
    unsafe {
        check(invalidate_context_input(raw, 0));
        check(invalidate_context_input(raw, 0));
        let mut info = empty_info();
        assert!(message(context_input_info(raw, 0, &mut info)).contains("quarantined"));
        assert_eq!(info.present, 0);
        assert!(message(owned_info(retained, &mut info)).contains("quarantined"));
        let mut same = 1;
        assert!(message(same_context_input(raw, 0, retained, &mut same)).contains("quarantined"));
        assert_eq!(same, 0);
        let mut rejected = ptr::null_mut();
        assert!(message(retain_context_input(raw, 0, &mut rejected)).contains("quarantined"));
        assert!(rejected.is_null());
        assert!(message(invalidate_context_input(raw, 1)).contains("input index 1"));
        let (other, _, _) = fixture();
        for current in [
            view(&other, DataType::Uint8, &[4], &[1], 0),
            view(&other, DataType::Uint8, &[4], &[1], 0).with_retained_backing(None),
        ] {
            let inputs = [current];
            let next = HostKernelContext::new(&inputs, &mut []).unwrap();
            let raw = (&next as *const HostKernelContext).cast();
            let mut same = 1;
            assert!(
                message(same_context_input(raw, 0, retained, &mut same)).contains("quarantined")
            );
            assert_eq!(
                same, 0,
                "a poisoned cached owner cannot become an ordinary miss"
            );
        }
        check(release(retained));
    }
    assert!(!backing.completion_is_valid());
    assert_eq!(books.reserves.load(Ordering::SeqCst), 1);
    drop(context);
    drop(backing);
    assert_eq!(books.used(Tier::Host), 64);
    assert_eq!(manager.process_used(Tier::Host), 64);
}
