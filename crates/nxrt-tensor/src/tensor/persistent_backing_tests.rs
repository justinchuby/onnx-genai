use super::*;
use nxrt_ep_api::{EpConfig, EpError, Fence, Kernel, KernelMatch, StableInputBacking};
use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
use nxrt_ir::{DeviceType, Node, Shape};
use nxrt_memory_api::{DeviceKey, Tier};
use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager};
use std::sync::atomic::AtomicUsize;

#[derive(Default)]
struct Observations {
    deallocations: AtomicUsize,
    unregistrations: AtomicUsize,
    registration_drops: AtomicUsize,
    fail_sync: AtomicBool,
    fail_release: AtomicBool,
    fail_unregister: AtomicBool,
    fail_register: AtomicBool,
}
struct RegistrationState(Arc<Observations>);
impl Drop for RegistrationState {
    fn drop(&mut self) {
        self.0.registration_drops.fetch_add(1, Ordering::SeqCst);
    }
}
struct ObservedCpu {
    cpu: Arc<dyn ExecutionProvider>,
    observed: Arc<Observations>,
}
impl ExecutionProvider for ObservedCpu {
    fn name(&self) -> &str {
        "persistent_backing_test_cpu"
    }
    fn device_type(&self) -> DeviceType {
        self.cpu.device_type()
    }
    fn device_id(&self) -> DeviceId {
        self.cpu.device_id()
    }
    fn initialize(&mut self, config: &EpConfig) -> nxrt_ep_api::Result<()> {
        Arc::get_mut(&mut self.cpu)
            .ok_or_else(|| EpError::KernelFailed("fixture CPU initialization requires exclusive provider ownership; initialize before sharing the wrapper".into()))?
            .initialize(config)
    }
    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Arc::get_mut(&mut self.cpu)
            .ok_or_else(|| EpError::KernelFailed("fixture CPU shutdown requires exclusive provider ownership; release wrapper aliases first".into()))?
            .shutdown()
    }
    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        self.cpu.supports_op(op, opset, shapes, dtypes, layouts)
    }
    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        self.cpu.get_kernel(op, shapes, opset)
    }
    fn allocate(&self, size: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(size, alignment)
    }
    fn stable_input_backing<'a>(&self, buffer: &'a DeviceBuffer) -> Option<StableInputBacking<'a>> {
        self.cpu.stable_input_backing(buffer)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        assert!(
            !buffer.is_borrowed(),
            "final release must receive the original owner"
        );
        self.observed.deallocations.fetch_add(1, Ordering::SeqCst);
        assert_eq!(self.observed.unregistrations.load(Ordering::SeqCst), 0);
        if self.observed.fail_release.load(Ordering::SeqCst) {
            // Real manager ownership enters quarantine, with no synthetic refund.
            drop(buffer);
            return Err(EpError::KernelFailed(
                "injected structured release refusal; original owner quarantined".into(),
            ));
        }
        self.cpu.deallocate(buffer)
    }
    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.copy(src, dst, size)
    }
    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<Fence> {
        self.cpu.copy_async(src, dst, size)
    }
    fn sync(&self) -> nxrt_ep_api::Result<()> {
        if self.observed.fail_sync.load(Ordering::SeqCst) {
            Err(EpError::KernelFailed(
                "injected pending-work synchronization failure".into(),
            ))
        } else {
            self.cpu.sync()
        }
    }
    fn register_device_validation_owner(
        &self,
    ) -> nxrt_ep_api::Result<DeviceValidationRegistration> {
        if self.observed.fail_register.load(Ordering::SeqCst) {
            return Err(EpError::KernelFailed(
                "injected validation registration refusal".into(),
            ));
        }
        Ok(DeviceValidationRegistration::new(
            nxrt_ep_api::DeviceValidationOwner::new(),
            RegistrationState(self.observed.clone()),
        ))
    }
    fn unregister_device_validation_owner(
        &self,
        _: &mut DeviceValidationRegistration,
    ) -> nxrt_ep_api::Result<()> {
        self.observed.unregistrations.fetch_add(1, Ordering::SeqCst);
        if self.observed.fail_unregister.load(Ordering::SeqCst) {
            return Err(EpError::KernelFailed(
                "injected validation unregister refusal".into(),
            ));
        }
        Ok(())
    }
}
struct Fixture {
    binding: DeviceIoBinding,
    memory: CpuBufferMemory,
    manager: ProcessMemoryManager,
    books: Arc<LedgerGovernor>,
    observed: Arc<Observations>,
}
fn spec() -> DeviceBindingSpec {
    DeviceBindingSpec {
        input_name: "state".into(),
        bind_input: true,
        output_name: None,
        dtype: DataType::Uint8,
        physical_shape: vec![64],
        logical_shape: vec![64],
        expose_logical_input_shape: false,
        decode_freeze_safe_mask: false,
        fixed_physical_strides: false,
        allocation_bytes: None,
        committed_ranges: None,
    }
}
fn fixture() -> Fixture {
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        512,
        0,
    )));
    let memory = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let cpu = CpuExecutionProvider::initialized_with_resources(
        CpuMemoryResources::default()
            .with_buffer_memory(memory.clone())
            .unwrap(),
    )
    .unwrap();
    let observed = Arc::new(Observations::default());
    let binding = DeviceIoBinding::allocate(
        Arc::new(ObservedCpu {
            cpu: Arc::new(cpu),
            observed: observed.clone(),
        }),
        spec(),
    )
    .unwrap();
    Fixture {
        binding,
        memory,
        manager,
        books,
        observed,
    }
}

#[test]
fn validation_registration_failure_releases_only_its_unpublished_original_backing() {
    let Fixture {
        binding,
        memory,
        manager,
        books,
        observed,
    } = fixture();
    let identity = binding.buffer().managed_owner().unwrap().identity();
    let idle = binding.allocator.allocate(16, 64).unwrap();
    binding.allocator.deallocate(idle).unwrap();
    assert_eq!(memory.retained_bytes(), 16);
    assert_eq!(books.used(Tier::Host), 80);
    let outer = Arc::new(Observations::default());
    outer.fail_register.store(true, Ordering::SeqCst);
    // Two transparent provider layers must carry the exact marked owner to
    // the real allocator; neither layer knows the CPU cache policy.
    let forwarding = Arc::new(ObservedCpu {
        cpu: Arc::clone(&binding.allocator),
        observed: outer.clone(),
    });
    let error = DeviceIoBinding::allocate(forwarding, spec()).unwrap_err();
    assert_eq!(outer.deallocations.load(Ordering::SeqCst), 1);
    assert_eq!(observed.deallocations.load(Ordering::SeqCst), 2);
    assert!(
        error
            .to_string()
            .contains("validation registration refusal")
    );
    assert_eq!(
        memory.retained_bytes(),
        16,
        "constructor rollback must not trim unrelated idle"
    );
    assert_eq!(books.used(Tier::Host), 80);
    assert_eq!(manager.process_used(Tier::Host), 80);
    let snapshot = manager.snapshot().unwrap();
    assert_eq!(snapshot.allocations.len(), 2);
    assert!(
        snapshot
            .allocations
            .iter()
            .any(|allocation| allocation.identity == identity)
    );
    drop(binding);
    assert_eq!(
        books.used(Tier::Host),
        80,
        "normal published retirement remains funded idle"
    );
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), 80);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
}

#[test]
fn validation_registration_and_release_failure_keep_both_causes_and_exact_quarantine() {
    let Fixture {
        binding,
        memory,
        manager,
        books,
        observed,
    } = fixture();
    observed.fail_register.store(true, Ordering::SeqCst);
    observed.fail_release.store(true, Ordering::SeqCst);
    let error = DeviceIoBinding::allocate(Arc::clone(&binding.allocator), spec()).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("validation registration refusal"),
        "{message}"
    );
    assert!(message.contains("structured release refusal"), "{message}");
    assert!(
        std::error::Error::source(&error)
            .unwrap()
            .to_string()
            .contains("validation registration refusal")
    );
    assert_eq!(
        memory.retained_bytes(),
        0,
        "failed release cannot become idle reuse"
    );
    assert_eq!(books.used(Tier::Host), 128);
    assert_eq!(manager.process_used(Tier::Host), 128);
    observed.fail_release.store(false, Ordering::SeqCst);
    drop(binding);
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), 64);
    assert_eq!(books.used(Tier::Host), 64);
    let allocations = manager.snapshot().unwrap().allocations;
    assert_eq!(allocations.len(), 1);
    assert_eq!(allocations[0].charged_bytes, 64);
    assert_eq!(
        allocations[0].state,
        nxrt_memory_governor::ManagedAllocationState::Quarantined
    );
}

#[test]
fn final_native_lease_releases_original_backing_and_validation_on_another_thread() {
    let Fixture {
        mut binding,
        memory,
        manager,
        books,
        observed,
    } = fixture();
    let pointer = binding.device_ptr();
    let identity = binding.buffer().managed_owner().unwrap().identity();
    let registration = binding.validation_registration().owner();
    let native = binding.retain_input_backing().unwrap();
    assert_eq!(native.identity(), identity);
    assert_eq!(native.len(), 64);
    assert_eq!(native.device(), DeviceId::cpu());
    assert_eq!(binding.validation_registration().owner(), registration);
    for value in 0..32u8 {
        binding.write_bytes(0, &[value; 64]).unwrap();
        assert_eq!(binding.device_ptr(), pointer);
        assert_eq!(
            binding.buffer().managed_owner().unwrap().identity(),
            identity
        );
        assert_eq!(books.used(Tier::Host), 64);
    }
    let alias = native.clone();
    drop(binding);
    assert_eq!(observed.deallocations.load(Ordering::SeqCst), 0);
    assert_eq!(observed.registration_drops.load(Ordering::SeqCst), 0);
    // SAFETY: the retained Host fixture contains 64 initialized bytes.
    assert_eq!(unsafe { host_bytes(native.0.buffer()) }, &[31; 64]);
    drop(native);
    assert_eq!(books.used(Tier::Host), 64);
    std::thread::spawn(move || drop(alias)).join().unwrap();
    assert_eq!(observed.deallocations.load(Ordering::SeqCst), 1);
    assert_eq!(observed.unregistrations.load(Ordering::SeqCst), 1);
    assert_eq!(observed.registration_drops.load(Ordering::SeqCst), 1);
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn dropping_native_first_preserves_binding_access_and_mapping_changes_are_rejected() {
    let Fixture {
        mut binding,
        memory,
        manager,
        books,
        observed,
    } = fixture();
    let native = binding.retain_input_backing().unwrap();
    let identity = native.identity();
    assert!(
        binding
            .commit_range(0, 64)
            .unwrap_err()
            .to_string()
            .contains("persistent native backing")
    );
    assert!(
        binding
            .decommit_range(0, 64)
            .unwrap_err()
            .to_string()
            .contains("persistent native backing")
    );
    assert!(binding.commit_binding_ranges(&[(&binding, 0, 64)]).is_err());
    assert_eq!(
        binding
            .mapped_bytes_for_binding_ranges(&[(&binding, 0, 64)])
            .unwrap(),
        64
    );
    assert_eq!(binding.committed_bytes(), 64);
    drop(native);
    binding.write_bytes(0, &[9; 64]).unwrap();
    let again = binding.retain_input_backing().unwrap();
    assert_eq!(again.identity(), identity);
    drop(again);
    assert_eq!(observed.deallocations.load(Ordering::SeqCst), 0);
    drop(binding);
    assert_eq!(observed.deallocations.load(Ordering::SeqCst), 1);
    assert_eq!(observed.registration_drops.load(Ordering::SeqCst), 1);
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn failed_binding_cleanup_keeps_original_charge_and_quarantines_at_final_release() {
    let Fixture {
        mut binding,
        memory: _,
        manager,
        books,
        observed,
    } = fixture();
    let native = binding.retain_input_backing().unwrap();
    let identity = native.identity();
    observed.fail_sync.store(true, Ordering::SeqCst);
    drop(binding);
    assert_eq!(books.used(Tier::Host), 64);
    assert_eq!(observed.registration_drops.load(Ordering::SeqCst), 0);
    assert_eq!(native.identity(), identity);
    drop(native);
    assert_eq!(observed.deallocations.load(Ordering::SeqCst), 0);
    assert_eq!(observed.registration_drops.load(Ordering::SeqCst), 1);
    assert_eq!(books.used(Tier::Host), 64);
    assert_eq!(manager.process_used(Tier::Host), 64);
    assert!(
        manager
            .snapshot()
            .unwrap()
            .allocations
            .iter()
            .any(|allocation| allocation.identity == identity
                && allocation.state == nxrt_memory_governor::ManagedAllocationState::Quarantined)
    );
}

#[test]
fn structured_release_refusal_keeps_the_actual_managed_allocation_quarantined() {
    let Fixture {
        mut binding,
        memory: _,
        manager,
        books,
        observed,
    } = fixture();
    let native = binding.retain_input_backing().unwrap();
    let identity = native.identity();
    drop(binding);
    observed.fail_release.store(true, Ordering::SeqCst);
    drop(native);
    assert_eq!(observed.deallocations.load(Ordering::SeqCst), 1);
    assert_eq!(observed.registration_drops.load(Ordering::SeqCst), 1);
    assert_eq!(books.used(Tier::Host), 64);
    assert_eq!(manager.process_used(Tier::Host), 64);
    assert!(
        manager
            .snapshot()
            .unwrap()
            .allocations
            .iter()
            .any(|allocation| allocation.identity == identity
                && allocation.state == nxrt_memory_governor::ManagedAllocationState::Quarantined)
    );
}

#[test]
fn unregister_refusal_retains_validation_state_and_provider_context() {
    let Fixture {
        mut binding,
        memory,
        manager,
        books,
        observed,
    } = fixture();
    let provider = Arc::downgrade(&binding.allocator);
    let native = binding.retain_input_backing().unwrap();
    drop(binding);
    observed.fail_unregister.store(true, Ordering::SeqCst);
    drop(native);
    assert_eq!(observed.deallocations.load(Ordering::SeqCst), 1);
    assert_eq!(observed.unregistrations.load(Ordering::SeqCst), 1);
    assert_eq!(observed.registration_drops.load(Ordering::SeqCst), 0);
    assert!(
        provider.upgrade().is_some(),
        "unproven unregister must keep its code/context alive"
    );
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn borrowed_views_follow_permutation_without_cloning_until_native_retain() {
    let Fixture {
        mut binding,
        memory,
        manager,
        books,
        observed,
    } = fixture();
    binding.write_bytes(0, &[6; 64]).unwrap();
    let registration = binding.retain_input_backing().unwrap();
    let identity = registration.identity();
    let strong = Arc::strong_count(&registration.0);
    let native = {
        let owner = binding.borrowed_input_backing().unwrap();
        let ordinary = nxrt_ep_api::TensorView::new(
            nxrt_ep_api::DevicePtr(binding.device_ptr()),
            DataType::Uint8,
            &[64],
            &[1],
            DeviceId::cpu(),
        );
        let retained = ordinary.with_retained_backing(Some(owner));
        let permuted = [ordinary, retained, retained];
        assert!(permuted[0].retained_backing().is_none());
        assert_eq!(permuted[1].retained_backing().unwrap().identity(), identity);
        assert_eq!(permuted[2].retained_backing().unwrap().identity(), identity);
        assert_eq!(
            Arc::strong_count(&registration.0),
            strong,
            "view copies only borrow"
        );
        // SAFETY: the Host fixture initialized this entire binding.
        let host = crate::HostTensorRef::new(DataType::Uint8, &[64], unsafe {
            host_bytes(binding.buffer())
        })
        .unwrap()
        .with_retained_backing(retained.retained_backing().unwrap())
        .unwrap();
        assert_eq!(host.retained_backing().unwrap().identity(), identity);
        // This tests genuine borrowed metadata transport. C export must still
        // validate each current view before granting an owned native lease.
        assert_eq!(Arc::strong_count(&registration.0), strong);
        retained.retained_backing().unwrap().retain()
    };
    assert_eq!(Arc::strong_count(&registration.0), strong + 1);
    drop(registration);
    drop(binding);
    assert_eq!(observed.deallocations.load(Ordering::SeqCst), 0);
    assert_eq!(native.identity(), identity);
    drop(native);
    assert_eq!(observed.deallocations.load(Ordering::SeqCst), 1);
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn completion_invalidation_is_shared_permanent_and_refuses_safe_access() {
    let Fixture {
        mut binding,
        memory,
        manager,
        books,
        observed,
    } = fixture();
    let owner = binding.retain_input_backing().unwrap();
    let clone = owner.clone();
    let identity = owner.identity();
    let geometry = (
        binding.allocation_bytes(),
        binding.allocation_alignment(),
        binding.device(),
    );
    assert!(owner.completion_is_valid());
    clone.invalidate_completion();
    assert!(!owner.completion_is_valid());
    assert_eq!(clone.identity(), identity);
    let assert_quarantined = |error: TensorError| {
        let message = error.to_string();
        assert!(message.contains("quarantined"), "{message}");
        assert!(message.contains("replacement binding"), "{message}");
    };
    assert_quarantined(binding.write_bytes(0, &[1]).unwrap_err());
    assert_quarantined(binding.read_bytes().unwrap_err());
    assert_quarantined(binding.read_bytes_into(&mut [0]).unwrap_err());
    assert_quarantined(binding.retain_input_backing().unwrap_err());
    assert_eq!(
        (
            binding.allocation_bytes(),
            binding.allocation_alignment(),
            binding.device(),
        ),
        geometry
    );
    let mut scratch = binding.allocator.allocate(16, 64).unwrap();
    assert_quarantined(binding.snapshot_device_into(&mut scratch, 1).unwrap_err());
    assert_quarantined(binding.restore_device_from(&scratch, 1).unwrap_err());
    binding.allocator.deallocate(scratch).unwrap();
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 64);
    drop(binding);
    drop(clone);
    drop(owner);
    assert_eq!(
        books.used(Tier::Host),
        64,
        "unproven completion must not refund the original grant"
    );
    assert_eq!(manager.process_used(Tier::Host), 64);
    assert_eq!(
        observed.deallocations.load(Ordering::SeqCst),
        1,
        "only unrelated scratch was deallocated"
    );
}

fn retained_cache_allocator(memory: &CpuBufferMemory) -> HostTensorAllocator {
    let cpu = CpuExecutionProvider::initialized_with_resources(
        CpuMemoryResources::default()
            .with_buffer_memory(memory.clone())
            .unwrap(),
    )
    .unwrap();
    HostTensorAllocator::new(Arc::new(cpu)).unwrap()
}

#[test]
fn quarantined_host_cache_rejects_fallible_clone_copy_and_sync() {
    let fixture = fixture();
    let allocator = retained_cache_allocator(&fixture.memory);
    let bytes = [17; 64];
    let source = Tensor::from_raw(DataType::Uint8, vec![64], &bytes).unwrap();
    let mut state = allocator.prepare_retained_host_cache(source, 64).unwrap();
    assert_eq!(state.try_clone().unwrap().as_bytes(), &bytes);
    assert_eq!(allocator.copy_tensor(&state).unwrap().as_bytes(), &bytes);
    state.sync().unwrap();

    state.retained_host_owner().unwrap().invalidate_completion();
    let assert_quarantined = |message: String| {
        assert!(
            message.contains("quarantined") && message.contains("fresh provider and cache"),
            "{message}"
        );
    };
    assert_quarantined(state.try_clone().unwrap_err().to_string());
    assert_quarantined(allocator.copy_tensor(&state).unwrap_err().to_string());
    assert_quarantined(state.sync().unwrap_err().to_string());
    assert_quarantined(
        crate::input::RunInput::raw_bytes(&&state)
            .unwrap_err()
            .to_string(),
    );
    assert_quarantined(state.try_as_host_bytes().unwrap_err().to_string());
    assert_quarantined(state.unique_host_bytes_mut().unwrap_err().to_string());
    assert_quarantined(state.into_owned_host_contiguous().unwrap_err().to_string());
}

#[test]
fn host_tensor_ref_preserves_only_certified_original_backing() {
    let fixture = fixture();
    let allocator = retained_cache_allocator(&fixture.memory);
    let bytes = [17; 64];
    let source = Tensor::from_raw(DataType::Uint8, vec![64], &bytes).unwrap();
    assert!(source.borrow_host().unwrap().retained_backing().is_none());

    let state = allocator.prepare_retained_host_cache(source, 64).unwrap();
    let owner = state.retained_host_owner().unwrap();
    let strong = Arc::strong_count(&owner.0);
    let loan = state.borrow_host().unwrap();
    assert_eq!(loan.as_bytes().as_ptr(), state.as_bytes().as_ptr());
    assert_eq!(
        loan.retained_backing().unwrap().identity(),
        owner.identity()
    );
    assert_eq!(Arc::strong_count(&owner.0), strong);
    let ordinary = crate::HostTensorRef::new(state.dtype, &state.shape, loan.as_bytes()).unwrap();
    assert!(ordinary.retained_backing().is_none());
    let unrelated = [3u8; 64];
    let error = crate::HostTensorRef::new(state.dtype, &state.shape, &unrelated)
        .unwrap()
        .with_retained_backing(owner)
        .unwrap_err();
    assert!(error.to_string().contains("does not cover"), "{error}");

    let alternate = owner.clone();
    let error = loan.with_retained_backing(&alternate).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("already has a retained allocation"),
        "{error}"
    );
    owner.invalidate_completion();
    assert!(
        loan.try_as_bytes()
            .unwrap_err()
            .to_string()
            .contains("quarantined")
    );
    assert!(
        state
            .borrow_host()
            .unwrap_err()
            .to_string()
            .contains("quarantined")
    );
}

#[test]
fn retained_host_cache_requires_an_independent_copy_before_sequence_conversion() {
    let fixture = fixture();
    let allocator = retained_cache_allocator(&fixture.memory);
    let bytes = [17; 64];
    let cache = || {
        let source = Tensor::from_raw(DataType::Uint8, vec![64], &bytes).unwrap();
        allocator.prepare_retained_host_cache(source, 64).unwrap()
    };
    let state = cache();
    assert!(state.retained_host_owner().is_some());
    let independent = allocator.copy_tensor(&state).unwrap();
    let error = crate::sequence::SeqTensor::new(state)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("HostTensorAllocator::copy_tensor"),
        "{error}"
    );
    let sequence_element = crate::sequence::SeqTensor::new(independent).unwrap();
    assert_eq!(sequence_element.as_bytes().unwrap(), &bytes);

    let state = cache();
    state.retained_host_owner().unwrap().invalidate_completion();
    let error = crate::sequence::SeqTensor::new(state)
        .unwrap_err()
        .to_string();
    assert!(error.contains("quarantined"), "{error}");
}

#[test]
fn device_producers_reject_quarantined_destination_before_dispatch() {
    let Fixture {
        mut binding,
        memory,
        manager,
        books,
        ..
    } = fixture();
    let owner = binding.retain_input_backing().unwrap();
    owner.invalidate_completion();
    let mut producer_spec = spec();
    producer_spec.input_name = "producer".into();
    producer_spec.dtype = DataType::Uint32;
    producer_spec.physical_shape = vec![16];
    producer_spec.logical_shape = vec![16];
    let producer =
        DeviceIoBinding::allocate(Arc::clone(&binding.allocator), producer_spec).unwrap();
    let assert_quarantined = |error: TensorError| {
        assert!(error.to_string().contains("quarantined"), "{error}");
    };
    assert_quarantined(producer.device_argmax(1, 1, &mut binding).unwrap_err());
    assert_quarantined(
        producer
            .device_token_writer(&binding, None, &producer, &producer, 1, 0, 1, 0)
            .unwrap_err(),
    );
    assert_quarantined(
        producer
            .device_token_writer(&producer, Some(&binding), &producer, &producer, 1, 0, 1, 0)
            .unwrap_err(),
    );
    assert_quarantined(
        producer
            .device_token_writer(&producer, None, &binding, &producer, 1, 0, 1, 0)
            .unwrap_err(),
    );
    assert_quarantined(
        producer
            .device_token_writer(&producer, None, &producer, &binding, 1, 0, 1, 0)
            .unwrap_err(),
    );
    drop(producer);
    drop(binding);
    drop(owner);
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 64);
    assert_eq!(manager.process_used(Tier::Host), 64);
}
