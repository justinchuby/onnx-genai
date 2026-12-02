use super::*;
use onnx_runtime_ep_api::{EpConfig, EpError, Fence, Kernel, KernelMatch, StableInputBacking};
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
use onnx_runtime_ir::{DeviceType, Node, Shape};
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{
    LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};
use std::sync::atomic::AtomicUsize;

#[derive(Default)]
struct Observations {
    deallocations: AtomicUsize,
    unregistrations: AtomicUsize,
    registration_drops: AtomicUsize,
    fail_sync: AtomicBool,
    fail_release: AtomicBool,
    fail_unregister: AtomicBool,
}
struct RegistrationState(Arc<Observations>);
impl Drop for RegistrationState {
    fn drop(&mut self) {
        self.0.registration_drops.fetch_add(1, Ordering::SeqCst);
    }
}
struct ObservedCpu {
    cpu: CpuExecutionProvider,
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
    fn initialize(&mut self, config: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.initialize(config)
    }
    fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.shutdown()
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
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        self.cpu.get_kernel(op, shapes, opset)
    }
    fn allocate(&self, size: usize, alignment: usize) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(size, alignment)
    }
    fn stable_input_backing<'a>(&self, buffer: &'a DeviceBuffer) -> Option<StableInputBacking<'a>> {
        self.cpu.stable_input_backing(buffer)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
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
    ) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.copy(src, dst, size)
    }
    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> onnx_runtime_ep_api::Result<Fence> {
        self.cpu.copy_async(src, dst, size)
    }
    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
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
    ) -> onnx_runtime_ep_api::Result<DeviceValidationRegistration> {
        Ok(DeviceValidationRegistration::new(
            onnx_runtime_ep_api::DeviceValidationOwner::new(),
            RegistrationState(self.observed.clone()),
        ))
    }
    fn unregister_device_validation_owner(
        &self,
        _: &mut DeviceValidationRegistration,
    ) -> onnx_runtime_ep_api::Result<()> {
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
            cpu,
            observed: observed.clone(),
        }),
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
        },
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
    assert_eq!(host_bytes(native.0.buffer()), &[31; 64]);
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
                && allocation.state
                    == onnx_runtime_memory_governor::ManagedAllocationState::Quarantined)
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
                && allocation.state
                    == onnx_runtime_memory_governor::ManagedAllocationState::Quarantined)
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
        let ordinary = onnx_runtime_ep_api::TensorView::new(
            onnx_runtime_ep_api::DevicePtr(binding.device_ptr()),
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
        let host = crate::HostTensorRef::new(DataType::Uint8, &[64], host_bytes(binding.buffer()))
            .unwrap()
            .with_retained_backing(retained.retained_backing());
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
