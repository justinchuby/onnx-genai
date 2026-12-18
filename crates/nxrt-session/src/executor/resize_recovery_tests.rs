//! Real CPU kernels with test-only manager-backed ordinary buffer allocation.
//! This does not enable a production CPU allocator or change Native KV policy.
use super::*;
use nxrt_ep_api::{BoundBufferOwnership, EpConfig, Fence};
use nxrt_memory_api::{DeviceKey, HostAllocator, MemoryRole, Tier};
use nxrt_memory_governor::{
    AllocationPublication, AllocationRequest, LeaseLedger, LedgerGovernor, ManagedAllocation,
    MemoryGovernor, ProcessMemoryManager, RegisteredMemoryHolder, ScopedMemoryBinding,
};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, AtomicUsize},
};

struct ManagedCpu {
    cpu: CpuExecutionProvider,
    binding: ScopedMemoryBinding,
    holder: RegisteredMemoryHolder,
    manager: ProcessMemoryManager,
    books: Arc<LedgerGovernor>,
    allocations: AtomicUsize,
    releases: AtomicUsize,
    fail_release_once: AtomicBool,
    retained: Mutex<Vec<ManagedAllocation>>,
}
impl ManagedCpu {
    fn new(limit: u64) -> Arc<Self> {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            limit,
            0,
        )));
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "resize test Host",
                Arc::new(()),
                books.clone(),
            )
            .unwrap();
        let context = manager
            .register_provider_context(DeviceKey::HOST, "resize test CPU", Arc::new(()))
            .unwrap();
        let mechanism = manager
            .register_allocator(
                &context,
                &authority,
                "uncached resize test Host",
                Arc::new(HostAllocator),
            )
            .unwrap();
        let binding = manager.bind_registered(&mechanism).unwrap();
        let holder = manager
            .register_holder(&authority, "resize test ordinary buffers", None)
            .unwrap();
        Arc::new(Self {
            cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
            binding,
            holder,
            manager,
            books,
            allocations: AtomicUsize::new(0),
            releases: AtomicUsize::new(0),
            fail_release_once: AtomicBool::new(false),
            retained: Mutex::new(Vec::new()),
        })
    }
    fn settle(&self, owner: ManagedAllocation) -> nxrt_ep_api::Result<()> {
        let outcome = owner.release_now().map_err(|source| EpError::Backend {
            operation: "release real managed resize buffer",
            source: Box::new(source),
        })?;
        if !outcome.is_complete() {
            return Err(EpError::KernelFailed(format!(
                "resize buffer release retained funded ownership: {outcome:?}"
            )));
        }
        self.releases.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn release_retained(&self) {
        for owner in self.retained.lock().unwrap().drain(..) {
            self.settle(owner).unwrap();
        }
    }
    fn used(&self) -> u64 {
        let used = self.books.used(Tier::Host);
        assert_eq!(self.manager.process_used(Tier::Host), used);
        used
    }
}
impl ExecutionProvider for ManagedCpu {
    fn name(&self) -> &str {
        "managed_resize_test_cpu"
    }
    fn device_type(&self) -> DeviceType {
        self.cpu.device_type()
    }
    fn device_id(&self) -> nxrt_ir::DeviceId {
        self.cpu.device_id()
    }
    fn initialize(&mut self, config: &EpConfig) -> nxrt_ep_api::Result<()> {
        self.cpu.initialize(config)
    }
    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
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
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        self.cpu.get_kernel(op, shapes, opset)
    }
    fn allocate(&self, size: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        let bytes = u64::try_from(size).unwrap();
        let owner = self
            .binding
            .allocate(
                AllocationRequest::managed(
                    size,
                    alignment,
                    Tier::Host,
                    MemoryRole::Activation,
                    self.holder.clone(),
                    bytes,
                ),
                AllocationPublication::exclusive(bytes, bytes, bytes),
            )
            .map_err(|source| EpError::Backend {
                operation: "allocate real managed resize buffer",
                source: Box::new(source),
            })?;
        self.allocations.fetch_add(1, Ordering::Relaxed);
        Ok(DeviceBuffer::from_managed_allocation(
            Box::new(owner),
            self.device_id(),
        ))
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        if buffer.is_borrowed() {
            return Ok(());
        }
        let BoundBufferOwnership::Managed(owner) = buffer
            .into_bound_ownership()
            .expect("test provider issues manager-owned buffers")
        else {
            panic!("test provider never issues bare bound allocations");
        };
        if self.fail_release_once.swap(false, Ordering::Relaxed) {
            // Inject only an unchanged release refusal. The complete real
            // manager owner stays retained and funded; no fake refund/free.
            self.retained.lock().unwrap().push(*owner);
            return Err(EpError::KernelFailed(
                "resize test retained old allocation after unchanged release refusal".into(),
            ));
        }
        self.settle(*owner)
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
    fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> nxrt_ep_api::Result<()> {
        self.cpu.copy_from_host(src, dst)
    }
    fn copy_from_host_at(
        &self,
        src: &[u8],
        dst: &mut DeviceBuffer,
        offset: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.copy_from_host_at(src, dst, offset)
    }
    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> nxrt_ep_api::Result<()> {
        self.cpu.copy_to_host(src, dst)
    }
    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.cpu.sync()
    }
}
fn fixture(limit: u64) -> (Executor, Arc<ManagedCpu>, ValueId) {
    let ep = ManagedCpu::new(limit);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let n = graph.create_symbol(Some("elements".into()));
    let shape = vec![Dim::Symbolic(n)];
    let input = graph.create_named_value("input", DataType::Float32, shape.clone());
    let middle = graph.create_named_value("middle", DataType::Float32, shape.clone());
    let output = graph.create_named_value("output", DataType::Float32, shape);
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(input)], vec![middle]));
    graph.insert_node(Node::new(
        NodeId(1),
        "Neg",
        vec![Some(middle)],
        vec![output],
    ));
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    // Isolate actual backing replacement from unrelated in-place/dead-value
    // optimizations; all inference still uses the real CPU Neg kernels.
    executor.compute_in_place_enabled = false;
    executor.release_dead_values_enabled = false;
    (executor, ep, middle)
}
fn run(executor: &mut Executor, values: &[f32]) {
    let input = Tensor::from_f32(&[values.len()], values).unwrap();
    let output = executor.run(&[("input", &input)]).unwrap();
    assert_eq!(output[0].try_as_slice_f32().unwrap(), values);
}
fn assert_complete_cleanup(executor: Executor, ep: &Arc<ManagedCpu>) {
    drop(executor);
    ep.release_retained();
    assert_eq!(ep.used(), 0);
    assert_eq!(
        ep.allocations.load(Ordering::Relaxed),
        ep.releases.load(Ordering::Relaxed)
    );
    assert!(ep.manager.snapshot().unwrap().allocations.is_empty());
}
#[test]
fn managed_grow_denial_keeps_original_backing_shape_and_small_retry_then_grows() {
    let (mut executor, ep, middle) = fixture(128);
    run(&mut executor, &[2.0, 5.0]);
    assert_eq!(ep.used(), 16);
    let original = executor.buffers[&middle].as_ptr();
    let dtype = executor.value_dtypes[&middle];
    let blocker = ep.allocate(96, 64).unwrap();
    assert_eq!(ep.used(), 112);
    let error = executor
        .ensure_buffer(middle, DataType::Float32, &[8])
        .unwrap_err();
    assert!(
        error.to_string().contains("managed resize buffer"),
        "{error}"
    );
    assert_eq!(executor.buffers[&middle].as_ptr(), original);
    assert_eq!(executor.buffers[&middle].len(), 8);
    assert_eq!(executor.buffer_shapes[&middle], [2]);
    assert_eq!(executor.value_dtypes[&middle], dtype);
    assert_eq!(ep.used(), 112);
    run(&mut executor, &[3.0, 7.0]);
    assert_eq!(executor.buffers[&middle].as_ptr(), original);
    ep.deallocate(blocker).unwrap();
    executor
        .ensure_buffer(middle, DataType::Float32, &[8])
        .unwrap();
    assert_eq!(executor.buffer_shapes[&middle], [8]);
    assert_eq!(executor.buffers[&middle].len(), 32);
    run(&mut executor, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_complete_cleanup(executor, &ep);
}
#[test]
fn managed_resize_admission_counts_live_old_and_new_peak() {
    let (mut executor, ep, middle) = fixture(64);
    run(&mut executor, &[2.0, 5.0]);
    let original = executor.buffers[&middle].as_ptr();
    let blocker = ep.allocate(40, 64).unwrap();
    assert_eq!(ep.used(), 56);
    // Old-first freeing would incorrectly admit 56-8+16=64. The actual
    // transactional peak is 56+16=72 and must be refused under this cap.
    assert!(
        executor
            .ensure_buffer(middle, DataType::Float32, &[4])
            .is_err()
    );
    assert_eq!(executor.buffers[&middle].as_ptr(), original);
    assert_eq!(ep.used(), 56);
    ep.deallocate(blocker).unwrap();
    executor
        .ensure_buffer(middle, DataType::Float32, &[4])
        .unwrap();
    run(&mut executor, &[1.0, 2.0, 3.0, 4.0]);
    assert_complete_cleanup(executor, &ep);
}
#[test]
fn old_release_error_keeps_published_replacement_coherent_and_old_claim_funded() {
    let (mut executor, ep, middle) = fixture(128);
    run(&mut executor, &[2.0, 5.0]);
    let original = executor.buffers[&middle].as_ptr();
    ep.fail_release_once.store(true, Ordering::Relaxed);
    let error = executor
        .ensure_buffer(middle, DataType::Float32, &[8])
        .unwrap_err();
    assert!(error.to_string().contains("retained old allocation"));
    assert_ne!(executor.buffers[&middle].as_ptr(), original);
    assert_eq!(executor.buffer_shapes[&middle], [8]);
    assert_eq!(executor.buffers[&middle].len(), 32);
    assert_eq!(ep.used(), 48);
    let allocations = ep.allocations.load(Ordering::Relaxed);
    executor
        .ensure_buffer(middle, DataType::Float32, &[8])
        .unwrap();
    assert_eq!(ep.allocations.load(Ordering::Relaxed), allocations);
    ep.release_retained();
    assert_eq!(ep.used(), 40);
    run(&mut executor, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_complete_cleanup(executor, &ep);
}
#[test]
fn shared_old_owner_survives_denied_resize_and_external_view_survives_replacement() {
    let (mut executor, ep, middle) = fixture(128);
    run(&mut executor, &[2.0, 5.0]);
    let original = executor.buffers.remove(&middle).unwrap();
    let provider: Arc<dyn ExecutionProvider> = ep.clone();
    // SAFETY: provider allocated original, and the fixture retains shared.
    let shared = unsafe { TensorBackingOwner::new(provider, original) };
    let external = Arc::clone(&shared);
    // SAFETY: shared_buffers retains the original owner through the alias.
    executor
        .buffers
        .insert(middle, unsafe { shared.read_only_alias() });
    executor.shared_buffers.insert(middle, shared);
    let blocker = ep.allocate(96, 64).unwrap();
    assert_eq!(ep.used(), 112);
    assert!(
        executor
            .ensure_buffer(middle, DataType::Float32, &[8])
            .is_err()
    );
    assert!(Arc::ptr_eq(&executor.shared_buffers[&middle], &external));
    assert_eq!(executor.buffer_shapes[&middle], [2]);
    let mut bytes = [0_u8; 8];
    ep.copy_to_host(external.buffer(), &mut bytes).unwrap();
    assert_eq!(
        bytes,
        [-2_f32, -5.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
            .as_slice()
    );
    ep.deallocate(blocker).unwrap();
    executor
        .ensure_buffer(middle, DataType::Float32, &[8])
        .unwrap();
    assert!(!executor.shared_buffers.contains_key(&middle));
    assert_eq!(ep.used(), 48, "old view retains8 plus input8 and new32");
    ep.copy_to_host(external.buffer(), &mut bytes).unwrap();
    assert_eq!(f32::from_le_bytes(bytes[..4].try_into().unwrap()), -2.0);
    drop(external);
    assert_eq!(ep.used(), 40);
    run(&mut executor, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_complete_cleanup(executor, &ep);
}

fn promote(
    executor: &mut Executor,
    ep: &Arc<ManagedCpu>,
    value: ValueId,
) -> Arc<TensorBackingOwner> {
    let original = executor.buffers.remove(&value).unwrap();
    let provider: Arc<dyn ExecutionProvider> = ep.clone();
    // SAFETY: provider allocated original, and the fixture retains shared.
    let shared = unsafe { TensorBackingOwner::new(provider, original) };
    let external = Arc::clone(&shared);
    // SAFETY: shared_buffers retains the original owner through the alias.
    executor
        .buffers
        .insert(value, unsafe { shared.read_only_alias() });
    executor.shared_buffers.insert(value, shared);
    external
}

fn read_pair(ep: &ManagedCpu, storage: &TensorBackingOwner) -> [f32; 2] {
    let mut bytes = [0_u8; 8];
    ep.copy_to_host(storage.buffer(), &mut bytes).unwrap();
    [
        f32::from_le_bytes(bytes[..4].try_into().unwrap()),
        f32::from_le_bytes(bytes[4..].try_into().unwrap()),
    ]
}

#[test]
fn shared_restore_denial_preserves_owner_and_actual_run_retries_after_headroom_release() {
    let (mut executor, ep, middle) = fixture(128);
    run(&mut executor, &[2.0, 5.0]);
    let external = promote(&mut executor, &ep, middle);
    let original = external.buffer().as_ptr();
    let blocker = ep.allocate(108, 64).unwrap();
    assert_eq!(ep.used(), 124);
    let input = Tensor::from_f32(&[2], &[3.0, 7.0]).unwrap();
    let error = executor.run(&[("input", &input)]).unwrap_err();
    assert!(
        error.to_string().contains("managed resize buffer"),
        "{error}"
    );
    assert!(Arc::ptr_eq(&executor.shared_buffers[&middle], &external));
    assert_eq!(executor.buffers[&middle].as_ptr(), original);
    assert_eq!(executor.buffer_shapes[&middle], [2]);
    assert_eq!(executor.value_dtypes[&middle], DataType::Float32);
    assert_eq!(read_pair(&ep, &external), [-2.0, -5.0]);
    assert_eq!(ep.used(), 124);
    ep.deallocate(blocker).unwrap();
    run(&mut executor, &[3.0, 7.0]);
    assert!(!executor.shared_buffers.contains_key(&middle));
    assert_ne!(executor.buffers[&middle].as_ptr(), original);
    assert_eq!(read_pair(&ep, &external), [-2.0, -5.0]);
    assert_eq!(ep.used(), 24);
    drop(external);
    assert_eq!(ep.used(), 16);
    run(&mut executor, &[11.0, 13.0]);
    assert_complete_cleanup(executor, &ep);
}

#[test]
fn shared_restore_denial_preserves_all_unprocessed_owner_entries() {
    let (mut executor, ep, middle) = fixture(128);
    run(&mut executor, &[2.0, 5.0]);
    let input = executor.graph.inputs()[0];
    // Host input borrowing can leave parked backing unwritten. Initialize
    // this second retained source explicitly; the computed middle remains
    // the independent real CPU numerical oracle.
    let input_bytes: Vec<_> = [2_f32, 5.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    ep.copy_from_host(&input_bytes, executor.buffers.get_mut(&input).unwrap())
        .unwrap();
    let first = promote(&mut executor, &ep, middle);
    let second = promote(&mut executor, &ep, input);
    let blocker = ep.allocate(108, 64).unwrap();
    assert!(executor.restore_shared_buffers().is_err());
    assert_eq!(executor.shared_buffers.len(), 2);
    for (value, storage) in [(middle, &first), (input, &second)] {
        assert!(Arc::ptr_eq(&executor.shared_buffers[&value], storage));
        assert_eq!(executor.buffers[&value].as_ptr(), storage.buffer().as_ptr());
        assert_eq!(executor.buffer_shapes[&value], [2]);
    }
    assert_eq!(read_pair(&ep, &first), [-2.0, -5.0]);
    assert_eq!(read_pair(&ep, &second), [2.0, 5.0]);
    assert_eq!(ep.used(), 124);
    ep.deallocate(blocker).unwrap();
    run(&mut executor, &[3.0, 7.0]);
    assert!(executor.shared_buffers.is_empty());
    assert_eq!(read_pair(&ep, &first), [-2.0, -5.0]);
    assert_eq!(read_pair(&ep, &second), [2.0, 5.0]);
    assert_eq!(ep.used(), 32);
    drop(first);
    drop(second);
    assert_eq!(ep.used(), 16);
    assert_complete_cleanup(executor, &ep);
}

#[test]
fn unique_shared_restore_needs_no_new_admission_at_full_capacity() {
    let (mut executor, ep, middle) = fixture(128);
    run(&mut executor, &[2.0, 5.0]);
    let external = promote(&mut executor, &ep, middle);
    let original = external.buffer().as_ptr();
    drop(external);
    let blocker = ep.allocate(112, 64).unwrap();
    let allocations = ep.allocations.load(Ordering::Relaxed);
    assert_eq!(ep.used(), 128);
    executor.restore_shared_buffers().unwrap();
    assert!(executor.shared_buffers.is_empty());
    assert_eq!(executor.buffers[&middle].as_ptr(), original);
    assert!(!executor.buffers[&middle].is_borrowed());
    assert_eq!(ep.allocations.load(Ordering::Relaxed), allocations);
    assert_eq!(ep.used(), 128);
    ep.deallocate(blocker).unwrap();
    run(&mut executor, &[3.0, 7.0]);
    assert_complete_cleanup(executor, &ep);
}
