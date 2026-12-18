//! Real governed CPU initializer backing across failed constructor phases.
use super::*;
use nxrt_ep_api::{EpConfig, Fence, HostPayloadFunding, Kernel, KernelMatch};
use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
use nxrt_memory_api::{DeviceKey, Tier};
use nxrt_memory_governor::{
    LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryLimits, ProcessMemoryManager,
};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    None,
    Copy,
    ClaimAfterUpload,
    Validation,
    SiblingValidation,
    SiblingPanicCopy,
    AbortAfterCopy,
    SyncAfterCopy,
    ReleaseAfterCopy,
    PanicCopy,
}
struct FaultCpu {
    cpu: Arc<CpuExecutionProvider>,
    memory: CpuBufferMemory,
    fault: Fault,
    allocations: AtomicUsize,
    copies: AtomicUsize,
    releases: AtomicUsize,
    registrations: AtomicUsize,
    events: std::sync::Mutex<Vec<&'static str>>,
}
impl FaultCpu {
    fn event(&self, value: &'static str) {
        self.events.lock().unwrap().push(value);
    }
}
impl ExecutionProvider for FaultCpu {
    fn name(&self) -> &str {
        "real_cpu_initializer_fault_probe"
    }
    fn device_type(&self) -> nxrt_ir::DeviceType {
        self.cpu.device_type()
    }
    fn device_id(&self) -> nxrt_ir::DeviceId {
        self.cpu.device_id()
    }
    fn initialize(&mut self, _: &EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
    fn supports_overridable_initializer_inputs(&self) -> bool {
        true
    }
    fn host_payload_funding(&self) -> Option<HostPayloadFunding> {
        self.cpu.host_payload_funding()
    }
    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        self.cpu.supports_op(node, opset, shapes, dtypes, layouts)
    }
    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        self.cpu.get_kernel(node, shapes, opset)
    }
    fn allocate(&self, bytes: usize, align: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        let buffer = self.cpu.allocate(bytes, align)?;
        self.allocations.fetch_add(1, Ordering::Relaxed);
        self.event("allocate");
        Ok(buffer)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        let count = self.releases.fetch_add(1, Ordering::Relaxed);
        self.event("release");
        if self.fault == Fault::ReleaseAfterCopy && count == 0 {
            // DeviceBuffer's actual managed owner becomes quarantined; no refund
            // or replacement budget is manufactured by this fault probe.
            drop(buffer);
            return Err(EpError::KernelFailed(
                "injected initializer structured release failure".into(),
            ));
        }
        self.cpu.deallocate(buffer)
    }
    fn copy(
        &self,
        source: &DeviceBuffer,
        target: &mut DeviceBuffer,
        bytes: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.copy(source, target, bytes)
    }
    fn copy_async(
        &self,
        source: &DeviceBuffer,
        target: &mut DeviceBuffer,
        bytes: usize,
    ) -> nxrt_ep_api::Result<Fence> {
        self.cpu.copy_async(source, target, bytes)
    }
    fn copy_from_host(&self, source: &[u8], target: &mut DeviceBuffer) -> nxrt_ep_api::Result<()> {
        let count = self.copies.fetch_add(1, Ordering::Relaxed);
        self.event("copy");
        if (self.fault == Fault::PanicCopy && count == 1)
            || (self.fault == Fault::SiblingPanicCopy && count == 4)
        {
            panic!("injected initializer upload panic");
        }
        if matches!(
            self.fault,
            Fault::Copy | Fault::AbortAfterCopy | Fault::SyncAfterCopy | Fault::ReleaseAfterCopy
        ) && count == 1
        {
            return Err(EpError::KernelFailed(
                "injected initializer upload failure".into(),
            ));
        }
        self.cpu.copy_from_host(source, target)
    }
    fn claim_graph(&self, graph: &Graph) -> nxrt_ep_api::Result<Vec<NodeId>> {
        if self.fault == Fault::ClaimAfterUpload && self.allocations.load(Ordering::Relaxed) >= 3 {
            return Err(EpError::KernelFailed(
                "injected graph claim failure after initializer publication".into(),
            ));
        }
        self.cpu.claim_graph(graph)
    }
    fn register_device_validation_owner(
        &self,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceValidationRegistration> {
        let registration = self.registrations.fetch_add(1, Ordering::Relaxed);
        if self.fault == Fault::Validation
            || (self.fault == Fault::SiblingValidation && registration == 1)
        {
            return Err(EpError::KernelFailed(
                "injected final validation registration failure".into(),
            ));
        }
        self.cpu.register_device_validation_owner()
    }
    fn unregister_device_validation_owner(
        &self,
        registration: &mut nxrt_ep_api::DeviceValidationRegistration,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.unregister_device_validation_owner(registration)
    }
    fn drain_executor_artifacts(
        &self,
        _: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        _: ExecutorInstanceId,
        _: ExecutorArtifactGeneration,
    ) -> nxrt_ep_api::Result<()> {
        self.event("drain");
        if self.fault == Fault::AbortAfterCopy {
            return Err(EpError::KernelFailed(
                "injected initializer artifact abort failure".into(),
            ));
        }
        Ok(())
    }
    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.event("sync");
        if self.fault == Fault::SyncAfterCopy {
            return Err(EpError::KernelFailed(
                "injected initializer synchronization failure".into(),
            ));
        }
        self.cpu.sync()
    }
    fn wait_for_deferred_releases(&self) -> nxrt_ep_api::Result<()> {
        self.event("wait");
        self.cpu.wait_for_deferred_releases()
    }
}
fn graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let mut inputs = Vec::new();
    for (name, value) in [("a", 1_f32), ("b", 2_f32), ("c", 3_f32)] {
        let id = graph.create_named_value(name, DataType::Float32, vec![Dim::Static(2)]);
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2],
                value.to_le_bytes().repeat(2),
            ))),
        );
        // Overridable defaults force actual owned EP copies independently of
        // incidental mmap/Vec alignment or HashMap traversal order.
        graph.add_input(id);
        inputs.push(id);
    }
    let intermediate = graph.create_named_value("sum", DataType::Float32, vec![Dim::Static(2)]);
    let output = graph.create_named_value("result", DataType::Float32, vec![Dim::Static(2)]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(inputs[0]), Some(inputs[1])],
        vec![intermediate],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Add",
        vec![Some(intermediate), Some(inputs[2])],
        vec![output],
    ));
    graph.add_output(output);
    graph
}
fn resources(
    fault: Fault,
    limit: u64,
) -> (Arc<FaultCpu>, ProcessMemoryManager, Arc<LedgerGovernor>) {
    let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
        host_bytes: limit,
        ..ProcessMemoryLimits::UNLIMITED
    })
    .unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1024 * 1024,
        0,
    )));
    let memory = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(memory.clone())
                .unwrap(),
        )
        .unwrap(),
    );
    (
        Arc::new(FaultCpu {
            cpu,
            memory,
            fault,
            allocations: AtomicUsize::new(0),
            copies: AtomicUsize::new(0),
            releases: AtomicUsize::new(0),
            registrations: AtomicUsize::new(0),
            events: std::sync::Mutex::new(Vec::new()),
        }),
        manager,
        books,
    )
}
fn build(ep: Arc<FaultCpu>) -> Result<Executor> {
    let mut graph = graph();
    if ep.fault == Fault::ClaimAfterUpload {
        let condition = graph.create_named_value("condition", DataType::Bool, vec![]);
        graph.set_initializer(
            condition,
            WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Bool,
                vec![],
                vec![1],
            ))),
        );
        graph.add_input(condition);
        let branch_output = graph.create_named_value(
            "conditional_result",
            DataType::Float32,
            vec![Dim::Static(2)],
        );
        graph.insert_node(Node::new(
            NodeId(2),
            "If",
            vec![Some(condition)],
            vec![branch_output],
        ));
        graph.add_output(branch_output);
        for attribute in ["then_branch", "else_branch"] {
            let mut body = Graph::new();
            body.set_opset_import(String::new(), 17);
            let captured =
                body.create_named_value("result", DataType::Float32, vec![Dim::Static(2)]);
            let output =
                body.create_named_value("branch_value", DataType::Float32, vec![Dim::Static(2)]);
            body.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(captured)],
                vec![output],
            ));
            body.add_output(output);
            graph.set_subgraph(NodeId(2), attribute, body);
        }
    }
    session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
}
fn zero(ep: &FaultCpu, manager: &ProcessMemoryManager, books: &LedgerGovernor) {
    assert!(ep.allocations.load(Ordering::Relaxed) >= 2);
    assert_eq!(
        manager.process_used(Tier::Host),
        0,
        "{:?}",
        manager.snapshot().unwrap()
    );
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
    let events = ep.events.lock().unwrap();
    let drain = events.iter().position(|event| *event == "drain").unwrap();
    let sync = events.iter().position(|event| *event == "sync").unwrap();
    let release = events.iter().position(|event| *event == "release").unwrap();
    assert!(drain < sync && sync < release, "{events:?}");
    assert!(events.iter().rposition(|event| *event == "wait").unwrap() > release);
}
#[test]
fn initializer_build_allocation_failure_releases_real_managed_buffers_and_retries() {
    let (ep, manager, books) = resources(Fault::None, 20);
    let error = build(ep.clone())
        .err()
        .expect("three 8-byte defaults cannot fit 20 process bytes");
    let mut cause: Option<&dyn std::error::Error> = Some(&error);
    let mut capacity_error = false;
    while let Some(current) = cause {
        capacity_error |= current.is::<nxrt_memory_api::MemoryError>();
        cause = current.source();
    }
    assert!(capacity_error, "{error:#}");
    zero(&ep, &manager, &books);
    manager.set_process_limit(Tier::Host, 1024 * 1024).unwrap();
    let mut session = build(ep.clone()).unwrap();
    let outputs = session.run(&[]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [6., 6.]);
    drop(outputs);
    drop(session);
    assert_eq!(manager.process_used(Tier::Host), 40);
    assert_eq!(books.used(Tier::Host), 40);
    assert_eq!(
        ep.memory.retained_bytes(),
        40,
        "only the successful retry may retain completed payloads"
    );
    assert_eq!(ep.memory.trim_idle(u64::MAX).unwrap(), 40);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
}
#[test]
fn initializer_build_upload_failure_releases_current_and_prior_real_buffers() {
    let (ep, manager, books) = resources(Fault::Copy, 1024 * 1024);
    let error = build(ep.clone())
        .err()
        .expect("second actual upload must fail");
    assert!(error.to_string().contains("upload failure"));
    zero(&ep, &manager, &books);
    assert_eq!(ep.allocations.load(Ordering::Relaxed), 2);
    assert_eq!(ep.releases.load(Ordering::Relaxed), 2);
}
#[test]
fn initializer_build_late_claim_failure_keeps_staging_armed_before_executor() {
    let (ep, manager, books) = resources(Fault::ClaimAfterUpload, 1024 * 1024);
    let error = build(ep.clone())
        .err()
        .expect("graph claim after all initializer copies must fail");
    assert!(error.to_string().contains("after initializer publication"));
    zero(&ep, &manager, &books);
    assert_eq!(ep.allocations.load(Ordering::Relaxed), 4);
}
#[test]
fn initializer_build_final_registration_failure_drains_before_post_self_release() {
    let (ep, manager, books) = resources(Fault::Validation, 1024 * 1024);
    let error = build(ep.clone())
        .err()
        .expect("final validation registration must fail");
    assert!(error.to_string().contains("final validation registration"));
    zero(&ep, &manager, &books);
}
#[test]
fn initializer_build_upload_panic_releases_real_buffers_during_unwind() {
    let (ep, manager, books) = resources(Fault::PanicCopy, 1024 * 1024);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| build(ep.clone()))).is_err());
    zero(&ep, &manager, &books);
}
#[test]
fn initializer_build_abort_and_sync_failure_keep_actual_quarantine_and_both_errors() {
    for fault in [Fault::AbortAfterCopy, Fault::SyncAfterCopy] {
        let (ep, manager, books) = resources(fault, 1024 * 1024);
        let error = build(ep.clone())
            .err()
            .expect("upload and cleanup must fail");
        let text = error.to_string();
        assert!(
            text.contains("upload failure")
                && (text.contains("abort failure") || text.contains("synchronization failure")),
            "{text}"
        );
        assert_eq!(ep.releases.load(Ordering::Relaxed), 0);
        assert_eq!(manager.process_used(Tier::Host), 16);
        assert_eq!(books.used(Tier::Host), 16);
        let records = manager.snapshot().unwrap().allocations;
        assert_eq!(records.len(), 2);
        assert!(records.iter().all(
            |record| record.state == nxrt_memory_governor::ManagedAllocationState::Quarantined
        ));
    }
}
#[test]
fn initializer_build_single_release_failure_preserves_exact_retained_subset() {
    let (ep, manager, books) = resources(Fault::ReleaseAfterCopy, 1024 * 1024);
    let error = build(ep.clone())
        .err()
        .expect("upload and one structured release must fail");
    let text = error.to_string();
    assert!(
        text.contains("upload failure") && text.contains("structured release failure"),
        "{text}"
    );
    assert_eq!(ep.releases.load(Ordering::Relaxed), 2);
    assert_eq!(manager.process_used(Tier::Host), 8);
    assert_eq!(books.used(Tier::Host), 8);
    let records = manager.snapshot().unwrap().allocations;
    assert_eq!(records.len(), 1);
    assert_eq!(
        records[0].state,
        nxrt_memory_governor::ManagedAllocationState::Quarantined
    );
}

#[test]
fn sibling_header_error_and_unwind_release_real_candidate_payload_and_retry_without_double_admission()
 {
    for fault in [Fault::SiblingValidation, Fault::SiblingPanicCopy] {
        let (ep, manager, books) = resources(fault, 1024 * 1024);
        let funding = ep
            .cpu
            .resource_domain()
            .unwrap()
            .funding(DeviceKey::HOST)
            .unwrap();
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph(), Arc::new(WeightStore::new()))
            .option("optimization", "none")
            .execution_provider(ep.clone())
            .sibling_executor_storage(nxrt_session::SiblingStoragePolicy::HostFunding(
                nxrt_session::HostExecutorFunding::new(funding).unwrap(),
            ))
            .build()
            .unwrap();
        let baseline = manager.process_used(Tier::Host);
        // Five declared two-element F32 values have actual owned CPU buffers.
        assert_eq!(baseline, 5 * 2 * std::mem::size_of::<f32>() as u64);
        let before_ids: std::collections::HashSet<_> = manager
            .snapshot()
            .unwrap()
            .allocations
            .into_iter()
            .map(|a| a.identity)
            .collect();
        if fault == Fault::SiblingPanicCopy {
            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                session.enable_verify_sibling()
            }))
            .unwrap_err();
            assert_eq!(
                panic.downcast_ref::<&str>().copied(),
                Some("injected initializer upload panic")
            );
        } else {
            let error = session.enable_verify_sibling().unwrap_err();
            assert!(
                format!("{error:#}").contains("injected final validation registration failure"),
                "{error:#}"
            );
        }
        assert!(!session.verify_sibling_ready());
        assert_eq!(
            manager.process_used(Tier::Host),
            baseline,
            "{:?}",
            manager.snapshot().unwrap()
        );
        assert_eq!(books.used(Tier::Host), baseline);
        let after_ids: std::collections::HashSet<_> = manager
            .snapshot()
            .unwrap()
            .allocations
            .into_iter()
            .map(|a| a.identity)
            .collect();
        assert_eq!(
            before_ids, after_ids,
            "failed candidate must retain the exact original live buffers"
        );
        assert!(session.enable_verify_sibling().unwrap());
        let snapshot = manager.snapshot().unwrap();
        let [header] = snapshot.external_capacities.as_slice() else {
            panic!("a published sibling retains exactly one header admission");
        };
        assert!(header.bytes >= std::mem::size_of::<Executor>() as u64);
        let expected = baseline * 2 + header.bytes;
        assert_eq!(manager.process_used(Tier::Host), expected);
        assert_eq!(books.used(Tier::Host), expected);
        let counts = (
            ep.allocations.load(Ordering::Relaxed),
            ep.releases.load(Ordering::Relaxed),
        );
        assert!(session.enable_verify_sibling().unwrap());
        assert_eq!(manager.process_used(Tier::Host), expected);
        assert_eq!(
            counts,
            (
                ep.allocations.load(Ordering::Relaxed),
                ep.releases.load(Ordering::Relaxed)
            )
        );
        drop(session);
        assert_eq!(manager.process_used(Tier::Host), baseline * 2);
        assert_eq!(books.used(Tier::Host), baseline * 2);
        assert_eq!(
            ep.memory.retained_bytes(),
            baseline * 2,
            "only completed published executors may retain payloads; failed candidates were already proved absent above"
        );
        assert_eq!(ep.memory.trim_idle(u64::MAX).unwrap(), baseline * 2);
        zero(&ep, &manager, &books);
    }
}

#[test]
fn readonly_inline_initializers_borrow_at_dtype_alignment_without_heap_copies() {
    #[repr(align(64))]
    #[derive(Debug)]
    struct ShiftedStorage<const OFFSET: usize>([u8; 64]);

    impl<const OFFSET: usize> nxrt_ir::TensorByteStorage for ShiftedStorage<OFFSET> {
        fn as_bytes(&self) -> &[u8] {
            &self.0[OFFSET..OFFSET + 16]
        }
    }

    let make_shifted = |values: [f32; 4], offset: usize| -> [u8; 64] {
        let mut buf = [0u8; 64];
        for (i, v) in values.iter().enumerate() {
            buf[offset + i * 4..offset + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        buf
    };

    // 1. Offset 4 inside a 64-byte-aligned backing: guaranteed 4-byte aligned
    // (Float32 dtype alignment) and guaranteed NOT 64-byte aligned, regardless
    // of allocator or Miri. Must borrow zero-copy aliasing that exact pointer.
    let (ep, manager, books) = resources(Fault::None, 1024 * 1024);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(4)]);
    let w = graph.create_named_value("w", DataType::Float32, vec![Dim::Static(4)]);
    let y = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(4)]);
    graph.add_input(x);
    graph.add_output(y);
    let storage = nxrt_ir::TensorBytes::from_storage(ShiftedStorage::<4>(make_shifted(
        [2.0, 4.0, 6.0, 8.0],
        4,
    )));
    let expected_ptr = storage.as_slice().as_ptr();
    assert!((expected_ptr as usize).is_multiple_of(4));
    assert!(!(expected_ptr as usize).is_multiple_of(64));
    graph.set_initializer(
        w,
        WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
            name: None,
            dtype: DataType::Float32,
            dims: vec![4],
            data: storage,
            strings: Vec::new().into(),
        })),
    );
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![y]));

    let mut session = session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let buf = session.buffers.get(&w).unwrap();
    assert!(
        buf.is_borrowed(),
        "4-byte-aligned inline f32 must borrow zero-copy"
    );
    assert_eq!(buf.as_ptr().cast::<u8>(), expected_ptr);
    // Only the 16-byte output `y` is allocated in `CpuBufferMemory`.
    assert_eq!(manager.process_used(Tier::Host), 16);
    assert_eq!(books.used(Tier::Host), 16);
    let input = crate::Tensor::from_f32(&[4], &[1.0; 4]).unwrap();
    let outputs = session.run(&[("x", &input)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [3.0, 5.0, 7.0, 9.0]);

    // 2. Negative control: offset 1 violates Float32 4-byte alignment and must
    // fall back to an owned, aligned upload rather than borrowing misaligned bytes.
    let (ep2, manager2, books2) = resources(Fault::None, 1024 * 1024);
    let mut g2 = Graph::new();
    g2.set_opset_import(String::new(), 17);
    let x2 = g2.create_named_value("x", DataType::Float32, vec![Dim::Static(4)]);
    let w2 = g2.create_named_value("w", DataType::Float32, vec![Dim::Static(4)]);
    let y2 = g2.create_named_value("y", DataType::Float32, vec![Dim::Static(4)]);
    g2.add_input(x2);
    g2.add_output(y2);
    let misaligned = nxrt_ir::TensorBytes::from_storage(ShiftedStorage::<1>(make_shifted(
        [2.0, 4.0, 6.0, 8.0],
        1,
    )));
    assert!(!(misaligned.as_slice().as_ptr() as usize).is_multiple_of(4));
    g2.set_initializer(
        w2,
        WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
            name: None,
            dtype: DataType::Float32,
            dims: vec![4],
            data: misaligned,
            strings: Vec::new().into(),
        })),
    );
    g2.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x2), Some(w2)],
        vec![y2],
    ));
    let mut s2 = session_build::build(
        g2,
        Arc::new(WeightStore::new()),
        ep2.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let buf2 = s2.buffers.get(&w2).unwrap();
    assert!(
        !buf2.is_borrowed(),
        "misaligned inline f32 must upload an owned aligned copy"
    );
    // Both `w2` (16 B) and `y2` (16 B) are allocated in `CpuBufferMemory`.
    assert_eq!(manager2.process_used(Tier::Host), 32);
    assert_eq!(books2.used(Tier::Host), 32);
    let outputs2 = s2.run(&[("x", &input)]).unwrap();
    assert_eq!(outputs2[0].to_vec_f32(), [3.0, 5.0, 7.0, 9.0]);
}
