//! Real Session admission/owner/refund coverage for the shared half panel lane.
use super::*;
use onnx_runtime_ep_api::CapacityRange;
use onnx_runtime_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
use onnx_runtime_memory_governor::{
    HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryAuthorityId, MemoryGovernor,
    MemoryLease, PressureRegistry, ProcessMemoryManager,
};
use std::sync::atomic::{AtomicU64, Ordering};

struct Books {
    inner: LedgerGovernor,
    admissions: AtomicU64,
}
impl MemoryGovernor for Books {
    fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
        self.inner.authority_id(tier)
    }
    fn pressure_registry(&self, tier: Tier) -> Option<PressureRegistry> {
        self.inner.pressure_registry(tier)
    }
    fn reserve(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> std::result::Result<MemoryLease, MemoryError> {
        self.admissions.fetch_add(1, Ordering::Relaxed);
        self.inner.reserve(tier, bytes, role, holder)
    }
    fn try_reserve_range(
        &self,
        tier: Tier,
        capacity: CapacityRange,
        role: MemoryRole,
        holder: HolderId,
    ) -> std::result::Result<Option<MemoryLease>, MemoryError> {
        self.admissions.fetch_add(1, Ordering::Relaxed);
        self.inner.try_reserve_range(tier, capacity, role, holder)
    }
    fn record_committed(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> std::result::Result<MemoryLease, MemoryError> {
        self.inner.record_committed(tier, bytes, role, holder)
    }
    fn available(&self, tier: Tier) -> u64 {
        self.inner.available(tier)
    }
    fn oversubscribed_bytes(&self, tier: Tier) -> u64 {
        self.inner.oversubscribed_bytes(tier)
    }
    fn used(&self, tier: Tier) -> u64 {
        self.inner.used(tier)
    }
}
fn half_bytes(count: usize, bits: u16) -> Vec<u8> {
    (0..count).flat_map(|_| bits.to_le_bytes()).collect()
}
fn graph() -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    graph.opset_imports.insert("com.microsoft".into(), 1);
    let rows = graph.create_symbol(None);
    let row_shape = |width| vec![Dim::Symbolic(rows), Dim::Static(width)];
    let a = graph.create_named_value("a", DataType::Float16, row_shape(3));
    graph.add_input(a);
    let x = graph.create_named_value("x", DataType::Float16, row_shape(2));
    let y = graph.create_named_value("y", DataType::Float16, row_shape(3));
    let z = graph.create_named_value("z", DataType::Float16, row_shape(2));
    graph.add_output(z);
    let mut constant = |name: &str, shape: Vec<usize>, bits: u16| {
        let value =
            graph.create_named_value(name, DataType::Float16, static_shape(shape.iter().copied()));
        let count = shape.iter().product();
        graph.set_initializer(
            value,
            onnx_runtime_ir::WeightRef::Inline(
                onnx_runtime_ir::TensorData::from_raw(
                    DataType::Float16,
                    shape,
                    half_bytes(count, bits),
                )
                .into(),
            ),
        );
        value
    };
    let b = constant("b", vec![3, 2], 0x3c00);
    let c = constant("c", vec![2, 3], 0x3c00);
    let d = constant("d", vec![3, 2], 0x3c00);
    let bias3 = constant("bias3", vec![3], 0xbc00);
    let bias2 = constant("bias2", vec![2], 0xbc00);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![x],
    ));
    for (id, name, left, right, bias, result) in [
        (1, "FusedGemm", x, c, bias3, y),
        (2, "FusedMatMulBias", y, d, bias2, z),
    ] {
        let mut node = Node::new(
            NodeId(id),
            name,
            vec![Some(left), Some(right), Some(bias)],
            vec![result],
        );
        node.domain = "com.microsoft".into();
        graph.insert_node(node);
    }
    graph
}
fn input(rows: usize) -> Tensor {
    Tensor::from_raw(
        DataType::Float16,
        vec![rows, 3],
        &half_bytes(rows * 3, 0x3c00),
    )
    .unwrap()
}
fn fixture(
    limit: u64,
) -> (
    Executor,
    Arc<Books>,
    ProcessMemoryManager,
    HostWorkspacePool,
) {
    let books = Arc::new(Books {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, limit, 0)),
        admissions: AtomicU64::new(0),
    });
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_cache_retention(onnx_runtime_ep_cpu::CpuCacheRetention::new(false))
    .with_workspace_pool(pool.clone())
    .unwrap();
    let ep = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let executor = Executor::build(
        graph(),
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    (executor, books, manager, pool)
}

#[test]
fn half_projection_nodes_share_one_peak_without_warm_issuer_calls() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let (mut executor,books,manager,pool)=fixture(64);
        let before=books.admissions.load(Ordering::Relaxed);
        let control=books.reserve(Tier::Host,0,MemoryRole::Workspace {step_scoped:true},HolderId::new(99)).unwrap();
        assert_eq!(books.admissions.load(Ordering::Relaxed),before+1,"zero-byte admission positive control");drop(control);
        let before_range=books.admissions.load(Ordering::Relaxed);
        let range_control=books.try_reserve_range(Tier::Host,CapacityRange::exact(0),MemoryRole::Workspace {step_scoped:true},HolderId::new(100)).unwrap();
        assert_eq!(books.admissions.load(Ordering::Relaxed),before_range+1,"range-admission positive control");
        drop(range_control);
        let a=input(2);
        let report=executor.prepare_with_device_bindings(&[("a",&a)],&mut[]).unwrap();
        assert_eq!(report.known().step().capacity.minimum(),0);
        assert!(matches!(report,WorkspacePreparationReport::Deferred {ref pending,..} if pending.len()==3));
        assert_eq!(books.used(Tier::Host),0);
        let outputs=executor.run(&[("a",&a)]).unwrap();
        assert_eq!(outputs[0].as_bytes(),half_bytes(4,0x4b00)); // (3*2 - 1)*3 - 1 = 14.
        assert_eq!(books.used(Tier::Host),64,"max(48+16,40+24,48+16), never their sum");
        let snapshot=manager.snapshot().unwrap();assert_eq!(snapshot.allocations.len(),1);
        let identity=snapshot.allocations[0].identity;
        let warm=books.admissions.load(Ordering::Relaxed);
        for _ in 0..8 {
            let report=executor.prepare_with_device_bindings(&[("a",&a)],&mut[]).unwrap();
            assert!(matches!(report,WorkspacePreparationReport::Deferred {..}));
            assert_eq!(executor.run(&[("a",&a)]).unwrap()[0].as_bytes(),half_bytes(4,0x4b00));
            assert_eq!(books.used(Tier::Host),64);
            assert_eq!(manager.snapshot().unwrap().allocations[0].identity,identity);
            assert_eq!(books.admissions.load(Ordering::Relaxed),warm,"serial node/tile loans must not re-enter the issuer when warm");
        }
        let oversized=input(3);
        assert!(executor.run(&[("a",&oversized)]).is_err(),"84-byte live lane must refuse a 64-byte authority");
        assert!(books.used(Tier::Host)<=64);
        assert_deferred_collection(&executor);
        assert_eq!(executor.run(&[("a",&a)]).unwrap()[0].as_bytes(),half_bytes(4,0x4b00));
        drop(executor);pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host),0);assert!(manager.snapshot().unwrap().allocations.is_empty());
    });
}
#[test]
fn half_projection_real_zero_budget_refuses_without_charging() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let (mut executor, books, manager, pool) = fixture(0);
            let error = executor.run(&[("a", &input(2))]).unwrap_err().to_string();
            assert!(
                error.contains("64") && !error.contains("prepare and pass"),
                "must refuse actual admission rather than lose the lane: {error}"
            );
            assert_eq!(books.used(Tier::Host), 0);
            assert!(manager.snapshot().unwrap().allocations.is_empty());
            drop(executor);
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(books.used(Tier::Host), 0);
        });
}
