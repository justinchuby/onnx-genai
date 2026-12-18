use super::*;
use nxrt_ep_api::{DeviceBuffer, WorkspaceAllocation};

struct ContextCountingCpu {
    host_probe: Option<Arc<HostAdmissionProbeState>>,
    cpu: CpuExecutionProvider,
    metadata_queries: Arc<AtomicUsize>,
    workspace_calls: Arc<WorkspaceCallCounts>,
}
struct ContextCountingKernel {
    inner: Box<dyn Kernel>,
    metadata_queries: Arc<AtomicUsize>,
    workspace_calls: Arc<WorkspaceCallCounts>,
}
#[derive(Default)]
struct WorkspaceCallCounts {
    capability_queries: AtomicUsize,
    checkouts: AtomicUsize,
    returns: AtomicUsize,
    refinements: AtomicUsize,
    last_request_bytes: AtomicUsize,
}
impl WorkspaceCallCounts {
    fn snapshot(&self) -> (usize, usize, usize) {
        (
            self.checkouts.load(Ordering::Relaxed),
            self.returns.load(Ordering::Relaxed),
            self.refinements.load(Ordering::Relaxed),
        )
    }
}
impl Kernel for ContextCountingKernel {
    fn set_constant_inputs(&mut self, inputs: &[bool]) {
        self.inner.set_constant_inputs(inputs);
    }
    fn supports_strided_input(&self, input: usize) -> bool {
        self.inner.supports_strided_input(input)
    }
    fn execute(&self, i: &[TensorView], o: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        self.inner.execute(i, o)
    }
    fn workspace_requirement(
        &self,
        i: &[TensorMetadata<'_>],
        o: &[OutputMetadata<'_>],
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspacePreparation> {
        self.metadata_queries.fetch_add(1, Ordering::SeqCst);
        self.inner.workspace_requirement(i, o)
    }
    fn workspace_requirement_for_execution(
        &self,
        i: &[TensorView],
        o: &[TensorMut],
        m: &[TensorMetadata<'_>],
        om: &[OutputMetadata<'_>],
        cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        self.workspace_calls
            .refinements
            .fetch_add(1, Ordering::Relaxed);
        self.inner
            .workspace_requirement_for_execution(i, o, m, om, cached)
    }
    fn prepare_host_workspace_admission(
        &self,
        inputs: &[TensorView],
        offer: nxrt_ep_api::HostWorkspaceOffer,
        attempt: nxrt_ep_api::HostAdmissionAttempt,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::HostAdmissionDecision> {
        self.inner
            .prepare_host_workspace_admission(inputs, offer, attempt)
    }
    fn discard_host_workspace_admission(&self) {
        self.inner.discard_host_workspace_admission();
    }
    fn execute_in_context(
        &self,
        i: &[TensorView],
        o: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let w = kernel_execution_context.workspace();

        self.inner
            .execute_in_context(i, o, kernel_execution_context.for_workspace(w))
    }
}
impl nxrt_ep_api::SynchronousHostWorkspace for ContextCountingCpu {
    fn try_upgrade(
        &self,
        current: &mut Option<WorkspaceAllocation>,
        preferred: u64,
        alignment: usize,
        role: MemoryRole,
    ) -> nxrt_ep_api::Result<bool> {
        if let Some(state) = &self.host_probe {
            state.upgrade_calls.fetch_add(1, Ordering::Relaxed);
        }
        self.cpu
            .synchronous_host_workspace()
            .expect("CPU has explicit Host workspace support")
            .try_upgrade(current, preferred, alignment, role)
    }
    fn replace_tight(
        &self,
        old: &mut Option<WorkspaceAllocation>,
        minimum: u64,
        alignment: usize,
        role: MemoryRole,
    ) -> nxrt_ep_api::Result<WorkspaceAllocation> {
        let bytes = usize::try_from(minimum).map_err(|_| {
            EpError::KernelFailed(
                "test workspace minimum exceeds usize; reduce its fixture dimensions".into(),
            )
        })?;
        self.workspace_calls
            .checkouts
            .fetch_add(1, Ordering::Relaxed);
        self.workspace_calls
            .last_request_bytes
            .store(bytes, Ordering::Relaxed);
        self.cpu
            .synchronous_host_workspace()
            .expect("CPU has explicit Host workspace support")
            .replace_tight(old, minimum, alignment, role)
    }
}
impl ExecutionProvider for ContextCountingCpu {
    fn name(&self) -> &str {
        "context_counting_cpu"
    }
    fn device_type(&self) -> DeviceType {
        self.cpu.device_type()
    }
    fn device_id(&self) -> nxrt_ir::DeviceId {
        self.cpu.device_id()
    }
    fn initialize(&mut self, c: &EpConfig) -> nxrt_ep_api::Result<()> {
        self.cpu.initialize(c)
    }
    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        self.cpu.shutdown()
    }
    fn supports_overridable_initializer_inputs(&self) -> bool {
        self.cpu.supports_overridable_initializer_inputs()
    }
    fn workspace_preparation_context(&self) -> nxrt_ep_api::WorkspaceContextReader {
        self.cpu.workspace_preparation_context()
    }
    fn supports_op(
        &self,
        n: &Node,
        v: u64,
        s: &[Shape],
        d: &[DataType],
        l: &[TensorLayout],
    ) -> KernelMatch {
        self.workspace_calls
            .capability_queries
            .fetch_add(1, Ordering::Relaxed);
        if self.host_probe.is_some() && n.op_type == "Identity" {
            return KernelMatch::Supported {
                workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous(); n.output_values().count()],
            };
        }
        self.cpu.supports_op(n, v, s, d, l)
    }
    fn get_kernel(
        &self,
        n: &Node,
        s: &[Vec<usize>],
        v: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        Ok(Box::new(ContextCountingKernel {
            inner: if let Some(state) = &self.host_probe
                && n.op_type == "Identity"
            {
                state.compiled_shapes.lock().unwrap().push(s[0].clone());
                if state
                    .max_compile_elements
                    .is_some_and(|max| s[0].iter().product::<usize>() > max)
                {
                    return Err(EpError::KernelFailed(format!(
                        "probe input shape {:?} exceeds supported compiled element limit {:?}; use actual runtime dimensions",
                        s[0], state.max_compile_elements
                    )));
                }
                Box::new(HostAdmissionProbeKernel {
                    state: state.clone(),
                    cold_site: n.id() == NodeId(0),
                })
            } else {
                self.cpu.get_kernel(n, s, v)?
            },
            metadata_queries: self.metadata_queries.clone(),
            workspace_calls: self.workspace_calls.clone(),
        }))
    }
    fn allocate(&self, n: usize, a: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(n, a)
    }
    fn deallocate(&self, b: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        self.cpu.deallocate(b)
    }
    fn synchronous_host_workspace(
        &self,
    ) -> Option<&dyn nxrt_ep_api::SynchronousHostWorkspace> {
        Some(self)
    }
    fn allocate_workspace(
        &self,
        capacity: nxrt_ep_api::CapacityRange,
        a: usize,
        r: MemoryRole,
    ) -> nxrt_ep_api::Result<WorkspaceAllocation> {
        let n = usize::try_from(capacity.minimum()).map_err(|_| {
            nxrt_ep_api::EpError::KernelFailed(format!(
                "workspace minimum {} exceeds usize; reduce workspace dimensions",
                capacity.minimum()
            ))
        })?;

        self.workspace_calls
            .checkouts
            .fetch_add(1, Ordering::Relaxed);
        self.workspace_calls
            .last_request_bytes
            .store(n, Ordering::Relaxed);
        self.cpu.allocate_workspace(capacity, a, r)
    }
    fn deallocate_workspace(&self, b: WorkspaceAllocation) -> nxrt_ep_api::Result<()> {
        self.workspace_calls.returns.fetch_add(1, Ordering::Relaxed);
        self.cpu.deallocate_workspace(b)
    }
    fn copy(
        &self,
        a: &DeviceBuffer,
        b: &mut DeviceBuffer,
        n: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.copy(a, b, n)
    }
    fn copy_async(
        &self,
        a: &DeviceBuffer,
        b: &mut DeviceBuffer,
        n: usize,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::Fence> {
        self.cpu.copy_async(a, b, n)
    }
    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.cpu.sync()
    }
}

fn qmoe_context_graph() -> Graph {
    use nxrt_ir::TensorData;
    const R: usize = 3;
    const H: usize = 16;
    const I: usize = 32;
    const E: usize = 4;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    graph.set_opset_import("com.microsoft", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([R, H]));
    let router = graph.create_named_value("router", DataType::Float32, static_shape([R, E]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([R, H]));
    let mut weight = |name: &str, k: usize, n: usize| {
        let w = graph.create_named_value(name, DataType::Uint8, static_shape([E, n, k / 2]));
        graph.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Uint8,
                    vec![E, n, k / 2],
                    vec![0x99; E * n * k / 2],
                )
                .into(),
            ),
        );
        let scale = graph.create_named_value(
            format!("{name}_scale"),
            DataType::Float32,
            static_shape([E, n, k / 16]),
        );
        graph.set_initializer(
            scale,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    vec![E, n, k / 16],
                    [1f32.to_le_bytes(); E].repeat(n * k / 16).concat(),
                )
                .into(),
            ),
        );
        (w, scale)
    };
    let (w1, s1) = weight("w1", H, I);
    let (w2, s2) = weight("w2", I, H);
    let mut node = Node::new(
        NodeId(0),
        "QMoE",
        vec![
            Some(x),
            Some(router),
            Some(w1),
            Some(s1),
            None,
            Some(w2),
            Some(s2),
        ],
        vec![y],
    );
    node.set_domain("com.microsoft");
    for (name, attr) in [
        ("expert_weight_bits", Attribute::Int(4)),
        ("block_size", Attribute::Int(16)),
        ("k", Attribute::Int(2)),
        ("normalize_routing_weights", Attribute::Int(1)),
        ("activation_type", Attribute::String(b"identity".to_vec())),
    ] {
        node.attributes.insert(name.into(), attr);
    }
    graph.add_input(x);
    graph.add_input(router);
    graph.add_output(y);
    graph.insert_node(node);
    graph
}

#[test]
fn same_shapes_reprepare_workspace_when_selected_pool_changes() {
    let index = std::mem::size_of::<usize>();
    let selection = std::mem::size_of::<(usize, f32)>();
    let routing = (6 * (selection + index) + 13 * index + 16)
        .next_multiple_of(std::mem::align_of::<(usize, f32)>())
        + 2 * selection;
    check_live_context(
        qmoe_context_graph(),
        &[3, 16],
        16,
        512.,
        Some((1408 + routing, 1664 + routing)),
    );
}

fn block_context_graph(experts: bool) -> Graph {
    use nxrt_ir::TensorData;
    let mut graph = Graph::new();
    graph.set_opset_import("pkg.nxrt._private", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 32]));
    let router = graph.create_named_value("router", DataType::Float32, static_shape([3, 4]));
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        static_shape([3, if experts { 32 } else { 64 }]),
    );
    let mut pack = |name: &str, k: usize, n: usize| {
        let mut dims = vec![n, k / 32, 17];
        if experts {
            dims.insert(0, 4);
        }
        let mut bytes = Vec::new();
        for _ in 0..dims.iter().product::<usize>() / 17 {
            bytes.push(127);
            bytes.extend([0x22; 16]);
        }
        let w = graph.create_named_value(name, DataType::Uint8, static_shape(dims.iter().copied()));
        graph.set_initializer(
            w,
            WeightRef::Inline(TensorData::from_raw(DataType::Uint8, dims, bytes).into()),
        );
        w
    };
    let w1 = pack("w1", 32, 64);
    let mut node = if experts {
        let w2 = pack("w2", 64, 32);
        Node::new(
            NodeId(0),
            "BlockQuantizedMoE",
            vec![Some(x), Some(router), Some(w1), None, Some(w2)],
            vec![y],
        )
    } else {
        Node::new(
            NodeId(0),
            "BlockQuantizedMatMul",
            vec![Some(x), Some(w1)],
            vec![y],
        )
    };
    node.set_domain("pkg.nxrt._private");
    node.attributes
        .insert("block_layout_version".into(), Attribute::Int(1));
    if experts {
        for name in ["fc1_format", "fc2_format"] {
            node.attributes
                .insert(name.into(), Attribute::String(b"mxfp4".to_vec()));
        }
        for (name, value) in [
            ("k", 2),
            ("normalize_routing_weights", 1),
            ("swiglu_fusion", 0),
        ] {
            node.attributes.insert(name.into(), Attribute::Int(value));
        }
        node.attributes.insert(
            "activation_type".into(),
            Attribute::String(b"identity".to_vec()),
        );
    } else {
        node.attributes.insert("K".into(), Attribute::Int(32));
        node.attributes.insert("N".into(), Attribute::Int(64));
        node.attributes
            .insert("format".into(), Attribute::String(b"mxfp4".to_vec()));
    }
    graph.add_input(x);
    graph.add_input(router);
    graph.add_output(y);
    graph.insert_node(node);
    graph
}

#[test]
fn block_matmul_same_shapes_reprepare_when_selected_pool_changes() {
    check_live_context(block_context_graph(false), &[3, 32], 64, 32., None);
}
#[test]
fn block_moe_same_shapes_reprepare_when_selected_pool_changes() {
    check_live_context(block_context_graph(true), &[3, 32], 32, 2048., None);
}

fn check_live_context(
    graph: Graph,
    input_shape: &[usize],
    output_width: usize,
    expected: f32,
    exact_bytes: Option<(usize, usize)>,
) {
    let calls = Arc::new(WorkspaceCallCounts::default());
    let ep = Arc::new(ContextCountingCpu {
        host_probe: None,
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        metadata_queries: Arc::default(),
        workspace_calls: calls.clone(),
    });
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let mut by_width = std::collections::BTreeMap::new();
    for target in [&one, &four, &one, &four] {
        let width = target.current_num_threads();
        let executor = &mut executor;
        let calls = &calls;
        let bytes = target.install(move || {
            let x = Tensor::from_f32(input_shape, &vec![1.; input_shape.iter().product()]).unwrap();
            let router = Tensor::from_f32(&[3, 4], &[0.; 12]).unwrap();
            let inputs = [("x", &x), ("router", &router)];
            let report = executor
                .prepare_with_device_bindings(&inputs, &mut [])
                .unwrap();
            assert!(matches!(
                report,
                crate::WorkspacePreparationReport::Deferred { .. }
            ));
            assert_deferred_collection(executor);
            let before = calls.snapshot();
            let mut requirement = None;
            for iteration in 1..=2 {
                let result = executor.run(&inputs).unwrap();
                assert_eq!(result[0].to_vec_f32(), vec![expected; 3 * output_width]);
                assert_eq!(
                    calls.snapshot(),
                    (
                        before.0 + iteration,
                        before.1 + iteration,
                        before.2 + iteration
                    )
                );
                let bytes = calls.last_request_bytes.load(Ordering::Relaxed);
                assert!(bytes > 0);
                if let Some((one, four)) = exact_bytes {
                    assert_eq!(bytes, if width == 1 { one } else { four });
                }
                assert_eq!(
                    *requirement.get_or_insert(bytes),
                    bytes,
                    "same live pool keeps its precise requirement"
                );
            }
            requirement.unwrap()
        });
        assert_eq!(
            *by_width.entry(width).or_insert(bytes),
            bytes,
            "returning to a pool width must restore its exact live demand"
        );
    }
    assert_ne!(
        by_width[&1], by_width[&4],
        "the fixture must exercise pool-dependent workspace, not only cache keys"
    );
}

/// These are real CPU kernels and the real CPU pool. The wrapper counts EP
/// boundary calls only; it deliberately inherits CPU's absent executor-pressure
/// capability, rather than enabling a different retention path for the test.
#[test]
fn cpu_three_node_runs_share_one_checkout_and_warm_calls_keep_the_original_grant() {
    use nxrt_ir::TensorData;
    use nxrt_memory_api::{DeviceKey, MemoryError};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseAccounting, LeaseLedger, LedgerGovernor, MemoryAuthorityId,
        MemoryLease, PressureRegistry, ProcessMemoryManager,
    };
    use std::sync::atomic::AtomicU64;

    #[derive(Clone, Debug)]
    struct WeightCharges {
        books: Arc<WorkspaceAccounting>,
        bytes: Arc<AtomicU64>,
    }

    impl LeaseAccounting for WeightCharges {
        fn authority_id(&self) -> Option<MemoryAuthorityId> {
            Some(self.books.inner.authority_id(Tier::Host))
        }

        fn try_claim(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
        ) -> std::result::Result<(), MemoryError> {
            assert_eq!(tier, Tier::Host);
            assert_eq!(role, MemoryRole::Weights);
            self.books.try_claim(tier, bytes, role)?;
            self.bytes.fetch_add(bytes, Ordering::Relaxed);
            Ok(())
        }

        fn release(&self, tier: Tier, bytes: u64) {
            assert_eq!(tier, Tier::Host);
            assert!(self.bytes.fetch_sub(bytes, Ordering::Relaxed) >= bytes);
            self.books.release(tier, bytes);
        }
    }

    impl MemoryGovernor for WeightCharges {
        fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
            self.books.inner.authority_id(tier)
        }

        fn pressure_registry(&self, tier: Tier) -> Option<PressureRegistry> {
            self.books.inner.pressure_registry(tier)
        }

        fn reserve(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
            holder: HolderId,
        ) -> std::result::Result<MemoryLease, MemoryError> {
            self.try_claim(tier, bytes, role)?;
            Ok(MemoryLease::new(tier, bytes, role, holder, Arc::new(self.clone())))
        }

        fn available(&self, tier: Tier) -> u64 {
            self.books.inner.available(tier)
        }

        fn used(&self, tier: Tier) -> u64 {
            self.books.inner.used(tier)
        }
    }

    let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 8192, 0)),
        claims: AtomicUsize::new(0),
        returns: AtomicUsize::new(0),
    })));
    let weights = WeightCharges {
        books: Arc::clone(&books.0),
        bytes: Arc::new(AtomicU64::new(0)),
    };
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(&weights, HolderId::new(19)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let calls = Arc::new(WorkspaceCallCounts::default());
    let metadata_queries = Arc::new(AtomicUsize::new(0));
    let ep = Arc::new(ContextCountingCpu {
        host_probe: None,
        cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
        metadata_queries: metadata_queries.clone(),
        workspace_calls: calls.clone(),
    });
    assert!(ep.cpu.workspace_pressure_registry().unwrap().is_none());
    let mut graph = Graph::new();
    graph
        .set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 32]));
    graph.add_input(x);
    let w = graph.create_named_value("w", DataType::Uint8, static_shape([32, 1, 34]));
    let mut bytes = vec![0u8; 32 * 34];
    for block in bytes.chunks_exact_mut(34) {
        block[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
        block[2] = 1;
    }
    graph.set_initializer(
        w,
        WeightRef::Inline(TensorData::from_raw(DataType::Uint8, vec![32, 1, 34], bytes).into()),
    );
    let mut previous = x;
    for index in 0..3 {
        let y = graph.create_named_value(
            format!("y{index}"),
            DataType::Float32,
            static_shape([3, 32]),
        );
        let mut node = Node::new(
            NodeId(index),
            "BlockQuantizedMatMul",
            vec![Some(previous), Some(w)],
            vec![y],
        );
        node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
        for (name, value) in [
            ("K", Attribute::Int(32)),
            ("N", Attribute::Int(32)),
            ("format", Attribute::String(b"q8_0".to_vec())),
            ("activation_arithmetic", Attribute::String(b"q8_0".to_vec())),
            ("block_layout_version", Attribute::Int(2)),
        ] {
            node.attributes.insert(name.into(), value);
        }
        graph.insert_node(node);
        previous = y;
    }
    graph.add_output(previous);
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(calls.snapshot(), (0, 0, 0));
    let input = Tensor::from_f32(&[3, 32], &[127.; 96]).unwrap();
    let run = |executor: &mut Executor| {
        let output = executor.run(&[("x", &input)]).unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].to_vec_f32(), [127.; 96]);
    };
    run(&mut executor);
    assert_eq!(
        calls.snapshot(),
        (1, 1, 3),
        "three actual kernels share one Step owner per execution"
    );
    assert_eq!(metadata_queries.load(Ordering::Relaxed), 3);
    let first = manager.snapshot().unwrap().allocations;
    assert_eq!(first.len(), 1);
    let physical_bytes = first[0].physical_bytes.unwrap();
    assert!(physical_bytes > 0);
    // The same authority also funds derived weights kept by the compiled
    // kernels. Trimming the pool should release only the workspace backing.
    let retained_bytes = weights.bytes.load(Ordering::Relaxed);
    assert!(retained_bytes > 0, "the Q8_0 fixture must retain funded derived weights");
    assert_eq!(books.used(Tier::Host), physical_bytes + retained_bytes);
    let issuer = books.callbacks();
    for iteration in 1..=64 {
        run(&mut executor);
        assert_eq!(
            calls.snapshot(),
            (iteration + 1, iteration + 1, 3 * (iteration + 1))
        );
        assert_eq!(
            books.callbacks(),
            issuer,
            "warm pool borrow/return is not issuer admission/refund"
        );
        assert_eq!(
            metadata_queries.load(Ordering::Relaxed),
            3,
            "warm live refinement must reuse the three compiled metadata plans"
        );
        let current = manager.snapshot().unwrap().allocations;
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].identity, first[0].identity);
    }
    // The completed owner is in the actual CPU pool, available to pressure,
    // rather than hidden in an executor lane with an invented capability.
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), retained_bytes);
    assert_eq!(weights.bytes.load(Ordering::Relaxed), retained_bytes);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
    let after_trim = books.callbacks();
    assert!(after_trim.1 > issuer.1);
    run(&mut executor);
    assert_eq!(calls.snapshot(), (66, 66, 198));
    assert_eq!(
        metadata_queries.load(Ordering::Relaxed),
        3,
        "workspace trim revokes backing, not stable compiled metadata"
    );
    assert!(books.callbacks().0 > after_trim.0);
    let second = manager.snapshot().unwrap().allocations;
    assert_eq!(second.len(), 1);
    assert_ne!(second[0].identity, first[0].identity);
    assert_eq!(books.used(Tier::Host), physical_bytes + retained_bytes);
    assert_eq!(weights.bytes.load(Ordering::Relaxed), retained_bytes);
    drop(executor);
    assert_eq!(weights.bytes.load(Ordering::Relaxed), 0);
    assert_eq!(books.used(Tier::Host), physical_bytes);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn native_no_workspace_nodes_keep_original_unmemoized_dispatch() {
    let metadata_queries = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(WorkspaceCallCounts::default());
    let ep = Arc::new(ContextCountingCpu {
        host_probe: None,
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        metadata_queries: metadata_queries.clone(),
        workspace_calls: calls.clone(),
    });
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor.plan[0].workspace_planning,
        nxrt_ep_api::WorkspacePlanning::None
    );
    let input = Tensor::from_f32(&[2], &[-1., 2.]).unwrap();
    for iteration in 1..=8 {
        assert_eq!(
            executor.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 2.]
        );
        assert_eq!(calls.snapshot(), (0, 0, iteration));
        assert_eq!(
            metadata_queries.load(Ordering::Relaxed),
            0,
            "no declared workspace must not gain entry-memo planning work"
        );
    }
}

#[test]
fn workspace_metadata_memo_hits_allocate_no_host_storage() {
    let cpu = CpuExecutionProvider::new().unwrap();
    let metadata_queries = Arc::new(AtomicUsize::new(0));
    let node = Node::new(NodeId(0), "Relu", vec![Some(ValueId(0))], vec![ValueId(1)]);
    let compiled = CachedKernel::new(Box::new(ContextCountingKernel {
        inner: cpu.get_kernel(&node, &[vec![1]], 17).unwrap(),
        metadata_queries: metadata_queries.clone(),
        workspace_calls: Arc::default(),
    }));
    let metadata = [TensorMetadata::new(DataType::Float32, &[1], true)];
    let outputs = [OutputMetadata::tensor(DataType::Float32, &[1])];
    let context = cpu.workspace_preparation_context().read();
    let (preparation, cold) = count_host_allocations(|| {
        compiled
            .workspace_preparation(context, &metadata, &outputs)
            .unwrap()
    });
    assert!(
        cold > 0,
        "cold owned metadata is a positive allocator-observer control"
    );
    let ((), warm) = count_host_allocations(|| {
        for _ in 0..128 {
            assert_eq!(
                compiled
                    .workspace_preparation(context, &metadata, &outputs)
                    .unwrap(),
                preparation
            );
        }
    });
    assert_eq!(warm, 0);
    assert_eq!(metadata_queries.load(Ordering::Relaxed), 1);
}

#[test]
fn native_deferred_memo_keeps_one_kernel_while_actual_packed_strides_change() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let calls = Arc::new(WorkspaceCallCounts::default());
            let metadata_queries = Arc::new(AtomicUsize::new(0));
            let ep = Arc::new(ContextCountingCpu {
                host_probe: None,
                cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
                metadata_queries: metadata_queries.clone(),
                workspace_calls: calls.clone(),
            });
            let mut graph = block_context_graph(true);
            let w1 = graph.node(NodeId(0)).inputs()[2].unwrap();
            // Use runtime weight storage and expose the same logical output so
            // fixed-stride device bindings can lend the source.
            graph.remove_initializer(w1);
            graph.add_input(w1);
            graph.add_output(w1);
            let mut executor = crate::executor::session_build::build(
                graph,
                Arc::new(WeightStore::new()),
                ep,
                None,
                None,
                &Default::default(),
            )
            .unwrap();
            let x = Tensor::from_f32(&[3, 32], &[1.; 96]).unwrap();
            let router = Tensor::from_f32(&[3, 4], &[0.; 12]).unwrap();
            let codes = (0..4 * 64)
                .flat_map(|_| std::iter::once(127u8).chain([0x22; 16]))
                .collect::<Vec<_>>();
            let contiguous = Tensor::from_raw(DataType::Uint8, vec![4, 64, 1, 17], &codes).unwrap();
            let mut binding = executor
                .allocate_device_binding_fixed_strides(
                    "w1".into(),
                    "w1".into(),
                    DataType::Uint8,
                    vec![4, 64, 1, 34],
                    vec![4, 64, 1, 17],
                )
                .unwrap();
            let physical = codes
                .chunks_exact(17)
                .flat_map(|block| block.iter().copied().chain([0xa5; 17]))
                .collect::<Vec<_>>();
            binding.write_bytes(0, &physical).unwrap();
            let mut base = None;
            let mut misses = None;
            for (index, strided) in [false, true, false, true].into_iter().enumerate() {
                let actual = if strided {
                    executor
                        .run_with_device_bindings(
                            &[("x", &x), ("router", &router)],
                            std::slice::from_mut(&mut binding),
                        )
                        .unwrap()[0]
                        .as_ref()
                        .unwrap()
                        .to_vec_f32()
                } else {
                    executor
                        .run(&[("x", &x), ("router", &router), ("w1", &contiguous)])
                        .unwrap()[0]
                        .to_vec_f32()
                };
                assert_eq!(actual, [2048.; 96]);
                let requested = calls.last_request_bytes.load(Ordering::Relaxed);
                let base = *base.get_or_insert(requested);
                assert_eq!(requested, base + if strided { 64 * 17 } else { 0 });
                assert_eq!(
                    metadata_queries.load(Ordering::Relaxed),
                    1,
                    "actual strides must refine a cached Deferred result, not replace metadata"
                );
                let current = executor.cache.stats().misses;
                assert_eq!(
                    *misses.get_or_insert(current),
                    current,
                    "all layouts must execute the same compiled kernel"
                );
                assert_eq!(calls.snapshot(), (index + 1, index + 1, index + 1));
            }
        });
}

#[test]
fn preferred_workspace_reaches_cpu_but_minimum_fit_never_replaces_a_live_lane() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        CapacityRange, HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryLimits, ProcessMemoryManager,
    };
    for budget in [16, 48, 96] {
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            budget,
            0,
        )));
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: budget,
            ..ProcessMemoryLimits::UNLIMITED
        })
        .unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let memory =
            nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(77))
                .unwrap();
        let resources = nxrt_ep_cpu::CpuMemoryResources::new(memory, Default::default())
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
        let calls = Arc::new(WorkspaceCallCounts::default());
        let provider = ContextCountingCpu {
            host_probe: None,
            cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
            metadata_queries: Arc::new(AtomicUsize::new(0)),
            workspace_calls: calls.clone(),
        };
        let mut slot = None;
        let request = nxrt_ep_api::WorkspaceRequirement {
            capacity: CapacityRange::new(16, 96).unwrap(),
            alignment: 16,
            ..nxrt_ep_api::WorkspaceRequirement::NONE
        };
        Executor::reserve_prepared_workspace(&provider, &mut slot, request).unwrap();
        assert_eq!(slot.as_ref().unwrap().bytes as u64, budget);
        let identity = slot
            .as_ref()
            .unwrap()
            .buffer
            .managed_owner()
            .unwrap()
            .identity();
        let later = nxrt_ep_api::WorkspaceRequirement {
            capacity: CapacityRange::new(8, 192).unwrap(),
            ..request
        };
        for _ in 0..1024 {
            Executor::reserve_prepared_workspace(&provider, &mut slot, later).unwrap();
            assert_eq!(
                slot.as_ref()
                    .unwrap()
                    .buffer
                    .managed_owner()
                    .unwrap()
                    .identity(),
                identity
            );
        }
        assert_eq!(calls.checkouts.load(Ordering::Relaxed), 1);
        assert_eq!(books.used(Tier::Host), budget);
        assert_eq!(manager.process_used(Tier::Host), budget);
        provider
            .deallocate_workspace(slot.take().unwrap().buffer)
            .unwrap();
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn partial_collection_memo_skips_deferred_queries_until_execution_context_changes() {
    let queries = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(WorkspaceCallCounts::default());
    let provider = Arc::new(ContextCountingCpu {
        host_probe: None,
        cpu: CpuExecutionProvider::new().unwrap(),
        metadata_queries: queries.clone(),
        workspace_calls: calls.clone(),
    });
    let mut executor = crate::executor::session_build::build(
        block_context_graph(false),
        Arc::new(WeightStore::new()),
        provider,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let x = Tensor::from_f32(&[3, 32], &[1.; 96]).unwrap();
    let router = Tensor::from_f32(&[3, 4], &[0.; 12]).unwrap();
    let inputs = [("x", &x), ("router", &router)];
    assert!(
        executor
            .prepare_with_device_bindings(&inputs, &mut [])
            .unwrap()
            .require_complete()
            .is_err()
    );
    assert_deferred_collection(&executor);
    let cold = queries.load(Ordering::Relaxed);
    assert!(cold > 0);
    for _ in 0..32 {
        assert!(
            executor
                .prepare_with_device_bindings(&inputs, &mut [])
                .unwrap()
                .require_complete()
                .is_err()
        );
        assert_deferred_collection(&executor);
    }
    assert_eq!(
        queries.load(Ordering::Relaxed),
        cold,
        "a Partial collection is reusable metadata, not a request to repeat every Deferred query"
    );
    assert_eq!(calls.checkouts.load(Ordering::Relaxed), 0);
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            assert!(
                executor
                    .prepare_with_device_bindings(&inputs, &mut [])
                    .unwrap()
                    .require_complete()
                    .is_err()
            );
        });
    assert!(
        queries.load(Ordering::Relaxed) > cold,
        "changed execution context must invalidate Partial just as it invalidates Complete metadata"
    );
    assert_deferred_collection(&executor);
}

struct HostAdmissionProbeState {
    max_compile_elements: Option<usize>,
    compiled_shapes: std::sync::Mutex<Vec<Vec<usize>>>,
    unknown_later: bool,
    preference: Option<u64>,
    upgrade_calls: AtomicUsize,
    executed_bytes: std::sync::Mutex<Vec<usize>>,
    books: Arc<WorkspaceCountingAuthority>,
    pending: std::sync::Mutex<Option<nxrt_memory_governor::MemoryLease>>,
    cached: std::sync::Mutex<Option<HostAdmissionProbeWeights>>,
    offers: std::sync::Mutex<Vec<(usize, Option<u64>)>>,
}
struct HostAdmissionProbeWeights {
    payload: Vec<f32>,
    _lease: nxrt_memory_governor::MemoryLease,
}
struct HostAdmissionProbeKernel {
    state: Arc<HostAdmissionProbeState>,
    cold_site: bool,
}
impl HostAdmissionProbeKernel {
    fn ready_decision(
        &self,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::HostAdmissionDecision> {
        use nxrt_ep_api::{HostAdmissionDecision, HostAdmissionRequirement};
        Ok(match self.state.preference {
            Some(bytes) => HostAdmissionDecision::ReadyWithPreference(
                HostAdmissionRequirement::new(WorkspaceRequirement {
                    capacity: nxrt_ep_api::CapacityRange::exact(bytes),
                    ..self.requirement()
                })?,
            ),
            None => HostAdmissionDecision::Ready,
        })
    }
    fn requirement(&self) -> WorkspaceRequirement {
        WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::exact(if self.cold_site {
                8
            } else {
                64
            }),
            alignment: 16,
            lifetime: WorkspaceLifetime::StepScoped,
        }
    }
}
impl Kernel for HostAdmissionProbeKernel {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspacePreparation> {
        Ok(if self.cold_site || self.state.unknown_later {
            nxrt_ep_api::WorkspacePreparation::Deferred
        } else {
            nxrt_ep_api::WorkspacePreparation::Ready(self.requirement())
        })
    }
    fn workspace_requirement_for_execution(
        &self,
        _: &[TensorView],
        _: &[TensorMut],
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
        _: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        Ok(if self.cold_site {
            nxrt_ep_api::WorkspaceExecutionPreparation::HostAdmission(
                nxrt_ep_api::HostAdmissionRequirement::new(self.requirement())?,
            )
        } else {
            nxrt_ep_api::WorkspaceExecutionPreparation::Ready(self.requirement())
        })
    }
    fn prepare_host_workspace_admission(
        &self,
        _: &[TensorView],
        offer: nxrt_ep_api::HostWorkspaceOffer,
        attempt: nxrt_ep_api::HostAdmissionAttempt,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::HostAdmissionDecision> {
        use nxrt_ep_api::{HostAdmissionAttempt, HostAdmissionDecision};
        self.state.offers.lock().unwrap().push((
            offer.bytes(),
            offer
                .tight_target()
                .map(|t| t.requirement().capacity.minimum()),
        ));
        if self.state.cached.lock().unwrap().is_some() {
            return self.ready_decision();
        }
        assert!(self.state.pending.lock().unwrap().is_none());
        match self.state.books.reserve(
            Tier::Host,
            160,
            MemoryRole::Weights,
            nxrt_memory_governor::HolderId::new(91),
        ) {
            Ok(lease) => {
                *self.state.pending.lock().unwrap() = Some(lease);
                self.ready_decision()
            }
            Err(
                nxrt_memory_api::MemoryError::TierExhausted { .. }
                | nxrt_memory_api::MemoryError::CapacityUnavailable { .. },
            ) if attempt == HostAdmissionAttempt::CurrentOwner
                && offer.tight_target().is_some() =>
            {
                Ok(HostAdmissionDecision::RetryTightMinimum)
            }
            Err(error) => Err(EpError::Memory(error)),
        }
    }
    fn discard_host_workspace_admission(&self) {
        drop(self.state.pending.lock().unwrap().take());
    }
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        panic!("Session must dispatch the workspace-aware probe")
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        let workspace = workspace.expect("probe requires real workspace backing");
        self.state
            .executed_bytes
            .lock()
            .unwrap()
            .push(workspace.bytes());
        assert!(workspace.bytes() as u64 >= self.requirement().capacity.minimum());
        assert_eq!(inputs[0].shape.len(), 1);
        assert_eq!(inputs[0].shape, outputs[0].shape);
        let increment = if self.cold_site {
            if self.state.cached.lock().unwrap().is_none() {
                let lease = self
                    .state
                    .pending
                    .lock()
                    .unwrap()
                    .take()
                    .expect("payload must be funded first");
                let mut payload = Vec::new();
                payload.try_reserve_exact(40).map_err(|e| {
                    EpError::KernelFailed(format!("Host probe weights allocation failed: {e}"))
                })?;
                payload.resize(40, 1f32);
                assert_eq!(payload.capacity() * std::mem::size_of::<f32>(), 160);
                *self.state.cached.lock().unwrap() = Some(HostAdmissionProbeWeights {
                    payload,
                    _lease: lease,
                });
            }
            self.state
                .cached
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .payload
                .iter()
                .sum::<f32>()
                / 40.
        } else {
            1.
        };
        for index in 0..inputs[0].shape[0] {
            // Session validates these contiguous Float32 views against their owned backing.
            unsafe {
                outputs[0]
                    .data_ptr_mut::<f32>()
                    .add(index)
                    .write(inputs[0].data_ptr::<f32>().add(index).read() + increment);
            }
        }
        Ok(())
    }
}

#[test]
fn session_host_admission_preserves_later_workspace_and_warm_weights_avoid_quota() {
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
    };
    for (later_node, unknown_later, explicit_prepare) in [
        (false, false, true),
        (true, false, true),
        (true, true, true),
        (false, false, false),
        (true, false, false),
        (true, true, false),
    ] {
        let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
            inner: LedgerGovernor::new(LeaseLedger::new_for_device(
                nxrt_memory_api::DeviceKey::HOST,
                0,
                256,
                0,
            )),
            claims: AtomicUsize::new(0),
            returns: AtomicUsize::new(0),
        })));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = nxrt_ep_cpu::CpuMemoryResources::new(
            nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(31))
                .unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let state = Arc::new(HostAdmissionProbeState {
            max_compile_elements: None,
            compiled_shapes: Default::default(),
            unknown_later,
            preference: None,
            upgrade_calls: Default::default(),
            executed_bytes: Default::default(),
            books: books.clone(),
            pending: Default::default(),
            cached: Default::default(),
            offers: Default::default(),
        });
        let calls = Arc::new(WorkspaceCallCounts::default());
        let ep = Arc::new(ContextCountingCpu {
            host_probe: Some(state.clone()),
            cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
            metadata_queries: Default::default(),
            workspace_calls: calls.clone(),
        });
        // A completed earlier workload leaves a physically funded oversized slot.
        let history = ep
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact(128),
                16,
                MemoryRole::Workspace { step_scoped: true },
            )
            .unwrap();
        ep.deallocate_workspace(history).unwrap();
        assert_eq!(manager.process_used(Tier::Host), 128);
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let input = graph.create_named_value("input", DataType::Float32, static_shape([4]));
        graph.add_input(input);
        let mut value = input;
        for id in 0..if later_node { 2 } else { 1 } {
            let output =
                graph.create_named_value(format!("out_{id}"), DataType::Float32, static_shape([4]));
            graph.insert_node(Node::new(
                NodeId(id),
                "Identity",
                vec![Some(value)],
                vec![output],
            ));
            value = output;
        }
        graph.add_output(value);
        let metadata_queries = ep.metadata_queries.clone();
        let mut executor = crate::executor::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            ep,
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let input = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
        if explicit_prepare {
            let report = executor
                .prepare_with_device_bindings(&[("input", &input)], &mut [])
                .unwrap();
            assert!(matches!(
                report,
                WorkspacePreparationReport::Deferred { .. }
            ));
        } else {
            assert!(executor.workspace_collection_memo.is_none());
        }
        if unknown_later {
            let error = executor.run(&[("input", &input)]).unwrap_err();
            assert!(error.to_string().contains("160"), "{error}");
            assert_eq!(
                *state.offers.lock().unwrap(),
                [(128, None)],
                "another unresolved site cannot authorize retirement of the shared lane"
            );
            assert_eq!(manager.process_used(Tier::Host), 128);
            assert_eq!(books.used(Tier::Host), 128);
            assert!(state.pending.lock().unwrap().is_none());
            assert!(state.cached.lock().unwrap().is_none());
            drop(executor);
            drop(state);
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(manager.process_used(Tier::Host), 0);
            continue;
        }
        let output = executor.run(&[("input", &input)]).unwrap();
        let increment: f32 = if later_node { 2. } else { 1. };
        assert_eq!(
            output[0].as_bytes(),
            [
                1. + increment,
                2. + increment,
                3. + increment,
                4. + increment
            ]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
        );
        drop(output);
        let target = if later_node { 64 } else { 8 };
        assert_eq!(
            *state.offers.lock().unwrap(),
            [(128, Some(target)), (target as usize, None)]
        );
        assert_eq!(books.used(Tier::Host), target + 160);
        assert_eq!(manager.process_used(Tier::Host), target);
        assert!(state.pending.lock().unwrap().is_none());
        let queries = metadata_queries.load(Ordering::Relaxed);
        let callbacks = books.callbacks();
        let workspace_calls = calls.snapshot();
        for round in 0..16 {
            let input = Tensor::from_f32(&[4], &[round as f32; 4]).unwrap();
            let output = executor.run(&[("input", &input)]).unwrap();
            assert_eq!(
                output[0].as_bytes(),
                (round as f32 + increment).to_le_bytes().repeat(4)
            );
        }
        assert_eq!(
            books.callbacks(),
            callbacks,
            "warm execution must not negotiate or return weight/workspace quota"
        );
        assert_eq!(
            calls.snapshot().0 - workspace_calls.0,
            16,
            "each Run checks out one pooled lane; later nodes must fit without another checkout"
        );
        assert_eq!(
            metadata_queries.load(Ordering::Relaxed),
            queries,
            "warm automatic metadata hits must not re-query kernels"
        );
        assert_deferred_collection(&executor);
        drop(executor);
        drop(state);
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn session_optional_upgrade_runs_after_weights_and_preserves_scope_minimum() {
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
    };
    for (budget, borrowed, pressure_bytes) in [
        (256, None, 0),
        (512, None, 0),
        (512, None, 200),
        (512, Some(WorkspaceReplacement::Allowed), 0),
        (512, Some(WorkspaceReplacement::CapturePinned), 0),
    ] {
        let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
            inner: LedgerGovernor::new(LeaseLedger::new_for_device(
                nxrt_memory_api::DeviceKey::HOST,
                0,
                budget,
                0,
            )),
            claims: AtomicUsize::new(0),
            returns: AtomicUsize::new(0),
        })));
        let mut pressure = (pressure_bytes != 0).then(|| {
            books
                .reserve(
                    Tier::Host,
                    pressure_bytes,
                    MemoryRole::Weights,
                    HolderId::new(92),
                )
                .unwrap()
        });
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = nxrt_ep_cpu::CpuMemoryResources::new(
            nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(31))
                .unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let state = Arc::new(HostAdmissionProbeState {
            max_compile_elements: None,
            compiled_shapes: Default::default(),
            unknown_later: false,
            preference: Some(128),
            upgrade_calls: Default::default(),
            executed_bytes: Default::default(),
            books: books.clone(),
            pending: Default::default(),
            cached: Default::default(),
            offers: Default::default(),
        });
        let ep: Arc<dyn ExecutionProvider> = Arc::new(ContextCountingCpu {
            host_probe: Some(state.clone()),
            cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
            metadata_queries: Default::default(),
            workspace_calls: Default::default(),
        });
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let input = graph.create_named_value("input", DataType::Float32, static_shape([4]));
        graph.add_input(input);
        let middle = graph.create_named_value("middle", DataType::Float32, static_shape([4]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(input)],
            vec![middle],
        ));
        graph.insert_node(Node::new(
            NodeId(1),
            "Identity",
            vec![Some(middle)],
            vec![output],
        ));
        graph.add_output(output);
        let mut executor = crate::executor::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            ep.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let input = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
        let mut parent_step = None;
        let output_bytes = if let Some(replacement) = borrowed {
            let mut allocation = ep
                .allocate_workspace(
                    nxrt_ep_api::CapacityRange::exact(64),
                    16,
                    MemoryRole::Workspace { step_scoped: true },
                )
                .unwrap();
            let identity = allocation.managed_owner().unwrap().identity();
            // SAFETY: exclusive completed Host backing, 64 bytes fully owned here.
            unsafe {
                allocation.as_mut_ptr().cast::<u8>().write_bytes(0x3c, 64);
            }
            parent_step = Some(PreparedWorkspace::from_buffer(allocation));
            let mut persistent = None;
            let mut completion = WorkspaceCompletion::Pending;
            let owned = HashMap::new();
            let scoped = HashMap::new();
            let source = ExternalBindings::default();
            let scope = ChildCaptureScope {
                owned: &owned,
                scoped: &scoped,
                source: &source,
            };
            let result = {
                let mut loan = ChildWorkspaceLoan::new(
                    &mut executor,
                    ParentWorkspaces {
                        floors: Default::default(),
                        persistent: &mut persistent,
                        step: &mut parent_step,
                        completion: &mut completion,
                        replacement,
                        provider: &ep,
                    },
                )
                .unwrap();
                loan.run(&[("input", &input)], &scope).unwrap()[0]
                    .as_ref()
                    .unwrap()
                    .as_tensor()
                    .unwrap()
                    .as_bytes()
                    .to_vec()
            };
            let parent = parent_step.as_ref().unwrap();
            assert_eq!(
                parent.buffer.managed_owner().unwrap().identity(),
                identity,
                "child optional upgrade must not replace the parent's owner even with ample quota"
            );
            // SAFETY: the real loan ended; the same live owner is back in the parent slot.
            assert!(
                unsafe { std::slice::from_raw_parts(parent.buffer.as_ptr().cast::<u8>(), 64) }
                    .iter()
                    .all(|byte| *byte == 0x3c)
            );
            assert!(executor.workspaces.active().unwrap().is_empty());
            assert!(executor.parent_workspace_policy.is_none());
            result
        } else {
            let report = executor
                .prepare_with_device_bindings(&[("input", &input)], &mut [])
                .unwrap();
            assert!(matches!(
                report,
                WorkspacePreparationReport::Deferred { .. }
            ));
            executor.run(&[("input", &input)]).unwrap()[0]
                .as_bytes()
                .to_vec()
        };
        assert_eq!(
            output_bytes,
            [3f32, 4., 5., 6.]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        let bytes = if budget == 256 || borrowed.is_some() || pressure_bytes != 0 {
            64
        } else {
            128
        };
        assert_eq!(
            *state.executed_bytes.lock().unwrap(),
            [bytes, bytes],
            "both cold site and later site retain the complete execution scope"
        );
        assert_eq!(books.used(Tier::Host), bytes as u64 + 160 + pressure_bytes);
        assert_eq!(manager.process_used(Tier::Host), bytes as u64);
        assert!(state.pending.lock().unwrap().is_none());
        if borrowed.is_none() {
            assert!(
                !executor.pin_workspace_lane,
                "exercise ordinary unpinned CPU pool recycling"
            );
            let callbacks = books.callbacks();
            let calls = state.upgrade_calls.load(Ordering::Relaxed);
            assert_eq!(calls, 1);
            for _ in 0..128 {
                assert_eq!(
                    executor.run(&[("input", &input)]).unwrap()[0].as_bytes(),
                    [3f32, 4., 5., 6.]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>()
                );
            }
            assert_eq!(
                state.upgrade_calls.load(Ordering::Relaxed),
                calls,
                "stable refusal must not reach the provider each token"
            );
            assert_eq!(
                books.callbacks(),
                callbacks,
                "stable runs must not negotiate or return any weight/workspace quota"
            );
            if pressure.take().is_some() {
                let report = executor
                    .prepare_with_device_bindings(&[("input", &input)], &mut [])
                    .unwrap();
                assert!(matches!(
                    report,
                    WorkspacePreparationReport::Deferred { .. }
                ));
                drop(executor.run(&[("input", &input)]).unwrap());
                assert_eq!(
                    state.upgrade_calls.load(Ordering::Relaxed),
                    calls + 1,
                    "explicit preparation re-arms the same owner's optional negotiation"
                );
                assert_eq!(manager.process_used(Tier::Host), 128);
                assert_eq!(books.used(Tier::Host), 288);
            }
        } else {
            assert_eq!(state.upgrade_calls.load(Ordering::Relaxed), 0);
        }
        drop(pressure);
        if let Some(parent) = parent_step.take() {
            ep.deallocate_workspace(parent.buffer).unwrap();
        }
        drop(executor);
        drop(ep);
        drop(state);
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn inherited_parent_floor_is_restored_before_a_nested_host_weight_ticket() {
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
    };
    let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(
            nxrt_memory_api::DeviceKey::HOST,
            0,
            256,
            0,
        )),
        claims: AtomicUsize::new(0),
        returns: AtomicUsize::new(0),
    })));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(31))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let state = Arc::new(HostAdmissionProbeState {
        max_compile_elements: None,
        compiled_shapes: Default::default(),
        unknown_later: false,
        preference: None,
        upgrade_calls: Default::default(),
        executed_bytes: Default::default(),
        books: books.clone(),
        pending: Default::default(),
        cached: Default::default(),
        offers: Default::default(),
    });
    let ep = Arc::new(ContextCountingCpu {
        host_probe: Some(state.clone()),
        cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
        metadata_queries: Default::default(),
        workspace_calls: Default::default(),
    });
    let mut body = Graph::new();
    body.set_opset_import(String::new(), 17);
    let capture = body.create_named_value("input", DataType::Float32, static_shape([4]));
    let output = body.create_named_value("body_output", DataType::Float32, static_shape([4]));
    body.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(capture)],
        vec![output],
    ));
    body.add_output(output);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([4]));
    graph.add_input(input);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    graph.add_input(condition);
    let middle = graph.create_named_value("middle", DataType::Float32, static_shape([4]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![middle],
    ));
    graph
        .set_subgraph(NodeId(0), "then_branch", body.clone());
    graph
        .set_subgraph(NodeId(0), "else_branch", body);
    graph.insert_node(Node::new(
        NodeId(1),
        "Identity",
        vec![Some(middle)],
        vec![output],
    ));
    graph.add_output(output);
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let inputs = [("input", &input), ("condition", &condition)];
    let report = executor
        .prepare_with_device_bindings(&inputs, &mut [])
        .unwrap();
    assert!(matches!(
        report,
        WorkspacePreparationReport::Deferred { .. }
    ));
    assert_eq!(report.known().step().capacity.minimum(), 64);
    // Metadata survives genuine physical retirement; no owner remains to hide
    // an omitted enclosing lower bound when the child first fits its lane.
    executor.release_workspaces().unwrap();
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
    let output = executor.run(&inputs).unwrap();
    assert_eq!(
        output[0].as_bytes(),
        [3f32, 4., 5., 6.]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    );
    drop(output);
    assert_eq!(
        *state.offers.lock().unwrap(),
        [(64, None)],
        "the child minimum is 8, but its enclosing known 64 must be physically restored before weights are funded"
    );
    assert_eq!(*state.executed_bytes.lock().unwrap(), [64, 64]);
    assert_eq!(books.used(Tier::Host), 224);
    assert_deferred_collection(&executor);
    drop(executor);
    drop(state);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn automatic_run_metadata_tracks_dynamic_block_shapes_without_explicit_prepare() {
    for overridable_weight in [false, true] {
        let queries = Arc::new(AtomicUsize::new(0));
        let ep = Arc::new(ContextCountingCpu {
            host_probe: None,
            cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
            metadata_queries: queries.clone(),
            workspace_calls: Default::default(),
        });
        let mut graph = block_context_graph(false);
        let rows = graph.create_symbol(None);
        for name in ["x", "router", "y"] {
            let value = graph
                .values()
                .iter()
                .find(|(_, value)| value.name.as_deref() == Some(name))
                .map(|(id, _)| id)
                .unwrap();
            graph.value_mut(value).set_dim(0, Dim::Symbolic(rows));
        }
        if overridable_weight {
            let weight = graph
                .values()
                .iter()
                .find(|(_, value)| value.name.as_deref() == Some("w1"))
                .map(|(id, _)| id)
                .unwrap();
            graph.add_input(weight);
        }
        let mut executor = crate::executor::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            ep,
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let mut pointer = None;
        let mut previous = None;
        let mut previous_queries = 0;
        for count in [1, 2, 2, 3, 1, 1] {
            let x = Tensor::from_f32(&[count, 32], &vec![1.; count * 32]).unwrap();
            let router = Tensor::from_f32(&[count, 4], &vec![0.; count * 4]).unwrap();
            let visits = workspace_summary_visits_for_test();
            let output = executor.run(&[("x", &x), ("router", &router)]).unwrap();
            assert_eq!(output[0].to_vec_f32(), vec![32.; count * 64]);
            if overridable_weight {
                assert!(
                    executor.workspace_collection_memo.is_none(),
                    "mutable initializer inputs must not trigger repeated cold collections"
                );
            } else {
                let memo = executor.workspace_collection_memo.as_ref().unwrap();
                assert_eq!(
                    *pointer.get_or_insert(Arc::as_ptr(memo)),
                    Arc::as_ptr(memo),
                    "dynamic roots patch the existing metadata collection"
                );
                assert_eq!(memo.collected.dependencies.binding(rows), Some(Some(count)));
                assert!(executor.workspace_refresh.is_current());
                if previous.is_some() {
                    assert_eq!(
                        workspace_summary_visits_for_test(),
                        visits,
                        "Deferred block metadata retains its summary without a full fold"
                    );
                }
            }
            let current_queries = queries.load(Ordering::Relaxed);
            if previous == Some(count) {
                assert_eq!(
                    current_queries, previous_queries,
                    "unchanged Runs reuse compiled metadata"
                );
            }
            previous = Some(count);
            previous_queries = current_queries;
        }
    }
}

#[test]
fn actual_if_child_metadata_protects_later_minimum_without_retiring_unknown_parent() {
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
    };
    for initial_bytes in [8, 128] {
        let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
            inner: LedgerGovernor::new(LeaseLedger::new_for_device(
                nxrt_memory_api::DeviceKey::HOST,
                0,
                256,
                0,
            )),
            claims: Default::default(),
            returns: Default::default(),
        })));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = nxrt_ep_cpu::CpuMemoryResources::new(
            nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(31))
                .unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let state = Arc::new(HostAdmissionProbeState {
            max_compile_elements: None,
            compiled_shapes: Default::default(),
            unknown_later: false,
            preference: None,
            upgrade_calls: Default::default(),
            executed_bytes: Default::default(),
            books: books.clone(),
            pending: Default::default(),
            cached: Default::default(),
            offers: Default::default(),
        });
        let queries = Arc::new(AtomicUsize::new(0));
        let ep = Arc::new(ContextCountingCpu {
            host_probe: Some(state.clone()),
            cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
            metadata_queries: queries.clone(),
            workspace_calls: Default::default(),
        });
        let mut body = Graph::new();
        let captured = body.create_named_value("input", DataType::Float32, static_shape([4]));
        let middle = body.create_named_value("middle", DataType::Float32, static_shape([4]));
        let result = body.create_named_value("result", DataType::Float32, static_shape([4]));
        body.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(captured)],
            vec![middle],
        ));
        body.insert_node(Node::new(
            NodeId(1),
            "Identity",
            vec![Some(middle)],
            vec![result],
        ));
        body.add_output(result);
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let input = graph.create_named_value("input", DataType::Float32, static_shape([4]));
        let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
        graph.add_input(input);
        graph.add_input(condition);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(condition)],
            vec![output],
        ));
        graph
            .set_subgraph(NodeId(0), "then_branch", body.clone());
        graph
            .set_subgraph(NodeId(0), "else_branch", body);
        let mut executor = crate::executor::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            ep.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        assert!(
            !executor.has_workspace_metadata,
            "the enclosing If has no leaf metadata site"
        );
        let allocation = ep
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact(initial_bytes),
                16,
                MemoryRole::Workspace { step_scoped: true },
            )
            .unwrap();
        executor.workspaces.active_mut().step = Some(PreparedWorkspace::from_buffer(allocation));
        let input = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
        let inputs = [("input", &input), ("condition", &condition)];
        let result = executor.run(&inputs);
        assert!(
            executor.workspace_collection_memo.is_none(),
            "child facts do not certify the enclosing graph"
        );
        assert_eq!(
            executor.subgraph_execs.len(),
            1,
            "the unselected branch is never built or queried"
        );
        let child = &executor.subgraph_execs[&(NodeId(0), "then_branch".into())].compiled[0].exec;
        assert!(
            child.workspace_collection_memo.is_some(),
            "proof belongs to the actually selected child executor cache"
        );
        assert_eq!(
            queries.load(Ordering::Relaxed),
            2,
            "only the selected child's two compiled kernels are queried"
        );
        if initial_bytes == 128 {
            let error = result.unwrap_err();
            assert!(error.to_string().contains("160"), "{error}");
            assert_eq!(
                *state.offers.lock().unwrap(),
                [(128, None)],
                "an unknown parent cannot grant Tight even when the child resolves its own scope"
            );
            assert!(state.cached.lock().unwrap().is_none());
        } else {
            assert_eq!(result.unwrap()[0].to_vec_f32(), [3., 4., 5., 6.]);
            assert_eq!(
                *state.offers.lock().unwrap(),
                [(64, None)],
                "later-child minimum is restored before the first cold weight request"
            );
            let callbacks = books.callbacks();
            for _ in 0..8 {
                assert_eq!(
                    executor.run(&inputs).unwrap()[0].to_vec_f32(),
                    [3., 4., 5., 6.]
                );
            }
            assert_eq!(queries.load(Ordering::Relaxed), 2);
            assert_eq!(
                books.callbacks(),
                callbacks,
                "warm child metadata and loans do not negotiate quota"
            );
        }
        drop(executor);
        drop(ep);
        drop(state);
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[derive(Clone, Copy, Debug)]
enum ControlFlowMoEKind {
    QMoE,
    Block,
}
impl ControlFlowMoEKind {
    fn width(self) -> usize {
        match self {
            Self::QMoE => 16,
            Self::Block => 32,
        }
    }
    fn factor(self) -> f32 {
        match self {
            Self::QMoE => 512.,
            Self::Block => 2048.,
        }
    }
    fn assert_warm_callbacks(self, before: (usize, usize), after: (usize, usize)) {
        // Inline legacy QMoE reuses one governed transient allowance for
        // its two serial experts in each of two steps in four warm Runs.
        // Its offload cache only accepts eligible mapped banks. BlockMoE's
        // immutable inline banks use the dense retention cache instead.
        let transient = match self {
            Self::QMoE => 2 * 4,
            Self::Block => 0,
        };
        assert_eq!(
            after,
            (before.0 + transient, before.1 + transient),
            "{self:?}"
        );
    }
}

fn moe_control_flow_workspace_graph(op: &str, kind: ControlFlowMoEKind) -> Graph {
    let mut body = match kind {
        ControlFlowMoEKind::QMoE => qmoe_context_graph(),
        ControlFlowMoEKind::Block => block_context_graph(true),
    };
    let [x, router, y] = ["x", "router", "y"].map(|name| {
        body.values()
            .iter()
            .find(|(_, value)| value.name.as_deref() == Some(name))
            .unwrap()
            .0
    });
    let body_rows = body.create_symbol(None);
    for value in [x, router, y] {
        body.value_mut(value).set_dim(0, Dim::Symbolic(body_rows));
    }
    if op == "Loop" {
        let iteration = body.create_named_value("iteration", DataType::Int64, static_shape([]));
        let condition = body.create_named_value("continue", DataType::Bool, static_shape([]));
        body.set_inputs(vec![iteration, condition, x, router]);
        body.set_outputs(vec![condition, y, router]);
    }
    let mut graph = Graph::new();
    graph.set_opset_imports(body.opset_imports().clone());
    graph.set_opset_import(String::new(), 24);
    let rows = graph.create_symbol(None);
    let shape = |width| {
        if op == "Loop" {
            vec![Dim::Symbolic(rows), Dim::Static(width)]
        } else {
            vec![Dim::Static(2), Dim::Symbolic(rows), Dim::Static(width)]
        }
    };
    let input = graph.create_named_value("input", DataType::Float32, shape(kind.width()));
    let router_input = graph.create_named_value("router", DataType::Float32, shape(4));
    graph.add_input(input);
    graph.add_input(router_input);
    let output = graph.create_named_value("output", DataType::Float32, shape(kind.width()));
    graph.add_output(output);
    let mut inputs = Vec::new();
    let mut outputs = vec![output];
    if op == "Loop" {
        for (name, dtype, bytes) in [
            ("trip_count", DataType::Int64, 2i64.to_le_bytes().to_vec()),
            ("condition", DataType::Bool, vec![1]),
        ] {
            let value = graph.create_named_value(name, dtype, static_shape([]));
            graph.set_initializer(
                value,
                WeightRef::Inline(
                    nxrt_ir::TensorData::from_raw(dtype, vec![], bytes).into(),
                ),
            );
            inputs.push(Some(value));
        }
        outputs.push(graph.create_named_value("final_router", DataType::Float32, shape(4)));
    }
    inputs.extend([Some(input), Some(router_input)]);
    let mut node = Node::new(NodeId(0), op, inputs, outputs);
    if op == "Scan" {
        node.attributes
            .insert("num_scan_inputs".into(), Attribute::Int(2));
        node.attributes
            .insert("scan_input_axes".into(), Attribute::Ints(vec![0, 0]));
        node.attributes
            .insert("scan_output_axes".into(), Attribute::Ints(vec![0]));
    }
    graph.insert_node(node);
    graph.set_subgraph(NodeId(0), "body", body);
    graph
}

type ControlFlowWorkspaceFixture = (
    Executor,
    Arc<AtomicUsize>,
    Arc<WorkspaceCountingAuthority>,
    nxrt_memory_governor::HostWorkspacePool,
    nxrt_memory_governor::ProcessMemoryManager,
);
fn moe_control_flow_workspace_fixture(
    op: &str,
    kind: ControlFlowMoEKind,
) -> ControlFlowWorkspaceFixture {
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
    };
    let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(
            nxrt_memory_api::DeviceKey::HOST,
            0,
            1024 * 1024,
            0,
        )),
        claims: Default::default(),
        returns: Default::default(),
    })));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(31))
            .unwrap(),
        nxrt_ep_cpu::CpuWeightCacheLimits {
            dense_bytes: 64 * 1024,
            expert_bytes: 0,
        },
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let queries = Arc::new(AtomicUsize::new(0));
    let ep = Arc::new(ContextCountingCpu {
        host_probe: None,
        cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
        metadata_queries: queries.clone(),
        workspace_calls: Default::default(),
    });
    let executor = crate::executor::session_build::build(
        moe_control_flow_workspace_graph(op, kind),
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    (executor, queries, books, pool, manager)
}
fn run_moe_control_flow_workspace(
    executor: &mut Executor,
    op: &str,
    rows: usize,
    kind: ControlFlowMoEKind,
) {
    let steps = if op == "Scan" { 2 } else { 1 };
    let mut values = vec![1.; steps * rows * kind.width()];
    if op == "Scan" {
        values[rows * kind.width()..].fill(2.);
    }
    let input_shape = if op == "Scan" {
        vec![steps, rows, kind.width()]
    } else {
        vec![rows, kind.width()]
    };
    let router_shape = if op == "Scan" {
        vec![steps, rows, 4]
    } else {
        vec![rows, 4]
    };
    let input = Tensor::from_f32(&input_shape, &values).unwrap();
    let router = Tensor::from_f32(&router_shape, &vec![0.; steps * rows * 4]).unwrap();
    let output = executor
        .run(&[("input", &input), ("router", &router)])
        .unwrap();
    let expected = if op == "Scan" {
        [
            vec![kind.factor(); rows * kind.width()],
            vec![2. * kind.factor(); rows * kind.width()],
        ]
        .concat()
    } else {
        vec![kind.factor() * kind.factor(); rows * kind.width()]
    };
    assert_eq!(output[0].shape.as_slice(), input_shape.as_slice());
    assert_eq!(output[0].to_vec_f32(), expected);
}

#[test]
fn loop_and_scan_workspace_metadata_follows_actual_child_signature_eviction() {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for (op, kind) in ["Loop", "Scan"]
        .into_iter()
        .flat_map(|op| [ControlFlowMoEKind::QMoE, ControlFlowMoEKind::Block].map(|kind| (op, kind)))
    {
        let (mut executor, queries, books, pool, manager) =
            moe_control_flow_workspace_fixture(op, kind);
        let mut first = None;
        one.install(|| {
            for rows in 1..=CHILD_EXECUTOR_CACHE_CAPACITY + 1 {
                run_moe_control_flow_workspace(&mut executor, op, rows, kind);
                let child = &executor.subgraph_execs[&(NodeId(0), "body".into())];
                assert_eq!(child.stats().builds, rows as u64);
                assert_eq!(
                    child.stats().runs,
                    (2 * rows) as u64,
                    "both actual iterations/slices must execute"
                );
                let memo = child
                    .compiled
                    .last()
                    .unwrap()
                    .exec
                    .workspace_collection_memo
                    .as_ref()
                    .unwrap();
                if first.is_none() {
                    first = Some(Arc::clone(memo));
                }
                assert!(memo.collected.validity.is_current());
            }
            let old = first.as_ref().unwrap();
            let child = &executor.subgraph_execs[&(NodeId(0), "body".into())];
            assert_eq!(child.compiled.len(), CHILD_EXECUTOR_CACHE_CAPACITY);
            assert!(!child.compiled.iter().any(|plan| {
                plan.signature
                    .iter()
                    .any(|input| input.shape == [1, kind.width()])
            }));
            assert!(
                !old.collected.validity.is_current(),
                "retaining metadata must not retain an evicted child kernel or its proof"
            );
            run_moe_control_flow_workspace(&mut executor, op, 1, kind);
            let child = &executor.subgraph_execs[&(NodeId(0), "body".into())];
            assert_eq!(
                child.stats().builds,
                (CHILD_EXECUTOR_CACHE_CAPACITY + 2) as u64
            );
            assert!(!Arc::ptr_eq(
                old,
                child
                    .compiled
                    .last()
                    .unwrap()
                    .exec
                    .workspace_collection_memo
                    .as_ref()
                    .unwrap()
            ));
            run_moe_control_flow_workspace(
                &mut executor,
                op,
                CHILD_EXECUTOR_CACHE_CAPACITY + 1,
                kind,
            );
            let callbacks = books.callbacks();
            let count = queries.load(Ordering::Relaxed);
            let identities = manager
                .snapshot()
                .unwrap()
                .allocations
                .iter()
                .map(|owner| owner.identity)
                .collect::<Vec<_>>();
            for _ in 0..4 {
                run_moe_control_flow_workspace(
                    &mut executor,
                    op,
                    CHILD_EXECUTOR_CACHE_CAPACITY + 1,
                    kind,
                );
            }
            assert_eq!(queries.load(Ordering::Relaxed), count);
            kind.assert_warm_callbacks(callbacks, books.callbacks());
            assert_eq!(
                manager
                    .snapshot()
                    .unwrap()
                    .allocations
                    .iter()
                    .map(|owner| owner.identity)
                    .collect::<Vec<_>>(),
                identities
            );
            assert_eq!(
                executor.subgraph_execs[&(NodeId(0), "body".into())]
                    .stats()
                    .builds,
                (CHILD_EXECUTOR_CACHE_CAPACITY + 2) as u64
            );
        });
        drop(executor);
        drop(first);
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn loop_and_scan_workspace_metadata_rechecks_actual_child_execution_context() {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let two = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    for (op, kind) in ["Loop", "Scan"]
        .into_iter()
        .flat_map(|op| [ControlFlowMoEKind::QMoE, ControlFlowMoEKind::Block].map(|kind| (op, kind)))
    {
        let (mut executor, queries, books, pool, manager) =
            moe_control_flow_workspace_fixture(op, kind);
        let mut previous: Option<Arc<WorkspaceCollectionMemo>> = None;
        for target in [&one, &two, &one] {
            target.install(|| {
                let before = queries.load(Ordering::Relaxed);
                run_moe_control_flow_workspace(&mut executor, op, 2, kind);
                assert_eq!(
                    queries.load(Ordering::Relaxed),
                    before + 1,
                    "each context transition queries once, not once per iteration"
                );
                let child = &executor.subgraph_execs[&(NodeId(0), "body".into())];
                assert_eq!(
                    child.stats().builds,
                    1,
                    "context invalidation must not masquerade as signature eviction"
                );
                let exec = &child.compiled.last().unwrap().exec;
                let context = exec.ep.workspace_preparation_context().read();
                if let Some(old) = &previous {
                    assert!(
                        old.current_retirement(context).is_none(),
                        "same shapes cannot reuse a certificate from another execution context"
                    );
                }
                previous = Some(Arc::clone(exec.workspace_collection_memo.as_ref().unwrap()));
                let callbacks = books.callbacks();
                let count = queries.load(Ordering::Relaxed);
                for _ in 0..4 {
                    run_moe_control_flow_workspace(&mut executor, op, 2, kind);
                }
                assert_eq!(queries.load(Ordering::Relaxed), count);
                kind.assert_warm_callbacks(callbacks, books.callbacks());
            });
        }
        drop(executor);
        drop(previous);
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn run_metadata_exact_policy_does_not_compile_reservation_bounds() {
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    for reject_bound in [true, false] {
        let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
            inner: LedgerGovernor::new(LeaseLedger::new_for_device(
                nxrt_memory_api::DeviceKey::HOST,
                0,
                1024,
                0,
            )),
            claims: Default::default(),
            returns: Default::default(),
        })));
        let state = Arc::new(HostAdmissionProbeState {
            max_compile_elements: reject_bound.then_some(32),
            compiled_shapes: Default::default(),
            unknown_later: false,
            preference: None,
            upgrade_calls: Default::default(),
            executed_bytes: Default::default(),
            books,
            pending: Default::default(),
            cached: Default::default(),
            offers: Default::default(),
        });
        let ep = Arc::new(ContextCountingCpu {
            host_probe: Some(state.clone()),
            cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
            metadata_queries: Default::default(),
            workspace_calls: Default::default(),
        });
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let dynamic = graph.create_symbol(Some("actual_selected_count".into()));
        graph.symbol_constraints.get_mut(&dynamic).unwrap().max = Some(4096);
        let capacity = graph.create_symbol(Some("unrelated_capacity".into()));
        let input = graph.create_named_value("input", DataType::Float32, static_shape([8]));
        let unused =
            graph.create_named_value("capacity", DataType::Float32, vec![Dim::Symbolic(capacity)]);
        let condition = graph.create_named_value("condition", DataType::Bool, static_shape([8]));
        graph.add_input(condition);
        let unique =
            graph.create_named_value("selected", DataType::Float32, vec![Dim::Symbolic(dynamic)]);
        let output =
            graph.create_named_value("output", DataType::Float32, vec![Dim::Symbolic(dynamic)]);
        graph.add_input(input);
        graph.add_input(unused);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Compress",
            vec![Some(input), Some(condition)],
            vec![unique],
        ));
        graph.insert_node(Node::new(
            NodeId(1),
            "Identity",
            vec![Some(unique)],
            vec![output],
        ));
        let mut executor = crate::executor::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            ep,
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        executor.capture_growing_symbols.extend([dynamic, capacity]);
        let input = Tensor::from_f32(&[8], &[1., 2., 3., 4., 1., 2., 3., 4.]).unwrap();
        let cap = Tensor::from_f32(&[2], &[0.; 2]).unwrap();
        let condition =
            Tensor::from_raw(DataType::Bool, vec![8], &[1, 1, 1, 1, 0, 0, 0, 0]).unwrap();
        let inputs = [
            ("input", &input),
            ("capacity", &cap),
            ("condition", &condition),
        ];
        if !reject_bound {
            let report = executor
                .prepare_with_device_bindings(&inputs, &mut [])
                .unwrap();
            assert!(report.known().step().capacity.minimum() >= 64);
            assert_eq!(*state.compiled_shapes.lock().unwrap(), [vec![4096]]);
            assert_eq!(
                executor
                    .workspace_collection_memo
                    .as_ref()
                    .unwrap()
                    .collected
                    .policy,
                WorkspaceCollectionPolicy::ReservationBounds
            );
        }
        assert_eq!(
            executor.run(&inputs).unwrap()[0].to_vec_f32(),
            [2., 3., 4., 5.]
        );
        let memo = Arc::clone(executor.workspace_collection_memo.as_ref().unwrap());
        assert_eq!(
            memo.collected.policy,
            WorkspaceCollectionPolicy::ExecutionExact
        );
        assert_eq!(
            memo.collected.dependencies.binding(capacity),
            None,
            "execution must stop before reading unrelated capacity maxima"
        );
        assert_eq!(
            *state.compiled_shapes.lock().unwrap(),
            if reject_bound {
                vec![vec![4]]
            } else {
                vec![vec![4096], vec![4]]
            }
        );
        for length in [3, 2, 4, 2] {
            let cap = Tensor::from_f32(&[length], &vec![0.; length]).unwrap();
            assert_eq!(
                executor
                    .run(&[
                        ("input", &input),
                        ("capacity", &cap),
                        ("condition", &condition)
                    ])
                    .unwrap()[0]
                    .to_vec_f32(),
                [2., 3., 4., 5.]
            );
            assert!(
                Arc::ptr_eq(&memo, executor.workspace_collection_memo.as_ref().unwrap()),
                "unrelated capacity changes must not refresh exact-only metadata"
            );
        }
        for selected in [2, 3, 4] {
            let mut mask = [0u8; 8];
            mask[..selected].fill(1);
            let condition = Tensor::from_raw(DataType::Bool, vec![8], &mask).unwrap();
            assert_eq!(
                executor
                    .run(&[
                        ("input", &input),
                        ("capacity", &cap),
                        ("condition", &condition)
                    ])
                    .unwrap()[0]
                    .to_vec_f32(),
                (1..=selected).map(|x| x as f32 + 1.).collect::<Vec<_>>()
            );
            assert!(
                Arc::ptr_eq(&memo, executor.workspace_collection_memo.as_ref().unwrap()),
                "actual specialization churn does not rebuild unknown-site collection metadata"
            );
        }
        assert_eq!(
            state
                .compiled_shapes
                .lock()
                .unwrap()
                .iter()
                .filter(|shape| **shape == [4096])
                .count(),
            usize::from(!reject_bound)
        );
        if reject_bound {
            let error = executor
                .prepare_with_device_bindings(&inputs, &mut [])
                .unwrap_err();
            assert!(
                error.to_string().contains("compiled element limit"),
                "{error}"
            );
            assert!(
                Arc::ptr_eq(&memo, executor.workspace_collection_memo.as_ref().unwrap()),
                "failed reservation planning preserves the execution memo"
            );
        }
        if std::env::var("ONNX_RUNTIME_KERNEL_CACHE_VARIANTS_PER_NODE").as_deref() == Ok("1") {
            assert_eq!(
                executor
                    .cache
                    .entries
                    .keys()
                    .filter(|key| key.node == 1)
                    .count(),
                1
            );
        }
    }
}

#[test]
fn run_exact_metadata_does_not_construct_unselected_child_kernels() {
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(
            nxrt_memory_api::DeviceKey::HOST,
            0,
            1024,
            0,
        )),
        claims: Default::default(),
        returns: Default::default(),
    })));
    let state = Arc::new(HostAdmissionProbeState {
        max_compile_elements: Some(32),
        compiled_shapes: Default::default(),
        unknown_later: false,
        preference: None,
        upgrade_calls: Default::default(),
        executed_bytes: Default::default(),
        books: books.clone(),
        pending: Default::default(),
        cached: Default::default(),
        offers: Default::default(),
    });
    let ep = Arc::new(ContextCountingCpu {
        host_probe: Some(state.clone()),
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        metadata_queries: Default::default(),
        workspace_calls: Default::default(),
    });
    let mut yes = Graph::new();
    let captured = yes.create_named_value("input", DataType::Float32, static_shape([4]));
    let output = yes.create_named_value("then_output", DataType::Float32, static_shape([4]));
    yes.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(captured)],
        vec![output],
    ));
    yes.add_output(output);
    let mut no = Graph::new();
    let bank = no.create_named_value("bank", DataType::Float32, static_shape([64]));
    no.set_initializer(
        bank,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![64],
                1f32.to_le_bytes().repeat(64),
            )
            .into(),
        ),
    );
    let mut previous = bank;
    for id in 0..128 {
        let output =
            no.create_named_value(format!("else_{id}"), DataType::Float32, static_shape([64]));
        no.insert_node(Node::new(
            NodeId(id),
            "Identity",
            vec![Some(previous)],
            vec![output],
        ));
        previous = output;
    }
    no.add_output(previous);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let output_size = graph.create_symbol(None);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([4]));
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let output = graph.create_named_value(
        "output",
        DataType::Float32,
        vec![Dim::Symbolic(output_size)],
    );
    let auxiliary = graph.create_named_value("auxiliary", DataType::Float32, static_shape([4]));
    graph.add_input(input);
    graph.add_input(condition);
    graph.add_output(output);
    graph.add_output(auxiliary);
    graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Identity",
        vec![Some(input)],
        vec![auxiliary],
    ));
    graph
        .set_subgraph(NodeId(0), "then_branch", yes);
    graph
        .set_subgraph(NodeId(0), "else_branch", no);
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert!(
        executor.has_workspace_metadata,
        "the auxiliary root leaf must enable automatic collection"
    );
    assert_eq!(executor.workspace_child_boundaries.len(), 2);
    assert_eq!(
        executor.workspace_node_locations.len(),
        130,
        "full diagnostics still enumerate all leaves"
    );
    let capabilities = ep
        .workspace_calls
        .capability_queries
        .load(Ordering::Relaxed);
    let collected = executor
        .collect_workspace_requirements(
            &HashMap::new(),
            &ExternalBindings::default(),
            ep.workspace_preparation_context().read(),
            WorkspaceCollectionPolicy::ExecutionExact,
        )
        .unwrap();
    assert_eq!(
        ep.workspace_calls
            .capability_queries
            .load(Ordering::Relaxed),
        capabilities + 1,
        "only the newly compiled root site may query capabilities, never the 129 nested leaves"
    );
    assert_eq!(
        collected.pending().count(),
        2,
        "one unresolved marker per child boundary"
    );
    assert!(
        matches!(
            collected
                .current_retirement()
                .unwrap()
                .floor(None, WorkspaceLifetime::StepScoped),
            nxrt_ep_api::WorkspaceTightFloor::Retained(_)
        ),
        "a child witness never certifies the parent"
    );
    drop(collected);
    let input = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    for _ in 0..4 {
        let output = executor
            .run(&[("input", &input), ("condition", &condition)])
            .unwrap();
        assert_eq!(output[0].to_vec_f32(), [2., 3., 4., 5.]);
        assert_eq!(output[1].to_vec_f32(), [2., 3., 4., 5.]);
        let memo = executor.workspace_collection_memo.as_ref().unwrap();
        assert_eq!(
            memo.collected.policy,
            WorkspaceCollectionPolicy::ExecutionExact
        );
        let descriptions = memo
            .collected
            .pending()
            .map(PendingWorkspaceSite::describe)
            .collect::<Vec<_>>();
        assert_eq!(descriptions.len(), 2);
        assert!(
            matches!(
                memo.collected
                    .current_retirement()
                    .unwrap()
                    .floor_for_root(NodeId(1), WorkspaceLifetime::StepScoped),
                nxrt_ep_api::WorkspaceTightFloor::Retained(_)
            ),
            "executing one child cannot discharge the parent's unknown boundary"
        );
        assert!(descriptions.iter().any(|text| text.contains("then_branch")));
        assert!(descriptions.iter().any(|text| text.contains("else_branch")));
        assert_eq!(executor.subgraph_execs.len(), 1);
    }
    assert_eq!(
        *state.compiled_shapes.lock().unwrap(),
        [vec![4], vec![4]],
        "neither a temporary child nor the unselected 64-element kernel may be constructed"
    );
    drop(executor);
    drop(ep);
    drop(state);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn exact_collection_keeps_one_full_path_witness_for_deep_child_workspaces() {
    let mut child = nested_gemm_workspace_graph();
    child.set_inputs(vec![]); // `cond` becomes an outer capture in each If body.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([2, 2]));
    graph.add_input(cond);
    graph.add_output(out);
    let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![out]));
    for attribute in ["then_branch", "else_branch"] {
        graph
            .set_subgraph(owner, attribute, child.clone());
    }
    let cpu = CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap();
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(cpu),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor.workspace_node_locations.len(),
        4,
        "all grandchild leaves remain diagnosable"
    );
    assert_eq!(executor.workspace_child_boundaries.len(), 2);
    for (witness, outer) in executor
        .workspace_child_boundaries
        .iter()
        .zip(["else_branch", "then_branch"])
    {
        assert_eq!(
            witness.scope,
            [(owner, outer.into()), (NodeId(0), "else_branch".into())]
        );
        assert_eq!(witness.node, NodeId(0));
    }
    let collected = executor
        .collect_workspace_requirements(
            &HashMap::new(),
            &ExternalBindings::default(),
            executor.ep.workspace_preparation_context().read(),
            WorkspaceCollectionPolicy::ExecutionExact,
        )
        .unwrap();
    assert_eq!(
        collected.pending().count(),
        2,
        "one unconditional unknown per direct boundary, not per leaf"
    );
    for site in collected.pending() {
        assert_eq!(site.site.scope.len(), 2);
        assert!(
            site.describe()
                .contains("else_branch/node #0 witnesses an unresolved child boundary")
        );
    }
    assert!(
        matches!(
            collected
                .current_retirement()
                .unwrap()
                .floor_for_root(owner, WorkspaceLifetime::StepScoped),
            nxrt_ep_api::WorkspaceTightFloor::Retained(_)
        ),
        "a root HostAdmission cannot discharge a nested boundary"
    );
}
