use super::*;
use onnx_runtime_ep_api::{DeviceBuffer, WorkspaceAllocation, WorkspaceContextKey};

struct ContextCountingCpu {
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
    fn execute(&self, i: &[TensorView], o: &mut [TensorMut]) -> onnx_runtime_ep_api::Result<()> {
        self.inner.execute(i, o)
    }
    fn workspace_requirement(
        &self,
        i: &[TensorMetadata<'_>],
        o: &[OutputMetadata<'_>],
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspacePreparation> {
        self.metadata_queries.fetch_add(1, Ordering::SeqCst);
        self.inner.workspace_requirement(i, o)
    }
    fn workspace_requirement_for_execution(
        &self,
        i: &[TensorView],
        o: &[TensorMut],
        m: &[TensorMetadata<'_>],
        om: &[OutputMetadata<'_>],
        cached: Option<onnx_runtime_ep_api::WorkspacePreparation>,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        self.workspace_calls
            .refinements
            .fetch_add(1, Ordering::Relaxed);
        self.inner
            .workspace_requirement_for_execution(i, o, m, om, cached)
    }
    fn execute_with_workspace(
        &self,
        i: &[TensorView],
        o: &mut [TensorMut],
        w: Option<onnx_runtime_ep_api::WorkspaceView>,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.inner.execute_with_workspace(i, o, w)
    }
}
impl ExecutionProvider for ContextCountingCpu {
    fn name(&self) -> &str {
        "context_counting_cpu"
    }
    fn device_type(&self) -> DeviceType {
        self.cpu.device_type()
    }
    fn device_id(&self) -> onnx_runtime_ir::DeviceId {
        self.cpu.device_id()
    }
    fn initialize(&mut self, c: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.initialize(c)
    }
    fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.shutdown()
    }
    fn workspace_preparation_context(&self) -> onnx_runtime_ep_api::WorkspaceContextReader {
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
        self.cpu.supports_op(n, v, s, d, l)
    }
    fn get_kernel(
        &self,
        n: &Node,
        s: &[Vec<usize>],
        v: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        Ok(Box::new(ContextCountingKernel {
            inner: self.cpu.get_kernel(n, s, v)?,
            metadata_queries: self.metadata_queries.clone(),
            workspace_calls: self.workspace_calls.clone(),
        }))
    }
    fn allocate(&self, n: usize, a: usize) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(n, a)
    }
    fn deallocate(&self, b: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.deallocate(b)
    }
    fn allocate_workspace(
        &self,
        capacity: onnx_runtime_ep_api::CapacityRange,
        a: usize,
        r: MemoryRole,
    ) -> onnx_runtime_ep_api::Result<WorkspaceAllocation> {
        let n = usize::try_from(capacity.minimum()).map_err(|_| {
            onnx_runtime_ep_api::EpError::KernelFailed(format!(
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
    fn deallocate_workspace(&self, b: WorkspaceAllocation) -> onnx_runtime_ep_api::Result<()> {
        self.workspace_calls.returns.fetch_add(1, Ordering::Relaxed);
        self.cpu.deallocate_workspace(b)
    }
    fn copy(
        &self,
        a: &DeviceBuffer,
        b: &mut DeviceBuffer,
        n: usize,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.copy(a, b, n)
    }
    fn copy_async(
        &self,
        a: &DeviceBuffer,
        b: &mut DeviceBuffer,
        n: usize,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::Fence> {
        self.cpu.copy_async(a, b, n)
    }
    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.sync()
    }
}

fn qmoe_context_graph() -> Graph {
    use onnx_runtime_ir::TensorData;
    const R: usize = 3;
    const H: usize = 16;
    const I: usize = 32;
    const E: usize = 4;
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    graph.opset_imports.insert("com.microsoft".into(), 1);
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
    node.domain = "com.microsoft".into();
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
    check_context_repreparation(
        qmoe_context_graph(),
        &[3, 16],
        512.,
        Some((1408 + routing as u64, 1664 + routing as u64)),
    );
}

fn check_context_repreparation(
    graph: Graph,
    input_shape: &[usize],
    expected: f32,
    bounds: Option<(u64, u64)>,
) {
    let calls = Arc::new(AtomicUsize::new(0));
    let ep = Arc::new(ContextCountingCpu {
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        metadata_queries: calls.clone(),
        workspace_calls: Arc::default(),
    });
    let mut executor = Executor::build(graph, Arc::new(WeightStore::new()), ep, None).unwrap();
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let mut previous = None;
    for target in [&one, &four, &one, &four] {
        let width = target.current_num_threads();
        let before = calls.load(Ordering::SeqCst);
        let executor = &mut executor;
        let calls = &calls;
        let bytes = target.install(move || {
            let x = Tensor::from_f32(input_shape, &vec![1.; input_shape.iter().product()]).unwrap();
            let router = Tensor::from_f32(&[3, 4], &[0.; 12]).unwrap();
            let inputs = [("x", &x), ("router", &router)];
            let req = executor
                .prepare_with_device_bindings(&inputs, &mut [])
                .unwrap()
                .require_complete()
                .unwrap();
            if let Some((one, four)) = bounds {
                assert_eq!(
                    req.step().capacity.minimum(),
                    if width == 1 { one } else { four }
                );
            }
            assert!(req.step().capacity.minimum() > 0);
            assert_eq!(
                executor
                    .workspace_preparation_memo
                    .as_ref()
                    .unwrap()
                    .context,
                WorkspaceContextKey::new(width as u64)
            );
            assert!(
                calls.load(Ordering::SeqCst) > before,
                "a changed context must not return the old same-shape memo"
            );
            let planned = calls.load(Ordering::SeqCst);
            assert_eq!(
                executor
                    .prepare_with_device_bindings(&inputs, &mut [])
                    .unwrap()
                    .require_complete()
                    .unwrap()
                    .step()
                    .capacity
                    .minimum(),
                req.step().capacity.minimum()
            );
            assert_eq!(
                calls.load(Ordering::SeqCst),
                planned,
                "unchanged context must preserve the warm metadata hit"
            );
            for _ in 0..2 {
                let result = executor.run(&inputs).unwrap();
                assert!(result[0].to_vec_f32().iter().all(|x| *x == expected));
            }
            // Execution may prime a specialization. Re-publish against those
            // actual cache counters before testing the next context transition.
            executor
                .prepare_with_device_bindings(&inputs, &mut [])
                .unwrap()
                .require_complete()
                .unwrap();
            let stable = calls.load(Ordering::SeqCst);
            executor
                .prepare_with_device_bindings(&inputs, &mut [])
                .unwrap()
                .require_complete()
                .unwrap();
            assert_eq!(calls.load(Ordering::SeqCst), stable);
            req.step().capacity.minimum()
        });
        if let Some((previous_width, previous_bytes)) = previous {
            assert_ne!(previous_width, width);
            assert_ne!(
                previous_bytes, bytes,
                "these fixtures must expose the width-dependent demand"
            );
        }
        previous = Some((width, bytes));
    }
}

fn block_context_graph(experts: bool) -> Graph {
    use onnx_runtime_ir::TensorData;
    let mut graph = Graph::new();
    graph.opset_imports.insert("pkg.nxrt._private".into(), 1);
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
    node.domain = "pkg.nxrt._private".into();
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
    check_block_live_context(false, 32.);
}
#[test]
fn block_moe_same_shapes_reprepare_when_selected_pool_changes() {
    check_block_live_context(true, 2048.);
}

fn check_block_live_context(experts: bool, expected: f32) {
    let calls = Arc::new(WorkspaceCallCounts::default());
    let ep = Arc::new(ContextCountingCpu {
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        metadata_queries: Arc::default(),
        workspace_calls: calls.clone(),
    });
    let mut executor = Executor::build(
        block_context_graph(experts),
        Arc::new(WeightStore::new()),
        ep,
        None,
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
            let x = Tensor::from_f32(&[3, 32], &[1.; 96]).unwrap();
            let router = Tensor::from_f32(&[3, 4], &[0.; 12]).unwrap();
            let inputs = [("x", &x), ("router", &router)];
            let report = executor
                .prepare_with_device_bindings(&inputs, &mut [])
                .unwrap();
            assert!(matches!(
                report,
                crate::WorkspacePreparationReport::Deferred { .. }
            ));
            assert!(
                executor.workspace_preparation_memo.is_none(),
                "unknown layout demand must not become a complete metadata bound"
            );
            let before = calls.snapshot();
            let mut requirement = None;
            for iteration in 1..=2 {
                let result = executor.run(&inputs).unwrap();
                assert_eq!(
                    result[0].to_vec_f32(),
                    vec![expected; 3 * if experts { 32 } else { 64 }]
                );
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
    use onnx_runtime_ir::TensorData;
    use onnx_runtime_memory_api::DeviceKey;
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
    };
    let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 8192, 0)),
        claims: AtomicUsize::new(0),
        returns: AtomicUsize::new(0),
    })));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(19))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let calls = Arc::new(WorkspaceCallCounts::default());
    let metadata_queries = Arc::new(AtomicUsize::new(0));
    let ep = Arc::new(ContextCountingCpu {
        cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
        metadata_queries: metadata_queries.clone(),
        workspace_calls: calls.clone(),
    });
    assert!(ep.cpu.workspace_pressure_registry().unwrap().is_none());
    let mut graph = Graph::new();
    graph
        .opset_imports
        .insert(onnx_runtime_ir::RUNTIME_DOMAIN.into(), 1);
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
        node.domain = onnx_runtime_ir::RUNTIME_DOMAIN.into();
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
    let mut executor = Executor::build(graph, Arc::new(WeightStore::new()), ep, None).unwrap();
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
    assert_eq!(books.used(Tier::Host), physical_bytes);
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
    assert_eq!(books.used(Tier::Host), 0);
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
    assert_eq!(books.used(Tier::Host), physical_bytes);
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn native_no_workspace_nodes_keep_original_unmemoized_dispatch() {
    let metadata_queries = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(WorkspaceCallCounts::default());
    let ep = Arc::new(ContextCountingCpu {
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        metadata_queries: metadata_queries.clone(),
        workspace_calls: calls.clone(),
    });
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    let mut executor = Executor::build(graph, Arc::new(WeightStore::new()), ep, None).unwrap();
    assert_eq!(
        executor.plan[0].workspace_planning,
        onnx_runtime_ep_api::WorkspacePlanning::None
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
    let cpu = CpuExecutionProvider::new();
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
                cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
                metadata_queries: metadata_queries.clone(),
                workspace_calls: calls.clone(),
            });
            let mut graph = block_context_graph(true);
            let w1 = graph.node(NodeId(0)).inputs[2].unwrap();
            // Use runtime weight storage and expose the same logical output so
            // fixed-stride device bindings can lend the source.
            graph.initializers.remove(&w1);
            graph.add_input(w1);
            graph.add_output(w1);
            let mut executor =
                Executor::build(graph, Arc::new(WeightStore::new()), ep, None).unwrap();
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
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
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
            onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(77))
                .unwrap();
        let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(memory, Default::default())
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
        let calls = Arc::new(WorkspaceCallCounts::default());
        let provider = ContextCountingCpu {
            cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
            metadata_queries: Arc::new(AtomicUsize::new(0)),
            workspace_calls: calls.clone(),
        };
        let mut slot = None;
        let request = onnx_runtime_ep_api::WorkspaceRequirement {
            capacity: CapacityRange::new(16, 96).unwrap(),
            alignment: 16,
            ..onnx_runtime_ep_api::WorkspaceRequirement::NONE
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
        let later = onnx_runtime_ep_api::WorkspaceRequirement {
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
