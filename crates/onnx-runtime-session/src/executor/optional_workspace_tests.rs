//! Zero-minimum preferences through real Session preparation, admission and
//! completion, using the CPU provider's governed pool and actual authority.
use super::*;
use onnx_runtime_ep_api::{CapacityRange, WorkspaceAllocation};
use onnx_runtime_memory_api::DeviceKey;
use onnx_runtime_memory_governor::{
    HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
};

struct OptionalEp {
    cpu: CpuExecutionProvider,
    lifetime: WorkspaceLifetime,
    preferred: Arc<AtomicU64>,
    offered: Arc<std::sync::Mutex<Vec<usize>>>,
}
struct OptionalKernel {
    lifetime: WorkspaceLifetime,
    preferred: Arc<AtomicU64>,
    offered: Arc<std::sync::Mutex<Vec<usize>>>,
}
impl OptionalKernel {
    fn requirement(&self) -> WorkspaceRequirement {
        WorkspaceRequirement {
            capacity: CapacityRange::new(0, self.preferred.load(Ordering::Relaxed)).unwrap(),
            alignment: 16,
            lifetime: self.lifetime,
        }
    }
}
impl Kernel for OptionalKernel {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata],
        _: &[OutputMetadata],
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspacePreparation> {
        Ok(onnx_runtime_ep_api::WorkspacePreparation::Ready(
            self.requirement(),
        ))
    }
    fn workspace_requirement_for_execution(
        &self,
        _: &[TensorView],
        _: &[TensorMut],
        _: &[TensorMetadata],
        _: &[OutputMetadata],
        _: Option<onnx_runtime_ep_api::WorkspacePreparation>,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
            self.requirement(),
        ))
    }
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> onnx_runtime_ep_api::Result<()> {
        panic!("the executor must preserve optional admission")
    }
    fn execute_in_context(
        &self,
        _: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> onnx_runtime_ep_api::Result<()> {
        let view = kernel_execution_context.workspace();

        let bytes = if self.requirement().capacity.is_empty() {
            assert!(view.is_none());
            0
        } else {
            let view = view.expect("optional demand needs one retained offer, including zero");
            if view.bytes() != 0 {
                // SAFETY: real CPU provider backing, held exclusively through this dispatch.
                unsafe {
                    view.ptr().0.cast::<u8>().write(0x5a);
                }
            }
            view.bytes()
        };
        self.offered.lock().unwrap().push(bytes);
        // SAFETY: fixture graph declares one live Host f32 output element.
        unsafe {
            outputs[0].data_ptr_mut::<f32>().write(bytes as f32);
        }
        Ok(())
    }
}
impl ExecutionProvider for OptionalEp {
    fn name(&self) -> &str {
        "optional_workspace_cpu_test"
    }
    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }
    fn device_id(&self) -> onnx_runtime_ir::DeviceId {
        onnx_runtime_ir::DeviceId::cpu()
    }
    fn initialize(&mut self, _: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
    fn supports_op(
        &self,
        n: &Node,
        _: u64,
        _: &[Shape],
        _: &[DataType],
        _: &[TensorLayout],
    ) -> KernelMatch {
        if n.op_type == "OptionalWorkspace" {
            KernelMatch::Supported {
                workspace_planning: onnx_runtime_ep_api::WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous()],
            }
        } else {
            KernelMatch::unsupported("fixture only supports OptionalWorkspace")
        }
    }
    fn get_kernel(
        &self,
        _: &Node,
        _: &[Vec<usize>],
        _: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        Ok(Box::new(OptionalKernel {
            lifetime: self.lifetime,
            preferred: self.preferred.clone(),
            offered: self.offered.clone(),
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
        c: CapacityRange,
        a: usize,
        r: MemoryRole,
    ) -> onnx_runtime_ep_api::Result<WorkspaceAllocation> {
        self.cpu.allocate_workspace(c, a, r)
    }
    fn deallocate_workspace(&self, b: WorkspaceAllocation) -> onnx_runtime_ep_api::Result<()> {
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
    ) -> onnx_runtime_ep_api::Result<Fence> {
        self.cpu.copy_async(a, b, n)
    }
    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.sync()
    }
}
fn resources(
    budget: u64,
) -> (
    onnx_runtime_ep_cpu::CpuMemoryResources,
    Arc<WorkspaceCountingAuthority>,
    ProcessMemoryManager,
    HostWorkspacePool,
) {
    let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, budget, 0)),
        claims: AtomicUsize::new(0),
        returns: AtomicUsize::new(0),
    })));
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
    (resources, books, manager, pool)
}
fn graph() -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(NodeId(0), "OptionalWorkspace", vec![], vec![y]));
    graph.add_output(y);
    graph
}
#[test]
fn optional_only_session_reports_admits_and_reuses_zero_partial_and_full_owners() {
    for lifetime in [
        WorkspaceLifetime::StepScoped,
        WorkspaceLifetime::SessionPersistent,
    ] {
        for budget in [0, 32, 80] {
            let (resources, books, manager, pool) = resources(budget);
            let preferred = Arc::new(AtomicU64::new(80));
            let offered = Arc::new(std::sync::Mutex::new(Vec::new()));
            let ep = Arc::new(OptionalEp {
                cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
                lifetime,
                preferred: preferred.clone(),
                offered: offered.clone(),
            });
            let mut executor = Executor::build(
                graph(),
                Arc::new(WeightStore::new()),
                ep,
                None,
                None,
                &Default::default(),
            )
            .unwrap();
            let report = executor
                .prepare_with_device_bindings(&[], &mut [])
                .unwrap()
                .require_complete()
                .unwrap();
            let bound = match lifetime {
                WorkspaceLifetime::StepScoped => report.step(),
                WorkspaceLifetime::SessionPersistent => report.persistent(),
            };
            assert_eq!(bound.capacity, CapacityRange::new(0, 80).unwrap());
            assert_eq!(bound.lifetime, lifetime);
            assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
            let identity = manager.snapshot().unwrap().allocations[0].identity;
            let controls = books.callbacks();
            drop(
                books
                    .reserve(
                        Tier::Host,
                        0,
                        MemoryRole::Workspace {
                            step_scoped: matches!(lifetime, WorkspaceLifetime::StepScoped),
                        },
                        HolderId::new(99),
                    )
                    .unwrap(),
            );
            onnx_runtime_memory_governor::LeaseAccounting::release(books.0.as_ref(), Tier::Host, 0);
            assert_eq!(books.callbacks(), (controls.0 + 1, controls.1 + 1));
            let warm = books.callbacks();
            preferred.store(160, Ordering::Relaxed);
            for _ in 0..32 {
                assert_eq!(executor.run(&[]).unwrap()[0].to_vec_f32(), [budget as f32]);
                assert_eq!(
                    manager.snapshot().unwrap().allocations[0].identity,
                    identity
                );
                assert_eq!(
                    books.callbacks(),
                    warm,
                    "warm fit must not chase optional preferred, even at zero capacity"
                );
            }
            assert!(
                offered
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|&n| n == budget as usize)
            );
            drop(executor);
            pool.trim_idle(u64::MAX).unwrap();
            assert!(manager.snapshot().unwrap().allocations.is_empty());
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(manager.process_used(Tier::Host), 0);
        }
    }
}
#[test]
fn empty_session_demand_still_has_no_admission_or_owner() {
    let (resources, books, manager, pool) = resources(0);
    let ep = Arc::new(OptionalEp {
        cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
        lifetime: WorkspaceLifetime::StepScoped,
        preferred: Arc::new(AtomicU64::new(0)),
        offered: Default::default(),
    });
    let mut executor = Executor::build(
        graph(),
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let before = books.callbacks();
    for _ in 0..3 {
        assert_eq!(executor.run(&[]).unwrap()[0].to_vec_f32(), [0.]);
    }
    assert_eq!(books.callbacks(), before);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn real_dense_session_funds_native_or_retains_generic_without_warm_issuer_calls() {
    if !onnx_runtime_ep_cpu::backend::has_simd_x86() {
        return;
    }
    const NAME: &str = "executor::tests::optional_workspace_tests::real_dense_session_funds_native_or_retains_generic_without_warm_issuer_calls";
    if std::env::var_os("NXRT_SESSION_DENSE_OPTIONAL_CHILD").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
            .env("NXRT_SESSION_DENSE_OPTIONAL_CHILD", "1")
            .env("NXRT_CPU_GEMM_BACKEND", "simd")
            .env("ONNX_GENAI_CPU_DECODE_THREADS", "1")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("test result: ok. 1 passed; 0 failed;")
        );
        return;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            use onnx_runtime_ep_cpu::dispatch_ledger::{self, Isa, KernelFamily};
            dispatch_ledger::enable();
            for op in ["Gemm", "MatMul"] {
                let make_graph = || {
                    let mut graph = Graph::new();
                    graph.opset_imports.insert(String::new(), 17);
                    let a = graph.create_named_value("a", DataType::Float32, static_shape([2, 16]));
                    let b = graph.create_named_value("b", DataType::Float32, static_shape([16, 3]));
                    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 3]));
                    graph.add_input(a);
                    graph.add_input(b);
                    graph.add_output(y);
                    graph.insert_node(Node::new(NodeId(0), op, vec![Some(a), Some(b)], vec![y]));
                    graph
                };
                let probe_inputs = [
                    Tensor::from_f32(&[2, 16], &[1.; 32]).unwrap(),
                    Tensor::from_f32(&[16, 3], &[1.; 48]).unwrap(),
                ];
                let probe_graph = make_graph();
                // This existing helper supplies real X/B views, positional
                // metadata and an independently owned, aligned [2,3] Y view
                // to workspace_requirement_for_execution. MatMul deliberately
                // leaves metadata-only preparation Deferred.
                let req = cpu_fixture_workspace(
                    &CpuExecutionProvider::new().unwrap(),
                    &probe_graph,
                    NodeId(0),
                    &[&probe_inputs[0], &probe_inputs[1]],
                    &[2, 3],
                );
                // Gemm requires output staging even when optional NN packing
                // is unavailable. Vary only the optional part of the offer.
                let minimum = req.capacity.minimum();
                let preferred = req.capacity.preferred();
                assert!(preferred > minimum);
                for budget in [minimum, minimum + (preferred - minimum) / 2, preferred] {
                    let (resources, books, manager, pool) = resources(budget);
                    let ep = Arc::new(
                        CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
                    );
                    let mut executor = Executor::build(
                        make_graph(),
                        Arc::new(WeightStore::new()),
                        ep,
                        None,
                        None,
                        &Default::default(),
                    )
                    .unwrap();
                    let a = Tensor::from_f32(&[2, 16], &[1.; 32]).unwrap();
                    let b = Tensor::from_f32(&[16, 3], &[1.; 48]).unwrap();
                    let report = executor
                        .prepare_with_device_bindings(&[("a", &a), ("b", &b)], &mut [])
                        .unwrap();
                    if op == "MatMul" {
                        assert!(
                            matches!(report, WorkspacePreparationReport::Deferred { .. }),
                            "live output alias geometry must remain deferred during metadata preparation"
                        );
                    } else {
                        assert_eq!(
                            report.require_complete().unwrap().step().capacity,
                            req.capacity
                        );
                    }
                    // The first actual Run resolves Deferred MatMul geometry
                    // and admits its optional range; warm issuer/owner evidence
                    // starts only after this real admission boundary.
                    assert_eq!(
                        executor.run(&[("a", &a), ("b", &b)]).unwrap()[0].to_vec_f32(),
                        [16.; 6]
                    );
                    let identities: Vec<_> = manager
                        .snapshot()
                        .unwrap()
                        .allocations
                        .iter()
                        .map(|allocation| allocation.identity)
                        .collect();
                    assert!(budget == 0 || !identities.is_empty());
                    let warm = books.callbacks();
                    for _ in 0..16 {
                        dispatch_ledger::reset();
                        assert_eq!(
                            executor.run(&[("a", &a), ("b", &b)]).unwrap()[0].to_vec_f32(),
                            [16.; 6]
                        );
                        assert_eq!(books.callbacks(), warm);
                        assert_eq!(
                            manager
                                .snapshot()
                                .unwrap()
                                .allocations
                                .iter()
                                .map(|allocation| allocation.identity)
                                .collect::<Vec<_>>(),
                            identities
                        );
                        let seen = dispatch_ledger::snapshot();
                        let observed: Vec<_> = seen
                            .iter()
                            .filter(|o| o.family == KernelFamily::MatMulF32)
                            .collect();
                        assert_eq!(observed.len(), 1);
                        assert_eq!(
                            observed[0].isa,
                            if budget == preferred {
                                Isa::Avx2Fma
                            } else {
                                Isa::Scalar
                            }
                        );
                    }
                    drop(executor);
                    pool.trim_idle(u64::MAX).unwrap();
                    assert!(manager.snapshot().unwrap().allocations.is_empty());
                    assert_eq!(books.used(Tier::Host), 0);
                    assert_eq!(manager.process_used(Tier::Host), 0);
                }
            }
            dispatch_ledger::disable();
        });
}

/// The registry must publish real Conv matrix scratch, not just direct-kernel
/// fixtures. A whole grouped/batched convolution shares one prepared Step lane.
#[test]
fn native_conv_session_funds_one_matrix_lane_and_reuses_it_without_warm_issuer_calls() {
    use onnx_runtime_ir::Attribute;
    let make_node = |a, b, y| {
        let mut node = Node::new(NodeId(0), "Conv", vec![Some(a), Some(b)], vec![y]);
        node.attributes.insert("group".into(), Attribute::Int(2));
        node.attributes
            .insert("dilations".into(), Attribute::Ints(vec![2, 1]));
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![1, 0, 0, 1]));
        node
    };
    let make_graph = || {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 17);
        let a = graph.create_named_value("a", DataType::Float32, static_shape([2, 4, 5, 7]));
        let b = graph.create_named_value("b", DataType::Float32, static_shape([6, 2, 2, 3]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 6, 4, 6]));
        graph.add_input(a);
        graph.add_input(b);
        graph.add_output(y);
        graph.insert_node(make_node(a, b, y));
        graph
    };
    let graph = make_graph();
    let node = graph.nodes.values().next().unwrap();
    let probe = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(node, &[vec![2, 4, 5, 7], vec![6, 2, 2, 3]], 17)
        .unwrap();
    let req = probe
        .workspace_requirement(
            &[
                TensorMetadata::new(DataType::Float32, &[2, 4, 5, 7], true),
                TensorMetadata::new(DataType::Float32, &[6, 2, 2, 3], true),
            ],
            &[],
        )
        .unwrap()
        .require_ready()
        .unwrap();
    let minimum = req.capacity.minimum();
    assert_eq!(minimum, 1152);
    let mut budgets = vec![minimum - 1, minimum, req.capacity.preferred()];
    budgets.sort_unstable();
    budgets.dedup();
    let expected: Vec<_> = (0..288)
        .map(|i| {
            let h = (i % 24) / 6;
            let w = i % 6;
            let rows = (0..2).filter(|&r| (1..6).contains(&(h + r * 2))).count();
            let cols = (0..3).filter(|&c| w + c < 7).count();
            (2 * rows * cols) as f32
        })
        .collect();
    for budget in budgets {
        let (resources, books, manager, pool) = resources(budget);
        let ep = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
        let mut executor = Executor::build(
            make_graph(),
            Arc::new(WeightStore::new()),
            ep,
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let a = Tensor::from_f32(&[2, 4, 5, 7], &[1.; 280]).unwrap();
        let b = Tensor::from_f32(&[6, 2, 2, 3], &[1.; 72]).unwrap();
        let result = executor.prepare_with_device_bindings(&[("a", &a), ("b", &b)], &mut []);
        if budget < minimum {
            assert!(
                result.is_err(),
                "real authority refusal must reject the required im2col lane"
            );
            assert!(manager.snapshot().unwrap().allocations.is_empty());
            assert_eq!(books.used(Tier::Host), 0);
        } else {
            let report = result.unwrap().require_complete().unwrap();
            assert_eq!(report.step().capacity, req.capacity);
            let snapshot = manager.snapshot().unwrap();
            assert_eq!(snapshot.allocations.len(), 1);
            let identity = snapshot.allocations[0].identity;
            let warm = books.callbacks();
            for _ in 0..32 {
                assert_eq!(
                    executor.run(&[("a", &a), ("b", &b)]).unwrap()[0].to_vec_f32(),
                    expected
                );
                assert_eq!(
                    books.callbacks(),
                    warm,
                    "all serial Conv groups and batches share the admitted lane"
                );
                assert_eq!(
                    manager.snapshot().unwrap().allocations[0].identity,
                    identity
                );
            }
        }
        drop(executor);
        pool.trim_idle(u64::MAX).unwrap();
        assert!(manager.snapshot().unwrap().allocations.is_empty());
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

/// Real DeformConv registry admission covers staging, sampling and matrix scratch.
#[test]
fn deform_conv_session_reuses_one_whole_operation_without_warm_issuer_calls() {
    use onnx_runtime_ir::Attribute;
    let make_node = |a, b, offsets, y| {
        let mut node = Node::new(
            NodeId(0),
            "DeformConv",
            vec![Some(a), Some(b), Some(offsets)],
            vec![y],
        );
        node.attributes.insert("group".into(), Attribute::Int(2));
        node.attributes
            .insert("offset_group".into(), Attribute::Int(3));
        node
    };
    let make_graph = || {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 22);
        let a = graph.create_named_value("a", DataType::Float32, static_shape([2, 6, 1, 131]));
        let b = graph.create_named_value("b", DataType::Float32, static_shape([4, 3, 1, 1]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 4, 1, 131]));
        let offsets =
            graph.create_named_value("offsets", DataType::Float32, static_shape([2, 6, 1, 131]));
        graph.add_input(offsets);
        graph.add_input(a);
        graph.add_input(b);
        graph.add_output(y);
        graph.insert_node(make_node(a, b, offsets, y));
        graph
    };
    let graph = make_graph();
    let node = graph.nodes.values().next().unwrap();
    let probe = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(
            node,
            &[vec![2, 6, 1, 131], vec![4, 3, 1, 1], vec![2, 6, 1, 131]],
            22,
        )
        .unwrap();
    let req = probe
        .workspace_requirement(
            &[
                TensorMetadata::new(DataType::Float32, &[2, 6, 1, 131], true),
                TensorMetadata::new(DataType::Float32, &[4, 3, 1, 1], true),
                TensorMetadata::new(DataType::Float32, &[2, 6, 1, 131], true),
            ],
            &[],
        )
        .unwrap()
        .require_ready()
        .unwrap();
    let minimum = req.capacity.minimum();
    assert!(minimum > 2 * 4 * 131 * 4);
    let mut budgets = vec![minimum - 1, minimum, req.capacity.preferred()];
    budgets.sort_unstable();
    budgets.dedup();
    let expected = vec![3.; 2 * 4 * 131];
    for budget in budgets {
        let (resources, books, manager, pool) = resources(budget);
        let ep = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
        let mut executor = Executor::build(
            make_graph(),
            Arc::new(WeightStore::new()),
            ep,
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let a = Tensor::from_f32(&[2, 6, 1, 131], &[1.; 2 * 6 * 131]).unwrap();
        let b = Tensor::from_f32(&[4, 3, 1, 1], &[1.; 12]).unwrap();
        let offsets = Tensor::from_f32(&[2, 6, 1, 131], &[0.; 2 * 6 * 131]).unwrap();
        let result = executor
            .prepare_with_device_bindings(&[("a", &a), ("b", &b), ("offsets", &offsets)], &mut []);
        if budget < minimum {
            assert!(
                result.is_err(),
                "real authority refusal must reject the required sampling/staging lane"
            );
            assert!(manager.snapshot().unwrap().allocations.is_empty());
            assert_eq!(books.used(Tier::Host), 0);
        } else {
            let report = result.unwrap().require_complete().unwrap();
            assert_eq!(report.step().capacity, req.capacity);
            let snapshot = manager.snapshot().unwrap();
            assert_eq!(snapshot.allocations.len(), 1);
            let identity = snapshot.allocations[0].identity;
            let warm = books.callbacks();
            for _ in 0..32 {
                assert_eq!(
                    executor
                        .run(&[("a", &a), ("b", &b), ("offsets", &offsets)])
                        .unwrap()[0]
                        .to_vec_f32(),
                    expected
                );
                assert_eq!(
                    books.callbacks(),
                    warm,
                    "all serial DeformConv groups, batches and tiles share the admitted lane"
                );
                assert_eq!(
                    manager.snapshot().unwrap().allocations[0].identity,
                    identity
                );
            }
        }
        drop(executor);
        pool.trim_idle(u64::MAX).unwrap();
        assert!(manager.snapshot().unwrap().allocations.is_empty());
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}
