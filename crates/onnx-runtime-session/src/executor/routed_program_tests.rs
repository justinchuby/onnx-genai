use super::*;
use onnx_runtime_ep_api::{
    EpConfig, EpError, Fence, RoutedResidencyCoverage, RoutedResidencyProof,
};
use onnx_runtime_ir::static_shape;
use std::sync::{
    Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

struct ProbeEp {
    cpu: CpuExecutionProvider,
    mapped: bool,
    pages: Arc<AtomicUsize>,
    sets: Arc<Mutex<Vec<Vec<usize>>>>,
    live: Arc<AtomicUsize>,
    refuse: Arc<AtomicBool>,
}
struct Guard {
    proof: RoutedResidencyProof,
    live: Arc<AtomicUsize>,
}
impl onnx_runtime_ep_api::RoutedResidencyGuardHandle for Guard {
    fn proof(&self) -> &RoutedResidencyProof {
        &self.proof
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}
impl ExecutionProvider for ProbeEp {
    fn expert_bank_metadata(
        &self,
        graph: &Graph,
        node: &Node,
    ) -> onnx_runtime_ep_api::Result<Vec<onnx_runtime_ep_api::ExpertBankMetadata>> {
        self.cpu.expert_bank_metadata(graph, node)
    }

    fn name(&self) -> &str {
        "routed_program_probe"
    }
    fn device_type(&self) -> onnx_runtime_ir::DeviceType {
        onnx_runtime_ir::DeviceType::Cpu
    }
    fn device_id(&self) -> onnx_runtime_ir::DeviceId {
        onnx_runtime_ir::DeviceId::cpu()
    }
    fn capabilities(&self) -> onnx_runtime_ep_api::ExecutionProviderCapabilities {
        onnx_runtime_ep_api::ExecutionProviderCapabilities::nxrt_weight_paging()
    }
    fn weight_delivery(&self, node: &Node, opset: u64) -> onnx_runtime_ep_api::NodeWeightDelivery {
        let declaration = self.cpu.weight_delivery(node, opset);
        if self.mapped {
            return declaration;
        }
        match declaration {
            onnx_runtime_ep_api::NodeWeightDelivery::Atomic(bank) => {
                let delivery = bank.delivery().boundary().map_or(
                    onnx_runtime_ep_api::LazyWeightDelivery::Resident,
                    |boundary| onnx_runtime_ep_api::LazyWeightDelivery::PageBeforeExecution {
                        boundary,
                        prefetch: false,
                    },
                );
                onnx_runtime_ep_api::NodeWeightDelivery::Atomic(
                    onnx_runtime_ep_api::AtomicWeightBank::new(bank.slots().to_vec(), delivery),
                )
            }
            other => other,
        }
    }
    fn page_lazy_weight(
        &self,
        _: u64,
        weight: &onnx_runtime_ep_api::LazyWeight,
        _: &dyn onnx_runtime_ep_api::MmapRegionSource,
    ) -> onnx_runtime_ep_api::Result<Option<onnx_runtime_ep_api::PagedWeight>> {
        self.pages.fetch_add(1, Ordering::SeqCst);
        assert!(
            !self.mapped,
            "host delivery must never page a whole expert bank"
        );
        // An actual paging-capable test provider supplies owned Host pages so
        // the resident TensorView seam runs the real CPU body without CUDA.
        let resident = Arc::new(weight.materialize().map_err(|source| EpError::Backend {
            operation: "page test expert weights",
            source: Box::new(source),
        })?);
        Ok(Some(onnx_runtime_ep_api::PagedWeight::new(
            resident.bytes().as_ptr().cast(),
            onnx_runtime_ir::DeviceId::cpu(),
            resident.bytes().len(),
            resident,
        )))
    }
    fn initialize(&mut self, c: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.initialize(c)
    }
    fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.shutdown()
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
        self.cpu.get_kernel(n, s, v)
    }
    fn allocate(&self, n: usize, a: usize) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(n, a)
    }
    fn deallocate(&self, b: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.deallocate(b)
    }
    fn allocate_workspace(
        &self,
        c: onnx_runtime_ep_api::CapacityRange,
        a: usize,
        r: onnx_runtime_memory_api::MemoryRole,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceAllocation> {
        self.cpu.allocate_workspace(c, a, r)
    }
    fn deallocate_workspace(
        &self,
        b: onnx_runtime_ep_api::WorkspaceAllocation,
    ) -> onnx_runtime_ep_api::Result<()> {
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
    fn acquire_routed_residency_for_executor(
        &self,
        _: onnx_runtime_ep_api::executor_artifacts::ExecutorInstanceId,
        _: u64,
        requirement: onnx_runtime_ep_api::RoutedResidencyRequirement<'_>,
        catalog: &onnx_runtime_ir::weight_layout::WeightRegionCatalog,
    ) -> onnx_runtime_ep_api::Result<Option<Box<dyn onnx_runtime_ep_api::RoutedResidencyGuardHandle>>>
    {
        let onnx_runtime_ep_api::RoutedResidencyRequirement::HostKnownExperts { experts } =
            requirement
        else {
            panic!("declared routed program must not acquire an unknown fused-routing proof")
        };
        assert_eq!(self.live.load(Ordering::SeqCst), 0);
        self.sets.lock().unwrap().push(experts.to_vec());
        if self.refuse.swap(false, Ordering::SeqCst) {
            return Err(EpError::KernelFailed(
                "injected snapshot residency rejection".into(),
            ));
        }
        let proof = onnx_runtime_ep_api::prove_routed_residency(requirement, catalog);
        assert!(
            matches!(proof.coverage(),RoutedResidencyCoverage::ExactExperts {experts: e} if e == experts)
        );
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(Some(Box::new(Guard {
            proof,
            live: self.live.clone(),
        })))
    }
}

#[test]
#[cfg_attr(miri, ignore = "file-backed mmap is unavailable under Miri")]
fn native_dispatch_uses_real_qmoe_snapshot_for_residency_and_recovers_after_refusal() {
    run_qmoe_snapshot(false);
}

#[test]
#[cfg_attr(miri, ignore = "file-backed mmap is unavailable under Miri")]
fn native_dispatch_borrows_qmoe_mapping_without_paging_or_materialization() {
    run_qmoe_snapshot(true);
}

fn run_qmoe_snapshot(mapped: bool) {
    use onnx_runtime_ir::WeightRef;
    const H: usize = 16;
    const E: usize = 4;
    let mut graph = Graph::new();
    graph.opset_imports.insert("com.microsoft".into(), 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, H]));
    let router = graph.create_named_value("router", DataType::Float32, static_shape([2, E]));
    graph.add_input(x);
    graph.add_input(router);
    let mut bytes = Vec::new();
    for bank in 0..2 {
        for expert in 0..E {
            let nibble = if bank == 0 { 9 + expert as u8 } else { 9 };
            bytes.extend(std::iter::repeat_n(nibble | (nibble << 4), H * H / 2));
        }
        bytes.extend((0..E * H).flat_map(|_| 1.0f32.to_le_bytes()));
    }
    let path = std::env::temp_dir().join(format!(
        "nxrt-scoped-routed-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&path, &bytes).unwrap();
    let mut offset = 0;
    let mut init = |name: &str, dtype: DataType, shape: Vec<usize>| {
        let id = graph.create_named_value(name, dtype, static_shape(shape.iter().copied()));
        let length = shape.iter().product::<usize>() * dtype.byte_size();
        graph.set_initializer(
            id,
            WeightRef::External {
                path: path.clone(),
                offset,
                length,
                dtype,
                dims: shape,
            },
        );
        offset += length;
        id
    };
    let w1 = init("w1", DataType::Uint8, vec![E, H, H / 2]);
    let s1 = init("s1", DataType::Float32, vec![E, H, 1]);
    let w2 = init("w2", DataType::Uint8, vec![E, H, H / 2]);
    let s2 = init("s2", DataType::Float32, vec![E, H, 1]);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, H]));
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
    for (key, value) in [
        ("k", 2),
        ("expert_weight_bits", 4),
        ("block_size", 16),
        ("normalize_routing_weights", 1),
    ] {
        node.attributes.insert(key.into(), Attribute::Int(value));
    }
    node.attributes.insert(
        "activation_type".into(),
        Attribute::String("identity".into()),
    );
    graph.insert_node(node);
    graph.add_output(y);
    let mut weights = WeightStore::new();
    weights.map_external(&path).unwrap();
    let weights = Arc::new(weights);
    let mut cpu = CpuExecutionProvider::new().unwrap();
    cpu.initialize(&EpConfig::default()).unwrap();
    let sets = Arc::new(Mutex::new(Vec::new()));
    let live = Arc::new(AtomicUsize::new(0));
    let refuse = Arc::new(AtomicBool::new(false));
    let pages = Arc::new(AtomicUsize::new(0));
    let ep = Arc::new(ProbeEp {
        cpu,
        mapped,
        pages: pages.clone(),
        sets: sets.clone(),
        live: live.clone(),
        refuse: refuse.clone(),
    });
    let mut executor = Executor::build(
        graph.clone(),
        weights.clone(),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    if mapped {
        for handle in executor.weight_handles.values_mut() {
            if let onnx_runtime_ep_api::WeightHandle::Lazy(weight) = handle {
                *weight = onnx_runtime_ep_api::LazyWeight::new(
                    weight.boundary, weight.dtype, weight.shape.clone(), weight.regions.clone(),
                    || -> std::result::Result<onnx_runtime_ep_api::ResidentWeight, onnx_runtime_ep_api::WeightHandleError> {
                        panic!("host delivery must not materialize a full bank")
                    }
                ).unwrap();
            }
        }
    }
    let mut cpu = CpuExecutionProvider::new().unwrap();
    cpu.initialize(&EpConfig::default()).unwrap();
    let mut reference = Executor::build(
        graph,
        weights,
        Arc::new(cpu),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor.expert_region_candidates.len(),
        4,
        "paging capability must create real source catalogs rather than inject test state"
    );
    let input = Tensor::from_f32(&[2, H], &[1.; 2 * H]).unwrap();
    let first = Tensor::from_f32(&[2, E], &[3., -10., 1., -20., 1., -10., 3., -20.]).unwrap();
    let second = Tensor::from_f32(&[2, E], &[-10., 3., -20., 1., -10., 1., -20., 3.]).unwrap();
    if mapped {
        for bad_dtype in [false, true] {
            let saved = executor.weight_handles[&w1].clone();
            let onnx_runtime_ep_api::WeightHandle::Lazy(weight) =
                executor.weight_handles.get_mut(&w1).unwrap()
            else {
                panic!("expected lazy expert bank")
            };
            if bad_dtype {
                weight.dtype = DataType::Int8;
            } else {
                weight.shape[0] += 1;
            }
            let error = executor
                .run(&[("x", &input), ("router", &first)])
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("canonical")
                    && error.contains("input 2")
                    && error.contains("consistent initializer metadata"),
                "{error}"
            );
            assert!(sets.lock().unwrap().is_empty());
            executor.weight_handles.insert(w1, saved);
        }
    }
    for (index, router) in [&first, &second, &first].into_iter().enumerate() {
        if index == 1 {
            refuse.store(true, Ordering::SeqCst);
            let error = executor
                .run(&[("x", &input), ("router", router)])
                .unwrap_err()
                .to_string();
            assert!(error.contains("snapshot residency rejection"), "{error}");
            assert_eq!(live.load(Ordering::SeqCst), 0);
        }
        let actual = executor.run(&[("x", &input), ("router", router)]).unwrap()[0].to_vec_f32();
        let expected = reference.run(&[("x", &input), ("router", router)]).unwrap()[0].to_vec_f32();
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(actual.iter().all(|v| v.is_finite() && *v > 256.));
        assert_eq!(live.load(Ordering::SeqCst), 0);
    }
    assert_eq!(
        *sets.lock().unwrap(),
        [vec![0, 2], vec![1, 3], vec![1, 3], vec![0, 2]]
    );
    assert_eq!(pages.load(Ordering::SeqCst), if mapped { 0 } else { 16 });
    drop(executor);
    drop(reference);
    std::fs::remove_file(path).unwrap();
}
