use super::*;
use onnx_runtime_memory_api::{DeviceKey, MemoryError};
use onnx_runtime_memory_governor::{
    CapacityRange, HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryAuthorityId,
    MemoryLease, ProcessMemoryManager,
};

struct FixedBooks(LedgerGovernor);
impl MemoryGovernor for FixedBooks {
    fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
        self.0.authority_id(tier)
    }
    fn reserve(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> std::result::Result<MemoryLease, MemoryError> {
        self.0.reserve(tier, bytes, role, holder)
    }
    fn try_reserve_range(
        &self,
        tier: Tier,
        capacity: CapacityRange,
        role: MemoryRole,
        holder: HolderId,
    ) -> std::result::Result<Option<MemoryLease>, MemoryError> {
        self.0.try_reserve_range(tier, capacity, role, holder)
    }
    fn used(&self, tier: Tier) -> u64 {
        self.0.used(tier)
    }
    fn available(&self, tier: Tier) -> u64 {
        self.0.available(tier)
    }
}

#[test]
fn block_weight_state_is_node_scoped_across_shapes_eviction_and_sessions() {
    const CHILD: &str = "NXRT_BLOCK_NODE_STATE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = concat!(
            module_path!(),
            "::block_weight_state_is_node_scoped_across_shapes_eviction_and_sessions"
        )
        .split_once("::")
        .unwrap()
        .1;
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .env("ONNX_RUNTIME_KERNEL_CACHE_VARIANTS_PER_NODE", "2")
            .env("NXRT_CPU_GEMM_BACKEND", "generic")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed;"));
        return;
    }
    for constant in [true, false] {
        for nodes in [1usize, 2] {
            let mut graph = streamed_workspace_graph();
            let original = graph.node(NodeId(0)).clone();
            let packed = original.inputs[1].unwrap();
            let shape = graph.value(original.outputs[0].unwrap()).shape.clone();
            for index in 1..nodes {
                let output = graph.create_named_value(
                    format!("peer_{index}"),
                    DataType::Float32,
                    shape.clone(),
                );
                let mut node = original.clone();
                node.id = NodeId(index as u32);
                node.outputs = vec![Some(output)];
                graph.insert_node(node);
                graph.add_output(output);
            }
            if !constant {
                graph.add_input(packed);
            }
            let books = Arc::new(FixedBooks(LedgerGovernor::new(
                LeaseLedger::new_for_device(DeviceKey::HOST, 0, 1 << 20, 0),
            )));
            let manager = ProcessMemoryManager::new().unwrap();
            let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
            let memory = onnx_runtime_ep_cpu::DerivedWeightMemory::governed(
                books.as_ref(),
                HolderId::new(13),
            )
            .unwrap();
            let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
                memory,
                onnx_runtime_ep_cpu::CpuWeightCacheLimits {
                    dense_bytes: 1 << 20,
                    expert_bytes: 0,
                },
            )
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
            let cpu: Arc<dyn ExecutionProvider> =
                Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
            let mut executor = Executor::build(
                graph.clone(),
                Arc::new(WeightStore::new()),
                cpu.clone(),
                None,
                None,
                &Default::default(),
            )
            .unwrap();
            let expected = if constant {
                35 * 13 * 4 * nodes as u64
            } else {
                0
            };
            let mut weight =
                Tensor::from_raw(DataType::Uint8, vec![13, 2, 17], &vec![0; 13 * 2 * 17]).unwrap();
            let weight_address = weight.as_bytes().as_ptr() as usize;
            for (round, rows) in [3, 1, 5, 2, 4, 1, 3].into_iter().enumerate() {
                let input = Tensor::from_f32(&[rows, 35], &vec![1.; rows * 35]).unwrap();
                let factor = if round % 2 == 0 { 1f32 } else { 2. };
                let mut bytes = vec![if factor == 1. { 0x22 } else { 0x44 }; 13 * 2 * 17];
                for block in bytes.chunks_exact_mut(17) {
                    block[0] = 127;
                }
                weight.copy_from_host_at(0, &bytes).unwrap();
                assert_eq!(
                    weight.as_bytes().as_ptr() as usize,
                    weight_address,
                    "mutable payload changes must keep the same input address"
                );
                let inputs = if constant {
                    vec![("a", &input)]
                } else {
                    vec![("a", &input), ("b", &weight)]
                };
                let outputs = executor.run(&inputs).unwrap();
                assert_eq!(outputs.len(), nodes);
                for output in &outputs {
                    assert_eq!(
                        output.as_bytes(),
                        (35f32 * if constant { 1. } else { factor })
                            .to_le_bytes()
                            .repeat(rows * 13)
                    );
                }
                drop(outputs);
                pool.trim_idle(u64::MAX).unwrap();
                assert_eq!(manager.process_used(Tier::Host), 0);
                assert_eq!(
                    books.used(Tier::Host),
                    expected,
                    "constant={constant}, nodes={nodes}, rows={rows}: shape variants must not duplicate retained decoded weights"
                );
            }
            assert!(
                executor.cache.stats().evictions > 0,
                "exercise real per-node variant eviction"
            );
            // Retire every compiled variant, not merely the coldest shape.
            // The independent node state must keep its single funded payload.
            executor.cache.entries.clear();
            executor.cache.last_used.clear();
            executor.kernel_bindings.fill(None);
            assert_eq!(
                books.used(Tier::Host),
                expected,
                "retiring every compiled kernel must not retire node-owned weights"
            );
            let mut peer = Executor::build(
                graph,
                Arc::new(WeightStore::new()),
                cpu,
                None,
                None,
                &Default::default(),
            )
            .unwrap();
            let input = Tensor::from_f32(&[1, 35], &[1.; 35]).unwrap();
            let mut bytes = vec![0x22; 13 * 2 * 17];
            for block in bytes.chunks_exact_mut(17) {
                block[0] = 127;
            }
            let weight = Tensor::from_raw(DataType::Uint8, vec![13, 2, 17], &bytes).unwrap();
            let inputs = if constant {
                vec![("a", &input)]
            } else {
                vec![("a", &input), ("b", &weight)]
            };
            assert_eq!(executor.run(&inputs).unwrap().len(), nodes);
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(
                books.used(Tier::Host),
                expected,
                "reconstruction after complete variant retirement must reuse node-owned weights"
            );
            assert_eq!(peer.run(&inputs).unwrap().len(), nodes);
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(
                books.used(Tier::Host),
                2 * expected,
                "sessions own independent retained representations"
            );
            drop(executor);
            assert_eq!(books.used(Tier::Host), expected);
            drop(peer);
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(manager.process_used(Tier::Host), 0);
        }
    }
}
