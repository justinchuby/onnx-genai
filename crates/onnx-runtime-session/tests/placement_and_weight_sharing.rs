//! End-to-end integration tests for Phase 1 vendor-agnostic heterogeneous
//! placement planning, general cross-session weight sharing, and fast
//! group-manifest EPContext caching.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use onnx_runtime_cost_model::{
    DeviceKey, DeviceProfile, DynamicShapeSupport, EpHardwareProfile, ExecutionPhase,
    MeasuredLinkState, MemoryBandwidth, MemoryTopology, PhaseKind, PlacementCostModel,
    QuantizationFormat, RooflineRegime, TransferProfile, WorkloadClass,
};
use onnx_runtime_ep_api::{
    DeviceBuffer, EpConfig, EpError, EpId, ExecutionProvider, Fence, Kernel, KernelConstantInput,
    KernelMatch, Result as EpResult, SharedEpWeightArtifact, SharedWeightGroup,
    SharedWeightSessionGuard, WeightId,
};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{
    DataType, DeviceId, DeviceType, Graph, Node, NodeId, Shape, TensorData, TensorLayout,
    WeightRef, static_shape,
};
use onnx_runtime_loader::{OnnxLoadLimits, WeightStore};
use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};
use onnx_runtime_session::{
    EpCandidate, EpContextDiskCache, EpContextProfileEntry, ExecutionProviderOrder,
    KvPlacementPreference, PhasePlacementOverride, PlacementControl, PlacementPlanner,
    PlacementRationale, RegionSelector, SessionBuilder, Tensor, collect_graph_weight_ids,
};

struct SharedRepackedWeight {
    bytes: usize,
    drops: Arc<AtomicUsize>,
}

impl Drop for SharedRepackedWeight {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

impl SharedEpWeightArtifact for SharedRepackedWeight {
    fn byte_size(&self) -> usize {
        self.bytes
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// CPU-backed test provider that delegates all kernels to `CpuExecutionProvider`
/// and exercises `attach_shared_weight_group` + `prepare_shared_static_constants`
/// to prove zero-duplicate cross-session weight compilation and refcounted drop.
struct WeightSharingCpuEp {
    inner: CpuExecutionProvider,
    attach_calls: Arc<AtomicUsize>,
    compile_calls: Arc<AtomicUsize>,
    artifact_drops: Arc<AtomicUsize>,
}

impl WeightSharingCpuEp {
    fn new(
        attach_calls: Arc<AtomicUsize>,
        compile_calls: Arc<AtomicUsize>,
        artifact_drops: Arc<AtomicUsize>,
    ) -> Arc<Self> {
        let mut inner = CpuExecutionProvider::new().unwrap();
        inner.initialize(&EpConfig::default()).unwrap();
        Arc::new(Self {
            inner,
            attach_calls,
            compile_calls,
            artifact_drops,
        })
    }
}

impl ExecutionProvider for WeightSharingCpuEp {
    fn name(&self) -> &str {
        "weight_sharing_cpu_ep"
    }
    fn device_type(&self) -> DeviceType {
        self.inner.device_type()
    }
    fn device_id(&self) -> DeviceId {
        self.inner.device_id()
    }
    fn initialize(&mut self, config: &EpConfig) -> EpResult<()> {
        self.inner.initialize(config)
    }
    fn shutdown(&mut self) -> EpResult<()> {
        self.inner.shutdown()
    }
    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        self.inner
            .supports_op(op, opset, shapes, input_dtypes, layouts)
    }
    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> EpResult<Box<dyn Kernel>> {
        self.inner.get_kernel(op, shapes, opset)
    }
    fn allocate(&self, size: usize, alignment: usize) -> EpResult<DeviceBuffer> {
        self.inner.allocate(size, alignment)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> EpResult<()> {
        self.inner.deallocate(buffer)
    }
    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> EpResult<()> {
        self.inner.copy(src, dst, size)
    }
    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> EpResult<Fence> {
        self.inner.copy_async(src, dst, size)
    }
    fn sync(&self) -> EpResult<()> {
        self.inner.sync()
    }
    fn attach_shared_weight_group(&self, _group: &SharedWeightGroup) -> EpResult<()> {
        self.attach_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn prepare_shared_static_constants(
        &self,
        _node: &Node,
        _opset: u64,
        _constant_inputs: &[bool],
        constants: &[Option<KernelConstantInput<'_>>],
        weight_ids: &[Option<WeightId>],
        group: &SharedWeightGroup,
        session: &SharedWeightSessionGuard,
    ) -> EpResult<Option<Arc<dyn Any + Send + Sync>>> {
        let ns = self.shared_weight_namespace();
        let mut last = None;
        for (constant, wid) in constants.iter().zip(weight_ids.iter()) {
            let (Some(c), Some(wid)) = (constant, wid) else {
                continue;
            };
            let bytes = c.bytes.len();
            let (art, _hit) =
                group.get_or_compile_ep_weight::<_, EpError>(session, &ns, *wid, || {
                    self.compile_calls.fetch_add(1, Ordering::SeqCst);
                    Ok(Arc::new(SharedRepackedWeight {
                        bytes,
                        drops: Arc::clone(&self.artifact_drops),
                    }))
                })?;
            last = Some(art as Arc<dyn Any + Send + Sync>);
        }
        Ok(last)
    }
}

fn make_linear_graph(seq_len: usize, w_vals: &[f32], extra_bias: Option<&[f32]>) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 21);
    let x = g.create_named_value("x", DataType::Float32, static_shape([1, seq_len, 4]));
    g.add_input(x);

    let w = g.create_named_value("base_w", DataType::Float32, static_shape([4, 4]));
    let w_bytes: Vec<u8> = w_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    g.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![4, 4],
            w_bytes,
        ))),
    );

    let mm_out = g.create_named_value("mm_out", DataType::Float32, static_shape([1, seq_len, 4]));
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![mm_out],
    ));

    if let Some(bias_vals) = extra_bias {
        let b = g.create_named_value("lora_bias", DataType::Float32, static_shape([4]));
        let b_bytes: Vec<u8> = bias_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.set_initializer(
            b,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![4],
                b_bytes,
            ))),
        );
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, seq_len, 4]));
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(mm_out), Some(b)],
            vec![y],
        ));
        g.add_output(y);
    } else {
        g.add_output(mm_out);
    }
    g
}

#[test]
fn general_cross_session_weight_sharing_covers_prefill_decode_buckets_and_lora_siblings() {
    let attach_calls = Arc::new(AtomicUsize::new(0));
    let compile_calls = Arc::new(AtomicUsize::new(0));
    let artifact_drops = Arc::new(AtomicUsize::new(0));
    let ep = WeightSharingCpuEp::new(
        Arc::clone(&attach_calls),
        Arc::clone(&compile_calls),
        Arc::clone(&artifact_drops),
    );

    // 4x4 identity matrix base weight shared across ALL four sessions.
    let mut base_w = vec![0.0f32; 16];
    for i in 0..4 {
        base_w[i * 4 + i] = 2.0;
    }
    let lora_bias = [1.0f32, 2.0, 3.0, 4.0];

    let group = SharedWeightGroup::new("multi-profile-family");
    let build_session = |label: &str, seq: usize, bias: Option<&[f32]>| {
        SessionBuilder::new()
            .model_graph(
                make_linear_graph(seq, &base_w, bias),
                Arc::new(WeightStore::new()),
            )
            .execution_provider(Arc::clone(&ep) as Arc<dyn ExecutionProvider>)
            .weight_sharing_group(&group)
            .weight_sharing_profile_name(label)
            .build()
            .unwrap()
    };

    // 4 distinct sessions: AR-64 prefill, AR-1 decode, AR-128 context bucket,
    // and a LoRA/overlay sibling with an extra adapter weight.
    let mut s_ar64 = build_session("prefill-ar64", 64, None);
    let mut s_ar1 = build_session("decode-ar1", 1, None);
    let s_ar128 = build_session("bucket-ar128", 128, None);
    let mut s_lora = build_session("lora-sibling", 1, Some(&lora_bias));

    assert_eq!(attach_calls.load(Ordering::SeqCst), 4);
    // Base weight compiled ONCE across all 4 sessions; LoRA bias compiled ONCE -> 2 total!
    assert_eq!(compile_calls.load(Ordering::SeqCst), 2);
    assert_eq!(artifact_drops.load(Ordering::SeqCst), 0);

    let stats = group.stats();
    assert_eq!(stats.active_sessions, 4);
    assert_eq!(stats.unique_weights, 2); // base_w + lora_bias
    assert_eq!(stats.deduplicated_hits, 3); // base_w reused 3 times
    assert_eq!(stats.deduplicated_bytes_saved, 3 * 64); // 3 * (16 * 4B)
    assert_eq!(stats.ep_weight_artifacts, 2);

    // Verify all sessions execute accurately.
    let x1 = Tensor::from_f32(&[1, 1, 4], &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let out_ar1 = s_ar1.run(&[("x", &x1)]).unwrap();
    assert_eq!(out_ar1[0].to_vec_f32(), vec![2.0, 4.0, 6.0, 8.0]);

    let out_lora = s_lora.run(&[("x", &x1)]).unwrap();
    assert_eq!(out_lora[0].to_vec_f32(), vec![3.0, 6.0, 9.0, 12.0]);

    let x64 = Tensor::from_f32(&[1, 64, 4], &vec![1.0f32; 64 * 4]).unwrap();
    let out_ar64 = s_ar64.run(&[("x", &x64)]).unwrap();
    assert_eq!(out_ar64[0].shape, vec![1, 64, 4]);

    // Dropping LoRA drops ONLY the LoRA bias artifact; base_w stays alive for AR-64/AR-1/AR-128!
    drop(s_lora);
    assert_eq!(group.active_session_count(), 3);
    assert_eq!(artifact_drops.load(Ordering::SeqCst), 1);
    assert_eq!(group.stats().unique_weights, 1);

    // Dropping AR-64 & AR-128 keeps base_w alive for AR-1!
    drop(s_ar64);
    drop(s_ar128);
    assert_eq!(group.active_session_count(), 1);
    assert_eq!(artifact_drops.load(Ordering::SeqCst), 1);

    // Dropping the final session releases base_w cleanly!
    drop(s_ar1);
    assert_eq!(group.active_session_count(), 0);
    assert_eq!(group.stats().unique_weights, 0);
    assert_eq!(group.stats().ep_weight_artifacts, 0);
    assert_eq!(artifact_drops.load(Ordering::SeqCst), 2);
}

#[test]
fn placement_planner_handles_sparse_gather_kv_policy_phase_overrides_and_governor_spilling() {
    struct MockEp {
        name: String,
        device: DeviceId,
    }
    impl ExecutionProvider for MockEp {
        fn name(&self) -> &str {
            &self.name
        }
        fn device_type(&self) -> DeviceType {
            self.device.device_type
        }
        fn device_id(&self) -> DeviceId {
            self.device
        }
        fn initialize(&mut self, _: &EpConfig) -> EpResult<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> EpResult<()> {
            Ok(())
        }
        fn supports_op(
            &self,
            _: &Node,
            _: u64,
            _: &[Shape],
            _: &[DataType],
            _: &[TensorLayout],
        ) -> KernelMatch {
            KernelMatch::Supported {
                cost: onnx_runtime_ep_api::Cost::default(),
                workspace_planning: onnx_runtime_ep_api::WorkspacePlanning::None,
                required_input_layouts: None,
                output_layouts: Vec::new(),
            }
        }
        fn get_kernel(&self, _: &Node, _: &[Vec<usize>], _: u64) -> EpResult<Box<dyn Kernel>> {
            Err(EpError::NotInitialized)
        }
        fn allocate(&self, _: usize, _: usize) -> EpResult<DeviceBuffer> {
            Err(EpError::NotInitialized)
        }
        fn deallocate(&self, _: DeviceBuffer) -> EpResult<()> {
            Ok(())
        }
        fn copy(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> EpResult<()> {
            Ok(())
        }
        fn copy_async(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> EpResult<Fence> {
            Ok(Fence::default())
        }
        fn sync(&self) -> EpResult<()> {
            Ok(())
        }
    }

    let accel_dev = DeviceId::new(DeviceType::Custom(2), 0);
    let cpu_dev = DeviceId::cpu();

    let mut accel_dp = DeviceProfile::new("npu-or-gpu");
    accel_dp.memory_bandwidth = MemoryBandwidth::from_samples([(1, 100.0e9)]);
    accel_dp.compute_throughput.set(DataType::Float16, 20.0e12);
    accel_dp.launch_overhead = Some(Duration::from_micros(15));
    let accel_hw = EpHardwareProfile::from_device_profile(accel_dp)
        .with_dynamic_shape_support(DynamicShapeSupport::FixedOnly)
        .with_memory_topology(MemoryTopology::DiscreteDevice)
        .with_preferred_quantization([QuantizationFormat::Int4Block, QuantizationFormat::Float16]);

    let mut cpu_dp = DeviceProfile::new("host-cpu");
    cpu_dp.memory_bandwidth = MemoryBandwidth::from_samples([(1, 60.0e9)]);
    cpu_dp.compute_throughput.set(DataType::Float16, 0.5e12);
    cpu_dp.launch_overhead = Some(Duration::from_micros(2));
    let cpu_hw = EpHardwareProfile::from_device_profile(cpu_dp)
        .with_dynamic_shape_support(DynamicShapeSupport::Full)
        .with_memory_topology(MemoryTopology::UnifiedHost);

    let mut model = PlacementCostModel::new();
    model.set_hardware_profile(DeviceKey::from(accel_dev), accel_hw.clone());
    model.set_hardware_profile(DeviceKey::from(cpu_dev), cpu_hw.clone());
    let xfer = TransferProfile {
        latency_base: Some(Duration::from_micros(5)),
        pinned_bandwidth: Some(25.0e9),
        pageable_bandwidth: Some(12.0e9),
        is_async_capable: true,
        measured_link_state: MeasuredLinkState::Active,
    };
    model.set_transfer_profile(
        DeviceKey::from(cpu_dev),
        DeviceKey::from(accel_dev),
        xfer.clone(),
    );
    model.set_transfer_profile(DeviceKey::from(accel_dev), DeviceKey::from(cpu_dev), xfer);

    let candidates = vec![
        EpCandidate::new(
            EpId(0),
            Arc::new(MockEp {
                name: "accel_ep".into(),
                device: accel_dev,
            }),
            accel_hw,
        ),
        EpCandidate::new(
            EpId(1),
            Arc::new(MockEp {
                name: "cpu_ep".into(),
                device: cpu_dev,
            }),
            cpu_hw,
        ),
    ];

    // Build a graph with:
    //   1) High-vocab sparse Gather ([16384, 512] FP16 = 16 MiB table, 64 tokens)
    //   2) Compute-bound MatMul ([1, 64, 512] x [512, 512] FP16 = 512 KiB weight;
    //      33.5 MFLOPs -> ~67 us on CPU vs ~22 us on Accel including launch+transfer)
    //   3) Standard opset-23 Attention node (no com.microsoft::GroupQueryAttention!)
    let mut g = Graph::new();
    g.set_opset_import("", 23);
    let ids = g.create_named_value("input_ids", DataType::Int64, static_shape([1, 64]));
    g.add_input(ids);
    let table = g.create_named_value("embed_table", DataType::Float16, static_shape([16384, 512]));
    g.set_initializer(
        table,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float16,
            vec![16384, 512],
            vec![0u8; 16384 * 512 * 2],
        ))),
    );
    let h0 = g.create_named_value("h0", DataType::Float16, static_shape([1, 64, 512]));
    let n_gather = g.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(table), Some(ids)],
        vec![h0],
    ));

    let w_proj = g.create_named_value("w_proj", DataType::Float16, static_shape([512, 512]));
    g.set_initializer(
        w_proj,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float16,
            vec![512, 512],
            vec![0u8; 512 * 512 * 2],
        ))),
    );
    let h1 = g.create_named_value("h1", DataType::Float16, static_shape([1, 64, 512]));
    let n_proj = g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(h0), Some(w_proj)],
        vec![h1],
    ));

    let attn_out = g.create_named_value("attn_out", DataType::Float16, static_shape([1, 64, 512]));
    let n_attn = g.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(h1), Some(h1), Some(h1)],
        vec![attn_out],
    ));
    g.add_output(attn_out);

    // Phase override for Prefill: HostDynamic KV + 1 MiB device budget ->
    // 4 MiB sparse embedding table MUST stay/spill on host CPU, 64 KiB dense
    // projection stays on accelerator, and Attention follows HostDynamic policy!
    let gov = LedgerGovernor::new(LeaseLedger::new(1024 * 1024, 64 * 1024 * 1024, 0));
    let prefill_ov = PhasePlacementOverride {
        kv_placement: Some(KvPlacementPreference::HostDynamic),
        pinned_regions: vec![(
            RegionSelector::Workload(WorkloadClass::SparseEmbeddingLookup),
            EpId(1),
        )],
        ..Default::default()
    };

    let plan = PlacementPlanner::new(candidates.clone())
        .with_cost_model(model.clone())
        .with_memory_governor(&gov)
        .with_control(
            PlacementControl::new()
                .phase(ExecutionPhase::Prefill { token_count: 64 })
                .phase_override(PhaseKind::Prefill, prefill_ov),
        )
        .plan(&g, None, &OnnxLoadLimits::default())
        .unwrap();

    assert_eq!(plan.heterogeneous.node_placement[&n_gather], EpId(1));
    assert_eq!(plan.heterogeneous.node_placement[&n_proj], EpId(0));
    assert_eq!(plan.heterogeneous.node_placement[&n_attn], EpId(1));

    // Switch KV placement to DeviceStatic -> Attention moves to accelerator EpId(0)!
    let plan_static_kv = PlacementPlanner::new(candidates)
        .with_cost_model(model)
        .with_memory_governor(&gov)
        .with_control(
            PlacementControl::new()
                .phase(ExecutionPhase::Prefill { token_count: 64 })
                .kv_placement(KvPlacementPreference::DeviceStatic)
                .pin_region(
                    RegionSelector::Workload(WorkloadClass::SparseEmbeddingLookup),
                    EpId(1),
                ),
        )
        .plan(&g, None, &OnnxLoadLimits::default())
        .unwrap();

    assert_eq!(
        plan_static_kv.heterogeneous.node_placement[&n_gather],
        EpId(1)
    );
    assert_eq!(
        plan_static_kv.heterogeneous.node_placement[&n_proj],
        EpId(0)
    );
    assert_eq!(
        plan_static_kv.heterogeneous.node_placement[&n_attn],
        EpId(0)
    );
    assert_eq!(
        plan_static_kv.kv_placement,
        KvPlacementPreference::DeviceStatic
    );
    assert!(plan_static_kv.total_estimated_time.is_some());
    assert!(plan_static_kv.partitions.iter().any(
        |p| p.regime == RooflineRegime::ComputeBound || p.regime == RooflineRegime::MemoryBound
    ));
}

#[test]
fn session_builder_validates_placement_control_and_exposes_plan() {
    let mut cpu = CpuExecutionProvider::new().unwrap();
    cpu.initialize(&EpConfig::default()).unwrap();
    let cpu = Arc::new(cpu);

    let g = make_linear_graph(1, &[1.0; 16], None);
    let session = SessionBuilder::new()
        .model_graph(g.clone(), Arc::new(WeightStore::new()))
        .execution_providers(ExecutionProviderOrder::new(cpu.clone()))
        .placement_control(
            PlacementControl::new()
                .require_exclusive(EpId(0))
                .phase(ExecutionPhase::Decode { batch_size: 1 }),
        )
        .build()
        .unwrap();

    let plan = session
        .placement_plan()
        .expect("placement_plan must be retained when placement_control is configured");
    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].ep, EpId(0));
    assert!(matches!(
        plan.partitions[0].rationale,
        PlacementRationale::ExclusiveRequirement
    ));

    // Tight budget with no fallback EP must fail closed with an actionable error.
    let err = SessionBuilder::new()
        .model_graph(g, Arc::new(WeightStore::new()))
        .execution_providers(ExecutionProviderOrder::new(cpu))
        .placement_control(PlacementControl::new().max_device_bytes(EpId(0), 8))
        .build()
        .err()
        .expect("insufficient budget with no fallback must fail closed");
    assert!(
        err.to_string().contains("exceeds its budget"),
        "expected actionable budget error, got: {err}"
    );
}

#[test]
fn epcontext_disk_cache_manifest_tracks_shared_group_profiles() {
    let dir = std::env::temp_dir().join(format!(
        "nxrt-integration-epctx-group-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let cache = EpContextDiskCache::new(&dir);
    let store = WeightStore::new();
    let g = make_linear_graph(8, &[1.0; 16], None);
    let wids: Vec<String> = collect_graph_weight_ids(&g, &store)
        .unwrap()
        .into_iter()
        .map(|w| w.to_hex())
        .collect();
    assert_eq!(wids.len(), 1);

    let key_a = onnx_runtime_session::EpContextCacheKey::from_hex("a".repeat(64)).unwrap();
    let entry_a = cache.entry(&key_a);
    let manifest = cache
        .register_group_profile(
            "shared-group-1",
            EpContextProfileEntry {
                profile_name: "prefill-ar64".into(),
                cache_key: key_a,
                ctx_onnx_path: entry_a.ctx_onnx_path,
                compat_path: entry_a.compat_path,
                plugin_provider: "GenericPluginEp".into(),
                weight_ids: wids,
                added_at_unix_secs: 1,
            },
            None,
        )
        .unwrap();
    assert_eq!(manifest.profiles.len(), 1);
    assert_eq!(manifest.shared_weight_ids.len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn session_execution_honors_hard_placement_constraints_and_shares_weights_across_mixed_partitions()
{
    struct CountingCpuEp {
        name: String,
        inner: CpuExecutionProvider,
        kernel_calls: Arc<AtomicUsize>,
        compile_calls: Arc<AtomicUsize>,
        artifact_drops: Arc<AtomicUsize>,
    }

    impl CountingCpuEp {
        fn new(name: &str) -> (Arc<Self>, Arc<AtomicUsize>, Arc<AtomicUsize>) {
            let mut inner = CpuExecutionProvider::new().unwrap();
            inner.initialize(&EpConfig::default()).unwrap();
            let kernel_calls = Arc::new(AtomicUsize::new(0));
            let compile_calls = Arc::new(AtomicUsize::new(0));
            let ep = Arc::new(Self {
                name: name.to_string(),
                inner,
                kernel_calls: Arc::clone(&kernel_calls),
                compile_calls: Arc::clone(&compile_calls),
                artifact_drops: Arc::new(AtomicUsize::new(0)),
            });
            (ep, kernel_calls, compile_calls)
        }
    }

    impl ExecutionProvider for CountingCpuEp {
        fn name(&self) -> &str {
            &self.name
        }
        fn device_type(&self) -> DeviceType {
            self.inner.device_type()
        }
        fn device_id(&self) -> DeviceId {
            self.inner.device_id()
        }
        fn initialize(&mut self, config: &EpConfig) -> EpResult<()> {
            self.inner.initialize(config)
        }
        fn shutdown(&mut self) -> EpResult<()> {
            self.inner.shutdown()
        }
        fn supports_op(
            &self,
            op: &Node,
            opset: u64,
            shapes: &[Shape],
            input_dtypes: &[DataType],
            layouts: &[TensorLayout],
        ) -> KernelMatch {
            self.inner
                .supports_op(op, opset, shapes, input_dtypes, layouts)
        }
        fn get_kernel(
            &self,
            op: &Node,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.kernel_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.get_kernel(op, shapes, opset)
        }
        fn allocate(&self, size: usize, alignment: usize) -> EpResult<DeviceBuffer> {
            self.inner.allocate(size, alignment)
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> EpResult<()> {
            self.inner.deallocate(buffer)
        }
        fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> EpResult<()> {
            self.inner.copy(src, dst, size)
        }
        fn copy_async(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            size: usize,
        ) -> EpResult<Fence> {
            self.inner.copy_async(src, dst, size)
        }
        fn sync(&self) -> EpResult<()> {
            self.inner.sync()
        }
        fn prepare_shared_static_constants(
            &self,
            _node: &Node,
            _opset: u64,
            _constant_inputs: &[bool],
            constants: &[Option<KernelConstantInput<'_>>],
            weight_ids: &[Option<WeightId>],
            group: &SharedWeightGroup,
            session: &SharedWeightSessionGuard,
        ) -> EpResult<Option<Arc<dyn Any + Send + Sync>>> {
            let ns = self.shared_weight_namespace();
            let mut last = None;
            for (constant, wid) in constants.iter().zip(weight_ids.iter()) {
                let (Some(c), Some(wid)) = (constant, wid) else {
                    continue;
                };
                let bytes = c.bytes.len();
                let (art, _) =
                    group.get_or_compile_ep_weight::<_, EpError>(session, &ns, *wid, || {
                        self.compile_calls.fetch_add(1, Ordering::SeqCst);
                        Ok(Arc::new(SharedRepackedWeight {
                            bytes,
                            drops: Arc::clone(&self.artifact_drops),
                        }))
                    })?;
                last = Some(art as Arc<dyn Any + Send + Sync>);
            }
            Ok(last)
        }
    }

    let mut base_w = vec![0.0f32; 16];
    for i in 0..4 {
        base_w[i * 4 + i] = 2.0;
    }
    let bias = [1.0f32, 2.0, 3.0, 4.0];

    // 1. Two eligible EPs: require_exclusive(EpId(1)) MUST execute ONLY on ep1, never ep0!
    let (ep0, k0, _) = CountingCpuEp::new("ep_zero");
    let (ep1, k1, _) = CountingCpuEp::new("ep_one");
    let order = ExecutionProviderOrder::new(ep0 as Arc<dyn ExecutionProvider>)
        .then(ep1 as Arc<dyn ExecutionProvider>);
    let mut sess = SessionBuilder::new()
        .model_graph(
            make_linear_graph(1, &base_w, Some(&bias)),
            Arc::new(WeightStore::new()),
        )
        .execution_providers(order)
        .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
        .build()
        .unwrap();
    let x = Tensor::from_f32(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let outs = sess.run(&[("x", &x)]).unwrap();
    assert_eq!(outs[0].to_vec_f32(), vec![3.0, 6.0, 9.0, 12.0]);
    assert_eq!(
        k0.load(Ordering::SeqCst),
        0,
        "EpId(0) must never execute when require_exclusive(EpId(1)) is active"
    );
    assert!(
        k1.load(Ordering::SeqCst) > 0,
        "EpId(1) must execute all kernels when require_exclusive(EpId(1)) is active"
    );

    // 2. Mixed 2-EP split via pin_region + SharedWeightGroup across TWO sibling sessions:
    //    - Both EPs execute their assigned partitions (MatMul on ep_a, Add on ep_b)
    //    - SharedWeightGroup threads into mixed partitions so base_w compiles ONCE on ep_a
    //      and bias compiles ONCE on ep_b across both sessions
    //    - Inline Arc<TensorData> host backing is literally deduplicated (Arc::ptr_eq)!
    let (ep_a, ka, ca) = CountingCpuEp::new("ep_a");
    let (ep_b, kb, cb) = CountingCpuEp::new("ep_b");
    let group = SharedWeightGroup::new("mixed-split-group");

    let build_mixed_sibling = |seq: usize, name: &str| {
        let g = make_linear_graph(seq, &base_w, Some(&bias));
        let add_node = g
            .nodes()
            .iter()
            .find_map(|(id, n)| (n.op_type == "Add").then_some(id))
            .unwrap();
        let order = ExecutionProviderOrder::new(Arc::clone(&ep_a) as Arc<dyn ExecutionProvider>)
            .then(Arc::clone(&ep_b) as Arc<dyn ExecutionProvider>);
        SessionBuilder::new()
            .model_graph(g, Arc::new(WeightStore::new()))
            .execution_providers(order)
            .weight_sharing_group(&group)
            .weight_sharing_profile_name(name)
            .placement_control(PlacementControl::new().pin_region(
                RegionSelector::Nodes(std::collections::BTreeSet::from([add_node])),
                EpId(1),
            ))
            .build()
            .unwrap()
    };

    let mut s1 = build_mixed_sibling(1, "split-ar1");
    let mut s2 = build_mixed_sibling(4, "split-ar4");

    assert!(
        ka.load(Ordering::SeqCst) > 0,
        "ep_a must run MatMul partition"
    );
    assert!(kb.load(Ordering::SeqCst) > 0, "ep_b must run Add partition");
    assert_eq!(
        ca.load(Ordering::SeqCst),
        1,
        "mixed partition ep_a must compile base_w ONCE across both sibling sessions"
    );
    assert_eq!(
        cb.load(Ordering::SeqCst),
        1,
        "mixed partition ep_b must compile bias ONCE across both sibling sessions"
    );

    // Verify inline host Arc<TensorData> is genuinely deduplicated across s1 and s2!
    let find_inline_arc = |sess: &onnx_runtime_session::InferenceSession, name: &str| {
        let g = sess.graph();
        g.initializers()
            .iter()
            .find_map(|(&vid, wref)| {
                if g.value(vid).name.as_deref() == Some(name)
                    && let WeightRef::Inline(arc) = wref
                {
                    Some(Arc::clone(arc))
                } else {
                    None
                }
            })
            .unwrap()
    };
    assert!(
        Arc::ptr_eq(
            &find_inline_arc(&s1, "base_w"),
            &find_inline_arc(&s2, "base_w")
        ),
        "SharedWeightGroup must deduplicate inline Arc<TensorData> host backing across sibling sessions"
    );

    let out1 = s1.run(&[("x", &x)]).unwrap();
    assert_eq!(out1[0].to_vec_f32(), vec![3.0, 6.0, 9.0, 12.0]);
    let x4 = Tensor::from_f32(&[1, 4, 4], &[1.0f32; 16]).unwrap();
    let out2 = s2.run(&[("x", &x4)]).unwrap();
    assert_eq!(out2[0].shape, vec![1, 4, 4]);
}
