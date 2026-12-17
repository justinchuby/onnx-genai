//! Nonzero CPU-kernel-backed reference target for cache scheduling.
//! The CPU reference adapter is test-only; GPU validation uses a real plugin.
//! No GPU performance, residency or resource-accounting claim comes from CPU CI.
use super::*;
use onnx_runtime_ep_api::{ExpertCachePolicy, ExpertPlacementPolicy};
use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Default)]
struct Observation {
    compiles: AtomicUsize,
    calls: AtomicUsize,
    failures: AtomicBool,
    compile_failures: AtomicBool,
    preparation_failures: AtomicBool,
    execution_panics: AtomicBool,
    live_bodies: AtomicUsize,
}
struct Body {
    inner: Box<dyn Kernel>,
    observation: Arc<Observation>,
}
impl Drop for Body {
    fn drop(&mut self) {
        self.observation.live_bodies.fetch_sub(1, Ordering::Relaxed);
    }
}
impl Kernel for Body {
    fn workspace_requirement(
        &self,
        inputs: &[onnx_runtime_ep_api::TensorMetadata<'_>],
        outputs: &[onnx_runtime_ep_api::OutputMetadata<'_>],
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspacePreparation> {
        self.inner.workspace_requirement(inputs, outputs)
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[onnx_runtime_ep_api::TensorMetadata<'_>],
        output_metadata: &[onnx_runtime_ep_api::OutputMetadata<'_>],
        cached: Option<onnx_runtime_ep_api::WorkspacePreparation>,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        if self
            .observation
            .preparation_failures
            .load(Ordering::Relaxed)
        {
            return Err(EpError::KernelFailed(
                "injected cached expert preparation failure".into(),
            ));
        }
        self.inner.workspace_requirement_for_execution(
            inputs,
            outputs,
            metadata,
            output_metadata,
            cached,
        )
    }
    fn workspace_requirement_for_bound_execution(
        &self,
        workspace: Option<WorkspaceView>,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceRequirement> {
        self.inner
            .workspace_requirement_for_bound_execution(workspace)
    }
    fn execute(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> onnx_runtime_ep_api::Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.observation.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.execute_in_context(inputs, outputs, context)?;
        assert!(
            !self.observation.execution_panics.load(Ordering::Relaxed),
            "injected cached expert execution panic"
        );
        if self.observation.failures.load(Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "injected cached expert failure after actual computation".into(),
            ));
        }
        Ok(())
    }
}
// CPU CI uses the existing Native graph compiler as an independent nonzero
// reference target. Only this test adapter copies its owned result into the
// caller's output; production targets must support CallerProvided directly.
struct ReferenceBody {
    inner: Box<dyn Kernel>,
}
impl ReferenceBody {
    fn compile(
        mut request: TensorBodyRequest<'_>,
        provider: Arc<dyn ExecutionProvider>,
    ) -> onnx_runtime_ep_api::Result<Self> {
        request.output_storage = onnx_runtime_ep_api::TensorBodyOutputStorage::KernelOwned;
        Ok(Self {
            inner: provider.get_tensor_body_kernel(request)?,
        })
    }
}
impl Kernel for ReferenceBody {
    fn workspace_requirement(
        &self,
        _: &[onnx_runtime_ep_api::TensorMetadata<'_>],
        _: &[onnx_runtime_ep_api::OutputMetadata<'_>],
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspacePreparation> {
        Ok(onnx_runtime_ep_api::WorkspacePreparation::Ready(
            onnx_runtime_ep_api::WorkspaceRequirement::NONE,
        ))
    }
    fn execute(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> onnx_runtime_ep_api::Result<()> {
        let results = self.inner.execute_kernel_sized(
            inputs,
            &vec![true; outputs.len()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )?;
        for (result, output) in results.into_iter().zip(outputs) {
            let result = result.expect("requested reference output");
            assert_eq!(result.shape, output.shape);
            assert_eq!(result.dtype, output.dtype);
            assert_eq!(result.bytes.len(), output.byte_size());
            // SAFETY: caller lends exclusive live Host output backing of this
            // checked extent; the owned reference result is a distinct buffer.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    result.bytes.as_ptr(),
                    output.data_ptr_mut::<u8>(),
                    result.bytes.len(),
                );
            }
        }
        Ok(())
    }
}
struct Target {
    reference: bool,
    inner: Arc<dyn ExecutionProvider>,
    observation: Arc<Observation>,
}
impl ExecutionProvider for Target {
    fn name(&self) -> &str {
        "observed native expert cache"
    }
    fn device_type(&self) -> onnx_runtime_ir::DeviceType {
        self.inner.device_type()
    }
    fn device_id(&self) -> onnx_runtime_ir::DeviceId {
        self.inner.device_id()
    }
    fn initialize(&mut self, _: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
    fn workspace_preparation_context(&self) -> onnx_runtime_ep_api::WorkspaceContextReader {
        self.inner.workspace_preparation_context()
    }
    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[onnx_runtime_ir::Shape],
        dtypes: &[DataType],
        layouts: &[onnx_runtime_ir::TensorLayout],
    ) -> onnx_runtime_ep_api::KernelMatch {
        self.inner.supports_op(node, opset, shapes, dtypes, layouts)
    }
    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        self.inner.get_kernel(node, shapes, opset)
    }
    fn get_tensor_body_kernel(
        &self,
        request: TensorBodyRequest<'_>,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        self.observation.compiles.fetch_add(1, Ordering::Relaxed);
        if self.observation.compile_failures.load(Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "injected cached expert compile failure".into(),
            ));
        }
        let inner = if self.reference {
            Box::new(ReferenceBody::compile(request, self.inner.clone())?) as Box<dyn Kernel>
        } else {
            self.inner.get_tensor_body_kernel(request)?
        };
        self.observation.live_bodies.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(Body {
            inner,
            observation: self.observation.clone(),
        }))
    }
    fn allocate(
        &self,
        size: usize,
        alignment: usize,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::DeviceBuffer> {
        self.inner.allocate(size, alignment)
    }
    fn deallocate(
        &self,
        buffer: onnx_runtime_ep_api::DeviceBuffer,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.inner.deallocate(buffer)
    }
    fn copy(
        &self,
        src: &onnx_runtime_ep_api::DeviceBuffer,
        dst: &mut onnx_runtime_ep_api::DeviceBuffer,
        size: usize,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.inner.copy(src, dst, size)
    }
    fn copy_async(
        &self,
        src: &onnx_runtime_ep_api::DeviceBuffer,
        dst: &mut onnx_runtime_ep_api::DeviceBuffer,
        size: usize,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::Fence> {
        self.inner.copy_async(src, dst, size)
    }
    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        self.inner.sync()
    }
}
#[derive(Debug)]
struct AlignedFixtureBytes {
    storage: Vec<u8>,
    range: std::ops::Range<usize>,
}

impl onnx_runtime_ir::TensorByteStorage for AlignedFixtureBytes {
    fn as_bytes(&self) -> &[u8] {
        &self.storage[self.range.clone()]
    }
}

/// Keep inline fixture weights eligible for the executor's zero-copy path
/// independently of the alignment returned by the system allocator.
fn aligned_fixture_weight(
    dtype: DataType,
    dims: Vec<usize>,
    bytes: &[u8],
) -> onnx_runtime_ir::WeightRef {
    let alignment = onnx_runtime_ir::TensorLayout::contiguous().alignment;
    let mut storage = vec![0; bytes.len() + alignment - 1];
    let offset = storage.as_ptr().align_offset(alignment);
    let range = offset..offset + bytes.len();
    storage[range.clone()].copy_from_slice(bytes);
    onnx_runtime_ir::WeightRef::Inline(Arc::new(TensorData {
        name: None,
        dtype,
        dims,
        data: onnx_runtime_ir::TensorBytes::from_storage(AlignedFixtureBytes { storage, range }),
        strings: Default::default(),
    }))
}

fn fixture(rows: usize) -> (Graph, Graph, NodeId, u64) {
    use onnx_runtime_ir::routed_moe::expert_body::SelectedExpertBody;
    use onnx_runtime_ort_testkit::routed_moe::{fixture_banks, unfused_reference};
    let fixture = fixture_banks(rows, 48, 48, [None, None]);
    let mut graph = fixture.graph;
    let original_inputs = graph.inputs().to_vec();
    graph.set_inputs(
        original_inputs
            .iter()
            .copied()
            .filter(|&v| matches!(graph.value(v).name.as_deref(), Some("x" | "router")))
            .collect(),
    );
    for id in original_inputs {
        if graph.inputs().contains(&id) {
            continue;
        }
        let v = graph.value(id);
        let name = v.name.as_deref().unwrap();
        let shape = onnx_runtime_ir::as_static_shape(v.shape()).unwrap();
        let count = shape.iter().product::<usize>();
        let bytes: Vec<u8> = if v.dtype() == DataType::Float32 {
            (0..count)
                .flat_map(|i| (0.01f32 * (1 + i % 5) as f32).to_le_bytes())
                .collect()
        } else {
            (0..count)
                .map(|i| {
                    if name.starts_with('z') {
                        0x77
                    } else {
                        (((i * 7 + 3) % 16) << 4 | ((i * 3 + 1) % 16)) as u8
                    }
                })
                .collect()
        };
        graph.set_initializer(id, aligned_fixture_weight(v.dtype(), shape, &bytes));
    }
    let reference = unfused_reference(&graph, fixture.banks);
    onnx_runtime_optimizer::quantized_grouped::QuantizedGroupedFusion
        .run(&mut graph, &PassContext::new())
        .unwrap();
    onnx_runtime_optimizer::routed_moe::RoutedMoeFusion
        .run(&mut graph, &PassContext::new())
        .unwrap();
    let node = graph
        .nodes()
        .values()
        .find(|n| n.op_type == onnx_runtime_ir::routed_moe::OP)
        .unwrap();
    let id = node.id();
    let bytes = SelectedExpertBody::from_source(&graph, node)
        .unwrap()
        .operands()
        .iter()
        .map(|o| o.expert_bytes() as u64)
        .sum();
    (graph, reference, id, bytes)
}
fn configured_impl(
    graph: Graph,
    bytes: u64,
    share: f64,
    max_rows: usize,
    hardware: bool,
) -> (crate::InferenceSession, Arc<Observation>) {
    if hardware {
        return hardware_session(graph, bytes, share, max_rows);
    }
    let host = provider(Arc::new(WeightStore::new()));
    let observation = Arc::new(Observation::default());
    let target = Arc::new(Target {
        reference: true,
        inner: host.clone(),
        observation: observation.clone(),
    });
    let cpu = host
        .fork_with_all_expert_body_provider(
            target,
            ExpertPlacementPolicy::Cached(ExpertCachePolicy::new(bytes, share, max_rows).unwrap()),
        )
        .unwrap();
    let session = crate::InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    (session, observation)
}
fn configured(
    graph: Graph,
    bytes: u64,
    share: f64,
    max_rows: usize,
) -> (crate::InferenceSession, Arc<Observation>) {
    configured_impl(graph, bytes, share, max_rows, false)
}
fn inputs(rows: usize, router: [f32; 3]) -> (Tensor, Tensor) {
    (
        Tensor::from_f32(
            &[1, rows, 48],
            &(0..rows * 48)
                .map(|i| (i as i32 % 17 - 8) as f32 * 0.03125)
                .collect::<Vec<_>>(),
        )
        .unwrap(),
        Tensor::from_f32(
            &[rows, 3],
            &(0..rows).flat_map(|_| router).collect::<Vec<_>>(),
        )
        .unwrap(),
    )
}
fn compare(
    session: &mut crate::InferenceSession,
    reference: &mut crate::InferenceSession,
    rows: usize,
    router: [f32; 3],
) {
    let (x, r) = inputs(rows, router);
    let args = [("x", &x), ("router", &r)];
    let expected = reference.run(&args).unwrap()[0].to_vec_f32();
    let actual = session.run(&args).unwrap()[0].to_vec_f32();
    assert!(
        expected.is_empty() || expected.iter().any(|v| v.abs() > 1e-5),
        "real nonzero expert arithmetic"
    );
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!(
            a.is_finite() && (*a - b).abs() <= 0.00015 * (1. + b.abs()),
            "actual={a},reference={b}"
        );
    }
}
#[test]
fn hybrid_cache_warms_keeps_hits_on_target_and_computes_misses_on_cpu() {
    let (graph, original, _, bytes) = fixture(1);
    let mut reference = crate::InferenceSession::from_graph(original).unwrap();
    let (mut session, o) = configured(graph, bytes * 2, 1., 1);
    assert_eq!(o.compiles.load(Ordering::Relaxed), 1);
    for (router, calls) in [
        ([4., 3., -2.], 2),
        ([-2., 4., 3.], 1),
        ([4., -2., 3.], 1),
        ([4., 3., -2.], 2),
    ] {
        let before = o.calls.load(Ordering::Relaxed);
        compare(&mut session, &mut reference, 1, router);
        assert_eq!(
            o.calls.load(Ordering::Relaxed) - before,
            calls,
            "router={router:?}; compiles={}",
            o.compiles.load(Ordering::Relaxed)
        );
        assert_eq!(
            o.compiles.load(Ordering::Relaxed),
            3,
            "hot expert bodies must not be recompiled/uploaded"
        );
    }
}
#[test]
fn cached_target_batches_complete_groups_with_bounded_coarse_staging() {
    let rows = 512;
    let (graph, original, _, bytes) = fixture(rows);
    let mut reference = crate::InferenceSession::from_graph(original).unwrap();
    let (mut session, observation) = configured(graph, bytes * 2, 0., rows);
    for _ in 0..2 {
        let before = observation.calls.load(Ordering::Relaxed);
        compare(&mut session, &mut reference, rows, [4., 3., -2.]);
        assert_eq!(
            observation.calls.load(Ordering::Relaxed) - before,
            2,
            "each complete selected expert fits one coarse target batch"
        );
        assert_eq!(observation.compiles.load(Ordering::Relaxed), 3);
    }
}
#[test]
fn hybrid_cache_evicts_only_unselected_experts_and_recovers_after_target_failure() {
    let (graph, original, _, bytes) = fixture(1);
    let mut reference = crate::InferenceSession::from_graph(original).unwrap();
    let (mut session, o) = configured(graph, bytes * 2, 0., 1);
    for (router, compiles) in [([4., 3., -2.], 3), ([-2., 4., 3.], 4), ([4., 3., -2.], 5)] {
        compare(&mut session, &mut reference, 1, router);
        assert_eq!(o.compiles.load(Ordering::Relaxed), compiles);
    }
    o.failures.store(true, Ordering::Relaxed);
    let (x, r) = inputs(1, [4., 3., -2.]);
    let error = session
        .run(&[("x", &x), ("router", &r)])
        .expect_err("actual completed target failure");
    assert!(error.to_string().contains("injected cached expert failure"));
    o.failures.store(false, Ordering::Relaxed);
    compare(&mut session, &mut reference, 1, [4., 3., -2.]);
}
#[test]
fn hybrid_cache_compile_failure_keeps_pinned_hits_and_retries_after_eviction() {
    let (graph, original, _, bytes) = fixture(1);
    let mut reference = crate::InferenceSession::from_graph(original).unwrap();
    let (mut session, observation) = configured(graph, bytes * 2, 0., 1);
    compare(&mut session, &mut reference, 1, [4., 3., -2.]);
    assert_eq!(observation.compiles.load(Ordering::Relaxed), 3);
    observation.compile_failures.store(true, Ordering::Relaxed);
    let (x, router) = inputs(1, [-2., 4., 3.]);
    let error = session
        .run(&[("x", &x), ("router", &router)])
        .expect_err("cold compile fails after evicting the unselected expert");
    assert!(
        error
            .to_string()
            .contains("injected cached expert compile failure")
    );
    assert_eq!(observation.compiles.load(Ordering::Relaxed), 4);
    observation.compile_failures.store(false, Ordering::Relaxed);
    // Expert 1 stayed pinned; expert 0 was evicted before compiling expert 2.
    // Reusing the original routes must therefore compile exactly one program.
    for expected in [5, 5] {
        let before = observation.calls.load(Ordering::Relaxed);
        compare(&mut session, &mut reference, 1, [4., 3., -2.]);
        assert_eq!(observation.compiles.load(Ordering::Relaxed), expected);
        assert_eq!(observation.calls.load(Ordering::Relaxed) - before, 2);
    }
    compare(&mut session, &mut reference, 1, [-2., 4., 3.]);
    assert_eq!(observation.compiles.load(Ordering::Relaxed), 6);
}

#[test]
fn hybrid_cache_bypasses_large_batches_and_uses_cpu_when_one_expert_cannot_fit() {
    for (rows, budget, max_rows, calls) in [(3, 2u64, 1, 3usize), (1, 0, 1, 0)] {
        let (graph, original, _, bytes) = fixture(rows);
        let mut reference = crate::InferenceSession::from_graph(original).unwrap();
        let (mut session, o) = configured(
            graph,
            if budget == 0 {
                bytes - 1
            } else {
                bytes * budget
            },
            1.,
            max_rows,
        );
        compare(&mut session, &mut reference, rows, [4., 3., -2.]);
        assert_eq!(o.compiles.load(Ordering::Relaxed), 1);
        assert_eq!(
            o.calls.load(Ordering::Relaxed),
            if rows == 3 { 2 } else { calls }
        );
    }
}
#[test]
fn hybrid_cache_fractional_miss_share_carries_between_requests() {
    let (graph, original, _, bytes) = fixture(1);
    let mut reference = crate::InferenceSession::from_graph(original).unwrap();
    let (mut session, o) = configured(graph, bytes * 2, 0.5, 1);
    for (router, compiles, calls) in [
        ([4., 3., -2.], 3, 2),
        ([-2., 4., 3.], 4, 2),
        ([4., 3., -2.], 4, 1),
        ([4., 3., -2.], 5, 2),
        ([-2., 4., 3.], 5, 1),
    ] {
        let before = o.calls.load(Ordering::Relaxed);
        compare(&mut session, &mut reference, 1, router);
        assert_eq!(o.compiles.load(Ordering::Relaxed), compiles);
        assert_eq!(
            o.calls.load(Ordering::Relaxed) - before,
            calls,
            "router={router:?}; compiles={}",
            o.compiles.load(Ordering::Relaxed)
        );
    }
}

#[test]
#[ignore = "requires an actual compatible Metal/other GPU tensor-body plugin"]
fn hybrid_cache_gpu_retains_nonzero_experts_and_splits_cpu_misses() {
    let (graph, original, _, bytes) = fixture(1);
    let mut reference = crate::InferenceSession::from_graph(original).unwrap();
    let (mut session, o) = configured_impl(graph, bytes * 2, 1., 1, true);
    for (router, calls) in [
        ([4., 3., -2.], 2),
        ([-2., 4., 3.], 1),
        ([4., -2., 3.], 1),
        ([4., 3., -2.], 2),
    ] {
        let before = o.calls.load(Ordering::Relaxed);
        compare(&mut session, &mut reference, 1, router);
        assert_eq!(
            o.calls.load(Ordering::Relaxed) - before,
            calls,
            "router={router:?}; compiles={}",
            o.compiles.load(Ordering::Relaxed)
        );
        assert_eq!(o.compiles.load(Ordering::Relaxed), 3);
    }
}

#[test]
fn hybrid_cache_uses_current_mutable_operands_without_retaining_programs() {
    let (mut graph, mut original, _, bytes) = fixture(1);
    let scale = graph
        .values()
        .iter()
        .find(|(_, v)| v.name.as_deref() == Some("s1"))
        .map(|(id, _)| id)
        .unwrap();
    let shape = onnx_runtime_ir::as_static_shape(graph.value(scale).shape()).unwrap();
    let mut graph_inputs = graph.inputs().to_vec();
    graph_inputs.push(scale);
    graph.set_inputs(graph_inputs);
    graph.remove_initializer(scale);
    let reference_scale = original
        .values()
        .iter()
        .find(|(_, v)| v.name.as_deref() == Some("s1"))
        .map(|(id, _)| id)
        .unwrap();
    let mut reference_inputs = original.inputs().to_vec();
    reference_inputs.push(reference_scale);
    original.set_inputs(reference_inputs);
    original.remove_initializer(reference_scale);
    let mut reference = crate::InferenceSession::from_graph(original).unwrap();
    let (mut session, observation) = configured(graph, bytes * 2, 0., 1);
    let mut previous = None;
    for factor in [0.01, 0.04, 0.01] {
        let scales = Tensor::from_f32(&shape, &vec![factor; shape.iter().product()]).unwrap();
        let (x, router) = inputs(1, [4., 3., -2.]);
        let args = [("x", &x), ("router", &router), ("s1", &scales)];
        let expected = reference.run(&args).unwrap()[0].to_vec_f32();
        let actual = session.run(&args).unwrap()[0].to_vec_f32();
        assert!(expected.iter().any(|v| v.abs() > 1e-5));
        for (a, b) in actual.iter().zip(&expected) {
            assert!(a.is_finite() && (*a - b).abs() <= 0.00015 * (1. + b.abs()));
        }
        if let Some(previous) = previous {
            assert_ne!(actual, previous);
        }
        previous = Some(actual);
    }
    assert_eq!(observation.compiles.load(Ordering::Relaxed), 1);
    assert_eq!(observation.calls.load(Ordering::Relaxed), 0);
}

// Exercise the real loader/catalog path: allocator copies of inline tensors
// deliberately cannot certify the identity of their original immutable owner.
fn hardware_session(
    graph: Graph,
    bytes: u64,
    share: f64,
    max_rows: usize,
) -> (crate::InferenceSession, Arc<Observation>) {
    use onnx_runtime_ep_api::resources::{ExecutionResources, ResourceClass};
    use onnx_runtime_ep_api::sources::ResourceMappingAdmission;
    use onnx_runtime_memory_api::DeviceKey;
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
    use prost::Message;
    let files = CacheModelFiles(std::env::temp_dir().join(format!(
        "nxrt-hybrid-experts-{}-{}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos())));
    std::fs::create_dir(&files.0).unwrap();
    let mut model =
        onnx_runtime_loader::encode_model_proto(&onnx_runtime_loader::Model::new(&graph)).unwrap();
    let mut encoded = Vec::new();
    for tensor in &mut model.graph.as_mut().unwrap().initializer {
        if tensor.raw_data.is_empty() {
            continue;
        }
        let offset = encoded.len().div_ceil(65536) * 65536;
        encoded.resize(offset, 0);
        let len = tensor.raw_data.len();
        encoded.extend_from_slice(&tensor.raw_data);
        tensor.raw_data.clear();
        tensor.data_location = 1;
        tensor.external_data = [
            ("location", "banks.bin".to_string()),
            ("offset", offset.to_string()),
            ("length", len.to_string()),
        ]
        .into_iter()
        .map(
            |(key, value)| onnx_runtime_loader::proto::onnx::StringStringEntryProto {
                key: key.into(),
                value,
            },
        )
        .collect();
    }
    std::fs::write(files.0.join("banks.bin"), encoded).unwrap();
    let model_path = files.0.join("model.onnx");
    std::fs::write(&model_path, model.encode_to_vec()).unwrap();
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        256 << 20,
        0,
    )));
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            onnx_runtime_ep_cpu::CpuMemoryResources::default()
                .with_buffer_memory(
                    onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books).unwrap(),
                )
                .unwrap(),
        )
        .unwrap(),
    );
    let domain = host.resource_domain().unwrap().clone();
    let funding = domain.funding(DeviceKey::HOST).unwrap();
    let path = std::path::PathBuf::from(
        std::env::var_os("NXRT_HYBRID_MOE_TEST_PLUGIN").expect("set a real plugin image"),
    );
    let factory = onnx_runtime_ep_api::abi::native_arena::NativeArenaFactory::load(&path).unwrap();
    let scopes = [
        ResourceClass::Weights,
        ResourceClass::SessionWorkspace,
        ResourceClass::StepWorkspace,
    ]
    .into_iter()
    .map(|class| {
        factory
            .prepare_scope(
                &funding,
                class,
                onnx_runtime_ep_api::CapacityRange::exact(16 << 20),
            )
            .unwrap()
    })
    .collect();
    let resources = Arc::new(ExecutionResources::new(domain, scopes).unwrap());
    let device = std::env::var("NXRT_HYBRID_MOE_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    let name = std::env::var("NXRT_HYBRID_MOE_TEST_PROVIDER").unwrap_or_else(|_| "ml_drift".into());
    let plugin = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path,
                None,
                &name,
                &device,
                Default::default(),
                crate::plugin_interop::HostPluginPlacement::Exclusive,
            )
            .unwrap(),
            host.clone(),
        )
        .unwrap(),
    );
    let observation = Arc::new(Observation::default());
    let target = Arc::new(Target {
        reference: false,
        inner: plugin,
        observation: observation.clone(),
    });
    let cpu = host
        .fork_with_all_expert_body_provider(
            target,
            ExpertPlacementPolicy::Cached(ExpertCachePolicy::new(bytes, share, max_rows).unwrap()),
        )
        .unwrap();
    let session = crate::InferenceSession::builder()
        .model(&model_path)
        .execution_provider(cpu)
        .execution_resources(resources)
        .external_weight_mapping_admission(Arc::new(
            ResourceMappingAdmission::new(funding).unwrap(),
        ))
        .option("optimization", "none")
        .build()
        .unwrap();
    // The mapped store/catalog retain the source after the loader's files close.
    drop(files);
    (session, observation)
}

struct CacheModelFiles(std::path::PathBuf);
impl Drop for CacheModelFiles {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[path = "cache_selection/packed_projection.rs"]
mod packed_projection;

#[path = "cache_selection/affine_projection.rs"]
mod affine_projection;

#[path = "cache_selection/softmax_first.rs"]
mod softmax_first;

#[path = "cache_selection/dense_projection.rs"]
mod dense_projection;

fn selected_row_shape_rebinding(hardware: bool) {
    use onnx_runtime_ir::Dim;
    let (mut graph, mut original, _, bytes) = fixture(5);
    for graph in [&mut graph, &mut original] {
        let tokens = Dim::Symbolic(graph.intern_symbol("retained_selected_tokens"));
        let occurrences = Dim::Symbolic(graph.intern_symbol("retained_selected_occurrences"));
        let values = graph.values().iter().map(|(id, _)| id).collect::<Vec<_>>();
        for id in values {
            let new_shape = graph
                .value(id)
                .shape()
                .iter()
                .map(|&dim| match dim {
                    Dim::Static(5) => tokens,
                    Dim::Static(10) => occurrences,
                    other => other,
                })
                .collect();
            graph.value_mut(id).set_shape(new_shape);
        }
    }
    let mut reference = crate::InferenceSession::from_graph(original).unwrap();
    let (mut session, observation) = configured_impl(graph, bytes * 2, 1., 7, hardware);
    for rows in [1, 2, 5, 3, 7, 0, 9, 1, 4, 1] {
        let before = observation.calls.load(Ordering::Relaxed);
        compare(&mut session, &mut reference, rows, [4., 3., -2.]);
        assert_eq!(
            observation.compiles.load(Ordering::Relaxed),
            3,
            "selected X[1,T,H] must retain one body/cache as T changes to {rows}"
        );
        if rows == 0 {
            assert_eq!(observation.calls.load(Ordering::Relaxed), before);
        } else {
            assert!(observation.calls.load(Ordering::Relaxed) > before);
        }
    }
}
#[test]
fn selected_cached_programs_survive_token_rebinding_and_large_batch_bypass() {
    selected_row_shape_rebinding(false);
}
#[test]
#[ignore = "requires an explicitly configured real MLX expert target"]
fn selected_cached_programs_survive_token_rebinding_on_real_mlx() {
    selected_row_shape_rebinding(true);
}

#[derive(Clone, Copy)]
enum ColdFailure {
    Preparation,
    Execution,
    Unwind,
}
fn injected_target_failure(
    session: &mut crate::InferenceSession,
    observation: &Observation,
    failure: ColdFailure,
    inputs: &[(&str, &Tensor)],
) {
    match failure {
        ColdFailure::Preparation => observation
            .preparation_failures
            .store(true, Ordering::Relaxed),
        ColdFailure::Execution => observation.failures.store(true, Ordering::Relaxed),
        ColdFailure::Unwind => observation.execution_panics.store(true, Ordering::Relaxed),
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| session.run(inputs)));
    match (failure, result) {
        (ColdFailure::Unwind, Err(_)) => {}
        (ColdFailure::Unwind, Ok(result)) => assert!(result.is_err()),
        (ColdFailure::Preparation, Ok(result)) => assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("injected cached expert preparation failure")
        ),
        (ColdFailure::Execution, Ok(result)) => assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("injected cached expert failure")
        ),
        (_, Err(_)) => panic!("non-panic failure must propagate its original error"),
    }
    observation
        .preparation_failures
        .store(false, Ordering::Relaxed);
    observation.failures.store(false, Ordering::Relaxed);
    observation.execution_panics.store(false, Ordering::Relaxed);
}
fn failed_cold_program_is_not_retained(failure: ColdFailure) {
    let (graph, original, _, bytes) = fixture(1);
    let mut reference = crate::InferenceSession::from_graph(original).unwrap();
    let (mut session, observation) = configured(graph, bytes * 2, 0., 1);
    // Resident experts 1 and 2 are known-good. The next snapshot pins 1,
    // evicts unselected 2, and executes cold expert 0 first.
    compare(&mut session, &mut reference, 1, [-2., 4., 3.]);
    assert_eq!(observation.compiles.load(Ordering::Relaxed), 3);
    assert_eq!(observation.live_bodies.load(Ordering::Relaxed), 3);
    let (x, router) = inputs(1, [4., 3., -2.]);
    injected_target_failure(
        &mut session,
        &observation,
        failure,
        &[("x", &x), ("router", &router)],
    );
    assert_eq!(observation.compiles.load(Ordering::Relaxed), 4);
    assert_eq!(
        observation.live_bodies.load(Ordering::Relaxed),
        2,
        "only the prototype and pinned known-good expert survive a failed cold warmup"
    );
    // The old victim is not restored and the failed new program is not ready.
    compare(&mut session, &mut reference, 1, [-2., 4., 3.]);
    assert_eq!(observation.compiles.load(Ordering::Relaxed), 5);
    compare(&mut session, &mut reference, 1, [4., 3., -2.]);
    assert_eq!(observation.compiles.load(Ordering::Relaxed), 6);
    assert_eq!(observation.live_bodies.load(Ordering::Relaxed), 3);
    // A warm failure keeps the successfully executed entry and needs no compile
    // on its healthy retry. This is different from failed first publication.
    observation.failures.store(true, Ordering::Relaxed);
    assert!(session.run(&[("x", &x), ("router", &router)]).is_err());
    observation.failures.store(false, Ordering::Relaxed);
    compare(&mut session, &mut reference, 1, [4., 3., -2.]);
    assert_eq!(observation.compiles.load(Ordering::Relaxed), 6);
    assert_eq!(observation.live_bodies.load(Ordering::Relaxed), 3);
    drop(session);
    assert_eq!(observation.live_bodies.load(Ordering::Relaxed), 0);
}
#[test]
fn cold_preparation_failure_does_not_publish_a_cached_expert() {
    failed_cold_program_is_not_retained(ColdFailure::Preparation);
}
#[test]
fn cold_execution_failure_does_not_publish_a_cached_expert() {
    failed_cold_program_is_not_retained(ColdFailure::Execution);
}
#[test]
fn cold_unwind_does_not_publish_a_cached_expert() {
    failed_cold_program_is_not_retained(ColdFailure::Unwind);
}
