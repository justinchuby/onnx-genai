use super::*;
use onnx_runtime_ep_api::{
    EpConfig, EpError, GraphKernelCompiler, GraphKernelRequest, KernelMatch, resources::*,
};
use onnx_runtime_ir::{DeviceId, static_shape};
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{
    LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};
use std::{
    ptr::NonNull,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};
const BINDING: ResourceBinding = ResourceBinding([23; 16]);
fn slot() -> ResourceSlot {
    ResourceSlot {
        binding: BINDING,
        device: DeviceId::cpu(),
        class: ResourceClass::StepWorkspace,
    }
}
struct TestArena {
    bytes: Vec<u8>,
    grant: ResourceGrant,
}
// SAFETY: this test owns the initialized exact Host backing and releases it
// before funding; immutable binding/device identify that same backing.
unsafe impl NativeResourceLease for TestArena {
    fn binding(&self) -> ResourceBinding {
        BINDING
    }
    fn target_device(&self) -> DeviceId {
        DeviceId::cpu()
    }
    fn funding(&self) -> &ResourceGrant {
        &self.grant
    }
    fn native_handle(&self) -> NonNull<std::ffi::c_void> {
        NonNull::new(self.bytes.as_ptr().cast_mut().cast()).unwrap()
    }
}
#[derive(Default)]
struct Observation {
    calls: Mutex<Vec<(ResourceScopeId, usize)>>,
    compiles: AtomicUsize,
}
struct ObservedKernel {
    inner: Box<dyn Kernel>,
    observation: Arc<Observation>,
}
impl Kernel for ObservedKernel {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> onnx_runtime_ep_api::Result<()> {
        Err(EpError::KernelFailed(
            "resource-aware test kernel requires execute_in_context".into(),
        ))
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: KernelExecutionContext<'_>,
    ) -> onnx_runtime_ep_api::Result<()> {
        let scope = context.resource_scope(slot())?;
        assert_eq!(scope.capacity(), 64);
        // SAFETY: slot identifies the test-owned Host arena retained by scope.
        assert_eq!(unsafe { *scope.native_handle().as_ptr().cast::<u8>() }, 7);
        self.observation
            .calls
            .lock()
            .unwrap()
            .push((scope.identity(), inputs[0].shape[0]));
        self.inner.execute_in_context(inputs, outputs, context)
    }
}
struct ObservedProvider {
    inner: Arc<onnx_runtime_ep_cpu::CpuExecutionProvider>,
    observation: Arc<Observation>,
    compiler: Option<Arc<native_graph::NativeGraphCompiler>>,
}
impl ExecutionProvider for ObservedProvider {
    fn name(&self) -> &str {
        "resource envelope observation"
    }
    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }
    fn device_id(&self) -> DeviceId {
        DeviceId::cpu()
    }
    fn initialize(&mut self, _: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
    fn resource_domain(&self) -> Option<&ResourceDomain> {
        self.inner.resource_domain()
    }
    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[onnx_runtime_ir::TensorLayout],
    ) -> KernelMatch {
        self.inner.supports_op(node, opset, shapes, dtypes, layouts)
    }
    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        let inner = self.inner.get_kernel(node, shapes, opset)?;
        Ok(
            if node.domain.is_empty() && matches!(node.op_type.as_str(), "Add" | "Mul") {
                Box::new(ObservedKernel {
                    inner,
                    observation: self.observation.clone(),
                })
            } else {
                inner
            },
        )
    }
    fn claim_graph(&self, graph: &Graph) -> onnx_runtime_ep_api::Result<Vec<NodeId>> {
        match &self.compiler {
            Some(compiler) => compiler.claim_graph(graph, self),
            None => Ok(Vec::new()),
        }
    }
    fn get_graph_kernel(
        &self,
        request: GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        self.observation.compiles.fetch_add(1, Ordering::Relaxed);
        self.compiler
            .as_ref()
            .ok_or_else(|| EpError::KernelFailed("probe has no graph compiler".into()))?
            .compile(
                request,
                Arc::new(Self {
                    inner: self.inner.clone(),
                    observation: self.observation.clone(),
                    compiler: None,
                }),
                shapes,
                opset,
            )
    }
    fn allocate(&self, size: usize, alignment: usize) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
        self.inner.allocate(size, alignment)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
        self.inner.deallocate(buffer)
    }
    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::Fence> {
        self.inner.copy_async(src, dst, size)
    }
    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        self.inner.sync()
    }
    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.inner.copy(src, dst, size)
    }
}
fn fixture() -> Graph {
    let branch = |op: &str| {
        let mut branch = Graph::new();
        let rows = branch.intern_symbol("rows");
        let shape = vec![Dim::Symbolic(rows)];
        let x = branch.create_named_value("x", DataType::Float32, shape.clone());
        let y = branch.create_named_value("branch_y", DataType::Float32, shape);
        branch.insert_node(Node::new(NodeId(0), op, vec![Some(x), Some(x)], vec![y]));
        branch.add_output(y);
        branch
    };
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 29);
    let rows = graph.intern_symbol("rows");
    let shape = vec![Dim::Symbolic(rows)];
    let condition = graph.create_named_value("condition", DataType::Bool, vec![]);
    let x = graph.create_named_value("x", DataType::Float32, shape.clone());
    let y = graph.create_named_value("y", DataType::Float32, shape);
    graph.add_input(condition);
    graph.add_input(x);
    graph.add_output(y);
    let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![y]));
    graph
        .subgraphs
        .insert((owner, "then_branch".into()), branch("Add"));
    graph
        .subgraphs
        .insert((owner, "else_branch".into()), branch("Mul"));
    graph
}

#[test]
fn prepared_envelope_reaches_control_flow_shape_cache_native_graph_and_verify_sibling() {
    for native_graph in [false, true] {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024 * 1024,
            0,
        )));
        let memory =
            onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let resources = onnx_runtime_ep_cpu::CpuMemoryResources::default()
            .with_buffer_memory(memory)
            .unwrap();
        let inner = Arc::new(
            onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources)
                .unwrap(),
        );
        let observation = Arc::new(Observation::default());
        let provider = Arc::new(ObservedProvider {
            inner,
            observation: observation.clone(),
            compiler: native_graph.then(|| Arc::new(native_graph::NativeGraphCompiler::default())),
        });
        let domain = provider.resource_domain().unwrap().clone();
        let grant = domain
            .funding(DeviceKey::HOST)
            .unwrap()
            .reserve(ResourceClass::StepWorkspace, 64)
            .unwrap();
        let scope = ResourceScope::new(Box::new(TestArena {
            bytes: vec![7; 64],
            grant,
        }))
        .unwrap();
        let identity = scope.identity();
        let envelope = Arc::new(ExecutionResources::new(domain.clone(), vec![scope]).unwrap());
        let escaped = envelope.require(slot()).unwrap().clone();
        let mut session = crate::InferenceSession::builder()
            .model_graph(fixture(), Arc::new(WeightStore::new()))
            .execution_provider(provider.clone())
            .execution_resources(envelope.clone())
            .build()
            .unwrap();
        let mut checked_foreign_envelope = false;
        for (rows, condition) in [(2, 1), (3, 0), (2, 1), (3, 1), (3, 0)] {
            let x = Tensor::from_f32(&[rows], &vec![3.; rows]).unwrap();
            let active = condition != 0;
            let condition = Tensor::from_raw(DataType::Bool, vec![], &[condition]).unwrap();
            let outputs = session
                .run(&[("x", &x), ("condition", &condition)])
                .unwrap();
            assert_eq!(
                outputs[0].to_vec_f32(),
                vec![if active { 6. } else { 9. }; rows]
            );
            assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
            if native_graph && !checked_foreign_envelope {
                checked_foreign_envelope = true;
                let original = session.exec.execution_resources.clone().unwrap();
                // Same domain and exact same native leases, but a different
                // caller envelope: compilation must not authorize this object.
                let foreign = Arc::new(
                    original
                        .with_initializer_sources(WeightStore::new().retained_external_mappings())
                        .unwrap(),
                );
                assert!(!Arc::ptr_eq(&original, &foreign));
                session.exec.execution_resources = Some(foreign);
                let before = observation.calls.lock().unwrap().len();
                let error = session
                    .run(&[("x", &x), ("condition", &condition)])
                    .unwrap_err()
                    .to_string();
                assert!(error.contains("resource envelope differs"), "{error}");
                assert_eq!(observation.calls.lock().unwrap().len(), before);
                session.exec.execution_resources = Some(original);
                assert_eq!(
                    session
                        .run(&[("x", &x), ("condition", &condition)])
                        .unwrap()[0]
                        .to_vec_f32(),
                    vec![if active { 6. } else { 9. }; rows],
                    "restoring the exact compiled caller envelope must allow a healthy retry"
                );
            }
        }
        let mut sibling = session.exec.build_verify_sibling(None).unwrap();
        let x = Tensor::from_f32(&[2], &[4., 5.]).unwrap();
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
        let outputs = sibling
            .run(&[("x", &x), ("condition", &condition)])
            .unwrap();
        assert_eq!(outputs[0].to_vec_f32(), vec![8., 10.]);
        drop(outputs);
        drop(sibling);
        let calls = observation.calls.lock().unwrap();
        assert!(
            calls.len() >= 6,
            "must execute a resource-aware body on every run"
        );
        assert!(calls.iter().all(|(seen, _)| *seen == identity));
        assert!(calls.iter().any(|(_, rows)| *rows == 3));
        drop(calls);
        assert_eq!(
            observation.compiles.load(Ordering::Relaxed) > 0,
            native_graph
        );
        drop(session);
        drop(provider);
        drop(envelope);
        drop(domain);
        assert_eq!(books.used(Tier::Host), 64);
        std::thread::spawn(move || drop(escaped)).join().unwrap();
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[test]
fn session_rejects_another_model_domain_even_when_the_physical_books_match() {
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1024 * 1024,
        0,
    )));
    let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::default()
        .with_buffer_memory(memory)
        .unwrap();
    let provider = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
    );
    let authority = manager
        .register_authority(
            DeviceKey::HOST,
            "same books, another model",
            Arc::new(()),
            books.clone(),
        )
        .unwrap();
    let foreign = ResourceDomain::new(&manager);
    let source = foreign
        .register_funding(authority, "foreign model source")
        .unwrap();
    let scope = ResourceScope::new(Box::new(TestArena {
        bytes: vec![7; 64],
        grant: source.reserve(ResourceClass::StepWorkspace, 64).unwrap(),
    }))
    .unwrap();
    let envelope = Arc::new(ExecutionResources::new(foreign, vec![scope]).unwrap());
    let error = match crate::InferenceSession::builder()
        .model_graph(fixture(), Arc::new(WeightStore::new()))
        .execution_provider(provider)
        .execution_resources(envelope.clone())
        .build()
    {
        Ok(_) => panic!("foreign model domain must be rejected before dispatch"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("different model domains"), "{error}");
    assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
    assert_eq!(books.used(Tier::Host), 64);
    drop(envelope);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
#[ignore = "requires resource-enabled NXRT_MLX_PLUGIN_PATH and actual Metal device"]
fn funded_mlx_compiled_quantized_projection_uses_current_runtime_weights() {
    let trace_path = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").expect("set ONNXRUNTIME_EP_MLX_TRACE to a fresh trace file to prove compiled execution and cache hits");
    use onnx_runtime_ep_api::abi::native_arena::NativeArenaFactory;
    for bits in [4usize, 8] {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64 << 20,
            0,
        )));
        let memory =
            onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let cpu = Arc::new(
            onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
                onnx_runtime_ep_cpu::CpuMemoryResources::default()
                    .with_buffer_memory(memory)
                    .unwrap(),
            )
            .unwrap(),
        );
        let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
        let factory = NativeArenaFactory::load(&path).unwrap();
        let domain = cpu.resource_domain().unwrap().clone();
        let funding = domain.funding(DeviceKey::HOST).unwrap();
        let scopes = [
            ResourceClass::SessionWorkspace,
            ResourceClass::StepWorkspace,
        ]
        .into_iter()
        .map(|class| {
            factory
                .prepare_scope(
                    &funding,
                    class,
                    onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
                )
                .unwrap()
        })
        .collect();
        let resources = Arc::new(ExecutionResources::new(domain, scopes).unwrap());
        let plugin = Arc::new(
            crate::PluginExecutionProvider::new(
                crate::plugin_interop::NativePluginSpec::host(
                    path.into(),
                    None,
                    "mlx_runtime_quant",
                    "mlx",
                    Default::default(),
                    crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
                )
                .unwrap(),
                cpu.clone(),
            )
            .unwrap(),
        );
        let graph = quantized_projection_graph(bits, Some(2));
        let mut reference = crate::InferenceSession::from_graph(graph.clone()).unwrap();
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph, Arc::new(WeightStore::new()))
            .execution_provider(plugin.clone())
            .execution_resources(resources.clone())
            .build()
            .unwrap();
        assert!(
            session
                .exec
                .graph
                .nodes
                .values()
                .any(|node| node.op_type == crate::plugin_provider::PLUGIN_FUSED_OP),
            "the projection must actually execute through the plugin"
        );
        let mut previous = None;
        for iteration in 0..5 {
            let owned = quantized_projection_inputs(bits, 2, iteration);
            let inputs: Vec<_> = owned.iter().map(|(name, tensor)| (*name, tensor)).collect();
            let expected = reference.run(&inputs).unwrap()[0].to_vec_f32();
            let actual = session.run(&inputs).unwrap()[0].to_vec_f32();
            for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (actual - expected).abs() <= 2e-5 * expected.abs().max(1.),
                    "bits={bits}, iteration={iteration}, output={index}: {actual} != {expected}"
                );
            }
            if let Some(previous) = &previous {
                assert_ne!(
                    &actual, previous,
                    "changing runtime expert data must change output despite unchanged shape"
                );
            }
            previous = Some(actual);
            assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 2);
        }
        drop(session);
        drop(plugin);
        drop(resources);
        drop(funding);
        drop(cpu);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(books.used(Tier::Host), 0);
    }
    let trace: serde_json::Value =
        serde_json::from_slice(&std::fs::read(trace_path).unwrap()).unwrap();
    let events = trace
        .as_array()
        .or_else(|| {
            trace
                .get("traceEvents")
                .and_then(serde_json::Value::as_array)
        })
        .expect("MLX Chrome trace must contain an event array");
    for bits in [4, 8] {
        assert!(
            events.iter().any(|event| {
                event["cat"] == "ep.path"
                    && event["args"]["node_names"]
                        .as_str()
                        .is_some_and(|names| names.contains(&format!("dynamic_affine_bits{bits}")))
                    && event["args"]["path"]
                        .as_str()
                        .is_some_and(|path| matches!(path, "decode" | "prefill" | "general"))
                    && event["args"]["cache"] == "HIT"
            }),
            "bits={bits} must exercise compiled cache reuse, not only eager fallback"
        );
    }
}

fn quantized_projection_graph(bits: usize, rows: Option<usize>) -> Graph {
    let mut graph = Graph::new();
    let rows = rows
        .map(Dim::Static)
        .unwrap_or_else(|| Dim::Symbolic(graph.intern_symbol("projection_rows")));
    graph.opset_imports.insert("com.microsoft".into(), 1);
    let x = graph.create_named_value("x", DataType::Float32, vec![rows, Dim::Static(64)]);
    let w = graph.create_named_value("w", DataType::Uint8, static_shape([32, 2, 32 * bits / 8]));
    let scales = graph.create_named_value("scales", DataType::Float32, static_shape([32, 2]));
    let zero = graph.create_named_value(
        "zero",
        DataType::Uint8,
        static_shape([32, (2 * bits).div_ceil(8)]),
    );
    let y = graph.create_named_value("y", DataType::Float32, vec![rows, Dim::Static(32)]);
    for input in [x, w, scales, zero] {
        graph.add_input(input);
    }
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(x), Some(w), Some(scales), Some(zero)],
        vec![y],
    );
    node.domain = "com.microsoft".into();
    for (key, value) in [
        ("K", 64),
        ("N", 32),
        ("block_size", 32),
        ("bits", bits as i64),
    ] {
        node.attributes.insert(key.into(), Attribute::Int(value));
    }
    node.name = format!("dynamic_affine_bits{bits}");
    graph.insert_node(node);
    graph
}

fn quantized_projection_inputs(
    bits: usize,
    rows: usize,
    iteration: usize,
) -> [(&'static str, Tensor); 4] {
    let x = Tensor::from_f32(
        &[rows, 64],
        &(0..rows * 64)
            .map(|i| ((i % 9) as f32 - 4.) * 0.125)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let w = Tensor::from_raw(
        DataType::Uint8,
        vec![32, 2, 32 * bits / 8],
        &(0..32 * 64 * bits / 8)
            .map(|i| ((i * 13 + iteration * 47) % 256) as u8)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let scales = Tensor::from_f32(
        &[32, 2],
        &(0..64)
            .map(|i| (1 + (i + iteration) % 5) as f32 * 0.01)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let zero = Tensor::from_raw(
        DataType::Uint8,
        vec![32, (2 * bits).div_ceil(8)],
        &vec![
            if bits == 4 {
                0x87 + iteration as u8
            } else {
                123 + iteration as u8
            };
            32 * (2 * bits).div_ceil(8)
        ],
    )
    .unwrap();
    [("x", x), ("w", w), ("scales", scales), ("zero", zero)]
}

#[test]
#[ignore = "requires resource-enabled NXRT_MLX_PLUGIN_PATH, ONNXRUNTIME_EP_MLX_TRACE and actual Metal device"]
fn mlx_compiled_retraces_release_each_step_while_plan_remains_live() {
    use onnx_runtime_ep_api::{
        GraphKernelScope, TensorBodyOutputStorage, TensorBodyRequest,
        abi::native_arena::NativeArenaFactory,
    };
    let trace_path = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE")
        .expect("supply a fresh trace file to prove compiled HIT and RETRACE");
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64 << 20,
        0,
    )));
    let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let cpu = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
            onnx_runtime_ep_cpu::CpuMemoryResources::default()
                .with_buffer_memory(memory)
                .unwrap(),
        )
        .unwrap(),
    );
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let factory = NativeArenaFactory::load(&path).unwrap();
    let domain = cpu.resource_domain().unwrap().clone();
    let funding = domain.funding(DeviceKey::HOST).unwrap();
    let persistent = factory
        .prepare_scope(
            &funding,
            ResourceClass::SessionWorkspace,
            onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
        )
        .unwrap();
    let persistent_bytes = persistent.capacity();
    let plugin = crate::PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            path.into(),
            None,
            "mlx_retirement",
            "mlx",
            Default::default(),
            crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
        )
        .unwrap(),
        cpu.clone(),
    )
    .unwrap();
    let mut graph = quantized_projection_graph(4, None);
    // Two outputs share the same intermediate, testing ownership of duplicate
    // Identity/view values after the TranslationContext wrappers disappear.
    let y = graph.outputs()[0];
    let mirror =
        graph.create_named_value("mirror", DataType::Float32, graph.value(y).shape().to_vec());
    let mut identity = Node::new(NodeId(1), "Identity", vec![Some(y)], vec![mirror]);
    identity.name = "shared_projection_view".into();
    graph.opset_imports.insert(String::new(), 29);
    graph.insert_node(identity);
    graph.add_output(mirror);
    let ids = graph.topological_order().unwrap();
    let kernel = plugin
        .get_tensor_body_kernel(TensorBodyRequest {
            initializer_resolver: None,
            execution_resources: None,
            output_storage: TensorBodyOutputStorage::CallerProvided,
            scope: GraphKernelScope::Unscoped,
            graph: &graph,
            nodes: &ids,
            inputs: graph.inputs(),
            outputs: graph.outputs(),
        })
        .unwrap();
    let mut reference = crate::InferenceSession::from_graph(graph).unwrap();
    let mut previous_identity = None;
    for (iteration, rows) in [1usize, 3, 2, 1, 3, 4, 2, 4, 1].into_iter().enumerate() {
        // Fixture-only fresh grants exercise scope retirement. Production
        // Session uses one retained coarse envelope, not per-token admission.
        let step = factory
            .prepare_scope(
                &funding,
                ResourceClass::StepWorkspace,
                onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
            )
            .unwrap();
        assert_ne!(previous_identity, Some(step.identity()));
        previous_identity = Some(step.identity());
        let resources =
            ExecutionResources::new(domain.clone(), vec![persistent.clone(), step]).unwrap();
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 2);
        let owned = quantized_projection_inputs(4, rows, iteration);
        let borrowed: Vec<_> = owned.iter().map(|(name, tensor)| (*name, tensor)).collect();
        let expected = reference.run(&borrowed).unwrap();
        let strides: Vec<Vec<i64>> = owned
            .iter()
            .map(|(_, tensor)| {
                let mut strides = vec![1; tensor.shape.len()];
                for axis in (0..strides.len().saturating_sub(1)).rev() {
                    strides[axis] = strides[axis + 1] * tensor.shape[axis + 1] as i64;
                }
                strides
            })
            .collect();
        let inputs: Vec<_> = owned
            .iter()
            .zip(&strides)
            .map(|((_, tensor), strides)| {
                TensorView::new(
                    onnx_runtime_ep_api::DevicePtr(tensor.as_bytes().as_ptr().cast()),
                    tensor.dtype,
                    &tensor.shape,
                    strides,
                    DeviceId::cpu(),
                )
            })
            .collect();
        let mut actual = vec![f32::NAN; rows * 32];
        let mut mirror = vec![f32::NAN; rows * 32];
        let shape = [rows, 32];
        let mut outputs = [
            TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(actual.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &[32, 1],
                DeviceId::cpu(),
            ),
            TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(mirror.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &[32, 1],
                DeviceId::cpu(),
            ),
        ];
        kernel
            .execute_in_context(
                &inputs,
                &mut outputs,
                KernelExecutionContext::new(None, Some(&resources)),
            )
            .unwrap();
        for (got, expected) in [&actual, &mirror].into_iter().zip(&expected) {
            for (&got, expected) in got.iter().zip(expected.to_vec_f32()) {
                assert!(
                    (got - expected).abs() <= 2e-5 * expected.abs().max(1.),
                    "iteration={iteration}, rows={rows}: {got} != {expected}"
                );
            }
        }
        drop(resources);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while manager.process_used(Tier::Host) != persistent_bytes
            && std::time::Instant::now() < deadline
        {
            std::thread::yield_now();
        }
        assert_eq!(
            manager.process_used(Tier::Host),
            persistent_bytes,
            "compiled Plan must not retain an earlier Step scope"
        );
        assert_eq!(books.used(Tier::Host), persistent_bytes);
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
    }
    drop(kernel);
    drop(plugin);
    drop(persistent);
    drop(funding);
    drop(cpu);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
    let trace: serde_json::Value =
        serde_json::from_slice(&std::fs::read(trace_path).unwrap()).unwrap();
    let events = trace
        .as_array()
        .or_else(|| {
            trace
                .get("traceEvents")
                .and_then(serde_json::Value::as_array)
        })
        .unwrap();
    for state in ["MISS", "HIT", "RETRACE"] {
        assert!(
            events.iter().any(|event| event["cat"] == "ep.path"
                && event["args"]["cache"] == state
                && event["args"]["path"] == "general"),
            "must exercise actual compiled general {state}"
        );
    }
}

#[test]
#[ignore = "requires resource-enabled NXRT_MLX_PLUGIN_PATH, ONNXRUNTIME_EP_MLX_TRACE and actual Metal device"]
fn mlx_compiled_immutable_source_import_keeps_original_funding_and_retires_steps() {
    check_mlx_immutable_source_import(true);
}

#[test]
#[ignore = "requires resource-enabled MLX EP, actual Metal device, trace, and ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE=1"]
fn mlx_eager_immutable_source_import_keeps_original_funding_and_retires_steps() {
    assert_eq!(
        std::env::var("ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE").as_deref(),
        Ok("1")
    );
    check_mlx_immutable_source_import(false);
}

fn check_mlx_immutable_source_import(compiled: bool) {
    use onnx_runtime_ep_api::{
        GraphKernelScope, TensorBodyOutputStorage, TensorBodyRequest,
        abi::native_arena::NativeArenaFactory,
    };
    let trace_path = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE")
        .expect("supply a fresh trace file to prove compiled HIT and RETRACE");
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64 << 20,
        0,
    )));
    let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let cpu = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
            onnx_runtime_ep_cpu::CpuMemoryResources::default()
                .with_buffer_memory(memory)
                .unwrap(),
        )
        .unwrap(),
    );
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let factory = NativeArenaFactory::load(&path).unwrap();
    let domain = cpu.resource_domain().unwrap().clone();
    let funding = domain.funding(DeviceKey::HOST).unwrap();
    let persistent = factory
        .prepare_scope(
            &funding,
            ResourceClass::SessionWorkspace,
            onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
        )
        .unwrap();
    let persistent_bytes = persistent.capacity();
    let plugin = crate::PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            path.into(),
            None,
            "mlx_retirement",
            "mlx",
            Default::default(),
            crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
        )
        .unwrap(),
        cpu.clone(),
    )
    .unwrap();
    let mut graph = quantized_projection_graph(4, None);
    // Two outputs share the same intermediate, testing ownership of duplicate
    // Identity/view values after the TranslationContext wrappers disappear.
    let y = graph.outputs()[0];
    let mirror =
        graph.create_named_value("mirror", DataType::Float32, graph.value(y).shape().to_vec());
    let mut identity = Node::new(NodeId(1), "Identity", vec![Some(y)], vec![mirror]);
    identity.name = "shared_projection_view".into();
    graph.opset_imports.insert(String::new(), 29);
    graph.insert_node(identity);
    graph.add_output(mirror);
    let ids = graph.topological_order().unwrap();
    let kernel = plugin
        .get_tensor_body_kernel(TensorBodyRequest {
            initializer_resolver: None,
            execution_resources: None,
            output_storage: TensorBodyOutputStorage::CallerProvided,
            scope: GraphKernelScope::Unscoped,
            graph: &graph,
            nodes: &ids,
            inputs: graph.inputs(),
            outputs: graph.outputs(),
        })
        .unwrap();
    let mut reference = crate::InferenceSession::from_graph(graph).unwrap();
    let source_path =
        std::env::temp_dir().join(format!("nxrt-immutable-mlx-{}.bin", std::process::id()));
    let source_inputs = quantized_projection_inputs(4, 1, 0);
    let weight_bytes = source_inputs[1].1.as_bytes();
    let mut file = vec![0u8; 65536];
    file[32..32 + weight_bytes.len()].copy_from_slice(weight_bytes);
    std::fs::write(&source_path, file).unwrap();
    let mut store = WeightStore::with_mapping_admission(Arc::new(
        onnx_runtime_ep_api::sources::ResourceMappingAdmission::new(funding.clone()).unwrap(),
    ));
    store.map_external(&source_path).unwrap();
    let mapping = store.retained_external_mappings().next().unwrap();
    let mapping_id = mapping.identity();
    let source_base = mapping.bytes().as_ptr();
    drop(mapping);
    let persistent_bytes = persistent_bytes + 65536;
    let mut previous_identity = None;
    for (iteration, rows) in [1usize, 3, 2, 1, 3, 4, 2, 4, 1].into_iter().enumerate() {
        // Fixture-only fresh grants exercise scope retirement. Production
        // Session uses one retained coarse envelope, not per-token admission.
        let step = factory
            .prepare_scope(
                &funding,
                ResourceClass::StepWorkspace,
                onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
            )
            .unwrap();
        assert_ne!(previous_identity, Some(step.identity()));
        previous_identity = Some(step.identity());
        let resources = ExecutionResources::new(domain.clone(), vec![persistent.clone(), step])
            .unwrap()
            .with_initializer_sources(store.retained_external_mappings())
            .unwrap();
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 3);
        let owned = quantized_projection_inputs(4, rows, 0);
        let borrowed: Vec<_> = owned.iter().map(|(name, tensor)| (*name, tensor)).collect();
        let expected = reference.run(&borrowed).unwrap();
        let strides: Vec<Vec<i64>> = owned
            .iter()
            .map(|(_, tensor)| {
                let mut strides = vec![1; tensor.shape.len()];
                for axis in (0..strides.len().saturating_sub(1)).rev() {
                    strides[axis] = strides[axis + 1] * tensor.shape[axis + 1] as i64;
                }
                strides
            })
            .collect();
        let inputs: Vec<_> = owned
            .iter()
            .zip(&strides)
            .map(|((name, tensor), strides)| {
                let view = TensorView::new(
                    onnx_runtime_ep_api::DevicePtr(tensor.as_bytes().as_ptr().cast()),
                    tensor.dtype,
                    &tensor.shape,
                    strides,
                    DeviceId::cpu(),
                );
                if *name == "w" {
                    TensorView::new(
                        onnx_runtime_ep_api::DevicePtr(source_base.wrapping_add(16).cast()),
                        tensor.dtype,
                        &tensor.shape,
                        strides,
                        DeviceId::cpu(),
                    )
                    .with_byte_offset(16)
                    .with_backing(
                        onnx_runtime_ep_api::TensorBacking::ExternalMmap(
                            onnx_runtime_ep_api::ExternalMmapRegion {
                                mapping_id,
                                offset: 16,
                                len: 16 + tensor.as_bytes().len(),
                            },
                        ),
                    )
                } else {
                    view
                }
            })
            .collect();
        let mut actual = vec![f32::NAN; rows * 32];
        let mut mirror = vec![f32::NAN; rows * 32];
        let shape = [rows, 32];
        let mut outputs = [
            TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(actual.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &[32, 1],
                DeviceId::cpu(),
            ),
            TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(mirror.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &[32, 1],
                DeviceId::cpu(),
            ),
        ];
        kernel
            .execute_in_context(
                &inputs,
                &mut outputs,
                KernelExecutionContext::new(None, Some(&resources)),
            )
            .unwrap();
        for (got, expected) in [&actual, &mirror].into_iter().zip(&expected) {
            for (&got, expected) in got.iter().zip(expected.to_vec_f32()) {
                assert!(
                    (got - expected).abs() <= 2e-5 * expected.abs().max(1.),
                    "iteration={iteration}, rows={rows}: {got} != {expected}"
                );
            }
        }
        drop(resources);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while manager.process_used(Tier::Host) != persistent_bytes
            && std::time::Instant::now() < deadline
        {
            std::thread::yield_now();
        }
        assert_eq!(
            manager.process_used(Tier::Host),
            persistent_bytes,
            "compiled Plan must not retain an earlier Step scope"
        );
        assert_eq!(books.used(Tier::Host), persistent_bytes);
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 2);
    }
    drop(store);
    assert_eq!(
        manager.process_used(Tier::Host),
        persistent_bytes,
        "cached imported storage must retain the original mapping grant after Store drop"
    );
    drop(kernel);
    std::fs::remove_file(source_path).unwrap();
    drop(plugin);
    drop(persistent);
    drop(funding);
    drop(cpu);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
    let trace: serde_json::Value =
        serde_json::from_slice(&std::fs::read(trace_path).unwrap()).unwrap();
    let events = trace
        .as_array()
        .or_else(|| {
            trace
                .get("traceEvents")
                .and_then(serde_json::Value::as_array)
        })
        .unwrap();
    let imports: Vec<_> = events
        .iter()
        .filter(|event| event["name"] == "mlx.immutable_import_bytes")
        .collect();
    assert_eq!(
        imports.len(),
        1,
        "the same immutable weight source must import once across repeated HIT and RETRACE calls"
    );
    if !compiled {
        assert!(
            events
                .iter()
                .any(|event| event["cat"] == "ep.path" && event["args"]["path"] == "eager"),
            "the forced eager fixture must execute eager GPU translation"
        );
        return;
    }
    for state in ["MISS", "HIT", "RETRACE"] {
        assert!(
            events.iter().any(|event| event["cat"] == "ep.path"
                && event["args"]["cache"] == state
                && event["args"]["path"] == "general"),
            "must exercise actual compiled general {state}"
        );
    }
}

#[test]
#[ignore = "requires resource-enabled MLX EP, actual Metal device, trace and forced eager"]
fn mlx_eager_f64_certified_source_keeps_cpu_dtype_and_original_funding() {
    use onnx_runtime_ep_api::{
        GraphKernelScope, TensorBodyOutputStorage, TensorBodyRequest,
        abi::native_arena::NativeArenaFactory,
    };
    let trace_path = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE")
        .expect("supply a fresh trace file to prove compiled HIT and RETRACE");
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64 << 20,
        0,
    )));
    let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let cpu = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
            onnx_runtime_ep_cpu::CpuMemoryResources::default()
                .with_buffer_memory(memory)
                .unwrap(),
        )
        .unwrap(),
    );
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let factory = NativeArenaFactory::load(&path).unwrap();
    let domain = cpu.resource_domain().unwrap().clone();
    let funding = domain.funding(DeviceKey::HOST).unwrap();
    let persistent = factory
        .prepare_scope(
            &funding,
            ResourceClass::SessionWorkspace,
            onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
        )
        .unwrap();
    let _persistent_bytes = persistent.capacity();
    let plugin = crate::PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            path.into(),
            None,
            "mlx_retirement",
            "mlx",
            Default::default(),
            crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
        )
        .unwrap(),
        cpu.clone(),
    )
    .unwrap();
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([4]));
    let y = graph.create_named_value("y", DataType::Float64, static_shape([4]));
    let z = graph.create_named_value("z", DataType::Float64, static_shape([4]));
    graph.add_input(x);
    graph.add_input(y);
    graph.add_output(z);
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(y)], vec![z]));
    let ids = graph.topological_order().unwrap();
    let kernel = plugin
        .get_tensor_body_kernel(TensorBodyRequest {
            initializer_resolver: None,
            execution_resources: None,
            output_storage: TensorBodyOutputStorage::CallerProvided,
            scope: GraphKernelScope::Unscoped,
            graph: &graph,
            nodes: &ids,
            inputs: graph.inputs(),
            outputs: graph.outputs(),
        })
        .unwrap();
    let source_path =
        std::env::temp_dir().join(format!("nxrt-immutable-f64-{}.bin", std::process::id()));
    let expected_source = [0.125f64, -7.5, 1e100, -1e-100];
    let mut file = vec![0u8; 65536];
    for (chunk, value) in file[32..64].chunks_exact_mut(8).zip(expected_source) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    std::fs::write(&source_path, file).unwrap();
    let mut store = WeightStore::with_mapping_admission(Arc::new(
        onnx_runtime_ep_api::sources::ResourceMappingAdmission::new(funding.clone()).unwrap(),
    ));
    store.map_external(&source_path).unwrap();
    let mapping = store.retained_external_mappings().next().unwrap();
    let mapping_id = mapping.identity();
    let base = mapping.bytes().as_ptr();
    drop(mapping);
    let step = factory
        .prepare_scope(
            &funding,
            ResourceClass::StepWorkspace,
            onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
        )
        .unwrap();
    let resources = ExecutionResources::new(domain, vec![persistent, step])
        .unwrap()
        .with_initializer_sources(store.retained_external_mappings())
        .unwrap();
    drop(store);
    for iteration in 0..3 {
        let other = [iteration as f64; 4];
        let mut actual = [f64::NAN; 4];
        let inputs = [
            TensorView::new(
                onnx_runtime_ep_api::DevicePtr(base.wrapping_add(16).cast()),
                DataType::Float64,
                &[4],
                &[1],
                DeviceId::cpu(),
            )
            .with_byte_offset(16)
            .with_backing(onnx_runtime_ep_api::TensorBacking::ExternalMmap(
                onnx_runtime_ep_api::ExternalMmapRegion {
                    mapping_id,
                    offset: 16,
                    len: 48,
                },
            )),
            TensorView::new(
                onnx_runtime_ep_api::DevicePtr(other.as_ptr().cast()),
                DataType::Float64,
                &[4],
                &[1],
                DeviceId::cpu(),
            ),
        ];
        let mut outputs = [TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float64,
            &[4],
            &[1],
            DeviceId::cpu(),
        )];
        kernel
            .execute_in_context(
                &inputs,
                &mut outputs,
                KernelExecutionContext::new(None, Some(&resources)),
            )
            .unwrap();
        for ((actual, source), other) in actual.into_iter().zip(expected_source).zip(other) {
            assert_eq!(actual, source + other);
        }
    }
    drop(resources);
    assert_eq!(
        manager.process_used(Tier::Host),
        65536,
        "only the cached original source remains; CPU F64 must not retain Step/Session scopes"
    );
    assert_eq!(books.used(Tier::Host), 65536);
    drop(kernel);
    drop(plugin);
    drop(funding);
    drop(cpu);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
    std::fs::remove_file(source_path).unwrap();
    let trace: serde_json::Value =
        serde_json::from_slice(&std::fs::read(trace_path).unwrap()).unwrap();
    let events = trace
        .as_array()
        .or_else(|| {
            trace
                .get("traceEvents")
                .and_then(serde_json::Value::as_array)
        })
        .unwrap();
    assert_eq!(
        events
            .iter()
            .filter(|e| e["name"] == "mlx.immutable_import_bytes")
            .count(),
        1
    );
    assert!(
        events
            .iter()
            .any(|e| e["cat"] == "ep.path" && e["args"]["path"] == "eager")
    );
}

#[test]
#[ignore = "requires resource-enabled NXRT_MLX_PLUGIN_PATH and actual Metal device"]
fn mlx_shared_initializer_reuses_scope_without_crossing_funding_domains() {
    use onnx_runtime_ep_api::{
        GraphKernelScope, TensorBodyOutputStorage, TensorBodyRequest,
        abi::native_arena::NativeArenaFactory,
    };
    let manager = ProcessMemoryManager::new().unwrap();
    let provider = || {
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64 << 20,
            0,
        )));
        let memory =
            onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let cpu = Arc::new(
            onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
                onnx_runtime_ep_cpu::CpuMemoryResources::default()
                    .with_buffer_memory(memory)
                    .unwrap(),
            )
            .unwrap(),
        );
        (cpu, books)
    };
    let (cpu_a, books_a) = provider();
    let (cpu_b, books_b) = provider();
    let domain_a = cpu_a.resource_domain().unwrap().clone();
    let domain_b = cpu_b.resource_domain().unwrap().clone();
    assert!(!domain_a.is_same_domain(&domain_b));
    let funding_a = domain_a.funding(DeviceKey::HOST).unwrap();
    let funding_b = domain_b.funding(DeviceKey::HOST).unwrap();
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let factory = NativeArenaFactory::load(&path).unwrap();
    // A full, aligned fixture matrix: one Weights arena can hold one copy but not two.
    // Thus two simultaneously live plans must reuse their same-scope cached array.
    let width = 128;
    let payload_bytes = (width * width * size_of::<f32>()) as u64;
    let weights_a = factory
        .prepare_scope(
            &funding_a,
            ResourceClass::Weights,
            onnx_runtime_ep_api::CapacityRange::exact(payload_bytes),
        )
        .unwrap();
    let weights_b = factory
        .prepare_scope(
            &funding_b,
            ResourceClass::Weights,
            onnx_runtime_ep_api::CapacityRange::exact(payload_bytes),
        )
        .unwrap();
    assert!(weights_a.capacity() >= payload_bytes && weights_a.capacity() < 2 * payload_bytes);
    assert!(weights_b.capacity() >= payload_bytes && weights_b.capacity() < 2 * payload_bytes);
    let envelope = |domain: ResourceDomain, funding: &ResourceFunding, weights: ResourceScope| {
        ExecutionResources::new(
            domain,
            vec![
                weights,
                factory
                    .prepare_scope(
                        funding,
                        ResourceClass::SessionWorkspace,
                        onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
                    )
                    .unwrap(),
                factory
                    .prepare_scope(
                        funding,
                        ResourceClass::StepWorkspace,
                        onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
                    )
                    .unwrap(),
            ],
        )
        .unwrap()
    };
    let resources_a1 = envelope(domain_a.clone(), &funding_a, weights_a.clone());
    let resources_a2 = envelope(domain_a.clone(), &funding_a, weights_a.clone());
    let resources_b = envelope(domain_b.clone(), &funding_b, weights_b.clone());
    let admitted_a = books_a.used(Tier::Host);
    let admitted_b = books_b.used(Tier::Host);
    let registrations = manager.snapshot().unwrap().external_capacities.len();
    let plugin_a = crate::PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            path.clone().into(),
            None,
            "mlx_shared_a",
            "mlx",
            Default::default(),
            crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
        )
        .unwrap(),
        cpu_a.clone(),
    )
    .unwrap();
    let plugin_b = crate::PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            path.into(),
            None,
            "mlx_shared_b",
            "mlx",
            Default::default(),
            crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
        )
        .unwrap(),
        cpu_b.clone(),
    )
    .unwrap();
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, width]));
    let w = graph.create_named_value("w", DataType::Float32, static_shape([width, width]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, width]));
    let weights: Vec<u8> = (0..width * width)
        .flat_map(|index| {
            if index / width == index % width {
                2_f32
            } else {
                0_f32
            }
            .to_le_bytes()
        })
        .collect();
    graph.set_initializer(
        w,
        onnx_runtime_ir::WeightRef::Inline(Arc::new(onnx_runtime_ir::TensorData::from_raw(
            DataType::Float32,
            vec![width, width],
            weights,
        ))),
    );
    graph.add_input(x);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    graph.add_output(y);
    let ids = graph.topological_order().unwrap();
    let compile = |plugin: &crate::PluginExecutionProvider| {
        plugin
            .get_tensor_body_kernel(TensorBodyRequest {
                initializer_resolver: None,
                execution_resources: None,
                output_storage: TensorBodyOutputStorage::CallerProvided,
                scope: GraphKernelScope::Unscoped,
                graph: &graph,
                nodes: &ids,
                inputs: graph.inputs(),
                outputs: graph.outputs(),
            })
            .unwrap()
    };
    let first = compile(&plugin_a);
    let second = compile(&plugin_a);
    let foreign = compile(&plugin_b);
    let run = |kernel: &dyn Kernel, resources: &ExecutionResources, value: f32| {
        let input = vec![value; width];
        let mut output = vec![f32::NAN; width];
        let shape = [1, width];
        let strides = [width as i64, 1];
        let inputs = [TensorView::new(
            onnx_runtime_ep_api::DevicePtr(input.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )];
        let mut outputs = [TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(output.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )];
        kernel
            .execute_in_context(
                &inputs,
                &mut outputs,
                KernelExecutionContext::new(None, Some(resources)),
            )
            .unwrap();
        assert!(
            output.iter().all(|&actual| actual == 2. * value),
            "{output:?}"
        );
    };
    run(first.as_ref(), &resources_a1, 1.);
    run(second.as_ref(), &resources_a2, 2.);
    run(foreign.as_ref(), &resources_b, 3.);
    assert_eq!(books_a.used(Tier::Host), admitted_a);
    assert_eq!(books_b.used(Tier::Host), admitted_b);
    assert_eq!(
        manager.snapshot().unwrap().external_capacities.len(),
        registrations
    );
    drop(first);
    drop(resources_a1);
    run(second.as_ref(), &resources_a2, 4.);
    drop(second);
    drop(resources_a2);
    drop(weights_a);
    drop(plugin_a);
    drop(funding_a);
    drop(domain_a);
    drop(cpu_a);
    // The foreign live plan must not keep the first domain's backing/grant alive.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while books_a.used(Tier::Host) != 0 && std::time::Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert_eq!(
        books_a.used(Tier::Host),
        0,
        "foreign cache entry retained the first domain's Weights grant"
    );
    assert_eq!(manager.process_used(Tier::Host), admitted_b);
    run(foreign.as_ref(), &resources_b, 5.);
    drop(foreign);
    drop(resources_b);
    drop(weights_b);
    drop(plugin_b);
    drop(funding_b);
    drop(domain_b);
    drop(cpu_b);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while manager.process_used(Tier::Host) != 0 && std::time::Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert_eq!(books_b.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().external_capacities.is_empty());
}

#[test]
#[ignore = "requires resource-enabled NXRT_MLX_PLUGIN_PATH, fresh ONNXRUNTIME_EP_MLX_TRACE and actual Metal device"]
fn mlx_fixed_mapped_initializer_import_retains_original_owner_across_retraces() {
    use onnx_runtime_ep_api::{
        GraphKernelScope, TensorBodyOutputStorage, TensorBodyRequest,
        abi::native_arena::NativeArenaFactory, sources::SourceLease,
    };
    use onnx_runtime_ir::{
        ExternalMmapRegion, TensorByteStorage, TensorBytes, TensorData, WeightRef,
    };
    struct FixedBytes(Arc<SourceLease>);
    impl std::fmt::Debug for FixedBytes {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("FixedMappedInitializer")
                .field("mapping", &self.0.identity())
                .field("offset", &self.0.offset())
                .finish()
        }
    }
    impl TensorByteStorage for FixedBytes {
        fn as_bytes(&self) -> &[u8] {
            self.0.bytes()
        }
        fn external_mmap_region(&self) -> Option<ExternalMmapRegion> {
            Some(ExternalMmapRegion {
                mapping_id: self.0.identity(),
                offset: self.0.offset(),
                len: self.0.bytes().len(),
            })
        }
    }
    let trace_path = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE")
        .expect("supply a fresh MLX trace file for fixed initializer import evidence");
    let path =
        std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("supply a resource-enabled MLX plugin");
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64 << 20,
        0,
    )));
    let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let cpu = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
            onnx_runtime_ep_cpu::CpuMemoryResources::default()
                .with_buffer_memory(memory)
                .unwrap(),
        )
        .unwrap(),
    );
    let domain = cpu.resource_domain().unwrap().clone();
    let funding = domain.funding(DeviceKey::HOST).unwrap();
    let factory = NativeArenaFactory::load(&path).unwrap();
    let persistent = factory
        .prepare_scope(
            &funding,
            ResourceClass::SessionWorkspace,
            onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
        )
        .unwrap();
    let weights = factory
        .prepare_scope(
            &funding,
            ResourceClass::Weights,
            onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
        )
        .unwrap();
    let arena_bytes = persistent.capacity() + weights.capacity();
    let base =
        ExecutionResources::new(domain.clone(), vec![persistent.clone(), weights.clone()]).unwrap();
    let plugin = crate::PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            path.into(),
            None,
            "mlx_fixed_source_owner",
            "mlx",
            Default::default(),
            crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
        )
        .unwrap(),
        cpu.clone(),
    )
    .unwrap();
    let source_path = std::env::temp_dir().join(format!(
        "nxrt-fixed-immutable-mlx-{}.bin",
        std::process::id()
    ));
    let weight: Vec<f32> = (0..32).map(|i| (i as f32 - 13.0) * 0.0625).collect();
    let payload: Vec<u8> = weight.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut file = vec![0u8; 65536];
    file[32..160].copy_from_slice(&payload);
    std::fs::write(&source_path, file).unwrap();
    let mut store = WeightStore::with_mapping_admission(Arc::new(
        onnx_runtime_ep_api::sources::ResourceMappingAdmission::new(funding.clone()).unwrap(),
    ));
    store.map_external(&source_path).unwrap();
    let mapping = store.retained_external_mappings().next().unwrap();
    let mapping_id = mapping.identity();
    let mapped = TensorView::new(
        onnx_runtime_ep_api::DevicePtr(mapping.bytes().as_ptr().wrapping_add(32).cast()),
        DataType::Float32,
        &[32],
        &[1],
        DeviceId::cpu(),
    )
    .with_backing(onnx_runtime_ep_api::TensorBacking::ExternalMmap(
        ExternalMmapRegion {
            mapping_id,
            offset: 32,
            len: 128,
        },
    ));
    assert_eq!(mapped.byte_offset, 0);
    let catalog = base
        .with_initializer_sources(store.retained_external_mappings())
        .unwrap();
    let lease = Arc::new(catalog.input_source(&mapped).unwrap().unwrap().retain());
    assert_eq!(lease.offset(), 32);
    assert_eq!(lease.bytes().len(), 128);
    let weak = Arc::downgrade(&lease);
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 29);
    let rows = graph.intern_symbol("fixed_initializer_rows");
    let x = graph.create_named_value(
        "x",
        DataType::Float32,
        vec![
            onnx_runtime_ir::Dim::Symbolic(rows),
            onnx_runtime_ir::Dim::Static(32),
        ],
    );
    let w = graph.create_named_value("w", DataType::Float32, static_shape([32]));
    let y = graph.create_named_value("y", DataType::Float32, graph.value(x).shape().to_vec());
    graph.add_input(x);
    graph.add_output(y);
    graph.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData {
            name: None,
            dtype: DataType::Float32,
            dims: vec![32],
            data: TensorBytes::from_storage(FixedBytes(lease.clone())),
            strings: vec![].into(),
        })),
    );
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![y]));
    let ids = graph.topological_order().unwrap();
    let kernel = plugin
        .get_tensor_body_kernel(TensorBodyRequest {
            initializer_resolver: None,
            execution_resources: None,
            output_storage: TensorBodyOutputStorage::CallerProvided,
            scope: GraphKernelScope::Unscoped,
            graph: &graph,
            nodes: &ids,
            inputs: graph.inputs(),
            outputs: graph.outputs(),
        })
        .unwrap();
    // Compile must retain the actual immutable source, not merely borrowed
    // initializer metadata or a replacement copy with the same values.
    drop(graph);
    drop(lease);
    drop(mapping);
    let mut first_catalog = Some(catalog);
    let mut original_store = Some(store);
    let mut previous = None;
    for (iteration, rows) in [1usize, 3, 2, 1].into_iter().enumerate() {
        let step = factory
            .prepare_scope(
                &funding,
                ResourceClass::StepWorkspace,
                onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
            )
            .unwrap();
        assert_ne!(previous, Some(step.identity()));
        previous = Some(step.identity());
        let mut resources = ExecutionResources::new(
            domain.clone(),
            vec![persistent.clone(), weights.clone(), step],
        )
        .unwrap();
        if iteration == 0 {
            resources = resources
                .with_initializer_sources(
                    original_store
                        .as_ref()
                        .unwrap()
                        .retained_external_mappings(),
                )
                .unwrap();
        }
        let input: Vec<f32> = (0..rows * 32)
            .map(|i| (i as f32 + iteration as f32) * 0.03125)
            .collect();
        let mut actual = vec![f32::NAN; rows * 32];
        let shape = [rows, 32];
        let strides = [32, 1];
        let inputs = [TensorView::new(
            onnx_runtime_ep_api::DevicePtr(input.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )];
        let mut outputs = [TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )];
        kernel
            .execute_in_context(
                &inputs,
                &mut outputs,
                KernelExecutionContext::new(None, Some(&resources)),
            )
            .unwrap();
        for (i, &got) in actual.iter().enumerate() {
            assert_eq!(
                got,
                input[i] + weight[i % 32],
                "run {iteration}, element {i}"
            );
        }
        drop(resources);
        drop(first_catalog.take());
        drop(original_store.take());
        assert!(
            weak.upgrade().is_some(),
            "the live compiled body must retain the original mapped lease after graph/store/catalog drop"
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while manager.process_used(Tier::Host) != arena_bytes + 65536
            && std::time::Instant::now() < deadline
        {
            std::thread::yield_now();
        }
        assert_eq!(
            manager.process_used(Tier::Host),
            arena_bytes + 65536,
            "fixed initializer must not retain a previous Step arena"
        );
        assert_eq!(books.used(Tier::Host), arena_bytes + 65536);
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 3);
    }
    drop(kernel);
    assert!(
        weak.upgrade().is_none(),
        "last compiled body release must drop the fixed initializer lease"
    );
    assert_eq!(manager.process_used(Tier::Host), arena_bytes);
    std::fs::remove_file(source_path).unwrap();
    drop(plugin);
    drop(base);
    drop(persistent);
    drop(weights);
    drop(funding);
    drop(cpu);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
    let trace: serde_json::Value =
        serde_json::from_slice(&std::fs::read(trace_path).unwrap()).unwrap();
    let events = trace
        .as_array()
        .or_else(|| {
            trace
                .get("traceEvents")
                .and_then(serde_json::Value::as_array)
        })
        .unwrap();
    let imports = events
        .iter()
        .filter(|e| e["name"] == "mlx.immutable_import")
        .collect::<Vec<_>>();
    assert_eq!(
        imports.len(),
        1,
        "one fixed original source must import once across warm and retraced runs"
    );
    assert_eq!(
        imports[0]["args"]["source_identity"],
        mapping_id.to_string()
    );
    assert_eq!(imports[0]["args"]["view_offset"], 32);
    assert_eq!(imports[0]["args"]["bytes"], 128);
    for state in ["HIT", "RETRACE"] {
        assert!(
            events.iter().any(|e| e["cat"] == "ep.path"
                && e["args"]["path"] == "general"
                && e["args"]["cache"] == state),
            "expected actual general {state}"
        );
    }
}
