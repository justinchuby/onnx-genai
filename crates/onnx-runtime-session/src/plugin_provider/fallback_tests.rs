use super::*;
use onnx_runtime_ep_api::{
    GraphKernelRequest, GraphKernelScope, Kernel, NestedGraphPolicy, TensorMut, TensorView,
    executor_artifacts::ExecutorArtifactGeneration, executor_artifacts::ExecutorArtifactProviderId,
    executor_artifacts::ExecutorInstanceId,
};
use onnx_runtime_ir::{DeviceType, ValueId};
use std::sync::Mutex;

#[derive(Debug)]
struct ObservedRequest {
    graph: usize,
    node: usize,
    inputs: Vec<Option<ValueId>>,
    shapes: Vec<Vec<usize>>,
    opset: u64,
    scope: (u64, u64, u64),
    resolver: Option<usize>,
    resources: Option<usize>,
}
struct Fallback {
    claims: Mutex<Vec<NodeId>>,
    observed: Mutex<Option<ObservedRequest>>,
    phases: Arc<Mutex<Vec<&'static str>>>,
}
impl Fallback {
    fn new(claims: Vec<NodeId>) -> Arc<Self> {
        Arc::new(Self {
            claims: Mutex::new(claims),
            observed: Mutex::new(None),
            phases: Arc::new(Mutex::new(Vec::new())),
        })
    }
}
struct Noop;
impl Kernel for Noop {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
}
struct RecordPhase(&'static str, Arc<Mutex<Vec<&'static str>>>);
impl OptimizationPass for RecordPhase {
    fn name(&self) -> &str {
        self.0
    }
    fn run(&self, _: &mut Graph, _: &PassContext) -> onnx_runtime_ir::graph_rewrite::Result<()> {
        self.1.lock().unwrap().push(self.0);
        Ok(())
    }
}
impl ExecutionProvider for Fallback {
    fn name(&self) -> &str {
        "fallback-graph-test"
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
    fn supports_op(
        &self,
        _: &Node,
        _: u64,
        _: &[Shape],
        _: &[DataType],
        _: &[TensorLayout],
    ) -> KernelMatch {
        KernelMatch::unsupported("test requires the original graph compiler")
    }
    fn get_kernel(
        &self,
        _: &Node,
        _: &[Vec<usize>],
        _: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        Err(EpError::KernelFailed(
            "leaf compilation loses the graph request".into(),
        ))
    }
    fn copy_async(
        &self,
        _: &onnx_runtime_ep_api::DeviceBuffer,
        _: &mut onnx_runtime_ep_api::DeviceBuffer,
        _: usize,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::Fence> {
        Err(EpError::KernelFailed(
            "graph delegation test does not transfer payloads; use the CPU provider for execution"
                .into(),
        ))
    }
    fn claim_graph(&self, _: &Graph) -> onnx_runtime_ep_api::Result<Vec<NodeId>> {
        Ok(self.claims.lock().unwrap().clone())
    }
    fn get_graph_kernel(
        &self,
        request: GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        let GraphKernelScope::Executor {
            provider,
            executor,
            generation,
        } = request.scope
        else {
            return Err(EpError::KernelFailed(
                "test graph compiler requires executor scope".into(),
            ));
        };
        *self.observed.lock().unwrap() = Some(ObservedRequest {
            graph: std::ptr::from_ref(request.graph) as usize,
            node: std::ptr::from_ref(request.node) as usize,
            inputs: request.inputs.to_vec(),
            shapes: shapes.to_vec(),
            opset,
            scope: (provider.get(), executor.get(), generation.get()),
            resolver: request
                .initializer_resolver
                .map(|resolver| std::ptr::from_ref(resolver).cast::<()>() as usize),
            resources: request
                .execution_resources
                .map(|resources| Arc::as_ptr(resources) as usize),
        });
        Ok(Box::new(Noop))
    }
    fn nested_graph_policy(&self) -> NestedGraphPolicy {
        NestedGraphPolicy::PreserveForOwner
    }
    fn partition_preparation_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        vec![Box::new(RecordPhase("prepare", self.phases.clone()))]
    }
    fn custom_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        vec![Box::new(RecordPhase("compute", self.phases.clone()))]
    }
    fn allocate(&self, _: usize, _: usize) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
        Err(EpError::KernelFailed("unused test allocator".into()))
    }
    fn deallocate(&self, _: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
    fn copy(
        &self,
        _: &DeviceBuffer,
        _: &mut DeviceBuffer,
        _: usize,
    ) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
}
fn provider(
    cpu: Arc<Fallback>,
    placement: crate::plugin_interop::HostPluginPlacement,
) -> PluginExecutionProvider {
    PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            "not-loaded-plugin.dylib".into(),
            None,
            "test",
            "test",
            Default::default(),
            placement,
        )
        .unwrap(),
        cpu,
    )
    .unwrap()
}
fn graph() -> (Graph, NodeId) {
    let mut graph = Graph::new();
    let x = graph.create_named_value("x", DataType::Float32, onnx_runtime_ir::static_shape([3]));
    let y = graph.create_named_value("y", DataType::Float32, onnx_runtime_ir::static_shape([3]));
    graph.add_input(x);
    graph.add_output(y);
    let id = graph.insert_node(Node::new(
        NodeId(0),
        "FallbackBody",
        vec![Some(x), None],
        vec![y],
    ));
    (graph, id)
}

#[test]
fn fallback_graph_claim_preserves_original_boundary_and_executor_scope() {
    let (graph, id) = graph();
    let cpu = Fallback::new(vec![id]);
    let wrapper = provider(
        cpu.clone(),
        crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
    );
    assert_eq!(wrapper.claim_graph(&graph).unwrap(), [id]);
    assert!(matches!(
        wrapper.nested_graph_policy(),
        NestedGraphPolicy::PreserveForOwner
    ));
    let node = graph.node(id);
    let shapes = vec![vec![3], vec![]];
    struct Resolver;
    impl onnx_runtime_ir::graph_rewrite::InitializerResolver for Resolver {
        fn bytes<'a>(&'a self, _: &'a onnx_runtime_ir::WeightRef) -> Option<&'a [u8]> {
            None
        }
    }
    let resolver = Resolver;
    let manager = onnx_runtime_memory_governor::ProcessMemoryManager::new().unwrap();
    let resources = Arc::new(
        onnx_runtime_ep_api::resources::ExecutionResources::new(
            onnx_runtime_ep_api::resources::ResourceDomain::new(&manager),
            vec![],
        )
        .unwrap(),
    );
    let kernel = wrapper
        .get_graph_kernel(
            GraphKernelRequest {
                graph: &graph,
                node,
                inputs: &node.inputs,
                initializer_resolver: Some(&resolver),
                execution_resources: Some(&resources),
                scope: GraphKernelScope::Executor {
                    provider: ExecutorArtifactProviderId::from_raw(11),
                    executor: ExecutorInstanceId::from_raw(22),
                    generation: ExecutorArtifactGeneration::from_raw(33),
                },
            },
            &shapes,
            29,
        )
        .unwrap();
    kernel.execute(&[], &mut []).unwrap();
    let seen = cpu.observed.lock().unwrap();
    let seen = seen.as_ref().unwrap();
    assert_eq!(seen.graph, std::ptr::from_ref(&graph) as usize);
    assert_eq!(seen.node, std::ptr::from_ref(node) as usize);
    assert_eq!(seen.inputs, node.inputs);
    assert_eq!(seen.shapes, shapes);
    assert_eq!(seen.opset, 29);
    assert_eq!(seen.scope, (11, 22, 33));
    assert_eq!(seen.resolver, Some(std::ptr::from_ref(&resolver) as usize));
    assert_eq!(seen.resources, Some(Arc::as_ptr(&resources) as usize));
}

#[test]
fn fallback_graph_claim_rejects_duplicates_missing_and_plugin_owned_nodes() {
    let (mut graph, id) = graph();
    let cpu = Fallback::new(vec![id, id]);
    let wrapper = provider(
        cpu.clone(),
        crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
    );
    assert!(
        wrapper
            .claim_graph(&graph)
            .unwrap_err()
            .to_string()
            .contains("duplicate")
    );
    *cpu.claims.lock().unwrap() = vec![NodeId(1_000_000)];
    assert!(
        wrapper
            .claim_graph(&graph)
            .unwrap_err()
            .to_string()
            .contains("missing graph node")
    );
    graph.node_mut(id).domain = PLUGIN_FUSED_DOMAIN.into();
    graph.node_mut(id).op_type = PLUGIN_FUSED_OP.into();
    *cpu.claims.lock().unwrap() = vec![id];
    assert!(
        wrapper
            .claim_graph(&graph)
            .unwrap_err()
            .to_string()
            .contains("preserve plugin artifact ownership")
    );
}

#[test]
fn fallback_passes_run_once_on_each_side_of_plugin_partition() {
    let cpu = Fallback::new(vec![]);
    let wrapper = provider(
        cpu.clone(),
        crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
    );
    assert!(wrapper.partition_preparation_passes().is_empty());
    let passes = wrapper.custom_passes();
    assert_eq!(
        passes.iter().map(|p| p.name()).collect::<Vec<_>>(),
        ["prepare", "plugin_ep_fusion", "compute"]
    );
    let mut graph = Graph::new();
    for pass in [&passes[0], &passes[2]] {
        pass.run(&mut graph, &PassContext::new()).unwrap();
    }
    assert_eq!(*cpu.phases.lock().unwrap(), ["prepare", "compute"]);
    let strict = provider(cpu, crate::plugin_interop::HostPluginPlacement::Exclusive);
    assert_eq!(
        strict
            .custom_passes()
            .iter()
            .map(|p| p.name())
            .collect::<Vec<_>>(),
        ["plugin_ep_fusion"]
    );
}

#[test]
fn strict_plugin_never_claims_or_compiles_fallback_graph_nodes() {
    let (graph, id) = graph();
    let cpu = Fallback::new(vec![id]);
    let wrapper = provider(
        cpu.clone(),
        crate::plugin_interop::HostPluginPlacement::Exclusive,
    );
    assert!(wrapper.claim_graph(&graph).unwrap().is_empty());
    let node = graph.node(id);
    let error = wrapper
        .get_graph_kernel(
            GraphKernelRequest {
                graph: &graph,
                node,
                inputs: &node.inputs,
                initializer_resolver: None,
                execution_resources: None,
                scope: GraphKernelScope::Unscoped,
            },
            &[],
            29,
        )
        .err()
        .unwrap();
    assert!(error.to_string().contains("CPU fallback is disabled"));
    assert!(cpu.observed.lock().unwrap().is_none());
}

#[test]
fn partition_diagnostics_require_an_actual_compiled_runtime_artifact() {
    let (mut graph, id) = graph();
    assert!(crate::plugin_interop::plugin_shape_graph(graph.node(id)).is_none());
    let node = graph.node_mut(id);
    node.op_type = PLUGIN_FUSED_OP.into();
    node.domain = onnx_runtime_ir::RUNTIME_DOMAIN.into();
    node.attributes.insert(
        "shape_graph".into(),
        onnx_runtime_ir::Attribute::String(b"model-authored".to_vec()),
    );
    // Neither model attributes nor an arbitrary retained Graph can impersonate
    // the private artifact installed by actual plugin compilation.
    node.set_runtime_artifact(Arc::new(Graph::new()));
    assert!(crate::plugin_interop::plugin_shape_graph(node).is_none());
}
