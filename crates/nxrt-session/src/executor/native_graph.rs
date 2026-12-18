//! General graph kernels reuse the native executor and its control-flow engine.
//! No provider-local interpreter or foreign pointer owner is introduced here.
use super::*;
use nxrt_ep_api::{GraphKernelCompiler, GraphKernelRequest, TensorBodyRequest};
use nxrt_executor::{NativeGraphKernel, ScopedHostGraph};

/// Compile tensor-boundary native control flow over an explicit immutable source.
/// The source is retained verbatim; unavailable body-local storage is declined,
/// never read through a retained ORT callback pointer or a newly opened mapping.
pub struct NativeGraphCompiler {
    load_limits: nxrt_loader::OnnxLoadLimits,
    weights: Arc<WeightStore>,
}

enum PreparedGraph {
    Ready(Box<Graph>),
    Declined(String),
}
impl Default for NativeGraphCompiler {
    fn default() -> Self {
        Self::new(Arc::new(WeightStore::new()), Default::default())
    }
}
impl NativeGraphCompiler {
    pub fn new(weights: Arc<WeightStore>, load_limits: nxrt_loader::OnnxLoadLimits) -> Self {
        Self {
            weights,
            load_limits,
        }
    }

    fn boundary(graph: &Graph, node: &Node) -> Vec<ValueId> {
        let captures = graph.captured_inputs_by_node();
        let mut values: Vec<_> = node
            .inputs_with_captures(captures.get(&node.id()).into_iter().flatten().copied())
            .into_iter()
            .flatten()
            .collect();
        let mut seen = HashSet::new();
        values.retain(|value| seen.insert(*value));
        values
    }

    fn prepare(
        &self,
        graph: &Graph,
        node: &Node,
        provider: &dyn ExecutionProvider,
    ) -> nxrt_ep_api::Result<PreparedGraph> {
        if !is_control_flow_op(&node.op_type, node.domain()) {
            return Ok(PreparedGraph::Declined(format!(
                "{}::{} is not native control flow",
                node.domain(),
                node.op_type
            )));
        }
        let boundary = Self::boundary(graph, node);
        for &value in &boundary {
            if graph.is_constant_initializer(value)
                && graph
                    .initializers()
                    .get(&value)
                    .is_some_and(|weight| self.weights.bytes(weight).is_none())
            {
                return Ok(PreparedGraph::Declined(format!(
                    "immutable initializer {:?} has no retained storage owner; supply the original WeightStore before compiling its control-flow scope",
                    graph.value(value).name
                )));
            }
        }
        let mut program = graph
            .isolate_region(
                &[node.id()],
                &boundary,
                &node.output_values().collect::<Vec<_>>(),
            )
            .map_err(|error| EpError::KernelFailed(error.to_string()))?;
        let runtime: Vec<_> = boundary
            .into_iter()
            .filter(|value| {
                !(graph.is_constant_initializer(*value)
                    && graph
                        .initializers()
                        .get(value)
                        .is_some_and(|weight| self.weights.bytes(weight).is_some()))
            })
            .collect();
        // Runtime boundary arguments are explicitly rebound on each call. An
        // unavailable immutable declaration is not fabricated as retained data.
        for value in &runtime {
            program.remove_initializer(*value);
            program.remove_sparse_initializer(*value);
        }
        program.set_inputs(runtime);
        self.prepare_program(program, provider)
    }

    fn prepare_program(
        &self,
        program: Graph,
        provider: &dyn ExecutionProvider,
    ) -> nxrt_ep_api::Result<PreparedGraph> {
        if program
            .inputs()
            .iter()
            .chain(program.outputs())
            .any(|&value| {
                program
                    .value(value)
                    .tensor_dtype()
                    .is_none_or(|dtype| dtype.bit_size() == 0)
            })
        {
            return Ok(PreparedGraph::Declined("native graph boundaries require fixed-width tensor metadata; provide known tensor dtypes instead of string or container boundaries".into()));
        }
        // Discovery only asks the registered source operators about metadata.
        // The native build applies EP passes once, with its real ownership and
        // admission context; capability queries must not fold/pack weight bytes.
        if let Some(reason) = self.unsupported_reason(&program, provider, program.opset_imports()) {
            return Ok(PreparedGraph::Declined(reason));
        }
        Ok(PreparedGraph::Ready(Box::new(program)))
    }

    fn unsupported_reason(
        &self,
        graph: &Graph,
        provider: &dyn ExecutionProvider,
        inherited: &HashMap<String, u64>,
    ) -> Option<String> {
        let mut imports = inherited.clone();
        imports.extend(
            graph
                .opset_imports()
                .iter()
                .map(|(domain, &version)| (domain.clone(), version)),
        );
        if !graph.sparse_initializers().is_empty() {
            return Some("native graph compilation requires a dense initializer source; provide a supported sparse execution path".into());
        }
        for (&value, weight) in graph.initializers() {
            if self.weights.bytes(weight).is_none() {
                return Some(format!(
                    "initializer {:?} ({:?} {:?}) has no bound storage; supply its original WeightStore or a real inline owner",
                    graph.value(value).name,
                    weight.dtype(),
                    weight.dims()
                ));
            }
        }
        for (_, node) in graph.nodes().iter() {
            let opset = graph
                .effective_opset(node)
                .or_else(|| {
                    imports
                        .get(nxrt_ir::normalize_domain(node.domain()))
                        .copied()
                })
                .unwrap_or(0);
            if opset == 0 {
                return Some(format!(
                    "node #{} {}::{} has no effective opset; retain inherited model imports",
                    node.id().0,
                    node.domain(),
                    node.op_type
                ));
            }
            if is_control_flow_op(&node.op_type, node.domain()) {
                if node.op_type == "Scan" && opset < 9 {
                    return Some("Scan-8 uses sequence_lens and batch-axis semantics; use Scan-9 or newer for this native graph compiler".into());
                }
                if node.outputs().iter().any(Option::is_none)
                    || node.output_values().any(|id| {
                        graph
                            .value(id)
                            .tensor_dtype()
                            .is_none_or(|dtype| dtype.bit_size() == 0)
                    })
                {
                    return Some(format!(
                        "{} node #{} requires present fixed-width tensor outputs; preserve its declared output slots and dtypes",
                        node.op_type,
                        node.id().0
                    ));
                }
                let bodies: Vec<_> = graph
                    .subgraphs()
                    .iter()
                    .filter(|((owner, _), _)| *owner == node.id())
                    .collect();
                if bodies.is_empty() {
                    return Some(format!(
                        "{} node #{} has no registered bodies; send its complete owning graph",
                        node.op_type,
                        node.id().0
                    ));
                }
                for ((_, attribute), body) in bodies {
                    if let Some(reason) = self.unsupported_reason(body, provider, &imports) {
                        return Some(format!(
                            "{} node #{} body {attribute}: {reason}",
                            node.op_type,
                            node.id().0
                        ));
                    }
                }
            } else if !is_container_op(&node.op_type, node.domain()) {
                let shapes: Vec<_> = node
                    .inputs()
                    .iter()
                    .map(|value| {
                        value
                            .map(|id| graph.value(id).shape().to_vec())
                            .unwrap_or_default()
                    })
                    .collect();
                let dtypes: Vec<_> = node
                    .inputs()
                    .iter()
                    .map(|value| {
                        value
                            .map(|id| graph.value(id).dtype())
                            .unwrap_or(DataType::Undefined)
                    })
                    .collect();
                let layouts: Vec<_> = node
                    .inputs()
                    .iter()
                    .map(|value| {
                        value
                            .map(|id| graph.value(id).layout.clone())
                            .unwrap_or_default()
                    })
                    .collect();
                if let Some(reason) = provider
                    .supports_op(node, opset, &shapes, &dtypes, &layouts)
                    .reason()
                {
                    return Some(format!(
                        "node #{} {}::{} opset {opset}: {reason}",
                        node.id().0,
                        node.domain(),
                        node.op_type
                    ));
                }
            }
        }
        None
    }
}

impl GraphKernelCompiler for NativeGraphCompiler {
    fn claim_graph(
        &self,
        graph: &Graph,
        leaf_provider: &dyn ExecutionProvider,
    ) -> nxrt_ep_api::Result<Vec<NodeId>> {
        if !leaf_provider.device_id().is_host_accessible() {
            return Ok(Vec::new());
        }
        let mut claims = Vec::new();
        for (id, node) in graph.nodes().iter() {
            match self.prepare(graph, node, leaf_provider)? {
                PreparedGraph::Ready(_) => {
                    claims.push(id);
                }
                PreparedGraph::Declined(_) => {}
            }
        }
        Ok(claims)
    }
    fn compile(
        &self,
        request: GraphKernelRequest<'_>,
        leaf_provider: Arc<dyn ExecutionProvider>,
        shapes: &[Vec<usize>],
        _: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        if !leaf_provider.device_id().is_host_accessible() {
            return Err(EpError::KernelFailed("native host graph compilation requires a host-accessible provider; select a host execution context or implement device graph outputs".into()));
        }
        if shapes.len() != request.inputs.len() {
            return Err(EpError::KernelFailed(format!(
                "native graph node #{} has {} input slots but {} shape entries; preserve positional and lexical capture slots",
                request.node.id().0,
                request.inputs.len(),
                shapes.len()
            )));
        }
        let graph = match self.prepare(request.graph, request.node, leaf_provider.as_ref())? {
            PreparedGraph::Ready(graph) => *graph,
            PreparedGraph::Declined(reason) => {
                return Err(EpError::KernelFailed(format!(
                    "compile native graph node #{}: {reason}",
                    request.node.id().0
                )));
            }
        };
        self.compile_program(
            graph,
            request.inputs,
            request.node.outputs().len(),
            leaf_provider,
            &format!("native graph node #{}", request.node.id().0),
            request.execution_resources,
        )
    }

    fn compile_tensor_body(
        &self,
        request: TensorBodyRequest<'_>,
        leaf_provider: Arc<dyn ExecutionProvider>,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        if request.output_storage != nxrt_ep_api::TensorBodyOutputStorage::KernelOwned {
            return Err(EpError::KernelFailed("native tensor body owns Executor outputs and cannot execute into caller-provided storage; select a body compiler that supports borrowed destinations instead of admitting a sub-Executor per expert".into()));
        }
        if !leaf_provider.device_id().is_host_accessible() {
            return Err(EpError::KernelFailed("native tensor-body compilation requires a host-accessible provider; use a device tensor-body compiler for device execution".into()));
        }
        let graph = request.isolate()?;
        let graph = match self.prepare_program(graph, leaf_provider.as_ref())? {
            PreparedGraph::Ready(graph) => *graph,
            PreparedGraph::Declined(reason) => {
                return Err(EpError::KernelFailed(format!(
                    "compile native tensor body: {reason}"
                )));
            }
        };
        let boundary: Vec<_> = request.inputs.iter().copied().map(Some).collect();
        self.compile_program(
            graph,
            &boundary,
            request.outputs.len(),
            leaf_provider,
            "native tensor body",
            request.execution_resources,
        )
    }
}

impl NativeGraphCompiler {
    fn compile_program(
        &self,
        mut graph: Graph,
        input_boundary: &[Option<ValueId>],
        output_slots: usize,
        leaf_provider: Arc<dyn ExecutionProvider>,
        context: &str,
        execution_resources: Option<&Arc<nxrt_ep_api::resources::ExecutionResources>>,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        let mut inputs = Vec::new();
        for value in graph.inputs().to_vec() {
            let slot = input_boundary.iter().position(|&input| input == Some(value)).ok_or_else(|| EpError::KernelFailed(format!("{context} has no ABI slot for capture {:?} (value#{}); send the complete graph and lexical input boundary", graph.value(value).name, value.0)))?;
            let name = if let Some(name) = graph
                .value(value)
                .name
                .clone()
                .filter(|name| !name.is_empty())
            {
                name
            } else {
                let mut name = format!("__nxrt_input_{}", value.0);
                while graph
                    .values()
                    .iter()
                    .any(|(_, value)| value.name.as_deref() == Some(&name))
                {
                    name.push('_');
                }
                graph.value_mut(value).set_name(Some(name.clone()));
                name
            };
            inputs.push((name, slot));
        }
        let executor = Executor::build_fixed_host_graph(
            graph,
            self.weights.clone(),
            leaf_provider,
            execution_resources.cloned(),
            None,
            &self.load_limits,
        )
        .map_err(|error| EpError::KernelFailed(format!("compile {context}: {error}")))?;
        if executor.execution_provider_fallback_report().is_some() {
            return Err(EpError::KernelFailed("native graph compilation changed execution providers; decline this claim instead of switching resource contexts".into()));
        }
        // The child's initializer catalog is derived without changing the
        // caller's prepared envelope, which remains the invocation contract.
        Ok(Box::new(NativeGraphKernel::new(
            executor,
            execution_resources.cloned(),
            inputs,
            input_boundary.len(),
            output_slots,
        )?))
    }
}

impl ScopedHostGraph for Executor {
    fn execute_host_graph(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
    ) -> nxrt_ep_api::Result<Vec<Tensor>> {
        self.run_scoped_host_inputs(inputs)
            .map_err(|error| EpError::KernelFailed(format!("execute native graph: {error}")))
    }
}
