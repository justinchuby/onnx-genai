//! Concrete selected-provider kernels and their immutable preparation.
//!
//! Session decides where to place nodes and when to retire captures. This layer
//! admits, compiles, and owns one concrete kernel against the selected artifact scope.

use std::any::Any;
use std::sync::{Arc, Weak};

use nxrt_ep_api::{
    EpError, GraphKernelRequest, Kernel, KernelConstantInput, KernelMatch, KernelShapeFacts,
};
use nxrt_ir::{DataType, DeviceType, Dim, Graph, Node, NodeId, Shape, TensorLayout, ValueId};
use nxrt_loader::WeightStore;

use crate::{
    ArtifactScope, CompiledProviderArtifacts, NodeRunStateRegistry, RuntimeError,
    RuntimeResult as Result, UnsupportedOperator,
};

/// Presence of default bytes is not immutability: producer-backed storage is
/// writable, and overridable initializer inputs are not graph constants.
pub fn is_immutable_initializer(graph: &Graph, value: ValueId) -> bool {
    graph.is_constant_initializer(value) && graph.value(value).producer().is_none()
}

pub struct ConstantState {
    pub constant_inputs: Vec<bool>,
    pub state: Arc<dyn std::any::Any + Send + Sync>,
}

/// Independent immutable owners, not mutable semantic state. Providers retain
/// their load-time owner even if no kernel recognizes it. The latest compatible
/// kernel preparation separately survives retirement of every compiled variant.
#[derive(Default)]
pub struct NodeConstantStates {
    pub load_time: Option<ConstantState>,
    pub kernel: Option<ConstantState>,
}

pub fn resolve_kernel_constant_inputs<'a>(
    graph: &'a Graph,
    weights: &'a Arc<WeightStore>,
    inputs: &[Option<ValueId>],
    input_shapes: &'a [Vec<usize>],
) -> Result<Vec<Option<KernelConstantInput<'a>>>> {
    let owner = nxrt_ep_api::ImmutableConstantOwner::from_arc(weights);
    inputs
        .iter()
        .enumerate()
        .map(|(index, input)| {
            let Some(value) = input else {
                return Ok(None);
            };
            if !is_immutable_initializer(graph, *value) {
                return Ok(None);
            }
            let Some(weight) = graph.initializers().get(value) else {
                return Ok(None);
            };
            if weight.dtype() == DataType::String {
                return Ok(None);
            }
            let bytes = weights.bytes(weight).ok_or_else(|| {
                RuntimeError::Internal(format!(
                    "initializer value {} could not be resolved for kernel preparation",
                    value.0
                ))
            })?;
            let shape = input_shapes.get(index).ok_or_else(|| {
                RuntimeError::Internal(format!(
                    "kernel preparation has no shape for initializer input {index}"
                ))
            })?;
            Ok(Some(KernelConstantInput {
                dtype: graph.value(*value).dtype(),
                shape,
                bytes,
                immutable_owner: Some(owner.clone()),
            }))
        })
        .collect()
}

pub fn format_node_identity(scope: &str, node_id: NodeId, node: &Node) -> String {
    if node.name.is_empty() {
        format!("{scope}/node#{}", node_id.0)
    } else {
        format!("{scope}/node#{} {:?}", node_id.0, node.name)
    }
}

/// The immutable graph and initializer backing used by a selected executor.
pub struct SelectedGraph(Arc<GraphSource>);

struct GraphSource {
    graph: Graph,
    weights: Arc<WeightStore>,
}

impl SelectedGraph {
    pub fn new(graph: Graph, weights: Arc<WeightStore>) -> Self {
        Self(Arc::new(GraphSource { graph, weights }))
    }

    pub fn weights(&self) -> &Arc<WeightStore> {
        &self.0.weights
    }
}

impl std::ops::Deref for SelectedGraph {
    type Target = Graph;

    fn deref(&self) -> &Graph {
        &self.0.graph
    }
}

struct GraphRebindContext {
    source: Weak<GraphSource>,
    node: NodeId,
    inputs: Vec<Option<ValueId>>,
    input_dtypes: Vec<DataType>,
    resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    artifacts: ArtifactScope,
    opset: u64,
    constant_inputs: Vec<bool>,
    constant_shapes: Vec<Option<Vec<usize>>>,
}
impl GraphRebindContext {
    fn new(
        request: &SelectedGraphRequest<'_>,
        artifacts: ArtifactScope,
        spec: &KernelCompilation<'_>,
        constants: &[Option<KernelConstantInput<'_>>],
    ) -> Self {
        Self {
            source: Arc::downgrade(&request.source.0),
            node: spec.node_id,
            inputs: request.inputs.to_vec(),
            input_dtypes: spec.input_dtypes.to_vec(),
            resources: request.execution_resources.cloned(),
            artifacts,
            opset: spec.opset,
            constant_inputs: spec.constant_inputs.to_vec(),
            constant_shapes: constants
                .iter()
                .map(|value| value.as_ref().map(|value| value.shape.to_vec()))
                .collect(),
        }
    }
    fn matches(&self, other: &Self) -> bool {
        self.source.strong_count() > 0
            && Weak::ptr_eq(&self.source, &other.source)
            && self.node == other.node
            && self.inputs == other.inputs
            && self.input_dtypes == other.input_dtypes
            && self.artifacts == other.artifacts
            && self.opset == other.opset
            && self.constant_inputs == other.constant_inputs
            && self.constant_shapes == other.constant_shapes
            && match (&self.resources, &other.resources) {
                (None, None) => true,
                (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                _ => false,
            }
    }
}

/// A compiled kernel paired with its exact graph rebind context, if supported.
pub struct CompiledKernel {
    kernel: Box<dyn Kernel>,
    graph_rebind: Option<Box<GraphRebindContext>>,
}

impl CompiledKernel {
    /// Wrap an already owned kernel without claiming that it can be rebound.
    pub fn from_kernel(kernel: Box<dyn Kernel>) -> Self {
        Self {
            kernel,
            graph_rebind: None,
        }
    }

    #[inline]
    pub fn as_kernel(&self) -> &dyn Kernel {
        self.kernel.as_ref()
    }

    pub fn as_kernel_mut(&mut self) -> &mut dyn Kernel {
        self.kernel.as_mut()
    }

    pub fn can_rebind(
        &self,
        prepared: &PreparedKernelCompilation<'_>,
        old: &[Vec<usize>],
        new: &[Vec<usize>],
    ) -> Result<bool> {
        let _active_build = prepared.artifacts.active_build_guard()?;
        Ok(self
            .graph_rebind
            .as_ref()
            .zip(prepared.graph_context.as_ref())
            .is_some_and(|(previous, context)| previous.matches(context))
            && self.kernel.check_input_shape_rebind(old, new).is_ok())
    }
}

pub struct KernelCompilation<'a> {
    pub node_id: NodeId,
    pub node: &'a Node,
    pub input_shapes: &'a [Vec<usize>],
    pub input_dtypes: &'a [DataType],
    pub constant_inputs: &'a [bool],
    pub constant_values: &'a [Option<KernelConstantInput<'a>>],
    pub opset: u64,
    pub shape_facts: KernelShapeFacts,
    pub graph_request: Option<SelectedGraphRequest<'a>>,
}

/// Native graph compilation inputs without a provider artifact scope. The
/// prepared compilation binds these inputs to its own selected runtime.
pub struct SelectedGraphRequest<'a> {
    pub source: &'a SelectedGraph,
    pub execution_resources: Option<&'a Arc<nxrt_ep_api::resources::ExecutionResources>>,
    pub inputs: &'a [Option<ValueId>],
}

impl<'a> KernelCompilation<'a> {
    /// Resolve scope and rebind identity without borrowing the live transaction.
    /// Provider calls must recheck the authority after preparation.
    pub fn prepare(
        self,
        artifacts: &'a CompiledProviderArtifacts,
    ) -> Result<PreparedKernelCompilation<'a>> {
        drop(artifacts.active_build_guard()?);
        let (graph_context, graph_constants) = if let Some(request) = &self.graph_request {
            if !request
                .source
                .try_node(self.node_id)
                .is_some_and(|node| std::ptr::eq(node, self.node))
            {
                return Err(RuntimeError::Internal(format!(
                    "selected graph kernel node #{} does not belong to its immutable graph source; prepare the runtime node from the same graph as its initializer backing",
                    self.node_id.0
                )));
            }
            let constants = resolve_kernel_constant_inputs(
                request.source,
                request.source.weights(),
                request.inputs,
                self.input_shapes,
            )?;
            (
                Some(GraphRebindContext::new(
                    request,
                    artifacts.scope(),
                    &self,
                    &constants,
                )),
                Some(constants),
            )
        } else {
            (None, None)
        };
        Ok(PreparedKernelCompilation {
            spec: self,
            artifacts,
            graph_context,
            graph_constants,
        })
    }
}

pub struct PreparedKernelCompilation<'a> {
    spec: KernelCompilation<'a>,
    artifacts: &'a CompiledProviderArtifacts,
    graph_context: Option<GraphRebindContext>,
    graph_constants: Option<Vec<Option<KernelConstantInput<'a>>>>,
}

impl PreparedKernelCompilation<'_> {
    pub fn is_graph_kernel(&self) -> bool {
        self.graph_context.is_some()
    }

    /// Admit and prepare an unpublished kernel for the transaction's provider.
    /// Callers still own readiness publication, capture retirement and cache policy.
    pub fn compile(
        self,
        node_run_states: &NodeRunStateRegistry,
        shared_constant_state: Option<Arc<dyn Any + Send + Sync>>,
        load_time: Option<&ConstantState>,
        traffic_request: Option<u32>,
    ) -> Result<(CompiledKernel, Option<ConstantState>)> {
        let Self {
            spec,
            artifacts,
            graph_context,
            graph_constants,
        } = self;
        let _active_build = artifacts.active_build_guard()?;
        let KernelCompilation {
            node_id,
            node,
            input_shapes,
            input_dtypes,
            constant_inputs,
            constant_values,
            opset,
            shape_facts,
            graph_request,
        } = spec;
        let constant_values = graph_constants.as_deref().unwrap_or(constant_values);
        let ep = artifacts.execution_provider();
        // Verify the EP claims this op at these concrete shapes/layouts
        // before compiling — same gate the static path used at build.
        let shape_dims: Vec<Shape> = input_shapes
            .iter()
            .map(|s| s.iter().map(|&d| Dim::Static(d)).collect())
            .collect();
        let layouts = vec![TensorLayout::contiguous(); input_shapes.len()];
        if graph_request.is_none()
            && let KernelMatch::Unsupported { reason } =
                ep.supports_op(node, opset, &shape_dims, input_dtypes, &layouts)
        {
            return Err(unsupported_op(node, node_id, opset, ep.name(), reason));
        }
        let compiled = match graph_request {
            Some(request) => {
                let resolver =
                    crate::WeightStoreInitializerResolver(request.source.weights().as_ref());
                let scope = artifacts.scope();
                ep.get_graph_kernel(
                    GraphKernelRequest {
                        initializer_resolver: Some(&resolver),
                        execution_resources: request.execution_resources,
                        scope: nxrt_ep_api::GraphKernelScope::Executor {
                            provider: scope.provider(),
                            executor: scope.executor(),
                            generation: scope.generation(),
                        },
                        graph: request.source,
                        node,
                        inputs: request.inputs,
                    },
                    input_shapes,
                    opset,
                )
            }
            None => ep.get_kernel_for_executor(
                artifacts.scope().provider(),
                artifacts.scope().executor(),
                artifacts.scope().generation(),
                node,
                input_shapes,
                opset,
            ),
        };
        let mut kernel = match compiled {
            Ok(kernel) => kernel,
            Err(source @ EpError::NoEpForOp { .. }) if ep.device_type() == DeviceType::Cuda => {
                // This is reached only after admission, so a missing CUDA
                // handler is a creation failure, not a capability decline.
                return Err(RuntimeError::CudaKernelCreationFailed {
                    node: format_node_identity("graph", node_id, node),
                    op_type: node.op_type.clone(),
                    opset: opset.into(),
                    source,
                });
            }
            Err(EpError::NoEpForOp {
                domain,
                op_type,
                opset,
            }) => {
                // Opset-aware claims should make this unreachable. Preserve
                // the actionable diagnostic if an EP's claim drifts.
                return Err(unsupported_op(
                    node,
                    node_id,
                    opset,
                    ep.name(),
                    format!(
                        "no handler for {domain}::{op_type} at opset {opset} — add a claim+handler"
                    ),
                ));
            }
            Err(error) => return Err(error.into()),
        };
        kernel.configure_shape_facts(shape_facts);
        let mut binding_error = None;
        kernel.bind_node_run_state(&mut |initial| match node_run_states
            .bind(node_id, Arc::clone(&initial))
        {
            Ok(state) => state,
            Err(error) => {
                binding_error = Some(error);
                initial
            }
        })?;
        if let Some(error) = binding_error {
            return Err(error.into());
        }
        kernel.set_constant_inputs(constant_inputs);
        let mut adopted = if let Some(state) = shared_constant_state {
            kernel.adopt_shareable_constant_state(state)?
        } else {
            false
        };
        if !adopted
            && let Some(prepared) = load_time
            && prepared.constant_inputs == constant_inputs
        {
            adopted = kernel.adopt_shareable_constant_state(Arc::clone(&prepared.state))?;
        }
        if !adopted {
            kernel.prepare_constant_inputs(constant_values, ep)?;
        }
        if !adopted && let Some(request_id) = traffic_request {
            kernel.arm_block_quantized_moe_traffic(request_id)?;
        }
        let shared = kernel
            .shareable_constant_state()
            .map(|state| ConstantState {
                constant_inputs: constant_inputs.to_vec(),
                state,
            });
        let graph_rebind = graph_context
            .filter(|_| {
                kernel
                    .check_input_shape_rebind(input_shapes, input_shapes)
                    .is_ok()
            })
            .map(Box::new);
        Ok((
            CompiledKernel {
                kernel,
                graph_rebind,
            },
            shared,
        ))
    }
}

fn unsupported_op(
    node: &Node,
    node_id: NodeId,
    opset: u64,
    provider: impl Into<String>,
    reason: impl Into<String>,
) -> RuntimeError {
    UnsupportedOperator::new(node, node_id, opset, provider, reason).into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ArtifactBuildTransaction;

    #[test]
    fn graph_rebind_requires_the_same_owned_source_node_and_generation() {
        let provider = nxrt_tensor::host_allocator();
        let mut transaction = ArtifactBuildTransaction::begin(Arc::clone(&provider)).unwrap();
        let first = transaction.scope();
        transaction.rebind(provider).unwrap();
        let second = transaction.scope();
        assert_eq!(first.executor(), second.executor());
        assert_eq!(first.provider(), second.provider());
        assert_ne!(first.generation(), second.generation());
        let artifacts = transaction.prepare_runtime().unwrap();

        let mut graph = Graph::new();
        let first_node = graph.insert_node(Node::new(NodeId(0), "Relu", vec![], vec![]));
        let second_node = graph.insert_node(Node::new(NodeId(1), "Sigmoid", vec![], vec![]));
        let source = SelectedGraph::new(graph, Arc::new(WeightStore::new()));
        let other_source = SelectedGraph::new(source.clone(), Arc::clone(source.weights()));
        let request = |source| SelectedGraphRequest {
            source,
            execution_resources: None,
            inputs: &[],
        };
        let spec = |node_id| KernelCompilation {
            node_id,
            node: source.node(node_id),
            input_shapes: &[],
            input_dtypes: &[],
            constant_inputs: &[],
            constant_values: &[],
            opset: 17,
            shape_facts: Default::default(),
            graph_request: None,
        };
        let context =
            |scope, node| GraphRebindContext::new(&request(&source), scope, &spec(node), &[]);
        let old = context(first, first_node);
        assert!(old.matches(&context(first, first_node)));
        assert!(!old.matches(&context(first, second_node)));
        assert!(!old.matches(&context(second, first_node)));
        let err = match (KernelCompilation {
            graph_request: Some(request(&other_source)),
            ..spec(first_node)
        })
        .prepare(&artifacts)
        {
            Ok(_) => panic!("a node from a different graph cannot compile in this source"),
            Err(error) => error,
        };
        assert!(err.to_string().contains("immutable graph source"), "{err}");
    }
}
