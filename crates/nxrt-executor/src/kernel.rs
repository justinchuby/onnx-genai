//! Concrete selected-provider kernels and their immutable preparation.
//!
//! Session decides where to place nodes and when to retire captures. This layer
//! admits, compiles, and owns one concrete kernel against the selected artifact scope.

use std::any::Any;
use std::sync::Arc;

use nxrt_ep_api::{
    EpError, ExecutionProvider, GraphKernelRequest, Kernel, KernelConstantInput, KernelMatch,
    KernelShapeFacts,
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

// Identity metadata is valid only within this cache's fixed Session graph and
// WeightStore lifetime, just like exact KernelKey hits. These addresses are not
// owners, source certificates, or funding proofs. Resources retain their Arc.
#[derive(PartialEq, Eq)]
struct RebindConstant {
    dtype: DataType,
    shape: Vec<usize>,
    address: usize,
    bytes: usize,
}
pub struct GraphRebindContext {
    graph: usize,
    inputs: Vec<Option<ValueId>>,
    input_dtypes: Vec<DataType>,
    resolver_present: bool,
    scope: nxrt_ep_api::GraphKernelScope,
    resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    artifacts: ArtifactScope,
    provider: usize,
    opset: u64,
    constant_inputs: Vec<bool>,
    constants: Vec<Option<RebindConstant>>,
}
impl GraphRebindContext {
    pub fn new(
        request: &nxrt_ep_api::GraphKernelRequest<'_>,
        artifacts: ArtifactScope,
        provider: &dyn ExecutionProvider,
        opset: u64,
        input_dtypes: &[DataType],
        constant_inputs: &[bool],
        constants: &[Option<KernelConstantInput<'_>>],
    ) -> Self {
        Self {
            graph: request.graph as *const Graph as usize,
            inputs: request.inputs.to_vec(),
            input_dtypes: input_dtypes.to_vec(),
            resolver_present: request.initializer_resolver.is_some(),
            scope: request.scope,
            resources: request.execution_resources.cloned(),
            artifacts,
            provider: provider as *const dyn ExecutionProvider as *const () as usize,
            opset,
            constant_inputs: constant_inputs.to_vec(),
            constants: constants
                .iter()
                .map(|value| {
                    value.as_ref().map(|value| RebindConstant {
                        dtype: value.dtype,
                        shape: value.shape.to_vec(),
                        address: value.bytes.as_ptr() as usize,
                        bytes: value.bytes.len(),
                    })
                })
                .collect(),
        }
    }
    pub fn matches(&self, other: &Self) -> bool {
        self.graph == other.graph
            && self.inputs == other.inputs
            && self.input_dtypes == other.input_dtypes
            && self.resolver_present == other.resolver_present
            && self.scope == other.scope
            && self.artifacts == other.artifacts
            && self.provider == other.provider
            && self.opset == other.opset
            && self.constant_inputs == other.constant_inputs
            && self.constants == other.constants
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
    pub initializer_resolver: Option<&'a dyn nxrt_ir::graph_rewrite::InitializerResolver>,
    pub execution_resources: Option<&'a Arc<nxrt_ep_api::resources::ExecutionResources>>,
    pub graph: &'a Graph,
    pub node: &'a Node,
    pub inputs: &'a [Option<ValueId>],
}

impl<'a> KernelCompilation<'a> {
    /// Resolve scope and rebind identity without borrowing the live transaction.
    /// Provider calls must recheck the authority after preparation.
    pub fn prepare(
        mut self,
        artifacts: &'a CompiledProviderArtifacts,
    ) -> Result<PreparedKernelCompilation<'a>> {
        drop(artifacts.active_build_guard()?);
        let scope = artifacts.scope();
        let request = self.graph_request.take().map(|request| GraphKernelRequest {
            initializer_resolver: request.initializer_resolver,
            execution_resources: request.execution_resources,
            scope: nxrt_ep_api::GraphKernelScope::Executor {
                provider: scope.provider(),
                executor: scope.executor(),
                generation: scope.generation(),
            },
            graph: request.graph,
            node: request.node,
            inputs: request.inputs,
        });
        let graph_context = request.as_ref().map(|request| {
            GraphRebindContext::new(
                request,
                scope,
                artifacts.execution_provider(),
                self.opset,
                self.input_dtypes,
                self.constant_inputs,
                self.constant_values,
            )
        });
        Ok(PreparedKernelCompilation {
            spec: self,
            artifacts,
            request,
            graph_context,
        })
    }
}

pub struct PreparedKernelCompilation<'a> {
    spec: KernelCompilation<'a>,
    artifacts: &'a CompiledProviderArtifacts,
    request: Option<GraphKernelRequest<'a>>,
    graph_context: Option<GraphRebindContext>,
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
            request,
            graph_context,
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
            ..
        } = spec;
        let ep = artifacts.execution_provider();
        // Verify the EP claims this op at these concrete shapes/layouts
        // before compiling — same gate the static path used at build.
        let shape_dims: Vec<Shape> = input_shapes
            .iter()
            .map(|s| s.iter().map(|&d| Dim::Static(d)).collect())
            .collect();
        let layouts = vec![TensorLayout::contiguous(); input_shapes.len()];
        if request.is_none()
            && let KernelMatch::Unsupported { reason } =
                ep.supports_op(node, opset, &shape_dims, input_dtypes, &layouts)
        {
            return Err(unsupported_op(node, node_id, opset, ep.name(), reason));
        }
        let compiled = match request {
            Some(request) => ep.get_graph_kernel(request, input_shapes, opset),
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
