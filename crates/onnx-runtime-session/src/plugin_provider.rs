use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use onnx_runtime_ep_api::abi::{
    NativePluginProfile, NativePluginSpec, PluginLibrary, PluginOutputDisposition,
    PreparedDeviceInvocation, shared_tensor::PluginSharedTensorAllocator,
};
use onnx_runtime_ep_api::{
    CaptureRegionShapeStatus, DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence,
    KernelMatch, StructuralCaptureDecline, abi::PluginCompiledKernel, abi::PluginExecutionPlan,
};
use onnx_runtime_ir::{
    Attribute, DataType, DeviceId, DeviceType, Graph, Node, NodeId, Shape, TensorLayout,
};

use onnx_runtime_ir::graph_rewrite::{OptimizationPass, OptimizerError, PassContext};
use onnx_runtime_tracer::{Args, annotate_current_span_with};

/// Synthetic op type used after a plugin EP compiles and replaces a claimed subgraph.
pub(crate) const PLUGIN_FUSED_OP: &str = "NativePluginFused";

/// Our own domain, not `com.microsoft`.
///
/// This operator is invented here -- it stands for "a subgraph some plugin
/// claimed" and has no meaning outside this runtime. Putting it in Microsoft's
/// namespace would assert a specification that does not exist, and would
/// collide the moment they define something by this name.
pub(crate) const PLUGIN_FUSED_DOMAIN: &str = onnx_runtime_ir::RUNTIME_DOMAIN;
const FUSION_ID_ATTR: &str = "native_plugin_fusion_id";

#[derive(Clone, Debug)]
enum EpContextOverride {
    DumpTo(std::path::PathBuf),
    SuppressDump,
}

/// A native execution provider that dispatches plugin-claimed fused subgraphs
/// through the Native plugin bridge with the placement policy of its spec.
pub struct PluginExecutionProvider {
    cpu: Arc<dyn ExecutionProvider>,
    identity: Arc<PluginIdentity>,
    function_matcher: std::sync::OnceLock<Option<PluginFunctionMatcher>>,
    fusion_min_net_score: i64,
    ep_context_override: Option<EpContextOverride>,
}

struct PluginFunctionMatcher {
    callback: onnx_runtime_ep_api::abi::RetainModelFunction,
    _library: PluginLibrary,
}

impl PluginFunctionMatcher {
    fn load(library: &PluginLibrary) -> Option<Self> {
        // SAFETY: this matcher retains the configured plugin image and calls
        // the function only with a live encoded FunctionProto.
        let callback = unsafe { library.retain_model_function()? };
        Some(Self {
            callback,
            _library: library.clone(),
        })
    }

    fn retains(&self, function: &onnx_runtime_ir::onnx::FunctionProto, opset: u64) -> bool {
        self.classify(function, opset) != 0
    }

    fn classify(&self, function: &onnx_runtime_ir::onnx::FunctionProto, opset: u64) -> u8 {
        use prost::Message as _;
        const MAX_DECLARATION_BYTES: usize = 16 * 1024;
        if function.encoded_len() > MAX_DECLARATION_BYTES {
            return 0;
        }
        let bytes = function.encode_to_vec();
        // SAFETY: the configured plugin stays loaded and the encoded bytes
        // remain valid for the synchronous optional callback.
        unsafe { (self.callback)(bytes.as_ptr(), bytes.len(), opset) }
    }
}

struct PluginIdentity {
    spec: NativePluginSpec,
    image: OnceLock<PluginLibrary>,
}

impl PluginIdentity {
    fn library(&self) -> onnx_runtime_ep_api::Result<&PluginLibrary> {
        if let Some(library) = self.image.get() {
            return Ok(library);
        }
        // SAFETY: only explicitly configured trusted plugin images reach a provider.
        let library = unsafe { PluginLibrary::open_native(&self.spec) }?;
        // Concurrent callers use whichever loaded image this provider pins
        // first, including when a package update replaces the path on disk.
        Ok(self.image.get_or_init(|| library))
    }

    fn function_matcher(&self) -> Option<PluginFunctionMatcher> {
        self.library().ok().and_then(PluginFunctionMatcher::load)
    }
}
// A node retains only its actual kernel/runtime/image and a private identity,
// never the enclosing provider. Separate graphs cannot overwrite this owner.
struct PluginArtifact {
    kernel: PluginCompiledKernel,
    provider: Arc<PluginIdentity>,
    shape_graph: Arc<Graph>,
}

/// Immutable execution authority for a one-input, one-output trusted Device session.
pub struct ExternalDeviceInvocation {
    kernel: PluginCompiledKernel,
}

impl ExternalDeviceInvocation {
    /// Acquire the input and synchronously read the completed output to Host.
    ///
    /// # Safety
    /// The producer and caller must uphold the contract of [`Self::run`].
    pub unsafe fn run_to_host(
        &self,
        producer: impl FnMut(usize) -> onnx_runtime_ep_api::Result<usize> + 'static,
    ) -> crate::Result<Vec<u8>> {
        Ok(unsafe { self.kernel.execute_external_to_host(Box::new(producer)) }?)
    }

    /// Acquire the input on the invocation stream and return its completed resident output.
    /// Call without holding a Session mutex or another lock the producer may reenter.
    ///
    /// # Safety
    /// The producer must order all writes on the supplied native stream and return
    /// a correctly typed and aligned, immutable, nonaliasing view matching the
    /// named input. The callback must own the backing and deleter code image
    /// through retirement, including when acquisition returns an error.
    pub unsafe fn run(
        &self,
        producer: impl FnMut(usize) -> onnx_runtime_ep_api::Result<usize> + 'static,
    ) -> crate::Result<onnx_runtime_ep_api::abi::PluginDeviceTensor> {
        Ok(unsafe { self.kernel.execute_external_to_device(Box::new(producer)) }?)
    }
}

/// Read-only source graph retained by an actual compiled plugin partition.
///
/// Used for metadata replay and partition diagnostics. This is bound to the
/// native runtime artifact, never a model-supplied executable Graph attribute.
/// Returns `None` for ordinary nodes and uncompiled model-authored nodes.
pub fn plugin_shape_graph(node: &Node) -> Option<&Graph> {
    Some(
        node.runtime_artifact::<PluginArtifact>()?
            .shape_graph
            .as_ref(),
    )
}

/// Check a Host write-range declaration on this compiled partition.
pub fn plugin_supports_host_alias(
    node: &Node,
    input: &str,
    output: &str,
    slot: &str,
    axis: u32,
    rows: u32,
) -> bool {
    node.runtime_artifact::<PluginArtifact>()
        .is_some_and(|artifact| {
            artifact
                .kernel
                .supports_host_alias(input, output, slot, axis, rows)
        })
}

/// Query the distinct compact verification contract on an actual compiled plan.
pub fn plugin_host_kv_tail_rows(
    node: &Node,
    input: &str,
    output: &str,
    positions: &str,
) -> Option<u32> {
    node.runtime_artifact::<PluginArtifact>()?
        .kernel
        .host_kv_tail_rows(input, output, positions)
}

/// Query the original-retained-history contract on an actual caller-sized plan.
pub fn plugin_host_retained_kv_tail_rows(
    node: &Node,
    input: &str,
    output: &str,
    positions: &str,
) -> Option<u32> {
    node.runtime_artifact::<PluginArtifact>()?
        .kernel
        .host_retained_kv_tail_rows(input, output, positions)
}

#[cfg(feature = "staged-kv-tail-test-probe")]
pub fn plugin_uses_kernel_sized_outputs_for_test(node: &Node) -> Option<bool> {
    Some(
        node.runtime_artifact::<PluginArtifact>()?
            .kernel
            .uses_kernel_sized_outputs_for_test(),
    )
}

#[cfg(feature = "staged-kv-tail-test-probe")]
#[doc(hidden)]
pub fn plugin_staged_caller_sized_kv_tail_rows_for_test(
    node: &Node,
    input: &str,
    output: &str,
    positions: &str,
) -> Option<u32> {
    node.runtime_artifact::<PluginArtifact>()?
        .kernel
        .staged_caller_sized_kv_tail_rows_for_test(input, output, positions)
}

fn require_provider_identity(
    actual: &Arc<PluginIdentity>,
    expected: &Arc<PluginIdentity>,
) -> onnx_runtime_ep_api::Result<()> {
    if !Arc::ptr_eq(actual, expected) {
        return Err(EpError::KernelFailed("plugin runtime artifact belongs to a different provider instance; preserve its actual compiled provider when cloning a runtime graph".into()));
    }
    Ok(())
}
fn artifact_kernel(
    node: &Node,
    provider: &Arc<PluginIdentity>,
) -> onnx_runtime_ep_api::Result<PluginCompiledKernel> {
    Ok(artifact_for_provider(node, provider)?.kernel.clone())
}

fn artifact_for_provider<'a>(
    node: &'a Node,
    provider: &Arc<PluginIdentity>,
) -> onnx_runtime_ep_api::Result<&'a PluginArtifact> {
    let artifact = node.runtime_artifact::<PluginArtifact>().ok_or_else(|| EpError::KernelFailed("plugin fused node has no actual native runtime artifact; model-supplied fusion attributes cannot select a compiled kernel".into()))?;
    require_provider_identity(&artifact.provider, provider)?;
    Ok(artifact)
}

impl PluginExecutionProvider {
    fn allows_cpu_fallback(&self) -> bool {
        self.identity.spec.profile().allows_cpu_fallback()
    }

    /// Prepare an independent invocation for the named input of this provider's
    /// trusted Device session. Release the Session lock before running the plan.
    pub fn prepare_external_device_invocation(
        &self,
        session: &crate::InferenceSession,
        input: &str,
    ) -> crate::Result<ExternalDeviceInvocation> {
        if !session.inputs().iter().any(|meta| meta.name == input) {
            return Err(crate::SessionError::InputNotFound { name: input.into() });
        }
        let artifact = self.resident_partition_artifact(session)?;
        artifact.kernel.require_external_device_invocation()?;
        Ok(ExternalDeviceInvocation {
            kernel: artifact.kernel.clone(),
        })
    }

    /// Bind this Session's complete strict Device partition to a fixed output
    /// policy. `dispositions` follows `session.outputs()`; the prepared handle
    /// accepts inputs in `session.inputs()` order and does not borrow the Session.
    ///
    /// Invoking the handle does not publish logical state. Preserve prior
    /// resident bindings until the enclosing state transaction commits.
    pub fn prepare_resident_invocation(
        &self,
        session: &crate::InferenceSession,
        dispositions: &[PluginOutputDisposition],
    ) -> onnx_runtime_ep_api::Result<PreparedDeviceInvocation> {
        let artifact = self.resident_partition_artifact(session)?;
        let compiled = &artifact.shape_graph;
        let names_match = |values: &[onnx_runtime_ir::ValueId], ports: &[crate::IoMeta]| {
            values
                .iter()
                .map(|&value| compiled.value(value).name.as_deref())
                .eq(ports.iter().map(|port| Some(port.name.as_str())))
        };
        if !names_match(compiled.inputs(), session.inputs())
            || !names_match(compiled.outputs(), session.outputs())
        {
            return Err(EpError::KernelFailed(
                "resident invocation requires Session ports in compiled partition order; rebuild the Session without remapping the compiled boundary".into(),
            ));
        }
        artifact.kernel.prepare_device_invocation(dispositions)
    }

    fn resident_partition_artifact<'a>(
        &self,
        session: &'a crate::InferenceSession,
    ) -> onnx_runtime_ep_api::Result<&'a PluginArtifact> {
        let error = |message: &str| EpError::KernelFailed(message.into());
        if matches!(self.identity.spec.profile(), NativePluginProfile::Host(_)) {
            return Err(error(
                "resident partition execution requires an explicitly trusted Device plugin",
            ));
        }
        let graph = session.graph();
        let mut nodes = graph.nodes().values();
        let node = nodes.next().filter(|node| is_plugin_fused(node)).ok_or_else(|| {
            error("resident partition execution requires a session lowered to one complete plugin partition")
        })?;
        if nodes.next().is_some()
            || !node
                .inputs()
                .iter()
                .copied()
                .eq(graph.inputs().iter().copied().map(Some))
            || !node
                .outputs()
                .iter()
                .copied()
                .eq(graph.outputs().iter().copied().map(Some))
        {
            return Err(error(
                "resident partition boundary does not match the complete session input/output order; compile a standalone partition with matching ports",
            ));
        }
        artifact_for_provider(node, &self.identity)
    }

    /// Bind a cold plugin spec to the CPU provider used for Host staging and,
    /// where the profile permits it, CPU fallback. The image is loaded lazily.
    pub fn new(
        spec: impl Into<NativePluginSpec>,
        cpu: Arc<dyn ExecutionProvider>,
    ) -> onnx_runtime_ep_api::Result<Self> {
        if cpu.device_type() != DeviceType::Cpu {
            return Err(EpError::KernelFailed(format!(
                "plugin CPU fallback '{}' is bound to {:?}; pass an initialized CPU provider with this session's resources",
                cpu.name(),
                cpu.device_id()
            )));
        }
        Ok(Self {
            cpu,
            identity: Arc::new(PluginIdentity {
                spec: spec.into(),
                image: OnceLock::new(),
            }),
            function_matcher: std::sync::OnceLock::new(),
            fusion_min_net_score: 0,
            ep_context_override: None,
        })
    }

    /// Override the minimum estimated net fusion score required before a
    /// plugin claim is accepted when CPU fallback is allowed (default `0`).
    #[must_use]
    pub fn with_fusion_min_net_score(mut self, min_net_score: i64) -> Self {
        self.fusion_min_net_score = min_net_score;
        self
    }

    /// Return this provider's immutable plugin configuration.
    pub fn spec(&self) -> &NativePluginSpec {
        &self.identity.spec
    }

    /// Return the lazily opened plugin image for compatibility queries.
    pub fn library(&self) -> onnx_runtime_ep_api::Result<&PluginLibrary> {
        self.identity.library()
    }

    /// Clone this provider configured to dump an `EPContext` model to `ctx_path`
    /// while preserving the exact `Arc<PluginIdentity>` for resident invocation.
    pub fn with_ep_context_cache_target(
        &self,
        ctx_path: &std::path::Path,
    ) -> onnx_runtime_ep_api::Result<Self> {
        let _ = self
            .identity
            .spec
            .with_ep_context_options(true, Some(ctx_path))?;
        Ok(Self {
            cpu: self.cpu.clone(),
            identity: self.identity.clone(),
            function_matcher: std::sync::OnceLock::new(),
            fusion_min_net_score: self.fusion_min_net_score,
            ep_context_override: Some(EpContextOverride::DumpTo(ctx_path.to_path_buf())),
        })
    }

    /// Clone this provider with `ep.context_enable` and `ep.context_file_path`
    /// cleared while preserving `Arc<PluginIdentity>` so reloading a cached
    /// `*_ctx.onnx` never overwrites it or breaks resident invocation.
    pub fn without_ep_context_dump(&self) -> onnx_runtime_ep_api::Result<Self> {
        let _ = self.identity.spec.with_ep_context_options(false, None)?;
        Ok(Self {
            cpu: self.cpu.clone(),
            identity: self.identity.clone(),
            function_matcher: std::sync::OnceLock::new(),
            fusion_min_net_score: self.fusion_min_net_score,
            ep_context_override: Some(EpContextOverride::SuppressDump),
        })
    }

    /// Discover the optional shared allocator attached to this provider's
    /// exact plugin image and registration.
    pub fn shared_tensor_allocator(
        &self,
    ) -> onnx_runtime_ep_api::Result<Option<Arc<PluginSharedTensorAllocator>>> {
        self.identity
            .library()?
            .shared_tensor_allocator(self.identity.spec.registration())
    }
}

/// Private ABI permutation, fixed once during compilation. The kernel owns its
/// independent plugin plan; compiling a body never replaces the enclosing plan.
struct TensorBodyKernel {
    kernel: PluginCompiledKernel,
    input_count: usize,
    input_order: Vec<usize>,
    output_order: Vec<usize>,
}
impl TensorBodyKernel {
    fn inputs<'a>(
        &self,
        inputs: &[onnx_runtime_ep_api::TensorView<'a>],
        outputs: usize,
    ) -> onnx_runtime_ep_api::Result<smallvec::SmallVec<[onnx_runtime_ep_api::TensorView<'a>; 8]>>
    {
        if inputs.len() != self.input_count || outputs != self.output_order.len() {
            return Err(EpError::KernelFailed(format!(
                "plugin tensor body expected {} input and {} output slots, got {} and {outputs}; preserve the compiled runtime boundary",
                self.input_count,
                self.output_order.len(),
                inputs.len()
            )));
        }
        Ok(self.input_order.iter().map(|&slot| inputs[slot]).collect())
    }
}
impl onnx_runtime_ep_api::Kernel for TensorBodyKernel {
    fn uses_workspace(&self) -> bool {
        self.kernel.uses_workspace()
    }

    fn execute(
        &self,
        inputs: &[onnx_runtime_ep_api::TensorView],
        outputs: &mut [onnx_runtime_ep_api::TensorMut],
    ) -> onnx_runtime_ep_api::Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }
    fn execute_in_context(
        &self,
        inputs: &[onnx_runtime_ep_api::TensorView],
        outputs: &mut [onnx_runtime_ep_api::TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> onnx_runtime_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        let inputs = self.inputs(inputs, outputs.len())?;
        let mut loans: Vec<_> = outputs.iter_mut().map(Some).collect();
        let mut ordered = Vec::with_capacity(self.output_order.len());
        for &slot in &self.output_order {
            let output = loans[slot].take().ok_or_else(|| {
                EpError::KernelFailed(
                    "plugin tensor body repeats an output loan; rebuild the compiled boundary"
                        .into(),
                )
            })?;
            let mut view = onnx_runtime_ep_api::TensorMut::new(
                output.data,
                output.dtype,
                output.shape,
                output.strides,
                output.device,
            )
            .with_byte_offset(output.byte_offset);
            if output.is_absent() {
                view = view.mark_absent();
            }
            ordered.push(view);
        }
        self.kernel.execute_in_context(
            &inputs,
            &mut ordered,
            kernel_execution_context.for_workspace(workspace),
        )
    }
    fn has_kernel_sized_outputs(&self) -> bool {
        self.kernel.has_kernel_sized_outputs()
    }
    fn execute_kernel_sized(
        &self,
        inputs: &[onnx_runtime_ep_api::TensorView],
        requested: &[bool],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> onnx_runtime_ep_api::Result<Vec<Option<onnx_runtime_ep_api::KernelSizedOutput>>> {
        let workspace = kernel_execution_context.workspace();

        let inputs = self.inputs(inputs, requested.len())?;
        let requested: smallvec::SmallVec<[_; 4]> = self
            .output_order
            .iter()
            .map(|&slot| requested[slot])
            .collect();
        let values = self.kernel.execute_kernel_sized(
            &inputs,
            &requested,
            kernel_execution_context.for_workspace(workspace),
        )?;
        if values.len() != self.output_order.len() {
            return Err(EpError::KernelFailed(
                "plugin tensor body changed its output arity; preserve the compiled claim outputs"
                    .into(),
            ));
        }
        let mut outputs: Vec<_> = std::iter::repeat_with(|| None)
            .take(self.output_order.len())
            .collect();
        for (value, &slot) in values.into_iter().zip(&self.output_order) {
            outputs[slot] = value;
        }
        Ok(outputs)
    }
}

impl ExecutionProvider for PluginExecutionProvider {
    fn weight_delivery(&self, node: &Node, opset: u64) -> onnx_runtime_ep_api::NodeWeightDelivery {
        if is_plugin_fused(node) {
            onnx_runtime_ep_api::NodeWeightDelivery::Resident
        } else {
            self.cpu.weight_delivery(node, opset)
        }
    }

    fn expert_bank_metadata(
        &self,
        graph: &Graph,
        node: &Node,
    ) -> onnx_runtime_ep_api::Result<Vec<onnx_runtime_ep_api::ExpertBankMetadata>> {
        if is_plugin_fused(node) {
            Ok(Vec::new())
        } else {
            self.cpu.expert_bank_metadata(graph, node)
        }
    }

    fn resource_domain(&self) -> Option<&onnx_runtime_ep_api::resources::ResourceDomain> {
        self.cpu.resource_domain()
    }

    fn workspace_preparation_context(&self) -> onnx_runtime_ep_api::WorkspaceContextReader {
        self.cpu.workspace_preparation_context()
    }

    fn prepare_static_constants(
        &self,
        node: &Node,
        opset: u64,
        constant_inputs: &[bool],
        constants: &[Option<onnx_runtime_ep_api::KernelConstantInput<'_>>],
    ) -> onnx_runtime_ep_api::Result<Option<Arc<dyn std::any::Any + Send + Sync>>> {
        self.cpu
            .prepare_static_constants(node, opset, constant_inputs, constants)
    }

    fn name(&self) -> &str {
        self.identity.spec.provider_name()
    }

    fn device_type(&self) -> DeviceType {
        self.identity.spec.device_type()
    }

    fn device_id(&self) -> DeviceId {
        // The executor binds host tensors here; the fused node separately
        // records the plugin's execution device.
        DeviceId::cpu()
    }

    fn initialize(&mut self, _config: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        if is_plugin_fused(op) || (op.op_type == "EPContext" && op.domain() == "com.microsoft") {
            return KernelMatch::Supported {
                workspace_planning: onnx_runtime_ep_api::WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous(); op.outputs().len()],
            };
        }
        if !self.allows_cpu_fallback() {
            return KernelMatch::unsupported(format!(
                "{} did not claim '{}' ({}); CPU fallback is disabled",
                self.name(),
                op.name,
                op.op_type
            ));
        }
        self.cpu
            .supports_op(op, opset, shapes, input_dtypes, layouts)
    }

    fn retains_model_function(
        &self,
        node: &Node,
        opset: u64,
        dtypes: &[DataType],
        function: &onnx_runtime_ir::onnx::FunctionProto,
        has_local_calls: bool,
    ) -> bool {
        (!has_local_calls
            && self
                .function_matcher
                .get_or_init(|| self.identity.function_matcher())
                .as_ref()
                .is_some_and(|matcher| {
                    node.attributes.is_empty() && matcher.retains(function, opset)
                }))
            || (self.allows_cpu_fallback()
                && self
                    .cpu
                    .retains_model_function(node, opset, dtypes, function, has_local_calls))
    }

    fn nested_graph_policy(&self) -> onnx_runtime_ep_api::NestedGraphPolicy {
        if self.allows_cpu_fallback() {
            self.cpu.nested_graph_policy()
        } else {
            onnx_runtime_ep_api::NestedGraphPolicy::PartitionIndependently
        }
    }

    fn claim_graph(&self, graph: &Graph) -> onnx_runtime_ep_api::Result<Vec<NodeId>> {
        use onnx_runtime_ep_api::Kernel;
        let mut claims = Vec::new();
        let mut seen = HashSet::new();
        if self.allows_cpu_fallback() {
            for id in self.cpu.claim_graph(graph)? {
                let node = graph.try_node(id).ok_or_else(|| EpError::KernelFailed(format!(
                    "plugin CPU fallback '{}' claimed missing graph node #{}; return only live nodes from this graph",
                    self.cpu.name(), id.0,
                )))?;
                if is_plugin_fused(node) || !seen.insert(id) {
                    return Err(EpError::KernelFailed(format!(
                        "plugin CPU fallback '{}' returned an overlapping or duplicate graph claim for node #{} '{}'; preserve plugin artifact ownership and claim each fallback node once",
                        self.cpu.name(),
                        id.0,
                        node.name,
                    )));
                }
                claims.push(id);
            }
        }
        for (id, node) in graph
            .nodes()
            .iter()
            .filter(|(_, node)| is_plugin_fused(node))
        {
            if artifact_kernel(node, &self.identity)?.has_kernel_sized_outputs() {
                claims.push(id);
            }
        }
        Ok(claims)
    }

    fn get_graph_kernel(
        &self,
        request: onnx_runtime_ep_api::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn onnx_runtime_ep_api::Kernel>> {
        if is_plugin_fused(request.node) || !self.allows_cpu_fallback() {
            return self.get_kernel(request.node, shapes, opset);
        }
        // Preserve the complete original graph, immutable resolver, resources,
        // positional boundary and executor scope. Leaf get_kernel loses the
        // capability needed by independently placed fallback expert bodies.
        self.cpu.get_graph_kernel(request, shapes, opset)
    }

    fn get_tensor_body_kernel(
        &self,
        request: onnx_runtime_ep_api::TensorBodyRequest<'_>,
    ) -> onnx_runtime_ep_api::Result<Box<dyn onnx_runtime_ep_api::Kernel>> {
        let graph = request.isolate()?;
        let (claim, kernel) = PluginExecutionPlan::compile_tensor_body(
            &graph,
            request.initializer_resolver,
            self.identity.library()?,
            self.identity.spec.registration(),
            self.identity.spec.device_label(),
            self.cpu.clone(),
        )?;
        if request.output_storage == onnx_runtime_ep_api::TensorBodyOutputStorage::KernelOwned
            && !onnx_runtime_ep_api::Kernel::has_kernel_sized_outputs(&kernel)
        {
            return Err(EpError::KernelFailed("plugin tensor body was compiled for caller-provided output storage; request CallerProvided instead of implicit owned-output allocation".into()));
        }
        let slots = |values: &[onnx_runtime_ir::ValueId],
                     boundary: &[onnx_runtime_ir::ValueId],
                     kind: &str| {
            values.iter().map(|value| boundary.iter().position(|slot| slot == value).ok_or_else(||
                EpError::KernelFailed(format!("plugin tensor body {kind} {value:?} is outside its runtime boundary; preserve complete claim boundaries"))
            )).collect::<onnx_runtime_ep_api::Result<Vec<_>>>()
        };
        let input_order = slots(&claim.input_values, request.inputs, "input")?;
        let output_order = slots(&claim.output_values, request.outputs, "output")?;
        if output_order.len() != request.outputs.len()
            || output_order.iter().copied().collect::<HashSet<_>>().len() != request.outputs.len()
        {
            return Err(EpError::KernelFailed("plugin tensor body does not produce each requested output exactly once; request outputs supported by the complete claim".into()));
        }
        Ok(Box::new(TensorBodyKernel {
            kernel,
            input_count: request.inputs.len(),
            input_order,
            output_order,
        }))
    }

    fn create_node_run_state(
        &self,
        op: &Node,
        opset: u64,
    ) -> onnx_runtime_ep_api::Result<Option<Box<dyn onnx_runtime_ep_api::NodeRunState>>> {
        if !is_plugin_fused(op) {
            return self.cpu.create_node_run_state(op, opset);
        }
        artifact_kernel(op, &self.identity)?.require_stateless_semantic_inventory()?;
        Ok(None)
    }
    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn onnx_runtime_ep_api::Kernel>> {
        if is_plugin_fused(op) {
            return Ok(Box::new(artifact_kernel(op, &self.identity)?));
        }
        if !self.allows_cpu_fallback() {
            return Err(EpError::KernelFailed(format!(
                "{} did not claim '{}' ({}); CPU fallback is disabled",
                self.name(),
                op.name,
                op.op_type
            )));
        }
        self.cpu.get_kernel(op, shapes, opset)
    }

    fn plan_capture_region(
        &self,
        node: &Node,
        shape_status: CaptureRegionShapeStatus,
    ) -> Option<StructuralCaptureDecline> {
        self.cpu.plan_capture_region(node, shape_status)
    }

    fn allocate(&self, size: usize, alignment: usize) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(size, alignment)
    }

    // Host fallback and plugin Compute scratch use the same CPU resource domain.
    // Forward the complete owner lifecycle, not just the raw allocator: the
    // default workspace adapter would bypass the CPU's funded execution pool.
    fn synchronous_host_workspace(
        &self,
    ) -> Option<&dyn onnx_runtime_ep_api::SynchronousHostWorkspace> {
        self.cpu.synchronous_host_workspace()
    }

    fn allocate_workspace(
        &self,
        capacity: onnx_runtime_ep_api::CapacityRange,
        alignment: usize,
        role: onnx_runtime_memory_api::MemoryRole,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceAllocation> {
        self.cpu.allocate_workspace(capacity, alignment, role)
    }

    fn replace_workspace(
        &self,
        old: &mut Option<onnx_runtime_ep_api::WorkspaceAllocation>,
        capacity: onnx_runtime_ep_api::CapacityRange,
        alignment: usize,
        role: onnx_runtime_memory_api::MemoryRole,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceAllocation> {
        self.cpu.replace_workspace(old, capacity, alignment, role)
    }

    fn deallocate_workspace(
        &self,
        workspace: onnx_runtime_ep_api::WorkspaceAllocation,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.deallocate_workspace(workspace)
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
        if buffer.is_borrowed() {
            return Ok(());
        }
        self.cpu.deallocate(buffer)
    }

    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.copy(src, dst, size)
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> onnx_runtime_ep_api::Result<Fence> {
        self.cpu.copy_async(src, dst, size)
    }

    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.sync()
    }

    fn requires_exclusive_graph_claim(&self) -> bool {
        !self.allows_cpu_fallback()
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn handles_ep_context_in_custom_passes(&self) -> bool {
        true
    }

    fn custom_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        // This wrapper has no separate preparation phase: it consumes each
        // fallback phase here exactly once, around its own device partition.
        let allow_cpu_fallback = self.allows_cpu_fallback();
        let mut passes = if allow_cpu_fallback {
            self.cpu.partition_preparation_passes()
        } else {
            Vec::new()
        };
        passes.push(Box::new(PluginFusionPass {
            identity: self.identity.clone(),
            cpu: self.cpu.clone(),
            function_matcher: self.identity.function_matcher(),
            min_net_score: self.fusion_min_net_score,
            ep_context_override: self.ep_context_override.clone(),
        }));
        if allow_cpu_fallback {
            passes.extend(self.cpu.custom_passes());
        }
        passes
    }
}

struct PluginFusionPass {
    cpu: Arc<dyn ExecutionProvider>,
    identity: Arc<PluginIdentity>,
    function_matcher: Option<PluginFunctionMatcher>,
    min_net_score: i64,
    ep_context_override: Option<EpContextOverride>,
}

#[derive(Clone, Debug)]
struct ClaimCostEstimate {
    node_count: usize,
    op_arity: usize,
    runtime_input_count: usize,
    boundary_bytes: Option<u64>,
    constant_foldable: bool,
    all_boundary_inputs_on_plugin: bool,
    fixed_overhead_score: i64,
    transfer_penalty_score: i64,
    benefit_score: i64,
    net_score: i64,
}

impl ClaimCostEstimate {
    fn empty() -> Self {
        Self {
            node_count: 0,
            op_arity: 0,
            runtime_input_count: 0,
            boundary_bytes: Some(0),
            constant_foldable: true,
            all_boundary_inputs_on_plugin: true,
            fixed_overhead_score: 0,
            transfer_penalty_score: 0,
            benefit_score: 0,
            net_score: i64::MIN,
        }
    }
}

#[derive(Clone, Debug)]
/// One claim's cost decision, for the trace.
///
/// Whether it was accepted and its position are not recorded: the two lists
/// are kept separate, and the audit groups claims by the shape of the decision
/// rather than reporting them positionally.
struct ClaimDecisionAudit {
    estimate: ClaimCostEstimate,
    reason: String,
}

struct PluginFusionCostModel {
    plugin_device: DeviceType,
}

impl PluginFusionCostModel {
    const NODE_SCORE: i64 = 1_000;
    const ARITY_SCORE: i64 = 125;
    const RUNTIME_INPUT_SCORE: i64 = 500;
    const UNKNOWN_BOUNDARY_SCORE: i64 = 1_500;
    const BOUNDARY_KIB_SCORE: i64 = 1;
    const FIXED_ABI_OVERHEAD_SCORE: i64 = 1_500;
    const NON_HOST_TRANSFER_PENALTY_PER_KIB: i64 = 4;

    fn estimate(
        &self,
        graph: &Graph,
        claim: &onnx_runtime_ep_api::abi::SubgraphClaim,
    ) -> ClaimCostEstimate {
        let node_count = claim.node_ids.len();
        let mut op_arity = 0usize;
        for &node_id in &claim.node_ids {
            let node = graph.node(node_id);
            op_arity += node.input_values().count();
            op_arity += node.outputs().len();
        }
        let runtime_input_count = claim
            .input_values
            .iter()
            .filter(|&&value_id| is_runtime_input(graph, value_id))
            .count();
        let constant_foldable = runtime_input_count == 0;
        let all_boundary_inputs_on_plugin = claim
            .input_values
            .iter()
            .filter(|&&value_id| is_runtime_input(graph, value_id))
            .all(|&value_id| {
                graph
                    .value(value_id)
                    .device
                    .is_some_and(|device| device.device_type == self.plugin_device)
            });
        let boundary_bytes = boundary_bytes(graph, claim);
        let boundary_kib = boundary_bytes.map(|bytes| bytes.div_ceil(1024) as i64);
        let byte_score = boundary_kib
            .map(|kib| kib * Self::BOUNDARY_KIB_SCORE)
            .unwrap_or(Self::UNKNOWN_BOUNDARY_SCORE);
        let benefit_score = node_count as i64 * Self::NODE_SCORE
            + op_arity as i64 * Self::ARITY_SCORE
            + runtime_input_count as i64 * Self::RUNTIME_INPUT_SCORE
            + byte_score;
        let transfer_penalty_score =
            if self.plugin_device.is_host_accessible() || all_boundary_inputs_on_plugin {
                0
            } else {
                boundary_kib
                    .map(|kib| kib * Self::NON_HOST_TRANSFER_PENALTY_PER_KIB)
                    .unwrap_or(Self::UNKNOWN_BOUNDARY_SCORE)
            };
        let fixed_overhead_score = Self::FIXED_ABI_OVERHEAD_SCORE;
        let net_score = benefit_score - fixed_overhead_score - transfer_penalty_score;
        ClaimCostEstimate {
            node_count,
            op_arity,
            runtime_input_count,
            boundary_bytes,
            constant_foldable,
            all_boundary_inputs_on_plugin,
            fixed_overhead_score,
            transfer_penalty_score,
            benefit_score,
            net_score,
        }
    }
}

fn model_function_catalog<'a>(graph: &'a Graph, inherited: &'a Graph) -> &'a Graph {
    if graph.model_functions.is_empty() {
        inherited
    } else {
        graph
    }
}

/// Zero means an ordinary node. A local function needs a matching classification
/// for both its original protobuf and the actual executable body.
fn verified_model_function(
    graph: &Graph,
    catalog: &Graph,
    node_id: NodeId,
    matcher: Option<&PluginFunctionMatcher>,
) -> Option<u8> {
    let node = graph.node(node_id);
    let key = onnx_runtime_ir::ModelFunctionKey::from_node(node);
    let Some(function) = catalog.model_functions.get(&key) else {
        return Some(0);
    };
    let matcher = matcher?;
    if !node.attributes.is_empty() {
        return None;
    }
    let opset = graph.effective_opset(node).unwrap_or(0);
    let classify = |declaration: &onnx_runtime_ir::onnx::FunctionProto| {
        let local =
            onnx_runtime_ir::function_has_local_calls(declaration, |domain, name, overload| {
                catalog
                    .model_functions
                    .contains_key(&onnx_runtime_ir::ModelFunctionKey::new(
                        domain, name, overload,
                    ))
            });
        if local {
            0
        } else {
            matcher.classify(declaration, opset)
        }
    };
    let declared = classify(&function.declaration);
    (declared != 0
        && onnx_runtime_loader::encode_model_function(function)
            .is_ok_and(|body| classify(&body) == declared))
    .then_some(declared)
}

fn verified_model_functions(
    graph: &Graph,
    inherited: &Graph,
    node_id: NodeId,
    matcher: Option<&PluginFunctionMatcher>,
) -> bool {
    let catalog = model_function_catalog(graph, inherited);
    verified_model_function(graph, catalog, node_id, matcher).is_some()
        && graph
            .subgraphs()
            .iter()
            .filter(|((id, _), _)| *id == node_id)
            .all(|(_, body)| {
                body.nodes()
                    .keys()
                    .all(|id| verified_model_functions(body, catalog, id, matcher))
            })
}

fn has_model_function_catalog(graph: &Graph) -> bool {
    !graph.model_functions.is_empty() || graph.subgraphs().values().any(has_model_function_catalog)
}

fn attach_model_function_specializations(
    graph: &Graph,
    inherited: &Graph,
    projection: &mut Graph,
    matcher: &PluginFunctionMatcher,
) {
    let catalog = model_function_catalog(graph, inherited);
    for id in graph.nodes().keys() {
        let tag = verified_model_function(graph, catalog, id, Some(matcher))
            .filter(|&tag| tag > 1)
            .and_then(std::num::NonZeroU8::new);
        projection
            .node_mut(id)
            .set_verified_function_specialization(tag);
    }
    for (key, body) in graph.subgraphs() {
        if let Some(target) = projection.subgraph_mut(key.0, &key.1) {
            attach_model_function_specializations(body, catalog, target, matcher);
        }
    }
}

impl OptimizationPass for PluginFusionPass {
    fn name(&self) -> &str {
        "plugin_ep_fusion"
    }

    fn run(
        &self,
        graph: &mut Graph,
        ctx: &PassContext,
    ) -> onnx_runtime_ir::graph_rewrite::Result<()> {
        // Validate existing lowered nodes without withholding any graph nodes
        // from GetCapability. The ABI bridge excludes reclaims of artifacts
        // before Compile, while independent new source claims still compile.
        for node in graph.nodes().values().filter(|node| is_plugin_fused(node)) {
            artifact_kernel(node, &self.identity)
                .map_err(|error| OptimizerError::Fusion(error.to_string()))?;
        }
        use onnx_runtime_ep_api::abi::PluginClaimRequirement;
        const MAX_EXCLUSIVE_MODEL_FUNCTION_EXPANSION_ROUNDS: usize = 8;
        let overridden_spec;
        let spec = match &self.ep_context_override {
            Some(EpContextOverride::DumpTo(path)) => {
                overridden_spec = self
                    .identity
                    .spec
                    .with_ep_context_options(true, Some(path))
                    .map_err(|error| OptimizerError::Fusion(error.to_string()))?;
                &overridden_spec
            }
            Some(EpContextOverride::SuppressDump) => {
                overridden_spec = self
                    .identity
                    .spec
                    .with_ep_context_options(false, None)
                    .map_err(|error| OptimizerError::Fusion(error.to_string()))?;
                &overridden_spec
            }
            None => &self.identity.spec,
        };
        let allow_cpu_fallback = spec.profile().allows_cpu_fallback();
        let staged_partitions = matches!(spec.profile(), NativePluginProfile::StagedDevice(_));
        let base_library = self
            .identity
            .library()
            .map_err(|error| OptimizerError::Fusion(error.to_string()))?;
        let overridden_library;
        let library = if self.ep_context_override.is_some() {
            overridden_library = base_library
                .clone()
                .with_session_config(spec.options().clone());
            &overridden_library
        } else {
            base_library
        };
        let cost_model = PluginFusionCostModel {
            plugin_device: spec.device_type(),
        };
        let min_net_score = self.min_net_score;

        let mut final_groups = Vec::new();
        let mut final_ep_context: Vec<(
            onnx_runtime_ep_api::abi::SubgraphClaim,
            onnx_runtime_ep_api::abi::PluginEpContextNode,
        )> = Vec::new();
        let mut final_compat_info: Option<String> = None;
        for round in 0..=MAX_EXCLUSIVE_MODEL_FUNCTION_EXPANSION_ROUNDS {
            let has_model_function_calls = crate::hetero::contains_model_function_calls(graph);
            let can_expand_declined_functions = !allow_cpu_fallback
                && round < MAX_EXCLUSIVE_MODEL_FUNCTION_EXPANSION_ROUNDS
                && has_model_function_calls;
            let requirement = if (allow_cpu_fallback
                && (staged_partitions || has_model_function_calls))
                || can_expand_declined_functions
            {
                PluginClaimRequirement::AllowNoNodes
            } else {
                PluginClaimRequirement::AtLeastOneNode
            };
            let projected;
            let plugin_graph = if let Some(matcher) = self.function_matcher.as_ref()
                && has_model_function_catalog(graph)
            {
                projected = {
                    let mut projection = graph.clone();
                    attach_model_function_specializations(graph, graph, &mut projection, matcher);
                    projection
                };
                &projected
            } else {
                &*graph
            };
            let (claims, plan) = if spec.profile().uses_symbolic_geometry() {
                // SAFETY: the unsafe strict spec constructor requires this contract.
                unsafe {
                    PluginExecutionPlan::compile_plan_with_explicit_device_extents_with_requirement(
                        plugin_graph,
                        ctx.initializer_resolver(),
                        library,
                        spec.registration(),
                        spec.device_label(),
                        self.cpu.clone(),
                        requirement,
                        ctx.model_path(),
                    )
                }
            } else {
                PluginExecutionPlan::compile_with_device_label_and_model_path(
                    plugin_graph,
                    ctx.initializer_resolver(),
                    library,
                    spec.registration(),
                    spec.device_label(),
                    self.cpu.clone(),
                    requirement,
                    ctx.model_path(),
                )
            }
            .map_err(|err| OptimizerError::Fusion(format!("{err}")))?;

            let mut groups = Vec::new();
            let mut staged_ep_context = Vec::new();
            let mut accepted = Vec::new();
            let mut declined = Vec::new();
            for (index, claim) in claims.iter().enumerate() {
                if claim.node_ids.is_empty() {
                    declined.push(ClaimDecisionAudit {
                        estimate: ClaimCostEstimate::empty(),
                        reason: "empty plugin claim".to_string(),
                    });
                    continue;
                }
                if claim.node_ids.iter().any(|&id| {
                    !verified_model_functions(graph, graph, id, self.function_matcher.as_ref())
                }) {
                    continue;
                }
                let estimate = cost_model.estimate(graph, claim);
                if allow_cpu_fallback && !staged_partitions && estimate.net_score < min_net_score {
                    declined.push(ClaimDecisionAudit {
                        estimate: estimate.clone(),
                        reason: format!(
                            "estimated net score {} is below configured plugin fusion min_net_score={}",
                            estimate.net_score, min_net_score
                        ),
                    });
                    continue;
                }
                let shape_graph = shape_graph_for_claim(graph, claim)?;
                let mut node = Node::new(
                    NodeId(0),
                    PLUGIN_FUSED_OP,
                    claim.input_values.iter().copied().map(Some).collect(),
                    claim.output_values.clone(),
                );
                let kernel = plan.kernel(index).ok_or_else(|| {
                    OptimizerError::Fusion(format!(
                        "plugin claim {index} has no actual compiled kernel"
                    ))
                })?;
                let device_index = kernel.registered_device_ordinal().unwrap_or(0);
                node.set_runtime_artifact(Arc::new(PluginArtifact {
                    kernel,
                    provider: self.identity.clone(),
                    shape_graph: Arc::new(shape_graph),
                }));
                node.set_domain(PLUGIN_FUSED_DOMAIN);
                node.name = format!("native_plugin_fused_{index}");
                node.attributes
                    .insert(FUSION_ID_ATTR.to_string(), Attribute::Int(index as i64));

                // Placed on the plugin's device, so a trace attributes this work to
                // the accelerator that did it. Left unset, the executor records no
                // device at all and the whole fused subgraph -- which is most of
                // the model -- shows up unattributed.
                //
                // Always set, including for a device label we do not recognise:
                // that resolves to `Custom(0)`, which says "some device we cannot
                // name" and is strictly more informative than silence. The kind
                // comes from package metadata, and the registered ordinal takes
                // precedence over the Host profile's default trace ordinal.
                node.device = Some(DeviceId::new(spec.device_type(), device_index));
                groups.push((claim.node_ids.clone(), node));
                if let Some(ctx_node) = plan.ep_context_nodes().get(index).and_then(Clone::clone) {
                    staged_ep_context.push((claim.clone(), ctx_node));
                }
                accepted.push(ClaimDecisionAudit {
                    estimate,
                    reason: if staged_partitions {
                        "explicit staged Device partition"
                    } else if allow_cpu_fallback {
                        "estimated net benefit meets threshold"
                    } else {
                        "exclusive plugin execution requested"
                    }
                    .to_string(),
                });
            }
            if !allow_cpu_fallback {
                let covered: HashSet<_> = groups
                    .iter()
                    .flat_map(|(ids, _)| ids.iter().copied())
                    .collect();
                if can_expand_declined_functions {
                    let declined_functions: Vec<NodeId> = graph
                        .nodes()
                        .iter()
                        .filter_map(|(id, node)| {
                            (!is_plugin_fused(node)
                                && !covered.contains(&id)
                                && graph.model_functions.contains_key(
                                    &onnx_runtime_ir::ModelFunctionKey::new(
                                        node.domain(),
                                        node.op_type.as_str(),
                                        node.overload.as_str(),
                                    ),
                                ))
                            .then_some(id)
                        })
                        .collect();
                    if !declined_functions.is_empty()
                        && crate::hetero::expand_model_function_nodes(
                            graph,
                            &declined_functions,
                            &onnx_runtime_loader::OnnxLoadLimits::default(),
                        )
                        .map_err(|err| OptimizerError::Fusion(err.to_string()))?
                    {
                        continue;
                    }
                }
                annotate_plugin_fusion_decisions(&accepted, &declined, min_net_score);
                // Optional and sequence values are owned by the native executor.
                // Their structural operators are never CPU EP fallback.
                if let Some((id, node)) = graph.nodes().iter().find(|(id, node)| {
                    !is_plugin_fused(node)
                        && !crate::executor::is_container_op(&node.op_type, node.domain())
                        && !covered.contains(id)
                }) {
                    return Err(OptimizerError::Fusion(format!(
                        "plugin {} did not claim node #{} '{}' ({}); CPU fallback is disabled",
                        spec.library().display(),
                        id.0,
                        node.name,
                        node.op_type
                    )));
                }
            } else {
                annotate_plugin_fusion_decisions(&accepted, &declined, min_net_score);
            }
            final_groups = groups;
            final_ep_context = staged_ep_context;
            final_compat_info = plan.compatibility_info().map(str::to_owned);
            break;
        }
        let groups = final_groups;
        if groups.is_empty() {
            return Ok(());
        }
        // Standard ORT EPContext dump contract: write `*_ctx.onnx` only after
        // placement accepts the claims, using only accepted partitions.
        if spec.options().get("ep.context_enable") == Some("1") && !final_ep_context.is_empty() {
            let write_res = write_plugin_ep_context_model(
                graph,
                &final_ep_context,
                spec.options().get("ep.context_file_path"),
                ctx.model_path(),
                ctx.initializer_resolver(),
                final_compat_info.as_deref(),
            );
            if let Err(err) = write_res {
                if matches!(self.ep_context_override, Some(EpContextOverride::DumpTo(_))) {
                    // Optional host-side disk cache export is best-effort: keep
                    // the compiled session runnable if the graph cannot be
                    // serialized (e.g. mixed opsets on surviving CPU nodes).
                    eprintln!(
                        "[onnx-genai-warning] optional EPContext disk cache write skipped: {err}"
                    );
                } else {
                    return Err(OptimizerError::Fusion(format!(
                        "write plugin EPContext model: {err}"
                    )));
                }
            }
        }
        let graph_outputs = graph.outputs().iter().copied().collect::<HashSet<_>>();
        // Declare the domain these fused nodes live in. While they were
        // (wrongly) in `com.microsoft` this was covered by the import the
        // contrib fusions already record; our own domain has no such
        // coincidence to rely on, and a graph carrying operators from a domain
        // it never imported is not self-consistent.
        graph.ensure_opset_import(PLUGIN_FUSED_DOMAIN, 1);
        graph.replace_node_groups(groups, &graph_outputs);
        Ok(())
    }
}

fn is_runtime_input(graph: &Graph, value_id: onnx_runtime_ir::ValueId) -> bool {
    !graph.initializers().contains_key(&value_id)
}

fn boundary_bytes(graph: &Graph, claim: &onnx_runtime_ep_api::abi::SubgraphClaim) -> Option<u64> {
    claim
        .input_values
        .iter()
        .filter(|&&value_id| is_runtime_input(graph, value_id))
        .chain(claim.output_values.iter())
        .try_fold(0u64, |total, &value_id| {
            let value = graph.value(value_id);
            if !graph.value_shape_is_known(value_id) || !graph.value_type_is_known(value_id) {
                return None;
            }
            let dims = onnx_runtime_ir::as_static_shape(value.shape())?;
            let elements = dims
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))?;
            let bytes = if matches!(value.dtype(), DataType::String | DataType::Undefined) {
                return None;
            } else {
                value.dtype().checked_storage_bytes(elements)?
            };
            total.checked_add(bytes as u64)
        })
}

/// Serialize a plugin-compiled `*_ctx.onnx` model using the `EPContext` nodes
/// emitted by `OrtEp::Compile` for accepted partitions.
fn write_plugin_ep_context_model(
    source_graph: &Graph,
    accepted_ep_context: &[(
        onnx_runtime_ep_api::abi::SubgraphClaim,
        onnx_runtime_ep_api::abi::PluginEpContextNode,
    )],
    explicit_path: Option<&str>,
    model_path: Option<&std::path::Path>,
    initializer_resolver: Option<&dyn onnx_runtime_ir::graph_rewrite::InitializerResolver>,
    compatibility_info: Option<&str>,
) -> std::result::Result<(), String> {
    let out_path = if let Some(path) = explicit_path.filter(|p| !p.is_empty()) {
        std::path::PathBuf::from(path)
    } else if let Some(orig) = model_path {
        let stem = orig.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        orig.with_file_name(format!("{stem}_ctx.onnx"))
    } else {
        std::path::PathBuf::from("model_ctx.onnx")
    };

    let mut ctx_graph = source_graph.clone();
    // Map each value name to its live ValueId in ctx_graph so the plugin's
    // EPContext node binds to the exact boundary values.
    let mut name_to_id = std::collections::HashMap::new();
    for (id, value) in ctx_graph.values().iter() {
        if let Some(name) = value.name.as_deref().filter(|n| !n.is_empty()) {
            name_to_id.insert(name.to_owned(), id);
        }
    }

    let mut has_ms_domain = false;
    let mut ctx_groups = Vec::new();
    for (claim, ctx_node) in accepted_ep_context {
        let non_init_inputs: Vec<onnx_runtime_ir::ValueId> = claim
            .input_values
            .iter()
            .copied()
            .filter(|id| !ctx_graph.is_constant_initializer(*id))
            .collect();
        let resolved_inputs: Vec<Option<onnx_runtime_ir::ValueId>> = if !ctx_node.inputs.is_empty()
            && ctx_node
                .inputs
                .iter()
                .all(|n| n.is_empty() || name_to_id.contains_key(n))
        {
            ctx_node
                .inputs
                .iter()
                .map(|n| {
                    if n.is_empty() {
                        None
                    } else {
                        name_to_id.get(n).copied()
                    }
                })
                .collect()
        } else {
            non_init_inputs.into_iter().map(Some).collect()
        };
        let resolved_outputs: Vec<onnx_runtime_ir::ValueId> = if !ctx_node.outputs.is_empty()
            && ctx_node.outputs.iter().all(|n| name_to_id.contains_key(n))
        {
            ctx_node
                .outputs
                .iter()
                .filter_map(|n| name_to_id.get(n).copied())
                .collect()
        } else {
            claim.output_values.clone()
        };

        let mut replacement = Node::new(
            NodeId(0),
            ctx_node.op_type.clone(),
            resolved_inputs,
            resolved_outputs,
        );
        replacement.set_domain(ctx_node.domain.clone());
        replacement.name = ctx_node.name.clone();
        for (k, v) in &ctx_node.attributes {
            replacement.attributes.insert(k.clone(), v.clone());
        }
        // Materialize the com.microsoft::EPContext schema default (`main_context = 1`)
        // when the plugin omitted it on a primary node, matching ORT Graph::Resolve.
        if ctx_node.domain == "com.microsoft" && ctx_node.op_type == "EPContext" {
            has_ms_domain = true;
            replacement
                .attributes
                .entry("main_context".to_string())
                .or_insert(Attribute::Int(1));
        } else if ctx_node.domain == "com.microsoft" {
            has_ms_domain = true;
        }
        ctx_groups.push((claim.node_ids.clone(), replacement));
    }
    let graph_outputs: HashSet<_> = ctx_graph.outputs().iter().copied().collect();
    if has_ms_domain {
        ctx_graph.ensure_opset_import("com.microsoft", 1);
    }
    ctx_graph.replace_node_groups(ctx_groups, &graph_outputs);

    // Prune initializers no longer consumed by any remaining node, explicit
    // output, or lexical capture of a surviving subgraph (weights inside
    // compiled partitions now live in the EPContext payload / sidecar bin).
    let mut used_values = HashSet::new();
    for node in ctx_graph.nodes().values() {
        used_values.extend(node.input_values());
    }
    for captured in ctx_graph.captured_inputs_by_node().values() {
        used_values.extend(captured.iter().copied());
    }
    used_values.extend(ctx_graph.outputs().iter().copied());
    let unused_inits: Vec<onnx_runtime_ir::ValueId> = ctx_graph
        .initializers()
        .keys()
        .copied()
        .filter(|id| !used_values.contains(id))
        .collect();
    for id in unused_inits {
        ctx_graph.remove_initializer(id);
    }
    // Materialize surviving external initializers (e.g., partial dumps with
    // retained CPU fallback nodes or captured subgraphs) so encode_model can
    // serialize them without a separate WeightStore.
    if let Some(resolver) = initializer_resolver {
        let external_inits: Vec<(onnx_runtime_ir::ValueId, onnx_runtime_ir::WeightRef)> = ctx_graph
            .initializers()
            .iter()
            .filter(|(_, w)| matches!(w, onnx_runtime_ir::WeightRef::External { .. }))
            .map(|(&id, w)| (id, w.clone()))
            .collect();
        for (id, weight) in external_inits {
            if let onnx_runtime_ir::WeightRef::External { dtype, dims, .. } = &weight
                && let Some(bytes) = resolver.retained_bytes(&weight)
            {
                let name = ctx_graph.value(id).name.clone();
                ctx_graph.set_initializer(
                    id,
                    onnx_runtime_ir::WeightRef::Inline(Arc::new(onnx_runtime_ir::TensorData {
                        name,
                        dtype: *dtype,
                        dims: dims.clone(),
                        data: bytes,
                        strings: Arc::new(Vec::new()),
                    })),
                );
            }
        }
    }

    let bytes = onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&ctx_graph))
        .map_err(|e| format!("encode EPContext model '{}': {e}", out_path.display()))?;
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
    }
    static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let unique_tmp = |target: &std::path::Path| -> std::path::PathBuf {
        let seq = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut os = target.as_os_str().to_os_string();
        os.push(format!(".tmp.{}.{seq}", std::process::id()));
        std::path::PathBuf::from(os)
    };
    // Publish `.compat` atomically BEFORE publishing `*_ctx.onnx` so any reader
    // that observes `*_ctx.onnx` sees its matching compatibility metadata.
    if let Some(compat) = compatibility_info.filter(|s| !s.is_empty()) {
        let compat_path = crate::epcontext_cache::compat_sidecar_path(&out_path);
        let compat_tmp = unique_tmp(&compat_path);
        if std::fs::write(&compat_tmp, compat.as_bytes()).is_ok()
            && std::fs::rename(&compat_tmp, &compat_path).is_err()
        {
            let _ = std::fs::remove_file(&compat_tmp);
        }
    }
    let tmp_path = unique_tmp(&out_path);
    std::fs::write(&tmp_path, bytes)
        .map_err(|e| format!("write temp '{}': {e}", tmp_path.display()))?;
    std::fs::rename(&tmp_path, &out_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "rename '{}' -> '{}': {e}",
            tmp_path.display(),
            out_path.display()
        )
    })?;
    Ok(())
}

fn annotate_plugin_fusion_decisions(
    accepted: &[ClaimDecisionAudit],
    declined: &[ClaimDecisionAudit],
    min_net_score: i64,
) {
    annotate_current_span_with(|| {
        let accepted_nodes: usize = accepted
            .iter()
            .map(|decision| decision.estimate.node_count)
            .sum();
        let declined_nodes: usize = declined
            .iter()
            .map(|decision| decision.estimate.node_count)
            .sum();
        Args::new()
            .with(
                "plugin_claims_total",
                (accepted.len() + declined.len()) as u64,
            )
            .with("plugin_claims_accepted", accepted.len() as u64)
            .with("plugin_claims_declined", declined.len() as u64)
            .with("plugin_claim_nodes_accepted", accepted_nodes as u64)
            .with("plugin_claim_nodes_declined", declined_nodes as u64)
            .with("plugin_fusion_min_net_score", min_net_score)
            .with("plugin_claims_declined_detail", decision_details(declined))
            .with("plugin_claims_accepted_detail", decision_details(accepted))
    });
}

/// Summarise declined claims for the trace.
///
/// Grouped rather than listed. A plugin that claims every constant in a model
/// declines them all for the same reason, and writing one line each made this
/// field 24 KB -- 11% of a whole trace -- to say one thing 96 times. The
/// grouping keeps the counts exact and shows one worked example per reason, so
/// the arithmetic is still checkable without the repetition.
fn decision_details(decisions: &[ClaimDecisionAudit]) -> String {
    if decisions.is_empty() {
        return String::new();
    }
    let mut groups: Vec<(String, usize, String)> = Vec::new();
    for decision in decisions {
        let estimate = &decision.estimate;
        // The shape of the decision, not its exact numbers: claims that differ
        // only in which constant they hold are one group.
        let key = format!(
            "nodes={},constant_foldable={},inputs_on_plugin={},net={}",
            estimate.node_count,
            estimate.constant_foldable,
            estimate.all_boundary_inputs_on_plugin,
            estimate.net_score,
        );
        if let Some(group) = groups.iter_mut().find(|(k, _, _)| *k == key) {
            group.1 += 1;
        } else {
            let example = format!(
                "arity={},runtime_inputs={},boundary_bytes={},benefit={},fixed_overhead={},transfer_penalty={},reason={}",
                estimate.op_arity,
                estimate.runtime_input_count,
                estimate
                    .boundary_bytes
                    .map(|bytes| bytes.to_string())
                    .unwrap_or_else(|| "unknown".to_string()),
                estimate.benefit_score,
                estimate.fixed_overhead_score,
                estimate.transfer_penalty_score,
                decision.reason,
            );
            groups.push((key, 1, example));
        }
    }
    groups
        .into_iter()
        .map(|(key, count, example)| format!("{count}x[{key},{example}]"))
        .collect::<Vec<_>>()
        .join("; ")
}

fn shape_graph_for_claim(
    graph: &Graph,
    claim: &onnx_runtime_ep_api::abi::SubgraphClaim,
) -> onnx_runtime_ir::graph_rewrite::Result<Graph> {
    let selected: HashSet<_> = claim.node_ids.iter().copied().collect();
    let mut shape_graph = graph.clone();
    shape_graph.set_inputs(claim.input_values.clone());
    shape_graph.set_outputs(claim.output_values.clone());
    let remove = shape_graph
        .nodes()
        .keys()
        .filter(|node| !selected.contains(node))
        .collect::<Vec<_>>();
    shape_graph.remove_nodes(&remove);
    let live_values = shape_graph.values().keys().collect::<HashSet<_>>();
    shape_graph.retain_initializers(|value, _| live_values.contains(value));
    shape_graph.topological_order().map_err(|err| {
        OptimizerError::Fusion(format!(
            "cannot build shape replay graph for plugin claim because it is not a DAG: {err}"
        ))
    })?;
    Ok(shape_graph)
}

/// Identify the native runtime's synthetic plugin-fused node.
///
/// Callers outside this module use this to avoid treating the shape-replay
/// subgraph metadata as executable host work.
pub fn is_plugin_fused_node(node: &Node) -> bool {
    node.domain() == PLUGIN_FUSED_DOMAIN && node.op_type == PLUGIN_FUSED_OP
}

fn is_plugin_fused(node: &Node) -> bool {
    is_plugin_fused_node(node)
}

#[cfg(test)]
mod domain_tests {
    use super::*;
    use crate::plugin_interop::HostPluginPlacement;
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    use crate::plugin_interop::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    };
    use onnx_runtime_ep_api::{EpId, abi::SubgraphClaim};
    use onnx_runtime_ir::{DataType, ValueId, static_shape};
    use std::path::PathBuf;

    #[test]
    fn model_attributes_and_foreign_provider_identity_cannot_authorize_a_kernel() {
        let create_identity = || {
            Arc::new(PluginIdentity {
                spec: NativePluginSpec::host(
                    "unused".into(),
                    None,
                    "fixture",
                    "cpu",
                    Default::default(),
                    HostPluginPlacement::AllowCpuFallback,
                )
                .unwrap(),
                image: OnceLock::new(),
            })
        };
        let provider = create_identity();
        let cloned_provider_identity = provider.clone();
        let other_provider = create_identity();
        assert!(require_provider_identity(&cloned_provider_identity, &provider).is_ok());
        assert!(require_provider_identity(&other_provider, &provider).is_err());
        let mut forged = Node::new(NodeId(0), PLUGIN_FUSED_OP, vec![], vec![]);
        forged.set_domain(PLUGIN_FUSED_DOMAIN);
        forged
            .attributes
            .insert(FUSION_ID_ATTR.into(), Attribute::Int(0));
        assert!(artifact_kernel(&forged, &provider).is_err());
        forged.set_runtime_artifact(Arc::new(17usize));
        assert!(
            artifact_kernel(&forged, &provider).is_err(),
            "wrong opaque implementation type is not authority"
        );
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn trusted_device_entry_point_compiles_only_complete_closed_regions() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dir = manifest
            .join("target")
            .join(format!("device-profile-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        let library = dir.join("fixture.so");
        assert!(
            std::process::Command::new("cc")
                .args(["-shared", "-fPIC", "-I"])
                .arg(manifest.join("../onnx-runtime-ort-sys/third_party/onnxruntime/include"))
                .arg(manifest.join("tests/fixtures/plugin_device_profile.c"))
                .arg("-o")
                .arg(&library)
                .status()
                .expect("compile fake ORT plugin")
                .success()
        );
        let cpu = Arc::new(
            onnx_runtime_ep_cpu::CpuExecutionProvider::with_resources_and_backend(
                onnx_runtime_ep_cpu::CpuMemoryResources::default(),
                onnx_runtime_ep_cpu::CpuBackend::Generic,
            ),
        );
        let cold_load = |provider: &PluginExecutionProvider| {
            let pass = provider
                .custom_passes()
                .into_iter()
                .find(|p| p.name() == "plugin_ep_fusion")
                .unwrap();
            pass.run(&mut Graph::new(), &PassContext::new())
                .unwrap_err()
                .to_string()
        };
        let host = PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                library.clone(),
                None,
                "fixture",
                "custom:42",
                Default::default(),
                crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            cpu.clone(),
        )
        .unwrap();
        assert!(cold_load(&host).contains("fixture reached Host CreateEp"));
        let trusted_spec = |registration| unsafe {
            StrictDevicePluginSpec::new(
                library.clone(),
                registration,
                "fixture",
                DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                PluginDeviceGeometry::Static,
            )
            .unwrap()
        };
        let device = PluginExecutionProvider::new(trusted_spec(None), cpu.clone()).unwrap();
        assert!(device.requires_exclusive_graph_claim());
        let error = cold_load(&device);
        assert!(
            error.contains("fixture reached Device CreateEp with its exact hardware"),
            "{error}"
        );

        let graph = |extent| {
            let mut graph = Graph::new();
            let x = graph.create_named_value("x", DataType::Float32, static_shape([extent]));
            let y = graph.create_named_value("y", DataType::Float32, static_shape([extent]));
            let z = graph.create_named_value("z", DataType::Float32, static_shape([extent]));
            graph.add_input(x);
            graph.add_output(z);
            graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
            graph.insert_node(Node::new(NodeId(1), "Relu", vec![Some(y)], vec![z]));
            graph
        };
        let image = unsafe {
            PluginLibrary::open(&library)
                .unwrap()
                .with_device_execution()
        }
        .with_empty_device_enumeration();
        let compile = |graph: &Graph, registration: &std::ffi::CStr| {
            PluginExecutionPlan::compile_with_device_label(
                graph,
                None,
                &image,
                Some(registration),
                "custom:42",
                cpu.clone(),
                onnx_runtime_ep_api::abi::PluginClaimRequirement::AtLeastOneNode,
            )
        };
        let valid = graph(2);
        let error = compile(&valid, c"domain-add-failure")
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("CustomOpDomain_Add"), "{error}");
        for _ in 0..2 {
            drop(compile(&valid, c"domain-success").unwrap());
        }
        let (claims, plan) = compile(&valid, c"whole").unwrap();
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].node_ids.len(), 2);
        assert_eq!(claims[0].input_values, valid.inputs());
        assert_eq!(claims[0].output_values, valid.outputs());
        assert!(
            plan.kernel(0)
                .unwrap()
                .require_stateless_semantic_inventory()
                .is_ok()
        );
        drop(plan);
        let partial = compile(&valid, c"partial").err().unwrap().to_string();
        assert!(
            partial.contains("did not claim the complete graph"),
            "{partial}"
        );
        let invalid = compile(&graph(0), c"whole").err().unwrap().to_string();
        assert!(invalid.contains("empty or oversized"), "{invalid}");

        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut, Kernel, TensorMut, TensorView};
        use onnx_runtime_ir::{TensorData, WeightRef};
        let mut weighted = Graph::new();
        let mut value =
            |name| weighted.create_named_value(name, DataType::Float32, static_shape([1]));
        let (x, y, w, sum, out) = (
            value("x"),
            value("y"),
            value("w"),
            value("sum"),
            value("out"),
        );
        weighted.add_input(x);
        weighted.add_input(y);
        weighted.add_output(out);
        weighted.set_initializer(
            w,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                6_f32.to_ne_bytes().to_vec(),
            ))),
        );
        weighted.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(w), Some(x)],
            vec![sum],
        ));
        weighted.insert_node(Node::new(
            NodeId(1),
            "Sub",
            vec![Some(sum), Some(y)],
            vec![out],
        ));
        let missing_opt_in = compile(&weighted, c"whole").err().unwrap().to_string();
        assert!(
            missing_opt_in.contains("drop_constant_initializers"),
            "{missing_opt_in}"
        );
        let mut unresolved = weighted.clone();
        unresolved.set_initializer(
            w,
            WeightRef::Unresolved {
                dtype: DataType::Float32,
                dims: vec![1],
            },
        );
        let error = compile(&unresolved, c"initializer")
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("immutable dense backing"), "{error}");
        let (claims, plan) = compile(&weighted, c"initializer").unwrap();
        assert_eq!(claims[0].input_values, [x, y]);
        assert_eq!(claims[0].output_values, [out]);
        let kernel = plan.kernel(0).unwrap();
        drop(plan);
        for (x, y, expected) in [(5_f32, 2_f32, 9_f32), (1., 4., 3.)] {
            let view = |v: &f32| {
                TensorView::new(
                    DevicePtr(std::ptr::from_ref(v).cast()),
                    DataType::Float32,
                    &[1],
                    &[1],
                    DeviceId::cpu(),
                )
            };
            let mut result = f32::NAN;
            let output = TensorMut::new(
                DevicePtrMut(std::ptr::from_mut(&mut result).cast()),
                DataType::Float32,
                &[1],
                &[1],
                DeviceId::cpu(),
            );
            kernel
                .execute(&[view(&x), view(&y)], &mut [output])
                .unwrap();
            assert_eq!(result, expected);
        }

        use onnx_runtime_ep_api::abi::{
            PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition,
        };
        {
            use onnx_runtime_ir::Dim;
            use std::collections::HashMap;
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 13);
            let past = graph.intern_symbol("past");
            let present = graph.intern_symbol("present");
            let input =
                graph.create_named_value("past", DataType::Float32, vec![Dim::Symbolic(past)]);
            let weight = graph.create_named_value("weight", DataType::Float32, static_shape([1]));
            let sum = graph.create_named_value("sum", DataType::Float32, vec![Dim::Symbolic(past)]);
            let output = graph.create_named_value(
                "present",
                DataType::Float32,
                vec![Dim::Symbolic(present)],
            );
            graph.add_input(input);
            graph.add_output(output);
            graph.set_initializer(
                weight,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    6_f32.to_ne_bytes().to_vec(),
                ))),
            );
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(input), Some(weight)],
                vec![sum],
            ));
            let mut concat = Node::new(
                NodeId(1),
                "Concat",
                vec![Some(sum), Some(weight)],
                vec![output],
            );
            concat.attributes.insert("axis".into(), Attribute::Int(0));
            graph.insert_node(concat);
            assert!(
                compile(&graph, c"explicit-extents")
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("concrete shape")
            );
            // SAFETY: the fixture supports the staged Device profile above.
            let staged_image = unsafe { image.clone().with_staged_device_partitions() };
            // SAFETY: the fixture sizes writes from the concrete input and GetOutput.
            let result = unsafe {
                PluginExecutionPlan::compile_with_explicit_device_extents(
                    &graph,
                    None,
                    &staged_image,
                    Some(c"explicit-extents"),
                    "custom:42",
                    cpu.clone(),
                )
            };
            assert!(
                result
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("require strict Device")
            );
            // SAFETY: the fixture completes all stream work and validates
            // the concrete output geometry before writing.
            let spec = unsafe {
                StrictDevicePluginSpec::new(
                    library.clone(),
                    Some("explicit-extents".into()),
                    "fixture",
                    DeviceType::Custom(42),
                    Default::default(),
                    PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                    PluginDeviceGeometry::Symbolic,
                )
            }
            .unwrap();
            let provider = Arc::new(PluginExecutionProvider::new(spec, cpu.clone()).unwrap());
            let build = || {
                crate::InferenceSession::builder()
                    .model_graph(graph.clone(), Default::default())
                    .device(crate::DevicePreference::Cpu)
                    .execution_provider(provider.clone())
                    .option("optimization", "none")
                    .build()
                    .unwrap()
            };
            let session = build();
            let other = build();
            let resident = provider
                .prepare_resident_invocation(&session, &[PluginOutputDisposition::Resident])
                .unwrap();
            let readback = provider
                .prepare_resident_invocation(&session, &[PluginOutputDisposition::Host])
                .unwrap();
            let foreign = provider
                .prepare_resident_invocation(&other, &[PluginOutputDisposition::Resident])
                .unwrap();
            drop((session, other));
            // SAFETY: this test built the fixture and reads its counter only
            // between synchronous invocations.
            let fixture = unsafe { libloading::Library::new(&library) }.unwrap();
            let streams = unsafe {
                fixture.get::<unsafe extern "C" fn() -> usize>(b"fixture_device_stream_creations\0")
            }
            .unwrap();
            let seed = 7_f32.to_ne_bytes();
            let first = HashMap::from([(past, 1), (present, 2)]);
            let before = unsafe { streams() };
            assert!(
                resident
                    .run(vec![PluginDeviceInput::Host(&seed)], None)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("requires explicit invocation extents")
            );
            assert!(
                resident
                    .run(
                        vec![PluginDeviceInput::Host(&[])],
                        Some(&HashMap::from([(past, 0)]))
                    )
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("unresolved symbol")
            );
            assert_eq!(unsafe { streams() }, before);
            let mut initial = resident
                .run(
                    vec![PluginDeviceInput::Host(&[])],
                    Some(&HashMap::from([(past, 0), (present, 1)])),
                )
                .unwrap();
            let PluginDeviceOutput::Resident(initial) = initial.remove(0) else {
                panic!("expected resident output")
            };
            let mut outputs = resident
                .run(vec![PluginDeviceInput::Resident(&initial)], Some(&first))
                .unwrap();
            let PluginDeviceOutput::Resident(owner) = outputs.remove(0) else {
                panic!("expected resident output")
            };
            let next = HashMap::from([(past, 2), (present, 3)]);
            let before = unsafe { streams() };
            assert!(
                readback
                    .run(vec![PluginDeviceInput::Resident(&owner)], Some(&first))
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("distinct completed")
            );
            assert!(
                foreign
                    .run(vec![PluginDeviceInput::Resident(&owner)], Some(&next))
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("this exact runtime")
            );
            assert!(
                readback
                    .run(vec![PluginDeviceInput::Host(&seed)], Some(&next))
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("Host input 0 needs 8 bytes")
            );
            assert_eq!(
                unsafe { streams() },
                before,
                "invalid bindings must not create an invocation stream"
            );
            let outputs = readback
                .run(vec![PluginDeviceInput::Resident(&owner)], Some(&next))
                .unwrap();
            let expected: Vec<_> = [21_f32, 12., 6.]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect();
            assert!(
                matches!(&outputs[..], [PluginDeviceOutput::Host(bytes)] if *bytes == expected)
            );
        }

        let resident_provider = || {
            PluginExecutionProvider::new(trusted_spec(Some("resident".into())), cpu.clone())
                .map(Arc::new)
                .unwrap()
        };
        let provider = resident_provider();
        let mut resident_graph = graph(1);
        resident_graph.set_opset_import(String::new(), 13);
        let session = crate::InferenceSession::builder()
            .model_graph(
                resident_graph,
                Arc::new(onnx_runtime_loader::WeightStore::new()),
            )
            .device(crate::DevicePreference::Cpu)
            .execution_provider(provider.clone())
            .build()
            .unwrap();
        let seed = 7_f32.to_ne_bytes();
        let dispositions = [PluginOutputDisposition::Resident];
        assert!(
            resident_provider()
                .prepare_resident_invocation(&session, &dispositions)
                .err()
                .unwrap()
                .to_string()
                .contains("different provider instance")
        );
        let plan = provider
            .prepare_resident_invocation(&session, &dispositions)
            .unwrap();
        let outputs = plan
            .run(vec![PluginDeviceInput::Host(&seed)], None)
            .unwrap();
        let [PluginDeviceOutput::Resident(output)] = outputs.as_slice() else {
            panic!("expected a resident output");
        };
        for _ in 0..2 {
            let next = plan
                .run(vec![PluginDeviceInput::Resident(output)], None)
                .unwrap();
            assert_eq!(next.len(), 1);
        }
        drop((plan, kernel));

        let build_session = |mut graph: Graph, registration: &str| {
            graph.set_opset_import(String::new(), 24);
            let provider = PluginExecutionProvider::new(
                trusted_spec(Some(registration.to_owned())),
                cpu.clone(),
            )
            .unwrap();
            let provider = Arc::new(provider);
            let session = crate::InferenceSession::builder()
                .model_graph(graph, Arc::new(onnx_runtime_loader::WeightStore::new()))
                .device(crate::DevicePreference::Gpu { index: Some(42) })
                .execution_provider(provider.clone())
                .build()?;
            Ok::<_, crate::SessionError>((session, provider))
        };
        let mut mixed = graph(2);
        mixed.set_opset_import(String::new(), 13);
        let weight =
            mixed.create_named_value("staged_weight", DataType::Float32, static_shape([1]));
        mixed.set_initializer(
            weight,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                10_f32.to_ne_bytes().to_vec(),
            ))),
        );
        mixed.node_mut(NodeId(0)).set_op_type("Add");
        mixed.push_input(NodeId(0), Some(weight));
        mixed.node_mut(NodeId(1)).set_op_type("Neg");
        // SAFETY: the fake Device plugin completes all work before readback.
        let staged_spec = unsafe {
            NativePluginSpec::staged_device(
                library.clone(),
                Some("staged".into()),
                "fixture",
                DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            )
        }
        .unwrap();
        let staged = Arc::new(PluginExecutionProvider::new(staged_spec, cpu.clone()).unwrap());
        assert!(!staged.requires_exclusive_graph_claim());
        let mut mixed_session = crate::InferenceSession::builder()
            .model_graph(mixed, Arc::new(onnx_runtime_loader::WeightStore::new()))
            .execution_providers(
                crate::ExecutionProviderOrder::new(staged.clone()).then(cpu.clone()),
            )
            .cpu_fallback_provider(cpu.clone())
            .option("optimization", "none")
            .build()
            .unwrap();
        assert_eq!(mixed_session.graph().nodes().len(), 2);
        assert!(
            mixed_session
                .graph()
                .nodes()
                .values()
                .any(is_plugin_fused_node)
        );
        assert!(
            mixed_session
                .graph()
                .nodes()
                .values()
                .any(|node| node.op_type == "Neg")
        );
        let input = crate::Tensor::from_f32(&[2], &[-3., 2.]).unwrap();
        // SAFETY: this test built the fixture above and owns its synchronous
        // session; the counter is read only before and after the invocation.
        let fixture = unsafe { libloading::Library::new(&library) }.unwrap();
        let calls = unsafe {
            fixture.get::<unsafe extern "C" fn() -> usize>(b"fixture_staged_compute_calls\0")
        }
        .unwrap();
        assert_eq!(unsafe { calls() }, 0);
        let output = mixed_session.run(&[("x", &input)]).unwrap();
        assert_eq!(unsafe { calls() }, 1);
        // The fixture uses the weight it read in Compile; native Neg negates both values.
        assert_eq!(output[0].to_vec_f32(), [-7., -12.]);
        let fused = mixed_session
            .graph()
            .nodes()
            .values()
            .find(|node| is_plugin_fused_node(node))
            .unwrap();
        let kernel = artifact_kernel(fused, &staged.identity).unwrap();
        assert!(
            kernel
                .require_external_device_invocation()
                .unwrap_err()
                .to_string()
                .contains("staged Device partitions")
        );
        assert!(
            kernel
                .prepare_device_invocation(&dispositions)
                .err()
                .unwrap()
                .to_string()
                .contains("staged Device partitions")
        );
        drop(mixed_session);

        let (mut session, provider) = build_session(weighted, "initializer").unwrap();
        assert_eq!(session.device_id(), DeviceId::cpu());
        assert!(
            provider
                .prepare_external_device_invocation(&session, "x")
                .is_err()
        );
        let x = crate::Tensor::from_f32(&[1], &[5.]).unwrap();
        let y = crate::Tensor::from_f32(&[1], &[2.]).unwrap();
        let outputs = session.run(&[("x", &x), ("y", &y)]).unwrap();
        assert_eq!(outputs[0].device(), DeviceId::cpu());
        assert_eq!(outputs[0].to_vec_f32(), vec![9.]);
        drop(session);

        let (session, provider) = build_session(valid.clone(), "whole").unwrap();
        let session = Arc::new(std::sync::Mutex::new(session));
        let plan = {
            let locked = session.lock().unwrap();
            assert!(
                provider
                    .prepare_external_device_invocation(&locked, "missing")
                    .is_err()
            );
            assert!(
                resident_provider()
                    .prepare_external_device_invocation(&locked, "x")
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("different provider instance")
            );
            provider
                .prepare_external_device_invocation(&locked, "x")
                .unwrap()
        };
        let payload = Box::new([5.0_f32, 2.0]);
        unsafe {
            plan.run(move |stream| {
                assert_ne!(stream, 0);
                assert!(
                    session.try_lock().is_ok(),
                    "producer must run outside the Session lock"
                );
                Ok(payload.as_ptr() as usize)
            })
        }
        .unwrap();

        let payload = Box::new([5.0_f32, 2.0]);
        let bytes = unsafe { plan.run_to_host(move |_| Ok(payload.as_ptr() as usize)) }.unwrap();
        assert_eq!(
            bytes,
            [6.0_f32.to_ne_bytes(), 2.0_f32.to_ne_bytes()].concat()
        );

        let error = build_session(valid, "partial").err().unwrap().to_string();
        assert!(
            error.contains("did not claim the complete graph"),
            "{error}"
        );
    }

    #[test]
    fn model_shape_graph_attribute_without_actual_artifact_is_not_runtime_metadata() {
        let mut graph = Graph::new();
        graph.set_opset_import(PLUGIN_FUSED_DOMAIN, 1);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        graph.add_input(x);
        graph.add_output(y);
        let mut forged = Node::new(NodeId(0), PLUGIN_FUSED_OP, vec![Some(x)], vec![y]);
        forged.set_domain(PLUGIN_FUSED_DOMAIN);
        forged
            .attributes
            .insert(FUSION_ID_ATTR.into(), Attribute::Int(0));
        forged.attributes.insert(
            "native_plugin_shape_graph".into(),
            Attribute::Graph(Box::default()),
        );
        assert!(
            plugin_shape_graph(&forged).is_none(),
            "model Graph attributes cannot select private shape replay metadata"
        );
        graph.insert_node(forged);
        let error = onnx_runtime_loader::validate_model_for_native_execution(&graph).unwrap_err();
        assert!(
            matches!(
                error,
                onnx_runtime_loader::LoaderError::UnsupportedControlFlow { .. }
            ),
            "{error}"
        );
    }

    #[test]
    fn semantic_inventory_delegates_cpu_nodes_and_refuses_uncompiled_fused_nodes() {
        let cpu = Arc::new(
            onnx_runtime_ep_cpu::CpuExecutionProvider::with_resources_and_backend(
                onnx_runtime_ep_cpu::CpuMemoryResources::default(),
                onnx_runtime_ep_cpu::CpuBackend::Generic,
            ),
        );
        let provider = PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                PathBuf::from("not-loaded-plugin.dylib"),
                None,
                "unknown",
                "unknown",
                Default::default(),
                crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            cpu,
        )
        .unwrap();
        let add = Node::new(NodeId(1), "Add", vec![], vec![]);
        assert!(provider.create_node_run_state(&add, 13).unwrap().is_none());
        let mut custom = Node::new(NodeId(2), "UnregisteredStatefulOp", vec![], vec![]);
        custom.set_domain("unknown.test");
        assert!(provider.create_node_run_state(&custom, 1).is_err());
        let mut forged = Node::new(NodeId(3), PLUGIN_FUSED_OP, vec![], vec![]);
        forged.set_domain(PLUGIN_FUSED_DOMAIN);
        forged
            .attributes
            .insert(FUSION_ID_ATTR.into(), Attribute::Int(0));
        assert!(provider.create_node_run_state(&forged, 1).is_err());
    }

    /// The fused operator must live in our domain, not someone else's.
    ///
    /// It is invented here and means "a subgraph some plugin claimed"; it has
    /// no meaning outside this runtime and no specification anyone else wrote.
    /// Putting it in `com.microsoft` — which it was, briefly — asserts a
    /// provenance that does not exist and collides the moment they define an
    /// operator by this name. A reader uses the domain to decide whose
    /// definition applies, so this is a factual claim about the graph.
    #[test]
    fn the_fused_operator_is_in_this_runtimes_own_domain() {
        assert_eq!(PLUGIN_FUSED_DOMAIN, onnx_runtime_ir::RUNTIME_DOMAIN);
        assert_ne!(PLUGIN_FUSED_DOMAIN, "com.microsoft");
        assert_ne!(
            PLUGIN_FUSED_DOMAIN, "",
            "the default ONNX domain belongs to the spec, not to us"
        );
        assert_ne!(PLUGIN_FUSED_DOMAIN, "ai.onnx");
    }

    #[test]
    fn cost_model_declines_tiny_runtime_invariant_claims_by_default() {
        let mut graph = Graph::new();
        let output = graph.create_value(DataType::Float32, static_shape([1]));
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "AnyRuntimeInvariantOp",
            vec![],
            vec![output],
        ));
        let claim = claim(vec![node], vec![], vec![output]);

        let estimate = PluginFusionCostModel {
            plugin_device: DeviceType::Mlx,
        }
        .estimate(&graph, &claim);

        assert!(estimate.constant_foldable);
        assert!(
            estimate.net_score < 0,
            "a one-node runtime-invariant claim should not beat the fixed plugin ABI overhead"
        );
    }

    #[test]
    fn cost_model_accepts_runtime_dependent_single_node_claims_by_default() {
        let mut graph = Graph::new();
        let input = graph.create_value(DataType::Float32, static_shape([1]));
        graph.add_input(input);
        let output = graph.create_value(DataType::Float32, static_shape([1]));
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "AnyRuntimeDependentOp",
            vec![Some(input)],
            vec![output],
        ));
        let claim = claim(vec![node], vec![input], vec![output]);

        let estimate = PluginFusionCostModel {
            plugin_device: DeviceType::Mlx,
        }
        .estimate(&graph, &claim);

        assert!(!estimate.constant_foldable);
        assert!(
            estimate.net_score >= 0,
            "runtime-dependent work carries enough metadata-estimated benefit to fuse by default"
        );
    }

    #[test]
    fn cost_model_excludes_constant_initializers_from_boundary_transfer_penalty() {
        let mut graph = Graph::new();
        let input = graph.create_value(DataType::Float32, static_shape([1, 8]));
        graph.add_input(input);
        // Large constant weight initializer (4 MiB) that stays resident on the
        // plugin device once compiled, not transferred per invocation.
        let weight = graph.create_value(DataType::Float32, static_shape([1024, 1024]));
        graph.set_initializer(
            weight,
            onnx_runtime_ir::WeightRef::Inline(Arc::new(onnx_runtime_ir::TensorData::from_raw(
                DataType::Float32,
                vec![1024, 1024],
                vec![0u8; 4 * 1024 * 1024],
            ))),
        );
        let output = graph.create_value(DataType::Float32, static_shape([1, 8]));
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(input), Some(weight)],
            vec![output],
        ));
        let claim = claim(vec![node], vec![input, weight], vec![output]);

        let estimate = PluginFusionCostModel {
            plugin_device: DeviceType::Mlx,
        }
        .estimate(&graph, &claim);

        assert_eq!(
            estimate.boundary_bytes,
            Some(64),
            "constant initializers must not inflate per-run boundary_bytes"
        );
        assert!(
            estimate.net_score >= 0,
            "weight-bearing static-shape partition must not be rejected by initializer size, got net_score={}",
            estimate.net_score
        );
    }

    fn claim(
        node_ids: Vec<NodeId>,
        input_values: Vec<ValueId>,
        output_values: Vec<ValueId>,
    ) -> SubgraphClaim {
        SubgraphClaim {
            ep_id: EpId(0),
            node_ids,
            input_values,
            output_values,
            meta_def: None,
        }
    }
}

#[cfg(test)]
#[path = "plugin_provider/fallback_tests.rs"]
mod fallback_tests;
