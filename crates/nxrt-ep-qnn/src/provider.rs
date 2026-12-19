//! Unified [`QnnExecutionProvider`] implementing [`nxrt_ep_api::ExecutionProvider`]
//! for BOTH `QnnBackendKind::Htp` (Hexagon NPU) and `QnnBackendKind::Gpu` (Adreno GPU).

use std::alloc::{Layout, alloc, dealloc};
use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use nxrt_cost_model::{DynamicShapeSupport, EpHardwareProfile, MemoryTopology, QuantizationFormat};
use nxrt_ep_api::{
    Cost, DeviceBuffer, EpArtifactNamespace, EpConfig, EpContext, EpError, ExecutionProvider,
    Fence, Kernel, KernelMatch, SharedEpContextArtifact, SharedWeightGroup,
    SharedWeightSessionGuard, WorkspacePlanning,
};
use nxrt_ir::graph_rewrite::{OptimizationPass, OptimizerError, PassContext};
use nxrt_ir::{
    Attribute, DataType, DeviceId, DeviceType, Graph, Node, NodeId, Shape, TensorLayout,
};

use crate::config::{HtpPrecision, QnnBackendKind, QnnConfig};
use crate::error::{QnnError, Result};
use crate::kernel::QnnCompiledGraphKernel;
use crate::partition::{compile_partition, partition_graph};
use crate::runtime::QnnRuntime;
use crate::shared_context::{QnnSharedContext, QnnSharedContextArtifact, SharedContextStats};

/// Synthetic op type replacing a compiled QNN subgraph inside the runtime IR graph.
pub const QNN_FUSED_OP: &str = "QnnCompiledGraph";

/// Runtime-private domain for QNN fused subgraph nodes (never `com.microsoft`).
pub const QNN_FUSED_DOMAIN: &str = nxrt_ir::RUNTIME_DOMAIN;

const QNN_GRAPH_NAME_ATTR: &str = "qnn_graph_name";
const QNN_SHARED_CONTEXT_KEY: &str = "qnn_shared_context";

enum QnnContextBinding {
    Standalone {
        base: Option<Arc<QnnSharedContext>>,
        restored: Option<Arc<QnnSharedContext>>,
    },
    Grouped {
        context: Arc<QnnSharedContext>,
        guards: Vec<SharedWeightSessionGuard>,
    },
}

impl QnnContextBinding {
    fn standalone(base: Option<Arc<QnnSharedContext>>) -> Self {
        Self::Standalone {
            base,
            restored: None,
        }
    }

    fn active(&self) -> Option<&Arc<QnnSharedContext>> {
        match self {
            Self::Standalone { base, restored } => restored.as_ref().or(base.as_ref()),
            Self::Grouped { context, .. } => Some(context),
        }
    }
}

/// Unique provider identity preventing forged model-authored fused nodes from executing
/// or cross-provider artifact substitution.
struct QnnProviderIdentity {
    config: QnnConfig,
    context: Mutex<QnnContextBinding>,
}

impl QnnProviderIdentity {
    fn create_context(&self) -> Result<Arc<QnnSharedContext>> {
        QnnSharedContext::new(QnnRuntime::new(self.config.clone())?)
    }

    fn get_or_init_context(&self) -> Result<Arc<QnnSharedContext>> {
        let mut binding = self.context.lock().expect("QNN context mutex poisoned");
        if let Some(ctx) = binding.active() {
            return Ok(Arc::clone(ctx));
        }
        let ctx = self.create_context()?;
        *binding = QnnContextBinding::standalone(Some(Arc::clone(&ctx)));
        Ok(ctx)
    }
}

/// Private runtime artifact attached to each `QnnCompiledGraph` IR node.
struct QnnGraphArtifact {
    provider: Arc<QnnProviderIdentity>,
    kernel: QnnCompiledGraphKernel,
}

/// Check whether an IR node is a compiled QNN subgraph node.
pub fn is_qnn_fused_node(node: &Node) -> bool {
    node.domain() == QNN_FUSED_DOMAIN && node.op_type == QNN_FUSED_OP
}

/// Return the backend of an actual compiled partition, not a model-authored label.
pub fn compiled_qnn_backend(node: &Node) -> Option<QnnBackendKind> {
    is_qnn_fused_node(node)
        .then(|| node.runtime_artifact::<QnnGraphArtifact>())
        .flatten()
        .map(|artifact| artifact.provider.config.backend)
}

/// Unified pure-Rust Qualcomm QAIRT/QNN Execution Provider supporting both
/// `QnnBackendKind::Htp` (Hexagon NPU) and `QnnBackendKind::Gpu` (Adreno GPU).
///
/// Multiple sessions can share a single [`QnnSharedContext`] via
/// [`QnnExecutionProvider::with_shared_context`] so identical constant weights are
/// deduplicated by content-addressed [`crate::WeightId`] and serialized into one shared
/// `.bin` context file.
/// A [`SharedWeightGroup`] can also bind providers to its canonical context before
/// compilation. An already initialized provider can join only if its active context
/// is canonical (or the group has no context yet). Restore before joining; a grouped
/// provider cannot replace its active context.
pub struct QnnExecutionProvider {
    identity: Arc<QnnProviderIdentity>,
    host_fallback: Option<Arc<dyn ExecutionProvider>>,
}

impl std::fmt::Debug for QnnExecutionProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QnnExecutionProvider")
            .field("backend", &self.identity.config.backend)
            .field(
                "host_fallback",
                &self.host_fallback.as_ref().map(|ep| ep.name()),
            )
            .finish()
    }
}

impl QnnExecutionProvider {
    /// Construct a `QnnExecutionProvider` whose QAIRT library and `QnnContext` are loaded
    /// lazily on `initialize` or first graph compile.
    pub fn new(config: QnnConfig) -> Self {
        Self {
            identity: Arc::new(QnnProviderIdentity {
                config,
                context: Mutex::new(QnnContextBinding::standalone(None)),
            }),
            host_fallback: None,
        }
    }

    /// Construct a `QnnExecutionProvider` bound to an existing [`QnnSharedContext`].
    ///
    /// Use this to share ONE `QnnContext` and ONE deduplicated weight bank across arbitrary
    /// sessions (e.g., `AR-64` prefill + `AR-1` decode, multi-context buckets, speculative
    /// draft + verify, or sibling sessions). Backend and tuning always come
    /// from that context; callers may override only the graph name prefix.
    pub fn with_shared_context(
        shared_context: Arc<QnnSharedContext>,
        graph_name_prefix: Option<&str>,
    ) -> Self {
        let mut config = shared_context.runtime().config().clone();
        if let Some(prefix) = graph_name_prefix {
            config.graph_name_prefix = Some(prefix.to_owned());
        }
        Self {
            identity: Arc::new(QnnProviderIdentity {
                config,
                context: Mutex::new(QnnContextBinding::standalone(Some(shared_context))),
            }),
            host_fallback: None,
        }
    }

    /// Hand unclaimed ops to a provider using the same Host tensor boundary.
    /// Chain HTP, Adreno, and CPU in the requested claim order. An omitted
    /// fallback requires an exclusive claim; a selected backend error is not retried.
    pub fn with_host_fallback(
        mut self,
        fallback: Arc<dyn ExecutionProvider>,
    ) -> nxrt_ep_api::Result<Self> {
        if !fallback.device_id().is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "{} cannot stage tensors through fallback '{}': {:?} is not Host-accessible; \
                 select a Host-staged provider",
                self.name(),
                fallback.name(),
                fallback.device_id()
            )));
        }
        self.host_fallback = Some(fallback);
        Ok(self)
    }

    fn own_artifact<'a>(
        &self,
        node: &'a Node,
    ) -> nxrt_ep_api::Result<Option<&'a QnnGraphArtifact>> {
        if !is_qnn_fused_node(node) {
            return Ok(None);
        }
        let artifact = node.runtime_artifact::<QnnGraphArtifact>().ok_or_else(|| {
            EpError::KernelFailed(format!(
                "QNN fused node '{}' has no compiled runtime artifact; model-authored \
                 QnnCompiledGraph nodes cannot bypass compilation",
                node.name
            ))
        })?;
        Ok(Arc::ptr_eq(&artifact.provider, &self.identity).then_some(artifact))
    }

    pub fn backend_kind(&self) -> QnnBackendKind {
        self.identity.config.backend
    }

    pub fn config(&self) -> &QnnConfig {
        &self.identity.config
    }

    /// Return the active [`QnnSharedContext`], initializing it if needed.
    pub fn shared_context(&self) -> Result<Arc<QnnSharedContext>> {
        self.identity.get_or_init_context()
    }

    /// Snapshot weight-sharing and compiled-graph statistics if a context is active.
    pub fn shared_context_stats(&self) -> Option<SharedContextStats> {
        let ctx = self
            .identity
            .context
            .lock()
            .expect("QNN context mutex poisoned")
            .active()
            .cloned()?;
        Some(ctx.stats())
    }
}

fn allocate_host_aligned(size: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
    let align = alignment.max(16).next_power_of_two();
    let alloc_size = size.max(1);
    let layout = Layout::from_size_align(alloc_size, align).map_err(|_| EpError::AlignmentError)?;
    // SAFETY: `alloc_size >= 1` and `align` is a power of two.
    let ptr = unsafe { alloc(layout) };
    if ptr.is_null() {
        return Err(EpError::OutOfMemory {
            requested: size,
            available: 0,
        });
    }
    // SAFETY: `ptr` is uniquely owned and freed once by `deallocate_host_aligned`.
    Ok(unsafe { DeviceBuffer::from_raw_parts(ptr.cast::<c_void>(), DeviceId::cpu(), size, align) })
}

fn deallocate_host_aligned(buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
    if buffer.is_borrowed() {
        return Ok(());
    }
    let size = buffer.len().max(1);
    let align = buffer.alignment().max(16);
    let ptr = buffer.into_raw().cast::<u8>();
    let layout = Layout::from_size_align(size, align).map_err(|_| EpError::AlignmentError)?;
    // SAFETY: `ptr` and `layout` match the allocation made by `allocate_host_aligned`.
    unsafe { dealloc(ptr, layout) };
    Ok(())
}

fn minimum_workspace_bytes(capacity: nxrt_ep_api::CapacityRange) -> nxrt_ep_api::Result<usize> {
    usize::try_from(capacity.minimum()).map_err(|_| {
        EpError::KernelFailed(format!(
            "QNN Host workspace capacity {} exceeds addressable size; reduce workspace dimensions",
            capacity.minimum()
        ))
    })
}

impl ExecutionProvider for QnnExecutionProvider {
    fn resource_domain(&self) -> Option<&nxrt_ep_api::resources::ResourceDomain> {
        self.host_fallback
            .as_ref()
            .and_then(|ep| ep.resource_domain())
    }

    fn host_payload_funding(&self) -> Option<nxrt_ep_api::HostPayloadFunding> {
        self.host_fallback
            .as_ref()
            .and_then(|ep| ep.host_payload_funding())
    }

    fn workspace_preparation_context(&self) -> nxrt_ep_api::WorkspaceContextReader {
        self.host_fallback
            .as_ref()
            .map_or(nxrt_ep_api::WorkspaceContextReader::STABLE, |ep| {
                ep.workspace_preparation_context()
            })
    }

    fn weight_delivery(&self, node: &Node, opset: u64) -> nxrt_ep_api::NodeWeightDelivery {
        if !is_qnn_fused_node(node)
            && let Some(fallback) = &self.host_fallback
        {
            return fallback.weight_delivery(node, opset);
        }
        nxrt_ep_api::NodeWeightDelivery::Resident
    }

    fn expert_bank_metadata(
        &self,
        graph: &Graph,
        node: &Node,
    ) -> nxrt_ep_api::Result<Vec<nxrt_ep_api::ExpertBankMetadata>> {
        if !is_qnn_fused_node(node)
            && let Some(fallback) = &self.host_fallback
        {
            return fallback.expert_bank_metadata(graph, node);
        }
        Ok(Vec::new())
    }

    fn prepare_static_constants(
        &self,
        node: &Node,
        opset: u64,
        constant_inputs: &[bool],
        constants: &[Option<nxrt_ep_api::KernelConstantInput<'_>>],
    ) -> nxrt_ep_api::Result<Option<Arc<dyn std::any::Any + Send + Sync>>> {
        if !is_qnn_fused_node(node)
            && let Some(fallback) = &self.host_fallback
        {
            return fallback.prepare_static_constants(node, opset, constant_inputs, constants);
        }
        Ok(None)
    }

    fn name(&self) -> &str {
        self.identity.config.backend.provider_name()
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Qnn
    }

    fn device_id(&self) -> DeviceId {
        // Host-accessible staging buffers feed QNN's `Qnn_ClientBuffer_t` / `rpcmem` I/O;
        // compiled `QnnCompiledGraph` nodes carry `DeviceType::Qnn` for tracing.
        DeviceId::cpu()
    }

    fn allows_weight_subgraph_precomputation(&self) -> bool {
        // Extra constant evaluation can replace a compact CPU weight program
        // with ordinary float tensors and select a different arithmetic path.
        self.host_fallback.as_ref().is_none_or(|fallback| {
            !(self.backend_kind() == QnnBackendKind::Htp
                && self.config().htp.precision == HtpPrecision::PreserveFloat32)
                && fallback.allows_weight_subgraph_precomputation()
        })
    }

    fn initialize(&mut self, _config: &EpConfig) -> nxrt_ep_api::Result<()> {
        let _ = self.identity.get_or_init_context()?;
        Ok(())
    }

    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        if let QnnContextBinding::Standalone { restored, .. } = &mut *self
            .identity
            .context
            .lock()
            .expect("QNN context mutex poisoned")
        {
            *restored = None;
        }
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
        match self.own_artifact(op) {
            Ok(Some(_)) => {
                return KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: Cost::ZERO,
                    required_input_layouts: None,
                    output_layouts: vec![TensorLayout::contiguous(); op.outputs().len()],
                };
            }
            Err(error) => return KernelMatch::unsupported(error.to_string()),
            Ok(None) => {}
        }
        if let Some(fallback) = &self.host_fallback {
            return fallback.supports_op(op, opset, shapes, input_dtypes, layouts);
        }
        KernelMatch::unsupported(format!(
            "{} does not own '{}' ({}::{}); configure its Host fallback or lower the model to \
             QNN-supported standard ONNX ops",
            self.name(),
            op.name,
            op.domain(),
            op.op_type
        ))
    }

    fn create_node_run_state(
        &self,
        op: &Node,
        opset: u64,
    ) -> nxrt_ep_api::Result<Option<Box<dyn nxrt_ep_api::NodeRunState>>> {
        if self.own_artifact(op)?.is_some() {
            // Compiled QNN partitions hold static weights and have no mutable cross-run node state.
            return Ok(None);
        }
        if let Some(fallback) = &self.host_fallback {
            return fallback.create_node_run_state(op, opset);
        }
        Err(EpError::KernelFailed(format!(
            "{} cannot build node run state for unclaimed node '{}' ({})",
            self.name(),
            op.name,
            op.op_type
        )))
    }

    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        if let Some(artifact) = self.own_artifact(op)? {
            return Ok(Box::new(artifact.kernel.clone()));
        }
        if let Some(fallback) = &self.host_fallback {
            return fallback.get_kernel(op, shapes, opset);
        }
        Err(EpError::KernelFailed(format!(
            "{} does not own '{}' ({}::{}); no Host fallback can execute it",
            self.name(),
            op.name,
            op.domain(),
            op.op_type
        )))
    }

    fn allocate(&self, size: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        if let Some(fallback) = &self.host_fallback {
            return fallback.allocate(size, alignment);
        }
        allocate_host_aligned(size, alignment)
    }

    fn synchronous_host_workspace(&self) -> Option<&dyn nxrt_ep_api::SynchronousHostWorkspace> {
        self.host_fallback
            .as_ref()
            .and_then(|ep| ep.synchronous_host_workspace())
    }

    fn allocate_workspace(
        &self,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceAllocation> {
        if let Some(fallback) = &self.host_fallback {
            return fallback.allocate_workspace(capacity, alignment, role);
        }
        let bytes = minimum_workspace_bytes(capacity)?;
        allocate_host_aligned(bytes, alignment).map(nxrt_ep_api::WorkspaceAllocation::new)
    }

    fn deallocate_workspace(
        &self,
        workspace: nxrt_ep_api::WorkspaceAllocation,
    ) -> nxrt_ep_api::Result<()> {
        if let Some(fallback) = &self.host_fallback {
            return fallback.deallocate_workspace(workspace);
        }
        self.deallocate(workspace.into_buffer())
    }

    fn replace_workspace(
        &self,
        old: &mut Option<nxrt_ep_api::WorkspaceAllocation>,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceAllocation> {
        if let Some(fallback) = &self.host_fallback {
            return fallback.replace_workspace(old, capacity, alignment, role);
        }
        let bytes = minimum_workspace_bytes(capacity)?;
        if let Some(previous) = old.take() {
            self.deallocate_workspace(previous)?;
        }
        allocate_host_aligned(bytes, alignment).map(nxrt_ep_api::WorkspaceAllocation::new)
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        if buffer.is_borrowed() {
            return Ok(());
        }
        if let Some(fallback) = &self.host_fallback {
            return fallback.deallocate(buffer);
        }
        deallocate_host_aligned(buffer)
    }

    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        if let Some(fallback) = &self.host_fallback {
            return fallback.copy(src, dst, size);
        }
        if size > src.len() || size > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "{}: copy of {size} bytes out of bounds (src={}, dst={})",
                self.name(),
                src.len(),
                dst.len()
            )));
        }
        if size > 0 {
            // SAFETY: both buffers are host-accessible and sized >= `size`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().cast::<u8>(),
                    dst.as_mut_ptr().cast(),
                    size,
                );
            }
        }
        Ok(())
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<Fence> {
        self.copy(src, dst, size)?;
        Ok(Fence::signalled())
    }

    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.host_fallback.as_ref().map_or(Ok(()), |ep| ep.sync())
    }

    fn requires_exclusive_graph_claim(&self) -> bool {
        self.host_fallback.is_none()
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn retains_model_function(
        &self,
        node: &Node,
        opset: u64,
        dtypes: &[DataType],
        function: &nxrt_ir::onnx::FunctionProto,
        has_local_calls: bool,
    ) -> bool {
        self.host_fallback.as_ref().is_some_and(|fallback| {
            fallback.retains_model_function(node, opset, dtypes, function, has_local_calls)
        })
    }

    fn claim_graph(&self, graph: &Graph) -> nxrt_ep_api::Result<Vec<NodeId>> {
        self.host_fallback
            .as_ref()
            .map_or_else(|| Ok(Vec::new()), |ep| ep.claim_graph(graph))
    }

    fn claim_source_graph(
        &self,
        graph: &Graph,
        initializers: &dyn nxrt_ir::graph_rewrite::InitializerResolver,
    ) -> nxrt_ep_api::Result<Vec<NodeId>> {
        let shared = self
            .identity
            .get_or_init_context()
            .map_err(|error| EpError::KernelFailed(error.to_string()))?;
        // Query supported partitions even for exclusive providers. Session
        // decides whether an unclaimed node can run on another provider.
        let partitions = partition_graph(&shared, graph, Some(initializers), true)
            .map_err(|error| EpError::KernelFailed(error.to_string()))?;
        Ok(partitions
            .into_iter()
            .flat_map(|partition| partition.node_ids)
            .collect())
    }

    fn get_graph_kernel(
        &self,
        request: nxrt_ep_api::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        if let Some(artifact) = self.own_artifact(request.node)? {
            return Ok(Box::new(artifact.kernel.clone()));
        }
        if let Some(fallback) = &self.host_fallback {
            return fallback.get_graph_kernel(request, shapes, opset);
        }
        self.get_kernel(request.node, shapes, opset)
    }

    fn partition_preparation_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        self.host_fallback
            .as_ref()
            .map_or_else(Vec::new, |ep| ep.partition_preparation_passes())
    }

    fn custom_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        let mut passes: Vec<Box<dyn OptimizationPass>> = vec![Box::new(QnnCompilePass {
            identity: Arc::clone(&self.identity),
            allow_partial: self.host_fallback.is_some(),
        })];
        if let Some(fallback) = &self.host_fallback {
            passes.extend(fallback.custom_passes());
        }
        passes
    }

    fn context_source_keys(&self) -> Vec<String> {
        vec![
            "QNNExecutionProvider".to_string(),
            "QNN".to_string(),
            self.identity
                .config
                .backend
                .context_source_key()
                .to_string(),
        ]
    }

    fn save_context(&self) -> nxrt_ep_api::Result<EpContext> {
        let shared = self.identity.get_or_init_context()?;
        let data = shared.serialize_binary()?;
        let api = shared.runtime().api_version();
        let version = format!(
            "core:{}.{}.{}/backend:{}.{}.{}",
            api.coreApiVersion.major,
            api.coreApiVersion.minor,
            api.coreApiVersion.patch,
            api.backendApiVersion.major,
            api.backendApiVersion.minor,
            api.backendApiVersion.patch,
        );
        let fingerprint = format!(
            "{}:{}:{}",
            self.identity.config.backend,
            shared.runtime().library().backend_id(),
            shared.runtime().build_id().unwrap_or("unknown"),
        );
        Ok(EpContext::new(
            self.name(),
            version,
            data,
            Vec::new(),
            fingerprint,
        ))
    }

    fn load_context(&self, ctx: &EpContext) -> nxrt_ep_api::Result<()> {
        let mut binding = self
            .identity
            .context
            .lock()
            .expect("QNN context mutex poisoned");
        let QnnContextBinding::Standalone { base, restored } = &mut *binding else {
            return Err(QnnError::SharedContext {
                resource: self.shared_weight_namespace().to_string(),
                reason: "cannot replace a grouped context; restore the context before joining \
                         a compatible weight-sharing group or use an ungrouped provider"
                    .into(),
            }
            .into());
        };
        let runtime = if let Some(existing) = base {
            Arc::clone(existing.runtime())
        } else {
            QnnRuntime::new(self.identity.config.clone())?
        };
        *restored = Some(QnnSharedContext::from_binary(runtime, &ctx.data)?);
        Ok(())
    }

    fn hardware_profile(&self) -> Option<EpHardwareProfile> {
        let mut profile = EpHardwareProfile::new(self.name());
        profile.dynamic_shape_support = DynamicShapeSupport::FixedOnly;
        profile.memory_topology = MemoryTopology::UnifiedHost;
        profile.max_tensor_rank = Some(4);
        match self.identity.config.backend {
            QnnBackendKind::Htp => {
                profile.preferred_quantization = vec![
                    QuantizationFormat::Int4Block,
                    QuantizationFormat::Int8Symmetric,
                    QuantizationFormat::UInt16,
                    QuantizationFormat::Float16,
                ];
                profile.supported_quantization = vec![
                    QuantizationFormat::Int4Block,
                    QuantizationFormat::UInt4Block,
                    QuantizationFormat::Int8Symmetric,
                    QuantizationFormat::UInt8,
                    QuantizationFormat::Int16,
                    QuantizationFormat::UInt16,
                    QuantizationFormat::Float16,
                ];
                if self.config().htp.precision != HtpPrecision::PreserveFloat32 {
                    profile
                        .supported_quantization
                        .push(QuantizationFormat::Float32);
                }
                profile.supports_weight_sharing = self.identity.config.htp.weight_sharing_enabled;
            }
            QnnBackendKind::Gpu => {
                profile.preferred_quantization = vec![
                    QuantizationFormat::Float16,
                    QuantizationFormat::Float32,
                    QuantizationFormat::Int4Block,
                    QuantizationFormat::Int8Symmetric,
                ];
                profile.supported_quantization = vec![
                    QuantizationFormat::Float16,
                    QuantizationFormat::Float32,
                    QuantizationFormat::Int4Block,
                    QuantizationFormat::UInt4Block,
                    QuantizationFormat::Int8Symmetric,
                    QuantizationFormat::UInt8,
                ];
                profile.supports_weight_sharing = true;
            }
        }
        Some(profile)
    }

    fn shared_weight_namespace(&self) -> EpArtifactNamespace {
        let cfg = &self.identity.config;
        let fp = match cfg.backend {
            QnnBackendKind::Htp => format!(
                "htp:opt={}:prec={:?}:ws={}:precise_sigmoid={}",
                cfg.htp.optimization_level,
                cfg.htp.precision,
                cfg.htp.weight_sharing_enabled,
                cfg.htp.enable_high_precision_sigmoid,
            ),
            QnnBackendKind::Gpu => format!("gpu:prec={:?}", cfg.gpu.precision),
        };
        EpArtifactNamespace::new(
            self.name(),
            DeviceId::new(DeviceType::Qnn, cfg.device_ordinal),
            fp,
        )
    }

    fn attach_shared_weight_group(&self, group: &SharedWeightGroup) -> nxrt_ep_api::Result<()> {
        let ns = self.shared_weight_namespace();
        let profile_label = self
            .identity
            .config
            .graph_name_prefix
            .as_deref()
            .unwrap_or("qnn_session");
        let mut binding = self
            .identity
            .context
            .lock()
            .expect("QNN context mutex poisoned");
        let guard = group.attach_session(profile_label);
        let (artifact, _hit) = group.get_or_create_ep_context(
            &guard,
            &ns,
            QNN_SHARED_CONTEXT_KEY,
            profile_label,
            std::iter::empty(),
            || -> nxrt_ep_api::Result<Arc<dyn SharedEpContextArtifact>> {
                let ctx = match binding.active() {
                    Some(ctx) => Arc::clone(ctx),
                    None => self.identity.create_context()?,
                };
                Ok(Arc::new(QnnSharedContextArtifact::new(ctx)))
            },
        )?;
        let conflict = |reason: &str| QnnError::SharedContext {
            resource: format!(
                "{ns}/{QNN_SHARED_CONTEXT_KEY} in group '{}'",
                group.group_id()
            ),
            reason: reason.into(),
        };
        let canonical = artifact
            .as_any()
            .downcast_ref::<QnnSharedContextArtifact>()
            .ok_or_else(|| {
                conflict(
                    "the group contains a non-QNN artifact for this key; use a different group",
                )
            })?
            .context();
        if let Some(active) = binding.active()
            && !Arc::ptr_eq(active, canonical)
        {
            return Err(conflict(
                "provider already owns a different context; attach a fresh provider before \
                 initialization or inject the group's QNN context",
            )
            .into());
        }
        match &mut *binding {
            QnnContextBinding::Grouped { guards, .. } => guards.push(guard),
            QnnContextBinding::Standalone { .. } => {
                *binding = QnnContextBinding::Grouped {
                    context: Arc::clone(canonical),
                    guards: vec![guard],
                };
            }
        }
        Ok(())
    }
}

struct QnnCompilePass {
    identity: Arc<QnnProviderIdentity>,
    allow_partial: bool,
}

impl OptimizationPass for QnnCompilePass {
    fn name(&self) -> &str {
        "qnn_graph_compile"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        // Skip if graph is already lowered to QNN fused nodes belonging to this provider.
        if !graph.nodes().is_empty() && graph.nodes().values().all(is_qnn_fused_node) {
            return Ok(());
        }

        let shared = self
            .identity
            .get_or_init_context()
            .map_err(|err| OptimizerError::Fusion(err.to_string()))?;
        let partitions = partition_graph(
            &shared,
            graph,
            ctx.initializer_resolver(),
            self.allow_partial,
        )
        .map_err(|err| OptimizerError::Fusion(err.to_string()))?;

        if partitions.is_empty() {
            return Ok(());
        }

        let mut groups = Vec::with_capacity(partitions.len());
        let prefix = self.identity.config.graph_name_prefix.as_deref();
        let ordinal = self.identity.config.device_ordinal;

        for (idx, partition) in partitions.iter().enumerate() {
            let graph_name = shared.allocate_graph_name(prefix);
            let kernel = compile_partition(
                &shared,
                graph,
                ctx.initializer_resolver(),
                partition,
                graph_name.clone(),
            )
            .map_err(|err| OptimizerError::Fusion(err.to_string()))?;

            let mut fused = Node::new(
                NodeId(0),
                QNN_FUSED_OP,
                partition.input_values.iter().copied().map(Some).collect(),
                partition.output_values.clone(),
            );
            fused.set_domain(QNN_FUSED_DOMAIN);
            fused.name = format!("qnn_compiled_{graph_name}_{idx}");
            fused.device = Some(DeviceId::new(DeviceType::Qnn, ordinal));
            fused.attributes.insert(
                QNN_GRAPH_NAME_ATTR.to_string(),
                Attribute::String(graph_name.into_bytes()),
            );
            fused.set_runtime_artifact(Arc::new(QnnGraphArtifact {
                provider: Arc::clone(&self.identity),
                kernel,
            }));
            groups.push((partition.node_ids.clone(), fused));
        }

        let graph_outputs: HashSet<_> = graph.outputs().iter().copied().collect();
        graph.ensure_opset_import(QNN_FUSED_DOMAIN, 1);
        graph.replace_node_groups(groups, &graph_outputs);
        Ok(())
    }
}
