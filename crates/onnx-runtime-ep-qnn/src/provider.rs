//! Unified [`QnnExecutionProvider`] implementing [`onnx_runtime_ep_api::ExecutionProvider`]
//! for BOTH `QnnBackendKind::Htp` (Hexagon NPU) and `QnnBackendKind::Gpu` (Adreno GPU).

use std::alloc::{Layout, alloc, dealloc};
use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use onnx_runtime_cost_model::{
    DynamicShapeSupport, EpHardwareProfile, MemoryTopology, QuantizationFormat,
};
use onnx_runtime_ep_api::{
    Cost, DeviceBuffer, EpArtifactNamespace, EpConfig, EpContext, EpError, ExecutionProvider,
    Fence, Kernel, KernelMatch, SharedEpContextArtifact, SharedWeightGroup,
    SharedWeightSessionGuard, WorkspacePlanning,
};
use onnx_runtime_ir::graph_rewrite::{OptimizationPass, OptimizerError, PassContext};
use onnx_runtime_ir::{
    Attribute, DataType, DeviceId, DeviceType, Graph, Node, NodeId, Shape, TensorLayout,
};

use crate::config::{QnnBackendKind, QnnConfig};
use crate::error::Result;
use crate::kernel::QnnCompiledGraphKernel;
use crate::partition::{compile_partition, partition_graph};
use crate::runtime::QnnRuntime;
use crate::shared_context::{QnnSharedContext, QnnSharedContextArtifact, SharedContextStats};

/// Synthetic op type replacing a compiled QNN subgraph inside the runtime IR graph.
pub const QNN_FUSED_OP: &str = "QnnCompiledGraph";

/// Runtime-private domain for QNN fused subgraph nodes (never `com.microsoft`).
pub const QNN_FUSED_DOMAIN: &str = onnx_runtime_ir::RUNTIME_DOMAIN;

const QNN_GRAPH_NAME_ATTR: &str = "qnn_graph_name";

/// Unique provider identity preventing forged model-authored fused nodes from executing
/// or cross-provider artifact substitution.
struct QnnProviderIdentity {
    config: QnnConfig,
    /// Shared QNN context (lazily initialized on first compile if not injected explicitly).
    shared_context: OnceLock<Arc<QnnSharedContext>>,
    /// Optional context restored via `load_context`.
    restored_context: Mutex<Option<Arc<QnnSharedContext>>>,
    /// Session guards keeping any [`SharedWeightGroup`]-owned `QnnSharedContext` alive.
    group_guards: Mutex<Vec<SharedWeightSessionGuard>>,
}

impl QnnProviderIdentity {
    fn get_or_init_context(&self) -> Result<Arc<QnnSharedContext>> {
        if let Some(ctx) = self
            .restored_context
            .lock()
            .expect("restored_context mutex poisoned")
            .as_ref()
        {
            return Ok(Arc::clone(ctx));
        }
        if let Some(ctx) = self.shared_context.get() {
            return Ok(Arc::clone(ctx));
        }
        let runtime = QnnRuntime::new(self.config.clone())?;
        let ctx = QnnSharedContext::new(runtime)?;
        Ok(Arc::clone(self.shared_context.get_or_init(|| ctx)))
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

/// Unified pure-Rust Qualcomm QAIRT/QNN Execution Provider supporting both
/// `QnnBackendKind::Htp` (Hexagon NPU) and `QnnBackendKind::Gpu` (Adreno GPU).
///
/// Multiple sessions can share a single [`QnnSharedContext`] via
/// [`QnnExecutionProvider::with_shared_context`] so identical constant weights are
/// deduplicated by content-addressed [`crate::WeightId`] and serialized into one shared
/// `.bin` context file.
pub struct QnnExecutionProvider {
    identity: Arc<QnnProviderIdentity>,
    cpu_fallback: Option<Arc<dyn ExecutionProvider>>,
}

impl std::fmt::Debug for QnnExecutionProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QnnExecutionProvider")
            .field("backend", &self.identity.config.backend)
            .field("has_cpu_fallback", &self.cpu_fallback.is_some())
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
                shared_context: OnceLock::new(),
                restored_context: Mutex::new(None),
                group_guards: Mutex::new(Vec::new()),
            }),
            cpu_fallback: None,
        }
    }

    /// Construct a `QnnExecutionProvider` bound to an existing [`QnnSharedContext`].
    ///
    /// Use this to share ONE `QnnContext` and ONE deduplicated weight bank across arbitrary
    /// sessions (e.g., `AR-64` prefill + `AR-1` decode, multi-context buckets, speculative
    /// draft + verify, or sibling sessions).
    pub fn with_shared_context(config: QnnConfig, shared_context: Arc<QnnSharedContext>) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(shared_context);
        Self {
            identity: Arc::new(QnnProviderIdentity {
                config,
                shared_context: cell,
                restored_context: Mutex::new(None),
                group_guards: Mutex::new(Vec::new()),
            }),
            cpu_fallback: None,
        }
    }

    /// Convenience constructor reusing `shared_context`'s configuration and backend.
    pub fn from_shared_context(shared_context: Arc<QnnSharedContext>) -> Self {
        let config = shared_context.runtime().config().clone();
        Self::with_shared_context(config, shared_context)
    }

    /// Attach a CPU execution provider for hybrid execution of ops not claimed by QNN.
    /// When omitted (default), QNN requires exclusive graph ownership and surfaces an
    /// actionable error if any node cannot be lowered/validated on QNN.
    #[must_use]
    pub fn with_cpu_fallback(mut self, cpu: Arc<dyn ExecutionProvider>) -> Self {
        self.cpu_fallback = Some(cpu);
        self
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
        if let Some(ctx) = self
            .identity
            .restored_context
            .lock()
            .expect("restored_context mutex poisoned")
            .as_ref()
        {
            return Some(ctx.stats());
        }
        self.identity.shared_context.get().map(|c| c.stats())
    }
}

fn allocate_host_aligned(
    size: usize,
    alignment: usize,
) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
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

fn deallocate_host_aligned(buffer: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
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

impl ExecutionProvider for QnnExecutionProvider {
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

    fn initialize(&mut self, _config: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
        let _ = self.identity.get_or_init_context()?;
        Ok(())
    }

    fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
        *self
            .identity
            .restored_context
            .lock()
            .expect("restored_context mutex poisoned") = None;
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
        if is_qnn_fused_node(op) {
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous(); op.outputs().len()],
            };
        }
        if let Some(cpu) = &self.cpu_fallback {
            return cpu.supports_op(op, opset, shapes, input_dtypes, layouts);
        }
        KernelMatch::unsupported(format!(
            "{} did not claim '{}' ({}::{}); enable CPU fallback via \
             QnnExecutionProvider::with_cpu_fallback or lower the model to QNN-supported standard ONNX ops",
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
    ) -> onnx_runtime_ep_api::Result<Option<Box<dyn onnx_runtime_ep_api::NodeRunState>>> {
        if is_qnn_fused_node(op) {
            // Compiled QNN partitions hold static weights and have no mutable cross-run node state.
            return Ok(None);
        }
        if let Some(cpu) = &self.cpu_fallback {
            return cpu.create_node_run_state(op, opset);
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
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        if is_qnn_fused_node(op) {
            let artifact = op.runtime_artifact::<QnnGraphArtifact>().ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "QNN fused node '{}' has no compiled runtime artifact; model-authored \
                     QnnCompiledGraph nodes cannot bypass compilation",
                    op.name
                ))
            })?;
            if !Arc::ptr_eq(&artifact.provider, &self.identity) {
                return Err(EpError::KernelFailed(format!(
                    "QNN fused node '{}' belongs to a different QnnExecutionProvider instance",
                    op.name
                )));
            }
            return Ok(Box::new(artifact.kernel.clone()));
        }
        if let Some(cpu) = &self.cpu_fallback {
            return cpu.get_kernel(op, shapes, opset);
        }
        Err(EpError::KernelFailed(format!(
            "{} did not claim '{}' ({}::{}); CPU fallback is disabled",
            self.name(),
            op.name,
            op.domain(),
            op.op_type
        )))
    }

    fn allocate(&self, size: usize, alignment: usize) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
        if let Some(cpu) = &self.cpu_fallback {
            return cpu.allocate(size, alignment);
        }
        allocate_host_aligned(size, alignment)
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
        if buffer.is_borrowed() {
            return Ok(());
        }
        if let Some(cpu) = &self.cpu_fallback {
            return cpu.deallocate(buffer);
        }
        deallocate_host_aligned(buffer)
    }

    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> onnx_runtime_ep_api::Result<()> {
        if let Some(cpu) = &self.cpu_fallback {
            return cpu.copy(src, dst, size);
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
    ) -> onnx_runtime_ep_api::Result<Fence> {
        self.copy(src, dst, size)?;
        Ok(Fence::signalled())
    }

    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }

    fn requires_exclusive_graph_claim(&self) -> bool {
        self.cpu_fallback.is_none()
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn custom_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        let mut passes: Vec<Box<dyn OptimizationPass>> = Vec::new();
        if let Some(cpu) = &self.cpu_fallback {
            passes.extend(cpu.partition_preparation_passes());
        }
        passes.push(Box::new(QnnCompilePass {
            identity: Arc::clone(&self.identity),
            allow_partial: self.cpu_fallback.is_some(),
        }));
        if let Some(cpu) = &self.cpu_fallback {
            passes.extend(cpu.custom_passes());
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

    fn save_context(&self) -> onnx_runtime_ep_api::Result<EpContext> {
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

    fn load_context(&self, ctx: &EpContext) -> onnx_runtime_ep_api::Result<()> {
        let runtime = if let Some(existing) = self.identity.shared_context.get() {
            Arc::clone(existing.runtime())
        } else {
            QnnRuntime::new(self.identity.config.clone())?
        };
        let restored = QnnSharedContext::from_binary(runtime, &ctx.data)?;
        *self
            .identity
            .restored_context
            .lock()
            .expect("restored_context mutex poisoned") = Some(restored);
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
                    QuantizationFormat::Float32,
                ];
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
                "htp:opt={}:prec={:?}:ws={}",
                cfg.htp.optimization_level, cfg.htp.precision, cfg.htp.weight_sharing_enabled
            ),
            QnnBackendKind::Gpu => format!("gpu:prec={:?}", cfg.gpu.precision),
        };
        EpArtifactNamespace::new(
            self.name(),
            DeviceId::new(DeviceType::Qnn, cfg.device_ordinal),
            fp,
        )
    }

    fn attach_shared_weight_group(
        &self,
        group: &SharedWeightGroup,
    ) -> onnx_runtime_ep_api::Result<()> {
        let ns = self.shared_weight_namespace();
        let profile_label = self
            .identity
            .config
            .graph_name_prefix
            .as_deref()
            .unwrap_or("qnn_session");
        let guard = group.attach_session(profile_label);
        let (artifact, _hit) = group.get_or_create_ep_context(
            &guard,
            &ns,
            "qnn_shared_context",
            profile_label,
            std::iter::empty(),
            || -> onnx_runtime_ep_api::Result<Arc<dyn SharedEpContextArtifact>> {
                let ctx = self.identity.get_or_init_context()?;
                Ok(Arc::new(QnnSharedContextArtifact::new(ctx)))
            },
        )?;
        if let Some(qnn_art) = artifact.as_any().downcast_ref::<QnnSharedContextArtifact>() {
            let _ = self
                .identity
                .shared_context
                .set(Arc::clone(qnn_art.context()));
        }
        self.identity
            .group_guards
            .lock()
            .expect("group_guards mutex poisoned")
            .push(guard);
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

    fn run(
        &self,
        graph: &mut Graph,
        ctx: &PassContext,
    ) -> onnx_runtime_ir::graph_rewrite::Result<()> {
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
