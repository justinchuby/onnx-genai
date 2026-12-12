//! ORT graph ABI bridge for legacy plugin EPs (§3.4, §4.5).
//!
//! Projects our IR through the small ONNX Runtime C graph API subset that a
//! plugin EP uses during capability discovery. The bridge deliberately owns the
//! raw FFI boundary here so the rest of the native runtime can keep using safe
//! Rust graph data.

/// Maximum nested-graph depth transported through the ORT callback bridge.
/// Both import and export reject deeper structures before recursive traversal.
pub const MAX_GRAPH_NESTING: usize = 128;

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use onnx_genai_ort_sys as ort;
use onnx_runtime_ir::{Graph, GraphView, NodeId, NodeIndex, ValueId, ValueIndex};

use crate::error::{EpError, Result};
use crate::kernel::{Kernel, KernelMatch};
use crate::provider::{DeviceBuffer, EpConfig, EpId, ExecutionProvider, Fence};
mod code;
mod device;
mod ffi_helpers;
mod host;
pub mod input_backing;
mod memory_info;
pub mod model_function;
pub mod native_arena;
mod output_allocation;
mod resident_kv;
pub mod resources;
mod runtime;
mod semantic_state;
mod session_options;
pub use session_options::PluginSessionOptions;
pub mod shared_tensor;
mod weights;

pub use device::{PluginDeviceInput, PluginDeviceTensor};
#[cfg(feature = "resident-kv-diagnostics")]
pub use host::{
    DiagnosticResidentImage, DiagnosticResidentPair, audit_extract_resident_append,
    audit_resident_update_extents,
};
use host::{HostGraph, HostNode, HostSupportInfo, check_status};
pub use host::{PluginResidentKv, ResidentVisibility};
pub use runtime::PluginCompiledKernel;
use runtime::{PluginKernelShared, PluginRuntime};

/// Optional plugin ABI extension for model-local function candidacy before inlining.
pub const RETAIN_MODEL_FUNCTION_SYMBOL: &[u8] = b"nxrt_plugin_retain_model_function";

/// Inspect a bounded protobuf-encoded ONNX FunctionProto before loader inlining.
/// Zero declines retention. One requests regular capability discovery.
/// Tags above one request a provider-local specialization. Such tags only reach
/// a plugin's OrtNode after the host re-verifies the declaration and projected body.
/// This function neither claims a node nor guarantees successful compilation.
pub type RetainModelFunction = unsafe extern "C" fn(*const u8, usize, u64) -> u8;

/// A read-only projection of a [`Graph`] exposed through the ORT C graph API.
pub struct OrtGraphView<'view, 'graph> {
    view: &'view GraphView<'graph>,
}

/// Disjoint-set forest used to fuse supported nodes into convex partitions.
///
/// Union is deterministic (union by size, lowest index wins ties) so capability
/// claims stay stable across runs, and `find` avoids path compression so the
/// structure can be shared behind `&self` and cheaply cloned for trial merges.
#[derive(Clone)]
struct UnionFind {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl UnionFind {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
            size: vec![1; len],
        }
    }

    fn find(&self, mut node: usize) -> usize {
        while self.parent[node] != node {
            node = self.parent[node];
        }
        node
    }

    fn union(&mut self, a: usize, b: usize) {
        let (root_a, root_b) = (self.find(a), self.find(b));
        if root_a == root_b {
            return;
        }
        let (root, child) = if self.size[root_a] > self.size[root_b]
            || (self.size[root_a] == self.size[root_b] && root_a < root_b)
        {
            (root_a, root_b)
        } else {
            (root_b, root_a)
        };
        self.parent[child] = root;
        self.size[root] += self.size[child];
    }
}

/// An EP's claim over a subgraph it wants to compile and run.
#[derive(Clone, Debug)]
pub struct SubgraphClaim {
    /// The runtime-local EP identifier that produced the claim.
    pub ep_id: EpId,
    /// Claimed nodes, in the plugin's requested fused group.
    pub node_ids: Vec<NodeId>,
    /// Boundary values entering the claimed subgraph from outside it.
    pub input_values: Vec<ValueId>,
    /// Boundary values leaving the claimed subgraph to the rest of the graph.
    pub output_values: Vec<ValueId>,
    /// Optional plugin-specific metadata for a future compiled node.
    pub meta_def: Option<String>,
}

/// A compiled ORT plugin-EP subgraph that can be dispatched by the native executor.
///
/// ORT plugin EPs return opaque `OrtNodeComputeInfo` callbacks instead of native
/// Rust [`Kernel`]s. This wrapper owns the plugin library, EP instance, compute
/// infos, and per-subgraph compute states so the executor can treat each fused
/// subgraph as a normal kernel while preserving the ORT callback lifetimes.
pub struct PluginExecutionPlan {
    // Kept as a lifetime anchor so plugin callbacks remain loaded until all kernels are dropped.
    #[allow(dead_code)]
    inner: Arc<PluginRuntime>,
    kernels: Vec<Arc<PluginKernelShared>>,
}

/// A pinned native plugin image shared by one provider's compile and allocation paths.
#[derive(Clone)]
pub struct PluginLibrary {
    path: std::path::PathBuf,
    image: Arc<code::NativeCodeImage>,
    session_options: PluginSessionOptions,
    device_execution: bool,
    empty_device_enumeration: bool,
}

impl PluginLibrary {
    /// Open an explicitly configured plugin library and retain its original image.
    ///
    /// # Safety
    /// The selected image and its native dependencies must be trusted and
    /// implement the configured plugin ABI.
    pub unsafe fn open(path: &Path) -> Result<Self> {
        // SAFETY: the runtime loads this library as native code by explicit configuration.
        let library = unsafe { libloading::Library::new(path) }.map_err(|err| {
            EpError::EpLoadFailed {
                path: path.to_path_buf(),
                reason: format!(
                    "failed to open plugin dynamic library ({err}); fix by building the plugin dylib and passing the correct absolute path"
                ),
            }
        })?;
        Ok(Self {
            path: path.to_path_buf(),
            image: code::NativeCodeImage::new(library),
            session_options: PluginSessionOptions::default(),
            device_execution: false,
            empty_device_enumeration: false,
        })
    }

    /// Supply validated immutable options for every EP created from this image.
    /// Options are read during CreateEp only; inference dispatch does not inspect them.
    pub fn with_session_config(mut self, options: PluginSessionOptions) -> Self {
        self.session_options = options;
        self
    }

    /// Opt in to opaque device I/O for a complete, static, stateless partition.
    /// Host I/O is staged synchronously; there is no CPU fallback or device aliasing.
    /// Immutable dense initializers are available in Compile, not Compute.
    ///
    /// # Safety
    /// If claiming with `drop_constant_initializers`, the plugin must copy or
    /// upload needed initializer data into its own storage during Compile.
    /// A stream-aware plugin must submit invocation work to the supplied stream
    /// (or order it before that stream's `Flush` completes).
    /// A single-output plugin without stream support must order its synchronous
    /// readback after the output's producer on the calling thread. Multiple
    /// outputs require a stream completion proof. For an admitted partition it
    /// must not retain or use boundary allocations or Compute state in any
    /// detached work that can outlive that readback. Readback is not a general
    /// device or stream fence.
    pub unsafe fn with_device_execution(mut self) -> Self {
        self.device_execution = true;
        self
    }

    /// In the Device profile, let the plugin register hardware from an empty
    /// candidate list using ORT's hardware creation callbacks. Host execution
    /// and the default platform discovery path are unchanged.
    pub fn with_empty_device_enumeration(mut self) -> Self {
        self.empty_device_enumeration = true;
        self
    }

    /// Read the optional function-candidacy callback from the pinned image.
    ///
    /// # Safety
    /// The returned callback must only be invoked under this ABI's contract
    /// while a clone of this library remains live.
    pub unsafe fn retain_model_function(&self) -> Option<RetainModelFunction> {
        // SAFETY: the native plugin's optional symbol uses this versioned ABI.
        let symbol = unsafe {
            self.image
                .library()
                .get::<RetainModelFunction>(RETAIN_MODEL_FUNCTION_SYMBOL)
        };
        symbol.ok().map(|symbol| *symbol)
    }

    /// Discover the optional allocator from this already loaded plugin image.
    pub fn shared_tensor_allocator(
        &self,
        registration: Option<&CStr>,
    ) -> Result<Option<Arc<shared_tensor::PluginSharedTensorAllocator>>> {
        shared_tensor::PluginSharedTensorAllocator::from_image(&self.image, registration)
    }
}

/// An ORT plugin EP loaded through its stable C ABI.
///
/// Plugin EPs claim and compile *graphs*, rather than individual Rust
/// [`Node`]s. Consequently, [`ExecutionProvider::supports_op`] intentionally
/// declines individual-node dispatch; use [`PluginExecutionPlan::compile`] to
/// query its graph-level capabilities and obtain runnable kernels.
pub struct LegacyOrtEp {
    _inner: PluginRuntime,
    name: String,
}

impl LegacyOrtEp {
    /// Load and instantiate an ORT plugin EP from `path`.
    ///
    /// `legacy.registration_name`, when present in `config`, is passed to the
    /// plugin's `CreateEpFactories` entry point. See [`PluginSessionOptions::new`]
    /// for pre-factory configuration; ordinary entries are exposed during CreateEp.
    pub fn load(path: impl AsRef<Path>, config: &EpConfig) -> Result<Self> {
        let path = path.as_ref();
        let registration_name = config
            .options
            .get("legacy.registration_name")
            .map(|name| {
                CString::new(name.as_str()).map_err(|_| EpError::EpLoadFailed {
                    path: path.to_path_buf(),
                    reason: "legacy.registration_name contains an interior NUL byte".into(),
                })
            })
            .transpose()?;
        let options = PluginSessionOptions::new(
            config
                .options
                .iter()
                .filter(|(key, _)| key.as_str() != "legacy.registration_name")
                .map(|(key, value)| (key.clone(), value.clone())),
        )?;
        Self::load_with_registration_name(path, registration_name.as_deref(), options)
    }

    fn load_with_registration_name(
        path: &Path,
        registration_name: Option<&CStr>,
        options: PluginSessionOptions,
    ) -> Result<Self> {
        // SAFETY: the caller explicitly selected this native plugin.
        let library = unsafe { PluginLibrary::open(path) }?.with_session_config(options);
        let inner = PluginRuntime::load_from_library(&library, registration_name)?;
        let name = unsafe {
            (*inner.factory).GetName.and_then(|get_name| {
                let name = get_name(inner.factory);
                (!name.is_null()).then(|| CStr::from_ptr(name).to_string_lossy().into_owned())
            })
        }
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|stem| stem.to_str())
                .map_or_else(|| "legacy_ort_ep".into(), |stem| format!("legacy_{stem}"))
        });
        Ok(Self {
            _inner: inner,
            name,
        })
    }
}

impl ExecutionProvider for LegacyOrtEp {
    fn name(&self) -> &str {
        &self.name
    }

    fn device_type(&self) -> onnx_runtime_ir::DeviceType {
        // The plugin-EP ABI does not expose a portable device-type query.
        onnx_runtime_ir::DeviceType::Custom(0)
    }

    fn device_id(&self) -> onnx_runtime_ir::DeviceId {
        onnx_runtime_ir::DeviceId::new(self.device_type(), 0)
    }

    fn initialize(&mut self, _config: &EpConfig) -> Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        _op: &onnx_runtime_ir::Node,
        _opset: u64,
        _shapes: &[onnx_runtime_ir::Shape],
        _input_dtypes: &[onnx_runtime_ir::DataType],
        _layouts: &[onnx_runtime_ir::TensorLayout],
    ) -> KernelMatch {
        KernelMatch::unsupported(
            "legacy ORT plugin EPs select graph subgraphs through PluginExecutionPlan, not individual nodes",
        )
    }

    fn get_kernel(
        &self,
        _op: &onnx_runtime_ir::Node,
        _shapes: &[Vec<usize>],
        _opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        Err(EpError::KernelFailed(format!(
            "{} requires graph-level PluginExecutionPlan compilation before dispatch",
            self.name
        )))
    }

    fn allocate(&self, _size: usize, _alignment: usize) -> Result<DeviceBuffer> {
        Err(EpError::KernelFailed(format!(
            "{} does not expose allocation through the legacy plugin EP ABI",
            self.name
        )))
    }

    fn deallocate(&self, _buffer: DeviceBuffer) -> Result<()> {
        Err(EpError::KernelFailed(format!(
            "{} does not expose deallocation through the legacy plugin EP ABI",
            self.name
        )))
    }

    fn copy(&self, _src: &DeviceBuffer, _dst: &mut DeviceBuffer, _size: usize) -> Result<()> {
        Err(EpError::KernelFailed(format!(
            "{} does not expose copies through the legacy plugin EP ABI",
            self.name
        )))
    }

    fn copy_async(
        &self,
        _src: &DeviceBuffer,
        _dst: &mut DeviceBuffer,
        _size: usize,
    ) -> Result<Fence> {
        Err(EpError::KernelFailed(format!(
            "{} does not expose asynchronous copies through the legacy plugin EP ABI",
            self.name
        )))
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

/// Whether capability discovery may decline the entire graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PluginClaimRequirement {
    AtLeastOneNode,
    AllowNoNodes,
    CompleteTensorBody,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PluginCompilePolicy {
    Ordinary(PluginClaimRequirement),
    ResidentBody,
    #[cfg(feature = "resident-kv-diagnostics")]
    IndependentHostBodies,
}

impl PluginCompilePolicy {
    fn requires_complete_body(self) -> bool {
        self.independent_host_bodies()
            || matches!(
                self,
                Self::Ordinary(PluginClaimRequirement::CompleteTensorBody) | Self::ResidentBody
            )
    }

    fn independent_host_bodies(self) -> bool {
        #[cfg(feature = "resident-kv-diagnostics")]
        if self == Self::IndependentHostBodies {
            return true;
        }
        false
    }
}

#[cfg(feature = "resident-kv-diagnostics")]
fn describe_tensor_body_coverage(graph: &Graph, claims: &[SubgraphClaim]) -> String {
    use std::collections::{BTreeMap, BTreeSet};

    let mut owners = BTreeMap::<_, BTreeSet<usize>>::new();
    let claims: Vec<_> = claims
        .iter()
        .enumerate()
        .map(|(index, claim)| {
            let mut ids = Vec::new();
            for &node in &claim.node_ids {
                owners.entry(node).or_default().insert(index);
                ids.push(node.0);
            }
            ids.sort_unstable();
            ids
        })
        .collect();
    let uncovered: Vec<_> = graph
        .nodes
        .keys()
        .filter(|node| !owners.contains_key(node))
        .map(|node| (node.0, graph.node(node).op_type.as_str()))
        .collect();
    let mut edges = BTreeSet::new();
    let captures = graph.captured_inputs_by_node();
    for (node, targets) in &owners {
        let Some(operation) = graph.try_node(*node) else {
            continue;
        };
        for value in operation
            .input_values()
            .chain(captures.get(node).into_iter().flatten().copied())
        {
            if let Some(sources) = graph.value(value).producer.and_then(|id| owners.get(&id)) {
                for &source in sources {
                    for &target in targets {
                        if source != target {
                            edges.insert((source, target, value.0));
                        }
                    }
                }
            }
        }
    }
    format!(
        " (node IDs by claim: {claims:?}; uncovered (node ID, op): {uncovered:?}; crossing (source claim, target claim, ValueId): {edges:?})"
    )
}

#[cfg(feature = "resident-kv-diagnostics")]
fn validate_independent_host_bodies(graph: &Graph, claims: &[SubgraphClaim]) -> Result<()> {
    let refuse = |reason| {
        EpError::KernelFailed(format!(
            "independent Host tensor-body compile refused: {reason}{}; require disjoint complete claims without cross-claim dependencies",
            describe_tensor_body_coverage(graph, claims)
        ))
    };
    let mut nodes = HashSet::new();
    let mut outputs = HashSet::new();
    for claim in claims {
        if claim.node_ids.is_empty()
            || claim
                .node_ids
                .iter()
                .any(|&node| graph.try_node(node).is_none() || !nodes.insert(node))
        {
            return Err(refuse("empty, invalid, or overlapping node claim"));
        }
        // Claim boundaries are derived from operands and lexical captures.
        // A stage input or immutable initializer has no producer in this graph.
        if claim.input_values.iter().any(|&input| {
            graph.value(input).producer.is_some()
                || !(graph.inputs.contains(&input) || graph.is_constant_initializer(input))
        }) {
            return Err(refuse(
                "a claim reads outside the stage inputs and immutable initializers",
            ));
        }
        if claim
            .output_values
            .iter()
            .any(|&output| !graph.outputs.contains(&output) || !outputs.insert(output))
        {
            return Err(refuse(
                "a claim exports an extra or overlapping stage output",
            ));
        }
    }
    if nodes.len() != graph.nodes.len()
        || !graph.outputs.iter().all(|output| outputs.contains(output))
    {
        return Err(refuse(
            "claims do not cover every node and output of the stage",
        ));
    }
    Ok(())
}

#[cfg(all(test, feature = "resident-kv-diagnostics"))]
mod independent_host_body_tests {
    use super::*;
    use onnx_runtime_ir::{DataType, Node, static_shape};

    #[test]
    fn accepts_complete_independent_claims_and_refuses_incomplete_overlap_or_capture() {
        let mut graph = Graph::new();
        let x = graph.create_named_value("x", DataType::Float32, static_shape([1]));
        let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
        let a = graph.create_named_value("a", DataType::Float32, static_shape([1]));
        let b = graph.create_named_value("b", DataType::Float32, static_shape([1]));
        graph.set_inputs(vec![x, condition]);
        graph.set_outputs(vec![a, b]);
        let left = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![a]));
        let right = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![b]));
        let claims = |graph: &Graph, groups| {
            let mut support = HostSupportInfo::default();
            support.fused_groups = groups;
            support.into_claims(graph, EpId(0))
        };
        validate_independent_host_bodies(&graph, &claims(&graph, vec![vec![left], vec![right]]))
            .unwrap();
        for (groups, message) in [
            (vec![vec![left]], "cover every node and output"),
            (
                vec![vec![left], vec![left, right]],
                "overlapping node claim",
            ),
        ] {
            let error = validate_independent_host_bodies(&graph, &claims(&graph, groups))
                .unwrap_err()
                .to_string();
            assert!(error.contains(message), "{error}");
        }

        let mut body = Graph::new();
        let capture = body.create_named_value("a", DataType::Float32, static_shape([1]));
        let output = body.create_named_value("result", DataType::Float32, static_shape([1]));
        body.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(capture)],
            vec![output],
        ));
        body.set_outputs(vec![output]);
        graph.subgraphs.insert((right, "then_branch".into()), body);
        let error = validate_independent_host_bodies(
            &graph,
            &claims(&graph, vec![vec![left], vec![right]]),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains(&format!("{{(0, 1, {})}}", a.0)), "{error}");
    }
}

impl PluginExecutionPlan {
    /// Load `library_path`, run capability discovery, compile the selected fused
    /// groups, and return the claims plus runnable kernels in the same order.
    /// `host_provider` is the caller's configured CPU workspace source for
    /// foreign Compute scratch callbacks; clones preserve its resource domain.
    pub fn compile(
        graph: &Graph,
        initializer_resolver: Option<&dyn onnx_runtime_ir::graph_rewrite::InitializerResolver>,
        library_path: impl AsRef<Path>,
        registration_name: Option<&CStr>,
        host_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        // SAFETY: the execution provider library is explicitly configured as
        // trusted native code, as required by the plugin compiler.
        let library = unsafe { PluginLibrary::open(library_path.as_ref()) }?;
        Self::compile_with_device_label(
            graph,
            initializer_resolver,
            &library,
            registration_name,
            "plugin",
            host_provider,
            PluginClaimRequirement::AtLeastOneNode,
        )
    }

    /// Like [`Self::compile`], but uses `device_label` in fused-dispatch trace spans.
    pub fn compile_with_device_label(
        graph: &Graph,
        initializer_resolver: Option<&dyn onnx_runtime_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
        requirement: PluginClaimRequirement,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        Self::compile_checked(
            graph,
            initializer_resolver,
            library,
            registration_name,
            device_label.into(),
            host_provider,
            PluginCompilePolicy::Ordinary(requirement),
        )
    }

    /// Compile one complete tensor body without CPU fallback or splitting the
    /// expert across independently claimed regions. Validate coverage before
    /// invoking plugin Compile; runtime input declarations are prepared by the caller.
    pub fn compile_tensor_body(
        graph: &Graph,
        initializer_resolver: Option<&dyn onnx_runtime_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<(SubgraphClaim, PluginCompiledKernel)> {
        let (mut claims, plan) = Self::compile_checked(
            graph,
            initializer_resolver,
            library,
            registration_name,
            device_label.into(),
            host_provider,
            PluginCompilePolicy::Ordinary(PluginClaimRequirement::CompleteTensorBody),
        )?;
        let kernel = plan.kernel(0).ok_or_else(|| EpError::KernelFailed(
            "complete plugin tensor body has no compiled kernel; rebuild the plugin's compile callbacks".into()
        ))?;
        Ok((claims.remove(0), kernel))
    }

    /// Compile each independent Host claim of a complete diagnostic stage.
    /// Return the exact claim boundaries and pinned kernels.
    #[cfg(feature = "resident-kv-diagnostics")]
    #[doc(hidden)]
    pub fn audit_compile_independent_host_bodies(
        graph: &Graph,
        initializer_resolver: Option<&dyn onnx_runtime_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: &str,
        host_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<Vec<(SubgraphClaim, PluginCompiledKernel)>> {
        let (claims, plan) = Self::compile_checked(
            graph,
            initializer_resolver,
            library,
            registration_name,
            device_label.into(),
            host_provider,
            PluginCompilePolicy::IndependentHostBodies,
        )?;
        claims
            .into_iter()
            .enumerate()
            .map(|(index, claim)| {
                let kernel = plan.kernel(index).ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "independent Host claim {:?} has no compiled kernel; check provider Compile outputs",
                        claim.node_ids
                    ))
                })?;
                Ok((claim, kernel))
            })
            .collect()
    }

    fn compile_resident_reader(
        graph: &Graph,
        library: &PluginLibrary,
        host_provider: Arc<dyn ExecutionProvider>,
        api: resident_kv::Api,
    ) -> Result<Option<(SubgraphClaim, PluginCompiledKernel)>> {
        let Some((claim, kernel)) = Self::compile_resident_body(graph, library, host_provider)?
        else {
            return Ok(None);
        };
        // The compiled kernel stays private to the negotiated pair. In particular
        // it cannot be obtained through the ordinary stateless Device entry point.
        let reader = resident_kv::Reader::prefix(kernel.shared.info, 0);
        match unsafe { (api.describe_reader)(&reader) } {
            0 => Ok(None),
            1 => Ok(Some((claim, kernel))),
            status => Err(device::kernel_error(format!(
                "resident KV SDK reader proof returned invalid status {status}; use ordinary buffers or update the plugin"
            ))),
        }
    }

    fn compile_resident_body(
        graph: &Graph,
        library: &PluginLibrary,
        host_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<Option<(SubgraphClaim, PluginCompiledKernel)>> {
        let (mut claims, plan) = Self::compile_checked(
            graph,
            None,
            library,
            None,
            "resident KV tensor body".into(),
            host_provider,
            PluginCompilePolicy::ResidentBody,
        )?;
        if claims.is_empty() {
            return Ok(None);
        }
        let kernel = plan.kernel(0).ok_or_else(|| {
            device::kernel_error(
                "resident KV compilation returned a claim with no kernel; update the plugin",
            )
        })?;
        Ok(Some((claims.remove(0), kernel)))
    }

    fn compile_checked(
        graph: &Graph,
        initializer_resolver: Option<&dyn onnx_runtime_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: String,
        host_provider: Arc<dyn ExecutionProvider>,
        policy: PluginCompilePolicy,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        let resident_body = policy == PluginCompilePolicy::ResidentBody;
        if host_provider.device_type() != onnx_runtime_ir::DeviceType::Cpu {
            return Err(EpError::KernelFailed(format!(
                "plugin Host scratch source must be a CPU execution provider, got {:?}; pass this session’s configured Host provider",
                host_provider.device_id()
            )));
        }
        let device_label: Arc<str> = Arc::from(device_label);
        let mut support = HostSupportInfo::default();
        let library_path = &library.path;
        let mut runtime = PluginRuntime::load_from_library(library, registration_name)?;
        if policy.independent_host_bodies() && runtime.device.is_some() {
            return Err(EpError::KernelFailed(
                "independent tensor-body diagnostics require a Host plugin; use the original single-claim Device compiler for Device placement".into(),
            ));
        }
        let declined = |runtime| {
            Ok((
                Vec::new(),
                Self {
                    inner: Arc::new(runtime),
                    kernels: Vec::new(),
                },
            ))
        };
        if resident_body && runtime.device.is_none() {
            return declined(runtime);
        }
        let device_contract = runtime
            .device
            .as_ref()
            .map(|_| device::Partition::new(graph))
            .transpose()?;
        let host = HostGraph::new(
            graph,
            host_provider.resource_domain().cloned(),
            initializer_resolver,
        )
        .map_err(|reason| EpError::EpLoadFailed {
            path: library_path.to_path_buf(),
            reason,
        })?;

        // SAFETY: The EP pointer and graph projection are valid for the duration
        // of the call. The plugin fills only the support-info object we pass.
        let status = unsafe {
            let get_capability = (*runtime.ep).GetCapability.ok_or_else(|| EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: "OrtEp.GetCapability is null; fix by using a plugin EP that implements capability discovery".into(),
            })?;
            get_capability(
                runtime.ep,
                host.as_ort_graph(),
                &mut support as *mut HostSupportInfo as *mut ort::OrtEpGraphSupportInfo,
            )
        };
        check_status(library_path, "OrtEp.GetCapability", status)?;
        support.exclude_runtime_artifacts(graph)?;
        if device_contract.is_some()
            && !graph.initializers.is_empty()
            && !support.owns_initializers_for_complete_claim()
        {
            if resident_body {
                return declined(runtime);
            }
            return Err(device::kernel_error(
                "Device initializers require one complete claim with drop_constant_initializers; select a plugin that owns initializer storage after Compile",
            ));
        }
        let mut claims = support.into_claims(graph, EpId(0));
        if device_contract.is_some() {
            for claim in &mut claims {
                claim
                    .input_values
                    .retain(|id| !graph.initializers.contains_key(id));
            }
        }
        if device_contract.is_some()
            && (claims.len() != 1
                || claims[0].node_ids.len() != graph.nodes.len()
                || claims[0].node_ids.iter().copied().collect::<HashSet<_>>()
                    != graph.nodes.keys().collect::<HashSet<_>>()
                || claims[0].input_values != graph.inputs
                || claims[0].output_values != graph.outputs)
        {
            if resident_body {
                return declined(runtime);
            }
            return Err(device::kernel_error(
                "the plugin did not claim the complete graph with the same I/O order; select a complete device claim without CPU fallback",
            ));
        }
        if claims.is_empty() {
            if policy == PluginCompilePolicy::Ordinary(PluginClaimRequirement::AllowNoNodes)
                || (!policy.requires_complete_body()
                    && graph.nodes.values().any(|node| node.has_runtime_artifact()))
            {
                // Existing opaque nodes remain independently owned. There is
                // no new Compile work, not an authorization to re-wrap them.
                return Ok((
                    claims,
                    Self {
                        inner: Arc::new(runtime),
                        kernels: Vec::new(),
                    },
                ));
            }
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason:
                    "plugin loaded but GetCapability claimed no nodes; fix by selecting a model/operator set the plugin supports or using a different provider"
                        .into(),
            });
        }

        #[cfg(feature = "resident-kv-diagnostics")]
        if policy.independent_host_bodies() {
            validate_independent_host_bodies(graph, &claims)?;
        }
        if policy.requires_complete_body() && !policy.independent_host_bodies() {
            let complete = claims.len() == 1 && {
                let nodes: HashSet<_> = claims[0].node_ids.iter().copied().collect();
                nodes.len() == claims[0].node_ids.len()
                    && nodes.len() == graph.nodes.len()
                    && graph.nodes.keys().all(|id| nodes.contains(&id))
            };
            if !complete {
                #[cfg(feature = "resident-kv-diagnostics")]
                let coverage = describe_tensor_body_coverage(graph, &claims);
                #[cfg(not(feature = "resident-kv-diagnostics"))]
                let coverage = "";
                return Err(EpError::KernelFailed(format!(
                    "plugin tensor body requires one complete claim for {} nodes, got {} claims{coverage}; select a provider that supports the whole tensor body instead of CPU fallback or split execution",
                    graph.nodes.len(),
                    claims.len()
                )));
            }
        }

        // Decide allocation from the actual boundary before Compile creates
        // native compute infos. The ordinary ORT GetOutput callback already
        // supports concrete dimensions supplied by Compute.
        let output_allocations = claims
            .iter()
            .map(|claim| output_allocation::kernel_sized_dtypes(graph, claim))
            .collect::<Result<Vec<_>>>()?;

        let compile = unsafe { (*runtime.ep).Compile }.ok_or_else(|| EpError::EpLoadFailed {
            path: library_path.to_path_buf(),
            reason:
                "OrtEp.Compile is null; fix by using a plugin EP that returns OrtNodeComputeInfo for claimed subgraphs"
                    .into(),
        })?;

        let mut subgraphs = Vec::with_capacity(claims.len());
        let mut fused_nodes = Vec::with_capacity(claims.len());
        let mut input_bindings = Vec::with_capacity(claims.len());
        for (index, claim) in claims.iter_mut().enumerate() {
            let mut compile_claim = claim.clone();
            let mut subgraph = HostGraph::new_for_claim(
                graph,
                claim,
                host.resource_domain.clone(),
                initializer_resolver,
            )
            .map_err(|reason| EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason,
            })?;
            let bindings = if device_contract.is_none() && policy.requires_complete_body() {
                let (compiled, bindings) = subgraph.bind_complete_claim(graph, claim)?;
                compile_claim = compiled;
                bindings
            } else {
                Vec::new()
            };
            input_bindings.push(bindings);
            subgraphs.push(subgraph);

            fused_nodes.push(
                HostNode::fused(graph, &compile_claim, index).map_err(|reason| {
                    EpError::EpLoadFailed {
                        path: library_path.to_path_buf(),
                        reason,
                    }
                })?,
            );
        }
        let mut graph_ptrs: Vec<*const ort::OrtGraph> =
            subgraphs.iter().map(HostGraph::as_ort_graph).collect();
        let mut fused_ptrs: Vec<*const ort::OrtNode> = fused_nodes
            .iter()
            .map(|node| (&**node as *const HostNode).cast::<ort::OrtNode>())
            .collect();
        let mut infos: Vec<*mut ort::OrtNodeComputeInfo> = vec![ptr::null_mut(); claims.len()];
        let mut ep_context_nodes: Vec<*mut ort::OrtNode> = vec![ptr::null_mut(); claims.len()];

        let batch = if policy.independent_host_bodies() {
            1
        } else {
            claims.len()
        };
        let mut status = ptr::null_mut();
        let mut failed_claim = None;
        for start in (0..claims.len()).step_by(batch) {
            let range = start..start + batch;
            // SAFETY: All arrays point to `batch` live entries, and graph
            // projections remain alive until Compile returns.
            status = unsafe {
                compile(
                    runtime.ep,
                    graph_ptrs[range.clone()].as_mut_ptr(),
                    fused_ptrs[range.clone()].as_mut_ptr(),
                    batch,
                    infos[range.clone()].as_mut_ptr(),
                    ep_context_nodes[range].as_mut_ptr(),
                )
            };
            if !status.is_null() {
                failed_claim = policy.independent_host_bodies().then_some(start);
                break;
            }
        }
        // Retain payloads requested during Compile before any error path can
        // release partially created compute infos.
        for subgraph in &subgraphs {
            subgraph.retain_initializer_owners(&mut runtime.initializer_owners);
        }
        runtime.compute_infos = infos
            .iter()
            .copied()
            .filter(|info| !info.is_null())
            .collect();
        let operation = failed_claim.map(|index| format!("OrtEp.Compile Host claim #{index}"));
        check_status(
            library_path,
            operation.as_deref().unwrap_or("OrtEp.Compile"),
            status,
        )?;
        if infos.iter().any(|info| info.is_null()) {
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason:
                    "OrtEp.Compile returned a null OrtNodeComputeInfo; fix the plugin compile implementation"
                        .into(),
            });
        }
        let inner = Arc::new(runtime);
        let semantic_api = semantic_state::load(inner.lib.as_ref());
        let mut kernels = Vec::with_capacity(infos.len());
        for (index, info) in infos.into_iter().enumerate() {
            // SAFETY: info is this pinned image's live, non-null Compile result.
            let semantic_state = unsafe { semantic_state::query(&semantic_api, info) };
            // Only the private resident-body path defers effect admission
            // to the SDK. Those kernels cannot run before the pair opens.
            if device_contract.is_some() && !resident_body {
                semantic_state.require_stateless()?;
            }
            let create_state = unsafe { (*info).CreateState }.ok_or_else(|| EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: format!(
                    "OrtNodeComputeInfo[{index}].CreateState is null; fix the plugin compute-info callbacks"
                ),
            })?;
            let compute = unsafe { (*info).Compute }.ok_or_else(|| EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: format!(
                    "OrtNodeComputeInfo[{index}].Compute is null; fix the plugin compute-info callbacks"
                ),
            })?;
            kernels.push(Arc::new(PluginKernelShared {
                runtime: Arc::clone(&inner),
                host_provider: host_provider.clone(),
                resource_domain: host.resource_domain.clone(),
                scratch_peak: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                input_bindings: std::mem::take(&mut input_bindings[index]),
                info,
                semantic_state,
                create_state,
                compute_context: fused_nodes[index].compute_context(),
                compute,
                release_state: unsafe { (*info).ReleaseState },
                states: Mutex::new(HashMap::new()),
                index,
                calls: AtomicU64::new(0),
                device_label: Arc::clone(&device_label),
                dynamic_output_dtypes: output_allocations[index].clone(),
                device_contract: device_contract.clone(),
            }));
        }
        Ok((claims, Self { inner, kernels }))
    }

    /// Return a runnable kernel for the claim at `index`.
    pub fn kernel(&self, index: usize) -> Option<PluginCompiledKernel> {
        self.kernels.get(index).map(|shared| PluginCompiledKernel {
            shared: Arc::clone(shared),
        })
    }

    /// Number of fused subgraph compute calls observed through this plan.
    pub fn compute_calls(&self) -> u64 {
        self.kernels
            .iter()
            .map(|kernel| kernel.calls.load(Ordering::Relaxed))
            .sum()
    }
}

impl<'view, 'graph> OrtGraphView<'view, 'graph> {
    /// Wrap an immutable cached graph lens for ABI projection.
    pub fn new(view: &'view GraphView<'graph>) -> Self {
        Self { view }
    }

    /// Ask a native Rust EP which subgraphs it can handle.
    ///
    /// Supported nodes are fused into deterministic, **convex** partitions.
    /// Adjacent supported nodes are co-partitioned only when the merge keeps
    /// every claim convex, so no directed path leaves a claim, passes through an
    /// excluded node, and re-enters it. Unsupported nodes and merges that would
    /// break convexity split the region into several claims, preserving ORT's
    /// `GetCapability` schedulability contract rather than flattening by EP.
    pub fn query_capabilities(&self, ep: &dyn ExecutionProvider) -> Result<Vec<SubgraphClaim>> {
        self.query_capabilities_filtered(ep, |_, _| true)
    }

    /// Like [`Self::query_capabilities`], but additionally requires every claimed
    /// node to satisfy `node_admissible`.
    ///
    /// The predicate is applied *before* convex partitioning, so a rejected node
    /// is excluded from the supported set and ORT partitions *around* it — the
    /// rest of the graph can still be claimed. This is the correct granularity
    /// for graph-level admissibility constraints that a per-op `supports_op`
    /// cannot express (e.g. a plugin whose compile path cannot route a node's
    /// weight-initializer inputs): declining the node here keeps it out of every
    /// convex claim rather than dropping a whole partition after the fact.
    pub fn query_capabilities_filtered<F>(
        &self,
        ep: &dyn ExecutionProvider,
        mut node_admissible: F,
    ) -> Result<Vec<SubgraphClaim>>
    where
        F: FnMut(NodeIndex, bool) -> bool,
    {
        let graph_claims = crate::GraphKernelClaims::query(ep, self.view.graph())?;
        let supported: Vec<_> = self
            .view
            .nodes()
            .filter(|&node| {
                let graph_kernel = graph_claims.contains(self.view.node(node).id);
                if !node_admissible(node, graph_kernel) {
                    return false;
                }
                let opset = self
                    .view
                    .graph()
                    .effective_opset(self.view.node(node))
                    .unwrap_or(0);
                graph_kernel || ep.supports_node(self.view, node, opset).is_supported()
            })
            .collect();
        if supported.is_empty() {
            return Ok(Vec::new());
        }

        let node_count = self.view.nodes().len();
        let mut membership = vec![false; node_count];
        for node in supported {
            membership[node.as_usize()] = true;
        }
        Ok(self.group_claimed_nodes(&membership, UnionFind::new(node_count)))
    }

    /// Coalesce already admitted, disjoint claims for the same provider.
    /// Each source claim stays intact and the condensed graph stays acyclic.
    /// The caller must revalidate the compiled boundary of expanded claims.
    pub fn coalesce_claims(&self, claims: &[SubgraphClaim]) -> Option<Vec<SubgraphClaim>> {
        let count = self.view.nodes().len();
        let mut membership = vec![false; count];
        let mut partitions = UnionFind::new(count);
        let ep = claims.first()?.ep_id;
        for claim in claims {
            if claim.ep_id != ep || claim.meta_def.is_some() {
                return None;
            }
            let (first, rest) = claim.node_ids.split_first()?;
            let first = self.view.node_index(*first)?.as_usize();
            if std::mem::replace(&mut membership[first], true) {
                return None;
            }
            for &node in rest {
                let node = self.view.node_index(node)?.as_usize();
                if std::mem::replace(&mut membership[node], true) {
                    return None;
                }
                partitions.union(first, node);
            }
        }
        if !self.condensed_graph_is_acyclic(&partitions) {
            return None;
        }
        let mut grouped = self.group_claimed_nodes(&membership, partitions);
        for claim in &mut grouped {
            claim.ep_id = ep;
        }
        Some(grouped)
    }

    fn group_claimed_nodes(
        &self,
        membership: &[bool],
        mut partitions: UnionFind,
    ) -> Vec<SubgraphClaim> {
        // Fuse adjacent supported nodes, but only when the merge keeps the
        // partition convex. Two supported nodes may share a claim only if
        // merging their partitions introduces no directed path that leaves the
        // claim, passes through an excluded (e.g. unsupported) node, and
        // re-enters it. Such a non-convex partition would form a dependency
        // cycle with the excluded node and be unschedulable.
        for node in self.view.nodes() {
            if !membership[node.as_usize()] {
                continue;
            }
            for &output in self.view.node_outputs(node).iter().flatten() {
                for neighbor in self.view.dependent_nodes(output) {
                    if !membership[neighbor.as_usize()]
                        || partitions.find(node.as_usize()) == partitions.find(neighbor.as_usize())
                    {
                        continue;
                    }
                    if self.merge_preserves_convexity(&partitions, node, neighbor) {
                        partitions.union(node.as_usize(), neighbor.as_usize());
                    }
                }
            }
        }

        // Emit one claim per partition, ordered by first (topological) node and
        // with deterministic node membership.
        let mut order = Vec::new();
        let mut components: HashMap<usize, Vec<NodeIndex>> = HashMap::new();
        for node in self.view.nodes() {
            if !membership[node.as_usize()] {
                continue;
            }
            let root = partitions.find(node.as_usize());
            let component = components.entry(root).or_default();
            if component.is_empty() {
                order.push(root);
            }
            component.push(node);
        }
        order
            .into_iter()
            .map(|root| {
                let mut component = components.remove(&root).expect("root has a component");
                component.sort_unstable();
                self.claim_for_component(&component)
            })
            .collect()
    }

    /// Whether fusing the partitions containing `left` and `right` keeps every
    /// claim convex, i.e. the condensed graph (partition representatives as
    /// vertices, cross-partition value dependencies as edges) stays acyclic. A
    /// cycle would mean a directed path leaves the fused claim and returns to
    /// it, which is unschedulable.
    fn merge_preserves_convexity(
        &self,
        partitions: &UnionFind,
        left: NodeIndex,
        right: NodeIndex,
    ) -> bool {
        let mut trial = partitions.clone();
        trial.union(left.as_usize(), right.as_usize());
        self.condensed_graph_is_acyclic(&trial)
    }

    /// Kahn's algorithm over the condensed graph whose vertices are the current
    /// partition representatives and whose edges follow the original graph's
    /// value dependencies across partitions.
    fn condensed_graph_is_acyclic(&self, partitions: &UnionFind) -> bool {
        let mut edges: HashSet<(usize, usize)> = HashSet::new();
        let mut successors: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut in_degree: HashMap<usize, usize> = HashMap::new();

        for node in self.view.nodes() {
            in_degree
                .entry(partitions.find(node.as_usize()))
                .or_insert(0);
        }
        for node in self.view.nodes() {
            let from = partitions.find(node.as_usize());
            for &output in self.view.node_outputs(node).iter().flatten() {
                for consumer in self.view.dependent_nodes(output) {
                    let to = partitions.find(consumer.as_usize());
                    if from != to && edges.insert((from, to)) {
                        successors.entry(from).or_default().push(to);
                        *in_degree.entry(to).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut ready: Vec<usize> = in_degree
            .iter()
            .filter(|&(_, &degree)| degree == 0)
            .map(|(&vertex, _)| vertex)
            .collect();
        let mut resolved = 0usize;
        while let Some(vertex) = ready.pop() {
            resolved += 1;
            if let Some(children) = successors.get(&vertex) {
                for &child in children {
                    let degree = in_degree.get_mut(&child).expect("edge target is a vertex");
                    *degree -= 1;
                    if *degree == 0 {
                        ready.push(child);
                    }
                }
            }
        }
        resolved == in_degree.len()
    }

    fn claim_for_component(&self, nodes: &[NodeIndex]) -> SubgraphClaim {
        let mut membership = vec![false; self.view.nodes().len()];
        for &node in nodes {
            membership[node.as_usize()] = true;
        }
        let mut inputs = Vec::<ValueIndex>::new();
        let mut outputs = Vec::<ValueIndex>::new();
        for &node in nodes {
            for input in self.view.node_dependencies(node) {
                if self
                    .view
                    .producer(input)
                    .is_none_or(|producer| !membership[producer.as_usize()])
                    && !inputs.contains(&input)
                {
                    inputs.push(input);
                }
            }
            for &output in self.view.node_outputs(node).iter().flatten() {
                let crosses_partition = self
                    .view
                    .dependent_nodes(output)
                    .any(|user| !membership[user.as_usize()]);
                if (crosses_partition || self.view.value(output).is_graph_output)
                    && !outputs.contains(&output)
                {
                    outputs.push(output);
                }
            }
        }
        SubgraphClaim {
            ep_id: EpId(0),
            node_ids: nodes.iter().map(|&node| self.view.node_id(node)).collect(),
            input_values: inputs
                .into_iter()
                .map(|value| self.view.value_id(value))
                .collect(),
            output_values: outputs
                .into_iter()
                .map(|value| self.view.value_id(value))
                .collect(),
            meta_def: None,
        }
    }

    /// Load an ORT plugin-EP dynamic library and run its `GetCapability` method.
    ///
    /// The plugin sees this graph as an `OrtGraph` and reports fused node groups
    /// via `OrtEpGraphSupportInfo_AddNodesToFuse`. This does not compile or run
    /// the groups; it is the Stage-1 capability discovery boundary.
    pub fn query_plugin_capabilities(
        &self,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        initializer_resolver: Option<&dyn onnx_runtime_ir::graph_rewrite::InitializerResolver>,
    ) -> Result<Vec<SubgraphClaim>> {
        let graph = self.view.graph();
        let host = HostGraph::new(graph, None, initializer_resolver).map_err(|reason| {
            EpError::EpLoadFailed {
                path: library.path.clone(),
                reason,
            }
        })?;
        // Capability-only and compiled paths use the same configured factory,
        // Host-device arrays and RAII teardown, including callback failures.
        let runtime = PluginRuntime::load_from_library(library, registration_name)?;
        let mut support = HostSupportInfo::default();
        let status = unsafe {
            let get_capability = (*runtime.ep).GetCapability.ok_or_else(|| EpError::EpLoadFailed {
                path: library.path.clone(),
                reason: "OrtEp.GetCapability is null; use a plugin that implements graph capability discovery".into(),
            })?;
            get_capability(
                runtime.ep,
                host.as_ort_graph(),
                &mut support as *mut HostSupportInfo as *mut ort::OrtEpGraphSupportInfo,
            )
        };
        check_status(&library.path, "OrtEp.GetCapability", status)?;
        Ok(support.into_claims(graph, EpId(0)))
    }
}
