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

use nxrt_ir::{Graph, GraphView, NodeId, NodeIndex, ValueId, ValueIndex};
use nxrt_ort_sys as ort;

use crate::error::{EpError, Result};
use crate::kernel::{Kernel, KernelMatch};
use crate::provider::{DeviceBuffer, EpConfig, EpId, ExecutionProvider, Fence};
mod code;
pub mod cuda_plugin;
mod device;
pub mod extensions;
mod ffi_helpers;
mod governed;
mod host;
pub mod input_backing;
mod memory_info;
pub mod model_function;
pub mod native_arena;
mod native_spec;
mod output_allocation;
pub mod resources;
mod runtime;
mod semantic_state;
mod session_options;
pub use governed::{ForeignDeviceGovernor, GovernedDeviceMemory, GovernedDeviceV1};
pub use native_spec::{
    HostPluginPlacement, NativePluginProfile, NativePluginSpec, PluginDeviceEnumeration,
    PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
};
pub use session_options::PluginSessionOptions;
pub use session_options::STAGED_DEVICE_PARTITIONS;

/// Native-only factory export. On failure return a host status and leave the
/// output null; on success return one factory with a `ReleaseEpFactory` export.
pub const GOVERNED_FACTORY_V1: &[u8] = b"nxrt_ep_create_governed_factory_v1";

/// Optional graph-independent CUDA legacy-stream fence and range validation.
/// `(0, 0)` requests a fence without validation. Errors use the supplied host API.
pub const CUDA_LEGACY_STREAM_FENCE_V1: &[u8] = b"nxrt_ep_cuda_legacy_stream_fence_v1\0";
pub type CreateTransportStatus =
    unsafe extern "C" fn(ort::OrtErrorCode, *const std::ffi::c_char) -> *mut ort::OrtStatus;
pub type CudaLegacyStreamFenceV1 =
    unsafe extern "C" fn(CreateTransportStatus, u32, usize, usize) -> *mut ort::OrtStatus;

/// V1 factory construction with a borrowed, device-bound host lease context.
pub type CreateGovernedFactoryV1 = unsafe extern "C" fn(
    *const GovernedDeviceV1,
    *const std::ffi::c_char,
    *const nxrt_ort_sys::OrtApiBase,
    *mut *mut nxrt_ort_sys::OrtEpFactory,
) -> *mut nxrt_ort_sys::OrtStatus;
pub mod shared_tensor;
mod weights;

pub use device::{
    CapturedDeviceInvocation, PluginDeviceAlias, PluginDeviceInput, PluginDeviceOutput,
    PluginDeviceTensor, PluginOutputDisposition,
};
use host::{HostGraph, HostNode, HostSupportInfo, check_status};
pub use runtime::{PluginCompiledKernel, PreparedDeviceInvocation};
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

    fn find_mut(&mut self, mut node: usize) -> usize {
        while self.parent[node] != node {
            let grand = self.parent[self.parent[node]];
            self.parent[node] = grand;
            node = grand;
        }
        node
    }

    fn union(&mut self, a: usize, b: usize) {
        let (root_a, root_b) = (self.find_mut(a), self.find_mut(b));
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
        self.union_into(root, child);
    }

    fn union_into(&mut self, root: usize, child: usize) {
        debug_assert_eq!(self.parent[root], root);
        debug_assert_eq!(self.parent[child], child);
        debug_assert_ne!(root, child);
        self.parent[child] = root;
        self.size[root] += self.size[child];
    }
}

/// Incremental condensed DAG with a dynamic topological order over active
/// partition representatives.
///
/// Contracting an existing edge `u -> v` introduces a cycle if and only if
/// there is another directed path `u -> w -> ... -> v` of length >= 2. Keeping
/// a valid topological order `pos` lets the check prune every vertex with
/// `pos[x] >= pos[v]`, and either `out_degree(u) == 1` or `in_degree(v) == 1`
/// resolves both the cycle check and the topological order update in O(1).
struct CondensedDag {
    partitions: UnionFind,
    out_edges: Vec<HashSet<usize>>,
    in_edges: Vec<HashSet<usize>>,
    order: Vec<Option<usize>>,
    pos: Vec<usize>,
    visited_stamp: Vec<u32>,
    stamp: u32,
    dfs_stack: Vec<usize>,
    reorder_slots: Vec<usize>,
    b_nodes: Vec<usize>,
    f_nodes: Vec<usize>,
}

impl CondensedDag {
    fn from_partitions(view: &GraphView<'_>, mut partitions: UnionFind) -> Option<Self> {
        let count = view.nodes().len();
        let mut out_edges = vec![HashSet::new(); count];
        let mut in_edges = vec![HashSet::new(); count];
        let mut active = vec![false; count];
        let mut active_count = 0usize;

        for node in view.nodes() {
            let rep = partitions.find_mut(node.as_usize());
            if !active[rep] {
                active[rep] = true;
                active_count += 1;
            }
        }
        for node in view.nodes() {
            let from = partitions.find_mut(node.as_usize());
            for &output in view.node_outputs(node).iter().flatten() {
                for consumer in view.dependent_nodes(output) {
                    let to = partitions.find_mut(consumer.as_usize());
                    if from != to && out_edges[from].insert(to) {
                        in_edges[to].insert(from);
                    }
                }
            }
        }

        // One Kahn pass checks acyclicity and initializes the dynamic
        // topological order.
        let mut in_degree = vec![0usize; count];
        let mut ready = Vec::new();
        for rep in 0..count {
            if active[rep] {
                let deg = in_edges[rep].len();
                in_degree[rep] = deg;
                if deg == 0 {
                    ready.push(rep);
                }
            }
        }
        let mut order = Vec::with_capacity(active_count);
        let mut pos = vec![0usize; count];
        while let Some(vertex) = ready.pop() {
            pos[vertex] = order.len();
            order.push(Some(vertex));
            for &child in &out_edges[vertex] {
                in_degree[child] -= 1;
                if in_degree[child] == 0 {
                    ready.push(child);
                }
            }
        }
        if order.len() != active_count {
            return None;
        }

        Some(Self {
            partitions,
            out_edges,
            in_edges,
            order,
            pos,
            visited_stamp: vec![0; count],
            stamp: 0,
            dfs_stack: Vec::new(),
            reorder_slots: Vec::new(),
            b_nodes: Vec::new(),
            f_nodes: Vec::new(),
        })
    }

    /// Merge the partitions containing `left` and `right` (connected by a
    /// directed edge `left -> right`) if and only if the merge keeps the
    /// condensed graph acyclic.
    fn try_merge(&mut self, left: NodeIndex, right: NodeIndex) -> bool {
        let u = self.partitions.find_mut(left.as_usize());
        let v = self.partitions.find_mut(right.as_usize());
        if u == v {
            return false;
        }

        let u_pos = self.pos[u];
        let v_pos = self.pos[v];
        debug_assert!(u_pos < v_pos, "condensed edge u -> v violates topo order");

        let deg_u = self.out_edges[u].len() + self.in_edges[u].len();
        let deg_v = self.out_edges[v].len() + self.in_edges[v].len();
        let (winner, absorbed) = if deg_u > deg_v || (deg_u == deg_v && u < v) {
            (u, v)
        } else {
            (v, u)
        };

        if self.out_edges[u].len() == 1 {
            // `u` has no outgoing edge other than `u -> v`, so no node in
            // `(u_pos, v_pos)` is reachable from `u`.
            self.order[u_pos] = None;
            self.order[v_pos] = Some(winner);
            self.pos[winner] = v_pos;
        } else if self.in_edges[v].len() == 1 {
            // `v` has no incoming edge other than `u -> v`, so no node in
            // `(u_pos, v_pos)` can reach `v`.
            self.order[v_pos] = None;
            self.order[u_pos] = Some(winner);
            self.pos[winner] = u_pos;
        } else {
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp == 0 {
                self.visited_stamp.fill(0);
                self.stamp = 1;
            }
            let stamp = self.stamp;
            self.dfs_stack.clear();
            for &w in &self.out_edges[u] {
                if w != v && self.pos[w] < v_pos && self.visited_stamp[w] != stamp {
                    self.visited_stamp[w] = stamp;
                    self.dfs_stack.push(w);
                }
            }
            let has_forward = !self.dfs_stack.is_empty();
            while let Some(curr) = self.dfs_stack.pop() {
                for &next in &self.out_edges[curr] {
                    if next == v {
                        return false;
                    }
                    if self.pos[next] < v_pos && self.visited_stamp[next] != stamp {
                        self.visited_stamp[next] = stamp;
                        self.dfs_stack.push(next);
                    }
                }
            }
            if !has_forward {
                self.order[u_pos] = None;
                self.order[v_pos] = Some(winner);
                self.pos[winner] = v_pos;
            } else {
                // Partition active nodes in `(u_pos, v_pos)` into `B` (not
                // reachable from `u`) and `F` (reachable from `u`), then place
                // `B, winner, F` into the occupied slots `[u_pos, v_pos)` and
                // release `v_pos`.
                self.reorder_slots.clear();
                self.b_nodes.clear();
                self.f_nodes.clear();
                self.reorder_slots.push(u_pos);
                for slot in (u_pos + 1)..v_pos {
                    if let Some(node) = self.order[slot] {
                        self.reorder_slots.push(slot);
                        if self.visited_stamp[node] == stamp {
                            self.f_nodes.push(node);
                        } else {
                            self.b_nodes.push(node);
                        }
                    }
                }
                self.order[v_pos] = None;
                let mut slot_iter = self.reorder_slots.iter().copied();
                for &node in &self.b_nodes {
                    let slot = slot_iter.next().expect("slot count matches active nodes");
                    self.order[slot] = Some(node);
                    self.pos[node] = slot;
                }
                let winner_slot = slot_iter.next().expect("slot count matches active nodes");
                self.order[winner_slot] = Some(winner);
                self.pos[winner] = winner_slot;
                for &node in &self.f_nodes {
                    let slot = slot_iter.next().expect("slot count matches active nodes");
                    self.order[slot] = Some(node);
                    self.pos[node] = slot;
                }
                debug_assert!(slot_iter.next().is_none());
            }
        }

        // Contract edge `(u, v)` and redirect `absorbed`'s incident edges onto
        // `winner` (small-to-large).
        self.out_edges[u].remove(&v);
        self.in_edges[v].remove(&u);
        self.partitions.union_into(winner, absorbed);

        let moved_out = std::mem::take(&mut self.out_edges[absorbed]);
        for succ in moved_out {
            self.in_edges[succ].remove(&absorbed);
            if succ != winner && self.out_edges[winner].insert(succ) {
                self.in_edges[succ].insert(winner);
            }
        }
        let moved_in = std::mem::take(&mut self.in_edges[absorbed]);
        for pred in moved_in {
            self.out_edges[pred].remove(&absorbed);
            if pred != winner && self.in_edges[winner].insert(pred) {
                self.out_edges[pred].insert(winner);
            }
        }
        true
    }

    fn into_partitions(self) -> UnionFind {
        self.partitions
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

/// Result of asking an ORT plugin EP factory whether a cached `EPContext`
/// compatibility string is still valid for the current hardware/driver/SDK.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PluginModelCompatibility {
    /// Cached model is optimal for the current device/EP.
    Optimal,
    /// Cached model can still run, though recompiling may improve performance.
    PreferRecompilation,
    /// Cached model is not compatible and must be recompiled.
    Unsupported,
    /// Plugin factory does not implement `ValidateCompiledModelCompatibilityInfo`.
    Unavailable,
}

/// Metadata for a single `com.microsoft::EPContext` node emitted by an ORT
/// plugin EP during `OrtEp::Compile` when `ep.context_enable=1`.
#[derive(Clone, Debug)]
pub struct PluginEpContextNode {
    pub name: String,
    pub op_type: String,
    pub domain: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attributes: Vec<(String, nxrt_ir::Attribute)>,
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
    ep_context_nodes: Vec<Option<PluginEpContextNode>>,
    compatibility_info: Option<String>,
}

enum PluginPlanFactory<'a> {
    Library(&'a PluginLibrary, Option<&'a CStr>),
    Cuda(&'a cuda_plugin::CudaPluginFactoryHandle),
}

/// A pinned native plugin image shared by one provider's compile and allocation paths.
#[derive(Clone)]
pub struct PluginLibrary {
    path: std::path::PathBuf,
    image: Arc<code::NativeCodeImage>,
    session_options: PluginSessionOptions,
    execution: PluginExecution,
    empty_device_enumeration: bool,
    governed_device: Option<GovernedDeviceMemory>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PluginExecution {
    Host,
    StrictDevice,
    StagedDevice,
}

impl PluginLibrary {
    /// Fence CUDA legacy stream `1` on `ordinal`, optionally validating a live
    /// device range in that exact primary context. Does not take ownership.
    /// Keep the producer alive on failure: completion may not have been proven.
    /// This does not fence other streams except as ordered by the producer.
    pub fn fence_cuda_legacy_stream(
        &self,
        ordinal: u32,
        range: Option<(std::num::NonZeroUsize, std::num::NonZeroUsize)>,
    ) -> Result<()> {
        let fence = self
            .image
            .extensions()
            .cuda_legacy_stream_fence
            .ok_or_else(|| EpError::EpLoadFailed {
                path: self.path.clone(),
                reason: "CUDA legacy-stream fence v1 unavailable; install a CUDA plugin exporting nxrt_ep_query_extensions_v1 (CAP_CUDA_LEGACY_STREAM_FENCE_V1) or nxrt_ep_cuda_legacy_stream_fence_v1".into(),
            })?;
        let (address, bytes) =
            range.map_or((0, 0), |(address, bytes)| (address.get(), bytes.get()));
        runtime::apply_pre_factory_options(self)?;
        let status = unsafe { fence(host::host_create_status, ordinal, address, bytes) };
        check_status(
            &self.path,
            &format!("CUDA legacy-stream fence on ordinal {ordinal}"),
            status,
        )
    }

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
        // SAFETY: `library` remains owned by `NativeCodeImage` for the entire lifetime of any
        // resolved extension callbacks.
        let extensions =
            unsafe { extensions::ResolvedPluginExtensions::from_library(path, &library) }?;
        Ok(Self {
            path: path.to_path_buf(),
            image: code::NativeCodeImage::with_extensions(library, extensions),
            session_options: PluginSessionOptions::default(),
            execution: PluginExecution::Host,
            empty_device_enumeration: false,
            governed_device: None,
        })
    }

    /// Return the negotiated nxrt extension capability bitmask advertised by this plugin.
    #[must_use]
    pub fn extension_capabilities(&self) -> u64 {
        self.image.extensions().capabilities
    }

    /// Probe whether device `ordinal` is available when this plugin advertises
    /// [`extensions::CAP_DEVICE_PROBE_V1`].
    #[must_use]
    pub fn probe_device_available(&self, ordinal: u32) -> Option<bool> {
        let probe = self.image.extensions().probe_device_available?;
        // SAFETY: `self.image` retains the dynamic library for the duration of the call.
        Some(unsafe { probe(ordinal) == 1 })
    }

    /// Query the plugin's live retained object count when it advertises
    /// [`extensions::CAP_QUERY_UNLOAD_READINESS_V1`].
    pub fn query_unload_readiness(&self) -> Result<Option<u64>> {
        // SAFETY: `self.image` retains the plugin library while the callback executes.
        unsafe { self.image.extensions().query_unload_readiness(&self.path) }
    }

    /// Supply validated immutable options for every EP created from this image.
    /// Options are read during CreateEp only; inference dispatch does not inspect them.
    pub fn with_session_config(mut self, options: PluginSessionOptions) -> Self {
        self.session_options = options;
        self
    }

    /// Opt in to opaque device I/O for a complete, stateless partition.
    /// Ordinary compilation requires static shapes.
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
        self.execution = PluginExecution::StrictDevice;
        self
    }

    /// Enable independently compiled Device partitions with Host-staged I/O only.
    ///
    /// # Safety
    /// The trust and completion requirements of `with_device_execution` apply.
    pub unsafe fn with_staged_device_partitions(mut self) -> Self {
        self.execution = PluginExecution::StagedDevice;
        self
    }

    /// In the Device profile, let the plugin register hardware from an empty
    /// candidate list using ORT's hardware creation callbacks. Host execution
    /// and the default platform discovery path are unchanged.
    pub fn with_empty_device_enumeration(mut self) -> Self {
        self.empty_device_enumeration = true;
        self
    }

    /// Require the Native-only governed factory for this plugin-local ordinal.
    /// This never falls back to the ORT factory and requires the Device profile.
    pub fn require_governed_factory(mut self, memory: GovernedDeviceMemory) -> Self {
        self.governed_device = Some(memory);
        self
    }

    /// Read the optional function-candidacy callback from the pinned image.
    ///
    /// # Safety
    /// The returned callback must only be invoked under this ABI's contract
    /// while a clone of this library remains live.
    pub unsafe fn retain_model_function(&self) -> Option<RetainModelFunction> {
        self.image.extensions().retain_model_function
    }

    /// Discover the optional allocator from this already loaded plugin image.
    pub fn shared_tensor_allocator(
        &self,
        registration: Option<&CStr>,
    ) -> Result<Option<Arc<shared_tensor::PluginSharedTensorAllocator>>> {
        if self.governed_device.is_some() {
            return Err(EpError::EpLoadFailed {
                path: self.path.clone(),
                reason: "legacy shared allocation cannot honor Native governed Device memory; use the governed factory's Device allocator".into(),
            });
        }
        shared_tensor::PluginSharedTensorAllocator::from_image(&self.image, registration)
    }

    /// Ask the plugin's `OrtEpFactory::ValidateCompiledModelCompatibilityInfo`
    /// whether a previously cached `EPContext` compatibility string is valid on
    /// this device/driver/SDK, passing the exact hardware descriptor used by
    /// `CreateEp` for `profile`. Returns [`PluginModelCompatibility::Unavailable`]
    /// when the factory does not implement the hook or when the profile's
    /// hardware descriptor is not statically known.
    pub fn validate_compiled_model_compatibility(
        &self,
        registration: Option<&CStr>,
        device_type: nxrt_ir::DeviceType,
        profile: &NativePluginProfile,
        compatibility_info: &str,
    ) -> Result<PluginModelCompatibility> {
        let hw_device = match (profile, device_type) {
            (NativePluginProfile::Host(_), nxrt_ir::DeviceType::Cpu) => {
                device::cpu_hardware_device()
            }
            // Non-CPU Host-profile plugins (e.g. QNN HTP selected via
            // `backend_path`) do not have a platform-enumerated accelerator
            // OrtHardwareDevice here; passing a synthetic CPU descriptor would
            // misreport hardware incompatibility. Let the EP's own Compile()
            // on the real backend validate the cached EPContext binary.
            _ => return Ok(PluginModelCompatibility::Unavailable),
        };
        let compat_c = CString::new(compatibility_info).map_err(|_| EpError::EpLoadFailed {
            path: self.path.clone(),
            reason: "compiled model compatibility string contains an interior NUL byte".into(),
        })?;
        let runtime = PluginRuntime::create_factory_only(self, registration)?;
        if unsafe { (*runtime.factory).ort_version_supported } < 23 {
            return Ok(PluginModelCompatibility::Unavailable);
        }
        let Some(validate) = (unsafe { (*runtime.factory).ValidateCompiledModelCompatibilityInfo })
        else {
            return Ok(PluginModelCompatibility::Unavailable);
        };
        let hardware = [hw_device];
        let mut compat = ort::OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
        let status = unsafe {
            validate(
                runtime.factory,
                hardware.as_ptr(),
                hardware.len(),
                compat_c.as_ptr(),
                &mut compat,
            )
        };
        if !status.is_null() {
            host::release_status(status);
            return Ok(PluginModelCompatibility::Unsupported);
        }
        Ok(match compat {
            ort::OrtCompiledModelCompatibility_EP_SUPPORTED_OPTIMAL => {
                PluginModelCompatibility::Optimal
            }
            ort::OrtCompiledModelCompatibility_EP_SUPPORTED_PREFER_RECOMPILATION => {
                PluginModelCompatibility::PreferRecompilation
            }
            ort::OrtCompiledModelCompatibility_EP_UNSUPPORTED => {
                PluginModelCompatibility::Unsupported
            }
            _ => PluginModelCompatibility::Unavailable,
        })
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

    fn device_type(&self) -> nxrt_ir::DeviceType {
        // The plugin-EP ABI does not expose a portable device-type query.
        nxrt_ir::DeviceType::Custom(0)
    }

    fn device_id(&self) -> nxrt_ir::DeviceId {
        nxrt_ir::DeviceId::new(self.device_type(), 0)
    }

    fn initialize(&mut self, _config: &EpConfig) -> Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        _op: &nxrt_ir::Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _input_dtypes: &[nxrt_ir::DataType],
        _layouts: &[nxrt_ir::TensorLayout],
    ) -> KernelMatch {
        KernelMatch::unsupported(
            "legacy ORT plugin EPs select graph subgraphs through PluginExecutionPlan, not individual nodes",
        )
    }

    fn get_kernel(
        &self,
        _op: &nxrt_ir::Node,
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

impl PluginExecutionPlan {
    /// Load `library_path`, run capability discovery, compile the selected fused
    /// groups, and return the claims plus runnable kernels in the same order.
    /// `host_provider` is the caller's configured CPU workspace source for
    /// foreign Compute scratch callbacks; clones preserve its resource domain.
    pub fn compile(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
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
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
        requirement: PluginClaimRequirement,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        Self::compile_with_device_label_and_model_path(
            graph,
            initializer_resolver,
            library,
            registration_name,
            device_label,
            host_provider,
            requirement,
            None,
        )
    }

    /// Like [`Self::compile_with_device_label`], also threading `model_path` to
    /// `OrtApi::Graph_GetModelPath` so plugin EPs can resolve relative external
    /// artifacts (such as `embed_mode=0` EPContext binaries).
    #[allow(clippy::too_many_arguments)]
    pub fn compile_with_device_label_and_model_path(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
        requirement: PluginClaimRequirement,
        model_path: Option<&Path>,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        Self::compile_checked(
            graph,
            initializer_resolver,
            PluginPlanFactory::Library(library, registration_name),
            device_label.into(),
            host_provider,
            requirement,
            false,
            model_path,
        )
    }

    /// Compile one complete trusted Device partition whose ranked boundary
    /// shapes will be resolved before each invocation. Initializers remain static.
    ///
    /// # Safety
    /// The plugin must support the symbolic graph at Compile. At Compute it
    /// must derive its write geometry from the invocation, check the resulting
    /// output shape with GetOutput, and return errors without writing past the
    /// allocation, even for inconsistent extents. The requirements of
    /// [`PluginLibrary::with_device_execution`] also apply.
    pub unsafe fn compile_with_explicit_device_extents(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<(SubgraphClaim, PluginCompiledKernel)> {
        let (mut claims, plan) = unsafe {
            Self::compile_plan_with_explicit_device_extents(
                graph,
                initializer_resolver,
                library,
                registration_name,
                device_label,
                host_provider,
            )
        }?;
        let kernel = plan.kernel(0).ok_or_else(|| {
            device::kernel_error(
                "complete Device plan has no compiled kernel; check plugin Compile",
            )
        })?;
        Ok((claims.remove(0), kernel))
    }

    /// Compile the explicit Device partition for attachment to a lowered graph.
    ///
    /// # Safety
    /// Same contract as [`Self::compile_with_explicit_device_extents`].
    #[doc(hidden)]
    pub unsafe fn compile_plan_with_explicit_device_extents(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        unsafe {
            Self::compile_plan_with_explicit_device_extents_with_requirement(
                graph,
                initializer_resolver,
                library,
                registration_name,
                device_label,
                host_provider,
                PluginClaimRequirement::AtLeastOneNode,
                None,
            )
        }
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn compile_plan_with_explicit_device_extents_with_requirement(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
        requirement: PluginClaimRequirement,
        model_path: Option<&Path>,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        Self::compile_checked(
            graph,
            initializer_resolver,
            PluginPlanFactory::Library(library, registration_name),
            device_label.into(),
            host_provider,
            requirement,
            true,
            model_path,
        )
    }

    /// Compile one complete tensor body without CPU fallback or splitting the
    /// expert across independently claimed regions. Validate coverage before
    /// invoking plugin Compile; runtime input declarations are prepared by the caller.
    pub fn compile_tensor_body(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<(SubgraphClaim, PluginCompiledKernel)> {
        let (mut claims, plan) = Self::compile_checked(
            graph,
            initializer_resolver,
            PluginPlanFactory::Library(library, registration_name),
            device_label.into(),
            host_provider,
            PluginClaimRequirement::CompleteTensorBody,
            false,
            None,
        )?;
        let kernel = plan.kernel(0).ok_or_else(|| EpError::KernelFailed(
            "complete plugin tensor body has no compiled kernel; rebuild the plugin's compile callbacks".into()
        ))?;
        Ok((claims.remove(0), kernel))
    }

    fn compile_cuda_device_graph(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        factory: &cuda_plugin::CudaPluginFactoryHandle,
        cpu: Arc<dyn ExecutionProvider>,
    ) -> Result<(SubgraphClaim, PluginCompiledKernel)> {
        let symbolic_boundary = graph.inputs().iter().chain(graph.outputs()).any(|&id| {
            graph.values().contains(id)
                && graph.value(id).tensor_shape().is_some_and(|shape| {
                    shape
                        .iter()
                        .any(|dim| matches!(dim, nxrt_ir::Dim::Symbolic(_)))
                })
        });
        let (mut claims, plan) = Self::compile_checked(
            graph,
            initializer_resolver,
            PluginPlanFactory::Cuda(factory),
            format!("cuda:{}", factory.device_id().index),
            cpu,
            PluginClaimRequirement::CompleteTensorBody,
            symbolic_boundary,
            None,
        )?;
        let kernel = plan.kernel(0).ok_or_else(|| {
            device::kernel_error(
                "complete CUDA graph produced no kernel; check the plugin's Compile callback",
            )
        })?;
        Ok((claims.remove(0), kernel))
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_checked(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        factory: PluginPlanFactory<'_>,
        device_label: String,
        host_provider: Arc<dyn ExecutionProvider>,
        requirement: PluginClaimRequirement,
        explicit_extents: bool,
        model_path: Option<&Path>,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        if host_provider.device_type() != nxrt_ir::DeviceType::Cpu {
            return Err(EpError::KernelFailed(format!(
                "plugin Host scratch source must be a CPU execution provider, got {:?}; pass this session’s configured Host provider",
                host_provider.device_id()
            )));
        }
        let device_label: Arc<str> = Arc::from(device_label);
        let mut support = HostSupportInfo::default();
        let library = match &factory {
            PluginPlanFactory::Library(library, _) => *library,
            PluginPlanFactory::Cuda(handle) => handle.factory_parts().1,
        };
        let library_path = &library.path;
        if explicit_extents && library.execution != PluginExecution::StrictDevice {
            return Err(device::kernel_error(
                "explicit extents require strict Device execution; opt in with with_device_execution, not staged Device execution",
            ));
        }
        let mut runtime = match factory {
            PluginPlanFactory::Library(_, registration) => {
                PluginRuntime::load_from_library(library, registration)?
            }
            PluginPlanFactory::Cuda(handle) => PluginRuntime::load_from_cuda_factory(handle)?,
        };
        let device_contract = match (library.execution, explicit_extents) {
            (PluginExecution::StrictDevice, true) => Some(device::DeviceContract::Explicit(
                device::PartitionTemplate::new(graph)?,
            )),
            (PluginExecution::StrictDevice, false) => Some(device::DeviceContract::Static(
                device::Partition::new(graph)?,
            )),
            _ => None,
        };
        let host = HostGraph::new_with_model_path(
            graph,
            host_provider.resource_domain().cloned(),
            initializer_resolver,
            model_path,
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
            && !graph.initializers().is_empty()
            && !support.owns_initializers_for_complete_claim()
        {
            return Err(device::kernel_error(
                "Device initializers require one complete claim with drop_constant_initializers; select a plugin that owns initializer storage after Compile",
            ));
        }
        let reported = support.into_claims_with_ownership(graph, EpId(0));
        let mut claims = Vec::with_capacity(reported.len());
        let staged_contracts = if library.execution == PluginExecution::StagedDevice {
            let mut contracts = Vec::with_capacity(reported.len());
            for (mut claim, owns_initializers) in reported {
                if claim.input_values.iter().any(|id| {
                    graph.is_initializer(*id)
                        && (!owns_initializers
                            || graph.inputs().contains(id)
                            || graph.sparse_initializers().contains_key(id))
                }) {
                    continue;
                }
                let mut region = graph
                    .isolate_region(&claim.node_ids, &claim.input_values, &claim.output_values)
                    .map_err(|error| {
                        device::kernel_error(format!("cannot isolate staged Device claim: {error}"))
                    })?;
                claim
                    .input_values
                    .retain(|id| !graph.initializers().contains_key(id));
                region.set_inputs(claim.input_values.clone());
                contracts.push(device::DeviceContract::Static(
                    device::Partition::new(&region)?.staged_only(),
                ));
                claims.push(claim);
            }
            contracts
        } else {
            claims.extend(reported.into_iter().map(|(claim, _)| claim));
            Vec::new()
        };
        if device_contract.is_some() {
            for claim in &mut claims {
                claim
                    .input_values
                    .retain(|id| !graph.initializers().contains_key(id));
            }
        }
        if device_contract.is_some()
            && (claims.len() != 1
                || claims[0].node_ids.len() != graph.nodes().len()
                || claims[0].node_ids.iter().copied().collect::<HashSet<_>>()
                    != graph.nodes().keys().collect::<HashSet<_>>()
                || claims[0].input_values != graph.inputs()
                || claims[0].output_values != graph.outputs())
        {
            return Err(device::kernel_error(
                "the plugin did not claim the complete graph with the same I/O order; select a complete device claim without CPU fallback",
            ));
        }
        if claims.is_empty() {
            if requirement == PluginClaimRequirement::AllowNoNodes
                || (requirement != PluginClaimRequirement::CompleteTensorBody
                    && graph
                        .nodes()
                        .values()
                        .any(|node| node.has_runtime_artifact()))
            {
                // Existing opaque nodes remain independently owned. There is
                // no new Compile work, not an authorization to re-wrap them.
                return Ok((
                    claims,
                    Self {
                        inner: Arc::new(runtime),
                        kernels: Vec::new(),
                        ep_context_nodes: Vec::new(),
                        compatibility_info: None,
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

        if requirement == PluginClaimRequirement::CompleteTensorBody {
            let complete = claims.len() == 1 && {
                let nodes: HashSet<_> = claims[0].node_ids.iter().copied().collect();
                nodes.len() == claims[0].node_ids.len()
                    && nodes.len() == graph.nodes().len()
                    && graph.nodes().keys().all(|id| nodes.contains(&id))
            };
            if !complete {
                return Err(EpError::KernelFailed(format!(
                    "plugin tensor body requires one complete claim for {} nodes, got {} claims; select a provider that supports the whole expert body instead of CPU fallback or split execution",
                    graph.nodes().len(),
                    claims.len()
                )));
            }
        }

        // Decide allocation from the actual boundary before Compile creates
        // native compute infos. The ordinary ORT GetOutput callback already
        // supports concrete dimensions supplied by Compute.
        let output_allocations = claims
            .iter()
            .map(|claim| {
                if explicit_extents {
                    Ok(None)
                } else {
                    output_allocation::kernel_sized_dtypes(graph, claim)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        if library.execution == PluginExecution::StagedDevice
            && output_allocations.iter().any(Option::is_some)
        {
            return Err(device::kernel_error(
                "staged Device claims require caller-sized outputs; leave kernel-sized outputs to a Host provider",
            ));
        }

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
            let mut subgraph = HostGraph::new_for_claim_with_model_path(
                graph,
                claim,
                host.resource_domain.clone(),
                initializer_resolver,
                model_path,
            )
            .map_err(|reason| EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason,
            })?;
            let bindings = if library.execution == PluginExecution::Host {
                if requirement == PluginClaimRequirement::CompleteTensorBody {
                    let (compiled, bindings) = subgraph.bind_complete_claim(graph, claim)?;
                    compile_claim = compiled;
                    host::CompiledInputBindings::compact(bindings)
                } else {
                    subgraph.bind_host_fixed_inputs(graph, claim)?
                }
            } else {
                host::CompiledInputBindings::default()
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

        // SAFETY: All arrays contain `claims.len()` entries and point to host
        // graph/fused-node projections that remain alive until Compile returns.
        let status = unsafe {
            compile(
                runtime.ep,
                graph_ptrs.as_mut_ptr(),
                fused_ptrs.as_mut_ptr(),
                claims.len(),
                infos.as_mut_ptr(),
                ep_context_nodes.as_mut_ptr(),
            )
        };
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
        // Reclaim any plugin-emitted EPContext OrtNodes before checking status
        // so error paths never leak heap allocations created by ModelEditorApi.
        let captured_ep_context_nodes: Vec<Option<PluginEpContextNode>> = ep_context_nodes
            .into_iter()
            .map(|node_ptr| {
                if node_ptr.is_null() {
                    return None;
                }
                // SAFETY: non-null entries were allocated by host_model_editor_create_node.
                let boxed = unsafe { Box::from_raw(node_ptr.cast::<HostNode<'static>>()) };
                Some(boxed.into_plugin_ep_context_node())
            })
            .collect();
        check_status(library_path, "OrtEp.Compile", status)?;
        if infos.iter().any(|info| info.is_null()) {
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason:
                    "OrtEp.Compile returned a null OrtNodeComputeInfo; fix the plugin compile implementation"
                        .into(),
            });
        }
        let compatibility_info = if unsafe { (*runtime.ep).ort_version_supported } >= 23 {
            unsafe { (*runtime.ep).GetCompiledModelCompatibilityInfo }.and_then(|get_compat| {
                let ptr = unsafe { get_compat(runtime.ep, host.as_ort_graph()) };
                if ptr.is_null() {
                    None
                } else {
                    unsafe { CStr::from_ptr(ptr) }
                        .to_str()
                        .ok()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                }
            })
        } else {
            None
        };
        let inner = Arc::new(runtime);
        let semantic_api = semantic_state::load(inner.lib.as_ref());
        let mut kernels = Vec::with_capacity(infos.len());
        for (index, info) in infos.into_iter().enumerate() {
            // SAFETY: info is this pinned image's live, non-null Compile result.
            let semantic_state = unsafe { semantic_state::query(&semantic_api, info) };
            let contract = staged_contracts.get(index).or(device_contract.as_ref());
            if contract.is_some() {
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
                context_scratch: Mutex::new(Vec::new()),
                info,
                semantic_state,
                create_state,
                compute_context: fused_nodes[index].compute_context(),
                compute,
                release_state: unsafe { (*info).ReleaseState },
                states: Mutex::new(HashMap::new()),
                index,
                calls: AtomicU64::new(0),
                capture_live: Default::default(),
                device_label: Arc::clone(&device_label),
                dynamic_output_dtypes: output_allocations[index].clone(),
                device_contract: contract.cloned(),
            }));
        }
        Ok((
            claims,
            Self {
                inner,
                kernels,
                ep_context_nodes: captured_ep_context_nodes,
                compatibility_info,
            },
        ))
    }

    /// Return a runnable kernel for the claim at `index`.
    pub fn kernel(&self, index: usize) -> Option<PluginCompiledKernel> {
        self.kernels.get(index).map(|shared| PluginCompiledKernel {
            shared: Arc::clone(shared),
        })
    }

    /// Plugin-emitted `EPContext` nodes returned by `OrtEp::Compile`, aligned
    /// with the compiled claims.
    pub fn ep_context_nodes(&self) -> &[Option<PluginEpContextNode>] {
        &self.ep_context_nodes
    }

    /// Opaque compiled-model compatibility string returned by
    /// `OrtEp::GetCompiledModelCompatibilityInfo`, if implemented by the plugin.
    pub fn compatibility_info(&self) -> Option<&str> {
        self.compatibility_info.as_deref()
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
                let graph_kernel = graph_claims.contains(self.view.node(node).id());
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
        let dag = CondensedDag::from_partitions(self.view, partitions)?;
        let mut grouped = self.group_claimed_nodes_with_dag(&membership, dag);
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
        let mut dag: Option<CondensedDag> = None;
        for node in self.view.nodes() {
            if !membership[node.as_usize()] {
                continue;
            }
            for &output in self.view.node_outputs(node).iter().flatten() {
                for neighbor in self.view.dependent_nodes(output) {
                    if !membership[neighbor.as_usize()] {
                        continue;
                    }
                    let state = match &mut dag {
                        Some(state) => state,
                        None => {
                            if partitions.find_mut(node.as_usize())
                                == partitions.find_mut(neighbor.as_usize())
                            {
                                continue;
                            }
                            let Some(built) =
                                CondensedDag::from_partitions(self.view, partitions.clone())
                            else {
                                return Vec::new();
                            };
                            dag.insert(built)
                        }
                    };
                    state.try_merge(node, neighbor);
                }
            }
        }
        let partitions = match dag {
            Some(dag) => dag.into_partitions(),
            None => partitions,
        };
        self.emit_partition_claims(membership, &partitions)
    }

    fn group_claimed_nodes_with_dag(
        &self,
        membership: &[bool],
        mut dag: CondensedDag,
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
                    if !membership[neighbor.as_usize()] {
                        continue;
                    }
                    dag.try_merge(node, neighbor);
                }
            }
        }
        let partitions = dag.into_partitions();
        self.emit_partition_claims(membership, &partitions)
    }

    fn emit_partition_claims(
        &self,
        membership: &[bool],
        partitions: &UnionFind,
    ) -> Vec<SubgraphClaim> {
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

    fn claim_for_component(&self, nodes: &[NodeIndex]) -> SubgraphClaim {
        let mut membership = vec![false; self.view.nodes().len()];
        for &node in nodes {
            membership[node.as_usize()] = true;
        }
        let mut inputs = Vec::<ValueIndex>::new();
        let mut seen_inputs = HashSet::<ValueIndex>::new();
        let mut outputs = Vec::<ValueIndex>::new();
        let mut seen_outputs = HashSet::<ValueIndex>::new();
        for &node in nodes {
            for input in self.view.node_dependencies(node) {
                if self
                    .view
                    .producer(input)
                    .is_none_or(|producer| !membership[producer.as_usize()])
                    && seen_inputs.insert(input)
                {
                    inputs.push(input);
                }
            }
            for &output in self.view.node_outputs(node).iter().flatten() {
                let crosses_partition = self
                    .view
                    .dependent_nodes(output)
                    .any(|user| !membership[user.as_usize()]);
                if (crosses_partition || self.view.value(output).is_graph_output())
                    && seen_outputs.insert(output)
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
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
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

#[cfg(test)]
mod convex_partition_tests {
    use super::*;
    use nxrt_ir::{DataType, Dim, Graph, GraphView, GraphViewCache, Node, NodeId, ValueId};

    /// Reference O(A*(N+E)) convex partitioning oracle using full Kahn's
    /// algorithm on every trial merge.
    fn reference_kahn_partitions(
        view: &GraphView<'_>,
        membership: &[bool],
        mut partitions: UnionFind,
    ) -> Option<Vec<Vec<NodeId>>> {
        let is_acyclic = |uf: &UnionFind| -> bool {
            let mut edges: HashSet<(usize, usize)> = HashSet::new();
            let mut successors: HashMap<usize, Vec<usize>> = HashMap::new();
            let mut in_degree: HashMap<usize, usize> = HashMap::new();
            for node in view.nodes() {
                in_degree.entry(uf.find(node.as_usize())).or_insert(0);
            }
            for node in view.nodes() {
                let from = uf.find(node.as_usize());
                for &output in view.node_outputs(node).iter().flatten() {
                    for consumer in view.dependent_nodes(output) {
                        let to = uf.find(consumer.as_usize());
                        if from != to && edges.insert((from, to)) {
                            successors.entry(from).or_default().push(to);
                            *in_degree.entry(to).or_insert(0) += 1;
                        }
                    }
                }
            }
            let mut ready: Vec<usize> = in_degree
                .iter()
                .filter(|&(_, &deg)| deg == 0)
                .map(|(&v, _)| v)
                .collect();
            let mut resolved = 0usize;
            while let Some(v) = ready.pop() {
                resolved += 1;
                if let Some(children) = successors.get(&v) {
                    for &c in children {
                        let d = in_degree.get_mut(&c).unwrap();
                        *d -= 1;
                        if *d == 0 {
                            ready.push(c);
                        }
                    }
                }
            }
            resolved == in_degree.len()
        };

        if !is_acyclic(&partitions) {
            return None;
        }
        for node in view.nodes() {
            if !membership[node.as_usize()] {
                continue;
            }
            for &output in view.node_outputs(node).iter().flatten() {
                for neighbor in view.dependent_nodes(output) {
                    if !membership[neighbor.as_usize()]
                        || partitions.find(node.as_usize()) == partitions.find(neighbor.as_usize())
                    {
                        continue;
                    }
                    let mut trial = partitions.clone();
                    trial.union(node.as_usize(), neighbor.as_usize());
                    if is_acyclic(&trial) {
                        partitions.union(node.as_usize(), neighbor.as_usize());
                    }
                }
            }
        }

        let mut order = Vec::new();
        let mut components: HashMap<usize, Vec<NodeId>> = HashMap::new();
        for node in view.nodes() {
            if !membership[node.as_usize()] {
                continue;
            }
            let root = partitions.find(node.as_usize());
            let component = components.entry(root).or_default();
            if component.is_empty() {
                order.push(root);
            }
            component.push(view.node_id(node));
        }
        Some(
            order
                .into_iter()
                .map(|root| {
                    let mut c = components.remove(&root).unwrap();
                    c.sort_unstable();
                    c
                })
                .collect(),
        )
    }

    fn build_dag(node_count: usize, edges: &[(usize, usize)]) -> Graph {
        let mut graph = Graph::new();
        let root_in = graph.create_named_value("in", DataType::Float32, vec![Dim::Static(1)]);
        graph.add_input(root_in);
        let mut outputs: Vec<ValueId> = Vec::with_capacity(node_count);
        for i in 0..node_count {
            let mut inputs: Vec<Option<ValueId>> = edges
                .iter()
                .filter(|&&(_, dst)| dst == i)
                .map(|&(src, _)| Some(outputs[src]))
                .collect();
            if inputs.is_empty() {
                inputs.push(Some(root_in));
            }
            let out =
                graph.create_named_value(format!("v{i}"), DataType::Float32, vec![Dim::Static(1)]);
            graph.insert_node(Node::new(NodeId(i as u32), "Add", inputs, vec![out]));
            outputs.push(out);
        }
        if let Some(&last) = outputs.last() {
            graph.add_output(last);
        }
        graph
    }

    #[test]
    fn incremental_convex_partitioning_matches_kahn_oracle_on_diamond_and_random_dags() {
        // Explicit diamond: 0 -> 1 (excluded) -> 2, and 0 -> 2.
        // Merging 0 and 2 must be rejected because 0 -> 1 -> 2 leaves and re-enters.
        let diamond = build_dag(3, &[(0, 1), (1, 2), (0, 2)]);
        let cache = GraphViewCache::build(&diamond).unwrap();
        let view = GraphView::new(&diamond, &cache);
        let ort_view = OrtGraphView::new(&view);
        let membership = vec![true, false, true];
        let actual: Vec<Vec<NodeId>> = ort_view
            .group_claimed_nodes(&membership, UnionFind::new(3))
            .into_iter()
            .map(|c| c.node_ids)
            .collect();
        let expected = reference_kahn_partitions(&view, &membership, UnionFind::new(3)).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual.len(), 2, "0 and 2 must remain in separate claims");

        // Pseudo-random dense DAGs exercising general-case DFS + dynamic
        // topological-order reordering (`B, winner, F`).
        let mut state: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for trial in 0..40 {
            let n = 12 + (trial % 18);
            let mut edges = Vec::new();
            for src in 0..n {
                for dst in (src + 1)..n {
                    if (next_u64() % 5) == 0 {
                        edges.push((src, dst));
                    }
                }
            }
            let graph = build_dag(n, &edges);
            let cache = GraphViewCache::build(&graph).unwrap();
            let view = GraphView::new(&graph, &cache);
            let ort_view = OrtGraphView::new(&view);
            let membership: Vec<bool> = (0..n).map(|_| (next_u64() % 3) != 0).collect();

            let actual: Vec<Vec<NodeId>> = ort_view
                .group_claimed_nodes(&membership, UnionFind::new(n))
                .into_iter()
                .map(|c| c.node_ids)
                .collect();
            let expected =
                reference_kahn_partitions(&view, &membership, UnionFind::new(n)).unwrap();
            assert_eq!(actual, expected, "mismatch on random DAG trial {trial}");
        }
    }

    #[test]
    fn coalesce_claims_rejects_non_convex_initial_partition() {
        // 0 -> 1 -> 2: pre-grouping {0, 2} leaves 1 outside and forms a cycle.
        let chain = build_dag(3, &[(0, 1), (1, 2)]);
        let cache = GraphViewCache::build(&chain).unwrap();
        let view = GraphView::new(&chain, &cache);
        let ort_view = OrtGraphView::new(&view);
        let nodes: Vec<NodeId> = view.nodes().map(|n| view.node_id(n)).collect();
        let cyclic_claim = SubgraphClaim {
            ep_id: EpId(1),
            node_ids: vec![nodes[0], nodes[2]],
            input_values: vec![],
            output_values: vec![],
            meta_def: None,
        };
        assert!(ort_view.coalesce_claims(&[cyclic_claim]).is_none());
    }

    #[test]
    fn incremental_convex_partitioning_handles_large_residual_graph() {
        // 2,000-node residual chain with periodic excluded nodes.
        let n = 2000;
        let mut edges = Vec::with_capacity(n * 2);
        for i in 0..(n - 1) {
            edges.push((i, i + 1));
            if i + 4 < n && i % 4 == 0 {
                edges.push((i, i + 4));
            }
        }
        let graph = build_dag(n, &edges);
        let cache = GraphViewCache::build(&graph).unwrap();
        let view = GraphView::new(&graph, &cache);
        let ort_view = OrtGraphView::new(&view);
        // Exclude every 20th node so partitions split cleanly around exclusions.
        let membership: Vec<bool> = (0..n).map(|i| i % 20 != 10).collect();
        let claims = ort_view.group_claimed_nodes(&membership, UnionFind::new(n));
        // Every excluded node splits the chain; with skip edges of stride 4
        // crossing excluded nodes at 10, 30, ..., nodes before and after an
        // excluded node must stay in separate convex claims.
        let claimed_count: usize = claims.iter().map(|c| c.node_ids.len()).sum();
        assert_eq!(claimed_count, membership.iter().filter(|&&m| m).count());
        assert!(claims.len() >= n / 20);
    }
}
